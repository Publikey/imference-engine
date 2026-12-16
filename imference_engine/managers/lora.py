"""Image-side LoRA manager — resolve, cache, apply, deactivate.

Ported from the legacy ``sdxl-multimodel`` worker's LoRAManager (the design
production ran on) with the lessons the Wan loader learned since:

- **No fuse, ever**: adapters are applied with ``set_adapters`` and stay live
  over the base weights (same philosophy as ``wan/loader._apply_loras``, which
  dodges diffusers#12047). Crucial with the ModelManager's RESIDENT pipes — a
  fused LoRA would permanently alter a pipe that outlives the request.
- **Deactivate in finally**: after every request the active adapter set is
  cleared, so the next LoRA-less request gets clean output from the same
  resident pipe. Loaded adapters stay cached on the pipe for cheap reuse.
- **Offline-safe load form**: ``load_lora_weights(dir, weight_name=...)`` — a
  bare file path makes diffusers guess the name, which it refuses to do under
  ``HF_HUB_OFFLINE=1``.
- **Bookkeeping lives ON the resident pipe** (``pipe._imference_loras``):
  when the ModelManager evicts a pipe, the adapter cache dies with it — no
  stale per-model-name maps to reconcile. Always apply on the resident t2i
  pipe, never on the per-request img2img wrapper (which shares the same
  modules but is thrown away after the request).
- **Family check before load**: ``managers/lora_inspect`` reads the
  safetensors header and refuses a LoRA made for another family.

Accepted config shape (one dict per LoRA, list = stack)::

    {"source": "<local path | http(s) URL>", "weight": 0.8, "adapter_name": "style"}

``path`` and ``url`` are accepted as aliases of ``source`` (the legacy worker
payload used ``path``). ``weight`` defaults to 1.0; ``adapter_name`` is derived
from the file name when omitted. URL downloads land in ``cache_dir`` via the
engine's parallel downloader (multipart + atomic + retries) and are pruned
LRU-by-mtime beyond ``max_cached_files``.
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Attribute holding the per-pipe OrderedDict{adapter_name: source} cache.
_PIPE_ATTR = "_imference_loras"


class LoRAManager:
    def __init__(
        self,
        *,
        cache_dir: Optional[str] = None,
        max_adapters: int = 5,
        max_cached_files: int = 20,
    ) -> None:
        # Default the URL-download cache next to the offline model tree.
        if not cache_dir:
            from imference_engine.runtime.offline import flat_root
            cache_dir = os.path.join(flat_root(None, namespace="image"), "_loras")
        self._cache_dir = cache_dir
        self._max_adapters = max(1, max_adapters)
        self._max_cached_files = max(1, max_cached_files)

    # ------------------------------------------------------------------
    # Parsing / resolution
    # ------------------------------------------------------------------

    @staticmethod
    def parse(loras: Optional[list]) -> list[dict]:
        """Normalize request configs to ``[{source, weight, adapter_name}]``.
        Entries without a usable source are dropped (logged) rather than
        failing the whole request."""
        out: list[dict] = []
        for cfg in loras or []:
            if not isinstance(cfg, dict):
                logger.warning("Ignoring non-dict LoRA config: %r", cfg)
                continue
            source = cfg.get("source") or cfg.get("path") or cfg.get("url")
            if not source or not isinstance(source, str):
                logger.warning("Ignoring LoRA config without a source: %r", cfg)
                continue
            try:
                weight = float(cfg.get("weight", 1.0))
            except (TypeError, ValueError):
                logger.warning("Ignoring bad LoRA weight in %r; using 1.0", cfg)
                weight = 1.0
            name = cfg.get("adapter_name") or _derive_adapter_name(source)
            out.append({"source": source, "weight": weight, "adapter_name": name})
        return out

    def resolve(self, source: str) -> str:
        """Return a local ``.safetensors`` path for ``source`` — a local file
        as-is, an http(s) URL downloaded into the LRU-pruned cache dir."""
        if os.path.isfile(source):
            return source

        if source.startswith(("http://", "https://")):
            filename = _cache_filename(source)
            local = os.path.join(self._cache_dir, filename)
            if os.path.isfile(local):
                os.utime(local, None)  # touch: LRU freshness for the prune
                logger.info("LoRA cached locally: %s", local)
                return local
            os.makedirs(self._cache_dir, exist_ok=True)
            logger.info("Downloading LoRA %s -> %s", source, local)
            self._download(source, local)
            self._prune_cache()
            return local

        raise FileNotFoundError(
            f"LoRA source {source!r} is neither an existing file nor an http(s) URL"
        )

    def _download(self, url: str, dest: str) -> None:
        """Seam for tests; multipart + atomic + retries via the engine downloader."""
        from imference_engine.runtime.download import download_parallel
        download_parallel(_encode_url(url), dest)

    def _prune_cache(self) -> None:
        """Drop the oldest downloaded files beyond ``max_cached_files``."""
        try:
            entries = [
                (os.path.getmtime(p), p)
                for f in os.listdir(self._cache_dir)
                if (p := os.path.join(self._cache_dir, f)) and os.path.isfile(p)
            ]
        except OSError:
            return
        entries.sort()  # oldest first
        for _, path in entries[: max(0, len(entries) - self._max_cached_files)]:
            logger.info("Pruning LRU LoRA file: %s", path)
            try:
                os.remove(path)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Apply / deactivate
    # ------------------------------------------------------------------

    def apply(self, pipe: Any, configs: list[dict], *, family: Optional[str] = None) -> None:
        """Load (or reuse) each adapter on the pipe and activate the stack.

        ``pipe`` must be the RESIDENT pipe (not a per-request img2img wrapper):
        the adapter bookkeeping lives on it, so it has to be the object the
        next request sees.

        ``family`` is the backend's engine id; when given, each file is checked
        with :func:`inspect_lora` and a LoRA positively identified for another
        family is refused with a readable error (instead of a diffusers key
        mismatch deep in ``load_lora_weights``).

        Raises on a failed load — a request that asked for a LoRA must not
        silently render without it. Caching: adapters already on the pipe are
        reused; beyond ``max_adapters`` the least-recently-used is deleted.
        """
        if not configs:
            return
        if len(configs) > self._max_adapters:
            # Loading more than the cache holds would evict adapters of this
            # very request before set_adapters activates them.
            raise ValueError(
                f"{len(configs)} LoRAs requested but at most {self._max_adapters} "
                f"can be active (MAX_CACHED_LORAS)"
            )
        loaded: "OrderedDict[str, str]" = getattr(pipe, _PIPE_ATTR, None) or OrderedDict()
        setattr(pipe, _PIPE_ATTR, loaded)

        names: list[str] = []
        weights: list[float] = []
        for cfg in configs:
            name, weight, source = cfg["adapter_name"], cfg["weight"], cfg["source"]
            names.append(name)
            weights.append(weight)

            if name in loaded:
                if loaded[name] == source:
                    loaded.move_to_end(name)
                    logger.info("LoRA %r already loaded on pipe; reusing (weight=%s)", name, weight)
                    continue
                # Same adapter name, different file: reusing would silently
                # render with the wrong weights — drop the old one and reload.
                logger.info("LoRA %r now points to %s; replacing the loaded adapter", name, source)
                del loaded[name]
                _delete_adapter(pipe, name)

            while len(loaded) >= self._max_adapters:
                evict, _ = loaded.popitem(last=False)
                logger.info("Evicting LRU LoRA adapter %r", evict)
                _delete_adapter(pipe, evict)

            path = self.resolve(source)
            if family is not None:
                self._check_family(name, path, family)
            logger.info("Loading LoRA %r from %s (weight=%s)", name, path, weight)
            # (dir, weight_name) form — offline-safe (see module docstring).
            try:
                converted = _converted_state_dict(path, family, pipe)
                if converted is not None:
                    pipe.load_lora_weights(converted, adapter_name=name)
                else:
                    pipe.load_lora_weights(
                        os.path.dirname(path),
                        weight_name=os.path.basename(path),
                        adapter_name=name,
                    )
            except Exception:
                # A failed load can leave a half-injected adapter under this
                # name; without cleanup the next request would hit "adapter
                # name already in use".
                _delete_adapter(pipe, name)
                raise
            _upcast_float8_adapter(pipe, name)
            loaded[name] = source

        pipe.set_adapters(names, adapter_weights=weights)
        # deactivate() disables the LoRA layers; set_adapters picks WHICH
        # adapters are active but does not re-enable disabled layers, so without
        # this every request after the first rendered without its LoRA.
        pipe.enable_lora()
        logger.info("Active LoRAs (not fused): %s", list(zip(names, weights)))

    @staticmethod
    def _check_family(name: str, path: str, family: str) -> None:
        from imference_engine.managers.lora_inspect import inspect_lora, is_compatible

        info = inspect_lora(path)  # ValueError on a non-safetensors file
        if not is_compatible(info.family, family):
            raise ValueError(
                f"LoRA {name!r} targets {info.family} (from {info.reason}) "
                f"but the model is {family}"
            )
        logger.info("LoRA %r family: %s (%s)", name, info.family or "unknown", info.reason)

    @staticmethod
    def deactivate(pipe: Any) -> None:
        """Bypass the LoRA layers after a request (adapters stay cached on the
        pipe for reuse; apply() re-enables them). Never raises — this runs in a
        finally.

        ``disable_lora`` rather than ``set_adapters([])``: on SDXL the empty set
        raises in diffusers 0.40, and it is the layer-level switch that apply
        has to undo anyway."""
        try:
            pipe.disable_lora()
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not deactivate LoRA adapters on pipe: %s", e)


def _converted_state_dict(
    path: str, family: Optional[str], pipe: Any = None
) -> Optional[dict]:
    """A state dict rewritten into a layout diffusers reads, or None to let
    ``load_lora_weights`` read the file as-is. Anima only for now: diffusers
    0.40 silently injects nothing from kohya / lora_down-up Anima files."""
    if family != "anima":
        return None
    from imference_engine.anima.lora_convert import (
        needs_conversion, needs_renumbering, renumber_blocks_2b_to_40, to_comfy_lora_ab)
    from imference_engine.managers.lora_inspect import read_safetensors_header

    keys = [k for k in read_safetensors_header(path) if k != "__metadata__"]
    # A 2B LoRA on a layer-expanded (2.9B) DiT: same shapes, shifted block
    # indices. ValueError for a pairing with no renumbering table.
    model_blocks = _anima_block_count(pipe)
    renumber = model_blocks is not None and needs_renumbering(keys, model_blocks)
    convert = needs_conversion(keys)
    if not (renumber or convert):
        return None
    from safetensors.torch import load_file

    state_dict = load_file(path)
    if renumber:
        logger.info("Renumbering Anima 2B LoRA %s for the %d-block DiT", path, model_blocks)
        state_dict = renumber_blocks_2b_to_40(state_dict)
    if convert:
        logger.info("Converting Anima LoRA %s (kohya / lora_down-up layout)", path)
        state_dict = to_comfy_lora_ab(state_dict)
    return state_dict


def _anima_block_count(pipe: Any) -> Optional[int]:
    """Depth of the pipe's DiT (28 for Anima 2B, 40 for 2.9B), None if unknown."""
    config = getattr(getattr(pipe, "transformer", None), "config", None)
    count = getattr(config, "num_layers", None)
    return count if isinstance(count, int) else None


def _upcast_float8_adapter(pipe: Any, name: str) -> None:
    """Move a freshly loaded adapter's weights off float8.

    peft creates ``lora_A`` / ``lora_B`` in the dtype of the layer they wrap.
    On an fp8-resident transformer (Krea 2 layerwise casting: fp8 storage, bf16
    compute) that is float8 — but the casting hooks sit on the BASE layers only,
    so the adapter matmul runs on raw fp8 weights and CUDA has no fp8 addmm
    ("addmm_cuda not implemented for Float8_e4m3fn"). Adapters are small
    (tens to hundreds of MB): keep them in bf16, the compute dtype.

    Under group offload the hooks onload each group from tensor references
    taken when diffusers re-applied them right after the injection — i.e. the
    fp8 originals — so they are re-applied once more after the upcast."""
    import torch

    fp8 = {d for d in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if d}
    if not fp8:
        return
    moved = 0
    for component in _modules_of(pipe):
        moved_here = 0
        for module in component.modules():
            for attr in ("lora_A", "lora_B"):
                layer = getattr(module, attr, None)
                sub = layer[name] if layer is not None and name in layer else None
                if sub is None:
                    continue
                for param in sub.parameters():
                    if param.dtype in fp8:
                        param.data = param.data.to(torch.bfloat16)
                        moved_here += 1
        if moved_here:
            _refresh_group_offload(component)
        moved += moved_here
    if moved:
        logger.info("LoRA %r: %d float8 adapter tensors upcast to bfloat16", name, moved)


def _refresh_group_offload(component: Any) -> None:
    try:
        from diffusers.hooks.group_offloading import _maybe_remove_and_reapply_group_offloading
    except ImportError:  # older diffusers: no group offload to refresh
        return
    _maybe_remove_and_reapply_group_offloading(component)


def _modules_of(pipe: Any) -> list:
    """The pipe's torch modules (standard and modular pipelines alike)."""
    import torch

    components = getattr(pipe, "components", None) or {}
    if not isinstance(components, dict):
        return []
    return [m for m in components.values() if isinstance(m, torch.nn.Module)]


def _delete_adapter(pipe: Any, name: str) -> None:
    """Best-effort ``delete_adapters`` — eviction/cleanup must never mask the
    request's real outcome."""
    try:
        pipe.delete_adapters(name)
    except Exception as e:  # noqa: BLE001
        logger.warning("delete_adapters(%r) failed: %s", name, e)


def _encode_url(url: str) -> str:
    """Percent-encode a URL's path and query. Catalog files may keep their CivitAI names
    (spaces, brackets), which urllib refuses ("URL can't contain control characters");
    already-encoded sequences stay as they are (% is kept)."""
    from urllib.parse import quote, urlsplit, urlunsplit

    p = urlsplit(url)
    return urlunsplit((
        p.scheme,
        p.netloc,
        quote(p.path, safe="/%:@!$&'()*+,;=~"),
        quote(p.query, safe="=&%/:+,;@"),
        p.fragment,
    ))


def _derive_adapter_name(source: str) -> str:
    base = os.path.basename(source.split("?", 1)[0])
    name = os.path.splitext(base)[0]
    name = "".join(c if c.isalnum() or c == "_" else "_" for c in name).strip("_").lower()
    return name or "lora"


def _cache_filename(url: str) -> str:
    """Stable cache file name for a URL: sanitized basename + a short hash so
    two different URLs with the same basename don't collide."""
    import hashlib

    base = os.path.basename(url.split("?", 1)[0]) or "lora"
    if not base.endswith(".safetensors"):
        base += ".safetensors"
    stem, ext = os.path.splitext(base)
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)
    return f"{safe}-{digest}{ext}"

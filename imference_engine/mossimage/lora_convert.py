"""MOSS-Image LoRA files -> the peft layout of the engine's transformer.

MOSS-Image has no diffusers LoRA loader, and the files in circulation come in
three key layouts (headers read 2026-11-25):

- **official layout** — ``[diffusion_model.]layers.N.proj.q.lora_down.weight``
  / ``lora_up.weight`` / ``alpha`` (lodestones' 8-step DMD LoRA, trainers that
  target the official module names);
- **bare A/B** — ``layers.N.proj.q.lora_A`` / ``lora_B`` without ``.weight``
  (the upstream trainer);
- **kohya / ComfyUI** — ``lora_unet_layers_N_proj_qkv.lora_down.weight``:
  underscores for dots, and the attention projections FUSED as ComfyUI holds
  them (``proj.qkv``, 9216 outputs).

All three become ``<module>.lora_A.weight`` / ``<module>.lora_B.weight`` on the
official module names, with ``alpha / rank`` folded into ``lora_B`` (so no
alpha travels with the adapter). A fused ``qkv`` adapter is split exactly: the
up matrix is cut in three along its outputs and the down matrix is shared.

Torch-free until a tensor is touched; ``target_module`` and the layout checks
work on key names alone.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Optional, Tuple

# Linear modules a LoRA can sit on, as the official model names them, plus
# ComfyUI's fused projection (a pseudo-module, split at conversion time).
_BLOCK_PROJ = ("qkv", "q", "k", "v", "o", "ffn_up_gate", "ffn_down")
_TEXT_BLOCK = ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down")
_TOP = ("video_embedder", "text_embedder.proj", "time_embedding.0", "time_embedding.2",
        "shared_block_modulation", "final_linear_video", "video_head_modulation")

_KOHYA_BLOCK = re.compile(r"^layers_(\d+)_proj_(%s)$" % "|".join(_BLOCK_PROJ))
_KOHYA_TEXT = re.compile(r"^text_embedder_blocks_(\d+)_(%s)$" % "|".join(_TEXT_BLOCK))
_KOHYA_TOP = {name.replace(".", "_"): name for name in _TOP}

_PREFIXES = ("diffusion_model.", "model.diffusion_model.", "transformer.", "base_model.model.")
# (suffix in the file, which side it is). Order matters: longest first.
_SUFFIXES = (
    (".lora_down.weight", "A"), (".lora_up.weight", "B"),
    (".lora_A.weight", "A"), (".lora_B.weight", "B"),
    (".lora_A", "A"), (".lora_B", "B"),
    (".alpha", "alpha"),
)
_FUSED = re.compile(r"^(layers\.\d+\.proj\.)qkv$")

# Adapter formats that are not plain LoRAs on the text-to-image model.
_UNSUPPORTED_FORMATS = ("moss-edit-lora",)


def target_module(name: str) -> Optional[str]:
    """Official module path for a LoRA module name in any of the three
    layouts, or None when the name is not a MOSS-Image module."""
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name.startswith("lora_unet_"):
        k = name[len("lora_unet_"):]
        m = _KOHYA_BLOCK.match(k)
        if m:
            return f"layers.{m.group(1)}.proj.{m.group(2)}"
        m = _KOHYA_TEXT.match(k)
        if m:
            return f"text_embedder.blocks.{m.group(1)}.{m.group(2)}"
        return _KOHYA_TOP.get(k)
    if re.match(r"^layers\.\d+\.proj\.(%s)$" % "|".join(_BLOCK_PROJ), name):
        return name
    if re.match(r"^text_embedder\.blocks\.\d+\.(%s)$" % "|".join(_TEXT_BLOCK), name):
        return name
    return name if name in _TOP else None


def _split_key(key: str) -> Tuple[Optional[str], Optional[str]]:
    for suffix, side in _SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], side
    return None, None


def is_moss_lora(keys: Iterable[str]) -> bool:
    """True when at least one key names a MOSS-Image module with a LoRA suffix."""
    for key in keys:
        base, side = _split_key(key)
        if side in ("A", "B") and base is not None and target_module(base):
            return True
    return False


def reject_unsupported_adapter(metadata: Any) -> None:
    """Raise for adapter files that need a pipeline the engine does not have
    (the upstream EDIT LoRA drives a reference-image attention path)."""
    cfg = str((metadata or {}).get("adapter_config") or "") if isinstance(metadata, dict) else ""
    for fmt in _UNSUPPORTED_FORMATS:
        if fmt in cfg:
            raise ValueError(
                f"this file is a {fmt!r} adapter: it needs MOSS-Image's reference-image "
                "(edit) pipeline, which the engine does not provide. Text-to-image "
                "LoRAs only.")


def to_peft_state_dict(sd: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrite a MOSS-Image LoRA state dict into ``<module>.lora_A.weight`` /
    ``<module>.lora_B.weight`` on the official module names (see module
    docstring). Raises ``ValueError`` when no key is a MOSS-Image LoRA weight,
    or when a module has only one of its two matrices."""
    pairs: Dict[str, Dict[str, Any]] = {}
    unknown = []
    for key, value in sd.items():
        base, side = _split_key(key)
        module = target_module(base) if base is not None else None
        if module is None:
            unknown.append(key)
            continue
        slot = pairs.setdefault(module, {})
        if side in slot:
            raise ValueError(f"MOSS-Image LoRA: two tensors map to {module!r} ({side})")
        slot[side] = value
    if not pairs:
        raise ValueError(
            "not a MOSS-Image LoRA: no key names a MOSS-Image module "
            f"(first keys: {list(sd)[:3]})")

    out: Dict[str, Any] = {}
    for module, slot in pairs.items():
        if "A" not in slot or "B" not in slot:
            raise ValueError(f"MOSS-Image LoRA: {module!r} is missing its "
                             f"{'down' if 'A' not in slot else 'up'} matrix")
        down, up = slot["A"], slot["B"]
        if "alpha" in slot:
            rank = down.shape[0]
            up = up * (float(slot["alpha"]) / rank)
        fused = _FUSED.match(module)
        if not fused:
            out[f"{module}.lora_A.weight"], out[f"{module}.lora_B.weight"] = down, up
            continue
        if up.shape[0] % 3:
            raise ValueError(f"MOSS-Image LoRA: {module!r} up matrix has {up.shape[0]} "
                             "rows, not a multiple of 3")
        for name, part in zip("qkv", up.chunk(3, 0)):
            target = f"{fused.group(1)}{name}"
            if target in pairs:
                raise ValueError(
                    f"MOSS-Image LoRA: both {module!r} and {target!r} are present")
            out[f"{target}.lora_A.weight"] = down.clone()
            out[f"{target}.lora_B.weight"] = part.clone()
    return out

"""MOSS-Image checkpoint normalization — ComfyUI single files → official layout.

The official repos (``OpenMOSS-Team/MOSS-Image-SFT`` / ``-Base``) store the
transformer as a diffusers folder. Everything the community shares — the
Comfy-Org repackage and the civitai finetunes — is a transformer-only
``.safetensors`` in ComfyUI's layout, most of them quantized (int8 "ConvRot",
about 5.4 GB instead of 10.2 GB).

The two layouts are nearly the same (checked tensor by tensor against the
official SFT weights, 2026-11-25: the 337 shared tensors are bit-identical).
ComfyUI differs in two ways:

- the attention projections of each main block are FUSED:
  ``layers.N.proj.qkv.weight`` (9216 x 3072) is ``cat(q, k, v)`` along the
  output dimension, where the official model has ``proj.q`` / ``proj.k`` /
  ``proj.v``. Splitting it in three is exact.
- int8 files add ``layers.N.comfy_attention.config`` (a JSON marker telling
  ComfyUI to run its int8 attention kernel) — no weight, dropped.

Quantized files are dequantized IN MEMORY by the loader shared with Krea 2
(``krea2/convert.py``: int8-ConvRot per-channel de-scale + block-Hadamard
un-rotation, scaled fp8, plain fp8). The fused matrix is dequantized BEFORE it
is split: the rotation acts on the input dimension of the whole layer.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)

LABEL = "MOSS-Image"

# Mirrors transformer/config.json of the official repos. Fallback when the base
# tree's config is unavailable; the normal path reads the mirrored file.
MOSS_TRANSFORMER_CONFIG: Dict[str, Any] = {
    "dim": 3072,
    "ffn_dim": 8192,
    "freq_dim": 256,
    "latent_channels": 128,
    "num_heads": 24,
    "num_layers": 42,
    "rope_base": 10000.0,
    "text_dim": 4096,
}

_FUSED_QKV = re.compile(r"^(layers\.\d+\.proj\.)qkv\.(weight|bias)$")


def is_comfy_moss_layout(sd: Dict[str, Any]) -> bool:
    """True when the state dict carries ComfyUI's fused ``proj.qkv`` keys."""
    return any(isinstance(k, str) and _FUSED_QKV.match(k) for k in sd)


def split_fused_qkv(sd: Dict[str, Any]) -> Dict[str, Any]:
    """``layers.N.proj.qkv.*`` -> ``proj.q`` / ``proj.k`` / ``proj.v`` (three
    equal slices of the output dimension, in that order) and drop the
    ``comfy_attention.config`` markers. A file carrying BOTH the fused and the
    split projections of a layer is refused: which one wins would depend on
    the key order."""
    out: Dict[str, Any] = {}
    for key, value in sd.items():
        if isinstance(key, str) and key.endswith(".comfy_attention.config"):
            continue
        m = _FUSED_QKV.match(key) if isinstance(key, str) else None
        if not m:
            out[key] = value
            continue
        if value.shape[0] % 3:
            raise RuntimeError(
                f"{LABEL} checkpoint: {key!r} has {value.shape[0]} output rows, "
                "not a multiple of 3 — not a fused q/k/v projection.")
        for name, part in zip("qkv", value.chunk(3, 0)):
            target = f"{m.group(1)}{name}.{m.group(2)}"
            if target in sd:
                raise RuntimeError(
                    f"{LABEL} checkpoint: both {key!r} and {target!r} are present. "
                    "The file mixes the ComfyUI and the official key layouts; "
                    "refusing to pick one.")
            # Own memory per projection: three views of one 9216-row tensor would
            # keep it alive and break per-layer storage casts.
            out[target] = part.clone()
    return out


# ComfyUI quant formats this loader dequantizes exactly. Anything else on
# civitai (NVFP4, "w6a8", int4, mxfp8) needs ComfyUI's own kernels.
_SUPPORTED_QUANT_FORMATS = ("int8_tensorwise", "float8_e4m3fn", "float8_e5m2")


def reject_unsupported_quant(sd: Dict[str, Any], quant_metadata: Any = None) -> None:
    """Refuse a file quantized in a scheme this loader cannot undo — BEFORE any
    tensor is touched. Reads every layer's ``.comfy_quant`` config (and the
    header's ``_quantization_metadata``); a weight that is not floating point
    and has no supported config is refused too. Loading such a file would
    install packed integers as weights and render noise (or crash mid-run)."""
    import torch

    from imference_engine.krea2.convert import parse_header_quant_layers
    from imference_engine.minimax_h3.comfy_convert import parse_comfy_quant

    formats: Dict[str, str] = {}
    for key, value in sd.items():
        if isinstance(key, str) and key.endswith(".comfy_quant"):
            try:
                fmt = parse_comfy_quant(torch.as_tensor(value)).get("format")
            except (ValueError, TypeError, AttributeError):
                fmt = "unreadable"
            formats[key[: -len(".comfy_quant")]] = str(fmt)
    for base, cfg in parse_header_quant_layers(quant_metadata, LABEL).items():
        formats.setdefault(base, str(cfg.get("format")))
    bad = sorted({f for f in formats.values() if f not in _SUPPORTED_QUANT_FORMATS})
    if bad:
        raise RuntimeError(
            f"{LABEL} checkpoint: unsupported quantization format(s) {bad}. "
            "Supported: int8 ConvRot, fp8 (scaled or plain) and bf16 files; "
            "NVFP4 / int4 / mixed-bit files only run in ComfyUI.")
    packed = [
        k for k, v in sd.items()
        if isinstance(k, str) and k.endswith(".weight")
        and getattr(v, "dtype", None) is not None
        and not v.dtype.is_floating_point and v.dtype is not torch.int8
    ]
    if packed:
        raise RuntimeError(
            f"{LABEL} checkpoint: {len(packed)} weight(s) stored as packed "
            f"integers ({sd[packed[0]].dtype}, first: {packed[0]!r}) — a "
            "quantization this loader does not support (NVFP4 / int4 ...).")


def prepare_moss_state_dict(
    sd: Dict[str, Any],
    dtype: "Any",
    device: "Any" = None,
    quant_metadata: Any = None,
) -> Tuple[Dict[str, Any], bool]:
    """Normalize a MOSS-Image single-file state dict to the official key
    layout, in ``dtype``.

    ``device`` streams the dequant maths through an accelerator, one tensor at
    a time (CPU fallback on any device error); ``quant_metadata`` is the
    safetensors header metadata (third-party int8 converters keep the per-layer
    quant config there).

    Returns ``(state dict, source_was_quantized)`` — True for int8-ConvRot and
    fp8 sources: it drives the backend's fp8-resident storage decision.
    """
    from imference_engine.krea2.convert import (
        normalize_quantized_state_dict,
        strip_comfyui_prefix,
    )

    sd = strip_comfyui_prefix(sd, LABEL)
    reject_unsupported_quant(sd, quant_metadata)
    sd, was_quantized = normalize_quantized_state_dict(
        sd, dtype, device, quant_metadata, label=LABEL)
    if is_comfy_moss_layout(sd) or any(
            isinstance(k, str) and k.endswith(".comfy_attention.config") for k in sd):
        sd = split_fused_qkv(sd)
        logger.info("%s: ComfyUI fused q/k/v projections split (%d tensors)", LABEL, len(sd))
    return sd, was_quantized


def load_into(model: Any, sd: Dict[str, Any], *, what: str) -> None:
    """``load_state_dict(assign=True)`` that fails AT LOAD on a file that is
    not a complete MOSS-Image transformer. Unknown extra keys are reported and
    ignored (finetune tooling leaves some behind); a missing weight never is."""
    from imference_engine.krea2.convert import reject_incomplete_load

    result = model.load_state_dict(sd, assign=True, strict=False)
    if result.unexpected_keys:
        logger.warning(
            "%s: %d key(s) of %s have no counterpart in the model and were "
            "ignored (first few: %s)", LABEL, len(result.unexpected_keys), what,
            result.unexpected_keys[:5])
    # rope.bands is a derived constant the model rebuilds; every other miss is fatal.
    missing = [k for k in result.missing_keys if k != "rope.bands"]
    if missing:
        raise RuntimeError(
            f"{what} is not a complete MOSS-Image transformer: {len(missing)} "
            f"weight(s) missing (first few: {missing[:8]}). The file is likely "
            "another model family, incomplete, or in an unsupported layout.")
    rope = getattr(model, "rope", None)
    if rope is not None:  # fp32 CPU constant, whatever the file carried
        import torch
        rope.bands = rope._default_bands(torch.device("cpu"))
    reject_incomplete_load(model, what=what)

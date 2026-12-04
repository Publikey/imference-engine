"""int8 storage for linear layers (ConvRot weights, dequantized per forward).

A ComfyUI int8 "ConvRot" file stores each big linear as one signed byte per
weight: the weight is block-rotated along its input dimension (a 256-wide
regular Hadamard, which spreads outliers), then each output row is scaled so
its largest value lands on 127. Against the full-precision weights that costs
about 1% (relative error, measured on MOSS-Image, 2026-12-04).

Holding such a file in ``float8_e4m3fn`` afterwards (diffusers layerwise
casting) costs the same byte per weight but THREE times the error: float8 has
3 mantissa bits, and everything under 2^-6 falls on a fixed 0.002 grid. On a
finetune it showed as a grey haze over the whole image.

This module keeps the bytes of the file instead. ``apply_int8_storage``
re-quantizes the layers it is given with the scheme above — on weights that
came out of a ConvRot file this gives back the file's integers exactly
(checked: 100% of them) — and each layer rebuilds its weight in the compute
dtype for the time of one forward.

The rebuild runs once per layer and per forward, so its cost counts. On CUDA
it is done directly in the input's half-precision dtype (tensor cores): for a
8192x3072 layer on an RTX 4070 Laptop, 1.6 ms in bf16 against 5.1 ms in fp32,
for a weight error of 0.91% instead of 0.88% against full precision (the
quantization itself is 0.86%). fp32 maths everywhere else.

The layers stay ``nn.Linear`` instances (the class is swapped, not the
module), so peft adapters, group offload and model offload see ordinary
linears whose ``weight`` happens to be int8.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

import torch
from torch import nn
from torch.nn import functional as F

from imference_engine.minimax_h3.comfy_convert import build_hadamard, rotate_weight

logger = logging.getLogger(__name__)

GROUP_SIZE = 256


def quantize_rows(weight: torch.Tensor, group_size: int = GROUP_SIZE) -> tuple:
    """``(int8 weight, float32 scale [out, 1])`` of a 2-D weight: ConvRot with
    one scale per output row. fp32 maths."""
    rotated = rotate_weight(weight.to(torch.float32), group_size)
    scale = rotated.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.round(rotated / scale).clamp_(-127, 127).to(torch.int8)
    return q, scale


def dequantize_rows(
    q: torch.Tensor, scale: torch.Tensor, group_size: int = GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """The weight back from ``quantize_rows``: de-scale, un-rotate (the
    Hadamard is its own inverse), cast last."""
    return rotate_weight(q.to(torch.float32) * scale.to(torch.float32), group_size).to(dtype)


# The Hadamard block per (size, device, dtype): rebuilding or copying it from
# the CPU on every forward would cost a host-to-GPU copy per layer.
_HADAMARD: dict = {}

_HALF_DTYPES = (torch.bfloat16, torch.float16)


def _hadamard_on(group_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (group_size, device, dtype)
    h = _HADAMARD.get(key)
    if h is None:
        h = build_hadamard(group_size).to(device=device, dtype=dtype)
        _HADAMARD[key] = h
    return h


def rebuild_weight(
    q: torch.Tensor, scale: torch.Tensor, group_size: int, dtype: torch.dtype,
) -> torch.Tensor:
    """The weight of an int8-stored layer in ``dtype``, for one forward. Same
    result as ``dequantize_rows`` (the rotation acts on columns and the scale
    on rows, so their order is free), computed in ``dtype`` itself when that
    is a half-precision dtype on CUDA, in fp32 otherwise."""
    work = dtype if (q.is_cuda and dtype in _HALF_DTYPES) else torch.float32
    h = _hadamard_on(group_size, q.device, work)       # symmetric: its own transpose
    rotated = (q.to(work).reshape(-1, group_size) @ h).reshape(q.shape)
    return (rotated * scale.to(work)).to(dtype)


class Int8Linear(nn.Linear):
    """An ``nn.Linear`` whose ``weight`` is int8 ConvRot, with its row scales
    in the ``weight_scale`` buffer. Never constructed: ``apply_int8_storage``
    swaps the class of an existing layer."""

    int8_group_size: int = GROUP_SIZE

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 — nn.Linear's name
        dtype = input.dtype if input.dtype.is_floating_point else torch.bfloat16
        weight = rebuild_weight(self.weight, self.weight_scale, self.int8_group_size, dtype)
        bias = self.bias
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype)
        return F.linear(input, weight, bias)


def is_int8_stored(module: Any) -> bool:
    return isinstance(module, Int8Linear)


def _quantize_on(weight: torch.Tensor, group_size: int, device: Optional[Any]) -> tuple:
    """Quantize through ``device`` when one is given, back on the weight's own
    device; any device error (out of memory, lost context) falls back to CPU."""
    if device is not None:
        try:
            q, scale = quantize_rows(weight.to(device), group_size)
            return q.to(weight.device), scale.to(weight.device)
        except RuntimeError as e:
            logger.warning("int8 storage: quantizing on %s failed (%s); using the CPU", device, e)
    return quantize_rows(weight, group_size)


def apply_int8_storage(
    model: nn.Module, *, include: str, group_size: int = GROUP_SIZE,
    device: Optional[Any] = None,
) -> int:
    """Hold the linears of ``model`` whose name matches the ``include`` regex
    in int8, computing in the dtype of their input. Returns how many layers
    were converted.

    Only plain ``nn.Linear`` layers with an input width that is a multiple of
    ``group_size`` are taken; everything else (norms, embeddings, the small
    projections a ConvRot file leaves in full precision) is left as it is.
    ``device`` runs the one-off quantization on an accelerator."""
    pattern = re.compile(include)
    converted = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if type(module) is not nn.Linear or not pattern.search(name):
                continue
            if module.in_features % group_size:
                continue
            q, scale = _quantize_on(module.weight.data, group_size, device)
            module.weight = nn.Parameter(q, requires_grad=False)
            # Not persistent: the state dict keeps the keys of a plain linear.
            module.register_buffer("weight_scale", scale, persistent=False)
            module.int8_group_size = group_size
            module.__class__ = Int8Linear
            converted += 1
    return converted

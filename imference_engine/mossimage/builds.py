"""Which MOSS-Image build to run on a given machine.

Pure Python (see ``managers/builds.py``) — keep torch out of this module.
Measured on an RTX 3090 at 1024x1024, 20 steps of CFG, diffusers 0.43.0,
VAE in bf16 (2026-11-25):

==========  ====================  =======  =======  =========  =========
build       transformer           encoder  offload  peak VRAM  reserved
==========  ====================  =======  =======  =========  =========
quality     bf16 file             fp8      none     21.9 GB    22.5 GB
balanced    int8 file, fp8-held   fp8      none     16.8 GB    17.6 GB
offload     int8 file, fp8-held   fp8      model     9.5 GB     9.6 GB
minimal     int8 file, fp8-held   fp8      group     2.4 GB     5.8 GB
==========  ====================  =======  =======  =========  =========

Why these:

- The Qwen3.5-9B encoder is the big component: 16.8 GB in bf16, more than the
  transformer (10.2 GB). bf16 + bf16 does not fit 24 GB resident, so every
  CUDA build stores the encoder in fp8 (about 9.5 GB with its bf16 token
  embedding).
- "int8 file" is the Comfy-Org int8-ConvRot transformer (5.4 GB to download
  instead of 10.2 GB), dequantized at load and held in float8 (about 5.1 GB).
  Against the bf16 reference the int8 file alone is close (31 dB, the same as
  the fp8 encoder's own effect); holding it in float8 moves details further
  (24 dB) without a visible quality change on the test prompts.
- The bf16 transformer resident (21.9 GB peak, 20.9 GiB reserved) leaves too
  little on a 24 GiB card once a desktop session and a larger canvas are
  counted, so it is reserved for 32 GB cards; 24 GB cards get ``balanced``.
- Group offload costs little here (+7% per image): the model is compute-bound.

No CUDA: plain bf16 weights (float8 storage needs CUDA kernels).
"""
from __future__ import annotations

from typing import Optional

from imference_engine.managers import builds as _builds
from imference_engine.managers.builds import AUTO, ModelBuild

__all__ = ["AUTO", "BUILDS", "FALLBACK", "TURBO_BUILDS", "TURBO_FALLBACK", "build_named",
           "recommend_build", "recommend_turbo_build"]

COMFY_REPO = "Comfy-Org/MOSS-Image"
BF16_FILE = "diffusion_models/moss_image_sft_bf16.safetensors"
INT8_FILE = "diffusion_models/moss_image_sft_int8_convrot.safetensors"

# Ordered best-first; the first build whose min_vram_gb fits wins. Floors sit
# above the measured RESERVED memory, plus what a desktop session holds on the
# card and the growth of a larger canvas.
BUILDS: tuple = (
    ModelBuild("quality", COMFY_REPO, BF16_FILE, "fp8", None, 30.0, 21.9,
               "bf16 transformer + fp8 encoder, all resident", transformer="bf16"),
    ModelBuild("balanced", COMFY_REPO, INT8_FILE, "fp8", None, 20.0, 16.8,
               "int8 file held in fp8 + fp8 encoder, all resident", transformer="fp8"),
    ModelBuild("offload", COMFY_REPO, INT8_FILE, "fp8", "model", 11.0, 9.5,
               "int8 file held in fp8 + fp8 encoder, model offload", transformer="fp8"),
    ModelBuild("minimal", COMFY_REPO, INT8_FILE, "fp8", "group", 0.0, 2.4,
               "int8 file held in fp8 + fp8 encoder, group offload", transformer="fp8"),
)

# No CUDA (CPU / Apple MPS) or unknown VRAM: float8 storage needs CUDA kernels,
# so stay on plain bf16 weights (10.2 GB transformer + 16.8 GB encoder).
FALLBACK = ModelBuild("bf16", COMFY_REPO, BF16_FILE, "bf16", None, 0.0, 27.0,
                      "no CUDA VRAM reading: plain bf16 weights", transformer="bf16")


# --- Turbo (backend "moss-image-turbo"): SFT with lodestones' 8-step DMD LoRA
# merged in, int8 ConvRot — a drop-in for INT8_FILE (same tensors, same format,
# same footprint: 16.8 GB peak resident, measured 2026-11-25). There is no bf16
# turbo file, so the top tier is the int8 file too. The floors and offload
# modes are those of BUILDS on purpose: a launcher that asks recommend_build()
# for the offload mode gets the right one for both backends.
TURBO_REPO = "Spectrallic/MOSS-Image-SFT-8step-DMD-int8-convrot"
TURBO_FILE = "moss_image_sft_8stepdmd_int8_convrot.safetensors"

TURBO_BUILDS: tuple = (
    ModelBuild("balanced", TURBO_REPO, TURBO_FILE, "fp8", None, 20.0, 16.8,
               "8-step int8 file held in fp8 + fp8 encoder, all resident", transformer="fp8"),
    ModelBuild("offload", TURBO_REPO, TURBO_FILE, "fp8", "model", 11.0, 9.5,
               "8-step int8 file held in fp8 + fp8 encoder, model offload", transformer="fp8"),
    ModelBuild("minimal", TURBO_REPO, TURBO_FILE, "fp8", "group", 0.0, 2.4,
               "8-step int8 file held in fp8 + fp8 encoder, group offload", transformer="fp8"),
)

# No CUDA: the same file, dequantized to bf16 (float8 storage needs CUDA kernels).
TURBO_FALLBACK = ModelBuild("bf16", TURBO_REPO, TURBO_FILE, "bf16", None, 0.0, 27.0,
                            "no CUDA VRAM reading: 8-step int8 file dequantized to bf16",
                            transformer="bf16")


def build_named(name: str) -> ModelBuild:
    return _builds.build_named(BUILDS, name)


def recommend_build(vram_gb: Optional[float]) -> ModelBuild:
    """The best build for a card with ``vram_gb`` GiB of TOTAL VRAM (``None`` =
    no CUDA reading -> plain bf16). See ``managers.builds.pick_build``."""
    return _builds.pick_build(BUILDS, vram_gb, FALLBACK)


def recommend_turbo_build(vram_gb: Optional[float]) -> ModelBuild:
    """The 8-step build for a card with ``vram_gb`` GiB of TOTAL VRAM."""
    return _builds.pick_build(TURBO_BUILDS, vram_gb, TURBO_FALLBACK)

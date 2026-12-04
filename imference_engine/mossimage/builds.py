"""Which MOSS-Image build to run on a given machine.

Pure Python (see ``managers/builds.py``) — keep torch out of this module.
Measured on an RTX 3090 at 1024x1024, 20 steps of CFG, diffusers 0.43.0,
VAE in bf16 (2026-11-25):

==========  ====================  =======  =======  =========  =========
build       transformer           encoder  offload  peak VRAM  reserved
==========  ====================  =======  =======  =========  =========
quality     bf16 file             fp8      none     21.9 GB    22.5 GB
balanced    int8 file             fp8      none     16.8 GB    17.6 GB
offload     int8 file             fp8      model     9.5 GB     9.6 GB
minimal     int8 file             fp8      group     2.4 GB     5.8 GB
==========  ====================  =======  =======  =========  =========

The three int8 rows were measured with the file held in FLOAT8, the storage of
0.8.0. It is now held in int8 (``core/int8.py``): the same byte per weight for
the block linears, while the text embedder and the modulation tables (about
0.3B parameters) stay bf16, so expect about 0.3 GB more. Re-measured for group
offload only (RTX 4070 Laptop 8 GB, 2026-12-04): 6.4 s per step against 7.1 s
in float8, peak 2184 MB against 2178 MB. Resident and model offload: NOT
re-measured yet.

Why these:

- The Qwen3.5-9B encoder is the big component: 16.8 GB in bf16, more than the
  transformer (10.2 GB). bf16 + bf16 does not fit 24 GB resident, so every
  CUDA build stores the encoder in fp8 (about 9.5 GB with its bf16 token
  embedding).
- "int8 file" is the Comfy-Org int8-ConvRot transformer (5.4 GB to download
  instead of 10.2 GB), held in memory as it is on disk (about 5.4 GB).
  Against the bf16 reference the int8 file is close (31 dB, the same as the
  fp8 encoder's own effect). Up to 0.8.0 it was re-stored in float8, which
  triples the weight error (3% against 1%) for the same size: 24 dB on the
  official model, and a grey haze over the image on some finetunes
  (2026-12-04) — hence int8.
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

__all__ = ["AUTO", "BUILDS", "FALLBACK", "build_named", "recommend_build"]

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
               "int8 file + fp8 encoder, all resident", transformer="int8"),
    ModelBuild("offload", COMFY_REPO, INT8_FILE, "fp8", "model", 11.0, 9.5,
               "int8 file + fp8 encoder, model offload", transformer="int8"),
    ModelBuild("minimal", COMFY_REPO, INT8_FILE, "fp8", "group", 0.0, 2.4,
               "int8 file + fp8 encoder, group offload", transformer="int8"),
)

# No CUDA (CPU / Apple MPS) or unknown VRAM: the encoder's float8 storage needs
# CUDA kernels, so stay on plain bf16 weights (10.2 GB transformer + 16.8 GB encoder).
FALLBACK = ModelBuild("bf16", COMFY_REPO, BF16_FILE, "bf16", None, 0.0, 27.0,
                      "no CUDA VRAM reading: plain bf16 weights", transformer="bf16")


def build_named(name: str) -> ModelBuild:
    return _builds.build_named(BUILDS, name)


def recommend_build(vram_gb: Optional[float]) -> ModelBuild:
    """The best build for a card with ``vram_gb`` GiB of TOTAL VRAM (``None`` =
    no CUDA reading -> plain bf16). See ``managers.builds.pick_build``."""
    return _builds.pick_build(BUILDS, vram_gb, FALLBACK)

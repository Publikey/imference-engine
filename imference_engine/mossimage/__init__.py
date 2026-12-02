"""MOSS-Image sub-package — OpenMOSS / MOSI.AI's 5B text-to-image model (Apache-2.0).

Parallel to ``imference_engine.krea2`` / ``.ernieimage``: the backend, the
vendored pipeline (MOSS-Image is not in diffusers), the ComfyUI single-file
normalization and the per-machine build table. Text-to-image only.
"""
from imference_engine.mossimage.backend import MossImageBackend
from imference_engine.mossimage.builds import (
    AUTO,
    BUILDS,
    build_named,
    recommend_build,
)

__all__ = ["AUTO", "BUILDS", "MossImageBackend", "build_named", "recommend_build"]

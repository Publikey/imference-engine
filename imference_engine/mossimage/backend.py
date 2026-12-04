"""MOSS-Image backend — OpenMOSS / MOSI.AI's 5B text-to-image DiT (Apache-2.0).

Own sub-package parallel to ``imference_engine.krea2`` / ``.ernieimage``.
MOSS-Image pairs a 5B single-stream transformer (42 blocks, width 3072) with a
**Qwen3.5-9B** text encoder (``Qwen3_5Model``, last hidden state, prompts up
to 4096 tokens) and the **FLUX.2 VAE** with the small decoder
(``AutoencoderKLFlux2``). Weights, code, encoder and VAE are all Apache-2.0
and ungated. Two checkpoints share the architecture: **SFT** (the default
here) and **Base**.

MOSS-Image is NOT in diffusers: upstream ships one pipeline file loaded with
``trust_remote_code``. That file is vendored as ``mossimage/pipeline.py`` and
the pipeline is assembled by hand from the base tree's components — no code is
ever executed from a model repository or from the CDN mirror.

Undistilled: 50 steps, CFG 3 with block 22 skipped in the negative branch, an
empty negative prompt, flow shift 5. **Text-to-image only** (no img2img / edit
pipeline upstream).

LoRAs: upstream has no loader, so ``mossimage/engine_pipeline.py`` adds one on
the transformer (peft, never fused). ``mossimage/lora_convert.py`` reads the
three key layouts in circulation, including kohya files with fused q/k/v. The
upstream EDIT LoRA is refused (it needs a reference-image pipeline).

Weights (``weights_path``):

- ``"auto"`` — the build picked for this machine by ``builds.recommend_build``,
  fetched into the flat offline tree from ``IMAGE_MODEL_CDN`` (or HuggingFace);
- a transformer-only ``.safetensors`` in ComfyUI's layout — the Comfy-Org
  repackage and the civitai finetunes: int8 "ConvRot", fp8 (scaled or plain)
  or bf16. Normalized in memory by ``mossimage/convert.py``; nothing is
  rewritten on disk;
- a diffusers repo id / directory — transformer from ``transformer/``.

Text encoder, tokenizer, VAE and scheduler config always come from the base
tree (``base_model``, default ``OpenMOSS-Team/MOSS-Image-SFT``).

Residency knobs:

- ``MOSS_IMAGE_STORAGE`` = auto | int8 | bf16 | fp8: how the transformer is
  held. ``int8`` keeps the block linears as int8 ConvRot (~5 GB instead of
  ~10 GB), rebuilt in bf16 for each forward — the same bytes as an int8 file,
  so nothing is lost against it. ``auto`` picks it for a source that was
  quantized on disk, on CUDA, and bf16 otherwise. ``fp8`` is the float8
  storage used up to 0.8.0: same size, three times the weight error (a grey
  haze on some finetunes) — kept for comparison only. The older
  ``MOSS_IMAGE_FP8_STORAGE`` = 1 | 0 is still read when this one is unset
  (1 = fp8, 0 = bf16).
- ``MOSS_IMAGE_ENCODER`` = auto | bf16 | fp8: the encoder is the big component
  (16.8 GB in bf16); ``fp8`` stores it in float8 (~8.5 GB), ``auto`` follows
  the VRAM table of ``builds.py``.
- ``MOSS_IMAGE_VAE`` = bf16 (default) | fp32: decode dtype. Upstream uses
  fp32, which doubles the decode's memory for an invisible difference (see
  ``vae_setting``).

``backend_options``: ``shift`` (flow shift, default 5.0),
``uncond_skip_layers`` (list of block indices, default ``[22]``; ``[]``
disables it), ``slg_layers`` / ``slg_scale`` / ``slg_start`` / ``slg_stop``
(optional positive-branch skip-layer guidance), ``max_sequence_length``.
The scheduler name is ignored.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, ClassVar, Optional

from imference_engine.catalog.defaults import GenerationDefaults
from imference_engine.mossimage.builds import AUTO, recommend_build
from imference_engine.pipelines.base import PipelineBackend

logger = logging.getLogger(__name__)

DEFAULT_BASE = "OpenMOSS-Team/MOSS-Image-SFT"

# Encoder modules left in bf16 under fp8 storage: the token embedding and the
# norms (core/fp8.py defaults), plus ``conv1d`` — Qwen3.5's linear-attention
# layers pass that weight straight to ``F.conv1d``, bypassing the module (and
# the casting hook with it): in float8 the first prompt dies with
# "conv_depthwise2d_forward_cuda not implemented for Float8_e4m3fn".
_ENCODER_BF16_MODULES = ("embed_tokens", "norm", "conv1d")

# The layers an int8 ConvRot file quantizes: the four projections of each main
# block. The text embedder, the time embedding and the modulation tables stay
# in full precision there, and here.
_INT8_LAYERS = "^layers[.][0-9]+[.]proj[.]"

# Few-step checkpoints announce themselves in their file name only — nothing in
# the weights tells a merged distillation from the 50-step model. "8steps",
# "4-step", "8stepdmd"...: a step count of 16 or less; "turbo" / "dmd" /
# "lightning" without a count: the 8-step DMD merge everyone ships.
_STEP_COUNT = re.compile(r"(?<![0-9])(\d{1,2})[-_ ]?steps?(?![a-z]*[0-9])", re.IGNORECASE)
_FEW_STEP_WORDS = re.compile(r"turbo|dmd|lightning", re.IGNORECASE)
_FEW_STEP_MAX = 16

# pipe(...) options a request may set through backend_options.
_LAYER_OPTIONS = ("uncond_skip_layers", "slg_layers")
_FLOAT_OPTIONS = ("slg_scale", "slg_start", "slg_stop")


def encoder_setting() -> str:
    """``MOSS_IMAGE_ENCODER``: auto (default) | bf16 | fp8."""
    v = os.environ.get("MOSS_IMAGE_ENCODER", "auto").strip().lower()
    return v if v in ("bf16", "fp8") else "auto"


def storage_setting() -> str:
    """``MOSS_IMAGE_STORAGE``: auto (default) | int8 | bf16 | fp8. Unset, the
    older ``MOSS_IMAGE_FP8_STORAGE`` still decides (1 = fp8, 0 = bf16)."""
    v = os.environ.get("MOSS_IMAGE_STORAGE", "").strip().lower()
    if v in ("int8", "bf16", "fp8"):
        return v
    legacy = os.environ.get("MOSS_IMAGE_FP8_STORAGE", "").strip().lower()
    if legacy in ("1", "true", "yes"):
        return "fp8"
    if legacy in ("0", "false", "no"):
        return "bf16"
    return "auto"


def vae_setting() -> str:
    """``MOSS_IMAGE_VAE``: bf16 (default) | fp32.

    Upstream decodes in fp32. Measured on the release VAE (2026-11-25): the
    fp32 decode allocates 3.9 GiB at 1024x1024 and 8.9 GiB at 1536x1536, bf16
    half of that, for a 56.7 dB difference (at most 2 levels on any pixel).
    The decode is the VRAM peak of every resident build, so bf16 is the
    default here; fp32 restores upstream's behavior exactly."""
    v = os.environ.get("MOSS_IMAGE_VAE", "bf16").strip().lower()
    return "fp32" if v in ("fp32", "float32") else "bf16"


def follow_inputs_with_functional_convs(text_encoder: Any) -> int:
    """Make the encoder's ``conv1d`` weights follow their inputs' device.

    Qwen3.5's linear-attention layers never CALL ``self.conv1d``: they hand its
    weight to ``F.conv1d``. Offload hooks sit on a module's forward, so under
    group offload (leaf level) nothing ever moves that weight to the GPU and
    the first prompt fails with "tensors on cuda:0 and cpu". A pre-forward hook
    on the parent layer moves the (tiny) conv next to the incoming activations;
    it then stays there. No-op when everything already shares a device.
    Returns the number of layers hooked."""
    import torch

    def _follow(module: Any, args: tuple, kwargs: dict) -> None:
        x = next((a for a in (*args, *kwargs.values()) if torch.is_tensor(a)), None)
        conv = module.conv1d
        if x is not None and conv.weight.device != x.device:
            conv.to(x.device)

    hooked = 0
    for module in text_encoder.modules():
        if isinstance(getattr(module, "conv1d", None), torch.nn.Conv1d):
            module.register_forward_pre_hook(_follow, with_kwargs=True)
            hooked += 1
    return hooked


def _vram_gb() -> Optional[float]:
    """Total VRAM of the current CUDA device in GiB, None without CUDA."""
    from imference_engine.managers.builds import cuda_vram_gb
    return cuda_vram_gb()


class MossImageBackend(PipelineBackend):
    """Backend for MOSS-Image (SFT / Base) checkpoints."""

    engine: ClassVar[str] = "moss-image"

    # User LoRAs through MossImageEnginePipeline.load_lora_weights (transformer
    # only). The adapter is put in bf16 whatever the storage of the layer it
    # wraps (MossImageEnginePipeline._restore_exact_adapter).
    supports_loras = True

    # Shared components from the base repo. The transformer is CONFIG-ONLY (its
    # weights come from the checkpoint). The repo's pipeline_moss_image.py
    # copies are deliberately not pulled: the engine runs its vendored module.
    BASE_PATTERNS: ClassVar[list] = [
        "model_index.json", "scheduler/scheduler_config.json",
        "tokenizer/*", "text_encoder/*",
        "vae/*.json", "vae/*.safetensors",
        "transformer/config.json",
        # Apache-2.0 text, mirrored with the weights it covers.
        "LICENSE",
    ]
    # weights_path = a diffusers repo: the same plus the transformer weights.
    REPO_PATTERNS: ClassVar[list] = [
        *BASE_PATTERNS, "transformer/*.safetensors", "transformer/*.json"]

    def __init__(
        self, *, cache_dir: Optional[str] = None, cdn_base: Optional[str] = None
    ) -> None:
        self._cache_dir = cache_dir
        self._cdn_base = cdn_base
        # Per-request pipe(...) extras from backend_options. Set in
        # apply_scheduler (the hook that receives backend_options) and read in
        # build_inference_kwargs right after — the Engine is single-threaded.
        self._call_options: dict = {}

    def engine_defaults(self) -> GenerationDefaults:
        # Upstream's sampling table (SFT and Base): undistilled, true CFG.
        return GenerationDefaults(guidance_scale=3.0, num_steps=50)

    def weights_defaults(self, weights_path: str) -> Optional[GenerationDefaults]:
        """The recipe of a few-step checkpoint, read off its FILE NAME, for a
        model registered without defaults (a catalog row always wins).

        Community files with the distillation merged in run at CFG 1 in a
        handful of steps; at the engine's 50 steps / CFG 3 they burn, and a
        plain checkpoint at 8 steps / CFG 1 renders mush — so a wrong guess is
        costly either way. Only an explicit marker counts: a step count of 16
        or less ("8steps", "4-step") gives that count, "turbo" / "dmd" /
        "lightning" alone gives 8. Anything else (``auto``, a repo id, a
        "50steps" file) returns None: the engine defaults apply."""
        name = os.path.basename(weights_path.replace("\\", "/"))
        if not name.lower().endswith(".safetensors"):
            return None
        m = _STEP_COUNT.search(name)
        if m:
            steps = int(m.group(1))
            if 1 <= steps <= _FEW_STEP_MAX:
                return GenerationDefaults(num_steps=steps, guidance_scale=1.0)
            return None
        if _FEW_STEP_WORDS.search(name):
            return GenerationDefaults(num_steps=8, guidance_scale=1.0)
        return None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def resolve_weights(self, weights_path: str) -> str:
        """``"auto"`` -> the local path of the build recommended for this
        machine (downloaded on first use); anything else is returned as is."""
        if weights_path != AUTO:
            return weights_path
        from imference_engine.runtime.offline import fetch

        build = recommend_build(_vram_gb())
        logger.info("MOSS-Image auto build: %s (%s)", build.name, build.reason)
        if build.offload:
            # Offload is the Engine's RuntimeConfig, not the backend's: say what
            # this build was measured with so a resident run that OOMs is obvious.
            logger.info(
                "MOSS-Image build %r expects RuntimeConfig(enable_offload=True, "
                "offload_mode=%r) on this card", build.name, build.offload)
        return fetch(build.repo, build.filename, self._cdn_base, self._cache_dir, namespace="image")

    def load_pipeline(
        self, *, local_path: str, base_model: Optional[str] = None
    ) -> Any:
        import torch
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoModel, AutoTokenizer

        from imference_engine.mossimage.engine_pipeline import (
            MossImageEnginePipeline,
            MossImageTransformer,
        )
        from imference_engine.runtime.offline import local_repo_dir

        base_repo = base_model or DEFAULT_BASE
        local_path = self.resolve_weights(local_path)
        lower = local_path.lower()
        is_file = not os.path.isdir(local_path)

        if is_file and lower.endswith(".gguf"):
            raise ValueError(
                "MOSS-Image GGUF files are not supported yet. Use a .safetensors "
                "(ComfyUI int8-ConvRot / fp8 / bf16) or weights_path='auto'.")
        if is_file and lower.endswith(".safetensors"):
            base_dir = base_repo if os.path.isdir(base_repo) else local_repo_dir(
                base_repo, self.BASE_PATTERNS, self._cache_dir, namespace="image",
                cdn_base=self._cdn_base)
            logger.info(f"Loading MOSS-Image shared components from {base_dir} (base={base_repo})")
            transformer = self._load_single_file(local_path, os.path.join(base_dir, "transformer"))
        else:
            base_dir = local_path if not is_file else local_repo_dir(
                local_path, self.REPO_PATTERNS, self._cache_dir, namespace="image",
                cdn_base=self._cdn_base)
            logger.info(f"Loading MOSS-Image pipeline from {base_dir}")
            transformer = MossImageTransformer.from_pretrained(
                base_dir, subfolder="transformer", local_files_only=True,
                torch_dtype=torch.bfloat16)
            self._apply_storage(transformer, source_was_quantized=False)

        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(base_dir, "tokenizer"), local_files_only=True)
        text_encoder = AutoModel.from_pretrained(
            os.path.join(base_dir, "text_encoder"), local_files_only=True,
            dtype=torch.bfloat16).eval()
        follow_inputs_with_functional_convs(text_encoder)
        if self._resolve_encoder_mode() == "fp8":
            from imference_engine.core.fp8 import apply_fp8_storage
            apply_fp8_storage(text_encoder, keep=_ENCODER_BF16_MODULES)
            logger.info("MOSS-Image text encoder: fp8-resident storage enabled")
        vae_dtype = torch.float32 if vae_setting() == "fp32" else torch.bfloat16
        vae = AutoencoderKLFlux2.from_pretrained(
            os.path.join(base_dir, "vae"), local_files_only=True,
            torch_dtype=vae_dtype).eval()
        return MossImageEnginePipeline(
            transformer.eval(), self._make_scheduler(base_dir), text_encoder, tokenizer, vae)

    def _load_single_file(self, path: str, cfg_dir: str) -> Any:
        """Transformer from a ComfyUI-layout single file (int8-ConvRot / fp8 /
        bf16), normalized in memory by ``mossimage/convert.py``."""
        import accelerate
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file

        from imference_engine.mossimage.convert import (
            MOSS_TRANSFORMER_CONFIG,
            load_into,
            prepare_moss_state_dict,
        )
        from imference_engine.mossimage.engine_pipeline import MossImageTransformer

        logger.info(f"Loading MOSS-Image transformer from {path}")
        # Third-party int8 converters keep the quant config in the file header,
        # which load_file drops — read it separately.
        with safe_open(path, framework="pt") as f:
            quant_metadata = f.metadata()
        sd = load_file(path)
        dequant_device = "cuda" if torch.cuda.is_available() else None
        sd, source_was_quantized = prepare_moss_state_dict(
            sd, torch.bfloat16, device=dequant_device, quant_metadata=quant_metadata)

        if os.path.isfile(os.path.join(cfg_dir, "config.json")):
            cfg = MossImageTransformer.load_config(cfg_dir, local_files_only=True)
        else:  # bare fallback — BASE_PATTERNS normally guarantees the config
            cfg = dict(MOSS_TRANSFORMER_CONFIG)
        with accelerate.init_empty_weights():
            transformer = MossImageTransformer.from_config(cfg)
        load_into(transformer, sd, what=f"MOSS-Image single file {os.path.basename(path)!r}")
        del sd
        self._apply_storage(transformer, source_was_quantized)
        return transformer

    def _apply_storage(self, transformer: Any, source_was_quantized: bool) -> None:
        """Hold the transformer the way ``_resolve_storage`` says: int8 ConvRot
        or float8 (~5 GB resident instead of ~10 GB), or bf16 as loaded. The
        vendored transformer reads its activation dtype from the norm weights,
        which neither storage touches."""
        import torch

        mode = self._resolve_storage(source_was_quantized)
        if mode == "int8":
            from imference_engine.core.int8 import apply_int8_storage
            device = "cuda" if torch.cuda.is_available() else None
            n = apply_int8_storage(transformer, include=_INT8_LAYERS, device=device)
            logger.info(
                "MOSS-Image transformer: int8-resident storage enabled "
                "(%d linears in int8 ConvRot, compute=bfloat16)", n)
        elif mode == "fp8":
            try:
                transformer.enable_layerwise_casting(
                    storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
                logger.info(
                    "MOSS-Image transformer: fp8-resident storage enabled "
                    "(storage=float8_e4m3fn, compute=bfloat16)")
            except Exception as e:  # noqa: BLE001 — bf16 fallback beats a hard fail
                logger.warning(f"MOSS-Image fp8-resident storage unavailable ({e}); staying bf16")

    @staticmethod
    def _resolve_storage(source_was_quantized: bool) -> str:
        """int8 | fp8 | bf16. An explicit ``MOSS_IMAGE_STORAGE`` (or the legacy
        ``MOSS_IMAGE_FP8_STORAGE``) wins; auto = int8 for a source quantized on
        disk (int8-ConvRot or fp8: the small-footprint choice already) on
        CUDA, bf16 otherwise."""
        import torch

        setting = storage_setting()
        if setting != "auto":
            return setting
        return "int8" if source_was_quantized and torch.cuda.is_available() else "bf16"

    @staticmethod
    def _resolve_encoder_mode() -> str:
        """bf16 | fp8. auto asks the build table for this machine's VRAM; fp8
        storage needs CUDA (float8 kernels), so anything else stays bf16."""
        vram = _vram_gb()
        if vram is None:
            return "bf16"
        setting = encoder_setting()
        return setting if setting != "auto" else recommend_build(vram).encoder

    @staticmethod
    def _scheduler_config(base_dir: str) -> dict:
        """shift / training_shift / num_train_timesteps from the base tree. The
        file also lists FlowMatchEuler fields the MOSS scheduler does not take."""
        path = os.path.join(base_dir, "scheduler", "scheduler_config.json")
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            return {}
        return {k: raw[k] for k in ("num_train_timesteps", "shift", "training_shift") if k in raw}

    def _make_scheduler(self, base_dir: str) -> Any:
        from imference_engine.mossimage.pipeline import MOSSImageScheduler
        return MOSSImageScheduler(**self._scheduler_config(base_dir))

    def prefetch_base(self, base_model: Optional[str] = None) -> None:
        from imference_engine.runtime.offline import local_repo_dir

        base_repo = base_model or DEFAULT_BASE
        if os.path.isdir(base_repo):
            return
        local_repo_dir(base_repo, self.BASE_PATTERNS, self._cache_dir,
                       namespace="image", cdn_base=self._cdn_base)
        logger.info("MOSS-Image base-components warmed (base=%s)", base_repo)

    # ------------------------------------------------------------------
    # Img2img — unsupported (upstream ships a text-to-image pipeline only)
    # ------------------------------------------------------------------

    def make_img2img(self, t2i_pipe: Any) -> Any:
        raise NotImplementedError(
            "MOSS-Image has no img2img / edit pipeline (text-to-image only). "
            "Call generate() without source_image."
        )

    def get_compute_module(self, pipe: Any) -> Any:
        return pipe.transformer

    # ------------------------------------------------------------------
    # Prompts / scheduler / inference kwargs
    # ------------------------------------------------------------------

    def encode_prompts(
        self, pipe: Any, prompt: str, negative_prompt: Optional[str]
    ) -> dict:
        # Raw strings: the pipeline applies the Qwen chat template and encodes
        # each prompt unpadded (up to 4096 tokens; JSON layout prompts pass as
        # is). The pipeline wants a string for the negative — upstream's
        # default is the empty one. It only acts when guidance_scale != 1.
        return {"prompt": prompt, "negative_prompt": negative_prompt or ""}

    def apply_scheduler(
        self, pipe: Any, scheduler: Optional[str], **kwargs: Any
    ) -> None:
        """MOSS-Image's own flow-matching Euler schedule (shift 5.0 from the
        base tree). The ``scheduler`` name is ignored; a ``shift``
        backend_option overrides the shift for this request and the default is
        restored on the next one. Also records the per-request guidance
        options for ``build_inference_kwargs``."""
        self._call_options = {}
        for key in _LAYER_OPTIONS:
            if kwargs.get(key) is not None:
                self._call_options[key] = [int(i) for i in kwargs[key]]
        for key in _FLOAT_OPTIONS:
            if kwargs.get(key) is not None:
                self._call_options[key] = float(kwargs[key])
        if kwargs.get("max_sequence_length") is not None:
            self._call_options["max_sequence_length"] = int(kwargs["max_sequence_length"])

        default = getattr(pipe, "_imference_default_scheduler", None)
        if default is None:
            default = pipe.scheduler
            pipe._imference_default_scheduler = default
        shift = kwargs.get("shift")
        if shift is None:
            pipe.scheduler = default
            return
        pipe.scheduler = type(default)(
            num_train_timesteps=default.config.num_train_timesteps,
            shift=float(shift), training_shift=default.config.training_shift)
        logger.info(f"MOSS-Image scheduler: shift={shift}")

    def build_inference_kwargs(
        self,
        *,
        width: int,
        height: int,
        num_steps: int,
        guidance_scale: float,
        clip_skip: Optional[int],  # noqa: ARG002 — no clip_skip
        chunk_size: int,
        generator: Any,
        image: Any = None,  # noqa: ARG002 — img2img unsupported (make_img2img raises)
        strength: float = 0.75,  # noqa: ARG002
    ) -> dict:
        # The pipeline refuses sizes that are not multiples of 16 (VAE x8 and a
        # 2x2 latent patch); floor them like the diffusers FLUX pipelines do.
        w, h = max(16, width // 16 * 16), max(16, height // 16 * 16)
        if (w, h) != (width, height):
            logger.warning(
                "MOSS-Image needs sizes in multiples of 16: %dx%d -> %dx%d",
                width, height, w, h)
        return {
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "width": w,
            "height": h,
            "generator": generator,
            "num_images_per_prompt": chunk_size,
            **self._call_options,
        }

    def make_generator(self, seed: int, device: str) -> Any:
        import torch
        try:
            return torch.Generator(device=device).manual_seed(seed)
        except (RuntimeError, ValueError) as e:
            logger.warning(
                f"Generator on device={device} failed ({e}); falling back to CPU"
            )
            return torch.Generator().manual_seed(seed)

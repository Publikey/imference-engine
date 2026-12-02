"""No-torch assertions on the MOSS-Image backend: engine defaults, the offline
base-component patterns (no remote pipeline code), inference kwargs, the
per-request options, the scheduler shift override, the build table and
registration."""
from __future__ import annotations

import pytest

from imference_engine.mossimage import (
    AUTO,
    BUILDS,
    MossImageBackend,
    build_named,
    recommend_build,
)


def test_engine_key():
    assert MossImageBackend.engine == "moss-image"


def test_engine_defaults_are_the_upstream_sampling_table():
    d = MossImageBackend().engine_defaults()
    assert d.num_steps == 50
    assert d.guidance_scale == 3.0
    assert d.scheduler is None and d.backend_options == {}


def test_base_patterns_pull_no_code_and_no_transformer_weights():
    pats = MossImageBackend.BASE_PATTERNS
    for p in ("model_index.json", "scheduler/scheduler_config.json", "tokenizer/*",
              "text_encoder/*", "transformer/config.json", "LICENSE"):
        assert p in pats
    # The repos ship pipeline_moss_image.py at the root and in scheduler/ and
    # transformer/: the engine runs its vendored module, never those files.
    for pats in (MossImageBackend.BASE_PATTERNS, MossImageBackend.REPO_PATTERNS):
        assert not any(p.endswith(".py") for p in pats)
        assert not any(p.rstrip("/").endswith("/*") and p.split("/")[0] in (
            "scheduler", "transformer", "vae") for p in pats), pats
        assert "*" not in pats
    assert not any(p.startswith("transformer/") and "safetensors" in p
                   for p in MossImageBackend.BASE_PATTERNS)
    assert "transformer/*.safetensors" in MossImageBackend.REPO_PATTERNS


def test_encode_prompts_always_sends_a_string_negative():
    be = MossImageBackend()
    assert be.encode_prompts(None, "a cat", None) == {"prompt": "a cat", "negative_prompt": ""}
    assert be.encode_prompts(None, "a cat", "blurry") == {
        "prompt": "a cat", "negative_prompt": "blurry"}


def test_build_inference_kwargs():
    be = MossImageBackend()
    kw = be.build_inference_kwargs(
        width=1280, height=720, num_steps=50, guidance_scale=3.0,
        clip_skip=None, chunk_size=2, generator=None)
    assert kw == {"num_inference_steps": 50, "guidance_scale": 3.0, "width": 1280,
                  "height": 720, "generator": None, "num_images_per_prompt": 2}


def test_sizes_are_floored_to_multiples_of_16():
    kw = MossImageBackend().build_inference_kwargs(
        width=1000, height=1023, num_steps=1, guidance_scale=1.0,
        clip_skip=None, chunk_size=1, generator=None)
    assert (kw["width"], kw["height"]) == (992, 1008)


def test_img2img_is_refused():
    with pytest.raises(NotImplementedError):
        MossImageBackend().make_img2img(object())


class _Config:
    num_train_timesteps = 1000
    shift = 5.0
    training_shift = 1.0


class _Scheduler:
    def __init__(self, num_train_timesteps=1000, shift=5.0, training_shift=1.0):
        self.config = _Config()
        self.config.shift = shift


class _Pipe:
    def __init__(self):
        self.scheduler = _Scheduler()


def test_request_options_reach_the_call_and_do_not_leak():
    be, pipe = MossImageBackend(), _Pipe()
    be.apply_scheduler(pipe, None, uncond_skip_layers=[], slg_layers=(24,), slg_scale="3",
                       max_sequence_length=1024, unknown_option=1)
    kw = be.build_inference_kwargs(
        width=1024, height=1024, num_steps=50, guidance_scale=3.0,
        clip_skip=None, chunk_size=1, generator=None)
    assert kw["uncond_skip_layers"] == [] and kw["slg_layers"] == [24]
    assert kw["slg_scale"] == 3.0 and kw["max_sequence_length"] == 1024
    assert "unknown_option" not in kw
    be.apply_scheduler(pipe, None)                         # next request, no options
    kw = be.build_inference_kwargs(
        width=1024, height=1024, num_steps=50, guidance_scale=3.0,
        clip_skip=None, chunk_size=1, generator=None)
    assert "uncond_skip_layers" not in kw and "slg_layers" not in kw


def test_shift_override_is_per_request():
    be, pipe = MossImageBackend(), _Pipe()
    base = pipe.scheduler
    be.apply_scheduler(pipe, "euler_a")                    # name ignored
    assert pipe.scheduler is base
    be.apply_scheduler(pipe, None, shift=3)
    assert pipe.scheduler is not base and pipe.scheduler.config.shift == 3.0
    be.apply_scheduler(pipe, None)
    assert pipe.scheduler is base


def test_scheduler_config_keeps_only_the_moss_fields(tmp_path):
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text(
        '{"_class_name": "MOSSImageScheduler", "shift": 5.0, "training_shift": 1.0,'
        ' "num_train_timesteps": 1000, "use_dynamic_shifting": false, "max_shift": 1.15}',
        encoding="utf-8")
    assert MossImageBackend._scheduler_config(str(tmp_path)) == {
        "num_train_timesteps": 1000, "shift": 5.0, "training_shift": 1.0}
    assert MossImageBackend._scheduler_config(str(tmp_path / "missing")) == {}


def test_gguf_is_refused_with_a_clear_message(tmp_path):
    f = tmp_path / "moss.gguf"
    f.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="GGUF"):
        MossImageBackend().load_pipeline(local_path=str(f), base_model=str(tmp_path))


@pytest.mark.parametrize("vram,name,transformer,offload", [
    (None, "bf16", "bf16", None),            # no CUDA reading
    (32.0, "quality", "bf16", None),
    (24.0, "balanced", "fp8", None),         # 24 GB cards: the int8 file, resident
    (16.0, "offload", "fp8", "model"),
    (12.0, "offload", "fp8", "model"),
    (8.0, "minimal", "fp8", "group"),
    (6.0, "minimal", "fp8", "group"),
])
def test_recommend_build_per_vram_tier(vram, name, transformer, offload):
    b = recommend_build(vram)
    assert (b.name, b.transformer, b.offload) == (name, transformer, offload)
    assert b.encoder == ("bf16" if vram is None else "fp8")


def test_builds_are_ordered_and_end_with_a_catch_all():
    floors = [b.min_vram_gb for b in BUILDS]
    assert floors == sorted(floors, reverse=True)
    assert BUILDS[-1].min_vram_gb == 0.0
    for b in BUILDS:
        assert b.min_vram_gb == 0.0 or b.min_vram_gb >= b.peak_vram_gb + 1.0, b.name
        assert b.transformer in ("bf16", "fp8") and b.encoder in ("bf16", "fp8")
    assert recommend_build(None).name == "bf16"            # no CUDA: plain weights
    assert recommend_build(None).encoder == "bf16"
    assert build_named(BUILDS[-1].name) is BUILDS[-1]


def test_encoder_mode_follows_the_table_and_the_env(monkeypatch):
    from imference_engine.mossimage import backend as mod

    monkeypatch.delenv("MOSS_IMAGE_ENCODER", raising=False)
    monkeypatch.setattr(mod, "_vram_gb", lambda: 12.0)
    assert MossImageBackend._resolve_encoder_mode() == recommend_build(12.0).encoder
    monkeypatch.setenv("MOSS_IMAGE_ENCODER", "bf16")
    assert MossImageBackend._resolve_encoder_mode() == "bf16"
    monkeypatch.setenv("MOSS_IMAGE_ENCODER", "fp8")
    assert MossImageBackend._resolve_encoder_mode() == "fp8"
    monkeypatch.setattr(mod, "_vram_gb", lambda: None)      # float8 needs CUDA
    assert MossImageBackend._resolve_encoder_mode() == "bf16"


def test_auto_resolves_to_the_recommended_file(monkeypatch):
    from imference_engine.mossimage import backend as mod
    from imference_engine.runtime import offline

    seen = {}

    def fake_fetch(repo, filename, cdn_base, cache_dir, *, namespace):
        seen.update(repo=repo, filename=filename, cdn=cdn_base, ns=namespace)
        return f"/tree/{repo}/{filename}"

    monkeypatch.setattr(offline, "fetch", fake_fetch)
    monkeypatch.setattr(mod, "_vram_gb", lambda: 12.0)
    be = MossImageBackend(cdn_base="https://cdn.example/image")
    build = recommend_build(12.0)
    assert be.resolve_weights(AUTO) == f"/tree/{build.repo}/{build.filename}"
    assert seen["cdn"] == "https://cdn.example/image" and seen["ns"] == "image"
    assert be.resolve_weights("/w/x.safetensors") == "/w/x.safetensors"


def test_registered_as_a_backend_and_catalog_row(tmp_path):
    from imference_engine import Engine, RuntimeConfig

    f = tmp_path / "models.yml"
    f.write_text(
        "models:\n"
        "  - name: moss-sft\n"
        "    engine: moss-image\n"
        "    weights: auto\n"
        "  - name: moss-base\n"
        "    engine: moss-image\n"
        "    weights: /cache/moss_image_base_int8_convrot.safetensors\n"
        "    base_model: OpenMOSS-Team/MOSS-Image-Base\n",
        encoding="utf-8",
    )
    engine = Engine(catalog_path=f, runtime=RuntimeConfig(device="cpu")).load()
    assert isinstance(engine._backends["moss-image"], MossImageBackend)
    assert engine._models.config_for("moss-sft").weights_path == "auto"
    assert engine._models.config_for("moss-base").base_model == "OpenMOSS-Team/MOSS-Image-Base"


def test_vae_decodes_in_bf16_unless_fp32_is_asked_for(monkeypatch):
    from imference_engine.mossimage.backend import vae_setting

    monkeypatch.delenv("MOSS_IMAGE_VAE", raising=False)
    assert vae_setting() == "bf16"
    monkeypatch.setenv("MOSS_IMAGE_VAE", "fp32")
    assert vae_setting() == "fp32"
    monkeypatch.setenv("MOSS_IMAGE_VAE", "anything")
    assert vae_setting() == "bf16"


def test_encoder_conv1d_stays_bf16_under_fp8_storage():
    """Qwen3.5 passes linear_attn.conv1d.weight straight to F.conv1d: in float8
    the first prompt crashes on CUDA."""
    from imference_engine.mossimage.backend import _ENCODER_BF16_MODULES

    assert "conv1d" in _ENCODER_BF16_MODULES
    assert "embed_tokens" in _ENCODER_BF16_MODULES and "norm" in _ENCODER_BF16_MODULES


def test_functional_conv_layers_get_a_device_following_hook():
    torch = pytest.importorskip("torch")
    from imference_engine.mossimage.backend import follow_inputs_with_functional_convs

    class LinearAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = torch.nn.Conv1d(4, 4, 3, groups=4, padding=2)

        def forward(self, hidden_states):
            w = self.conv1d.weight                        # used functionally, like Qwen3.5
            return torch.nn.functional.conv1d(hidden_states, w, self.conv1d.bias, groups=4)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([LinearAttn(), LinearAttn()])
            self.other = torch.nn.Linear(4, 4)

    enc = Encoder()
    assert follow_inputs_with_functional_convs(enc) == 2
    out = enc.layers[0](hidden_states=torch.zeros(1, 4, 8))   # same device: no-op
    assert out.shape[1] == 4


@pytest.mark.parametrize("name,steps", [
    ("moss_image_sft_8stepdmd_int8_convrot.safetensors", 8),
    ("moss_image_sft_turbo_int8_convrot.safetensors", 8),
    ("MOSS-FET_v08_INT8turbo.safetensors", 8),
    ("Refined Realism-int8-V3-8steps.safetensors", 8),
    ("moss_image_sft_turbo_dmd2_mystic.safetensors", 8),
    ("MOSS-Image-SFT-4step-merged.safetensors", 4),
    (r"C:\models\moss\painterly-4-steps.safetensors", 4),
    ("moss-image-12step-turbo.safetensors", 12),
])
def test_few_step_files_get_their_recipe_from_the_file_name(name, steps):
    d = MossImageBackend().weights_defaults(name)
    assert d is not None and d.num_steps == steps and d.guidance_scale == 1.0


@pytest.mark.parametrize("name", [
    "auto",
    "OpenMOSS-Team/MOSS-Image-SFT",
    "moss_image_sft_int8_convrot.safetensors",
    "moss_image_base_bf16.safetensors",
    "MossYume_v01_int8_convrot.safetensors",
    "Refined Realism-bf16-V3-50steps_.safetensors",     # the undistilled sibling
    "/models/turbo/moss_image_sft_bf16.safetensors",     # a folder name is not a marker
    "moss_v8_steps2048.safetensors",
])
def test_plain_checkpoints_keep_the_engine_defaults(name):
    assert MossImageBackend().weights_defaults(name) is None


def test_file_name_recipe_applies_only_without_catalog_defaults(tmp_path):
    from imference_engine import Engine, RuntimeConfig
    from imference_engine.catalog.defaults import GenerationDefaults

    engine = Engine(runtime=RuntimeConfig(device="cpu")).load()
    engine.register_model("turbo", backend="moss-image",
                          weights_path="/w/moss_image_sft_turbo_int8_convrot.safetensors")
    d = engine._models.config_for("turbo").defaults
    assert (d.num_steps, d.guidance_scale) == (8, 1.0)
    engine.register_model("row", backend="moss-image",
                          weights_path="/w/moss_image_sft_turbo_int8_convrot.safetensors",
                          defaults=GenerationDefaults(num_steps=10))
    d = engine._models.config_for("row").defaults
    assert (d.num_steps, d.guidance_scale) == (10, None)       # the row wins, whole
    engine.register_model("plain", backend="moss-image", weights_path="auto")
    assert engine._models.config_for("plain").defaults.num_steps is None


# ------------------------------------------------------------ turbo backend

def test_turbo_backend_is_the_8_step_recipe():
    from imference_engine.mossimage import MossImageTurboBackend

    assert MossImageTurboBackend.engine == "moss-image-turbo"
    d = MossImageTurboBackend().engine_defaults()
    assert (d.num_steps, d.guidance_scale) == (8, 1.0)
    # Same loader, same base tree, same LoRA family as moss-image.
    assert MossImageTurboBackend.BASE_PATTERNS == MossImageBackend.BASE_PATTERNS
    assert MossImageTurboBackend.supports_loras is True
    assert MossImageTurboBackend.lora_family == MossImageBackend.lora_family == "moss-image"


@pytest.mark.parametrize("vram", [None, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0])
def test_turbo_builds_use_the_same_offload_mode_as_the_base_table(vram):
    """A launcher asks recommend_build() for the offload mode of BOTH backends
    (the Desktop sidecar keys its table by package)."""
    from imference_engine.mossimage import recommend_turbo_build
    from imference_engine.mossimage.builds import TURBO_FILE, TURBO_REPO

    turbo, base = recommend_turbo_build(vram), recommend_build(vram)
    assert turbo.runtime_kwargs() == base.runtime_kwargs()
    assert turbo.encoder == base.encoder
    assert (turbo.repo, turbo.filename) == (TURBO_REPO, TURBO_FILE)


def test_turbo_auto_fetches_the_merged_file(monkeypatch):
    from imference_engine.mossimage import MossImageTurboBackend
    from imference_engine.mossimage import backend as mod
    from imference_engine.runtime import offline

    seen = {}

    def fake_fetch(repo, filename, cdn_base, cache_dir, *, namespace):
        seen.update(repo=repo, filename=filename)
        return f"/tree/{repo}/{filename}"

    monkeypatch.setattr(offline, "fetch", fake_fetch)
    monkeypatch.setattr(mod, "_vram_gb", lambda: 24.0)
    path = MossImageTurboBackend().resolve_weights(AUTO)
    assert path.endswith("moss_image_sft_8stepdmd_int8_convrot.safetensors")
    assert seen["repo"] == "Spectrallic/MOSS-Image-SFT-8step-DMD-int8-convrot"
    # ...while the base backend still gets the 50-step file.
    assert "8step" not in MossImageBackend().resolve_weights(AUTO)


def test_turbo_is_registered_and_takes_moss_loras(tmp_path):
    from imference_engine import Engine, RuntimeConfig
    from imference_engine.managers.lora_inspect import is_compatible
    from imference_engine.mossimage import MossImageTurboBackend

    engine = Engine(runtime=RuntimeConfig(device="cpu")).load()
    be = engine._backends["moss-image-turbo"]
    assert isinstance(be, MossImageTurboBackend)
    engine.register_model("t", backend="moss-image-turbo", weights_path="auto")
    assert engine._models.config_for("t").defaults.num_steps is None   # engine layer: 8 / 1.0
    assert is_compatible("moss-image", be.lora_family)
    assert not is_compatible("zimage", be.lora_family)
    # A 4-step file on this backend still gets its own step count.
    assert be.weights_defaults("/w/moss-4-steps-merged.safetensors").num_steps == 4

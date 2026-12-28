"""No-torch tests: ComfyUI-prefixed Z-Image checkpoints are stripped IN MEMORY.

Regression guard for imference-engine#22: the backend used to rewrite the
checkpoint in place with safetensors.save_file, which needed a second full copy
on disk and left a truncated file when the disk filled up mid-write
("Error while serializing: I/O error: No space left on device").
torch / safetensors / diffusers are faked through sys.modules.
"""
import sys
import types

import pytest

from imference_engine.zimage import ZImageBackend

PREFIX = "model.diffusion_model."


@pytest.fixture
def fakes(monkeypatch):
    calls = {"save_file": 0, "pipeline": None, "transformer_src": None}
    store = {}  # path -> {key: tensor}

    class SafeOpen:
        def __init__(self, path, framework):
            self.path = path
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def keys(self):
            return list(store[self.path].keys())

    st = types.ModuleType("safetensors")
    st.safe_open = SafeOpen
    st_torch = types.ModuleType("safetensors.torch")
    st_torch.load_file = lambda path: dict(store[path])
    def save_file(*a, **k):
        calls["save_file"] += 1
    st_torch.save_file = save_file

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"

    diffusers = types.ModuleType("diffusers")
    class Transformer:
        @classmethod
        def from_single_file(cls, src, **kw):
            calls["transformer_src"] = (src, kw)
            return "TRANSFORMER"
    class Scheduler:
        @classmethod
        def from_pretrained(cls, base_dir, **kw):
            return "SCHEDULER"
    class Pipeline:
        def __init__(self, **kw):
            calls["pipeline"] = kw
        @classmethod
        def from_single_file(cls, path, **kw):
            calls["pipeline"] = ("from_single_file", path)
            return "PIPE_SINGLE_FILE"
    diffusers.ZImageTransformer2DModel = Transformer
    diffusers.FlowMatchEulerDiscreteScheduler = Scheduler
    diffusers.ZImagePipeline = Pipeline

    for name, mod in {"safetensors": st, "safetensors.torch": st_torch,
                      "torch": torch, "diffusers": diffusers}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return calls, store


def test_prefix_detection_reads_header_only(fakes):
    calls, store = fakes
    store["/m/a.safetensors"] = {PREFIX + "layers.0.w": 1}
    store["/m/b.safetensors"] = {"layers.0.w": 1}
    assert ZImageBackend._has_comfyui_prefix("/m/a.safetensors") is True
    assert ZImageBackend._has_comfyui_prefix("/m/b.safetensors") is False


def test_strip_is_in_memory_and_never_writes(fakes):
    calls, store = fakes
    original = {PREFIX + "layers.0.w": 1, PREFIX + "x_embedder.w": 2, "other": 3}
    store["/m/a.safetensors"] = dict(original)
    out = ZImageBackend._load_stripped_state_dict("/m/a.safetensors")
    assert out == {"layers.0.w": 1, "x_embedder.w": 2, "other": 3}
    assert calls["save_file"] == 0
    assert store["/m/a.safetensors"] == original  # file content untouched


def test_prefixed_checkpoint_builds_pipeline_from_parts(fakes):
    calls, store = fakes
    store["/m/a.safetensors"] = {PREFIX + "layers.0.w": 1}
    be = ZImageBackend()
    pipe = be._load_prefixed_transformer_pipeline(
        "/m/a.safetensors", "/base", text_encoder="TE", tokenizer="TOK", vae="VAE")
    src, kw = calls["transformer_src"]
    assert src == {"layers.0.w": 1}  # stripped dict, not the path
    assert kw["config"] == "/base" and kw["subfolder"] == "transformer"
    assert kw["local_files_only"] is True
    assert calls["pipeline"] == {"scheduler": "SCHEDULER", "vae": "VAE",
                                 "text_encoder": "TE", "tokenizer": "TOK",
                                 "transformer": "TRANSFORMER"}
    assert calls["save_file"] == 0


def test_no_in_place_rewrite_left_in_backend():
    import inspect
    from imference_engine.zimage import backend
    src = inspect.getsource(backend)
    assert "save_file(" not in src  # docstrings may mention it, no call allowed
    assert not hasattr(ZImageBackend, "_strip_comfyui_prefix")

"""GPU-free tests for int8 ConvRot storage (core/int8.py) and its use by the
MOSS-Image backend: the round trip, the comparison with float8 storage that
motivated it, and peft adapters on int8-stored layers."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from imference_engine.core.int8 import (  # noqa: E402
    Int8Linear,
    apply_int8_storage,
    dequantize_rows,
    quantize_rows,
)

TINY = dict(dim=32, ffn_dim=64, freq_dim=16, latent_channels=8, num_heads=2,
            num_layers=2, text_dim=24)
MOSS_LAYERS = "^layers[.][0-9]+[.]proj[.]"


def _rel(a, b):
    return (torch.linalg.norm(a.float() - b.float()) / torch.linalg.norm(b.float())).item()


def _weight(rows=64, cols=512, std=0.02):
    torch.manual_seed(0)
    return torch.randn(rows, cols) * std


def test_round_trip_is_close_and_a_second_pass_changes_nothing():
    w = _weight()
    q, scale = quantize_rows(w)
    assert q.dtype == torch.int8 and scale.shape == (64, 1)
    assert int(q.abs().max()) == 127
    held = dequantize_rows(q, scale, dtype=torch.bfloat16)
    assert _rel(held, w) < 0.02
    # What the loader does with an int8 file: dequantize to bf16, then store
    # again. The integers of the file must come back.
    q2, scale2 = quantize_rows(held)
    assert (q2 == q).float().mean() > 0.999
    assert torch.allclose(scale2, scale, rtol=1e-2)


def test_int8_keeps_three_times_more_than_float8():
    w = _weight()
    q, scale = quantize_rows(w)
    int8_error = _rel(dequantize_rows(q, scale, dtype=torch.float32), w)
    fp8_error = _rel(w.to(torch.float8_e4m3fn).float(), w)
    assert int8_error * 2.5 < fp8_error


def test_the_per_forward_rebuild_matches_the_reference_dequantization():
    from imference_engine.core.int8 import rebuild_weight

    q, scale = quantize_rows(_weight())
    for dtype in (torch.float32, torch.bfloat16):
        want = dequantize_rows(q, scale, dtype=dtype)
        got = rebuild_weight(q, scale, 256, dtype)
        assert got.dtype == dtype and _rel(got, want) < 1e-3   # bf16 rounding flips


def test_a_zero_row_does_not_divide_by_zero():
    w = _weight()
    w[3] = 0
    q, scale = quantize_rows(w)
    out = dequantize_rows(q, scale, dtype=torch.float32)
    assert torch.isfinite(out).all() and out[3].abs().sum() == 0


def test_only_matching_linears_with_a_fitting_width_are_converted():
    model = torch.nn.ModuleDict({
        "layers": torch.nn.ModuleList([torch.nn.ModuleDict({"proj": torch.nn.ModuleDict({
            "o": torch.nn.Linear(32, 32), "narrow": torch.nn.Linear(24, 32)})})]),
        "time_embedding": torch.nn.Linear(32, 32),
    })
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert apply_int8_storage(model, include=MOSS_LAYERS, group_size=16) == 1
    o = model["layers"][0]["proj"]["o"]
    assert isinstance(o, Int8Linear) and isinstance(o, torch.nn.Linear)
    assert o.weight.dtype == torch.int8 and not o.weight.requires_grad
    assert type(model["layers"][0]["proj"]["narrow"]) is torch.nn.Linear     # 24 % 16
    assert type(model["time_embedding"]) is torch.nn.Linear                  # not matched
    assert sorted(model.state_dict()) == sorted(before)                      # no new key
    # A dtype cast of the model (what pipelines do) leaves the bytes alone.
    model.to(torch.bfloat16)
    assert o.weight.dtype == torch.int8 and o.bias.dtype == torch.bfloat16
    x = torch.randn(2, 5, 32)
    want = torch.nn.functional.linear(x, before["layers.0.proj.o.weight"], before["layers.0.proj.o.bias"])
    got = o(x.to(torch.bfloat16))
    assert got.dtype == torch.bfloat16 and _rel(got, want) < 0.05


# ------------------------------------------------------------- MOSS-Image

def _tiny_pipe():
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from imference_engine.mossimage.engine_pipeline import (
        MossImageEnginePipeline,
        MossImageTransformer,
    )
    from imference_engine.mossimage.pipeline import MOSSImageScheduler

    torch.manual_seed(0)
    return MossImageEnginePipeline(MossImageTransformer(**TINY).eval(), MOSSImageScheduler())


def _run(model):
    torch.manual_seed(1)
    with torch.no_grad():
        return model(torch.randn(1, 8, 4, 4), torch.tensor([500.0]),
                     torch.randn(1, 5, 24, dtype=torch.bfloat16)).sample.float()


def test_moss_transformer_runs_int8_stored_and_stays_close():
    from imference_engine.mossimage.backend import _INT8_LAYERS

    assert _INT8_LAYERS == MOSS_LAYERS
    pipe = _tiny_pipe()
    pipe.transformer.to(torch.bfloat16)
    want = _run(pipe.transformer)
    n = apply_int8_storage(pipe.transformer, include=_INT8_LAYERS, group_size=16)
    # q, k, v, o, ffn_up_gate, ffn_down of each of the two blocks.
    assert n == 12
    assert type(pipe.transformer.shared_block_modulation) is torch.nn.Linear
    got = _run(pipe.transformer)
    assert torch.isfinite(got).all() and _rel(got, want) < 0.1


def test_lora_on_an_int8_stored_transformer():
    """peft leaves the adapter in fp32 on an int8 layer (it only follows a
    floating-point dtype); the loader puts the file's values in bf16."""
    from imference_engine.mossimage.backend import _INT8_LAYERS

    pipe = _tiny_pipe()
    pipe.transformer.to(torch.bfloat16)
    apply_int8_storage(pipe.transformer, include=_INT8_LAYERS, group_size=16)
    base = _run(pipe.transformer)
    torch.manual_seed(3)
    down, up = torch.randn(4, 32) * 0.3, torch.randn(32, 4) * 0.3
    pipe.load_lora_weights(
        {"layers.0.proj.o.lora_A": down, "layers.0.proj.o.lora_B": up}, adapter_name="tiny")
    layer = pipe.transformer.layers[0].proj["o"]
    assert isinstance(layer.base_layer, Int8Linear)
    assert layer.base_layer.weight.dtype == torch.int8
    assert torch.equal(layer.lora_A["tiny"].weight, down.to(torch.bfloat16))
    assert torch.equal(layer.lora_B["tiny"].weight, up.to(torch.bfloat16))
    pipe.set_adapters(["tiny"], adapter_weights=[1.0])
    pipe.enable_lora()
    got = _run(pipe.transformer)
    assert torch.isfinite(got).all() and not torch.allclose(got, base, atol=1e-3)
    pipe.disable_lora()
    assert torch.allclose(_run(pipe.transformer), base, atol=1e-6)
    pipe.delete_adapters("tiny")


def test_storage_setting_and_auto(monkeypatch):
    from imference_engine.mossimage.backend import MossImageBackend, storage_setting

    monkeypatch.delenv("MOSS_IMAGE_STORAGE", raising=False)
    monkeypatch.delenv("MOSS_IMAGE_FP8_STORAGE", raising=False)
    assert storage_setting() == "auto"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert MossImageBackend._resolve_storage(True) == "int8"      # quantized file
    assert MossImageBackend._resolve_storage(False) == "bf16"     # bf16 file / repo
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert MossImageBackend._resolve_storage(True) == "bf16"

    # The variable of 0.8.0 still decides when the new one is unset.
    monkeypatch.setenv("MOSS_IMAGE_FP8_STORAGE", "1")
    assert storage_setting() == "fp8"
    monkeypatch.setenv("MOSS_IMAGE_FP8_STORAGE", "0")
    assert storage_setting() == "bf16"
    for value in ("int8", "bf16", "fp8"):
        monkeypatch.setenv("MOSS_IMAGE_STORAGE", value)
        assert storage_setting() == value
        assert MossImageBackend._resolve_storage(False) == value
    monkeypatch.setenv("MOSS_IMAGE_STORAGE", "anything")
    assert storage_setting() == "bf16"                            # falls back to the old one

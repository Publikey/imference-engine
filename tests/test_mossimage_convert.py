"""GPU-free tests for the MOSS-Image single-file normalization
(mossimage/convert.py) and for the one change made to the vendored transformer
(activation dtype under fp8 storage). Tiny synthetic models — no weights.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from imference_engine.mossimage.convert import (  # noqa: E402
    is_comfy_moss_layout,
    load_into,
    prepare_moss_state_dict,
    split_fused_qkv,
)

TINY = dict(dim=32, ffn_dim=64, num_heads=2, num_layers=2, text_dim=24,
            freq_dim=16, latent_channels=8)


def _tiny_model():
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from imference_engine.mossimage.pipeline import MOSSImageTransformer

    torch.manual_seed(0)
    return MOSSImageTransformer(**TINY).eval()


def _to_comfy_layout(sd):
    """Official state dict -> ComfyUI layout (fused q/k/v per main block)."""
    out = {k: v for k, v in sd.items() if ".proj.q." not in k and ".proj.k." not in k
           and ".proj.v." not in k}
    for n in range(TINY["num_layers"]):
        out[f"layers.{n}.proj.qkv.weight"] = torch.cat(
            [sd[f"layers.{n}.proj.{x}.weight"] for x in "qkv"], 0)
    return out


def _comfy_quant(groupsize=4):
    raw = json.dumps({"format": "int8_tensorwise", "convrot": True,
                      "convrot_groupsize": groupsize}).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def _convrot_quantize(w_true, groupsize=4):
    from imference_engine.minimax_h3.comfy_convert import rotate_weight

    w_rot = rotate_weight(w_true.float(), groupsize)
    scale = w_rot.abs().amax(dim=1, keepdim=True) / 127.0
    return torch.round(w_rot / scale).to(torch.int8), scale


def _inputs():
    torch.manual_seed(1)
    return (torch.randn(1, TINY["latent_channels"], 4, 4), torch.tensor([500.0]),
            torch.randn(1, 5, TINY["text_dim"]))


# ------------------------------------------------------------------ key layout

def test_fused_qkv_is_split_in_q_k_v_order():
    q, k, v = torch.full((4, 4), 1.0), torch.full((4, 4), 2.0), torch.full((4, 4), 3.0)
    sd = {"layers.3.proj.qkv.weight": torch.cat([q, k, v], 0),
          "layers.3.proj.o.weight": torch.zeros(4, 4),
          "layers.3.comfy_attention.config": torch.zeros(3, dtype=torch.uint8)}
    assert is_comfy_moss_layout(sd)
    out = split_fused_qkv(sd)
    assert sorted(out) == ["layers.3.proj.k.weight", "layers.3.proj.o.weight",
                           "layers.3.proj.q.weight", "layers.3.proj.v.weight"]
    assert torch.equal(out["layers.3.proj.q.weight"], q)
    assert torch.equal(out["layers.3.proj.k.weight"], k)
    assert torch.equal(out["layers.3.proj.v.weight"], v)


def test_text_block_qkv_is_left_alone():
    """The two text-refiner blocks have a fused qkv in the OFFICIAL model too."""
    sd = {"text_embedder.blocks.0.qkv.weight": torch.zeros(12, 4),
          "text_embedder.blocks.0.qkv.bias": torch.zeros(12)}
    assert not is_comfy_moss_layout(sd)
    assert split_fused_qkv(sd).keys() == sd.keys()


def test_official_layout_is_untouched():
    sd = {"layers.0.proj.q.weight": torch.zeros(4, 4), "rope.bands": torch.ones(2)}
    out, quantized = prepare_moss_state_dict(dict(sd), torch.float32)
    assert out.keys() == sd.keys() and quantized is False


def test_mixed_layout_is_refused():
    sd = {"layers.0.proj.qkv.weight": torch.zeros(12, 4),
          "layers.0.proj.q.weight": torch.zeros(4, 4)}
    with pytest.raises(RuntimeError, match="mixes the ComfyUI and the official"):
        split_fused_qkv(sd)


def test_qkv_not_a_multiple_of_three_is_refused():
    with pytest.raises(RuntimeError, match="multiple of 3"):
        split_fused_qkv({"layers.0.proj.qkv.weight": torch.zeros(10, 4)})


def test_prefix_is_stripped_before_the_split():
    sd = {"model.diffusion_model.layers.0.proj.qkv.weight": torch.zeros(12, 4)}
    out, _ = prepare_moss_state_dict(sd, torch.float32)
    assert sorted(out) == [f"layers.0.proj.{x}.weight" for x in "kqv"]


# ----------------------------------------------------------- whole-file loads

def test_comfy_bf16_file_loads_and_matches_the_official_weights():
    ref = _tiny_model()
    sd, quantized = prepare_moss_state_dict(_to_comfy_layout(ref.state_dict()), torch.float32)
    assert quantized is False
    model = _tiny_model()
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    load_into(model, sd, what="test file")
    with torch.no_grad():
        assert torch.equal(model(*_inputs()).sample, ref(*_inputs()).sample)


def test_int8_convrot_file_is_dequantized_then_split():
    ref = _tiny_model()
    comfy = _to_comfy_layout(ref.state_dict())
    for n in range(TINY["num_layers"]):
        for name in ("qkv", "o", "ffn_up_gate", "ffn_down"):
            base = f"layers.{n}.proj.{name}"
            comfy[base + ".weight"], comfy[base + ".weight_scale"] = _convrot_quantize(
                comfy[base + ".weight"])
            comfy[base + ".comfy_quant"] = _comfy_quant()
        comfy[f"layers.{n}.comfy_attention.config"] = torch.zeros(4, dtype=torch.uint8)
    sd, quantized = prepare_moss_state_dict(comfy, torch.float32)
    assert quantized is True
    assert set(sd) == set(ref.state_dict())
    for x in "qkv":
        got, want = sd[f"layers.1.proj.{x}.weight"], ref.state_dict()[f"layers.1.proj.{x}.weight"]
        assert torch.allclose(got, want, atol=0.02)      # int8 step, not garbage
    model = _tiny_model()
    load_into(model, sd, what="test file")
    with torch.no_grad():
        a, b = model(*_inputs()).sample, ref(*_inputs()).sample
    assert torch.allclose(a, b, atol=0.1)


def test_incomplete_file_is_refused_at_load():
    model = _tiny_model()
    sd = model.state_dict()
    del sd["layers.1.proj.o.weight"]
    with pytest.raises(RuntimeError, match="not a complete MOSS-Image transformer"):
        load_into(model, sd, what="test file")


def test_unknown_extra_keys_are_ignored():
    model = _tiny_model()
    sd = dict(model.state_dict(), **{"ema.decay": torch.zeros(1)})
    load_into(model, sd, what="test file")            # warns, does not raise


def _quant_tensor(fmt):
    raw = json.dumps({"format": fmt}).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


@pytest.mark.parametrize("fmt", ["nvfp4", "int4_tensorwise", "w6a8", "mxfp8"])
def test_unsupported_quant_formats_are_refused_before_loading(fmt):
    sd = {"layers.0.proj.o.weight": torch.zeros(4, 4, dtype=torch.uint8),
          "layers.0.proj.o.comfy_quant": _quant_tensor(fmt)}
    with pytest.raises(RuntimeError, match="unsupported quantization format"):
        prepare_moss_state_dict(sd, torch.float32)


def test_unsupported_format_named_in_the_file_header_is_refused():
    header = {"_quantization_metadata": json.dumps(
        {"layers": {"layers.0.proj.o": {"format": "nvfp4"}}})}
    with pytest.raises(RuntimeError, match="nvfp4"):
        prepare_moss_state_dict({"layers.0.proj.o.weight": torch.zeros(4, 4)},
                                torch.float32, quant_metadata=header)


def test_packed_integer_weights_without_a_config_are_refused():
    sd = {"layers.0.proj.o.weight": torch.zeros(4, 2, dtype=torch.uint8)}
    with pytest.raises(RuntimeError, match="packed"):
        prepare_moss_state_dict(sd, torch.float32)


def test_scaled_fp8_file_is_accepted():
    w = torch.randn(4, 4)
    sd = {"layers.0.proj.o.weight": (w / 0.5).to(torch.float8_e4m3fn),
          "layers.0.proj.o.weight_scale": torch.tensor(0.5),
          "layers.0.proj.o.comfy_quant": _quant_tensor("float8_e4m3fn")}
    out, quantized = prepare_moss_state_dict(sd, torch.float32)
    assert quantized is True and list(out) == ["layers.0.proj.o.weight"]
    assert torch.allclose(out["layers.0.proj.o.weight"], w, atol=0.1)


# ----------------------------------------- the vendored transformer under fp8

def test_forward_under_fp8_storage_keeps_bf16_activations():
    """Upstream reads the activation dtype off a Linear weight — float8 under
    layerwise casting, which destroys the image. The vendored module reads it
    off a norm weight; the fp8-stored model must track the bf16 one."""
    ref = _tiny_model().to(torch.bfloat16)
    model = _tiny_model().to(torch.bfloat16)
    model.enable_layerwise_casting(
        storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    assert model.layers[0].proj["q"].weight.dtype == torch.float8_e4m3fn
    assert model.layers[0].norm1.weight.dtype == torch.bfloat16
    with torch.no_grad():
        a, b = model(*_inputs()).sample.float(), ref(*_inputs()).sample.float()
    assert a.dtype == torch.float32 and torch.isfinite(a).all()
    # fp8 rounding of the weights only: same signal, small error.
    assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > 0.98

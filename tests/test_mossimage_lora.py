"""GPU-free tests for MOSS-Image LoRAs: the three key layouts in circulation
(official names, bare A/B, kohya with fused q/k/v), the family detection, and
the adapter actually changing a tiny transformer by the expected delta."""
from __future__ import annotations

import json
import struct

import pytest

from imference_engine.managers.lora_inspect import inspect_lora, is_compatible
from imference_engine.mossimage.lora_convert import (
    is_moss_lora,
    reject_unsupported_adapter,
    target_module,
)

torch = pytest.importorskip("torch")

from imference_engine.mossimage.lora_convert import to_peft_state_dict  # noqa: E402


# ------------------------------------------------------------- module names

@pytest.mark.parametrize("name,module", [
    ("diffusion_model.layers.7.proj.q", "layers.7.proj.q"),
    ("layers.41.proj.ffn_up_gate", "layers.41.proj.ffn_up_gate"),
    ("lora_unet_layers_0_proj_qkv", "layers.0.proj.qkv"),
    ("lora_unet_layers_12_proj_ffn_up_gate", "layers.12.proj.ffn_up_gate"),
    ("lora_unet_layers_12_proj_ffn_down", "layers.12.proj.ffn_down"),
    ("lora_unet_text_embedder_blocks_1_ffn_gate", "text_embedder.blocks.1.ffn_gate"),
    ("lora_unet_time_embedding_2", "time_embedding.2"),
    ("transformer.shared_block_modulation", "shared_block_modulation"),
])
def test_target_module(name, module):
    assert target_module(name) == module


@pytest.mark.parametrize("name", [
    "lora_unet_double_blocks_0_img_attn_qkv",       # FLUX
    "transformer_blocks.0.attn.to_q",               # diffusers DiTs
    "layers.0.attention.to_q",                      # Z-Image / Lumina
    "lora_te1_text_model_encoder_layers_0_mlp_fc1",
])
def test_foreign_modules_are_not_claimed(name):
    assert target_module(name) is None


# --------------------------------------------------------------- conversion

def test_official_layout_folds_alpha_into_the_up_matrix():
    sd = {"diffusion_model.layers.0.proj.q.lora_down.weight": torch.ones(4, 8),
          "diffusion_model.layers.0.proj.q.lora_up.weight": torch.ones(8, 4),
          "diffusion_model.layers.0.proj.q.alpha": torch.tensor(2.0)}
    out = to_peft_state_dict(sd)
    assert sorted(out) == ["layers.0.proj.q.lora_A.weight", "layers.0.proj.q.lora_B.weight"]
    assert torch.equal(out["layers.0.proj.q.lora_A.weight"], torch.ones(4, 8))
    assert torch.equal(out["layers.0.proj.q.lora_B.weight"], torch.full((8, 4), 0.5))  # 2 / rank 4


def test_bare_a_b_layout_has_no_alpha():
    sd = {"layers.3.proj.o.lora_A": torch.ones(2, 8), "layers.3.proj.o.lora_B": torch.ones(8, 2)}
    out = to_peft_state_dict(sd)
    assert torch.equal(out["layers.3.proj.o.lora_B.weight"], torch.ones(8, 2))


def test_kohya_fused_qkv_is_split_exactly():
    torch.manual_seed(0)
    down, up = torch.randn(4, 8), torch.randn(24, 4)
    sd = {"lora_unet_layers_5_proj_qkv.lora_down.weight": down,
          "lora_unet_layers_5_proj_qkv.lora_up.weight": up,
          "lora_unet_layers_5_proj_qkv.alpha": torch.tensor(4.0)}
    out = to_peft_state_dict(sd)
    assert sorted(out) == sorted(
        f"layers.5.proj.{x}.lora_{ab}.weight" for x in "qkv" for ab in "AB")
    fused_delta = up @ down                          # alpha / rank == 1
    rebuilt = torch.cat([out[f"layers.5.proj.{x}.lora_B.weight"]
                         @ out[f"layers.5.proj.{x}.lora_A.weight"] for x in "qkv"], 0)
    assert torch.allclose(rebuilt, fused_delta, atol=1e-6)


def test_fused_and_split_projections_together_are_refused():
    sd = {"layers.0.proj.qkv.lora_A": torch.ones(2, 8), "layers.0.proj.qkv.lora_B": torch.ones(24, 2),
          "layers.0.proj.q.lora_A": torch.ones(2, 8), "layers.0.proj.q.lora_B": torch.ones(8, 2)}
    with pytest.raises(ValueError, match="both"):
        to_peft_state_dict(sd)


def test_half_a_pair_is_refused():
    with pytest.raises(ValueError, match="missing its up matrix"):
        to_peft_state_dict({"layers.0.proj.q.lora_A": torch.ones(2, 8)})


def test_a_file_for_another_family_is_refused():
    sd = {"transformer_blocks.0.attn.to_q.lora_A.weight": torch.ones(2, 8),
          "transformer_blocks.0.attn.to_q.lora_B.weight": torch.ones(8, 2)}
    assert not is_moss_lora(sd)
    with pytest.raises(ValueError, match="not a MOSS-Image LoRA"):
        to_peft_state_dict(sd)


def test_the_upstream_edit_lora_is_refused():
    reject_unsupported_adapter(None)
    reject_unsupported_adapter({"rank": "128"})
    with pytest.raises(ValueError, match="edit"):
        reject_unsupported_adapter({"adapter_config": '{"format": "moss-edit-lora"}'})


# --------------------------------------------------------- family detection

def _write(tmp_path, tensors, metadata=None, name="lora.safetensors"):
    header = {k: {"dtype": "F32", "shape": list(shape), "data_offsets": [0, 0]}
              for k, shape in tensors.items()}
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    p = tmp_path / name
    p.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return str(p)


@pytest.mark.parametrize("keys", [
    {"diffusion_model.layers.0.proj.q.lora_down.weight": (128, 3072),
     "diffusion_model.layers.0.proj.q.lora_up.weight": (3072, 128)},
    {"lora_unet_layers_0_proj_qkv.lora_down.weight": (16, 3072),
     "lora_unet_layers_0_proj_qkv.lora_up.weight": (9216, 16)},
    {"layers.0.proj.ffn_down.lora_A": (64, 8192), "layers.0.proj.ffn_down.lora_B": (3072, 64)},
])
def test_moss_loras_are_detected_by_key_layout(tmp_path, keys):
    info = inspect_lora(_write(tmp_path, keys))
    assert info.family == "moss-image"
    assert is_compatible(info.family, "moss-image") and not is_compatible(info.family, "zimage")


def test_zimage_lora_is_not_mistaken_for_moss(tmp_path):
    info = inspect_lora(_write(tmp_path, {
        "diffusion_model.layers.0.attention.to_q.lora_A.weight": (16, 3840)}))
    assert info.family == "zimage"


def test_backend_declares_lora_support():
    from imference_engine.mossimage import MossImageBackend
    assert MossImageBackend.supports_loras is True


# ------------------------------------------- adapter on a tiny real pipeline

TINY = dict(dim=32, ffn_dim=64, num_heads=2, num_layers=2, text_dim=24,
            freq_dim=16, latent_channels=8)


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
        return model(torch.randn(1, 8, 4, 4), torch.tensor([500.0]), torch.randn(1, 5, 24)).sample


def test_lora_changes_the_output_and_disabling_restores_it(tmp_path):
    from safetensors.torch import save_file

    pipe = _tiny_pipe()
    base = _run(pipe.transformer)
    torch.manual_seed(2)
    lora = {"lora_unet_layers_0_proj_qkv.lora_down.weight": torch.randn(4, 32) * 0.3,
            "lora_unet_layers_0_proj_qkv.lora_up.weight": torch.randn(96, 4) * 0.3,
            "lora_unet_layers_0_proj_qkv.alpha": torch.tensor(4.0),
            "lora_unet_layers_1_proj_ffn_down.lora_down.weight": torch.randn(4, 64) * 0.3,
            "lora_unet_layers_1_proj_ffn_down.lora_up.weight": torch.randn(32, 4) * 0.3,
            "lora_unet_layers_1_proj_ffn_down.alpha": torch.tensor(4.0)}
    save_file(lora, str(tmp_path / "style.safetensors"))

    # Reference: the same delta merged by hand into a copy of the weights.
    ref = _tiny_pipe().transformer
    delta = lora["lora_unet_layers_0_proj_qkv.lora_up.weight"] @ lora["lora_unet_layers_0_proj_qkv.lora_down.weight"]
    with torch.no_grad():
        for x, part in zip("qkv", delta.chunk(3, 0)):
            ref.layers[0].proj[x].weight += part
        ref.layers[1].proj["ffn_down"].weight += (
            lora["lora_unet_layers_1_proj_ffn_down.lora_up.weight"]
            @ lora["lora_unet_layers_1_proj_ffn_down.lora_down.weight"])
    want = _run(ref)

    pipe.load_lora_weights(str(tmp_path), weight_name="style.safetensors", adapter_name="style")
    pipe.set_adapters(["style"], adapter_weights=[1.0])
    pipe.enable_lora()
    got = _run(pipe.transformer)
    assert not torch.allclose(got, base, atol=1e-4)
    assert torch.allclose(got, want, atol=1e-4)

    pipe.disable_lora()
    assert torch.allclose(_run(pipe.transformer), base, atol=1e-6)
    pipe.delete_adapters("style")


def test_small_lora_values_survive_an_fp8_resident_transformer():
    """peft creates the adapter in float8 on an fp8-stored layer and copies the
    file INTO float8: values under ~0.002 become zero (the 8-step DMD LoRA was
    erased that way). The loader restores the exact values in bf16."""
    pipe = _tiny_pipe()
    pipe.transformer.to(torch.bfloat16)
    pipe.transformer.enable_layerwise_casting(
        storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    torch.manual_seed(3)
    down = torch.randn(4, 32)
    up = torch.randn(32, 4) * 1e-4                      # far below float8's smallest step
    assert up.to(torch.float8_e4m3fn).float().abs().sum() == 0
    lora = {"layers.0.proj.o.lora_A": down, "layers.0.proj.o.lora_B": up}

    pipe.load_lora_weights(lora, adapter_name="tiny")
    layer = pipe.transformer.layers[0].proj["o"]
    got_b, got_a = layer.lora_B["tiny"].weight, layer.lora_A["tiny"].weight
    assert got_b.dtype == torch.bfloat16 and got_a.dtype == torch.bfloat16
    assert torch.equal(got_b, up.to(torch.bfloat16)) and got_b.float().abs().sum() > 0
    assert torch.equal(got_a, down.to(torch.bfloat16))
    # ...and the base layer is still float8-stored.
    assert layer.base_layer.weight.dtype == torch.float8_e4m3fn
    pipe.set_adapters(["tiny"], adapter_weights=[1.0])
    pipe.enable_lora()
    assert torch.isfinite(_run_bf16(pipe.transformer)).all()


def _run_bf16(model):
    torch.manual_seed(1)
    with torch.no_grad():
        return model(torch.randn(1, 8, 4, 4), torch.tensor([500.0]),
                     torch.randn(1, 5, 24, dtype=torch.bfloat16)).sample.float()

"""Anima LoRAs across DiT depths, no torch: a 2B (28-block) LoRA applied to a
layer-expanded 2.9B (40-block) model is renumbered; other mismatches are
refused (anima/lora_convert.py, wired in managers/lora.py)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from imference_engine.anima.lora_convert import (
    lora_block_count, needs_renumbering, renumber_blocks_2b_to_40)

COMFY = "diffusion_model.blocks.{}.self_attn.q_proj.lora_A.weight"
KOHYA = "lora_unet_blocks_{}_self_attn_q_proj.lora_down.weight"
DIFFUSERS = "transformer.transformer_blocks.{}.attn1.to_q.lora_A.weight"
ADAPTER = "diffusion_model.llm_adapter.blocks.{}.self_attn.q_proj.lora_A.weight"


def _keys(n_blocks, fmt=COMFY):
    return [fmt.format(i) for i in range(n_blocks)] + [ADAPTER.format(i) for i in range(6)]


@pytest.mark.parametrize("fmt", [COMFY, KOHYA, DIFFUSERS])
@pytest.mark.parametrize("n_blocks", [28, 40, 52])
def test_lora_block_count_in_every_spelling(fmt, n_blocks):
    assert lora_block_count(_keys(n_blocks, fmt)) == n_blocks


def test_a_lora_that_skips_the_last_blocks_still_reads_as_its_variant():
    assert lora_block_count(_keys(20)) == 28
    assert lora_block_count(_keys(33)) == 40


def test_text_conditioner_only_lora_fits_every_depth():
    keys = [ADAPTER.format(i) for i in range(6)]
    assert lora_block_count(keys) is None
    assert not needs_renumbering(keys, 40)


def test_same_depth_needs_nothing():
    assert not needs_renumbering(_keys(28), 28)
    assert not needs_renumbering(_keys(40), 40)


def test_2b_lora_on_a_40_block_model_is_renumbered():
    assert needs_renumbering(_keys(28), 40)


@pytest.mark.parametrize("lora_blocks,model_blocks", [(40, 28), (28, 52), (40, 52), (52, 40)])
def test_pairings_without_a_table_are_refused(lora_blocks, model_blocks):
    with pytest.raises(ValueError, match=f"{lora_blocks}-block DiT cannot be applied"):
        needs_renumbering(_keys(lora_blocks), model_blocks)


@pytest.mark.parametrize("fmt", [COMFY, KOHYA, DIFFUSERS])
def test_renumbering_skips_the_inserted_blocks(fmt):
    """The 12 blocks the 2.9B expansion inserted get nothing; each original
    block keeps its weights under its new index (manifest: the block inserted
    at 5 is a copy of old 3, so old 3 sits at 4; old 14 at 20; old 27 at 39)."""
    out = renumber_blocks_2b_to_40({k: k for k in _keys(28, fmt)})
    moved = {new: old for new, old in out.items() if "llm_adapter" not in new}
    assert len(moved) == 28
    for old, new in ((0, 0), (1, 1), (2, 3), (3, 4), (14, 20), (24, 35), (27, 39)):
        assert moved[fmt.format(new)] == fmt.format(old)
    inserted = (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)
    assert not any(fmt.format(i) in moved for i in inserted)
    # Text-conditioner keys are untouched.
    assert all(out[ADAPTER.format(i)] == ADAPTER.format(i) for i in range(6))


def test_manager_reads_the_depth_off_the_pipe():
    from imference_engine.managers.lora import _anima_block_count
    pipe = SimpleNamespace(transformer=SimpleNamespace(config=SimpleNamespace(num_layers=40)))
    assert _anima_block_count(pipe) == 40
    assert _anima_block_count(SimpleNamespace()) is None
    assert _anima_block_count(None) is None

# MOSS-Image (`moss-image`, `moss-image-turbo`)

OpenMOSS / MOSI.AI's text-to-image model: a 5B single-stream flow-matching
transformer (42 blocks, width 3072), a **Qwen3.5-9B** text encoder and the
**FLUX.2 VAE** with the small decoder. Weights, code, encoder and VAE are all
**Apache-2.0** and ungated, so it can be served from the cloud API and mirrored
on the CDN. Its strengths are long prompts (up to 4096 tokens), text in the image
(English and Chinese) and JSON layout prompts.

Two checkpoints share the architecture, the encoder and the VAE: **SFT** (the
default here) and **Base**.

MOSS-Image is **not in diffusers**. Upstream ships one pipeline file meant to be
loaded with `trust_remote_code`; it is vendored here as `pipeline.py` and the
engine never executes code from a model repository or from the mirror.

```python
from imference_engine import Engine, RuntimeConfig
from imference_engine.mossimage import recommend_build

build = recommend_build(vram_gb=24)            # -> "balanced": int8 file + fp8 encoder
engine = Engine(runtime=RuntimeConfig(**build.runtime_kwargs())).load()
engine.register_model("moss", backend="moss-image", weights_path="auto")

img = engine.generate(
    model="moss",
    prompt='A chalkboard in a cafe. Written on it in white chalk: '
           '"Soup of the day: pumpkin & ginger - 4.50"',
).images[0]
```

## Two backends

| backend | recipe | `weights_path="auto"` |
|---|---|---|
| `moss-image` | 50 steps, CFG 3 — 100 transformer passes, negative prompt honored | the official SFT weights (Comfy-Org files) |
| `moss-image-turbo` | 8 steps, CFG 1 — 8 passes, negative prompt inert | SFT with the community 8-step DMD distillation merged in |

Same loader, pipeline, base tree and LoRA family. The turbo file is
`Spectrallic/MOSS-Image-SFT-8step-DMD-int8-convrot` (Apache-2.0): the official
SFT transformer plus lodestones' 8-step LoRA, merged in fp32 and quantized to
int8 ConvRot — a drop-in for the Comfy-Org int8 file, same footprint. It is a
third-party merge of a LoRA its author still calls work in progress.

## What it does

| | |
|---|---|
| text-to-image | 50 steps, `guidance_scale=3.0`, two transformer passes per step (undistilled) |
| `source_image` | not supported — upstream has no img2img / edit pipeline |
| `negative_prompt` | honored when `guidance_scale != 1`; empty by default |
| `scheduler` | ignored (MOSS-Image's own flow-matching Euler schedule) |
| `backend_options={"shift": x}` | flow shift for that request (default 5.0) |
| `backend_options={"uncond_skip_layers": [...]}` | blocks skipped in the negative pass (default `[22]`, upstream's setting; `[]` turns it off) |
| `backend_options` `slg_layers` / `slg_scale` / `slg_start` / `slg_stop` | optional skip-layer guidance on the positive pass (a third pass per step) |
| sizes | multiples of 16 (others are floored, with a warning) |
| LoRAs | supported, never fused — see below |
| batches | supported; the transformer runs the images of a batch one after the other, so a batch is not faster than separate requests |

## Weights

`weights_path` accepts:

- **`"auto"`** — the build for this machine (table below), downloaded into the
  flat offline tree from `IMAGE_MODEL_CDN`, or HuggingFace when no CDN is set;
- a transformer-only **`.safetensors`** in ComfyUI's layout: the Comfy-Org
  repackage and the civitai finetunes, **int8 ConvRot**, **fp8** (scaled or plain)
  or **bf16**, with or without a `model.diffusion_model.` prefix;
- a diffusers repo id or directory (the official layout).

`base_model` defaults to `OpenMOSS-Team/MOSS-Image-SFT` and supplies the encoder,
tokenizer, VAE, the scheduler settings and the transformer config. SFT and Base
ship the same encoder, tokenizer and VAE, byte for byte: a Base checkpoint loads
on the SFT base tree.

**Single files.** ComfyUI's layout is the official one with one difference: the
attention projections of each block are fused (`layers.N.proj.qkv` instead of
`proj.q` / `proj.k` / `proj.v`). Splitting it is exact — the Comfy-Org bf16 file
renders the same image as the official repository, pixel for pixel. Quantized
files are dequantized in memory by the loader shared with Krea 2; nothing is
rewritten on disk. A file quantized on disk is then **held in float8** (bf16
compute), about 5 GB instead of 10 GB.

**Few-step files.** Community checkpoints with a distillation merged in (the
8-step DMD merges, "turbo" files) run at CFG 1 in a handful of steps. Nothing in
the weights says so, only the file name: a model registered **without defaults**
gets its recipe from an explicit marker in the name — a step count of 16 or less
("8steps", "4-step") or, failing that, "turbo" / "dmd" / "lightning" (8 steps) —
with `guidance_scale=1.0`. A catalog row's `defaults:` always wins, and a file
with no marker keeps 50 steps / CFG 3. Two such merges were run on GPU
(toxicdog `…Turbo-INT8-ConvRot`, Spectrallic `…8step-DMD-int8-convrot`).

**Refused, with a message:** NVFP4, int4 and mixed-bit files (they only run on
ComfyUI's own kernels) and GGUF files (no loader for this model yet).

## Builds per machine

Measured on an RTX 3090 at 1024x1024, 20 steps (2026-11-25).

| build | VRAM floor | transformer | encoder | offload | peak VRAM | reserved |
|---|---|---|---|---|---|---|
| `quality` | 30 GiB | bf16 file (10.2 GB) | fp8 | none | 21.9 GB | 22.5 GB |
| `balanced` | 20 GiB | int8 file (5.4 GB), held in fp8 | fp8 | none | 16.8 GB | 17.6 GB |
| `offload` | 11 GiB | int8 file, held in fp8 | fp8 | model | 9.5 GB | 9.6 GB |
| `minimal` | below 11 GiB | int8 file, held in fp8 | fp8 | group | 2.4 GB | 5.8 GB |

`moss-image-turbo` uses the same floors and offload modes with the 8-step file on
every tier (there is no bf16 turbo file): `balanced` from 20 GiB, `offload` from
11 GiB, `minimal` below. Validated 2026-12-02 from the CDN mirror only, under
VRAM caps of 20, 15, 11, 7.5 and 5.5 GiB (peaks 16.6 / 9.5 / 9.5 / 2.2 / 2.2 GB),
with a LoRA on top.

Text against the 50-step model, 3 prompts x 4 seeds each: the requested text was
exact on all 12 images with both. On the poster prompt the 8-step model added
invented text (a garbled second title, filler lines) on 3 images of 4, the
50-step model on 1 of 4.

What the measurements showed:

- **The encoder is the largest part**: 16.8 GB in bf16, against 10.2 GB for the
  transformer. bf16 + bf16 does not fit 24 GB resident (it runs with model
  offload: 16.8 GB peak), so every CUDA build stores the encoder in fp8.
- **Image differences against the all-bf16 reference** (same seed): fp8 encoder
  32 dB, int8 file 31 dB, int8 file held in fp8 24 dB. On the test prompts the
  four images are the same picture with small detail changes; none looks worse.
- **The bf16 transformer resident peaks at 21.9 GB** (20.9 GiB reserved): too
  close to the limit of a 24 GiB card once a desktop session and a larger canvas
  are counted, so 24 GB cards get `balanced`.
- **Offload costs little**: +4% with model offload and +7% with group offload on
  the test host. The model is compute-bound.
- **Timings** (RTX PRO 4000 Blackwell 24 GB, torch 2.11, 1024x1024, warm call,
  2026-12-02): `moss-image` 86 s resident and 95 s with model offload (50
  steps); `moss-image-turbo` 7.1 s resident, 16.5 s with model offload, 16.8 s
  with group offload (8 steps), 11.3 s resident at 1536x1024. With offload the
  encoder and transformer swaps cost about as much as the 8 passes themselves.
  The RTX 3090 used for the VRAM table was power-capped by its provider and
  gives no usable timing.

Offload is a `RuntimeConfig` setting: with `weights_path="auto"` the backend picks
the file and the encoder storage, and the caller applies `build.runtime_kwargs()`.

Without CUDA (CPU, Apple MPS) `auto` uses the bf16 single file and a bf16 encoder:
float8 storage needs CUDA kernels. That path is not validated.

Host memory: the load peaked at 37 GB of resident memory on the Linux test host
(the bf16 encoder files are mapped while their fp8 copy is built). Not measured on
a 32 GB Windows machine.

## LoRAs

Upstream has no LoRA loader; `engine_pipeline.py` adds one on the transformer
(peft, never fused, cached per pipe like the other backends). Three key layouts
are in circulation and all three load:

- official module names — `diffusion_model.layers.N.proj.q.lora_down.weight`;
- bare `layers.N.proj.q.lora_A` / `lora_B` (the upstream trainer);
- kohya / ComfyUI — `lora_unet_layers_N_proj_qkv…`, on the **fused** projection:
  the up matrix is split in three, which is exact.

**8-step LoRA.** `lodestones/MOSS-Image-SFT-8-steps-dmd` (`lora.safetensors`,
Apache-2.0) turns the model into an 8-step, no-CFG sampler: 8 transformer passes
instead of 100.

```python
engine.generate(model="moss", prompt="...", num_steps=8, guidance_scale=1.0,
                loras=[{"source": "/loras/moss-8-steps-dmd.safetensors", "weight": 1.0}])
```

`akhaliq/MOSS-Image-SFT-4-steps` (`lora.safetensors`, Apache-2.0) does the same
in 4 passes (`num_steps=4`); 3 steps works as a draft. Both were run on GPU on
one prompt and one seed each.

A LoRA is a per-request parameter: a catalog row cannot carry one. Do not stack
a few-step LoRA on a file that already has the distillation merged in.

Its weights are very small (up matrices around 1e-4). On an fp8-resident
transformer peft creates the adapter in float8, where such values round to zero —
the LoRA was silently erased. The loader re-assigns the file's values in bf16
after the injection.

**Refused:** the upstream *edit* LoRA (`moss-edit-lora`), which drives a
reference-image attention path the engine does not have.

## Differences from upstream

- **Activation dtype.** The vendored transformer reads it from a norm weight
  instead of a linear's weight. Upstream's reading returns the storage dtype
  under float8 storage and would cast the activations to float8. Same maths with
  plain bf16 weights (pixel-identical, checked).
- **VAE decode in bf16** instead of fp32. Measured on the release VAE: the fp32
  decode allocates 3.9 GiB at 1024x1024 and 8.9 GiB at 1536x1536, bf16 half of
  that, for a 56.7 dB difference (at most 2 levels on any pixel). The decode is
  the VRAM peak of the resident builds. `MOSS_IMAGE_VAE=fp32` restores upstream.
- **Encoder under fp8 / group offload.** Qwen3.5's linear-attention layers pass
  `conv1d.weight` straight to `F.conv1d`, so neither the float8 casting hook nor
  the group-offload hook ever sees that layer. It is kept in bf16 and moved next
  to its inputs by a pre-forward hook.

## Environment

| variable | values | default |
|---|---|---|
| `MOSS_IMAGE_ENCODER` | `auto` · `bf16` · `fp8` | `auto` (from the VRAM table) |
| `MOSS_IMAGE_FP8_STORAGE` | `1` · `0` | unset = on for a file quantized on disk, on CUDA |
| `MOSS_IMAGE_VAE` | `bf16` · `fp32` | `bf16` |

## CDN layout

Everything a cold load needs, under `IMAGE_MODEL_CDN`:

```
OpenMOSS-Team/MOSS-Image-SFT/.manifest.json
OpenMOSS-Team/MOSS-Image-SFT/{model_index.json, LICENSE, scheduler/scheduler_config.json,
                              tokenizer/, text_encoder/, vae/, transformer/config.json}
Comfy-Org/MOSS-Image/diffusion_models/moss_image_sft_int8_convrot.safetensors   # "balanced", "offload", "minimal"
Comfy-Org/MOSS-Image/diffusion_models/moss_image_sft_bf16.safetensors           # "quality", no-CUDA fallback
Comfy-Org/MOSS-Image/diffusion_models/moss_image_base_int8_convrot.safetensors  # Base checkpoint
lodestones/MOSS-Image-SFT-8-steps-dmd/lora.safetensors                          # 8-step LoRA
Spectrallic/MOSS-Image-SFT-8step-DMD-int8-convrot/moss_image_sft_8stepdmd_int8_convrot.safetensors   # moss-image-turbo
```

The repository's `pipeline_moss_image.py` copies are deliberately not mirrored.

Staged with `validation/stage_r2.py --engines moss-image` (base) and
`--repo-files <repo> --files <file,...>` (single files).

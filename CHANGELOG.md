# Changelog

All notable changes to imference-engine. Workers pin a **tagged** version (see
[`RELEASING.md`](RELEASING.md)); this file is the migration guide between tags.
Format loosely follows [Keep a Changelog](https://keepachangelog.com); versioning
is semver (pre-1.0: breaking changes may ride a minor bump — read **Breaking**).

## [0.8.2] — 2026-12-16

### Fixed

- **Anima: "2.9B" finetunes rendered a uniform black image.** These
  checkpoints interleave 12 extra blocks into the DiT (40 instead of 28). A
  single-file DiT was always built from the base repo config, so the extra
  blocks were dropped without an error and the kept ones were the wrong ones.
  The block count is now read from the checkpoint (28, 40 and 52 all load),
  and a DiT built with another count than the file holds fails the load.
- **Anima: a finetune's own text conditioner was ignored.** Single-file
  checkpoints carry `llm_adapter.*`, the `AnimaTextConditioner` weights; the
  Cosmos loader skips those keys, so every finetune ran on the base repo's
  conditioner. They are now loaded from the checkpoint, and a conditioner of
  another shape (a finetune built for another text encoder) fails the load.
  **Output change:** a finetune that trained its conditioner renders a
  different image for the same seed (2B finetunes included). The base
  checkpoint is pixel-identical before and after.
- **Anima: a 2B LoRA on a 40-block model had no usable effect.** Every block
  has the same shape, so the file loaded without error onto the wrong blocks.
  Its block indices are now renumbered at load (insertion table from
  `Gazingstars123/Anima-2.9B`'s `expand_manifest.json`). Pairings without a
  table are refused with an error on the request: a 40-block LoRA on a 2B
  model, and anything involving a 52-block model other than a 52-block LoRA.

Validated on one machine (RTX PRO 4000 Blackwell 24 GB, diffusers 0.43.0,
2026-12-16) with Anima base v1.0, Anima-2.9B-preview-v1 and Nova Orange AM
v7.0: text-to-image, img2img, batch of 4, and one kohya 2B style LoRA on all
three. A 2.9B takes 25.3 s against 17.8 s for 28 steps at 1024x1024, and 7.2 GB
peak VRAM against 5.6 GB. 52-block checkpoints are not GPU-tested. A LoRA
trained on a 40-block model that touches no block above index 27 would be
taken for a 2B one and renumbered wrongly.

## [0.8.1] — 2026-12-04

### Fixed

- **MOSS-Image: grey haze with quantized files.** A file quantized on disk
  (int8 ConvRot, fp8) was held in float8 after loading. Float8 triples the
  weight error of an int8 file (3% against 1%, measured) and also flattened
  layers those files keep in full precision (time embedding, modulation
  tables); on some civitai finetunes the image came out washed out. Such a file
  is now held in **int8** (`core/int8.py`): the four projections of each block
  keep the int8 ConvRot bytes and rebuild their bf16 weight for each forward.
  Same size in memory, and on an int8 file exactly the file's integers.
  `MOSS_IMAGE_STORAGE` = `auto` | `int8` | `bf16` | `fp8` chooses;
  `MOSS_IMAGE_FP8_STORAGE` is still read when it is unset (`1` = fp8,
  `0` = bf16). Validated on one machine (RTX 4070 Laptop 8 GB, group offload,
  30 steps, 2026-12-04): the haze is gone, 6.4 s per step against 7.1 s with
  float8, same peak VRAM (2184 MB against 2178 MB). Resident and model-offload
  runs, and LoRAs on the pinned stack, are not re-measured.

### Changed

- `mossimage.BUILDS`: `ModelBuild.transformer` is `"int8"` (was `"fp8"`) for
  the `balanced`, `offload` and `minimal` builds.

## [0.8.0] — 2026-12-03

### Added

- **MOSS-Image backend** (`moss-image`, extra `[moss-image]`, in `[runtime]`).
  OpenMOSS / MOSI.AI's Apache-2.0 5B flow DiT + Qwen3.5-9B encoder + FLUX.2 VAE
  (small decoder). Text-to-image only: 50 steps, guidance 3.0, two passes per
  step. `backend_options`: `shift`, `uncond_skip_layers`, `slg_layers` /
  `slg_scale` / `slg_start` / `slg_stop`, `max_sequence_length`.
- **Not in diffusers — vendored.** Upstream ships one pipeline file meant for
  `trust_remote_code`; it lives in `mossimage/pipeline.py` and the pipeline is
  assembled by hand. No code is loaded from a model repository or the mirror.
  Same image as upstream, pixel for pixel, with bf16 weights.
- **ComfyUI / civitai single files**: int8 ConvRot, fp8 (scaled or plain) and
  bf16, with or without the `model.diffusion_model.` prefix. Their fused
  `proj.qkv` projections are split to the official layout (exact). A quantized
  file is held in float8 (about 5 GB instead of 10). NVFP4 / int4 / mixed-bit
  and GGUF files are refused with a message.
- **Per-machine build selection** (`imference_engine.mossimage.recommend_build`,
  pure Python): `quality` (bf16 file, >= 30 GiB), `balanced` (int8 file, >= 20),
  `offload` (model offload, >= 11), `minimal` (group offload). The encoder is
  stored in fp8 on every CUDA build. Env: `MOSS_IMAGE_ENCODER`,
  `MOSS_IMAGE_FP8_STORAGE`, `MOSS_IMAGE_VAE`.
- **MOSS-Image LoRAs** (`supports_loras`): official, bare A/B and kohya key
  layouts, including kohya files on the fused `qkv` projection. The community
  8-step DMD LoRA is validated (8 passes, guidance 1.0). The upstream edit LoRA
  is refused.
- **MOSS-Image few-step checkpoints**: a file whose name carries an explicit
  marker ("8steps", "4-step", "turbo", "dmd") and that is registered without
  defaults gets `num_steps` from the name and `guidance_scale=1.0`
  (`weights_defaults`). Catalog `defaults:` win; unmarked files are unchanged.
- `krea2.convert.normalize_quantized_state_dict`: the model-agnostic half of
  the Krea 2 single-file normalization (prefix strip, int8-ConvRot / fp8
  dequant, dtype unification), now shared with MOSS-Image. Krea 2 behavior is
  unchanged.
- `validation/e2e_lora.py`: `--base`, `--cfg`, and `--offload none` (everything
  resident; it used to fall back to model offload).

### Notes

- **MOSS-Image decodes in bf16**, upstream in fp32: half the decode memory
  (2.0 GiB instead of 3.9 GiB at 1024x1024) for a 56.7 dB difference.
  `MOSS_IMAGE_VAE=fp32` restores upstream.

## [0.7.0] — 2026-11-19

### Changed

- **ML stack: diffusers 0.43.0, transformers 5.22.2, accelerate 1.15.0, peft
  0.21.2** (from 0.40.0 / 5.4.0 / 1.12.0 / 0.19.1). **Python 3.11 or newer is
  required** (diffusers 0.42 dropped 3.10). Validated against the previous
  stack with the same seeds: the image backends and their LoRAs render
  pixel-identical images at the same speed and VRAM; Wan 2.2 and MiniMax-H3
  pass in text-to-video and image-to-video. Not run on the new stack: SD 1.5,
  FLUX.1, Chroma, Qwen-Image bf16 (no checkpoint on the CDN).
- **`[wan]` and `[minimax-h3]` pin transformers, accelerate and peft** like the
  image extras. They only set floors before, so a worker got whatever was
  newest on the day it was built.
- **Wan output changes with transformers** (5.4.0 → 5.22.2), not with
  diffusers: same scene and quality, different details for a given seed.
  Workers already built with a recent transformers see no change.
- **Lumina-Image 2.0 renders slightly different images for a given seed**
  (see Fixed).

### Fixed

- **Lumina-Image 2.0: the Gemma-2 encoder runs with eager attention.**
  transformers 5.4 picked SDPA by default, which skips Gemma 2's attention
  logit soft-capping; newer versions only offer eager. The conditioning, and
  the image, silently depended on the transformers version.
- **MiniMax-H3 image-to-video no longer fails with "tensors on cuda:0 and
  cpu"**: a transformers 5.4.0 defect in the Qwen3-VL vision tower under leaf
  offload, gone with the 5.22.2 pin.

## [0.6.1] — 2026-11-18

### Changed

- **`video-concat` 1.2.0 keeps the audio.** When at least one clip has an audio
  track the joined file has one (48 kHz stereo AAC); a silent clip gets silence
  of its own length. New param `audio` (default `true`); `false` gives the
  former silent output. Clips that are all silent still give a silent file.
  `media.has_audio(path)` is the new probe.

## [0.6.0] — 2026-11-18

### Added

- **`video-concat` 1.1.0**: three optional params, defaults unchanged. `size`
  (`first` | `smallest`): the output canvas is the first clip's, or the smallest
  clip's so that no clip is scaled up (a 720p clip joined to a 480p one gives a
  480p file). `fit` (`pad` | `crop`): a clip of another aspect ratio is
  letterboxed or fills the canvas. `skip_join_frame`: drops the first frame of
  every clip after the first (a clip continued from the previous one's last
  frame repeats it).
- **FLUX.2 [klein] 4B backend** (`flux2-klein`, extra `[flux2-klein]`, in
  `[runtime]`). Apache-2.0 3.9B flow DiT + Qwen3-4B encoder + FLUX.2 VAE on
  the unchanged diffusers 0.40.0 pin. Text-to-image (4 steps, guidance 1.0)
  and reference editing: `source_image` (one image or a list) is a condition
  for an instruction, through the same resident pipe — no `strength`, output
  at the reference's size. klein Base 4B (true CFG, negative prompt) loads
  with `base_model=black-forest-labs/FLUX.2-klein-base-4B`.
- **Single-file formats**: BFL bf16, BFL scaled fp8 (dequantized in memory,
  fp8-resident), unsloth GGUF. NVFP4 is refused. The transformer config
  always comes from the base repo (diffusers 0.40 single-file detection only
  knows FLUX.2 [dev]).
- **Per-machine build selection** (`imference_engine.flux2klein.recommend_build`,
  pure Python): `weights_path="auto"` fetches the transformer build measured
  for the card's total VRAM and sets the encoder storage — `full` (bf16,
  ≥ 22 GiB), `balanced` (Q8_0 + fp8 encoder, ≥ 14), `compact` (Q4_K_M + fp8,
  ≥ 11.5), `offload` (Q8_0, model offload, ≥ 7), `minimal` (Q4_K_M, group
  offload). `build.runtime_kwargs()` gives the matching `RuntimeConfig`
  offload fields. Env: `FLUX2_KLEIN_ENCODER`, `FLUX2_KLEIN_FP8_STORAGE`.
- **ERNIE-Image backend** (`ernie-image`, extra `[ernie-image]`, in `[runtime]`).
  Baidu's Apache-2.0 8B flow DiT + Ministral-3-3B encoder + FLUX.2 VAE on the
  unchanged diffusers 0.40.0 pin. Text-to-image only (8 steps, guidance 1.0 for
  Turbo); `backend_options={"shift": x}` overrides the fixed flow shift for one
  request. Loads unsloth GGUF, the Comfy-Org bf16 single file, or a diffusers
  repo. The upstream prompt enhancer is never loaded (`use_pe=False` on every
  call). `weights_path="auto"` picks among five measured builds
  (`imference_engine.ernieimage.recommend_build`): `quality` (Q8_0, ≥ 22 GiB),
  `balanced` (Q5_K_M + fp8 encoder, ≥ 15), `offload` (Q8_0, model offload,
  ≥ 11.5), `compact` (Q4_K_M, model offload, ≥ 7.5), `minimal` (Q4_K_M, group
  offload). Env: `ERNIE_IMAGE_ENCODER`.
- **Lumina-Image 2.0 backend** (`lumina2`, extra `[lumina2]`, in `[runtime]`).
  Alpha-VLLM's Apache-2.0 2.6B flow DiT + Gemma-2-2b encoder + FLUX.1 VAE, for
  the anime finetunes built on it (Neta Lumina, NetaYume). Text-to-image only,
  true CFG (30 steps, guidance 4.0, negative prompt honored).
  `backend_options`: `shift`, `cfg_trunc_ratio`, `system_prompt`. Loads
  transformer-only single files, ComfyUI **all-in-one** files (only the
  transformer tensors are read — diffusers cannot load them), GGUF, or a
  diffusers repo. `weights_path="auto"` picks among five measured builds
  (`imference_engine.lumina2.recommend_build`): `full` (bf16, ≥ 18 GiB),
  `balanced` (bf16 + fp8 encoder, ≥ 15), `compact` (Q8_0, ≥ 11.5), `offload`
  (Q8_0, model offload, ≥ 5.5), `minimal` (Q4_K_M, group offload). Env:
  `LUMINA2_ENCODER`.
- `validation/stage_lumina_slim.py` builds the mirror-only base
  `imference/Lumina-Image-2.0-bf16` (Gemma encoder re-saved in bf16: 5.2 GB
  instead of 10.4, with the Gemma Terms of Use attached); the backend prefers
  it when `IMAGE_MODEL_CDN` serves it.
- `core/gguf.py`: `dequantize_non_linear`, shared by the GGUF-loading backends.
- **LoRAs on FLUX.2 klein and Lumina-Image 2.0** (`loras=` on `generate`),
  GPU-validated on the bf16, GGUF and model-offload builds of both backends
  (klein also under group offload and for editing). `managers/lora_inspect.py` now tells
  FLUX.2 klein from FLUX.1 (block count, projection width, trainer metadata)
  and Lumina-Image 2.0 from Z-Image (hidden size) — the pairs share a key
  layout and were previously refused as the other family.
- **LongCat-Image backends** (`longcat`, `longcat-edit`; extra `[longcat]`, in
  `[runtime]`). Meituan's Apache-2.0 6B flow DiT + Qwen2.5-VL-7B encoder + FLUX
  VAE on the unchanged diffusers 0.40.0 pin. `longcat`: text-to-image (50 steps,
  CFG 4.0; `backend_options.prompt_rewrite` opt-in). `longcat-edit`: instruction
  editing of `source_image`, LongCat-Image-Edit-Turbo by default (8 steps,
  guidance 1.0). No GGUF loader exists for this transformer, so
  `longcat.recommend_build` picks fp8 or bf16 STORAGE (transformer and encoder)
  and the offload mode per VRAM: 19.6 GB resident, 13.1 / 10.3 GB with model
  offload. A checkpoint repo contributes only its index, scheduler and
  transformer; the 16.6 GB encoder is mirrored once (`base_model`). Env:
  `LONGCAT_TRANSFORMER`, `LONGCAT_ENCODER`.
- `core/fp8.py`: `apply_fp8_storage` — fp8 encoder storage that keeps
  `model.dtype` at bf16 (pipelines cast embeddings and latents to it).
- `validation/stage_r2.py --repo-patterns REPO --patterns …`: stage a repo with
  explicit patterns and its own manifest.
- **Qwen-Image-Layered backend** (`qwenimage-layered`): decomposes
  `source_image` into RGBA layers. `MediaResult.layers[i]` carries the layers
  (background first) and `media[i]` the recomposed image; backends opt in
  through the new `PipelineBackend.split_output` hook (default: no layers).
  `backend_options`: `layers`, `resolution`. Runs as a lite build
  (`weights_path="auto"`: GGUF Q4_K_M + NF4 encoder, 20 GB on an RTX 3090,
  ~8 s per step — no Lightning LoRA exists for it).
- **Qwen-Image-2512 + a text-to-image lite build** on the `qwenimage` backend:
  a `.gguf` transformer (or `weights_path="auto"`, which fetches the 2512
  Q4_K_M) loads with lightx2v's Lightning LoRA (4 or 8 steps, CFG 1.0) and the
  NF4 encoder loaded for the encode phase — the Qwen-Image-Edit recipe, shared
  through `qwenimage/lite.py`. 9.2 s per 1024² image and 21 GB on an RTX 3090;
  14.9 GB with model offload. `qwenimage.builds.recommend_build` picks the
  offload mode per VRAM. Env: `QWEN_IMAGE_LIGHTNING` (4 | 8 | none). img2img
  works on the lite build. Qwen-Image and Qwen-Image-2512 share one base
  (`Qwen/Qwen-Image`).
- **Z-Image base** (undistilled `Tongyi-MAI/Z-Image`, true CFG) validated on the
  existing `zimage` backend — no code change; recipe and measurements in
  `imference_engine/zimage/README.md` (use model offload on 24 GB cards).
- `managers/builds.py`: the build record (`ModelBuild`) and picker shared by the
  multi-build backends (pure Python).
- `validation/stage_r2.py`: `flux2-klein`, `ernie-image` and `lumina2` staged by default; `--repo-files` is
  an engine-neutral alias of `--wan-gguf` for single-file builds.

### Fixed

- **GGUF files that quantize a non-linear layer no longer crash** (ERNIE-Image):
  diffusers 0.40 only runs `nn.Linear` quantized and left the patch-embedding
  `Conv2d` as packed bytes. The ERNIE backend dequantizes such weights at load.

## [0.5.2] — 2026-11-05

### Fixed

- **`download_parallel` no longer accepts a range the server cut short.**
  `http.client` returns `b""` (no `IncompleteRead`) when a 206 body closes
  early; the `.part` file is preallocated, so the short chunk left a zero-filled
  hole that passed the size check. In prod this zeroed 64 MB of the cached
  `sdxl-vae-fp16-fix`: every SDXL image on that pod came out the same flat
  gray, reported ok. Each chunk must now land byte-exact (else retried), and
  all chunks must be written before the rename. Covers CDN base components,
  LoRAs and Qwen-Edit lite. Already-corrupted files are NOT repaired: delete
  them (check `sha256sum` against the source).
- **A uniform (single flat color) image is failed per image** with a
  `GenerationError` ("degenerate output") instead of being returned as a
  success. It can only come from a decoder that ignores its input (corrupt
  VAE / base weights, broken kernels).

## [0.5.1] — 2026-10-28 (staged as `v0.5.1.dev1`: the first GPU memory fix, completed after a GPU stress run)

### Changed

- **`inpaint` tool disabled** (`available: false`): img2img on a pre-filled
  crop does not repaint the mask convincingly (prod tests on sdxl, zimage and
  anima: subjects pasted into the box, hard edges, anima paints skin). The
  tool is hidden from the catalog, the export and `run_tool`; the
  implementation stays for a per-step latent-blend inpaint.
- **`interpolate`: 2x only, clips up to 10 s** (was 2x / 4x, 60 s). 4x costs
  ~3x the 2x time and a long clip held the `tools-gpu` worker for minutes
  (RTX 4060 Ti, 24 fps, per second of video: 2x 8 s at 720p / 17 s at 1080p,
  4x 22 s / 50 s). `factor: 4` and longer clips now answer `invalid_input` /
  `too_large`. Re-export the catalog (API, Desktop).
- **AI image tools write WebP by default** (upscale, erase-object,
  restore-faces, remove-background; manifests 1.1.0): new `format` param,
  `webp` (lossy q92, method 2, alpha kept) or `png` (lossless). Masks stay
  PNG, and so does a result over 16383 px a side (WebP's limit). Files are
  ~15-50x smaller and the encode faster (64 MP upscale: 1.8 s vs 31 s).
  **Breaking** for a client that assumed `.png`: read `data[].format`.
- **PNG written at `compress_level` 1** (was 6): 6x faster for ~16% more
  bytes; it was half of an upscale task (64 MP: 31 s -> 5 s).
- **`upscale`: `tile=0` (whole image) or a big tile that runs out of GPU
  memory falls back to 256-px tiles** (same pixels) instead of failing: x4 of
  a 4 MP image whole does not fit in 16 GB.

### Fixed

- **Tools GPU memory on a shared worker** (`tools-gpu` keeps every tool warm
  on one GPU; prod: the eraser ended out of memory). CUDA sessions use
  `kSameAsRequested` + `HEURISTIC` cuDNN search (optional
  `ORT_CUDA_MEM_LIMIT_MB`), and a light tool that hits OOM releases the warm
  sessions and retries once. Completed after a GPU stress run:
  `CUBLAS_STATUS_ALLOC_FAILED` / `cudaErrorMemoryAllocation` (sessions created
  on a full GPU) are now `oom`, not `internal`, so they retry too; a request
  still out of memory after the retry releases what it reserved, and the
  failed attempt's frames are cleared first (they kept its session alive past
  `release()`). Before, one too-big request left the GPU full and every next
  tool on the worker failed.

## [0.5.0] — 2026-10-16 (staged as `v0.5.0.dev1`…`v0.5.0.dev5`: dev2 renamed the cloud queue `tools-light` to `tools-gpu`, dev3 keeps the NF4 encoder loaded between Qwen-Image-Edit edits when VRAM allows, dev4 warms the Lightning LoRA and the NF4 encoder with the base, dev5 edits small Qwen-Image-Edit inputs at their own size (0.5-1 MP) instead of ~1 MP)

### Added

- **Editing tools** (`imference_engine.tools`): a catalog of small editing
  tools that run the same code locally and in the cloud. One JSON manifest per
  tool (inputs, params, weights, runtimes, cloud queue, price, license),
  validated params, typed errors (`invalid_input`, `too_large`,
  `unsupported_runtime`, `weights_missing`, `oom`, `timeout`, `internal`),
  named progress stages, and one entry point `run_tool(tool_id, inputs,
  params)`. Tools: resize, crop, convert/compress, strip-metadata, video
  trim/concat/convert (ffmpeg), upscale (Real-ESRGAN), remove-background
  (BiRefNet-lite / ISNet / U2-Net-p), erase-object (LaMa), segment
  (MobileSAM), describe (Florence-2), interpolate (RIFE), restore-faces
  (GFPGAN, local-only until its license is reviewed), and vary / inpaint /
  outpaint on top of `Engine.generate` (any backend, no inpaint pipeline).
  Contract between engine, workers, API, Desktop and MCP: `docs/tools.md`.
- **Instruction editing**: new `qwenimage-edit` backend
  (`QwenImageEditPlusPipeline`, Qwen-Image-Edit 2509 / 2511; diffusers repo id
  or single-file transformer + `base_model`, default `Qwen/Qwen-Image-Edit-2511`)
  and the `instruct-edit` tool (instruction + up to 2 reference images, steps /
  guidance overrides, output resized back to the input size). Vary / inpaint /
  outpaint refuse an edit model, instruct-edit refuses a non-edit model.
- `Engine.registered_models()`, `Engine.model_backend(name)`.
- Extras `[tools]` (Pillow, numpy, onnxruntime, imageio-ffmpeg) and
  `[tools-torch]` (+ torch, transformers for describe).
- `python -m imference_engine.tools` (list / show / export / run / weights)
  and `validation/stage_tools_r2.py` (mirror the tool weights on R2, convert
  Real-ESRGAN .pth to ONNX, write sha256 back into the manifests).

### Not validated yet

- Real weights: the ONNX contracts are covered by synthetic graphs in
  `tests/test_tools.py`; run each tool once on real weights after staging.
- describe (Florence-2), vary/inpaint/outpaint and instruct-edit on a real
  model (GPU). The qwenimage-edit backend matches diffusers 0.40's
  `QwenImageEditPlusPipeline` signature but has not rendered an image yet.

## [0.4.5] — 2026-10-01

### Added

- **LoRAs on Z-Image, Krea 2 and Anima** (`loras=` on `generate`, same
  contract as SDXL: unfused, applied on the resident pipe, deactivated after
  the request, family-checked). The header inspector recognises Z-Image,
  Krea 2 and Anima LoRAs (trainer metadata + key layouts) and no longer reads a
  DiT's `attn2.to_k` width as an SD cross-attention width.
- **Anima img2img.** diffusers 0.40's `AnimaAutoBlocks` switch to img2img on an
  `image` input: `make_img2img` returns the t2i pipe and the inference kwargs
  carry `image` / `strength` (previously `NotImplementedError`).

### Fixed

- **Krea 2 LoRAs on the fp8-resident transformer.** peft creates the adapter
  in the wrapped layer's dtype (fp8) and CUDA has no fp8 addmm
  (`"addmm_cuda" not implemented for 'Float8_e4m3fn'`): adapter tensors are
  upcast to bf16 after loading, and group-offload hooks are re-applied so they
  don't onload the stale fp8 copies.
- **kohya / lora_down-up Anima LoRAs** loaded nothing through diffusers 0.40
  (no error until `set_adapters`): `anima/lora_convert.py` rewrites them to the
  ComfyUI `lora_A`/`lora_B` layout, alpha/rank baked in.

GPU-validated on an RTX 3090 24 GB: Z-Image t2i + img2img, Krea 2 resident and
group offload + fp8, Anima t2i + img2img — each LoRA changes the render, the
next request without it is pixel-identical to the base. Krea 2 under group
offload: a LoRA request is ~2x slower (adapters stream with their groups).

## [0.4.4] — 2026-09-30

### Fixed

- **SDXL LoRAs only applied to the first request on a resident pipe.** On SDXL
  `set_adapters([])` raises in diffusers 0.40, so the per-request deactivate
  fell back to `disable_lora()` and nothing re-enabled the layers: every later
  request rendered WITHOUT its LoRA while logging it as active. `apply()` now
  calls `enable_lora()` after `set_adapters`, and `deactivate()` calls
  `disable_lora()` directly. GPU-checked (RTX 4070 8 GB, model offload):
  t2i+LoRA, img2img+LoRA, t2i+LoRA again (bit-identical to the first), then a
  LoRA-less render.
- **SDXL LoRAs + img2img.** LoRAs were applied on the per-request img2img
  wrapper, so the adapter bookkeeping was lost while the weights stayed in the
  shared UNet/text encoders; the next request with the same LoRA reloaded it
  under a taken adapter name and failed. LoRAs are now applied on the resident
  pipe before the wrap (and deactivated on it).
- **Same `adapter_name`, different file** no longer silently reuses the old
  weights: the loaded adapter is deleted and the new file loaded.
- **A failed LoRA load** deletes the half-injected adapter, so the next request
  can load that name again.

### Added

- **LoRA family check** (`imference_engine.managers.lora_inspect`):
  `inspect_lora(path)` reads the safetensors header only (no torch) and detects
  the target family from trainer metadata, key layout or cross-attention width.
  `generate(loras=...)` refuses a LoRA identified for another family with a
  readable error; unrecognized layouts are let through. Non-safetensors files
  (pickled `.pt`/`.ckpt`) are refused.

### Changed

- URL-sourced LoRAs now download to `<IMAGE_MODEL_CACHE>/_loras` when
  `IMAGE_MODEL_CACHE` is set and `IMAGE_LORA_CACHE` is not (was
  `$HF_HOME/image/_loras` regardless).

## [0.4.3] — 2026-08-28

### Fixed

- **Krea 2: single-file checkpoints with mixed float dtypes no longer crash
  mid-inference.** Some finetune tooling saves fp32 biases (or norm scales)
  next to bf16/fp8 weights; `load_state_dict(assign=True)` kept them fp32 and
  the first denoising step died with `RuntimeError: self and mat2 must have
  the same dtype, but got Float and BFloat16` (hit in production with a
  civitai fp8_scaled finetune carrying 7 fp32 biases — same failure family as
  the Illustrious SDXL fp32 biases). `prepare_krea2_state_dict` now unifies
  EVERY floating tensor to the compute dtype after dequantization, matching
  `from_pretrained(dtype=...)`. Side effect: the official file's fp32 norm
  scales are now bf16 too (upstream-canonical; renders shift imperceptibly
  vs. v0.4.2 at the same seed).

## [0.4.2] — 2026-08-28

### Added

- **Krea 2: quantized-checkpoint dequant streams through the GPU.** The
  fp8/int8 conversion multiplies in fp32 on CPU (~25 s of the cold load on a
  datacenter pod); with a CUDA device present, the per-tensor math now runs on
  GPU — ONE tensor at a time (<1 GB peak VRAM, largest layer ≈ 100 MB
  quantized), result immediately back to CPU in bf16, so it cannot OOM even on
  8 GB cards. Any device error falls back to the CPU path for the remaining
  tensors. ``prepare_krea2_state_dict`` gains an optional ``device=``;
  ``comfy_convert.rotate_weight`` now builds its Hadamard on the weight's
  device (no-op for the H3 offline converter, which stays CPU).

- **Krea 2: ComfyUI int8 "ConvRot" checkpoints load as-is.** After the fp8
  wave, the other dominant civitai Krea 2 format (aimed at pre-fp8 cards —
  RTX 3000 and older; several popular finetunes ship *only* int8):
  ``<base>.weight`` int8 block-Hadamard-rotated + per-output-channel
  ``.weight_scale`` + per-layer ``.comfy_quant`` JSON config.
  ``krea2/convert.py`` now detects the triplet (gated on the WEIGHT dtype —
  scaled-fp8 files can carry ``.comfy_quant`` tags too) and dequantizes
  exactly via the vendored comfy-kitchen ConvRot dequant already shared with
  the MiniMax-H3 converter (verified byte-level against Comfy-Org/Krea-2
  ``int8_convrot``: ``{"format": "int8_tensorwise", "convrot": true,
  "convrot_groupsize": 256}``). Previously these files were **silently
  corrupted** — the ``.weight_scale`` keys matched the scaled-fp8 path, which
  multiplied without un-rotating. The fp8-resident auto now covers all
  quantized sources (fp8 or int8 — ~13 GB resident; ``KREA2_FP8_STORAGE``
  still overrides), int8 tensors without a recognized config are refused
  loudly (int4/nvfp4/mxfp8 too), and ``prepare_krea2_state_dict``'s flag is
  now ``source_was_quantized``.

## [0.4.1] — 2026-08-28

### Added

- **User LoRAs on SDXL** (`generate(loras=[{source, weight, adapter_name}])`
  — `path`/`url` accepted as aliases; the pre-LoRA `loras=` warn-and-ignore
  survives on every other backend via the new
  `PipelineBackend.supports_loras` gate). New `managers/lora.py` LoRAManager,
  ported from the legacy sdxl-multimodel worker with the Wan loader's
  lessons: adapters applied with `set_adapters` and **never fused**,
  deactivated in a `finally` after every request (resident ModelManager pipes
  stay clean), loaded in the offline-safe `(dir, weight_name)` form,
  per-pipe adapter cache (LRU-evicted beyond `MAX_CACHED_LORAS`, default 5)
  that dies with the pipe on eviction. URL sources download through the
  engine's parallel downloader into an LRU-pruned cache dir
  (`IMAGE_LORA_CACHE` / `RuntimeConfig.lora_cache_dir`). A failed LoRA load
  fails the request as an error result — it never silently renders without
  the LoRA. `validation/validate.py` passes an optional per-entry `loras:`
  stack through. 13 GPU-free tests.

### Fixed

- **Prompts with lone UTF-16 surrogates no longer crash the tokenizer.**
  Broken copy-pastes (an emoji/astral codepoint split in half) survive
  JS strings → JSON → Python and then kill the Rust fast tokenizer at the
  PyO3 boundary with the opaque `TypeError: TextEncodeInput must be
  Union[...]` (hit in production via the desktop sidecar with a pasted
  Chinese prompt). All three engines now strip lone surrogates at their
  `generate()` boundary (`core/text.py`, warning logged) — valid text is
  passed through untouched, real emoji included.

### Added

- **Group offloading for the image engine** (`offload_mode="group"`, env
  `IMAGE_OFFLOAD_MODE`; default `"model"` = unchanged behavior). With
  `enable_offload=True` and mode `"group"`, the ModelManager wires diffusers
  group offloading instead of `enable_model_cpu_offload`: the backend's
  compute module (unet/transformer) streams **block-by-block** with a
  CUDA-stream prefetch, text encoders go leaf-level, the VAE stays resident.
  Peak VRAM drops to ~5-6 GB even for the 12-20B DiTs, so FLUX / Qwen-Image /
  Krea 2 become runnable on 8 GB cards — at the cost of host RAM holding the
  full pipe and PCIe-bound step times. **GPU-validated 2026-08-27** (RTX PRO
  4000 Blackwell): Krea 2 12.9B renders in 108.8 s at a **5.9 GB peak** (vs
  82.9 s fp8-resident), pixel-identical output. CUDA-only; falls back to model
  offload elsewhere or on any wiring failure. Host buffers are **UNPINNED by
  default** (`low_cpu_mem_usage=True`): pinning the multi-GB pipe kills the
  process under a container RLIMIT_MEMLOCK cap (8 MB on vast.ai/Docker —
  SIGKILL, no traceback) and, on a low-RAM Windows host, fails as a
  "CUDA error: out of memory" whose async report poisons the CUDA context
  (observed on the desktop sidecar). Unpinned measured ~free on a datacenter
  pod; `IMAGE_GROUP_PINNED=1` opts back in (refused under a small memlock).
  **Krea 2's fp8-resident composes with group offloading** (GPU-validated:
  83.6 s / 4.7 GB peak VRAM for the 12.9B — faster than the bf16 group run,
  half the bytes per streamed block; render identical) and halves the HOST RAM
  footprint (~13 GB transformer instead of ~26) — the difference between
  fitting and swapping on a 32 GB machine. Works with every image backend via
  `get_compute_module` (Anima's modular pipe falls back to model offload when
  it exposes no compute module).

- **Krea 2 (Turbo) image backend** (`imference_engine.krea2`, engine id
  `krea2`) — Krea AI's 12.9B single-stream flow-matching DiT (Qwen3-VL-4B
  text encoder tapped at 12 layers, Qwen-Image VAE), riding the existing
  `Krea2Pipeline` from the pinned diffusers 0.40.0. Built for the
  **civitai/ComfyUI Turbo finetune ecosystem**: transformer-only single-files
  in the NATIVE key layout, predominantly ComfyUI "scaled fp8". diffusers has
  no `from_single_file` for Krea 2 (issue #14122, PRs #14126/#14264 unmerged)
  and no scaled-fp8 path, so `krea2/convert.py` normalizes the file IN MEMORY
  at load — prefix strip → exact per-tensor fp8 dequant (`w = fp8 ×
  weight_scale`) → native→diffusers key remap (vendored from InvokeAI,
  Apache-2.0; matches the unmerged upstream PR) — then composes with the base
  repo's components (`base_model` REQUIRED, e.g. `krea/Krea-2-Turbo`; gated,
  Krea 2 Community License). fp8 checkpoints stay **fp8-resident** (~13 GB,
  layerwise float8 storage + bf16 compute; `KREA2_FP8_STORAGE=1|0` overrides
  the auto). Turbo defaults: `num_steps=8`, `guidance_scale=0.0` (Krea CFG
  convention: 0 = off, velocity `cond + g·(cond−uncond)`); `negative_prompt`
  only acts when g > 0; scheduler name ignored; **t2i only** (no diffusers
  img2img yet — upstream PR #14290). New `[krea2]` extra (byte-identical to
  the other image extras, folded into `[runtime]`), GPU-free unit tests
  (`test_krea2_convert`, `test_krea2_backend_flags`), a gated e2e smoke
  (`IMFERENCE_TEST_KREA2_PATH`/`_BASE`), and a `base_models.yaml` validation
  row (Comfy-Org/Krea-2 `krea2_turbo_fp8_scaled`). **GPU-validated e2e
  2026-08-27** (RTX PRO 4000 Blackwell 24 GB): the official Turbo scaled-fp8
  AND a civitai plain-fp8 finetune (GonzaLomo Krea 2 v4.0 — 82.9 s total with
  cached base components) both render clean at seed 42.

## [0.4.0] — 2026-08-26

### ⚠️ Breaking

- **diffusers pinned 0.39.0 → 0.40.0 across EVERY extra** (the 7 image
  backends, `[wan]`, and `[minimax-h3]` — one diffusers repo-wide again).
  0.40.0 ships H3's PR #14355, which is what unblocks the fold. Consumer
  impact: mixed-rank LoRAs without alpha keys now load at their intended
  scale (upstream fix — previously arbitrary and key-order-dependent), and
  Flax/`Flax*` classes are gone from diffusers (unused here). GPU-validated
  in full on 2026-08-26 (RTX PRO 4500 Blackwell, torch 2.11+cu128): 7 image
  backends + Wan t2v/i2v + H3 — see `validation/README.md` for the caveats
  (qwenimage engine-residency path needs a ≥48 GB card).
- **Version 0.4.0** (dependency-combo change per RELEASING.md). Also re-syncs
  `imference_engine.__version__`, which had drifted to "0.3.1" while
  pyproject said "0.3.4".

### Added

- **MiniMax-H3 video backend** (`imference_engine.minimax_h3`) — joint
  **video + audio** generation (33B DiT + Qwen3-VL-32B conditioner, Modular
  Diffusers). New `MiniMaxH3Engine` / `MiniMaxH3RuntimeConfig` (`H3_*` env
  contract), `MiniMaxH3Backend` as the second `VideoBackend` arch
  (`minimax_h3`), one builtin variant `minimax-h3` serving **both** t2v and
  i2v (`image`/`last_image` keyframes route the task — one resident pipeline
  covers both). Quant profiles `int8` (torchao weight-only v2, on-the-fly or
  from a pre-quantized mirror staged with the new
  `validation/stage_h3_int8.py`) and `bf16`; offload modes `block` (24–32 GB
  VRAM) / `leaf` (12–16 GB) / `none`. Engine-side mirrors of the model's
  constraints (`17n+5` frames, 5–15 s @ 24 fps, mod-32 canvas) fail fast
  before any weights load. New `[minimax-h3]` extra and
  `validation/validate_h3.py` GPU harness.
  ⚠️ **Requires unreleased diffusers** (PR #14355) — cannot coexist with the
  repo-wide `diffusers==0.39.0` pin, so it runs in a dedicated venv until the
  PR ships in a release. **Validated e2e 2026-08-05** on the PR head
  (t2va render + soundtrack from a ComfyUI-sourced int8 tree; ~14.9 s/step at
  960×544×124f, ~21 GB VRAM under `block` offload, RTX 6000 Ada).
  See `imference_engine/minimax_h3/README.md`.
- **ComfyUI/civitai MiniMax-H3 checkpoint support** (offline conversion) — new
  `imference_engine/minimax_h3/comfy_convert.py` (pure-torch: exact ConvRot
  int8 dequantization via the deterministic block-Hadamard, original-layout →
  diffusers key mapping vendored from the PR's convert script, audio-VAE
  weight-norm resynthesis) and `validation/stage_h3_from_comfy.py`, which
  builds a loader-ready modular tree from the four Comfy-Org/civitai
  single-files (**~67 GB downloaded instead of ~124 GB**; `--profile int8`
  emits a ~35 GB torchao-requantized tree, `bf16` a full-fidelity one). The
  engine itself is unchanged — it keeps consuming modular trees. "Pruned" DiT
  repackages (low-rank `adaln_t_table` architecture) and int4/nvfp4 files are
  detected and refused with an explanation. Covered by GPU-free unit tests
  (`tests/test_h3_comfy_convert.py`).
- **`MediaResult.audio` / `MediaResult.sample_rate`** — new optional fields
  carrying a generated soundtrack (`(channels, n)` float32 numpy waveform +
  Hz). `None` for images and video-only backends (Wan); non-breaking.
- **`VideoBuildContext.offload_mode` / `.attention_backend`** — optional
  arch-specific knobs (defaulted; existing backends unaffected).

### Changed

- **MiniMax-H3's dedicated-venv era is over.** PR #14355 shipped in diffusers
  0.40.0 (2026-08), so `[minimax-h3]` pins `diffusers==0.40.0` — the same
  repo-wide pin as every other extra — instead of documenting a
  `pip install git+...@refs/pull/14355/head` side-install; the loader's guard
  message now points at a stale-venv reinstall. Supersedes the "requires
  unreleased diffusers" warning on the H3 entry below. Prod stays on the
  validated torch 2.11+/cu128 combo even though released 0.40.0 dropped the
  PR head's `torch.nn.functional.ScalingType` import (the source of the old
  torch>=2.10 floor).
- **`torch_dtype=` → `dtype=` across all backends** (sdxl, sd15, zimage,
  flux, chroma, qwenimage, anima, wan; H3 already used `dtype`). diffusers
  0.40 deprecates `torch_dtype` (removal slated for v1.0) and transformers 5
  prefers `dtype` — both accept it today, so this is warning-hygiene, not a
  behavior change.
- **Shared video catalogs across engines.** Video rows are now validated
  against every *known* video arch (`imference_engine.video.KNOWN_VIDEO_ARCHS`)
  and each engine registers only its own — one `models.yml` can carry `wan`
  and `minimax_h3` rows without either engine rejecting the other's (a typo'd
  arch still fails loudly). Previously `WanEngine` raised `CatalogError` on any
  non-wan video row.

### Fixed

- **transformers pinned 5.1.0 → 5.4.0 (image extras; `[wan]` floor ≥5.4,
  `[minimax-h3]` floor ≥5.3).** The RELEASED diffusers 0.40.0 H3 text-encoder
  step diverged from the validated PR #14355 head: it now calls
  `Qwen3VLProcessor.create_mm_token_type_ids` (transformers ≥5.2) and passes
  `mm_token_type_ids` into the Qwen3-VL forward, which the model only accepts
  from transformers **5.3.0** — on 5.1.0 the pipeline fails with
  `AttributeError: 'Qwen3VLProcessor' object has no attribute
  'create_mm_token_type_ids'`. Caught by `validate_h3.py` on the 0.40
  validation pod (2026-08-26); H3 renders green on 5.4.0 (124f + soundtrack,
  int8 R2 mirror, block offload). The whole stack (7 image backends, Wan
  t2v/i2v, H3) was re-validated on the final combo: diffusers 0.40.0 +
  transformers 5.4.0 + peft 0.19.1 + torchao 0.18 + accelerate 1.12.0.
- **peft pinned 0.18.1 → 0.19.1 (all extras); torchao floor raised to 0.18 in
  `[minimax-h3]`.** peft 0.18.1's LoRA torchao dispatcher imports
  `LinearActivationQuantizedTensor`, removed in torchao 0.18 — with torchao
  importable in the venv, **any** `load_lora_weights` call crashes
  (`ImportError` at `peft/tuners/lora/torchao.py`). Harmless while H3's
  torchao lived in its own venv; fatal in the unified 0.40 venv where
  `[wan]` (Lightning LoRA) and `[minimax-h3]` (torchao) coexist — caught by
  `validate_wan.py` i2v on the 0.40 validation pod (2026-08-26). peft 0.19.1
  dispatches via `torchao.utils.TorchAOBaseTensor` (v2 API) and coexists with
  torchao 0.18. The torchao floor moves to 0.18 because the R2 int8 mirror
  tree is serialized with it.
- **`protobuf` added to every image extra and `[wan]`.** transformers 5.1 needs
  it to convert a slow sentencepiece tokenizer (a base repo shipping only
  `spiece.model`, no `tokenizer.json` — Chroma1-HD does) and otherwise falls
  back to a tiktoken extractor that cannot parse the file
  (`ValueError: tiktoken is required…`). A clean venv built from the extras
  alone never worked for Chroma — earlier validation boxes had protobuf
  transitively. Caught on a clean pod during the 0.40.0 GPU validation
  (2026-08-26).
- **MiniMax-H3 loader: `transformer_ref` no longer streamed from the Hub.**
  `_load_components` passed every null component to `load_components`,
  including the out-of-scope Ref2VA partition whose spec points at the hub
  repo — a cold load would silently start downloading its ~66 GB. Now
  explicitly excluded.
- **MiniMax-H3 int8 load path follows current PR #14355 semantics.** The PR
  head *rejects* `low_cpu_mem_usage=False` with a quantization config (earlier
  drafts required it); the loader and `stage_h3_int8.py` now leave it at its
  default.
- **Test-suite hygiene on torch-installed boxes.** Two `tests/test_device.py`
  cases popped `torch` out of `sys.modules` without restoring it; torch cannot
  be re-imported in the same process, so on machines where it *is* installed
  every later torch-using test failed (40+ failures). Now uses
  `monkeypatch.delitem`, which restores. Also normalized a Windows
  path-separator assertion in `tests/test_offline_snapshot.py`.

## [0.3.2] — 2026-07-17

Bugfix + hardware release: Anima loads on strict-offline workers again, and the
engine runs on AMD GPUs. No API changes — a drop-in upgrade from 0.3.1.

### Added

- **AMD GPU (ROCm) support.** PyTorch's ROCm build masquerades as CUDA
  (`torch.cuda.*` works, device strings stay `cuda:N`), so the engine now runs
  on AMD GPUs with **zero config change** — install the ROCm torch wheel
  (`--index-url https://download.pytorch.org/whl/rocm6.4` on Linux; Python 3.12
  preview wheels from repo.radeon.com on Windows) and `device="auto"` resolves
  to the GPU. New `runtime.device.is_rocm()` helper and `Device.backend`
  property (`"rocm"` on a HIP build, else same as `kind`) for vendor-aware
  logs/UI — `Device.kind` and `torch_str` are unchanged, so all existing
  `kind == "cuda"` branches keep working. The CPU-fallback warning and install
  docs now give the per-vendor torch index instead of assuming NVIDIA.

### Fixed

- **Anima components failed to load offline.** Loading any Anima model on a
  worker with `HF_HUB_OFFLINE=1` left the scheduler, text conditioner, Qwen3 text
  encoder and VAE unset; generation then failed with `'NoneType' object has no
  attribute 'dtype'` from inside the text-encoder block. `modular_model_index.json`
  records each component's source as the **hub repo id**, not a path, so resolving
  the base repo into the offline tree and calling `ModularPipeline.from_pretrained`
  on the local dir was not enough — the component specs still pointed at
  huggingface.co. They are now repointed at the mirrored tree before loading (only
  where the component's subfolder actually exists there, so a component sourced
  from a different repo is left alone and warned about instead of mis-pointed).
  Affects both load paths: single-file DiT + base repo, and the whole modular repo.
  The DiT itself always loaded — the single-file path was never at fault.
- **Anima load failures are no longer silent.** `load_components()` catches
  per-component failures and only *warns*, so a failed load left the attribute
  `None` and surfaced much later as an `AttributeError` in an unrelated denoise
  block. A component that ends up `None` now raises a `RuntimeError` naming it, at
  load time. Note that the offline fast path in `local_repo_dir` trusts any tree
  carrying `modular_model_index.json` without verifying it, so a partially staged
  mirror surfaces here: complete the mirror rather than disabling offline mode.

## [0.3.0] — 2026-07-13

Big release: five new image backends, the unified image+video core, the catalog
loader, offline/CDN staging, and a full GPU re-validation on diffusers 0.39
(all seven image backends + Wan t2v/i2v render end-to-end; the R2 mirror is proven
to serve offline). **It contains breaking API changes — update consumers in
lockstep with the tag.**

### ⚠️ Breaking

- **Result types unified → `MediaResult`.** The image-side `GenerationResult` and
  the video-side `WanVideoResult` are **gone** (no compat shim for
  `WanVideoResult`). Both `Engine.generate()` and `WanEngine.generate_video()`
  now return `MediaResult`. Migrate by reading `.images` / `.frames` (both alias
  `.media`), `.seeds`, `.errors` (`list[GenerationError]`), `.ok`, `.error`. A
  worker importing `WanVideoResult` will fail to import.
- **Public core relocated.** `types.py` is gone; import from the package root
  (`from imference_engine import Engine, RuntimeConfig, MediaResult,
  GenerationError`) or `imference_engine.core.*`. Internals moved to `core/`
  (`result`, `config`, `engine_base`, `backend`) and a new `video/` package.
- **Unified offload knob.** `RuntimeConfig` / `WanRuntimeConfig` now subclass a
  shared `BaseRuntimeConfig` with one `enable_offload` field. The **env contract
  is unchanged** (`IMAGE_ENABLE_CPU_OFFLOAD`, `WAN_ENABLE_OFFLOAD`), but code that
  set the old per-modality Python field must use `enable_offload`.
- **diffusers pinned 0.38.0 → 0.39.0** across `[runtime]` and `[wan]` (kept on one
  shared version). Re-validate any custom `from_single_file` / LoRA code.

### Added

- **Image backends: FLUX.1, Chroma, SD 1.5, Qwen-Image, Anima** — seven total
  (with SDXL, Z-Image), each its own sub-package on the shared `PipelineBackend`
  ABC. Anima is a Modular Diffusers pipeline (repo-id `weights_path`, t2i only).
- **Catalog loader** (`models.yml`) with a 3-layer defaults precedence chain
  (`request > model > engine > GLOBAL_DEFAULTS`); `Engine(catalog_path=...)` /
  `load_catalog()`, image + `kind: video` rows.
- **Unified image+video core** — `MediaResult`, `BaseRuntimeConfig`, `BaseEngine`,
  `Backend` / `VideoBackend` ABCs, a generic `ResidencyManager`, and an `arch`
  registry so a new video architecture (e.g. LTX) plugs in as a `VideoBackend`
  with no engine fork.
- **Offline / CDN staging** — `validation/stage_r2.py` mirrors image base
  components (and, via `--wan-gguf`, Wan GGUF experts) onto an R2/S3 bucket; the
  engine loads bases from `IMAGE_MODEL_CDN` / `WAN_MODEL_CDN` with zero HuggingFace
  contact. `Engine.warm()` / `WanEngine.warm()` deploy-time prefetch.
- **GPU validation harness** — `validation/validate.py` (per-image-engine, base
  model → render → report) and `validation/validate_wan.py` (video), plus
  `--rm-weights`, `--flow-shift` / `--guidance` / `--no-lora` / `--gguf-repo`
  sweep flags and build DIAG logging.
- **Docs** — a vendeur + sidecar/standalone README, the complete cross-engine
  [`docs/reference.md`](docs/reference.md) (env vars, payload, per-engine matrix),
  and the [unified-core](docs/unified-engine-core.md) / [catalog](docs/catalog-design.md)
  design docs.

### Changed

- **Wan i2v default GGUF: QuantStack → `bullerwins/Wan2.2-I2V-A14B-GGUF`.** The
  QuantStack i2v GGUF renders moving-pixel mush on the diffusers 0.39 / torch 2.12
  stack (its `patch_embedding` conditioning tensor dequantizes wrong); the same
  official model from bullerwins is clean. Ruled out by elimination on GPU — not
  the engine, not diffusers 0.39 (Wan code byte-identical to 0.38), not the LoRA.
  T2V is unaffected. **Update prod `models.yml` i2v rows to bullerwins and mirror
  that repo to `WAN_MODEL_CDN`.**
- **Chroma** default `guidance_scale` 4.0 → 2.0 (validated: higher oversaturates).
- **Wan i2v** input image is resized preserving aspect ratio within the
  `width*height` area budget (was hard-resized/squashed).

### Fixed

- **Wan prompt ignored** — the UMT5 input embedding is re-tied to `shared` on load
  (transformers 5.1 left `encoder.embed_tokens.weight` zero-init, so the encoder
  emitted garbage and generation ignored the prompt).
- **Offline cache** — a truncated HF snapshot is now healed instead of poisoning
  the cache (`.hf_complete` marker; the exact bug that ate two FLUX runs).
- **SD 1.5** cold load resolves the `feature_extractor` (safety-checker config).
- **Anima** stops forwarding `guidance_scale` (its modular pipeline ignores it —
  silences a per-render warning; output unchanged).
- Validation harness now honors `IMAGE_MODEL_CDN` / `WAN_MODEL_CDN` (was dropped).

### Validated

All seven image backends and Wan 2.2 t2v + i2v render end-to-end on diffusers
0.39 (RTX PRO 5000 Blackwell, torch 2.12). The R2 base mirror is proven to serve
offline (Anima fully from R2; FLUX/Chroma/Qwen-Image bases from R2).

### Known gaps

- Image LoRA stacking (`LoRAManager`) is not wired — `loras=` is accepted and
  ignored.
- Qwen-Image-Edit and quantized image builds are out of scope for now.
- MPS (Apple Silicon) is untested.

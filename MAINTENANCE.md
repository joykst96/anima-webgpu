# Maintenance guide

English | [한국어](MAINTENANCE.ko.md)

The [README](README.md) only introduces the features. This document is what you need to know to convert and deploy the models yourself or to change the code.

## How it works

| Stage | Model | Format | Notes |
|---|---|---|---|
| Text encoding | Qwen3-0.6B-Base | ONNX fp16, sharded | last hidden state |
| Context adapter | Anima LLMAdapter | ONNX fp16 | dual tokenization (Qwen3 → hidden, T5 → queries); output zero-padded to 512×1024 and multiplied by the T5 token weights |
| Denoiser | Anima DiT 2B (Cosmos-Predict2) | ONNX, int8 weights (MatMulNBits) + int8 activations (DP4A), fp16 I/O | dynamic H/W, RoPE in-graph, attention fused into `MultiHeadAttention` (FlashAttention), NegPip / LoRA-slot inputs |
| Decode | Qwen-Image (Wan 2.1) VAE decoder | ONNX fp32 | CausalConv3d folded to 2D, split into head (global attention) / tail (local convs) |

- Model loading and generation (the engine) run in a worker (`web/workers/engine-worker.js`), so the page stays responsive during the seconds ORT spends creating a session. The page calls the engine only through `web/js/engine.js`, and the engine reports back only through `web/js/host.js`. Add `?worker=0` to the address to run the same engine modules on the main thread (to tell whether a problem comes from the worker).
- About a second after the size, the reference images or the composition controls change, what the next image needs (the WebNN session, the reference K/V, the condition vectors) is built before Generate is pressed. `web/js/preload.js` decides when; `web/js/prepare.js` does the work by calling the same functions as generation. When a new setting affects that work, add it to `prepKey` in `web/js/prep-gate.js`. Inpainting prepares the picture being edited: the inpainting LLLite is added to the model and the picture is encoded once the editor opens, or, after pen strokes, once the pointer leaves the editor (`web/js/inpaint-link.js`). The model is reloaded on its own only when that module is the only thing missing and its weights are cached.
- Samplers and schedulers run in JavaScript. Each step calls the DiT once (CFG 1) or twice (CFG > 1).
- When `WebAssembly.Suspending` exists (Chrome 137+), ORT uses the **JSPI build** (native C++ WebGPU EP). The DP4A int8 matmul and FlashAttention kernels exist only there; otherwise it falls back to the JSEP build. Pinned to 1.26.0 (`?ort=x.y.z` loads another version for testing).
- **Shader replacement** (`web/js/ort-shaders.js`, loaded before ORT): on NVIDIA + Windows the page swaps the WGSL of two ORT kernels, FlashAttention and the DP4A int8 matmul, for faster versions. ORT 1.26's attention shader indexes private arrays with loop variables, which the D3D12 shader compiler spills to memory; unrolling the loops fixes it (1024², 8 Turbo steps, RTX 5070 Ti: standard 12.9 → 8.4 s, fast 11.8 → 7.4 s). Bindings, uniforms and dispatch counts stay ORT's. The matmul is bit-identical; attention rounds differently in the last place, so pixel hashes change. A shader is replaced only when its source matches a known fingerprint, so another ORT version or kernel variant keeps the original; if a pipeline fails to compile, the original is used instead. `?shaders=0` turns it off (for before/after comparisons). When you change the ORT version, compare the new kernels with these, then update the fingerprints or delete the file.
- The VAE runs the head once and the tail in horizontal strips (16-latent halo) — bit-identical to a single call, with peak memory bounded by the strip size. Above 1024² the head's attention also runs per query chunk.
- When the DiT is swapped (model change, precision change, applying LoRAs), the text encoder, adapter and VAE are unloaded and reloaded with it, because ORT WebGPU's buffer cache is only freed once every session on the GPU context is released (pitfall 14).
- **Low-VRAM mode** (advanced option, Standard/Fast only): right before the VAE every WebGPU session is released, which empties that cache, and only the VAE is created again. After the image (also after a failed one) the queue recreates the rest before the next job. Each session carries a recipe for this (`sessions.js` `createSession`): the graph bytes plus functions that re-read the weights from the OPFS cache or the chosen files. Merged LoRA bytes are kept only while the mode is on; a model loaded with LoRAs before the mode was turned on skips it until reloaded. Why: on 8 GB-class cards the buffers left by the VAE push the DiT into shared memory from the second image on, and splitting the VAE into more strips makes it worse (more buffer sizes in the cache).
- **Pixel-head decode** (advanced option, on by default; a browser that has saved its settings before keeps the saved value): decodes with a pixel head (`out/pixel_head/anima_pixel_head.onnx`, `PATHS.pixelHead`) instead of the VAE. The head reads the input of `final_layer.linear` (2048 per token) from the last model call, plus that call's input latent. Server graphs do not expose that tensor, so while the option is on the loader appends an output `pixel_feat` to the DiT graph bytes it received before creating the session (`web/js/onnx-tap.js` — one Cast node and one output appended to the protobuf; same for server, convert-page and user models; the other outputs are unchanged). That is why toggling the option reloads the DiT. The samplers flag the last call through the fifth argument of `denoise`; the queue fetches `pixel_feat` on that call only (with CFG the two branches are combined as `f_u + g·(f_c − f_u)`), and `web/js/pixel-head.js` runs the head once. If the head file is missing, the tap could not be added, or the head run fails, that image is decoded with the VAE (the VAE sessions stay loaded). Images decoded by the head skip the low-VRAM session drop, and the warm-up runs the head instead of the VAE (a single VAE run leaves its buffers in the cache). WebNN dynamic graphs (fp16 and int8 ConvRot, including the LoRA-slot and Spectrum body graphs) get the same output, with two differences (`featHW` in `addPixelTap`). (1) The feature is three-dimensional there, `[1, tokens, 2048]`, so a `Reshape([1, 1, latent height/2, width/2, 2048])` is appended as well. The shape is a constant, so when a resolution change recreates the session (`resizeWebnnDit`) the output is attached again for that size. Merely declaring five dimensions makes session creation fail with a shape-inference error. (2) In the int8 ConvRot graph the last linear layer's input is rotated, so the tensor before the rotation is taken (the rotated one gives 14 dB against the VAE). The head session itself is created on WebGPU even when the DiT runs on WebNN. If the browser rejects the patched graph, the session is recreated from the original graph and that model decodes with the VAE; static graphs (older builds) are not patched. Spectrum never predicts the last step, so the two can be combined. Measured on WebNN (Turbo, Chrome 158): the VAE image is pixel-identical with the output attached, the head image is 30.9–33.4 dB against the VAE, decode 0.11 s → 0.06 s, and peak whole-GPU usage drops from 13.4 to 9.7 GB (fp16) and from 11.7 to 8.1 GB (int8). Measured on Standard/Fast (Turbo 1024², RTX 5070 Ti): decode 0.86 s → 0.08 s, browser GPU process peak 10.3 → 5.9 GB, PSNR against the VAE 29–34 dB (fine patterns come out softer).
- **Spectrum** (advanced option, on by default — a browser that has saved settings keeps its saved value): on skipped steps the blocks are not run at all; the feature forecast from earlier steps goes through the output layer (the head) only (`web/js/spectrum.js`). The feature is the input of `final_layer`'s LayerNorm (the last block's output) — the `final_layer.linear` input that the pixel head reads has already been modulated by σ and cannot be used. WebNN loads the server's `<graph>_sp.onnx` (body with the feature output) and the head at load time. The standard kernel needs no new graphs: the page appends the feature output `spectrum_feat` in the browser at load (`addSpectrumTap` in `web/js/onnx-tap.js` — always, whatever the setting; values and timings are unchanged when it is not fetched). The head is the one deployed for WebNN, `<dit>_q8a4fns_wnnd_head.onnx` (+ `.data`, fp16, 37 MB), loaded as a WebGPU session on the first image that actually uses Spectrum (`ensureSpectrumHead` in `loader.js`): fed the feature from the standard body (int8 weights) at the same σ it matches the body's output within 0.5 %, so there is no separate head for the standard kernel. On the standard kernel the features are read back and combined on the CPU (Base, 30 steps, CFG 5, 1024²: 78 s → 49 s). Step counts with nothing to skip (Turbo, 8 steps) run as usual without a message; an unsupported sampler or a model without a head is reported once per loaded model. A custom model has the head only if its folder was converted with the WebNN fp16 files.
- **WebNN path (experimental, optional)**: when selected in the advanced options, only the DiT and the VAE run on ORT's WebNN EP (the `ort.all` bundle, loaded as module instances separate from the standard path). The text encoder, adapter and samplers are unchanged. On Windows, recent Chrome and Edge versions (confirmed on 159) run WebNN on ORT's WebGPU provider instead of DirectML; with this model it is 3 times slower, and it accumulates fp16 MatMul sums in fp16, which changes the image. A page cannot choose the provider, so before loading a model the page uses two small computations to tell whether WebNN runs on DirectML (`web/js/webnn-provider.js`); if not, it does not load the model and shows how to create a desktop shortcut. The shortcut carries `--webnn-ort-ignore-ihv-eps` and `--disable-features=WebNNCompilerProcess`, the WebNN flag, a profile folder of its own and this page's address. The second option is needed from Chrome 160 on: 160 compiles graphs in an isolated process where DirectML is not available, so the first option alone falls back to LiteRT. The shortcut wizard's location box takes 259 characters and cuts off the rest, which leaves 32 characters for the page address (in the Edge line). Options have no effect on a browser that is already running, hence the separate profile, which also means a separate model cache and separate settings. The DiT uses a dynamic graph: the page fixes the latent size with `freeDimensionOverrides` when it creates the session, and when a job asks for another resolution it releases the session and creates it again (the Spectrum head and the WebNN VAE too). The weights are not kept in JS; each switch reads them back from the OPFS cache (or the chosen files), so RAM while generating stays at the static-graph level, and a switch takes about 12 s (creating the session takes longer with each output added to the graph: about 6–7.5 s bare, about 1.5 s more for the pixel-head feature output and about 1 s more for the Spectrum feature output). Two weight sets: fp16 (`<graph>_wnnd.onnx`, default) and int8 with ConvRot (`<graph>_wnndr.onnx`, "int8 weights (ConvRot)" in the advanced options; its own shards, about 2.1 GB). The VAE uses fp16 graphs: with `<vae>_head_wnn16.onnx` and `<vae>_tail_wnn16.onnx` present, the head runs once and the tail runs in horizontal strips of equal height (`vae.js` `planWebnnStrips`), because DirectML keeps the buffers of the first run for as long as the session lives; at 1024² this takes about 2 GB less than running it whole. Without them the single graph `<vae>_wnn16.onnx` runs in one call. Also, LoRAs use the same slot scheme as the standard path. NegPip uses the same graphs with the `negpip_mask` input (`…n.onnx`, same shards). Spectrum keeps the feature emitted by the main graph as a GPU tensor and runs only the fp16 head graphs (`…_wnnd_head.onnx`, `…_headk.onnx`) for forecast steps. A model with only the older static 1024² graphs (`<graph>_wnn1024{,n}.onnx`) still loads, for 1024×1024 only. Without `navigator.ml`, without the files, or if session creation fails, the page loads the standard path.

## Accuracy (vs ComfyUI)

Checked directly against ComfyUI v0.43 + anima-base-v1.0 (PyTorch fp32).

| Item | Result |
|---|---|
| Schedulers `simple`/`normal`, samplers `euler`/`er_sde`/`cfgpp_ud10_ab` | ≤2.5e-7 vs a line-by-line port of the originals (float32 rounding) |
| Scheduler `beta`, sampler `euler_ancestral` | ≤2.2e-7 vs ComfyUI's own functions (`beta_scheduler` at 1–200 steps, including the shorter schedules from dropped duplicates; `sample_euler_ancestral` with a stand-in model and injected noise) |
| Initial noise (`web/js/torch-randn.js`) | bit-identical to `torch.manual_seed(seed)` + CPU `torch.randn` float32 (torch 2.14.1, Windows, AVX2) — 32 cases: four resolutions, seeds 0 to 2⁶⁴−1 and negative, lengths that are not multiples of 16, batch 2 |
| SPEED (DCT, spectrum expansion) | 4–6e-8 vs the original `spd_core` |
| Prompt weighting and tokenization | same spans and weights as ComfyUI `token_weights`, same Qwen token sequence |
| One DiT call (same input) | Base 0.8–1.7%, Turbo 1.6–3.0% |
| Where that error comes from | int8 weights (block 32) are under 1%. Most of it is int8 activations (DP4A); the two timestep-embedding layers that contribute the most are kept in fp32 |

The same seed gives the same initial noise as ComfyUI's KSampler (batch 1), so with `euler` the image matches ComfyUI's: Turbo v1.2b, WebNN fp16, 1024², 8 steps, CFG 1, NegPip, 10 scenes × 4 prompt sets — mean absolute pixel difference to ComfyUI bf16 7.9–12.8, the same size as ComfyUI's own int8 vs bf16 (7.4–13.0); with the old RNG it was 62–70 (a different image). The samplers that add noise every step (`euler_ancestral`, `er_sde`, and SPEED's re-noise) still differ: ComfyUI draws that noise on the GPU (`default_noise_sampler`, a CUDA `torch.Generator`), and torch's CUDA kernels split the elements by the GPU's SM count, so the values depend on the graphics card and cannot be reproduced in the page. The page keeps its seeded mulberry32 stream for step noise. With `euler_ancestral` (Turbo, 8 steps) the scene, framing and subject placement follow ComfyUI but pose and details differ (difference 43–61, int8 vs bf16 5–26).

How torch makes the noise (2.14.1, read from the headers, `ATen/core/MT19937RNGEngine.h`, `ATen/core/TransformationHelper.h`, `ATen/native/cpu/DistributionTemplates.h`, `ATen/native/cpu/avx_mathfun.h`): mt19937 seeded with the low 32 bits of the seed; every element first gets a uniform `(u32 & 0xFFFFFF)·2⁻²⁴`; then each block of 16 does Box–Muller with u1 = 1 − x[0..7], u2 = x[8..15], out[j] = r·cos θ, out[j+8] = r·sin θ; if the length is not a multiple of 16, the last 16 values are redrawn from 16 new uniforms (lengths under 16 take a different path). On AVX2 CPUs log/sin/cos are the Cephes float32 polynomials in `avx_mathfun.h`, not libm — with exact `Math.log/cos/sin` 17% of the values differ in the last bits. Only the AVX2 build has that specialization: where `torch.backends.cpu.get_cpu_capability()` reports something else (AVX-512, ARM, …) torch uses the scalar version with `std::log/cos/sin`, so ComfyUI on such a machine can differ from the page in the last bits (not measured).

## Not included — supply your own

This repo ships code only. The following are left out on purpose; the page still runs without the optional ones.

| What | Where it goes | How to fill it in |
|---|---|---|
| Model weights and graphs | `out/dit/`, `out/text_encoder/`, `out/adapter/`, `out/vae/` | Build them from the official releases with the steps under "Converting the models", or download the converted official models from [Hugging Face](https://huggingface.co/joykst96/anima-2b-webgpu-onnx) (license terms apply). |
| Tokenizers (optional) | `tokenizers/{qwen3,t5}/` | `export/prepare_tokenizers.py`. Without them the page loads the tokenizers from the Hugging Face Hub. |
| Tag autocomplete data (optional) | `out/danbooru_tags_kr_20261225.csv` (Korean UI), `out/danbooru_tags_en_20261225.csv` (English UI) | Not in the repo. The page downloads only the file for its UI language and stores the index per language. **Korean**: download `danbooru-tags-backslash-kr-2026-12-25.csv` from [mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr) (CC BY 4.0) and run `uv run tools/convert-tags-kr.py <that.csv> out/danbooru_tags_kr_20261225.csv`; put the dataset's `LICENSE` next to it as `out/danbooru_tags_kr.LICENSE.txt`. **English**: take a CSV with that dataset's descriptions translated into English (columns `tag,category,post_count,definition_en`, tags in plain Danbooru form such as `blue_hair`) and run `uv run tools/convert-tags-en.py <translated.csv> out/danbooru_tags_en_20261225.csv`. The source is CC BY 4.0, so the translation needs the same attribution and `LICENSE`. To move to another release, **change the date in the name** and upload it as a new file (the CSV has no cache policy, so overwriting it under the same name can build the index from an old copy left in the browser or CDN), point `AC_CSV_URL` in `web/js/autocomplete.js` at the new name, and bump `AC_DB_VER` so browsers drop the IndexedDB index built from the old file. Upload the CSV before the page JS. Format: optional header `name,category,post_count,description`, then one tag per line; Korean aliases go after `키워드:` inside the quoted description, comma-separated. If a description has no `키워드:` (the English file), the page shows the description itself without the leading `[category]`. Without the file, autocomplete is just off. |
| Your model list | `web/js/config.js` | The committed file lists only Anima. Generate it from your own list (`export/model-list.yml`, or a separate deployment list) with `gen_models.py`. |
| Converter map | `web/convert/anima2b.map.json`, `anima2b.wnn.map.json` (WebNN) | The shipped map matches the maintainer's template build, and the converter checks template hashes. Regenerate it from your own build with `export/make_convert_map.py` (`--webnn` for the WebNN map) and serve those graphs as templates. |
| Golden baseline | `tools/golden.json` | Pixel hashes depend on the build, ORT version, GPU and driver. Create your own on the first run (see "Development and verification tools"). |

## Converting the models

### Environment

- A ComfyUI that runs Anima (portable recommended). Verified with v0.43.0 + Python 3.13 + PyTorch 2.14 (cu130).
- Extra packages: `onnx`, `onnxruntime`, `onnxscript` (for portable: `python_embeded\python.exe -m pip install ...`).
- Files (Hugging Face): `anima-base-v1.0.safetensors`, `qwen_3_06b_base.safetensors`, `qwen_image_vae.safetensors` from `circlestone-labs/Anima`, and `anima-turbo-lora-v0.2.safetensors` from `circlestone-labs/Anima-Official-LoRAs`.
- A 16 GB GPU is enough (DiT fp32 export peaks around 10 GB). Quantization uses about 10 GB of RAM.
- On Windows, set `PYTHONIOENCODING=utf-8` when redirecting logs to a file (torch.onnx progress output fails under cp949).

### DiT in one go

From the ComfyUI portable root:

```bat
export\build_dit.bat ComfyUI\models\diffusion_models\anima-base-v1.0.safetensors anima
```

For Base and for Turbo (merging `TURBO_LORA` from the top of the script) it runs six steps:

1. `export_dit.py --dynamic --fp32-act` — dynamic-resolution ONNX (fp32 activations, fp16 I/O)
2. `quantize_dit.py --bits 8 --no-exclude --accuracy-level 4 --fp32-t-embed` — int8 weights + DP4A, with only the two t_embedder layers on fp32 activations
3. `fuse_attention.py` — decomposed SDPA → `MultiHeadAttention` (FlashAttention); writes `.fuse_meta.json`
4. `add_negpip.py` — adds the NegPip input `context_v`. NegPip follows the Anima NegPip node of [comfyui-kludge](https://github.com/joykst96/comfyui-kludge) (MIT): a prompt with negative weights gets two contexts, and the cross-attention key reads `adapter output × |w|` while the value reads `adapter output × w`. The graph takes them as two inputs — `context` (read by k_proj) and `context_v` (read by v_proj and its LoRA slot branch). Without negative weights the page feeds the same tensor to both, which gives the original graph's values. The rule for joining the negative prompt — encode it separately, append it after the positive with weights × −strength, drop the negative's `</s>` — lives in the page, `negpipTokens` in `web/js/prompt.js`. The WebNN build runs it with `--graph-only` on the sharded graph, before the LoRA slots
5. `shard_onnx_data.py --shard-mb 400` — splits the weights into 400 MB shards
6. `add_lora_slots.py --rank 48` — LoRA slot graph (shares the shards). 48 is only a placeholder in the served file: just before creating the session, the page resizes each slot to the real rank of the attached LoRAs (128 at most) and removes the branch from layers no LoRA touches (`web/js/onnx-lora.js`). Only a graph whose structure it does not recognise keeps 48. On Standard and Fast, with several LoRAs or a rank above 128, the session uses the plain graph and this one only tells the page where each layer's weight sits in the shards (pitfall 20)

Output: `out/dit/{prefix}_dit_dyn32_q8a4fns.onnx` (plain) / `_q8a4fnLs.onnx` (LoRA slots), and `dit_turbo32` for Turbo.

### DiT post-processing for the page

The page uses `<graph>_f16.onnx` when the precision is "Fast" (the default, `settings.js` — a browser that has saved its settings before keeps the saved value) and `<graph>.onnx` when it is "Standard". Without a "Fast" graph it loads "Standard". For both the plain and the slot graph:

```bash
python -I export/fp16_zones.py <graph>.onnx <graph>_f16.onnx --fast
```

Only the graph changes; it keeps pointing at the original shards. To apply this to every model already on a server in one go, use `export/make_fast_graphs.py`.

### Migrating graphs made before 2026-12-01

Two things changed that day: the NegPip input went from a single sign input (`negpip_mask`) to a value context (`context_v`), and cross-attention padding compaction (`<graph>_x.onnx`, `xattn_compact.py`) was removed (it was an option worth 0.4–0.6 s per image on standard-kernel Turbo). Deployed graphs can be migrated without the checkpoint:

```bash
python export/migrate_negpip.py --src out/dit --out out/dit        # reads and writes graphs only (no weights needed)
```

- The server caches `.onnx` as immutable for a year, so a graph cannot be replaced under the same name. The new-form graphs therefore get an **alias** with a `k` in the name: standard kernel `<b>.onnx` → `<b>_k.onnx`, `<b>_f16.onnx` → `<b>_k_f16.onnx` (rebuilt from `<b>_k.onnx`), likewise `<b>_srT`, `_srR`, `_srRs`; `_x` is dropped. WebNN: `…_wnnd[r]n…` → `…_wnnd[r]k…` (side files are copied under the new names).
- The weight shards, the standard kernel's side files (`.manifest.json` and so on) and the graph names in the deployment config (`config.js`) **stay as they are**. The page looks for the alias first and falls back to the original name (`ditGraphNames` in `web/js/model-files.js`; WebNN tries `k` → `n` → the graph without NegPip). Visitors download only the new graph files.
- When the graph under the original name is old-form (a custom folder converted earlier, a model not migrated yet), the page fills its inputs and runs it as it is, without NegPip (`contextFeed` in `dit-feed.js`).
- Models built from now on are new-form from the start and need no alias. After migrating, regenerate the graph sections of the converter maps (`make_convert_map.py --graphs-only --add-snapref`).

### WebNN graphs (optional)

The graphs used by the advanced option "WebNN (experimental)" are built separately. From the ComfyUI portable root, `<repo>\export\webnn\build_webnn.bat <ckpt> <prefix>` produces the Base and Turbo DiT graphs (dynamic; fp16 and int8 ConvRot weights, each with the NegPip and LoRA slot graphs and the Spectrum main graphs, plus the fp16 Spectrum heads) and the VAE graph (fp16 compute). The int8 weights are rotated (Hadamard over groups of 64 input channels, computed exactly in float64) and quantized to blocks of 32 by `export/webnn/webnn_q8.py --rot 64`; the NegPip and slot graphs are rewritten graph-only with `--like` to share those shards. Without these files the page loads the Standard path. Details (Korean): [export/webnn/README.md](export/webnn/README.md).

### Text encoder, adapter, VAE

```bash
python export/export_adapter.py --comfyui <ComfyUI> --ckpt <anima-base-v1.0.safetensors> --out out/adapter/anima_llm_adapter.onnx
python export/export_text_encoder.py --out out/text_encoder/qwen3_06b.onnx
python export/shard_onnx_data.py --src out/text_encoder/qwen3_06b.onnx --out out/text_encoder/qwen3_06b_s.onnx --shard-mb 400

python export/export_vae_decoder.py --comfyui <ComfyUI> --vae <qwen_image_vae.safetensors> \
  --out out/vae/qwen_image_vae_decoder_dyn32_2d.onnx --dynamic --size 512
python export/chunk_vae_attention.py --src out/vae/qwen_image_vae_decoder_dyn32_2d.onnx \
  --out out/vae/qwen_image_vae_decoder_dyn32_2dc.onnx --chunks 8
python export/split_vae.py --src out/vae/qwen_image_vae_decoder_dyn32_2dc.onnx   # → _head / _tail / _head_a / _attn / _head_b
```

Export the VAE in fp32. `--size` is only the trace size (the graph is dynamic); tracing the fp32 VAE at 1024 can OOM on 16 GB.

### Compressed downloads (optional)

The text encoder, adapter and VAE are fp16/fp32, so they compress (1.56 → 1.05 GB for the three together). The DiT is int8 and barely shrinks, so it is left out.

```bash
uv run --no-project --with numpy python export/pack_weights.py out/text_encoder/qwen3_06b_s.onnx.{0,1,2}.bin \
  out/adapter/anima_llm_adapter.onnx.data out/vae/qwen_image_vae_decoder_dyn32_2dc.onnx.data   # → <file>.pack.bin, checked against the original
```

- Upload the packed files next to the originals and add `paths.packed: [te, adapter, vae]` to the model list. Without that line the page downloads the originals.
- **Pack the exact files that are on the server.** The page only rejects a packed file whose size differs; a rebuild with the same size but different contents goes unnoticed.
- **Keep the originals on the server.** The page validates its cache against the original's size, and downloads the original when the packed file is missing or damaged.
- The page unpacks in a worker (`web/workers/unpack-worker.js`) while downloading and caches the unpacked bytes under the original name, so returning users download nothing again.
- Do not use the server's gzip transfer (`Content-Encoding`) instead: the compressed length no longer matches the cached file, and every visit would download it again.

**Keeping the weights somewhere else (optional).** `paths.mirror: https://huggingface.co/<account>/<repo>/resolve/<commit>/` makes the page fetch the large weights (`.bin`, `.data`, packed or not, of `te`, `adapter`, `vae` and the DiTs) from that address only. Your server is not asked for them and does not need to hold them. The `out/…` path is appended as is.

- Graphs, manifests and everything else (SnapRef, LLLite, pixel head, VAE encoder) still come from your server. Cache names do not change, so visitors who already have the weights download nothing again.
- The size of each file is asked once and remembered in the browser, so later loads send no request to that address.
- A download that fails, sends nothing for 15 s, or has the wrong size is tried three times, then loading stops with a message. There is no fallback to your server. Weights that are already cached keep working while the address is unreachable.
- The files must match the graphs on your server; only the size is checked. Pin a commit in the address: the page assumes that files at this address never change.
- [joykst96/anima-2b-webgpu-onnx](https://huggingface.co/joykst96/anima-2b-webgpu-onnx) holds the converted official models in this layout.

### Pixel head (optional)

The head used by the advanced option "pixel-head decode". The weights are `anima_pixel_head.safetensors` (the ×1 head) from Hugging Face `sorryhyun/anima-pixel-decoder`; they are under a **non-commercial licence (Anima derivative)**, so check it before deploying.

```bash
python export/export_pixel_head.py --weights <anima_pixel_head.safetensors> --out out/pixel_head/anima_pixel_head.onnx
```

This writes a single file with the weights inside (fp32, about 89 MB) and checks it against the PyTorch output (`--ref <folder with the original pixel_head.py>` also checks against the original module). `paths.pixel_head` in the model list points at it. Without the file the option falls back to the VAE. The DiT graphs are not touched (the page adds the feature output).

**Reduced-blotch head (experimental, optional)** — [joykst96/anima-pixel-head-detile](https://huggingface.co/joykst96/anima-pixel-head-detile), the head above trained further to remove the faint 8×8 px tiles it leaves on flat areas. Put its `onnx/anima_pixel_head_detile.onnx` in `out/pixel_head/` and set `paths.pixel_head_detile`; the advanced options then show a checkbox (off by default). Switching applies from the next image without reloading the DiT. It is better than the default head on colour images at 8 steps (Turbo) and 30 steps (Base), and worse on manga with screentone and at 4 steps. Same non-commercial licence.

### Reference image — SnapRef (optional)

The graphs and assets behind the "reference image" group ([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef); the adapter weights are under a **non-commercial licence** — check it before deploying). The reference image goes through the DiT once (σ = 0, its own LoRA, a position offset) and the self-attention key/value of all 28 blocks are kept; during generation they are prepended to the target's self-attention key/value. Only the conditional call reads the reference.

```bash
python export/snapref/build_snapref.py --ckpt <anima-base-v1.0.safetensors> [--lora <turbo lora>] --name <key>_dit_{dyn32|turbo32} \
  --adapter <snapref_v3.safetensors> --adapter-name snapref_v3 --out out [--encoder-vae <qwen_image_vae.safetensors>]
```

- **No new weights.** The export gets two more inputs (`pos_off`, `mode_vec`), goes through the same post-processing as production, and then graph surgery (`add_snapref.py`) adds the adapter's LoRA branches, the reference K/V inputs and the K/V outputs. The resulting graphs point at the shards that are already deployed (standard, WebNN fp16, WebNN int8). The shard hashes printed at the end of the build must match the deployed shards.
- 78 graphs per variant (4–8 MB each; 32 of them are the `_b14-20` graphs for "character" mode described below — the page works without them): standard kernel `_srT`, `_srT_f16` (target) and `_srR` (reference pass) × plain/slot; WebNN `_srT`, `_srTb` (reference masking, CFG > 1), `_srR` and the `_sp` of the target graphs × fp16/int8 × with/without NegPip × plain/slot. The model-independent assets are the adapter weights (`snapref-assets/`, 364 MiB) and the VAE encoder (`vae/…encoder…`, 77 MB).
- The group appears on the page when the model list has both `paths.snapref_adapter` and `paths.snapref_encoder`. A model without the graphs logs a note and generates without the reference.
- Page behaviour (`web/js/snapref.js`): when the reference, the mode, the output resolution or the model (LoRAs included) changes, the encode and the reference pass run again (the position offset depends on the output size). The generation sessions are all released for that and created again afterwards — keeping them loaded leaves almost 3 GB more GPU memory in use because of ORT WebGPU's buffer cache. The K/V are kept on the CPU in fp16 and uploaded as GPU buffers (WebNN: MLTensors). The K/V of the two most recent output resolutions stay on the CPU (about 0.9 GB of RAM each for a 1 MP reference), so alternating between two resolutions, or between CFG 1 and CFG > 1 on WebNN, uploads them again instead of running the reference pass; only the set in use is on the GPU.
- Up to three references. Each one gets its own reference pass and the K/V are concatenated along the token axis (as `image_2` of the original node and `image_3` of the kludge node — same graphs; on WebNN the target session's reference token count is the sum). The mode can be picked per picture, but the original node has one mode per node and mixing different modes is a combination the adapter was never trained on (the page says it is experimental). K/V pieces are kept per (reference, mode, output resolution), so changing one picture reruns only that one.
- Mode branches (SnapRef v3: `style`, `duo_ref`, `duo_tgt`). When the adapter has a branch for a mode, that mode runs on graphs with the branch added after the stream's LoRA (`lora_scale3[2]` is the branch slot): style → reference pass `_srRs`; **two characters** (the original node's `two_characters`) → reference pass `_srRd` and target `_srTd` (standard; `_srTd_f16` for "Fast") or WebNN `_srTd` / `_srTbd` and their `_sp`. With two characters on, each character slot holds one character (at most two, as the kludge node's `_DUO_MAX`: the branch was trained on two; a third picture goes in as "style", and three character pictures are read without two characters), "character & style" becomes the `duo` mode and "character" becomes `char_duo` (the `char` mode vector plus the duo branches, all blocks read). The target branch is applied only on the calls that read the reference; the WebNN `_srTd` / `_srTbd` therefore take `lora_scale3` as an input. The checkbox appears only when the adapter json lists the duo mode, and a model without the graphs generates without the reference.
- `export/snapref/retrofit_branches.py` adds every branch variant to graphs that are already deployed (graph files and sidecars only — no checkpoint, no shards), in the same order as `build_snapref.py` (branch → `fp16_zones` / `webnn_q8 --like` / `spectrum_split`); for animav10 Turbo the result is identical to a fresh build.
- Swapping adapters: the graphs carry no adapter values (all adapter weights are external data in `<adapter>.{ref,tgt,<branch>}.bin`). When the adapter json's `layout` (modules, ranks, offsets and shapes per weight file) matches the graph's `.snapref_manifest.json`, the page hands the graph the current adapter's file of the same kind whatever name the graph calls, so graphs built with v2a run unchanged with v3 (`web/js/snapref-state.js` `snaprefBins`; on a mismatch the model generates without the reference). Point `paths.snapref_adapter` at the new adapter name.
- The cost of reading a reference (step time, GPU memory) grows with the number of reference tokens — on the standard kernel self-attention is half of a step and its keys grow by that much. Two settings reduce it (in the reference panel, saved as `snaprefTrimBg` and `snaprefMp`): **skip plain background** (on by default) runs the reference pass on the whole picture and then drops the tokens of a flat background connected to the picture's edge from the K/V (−57% and −63% of the tokens on the two character sheets tested, same character and composition); **reference size** 0.5 MP halves the tokens (`ref_megapixels` of the original node). WebNN takes a slow path when the reference token count is not a multiple of 8 (1980 tokens were slower than 4056), so the count is aligned to 8.
- A reference in "character" mode is read only in blocks 14–20 (`READ_BLOCKS` in `web/js/snapref-state.js`). Those seven blocks carry the character (looks and outfit), and the cost of reading grows with the number of blocks (time a reference adds at Turbo 1024²: standard "Fast" about 5 s → 1 s, WebNN 2.0 s → 0.6 s). Art style is spread over more blocks, so "character + style" and "style" are not reduced (the style weakens if they are). The standard kernel feeds a zero-length reference to the blocks that do not read, and the reference pass keeps only those blocks' K/V (a quarter of the RAM and GPU memory). When two pictures use different modes, each block concatenates only the references that read it. WebNN shares one reference token count across all blocks and cannot take zero length, so it uses target graphs with the concatenation removed from the other blocks (`_srT_b14-20`, `_srTb_b14-20` and their `_sp`; `subset_ref_blocks.py` edits existing graphs, no checkpoint needed). They are used only when every reference is in "character" mode and the graphs exist; otherwise every block is read as before. On WebNN the GPU memory drops only by the K/V that is no longer uploaded (about 0.7 GB for one reference). The figure nvidia-smi reports can even come out 1.35 GB higher with these graphs for some combinations of reference token count, resolution and weights (it is the size of the pool DirectML holds — the real limit on a small-VRAM card has not been checked). Change the range in `READ_BLOCKS` only — the page finds the graphs by the range in the file name, and `build_snapref.py` reads the same constant to name the graphs it builds (regenerate existing graphs with `subset_ref_blocks.py --blocks` and rerun `--add-snapref` on the maps).
- WebNN has fixed shapes and cannot take a zero-length reference. The target graph is therefore loaded only for images that use a reference (with the reference token count fixed), and the session is rebuilt when that changes. The unconditional call is masked by `_srTb`, which appends 16 columns to the q·k product to bias the reference keys (about 2.4 GB more GPU memory). Sessions do not share weights, so the generation session is released during the reference pass.
- Details: [export/snapref/README.md](export/snapref/README.md) (Korean).

### Composition control — LLLite (optional)

```bash
python export/lllite/export_lllite.py --comfyui <ComfyUI> --out out/lllite any=<any-test-like-v2.safetensors> pose=<3dpose.safetensors> inpaint=<anima-lllite-inpainting-v2.safetensors>
python export/lllite/export_depth.py --aux <comfyui_controlnet_aux> --ckpt <depth_anything_v2_vits.pth> --out out/lllite
python export/lllite/export_rigs.py --kludge <comfyui-kludge> --mhr <models/mhr> --out out/lllite
```

- **No new DiT graphs.** The page patches the LLLite modules into the DiT graph it has downloaded, just before it creates the session (`web/js/onnx-lllite.js`, `withLllite` in `web/js/graph-parts.js`), and passes `<model>.mod.bin` as external data. The same code covers both standard kernels, LoRA slot graphs, SnapRef target graphs, WebNN (the extra dimension `lllite_n` is fixed with the resolution) and custom models. A graph whose structure it does not recognise (for example 40-block models) is loaded without control, with a note in the log.
- Each slot adds the inputs `lllite_<slot>_cond` and `lllite_<slot>_s`. At strength 0 the output is identical to the original graph, so turning a slot off never reloads. The control is cut off by step number (`stepRange` in `web/js/lllite-state.js`: ratio × steps, rounded, counted from the start). ComfyUI's `end_percent` compares sigmas and includes the end, so the same ratio covers one more step there. With two or more slots on, every module reads the original value and only the results are added — chaining them as ComfyUI does lets two copies of the same module amplify the signal past the fp16 range.
- The control picture goes through `<model>.enc.onnx` once per picture and size. Depth estimation uses the GPU, so it never overlaps a model load or an image (`runGpuWork` in `web/js/lllite-state.js`).
- **Inpainting** works the same way (`web/js/inpaint.js`). The dedicated model, exported with `inpaint=<anima-lllite-inpainting-v2.safetensors>`, is patched in as the slot `inpaint`; it is the only one that also adds to the first MLP layer. Its condition has four channels: RGB with the area to redraw erased, plus the mask. Denoise and mask follow ComfyUI's KSampler (denoise) + SetLatentNoiseMask, and after decoding the unpainted area is replaced with the original pixels. The picture is encoded with the SnapRef VAE encoder (`paths.snapref.encoder`). The editing screen is `inpaint-editor.js`; when Generate is pressed, `inpaint-link.js` hands the picture and mask to the engine. Sketches, which redraw everything, do not use the dedicated model. `tools/lllite/inpaint-ui-test.js` tests the whole path through the UI.
- **Object selection** (inpaint editor) uses SAM 2.1 base+ (`web/js/sam2.js`). The encoder runs once per picture, the decoder once per click. Advanced options choose where it runs. CPU, the default, runs in a worker inside the hidden frame `web/finder/`, so it also works during generation (`finder-cpu.js`). GPU runs inside the engine and releases the encoder when generation or loading starts (`object-finder.js`). To use several CPU cores the server must send a `Document-Isolation-Policy` header for `/finder/` (`deploy/nginx.conf`); without it everything still works, but reading a picture takes about five times longer. The tool appears when the model list has `paths.objects`. See [export/sam/README.md](export/sam/README.md) for making the files.
- The group appears when the model list has `paths.lllite`.
- Checks: `tools/lllite/` (patched graph against ComfyUI, pose renderer against the Python original, generation in a separate Chrome). Details: [export/lllite/README.md](export/lllite/README.md) (Korean).

### Tokenizers

```bash
python export/prepare_tokenizers.py --out tokenizers
```

Saves the Qwen3 and T5 tokenizers as `tokenizer.json` for transformers.js. The page looks in `tokenizers/` first and falls back to the Hugging Face Hub.

### Converting in the browser (no ComfyUI)

`web/convert/` is a standalone page that turns an Anima 2B (28-block) `.safetensors` checkpoint into a page-ready DiT (4 graphs + six 400 MB shards + manifests) inside the browser. It saves the result to a folder you pick, as `<name>_base/` (plus `<name>_turbo/` when you add the Turbo LoRA); the generation page then loads that folder through "Custom model". Browsers without the folder-save API get per-file download links instead.

- Every Anima 2B checkpoint has the same graph structure, so the 8 graphs built by the pipeline above serve as **templates** and only the weight bytes are rebuilt (bf16 → fp32 → int8 block quantization exactly as the ORT quantizer does it; Turbo merges the LoRA through the same fp16 path as ComfyUI). For the same checkpoint the output is **byte-identical** to the pipeline's (checked on the base model and two fine-tunes).
- Templates: the 8 base/Turbo graphs under `out/dit/` (`<stem>_q8a4fn{s,Ls}{,_f16}.onnx` — for migrated graphs the aliases `…_k.onnx` and `…_k_f16.onnx`; the map records the actual file names) and the two `<stem>_q8a4fnLs.onnx.lora_manifest.json`. The page looks in `../out/dit/`; `?templates=<URL>` overrides it. No shards, text encoder or VAE are needed.
- The map `web/convert/anima2b.map.json` is generated by `export/make_convert_map.py` from a build folder and the source checkpoint (`--prefix` = the build's prefix, which also names the converter's output files; regenerate it whenever you rebuild the graphs, since it checks the templates by hash).
- **WebNN files (optional)**: "also make the WebNN fp16 files" and "… int8 (ConvRot) files" each add ten graphs (plain and slot, with and without NegPip, their `_sp` variants, and the two fp16 Spectrum heads) plus their shards and the head's `.data` to the same folder (about 3.7 GB / 2.1 GB per variant). The maps are `web/convert/anima2b.wnn.map.json` and `anima2b.wnnr.map.json` (generated from a WebNN build folder with `make_convert_map.py --webnn` / `--webnn-int8`), and the templates are those graphs under `out/dit/` (`<stem>_q8a4fn{s,Ls}_{wnnd,wnndr}{,n}{,_sp}.onnx`, `<stem>_q8a4fns_wnnd_head{,k}.onnx`) plus the `<stem>_q8a4fnLs_{wnnd,wnndr}{,n}.onnx.lora_manifest.json`. The int8 weights are rotated and quantized in the browser (`convert-core.js` `quant8rot`). Both outputs are byte-identical to `build_webnn.bat` as well. For a custom model, the generation page loads these files when the advanced option "WebNN (experimental)" is selected (LoRA, NegPip and Spectrum included).
- **Reference-image (SnapRef) graphs (optional)**: "also make the reference-image (SnapRef) graphs" (on by default) adds the graphs of the "Reference image — SnapRef" section to the same folder — 8 for the standard kernel (`_srT`, `_srT_f16`, `_srR`, `_srRs` × plain/slot, about 40 MB per variant) and, when WebNN files are made too, 40 per weight type (fp16, int8): `_srT`, `_srTb`, `_srR`, `_srRs`, the `_sp` and `_b14-20` of the target graphs × plain/slot × with/without NegPip (about 270 MB). These graphs use the same weight shards, so no weights are produced: the converter fetches the templates and rewrites only the tensors inlined in the graph (the side files `.manifest.json`, `.lora_manifest.json`, `.snapref_manifest.json` are copied from the templates as they are). The maps carry them in a `"snapref"` section — add it to an existing map with `make_convert_map.py --add-snapref` (+ `--webnn` / `--webnn-int8`); only the graphs and the checkpoint are needed (no shards are read). The tool checks that the (checkpoint key, format) set inlined by each reference-image graph equals that of the graph it derives from. Graphs that may be absent (`_srRs` — style mode; `_b14-20` — the fast WebNN graphs for character mode) are skipped when the template folder lacks them, and the generation page then works without just that feature. If the required templates (`_srT` and so on) are missing on the server, the converter page disables the checkbox. The adapter weights (`snapref-assets/`) and the VAE encoder are model-independent server assets and are not converted — the generation page fetches them from the server. For a custom model the generation page uses reference images by the same rules as a server model whenever the folder has these graphs (standard kernel: `customSource`; WebNN: `webnnSnaprefFiles`).
- **Turbo LoRA**: with "Also make a Turbo variant" checked, the default is to use the official Turbo LoRA. The user's browser downloads it straight from Hugging Face (`anima-turbo-lora-v0.2.safetensors` in `circlestone-labs/Anima-Official-LoRAs`, 142 MB), checks its SHA-256, and keeps it in browser storage (OPFS `anima-turbo-lora/`), so later conversions do not download it again; "캐시 비우기" (clear cache) in the generation page's advanced options removes it too. This site neither hosts nor redistributes the file. The URL (pinned to a repository commit), size and hash live in one place, `TURBO_LORA` in `web/js/convert-run.js`, and must be the same file the maintainer's Turbo build uses for the output to stay byte-identical to the pipeline (change all four together for a new Turbo LoRA). If the download fails or the hash differs the conversion fails, and "LoRA 파일 직접 고르기" lets the user pick a file instead. If the converter page lives on another subdomain, storage is per origin, so a file downloaded there is not removed by the generation page's clear-cache button.
- The adapter (`llm_adapter`) is not converted; the page uses one shared adapter for every model.
- **Code that does the same job lives in one place.** Reading safetensors, fp16 ↔ fp32 and LoRA key classification are in `web/js/safetensors.js`, shared by the converter (`convert-core.js`) and the generation page (`ort.js`, `workers/lora-worker.js`). What goes into a converted folder and in which order (check templates → shards → patch graphs → shard lists and side files) is decided by `convertMap` / `outputFiles` in `convert-core.js`; the converter page's worker (`workers/convert-worker.js`) and the Node tool (`tools/convert-folder.mjs`) only supply the file side (`io`). The block range of "character" mode is set in one place, `READ_BLOCKS` in `web/js/snapref-state.js` (`build_snapref.py` reads it from that file, and the map tool picks up whatever `_b<range>` graphs the build folder has).
- **Converting inside the generation page**: when the custom-model folder was opened with the folder picker API (`showDirectoryPicker`), a "Convert a checkpoint into this folder" button appears. It writes the same `<name>_base/` · `<name>_turbo/` folders as the converter page into that folder, then rescans it and selects the new model. The folder is opened read-only, so write permission is requested when the conversion starts (the browser asks once). An existing name is never overwritten, and cancelling removes the folders being written. Templates come from `out/dit/` relative to the generation page (the same files the converter page uses). Launching the Worker (map URLs, the Worker message, folder naming, cancel) lives in `web/js/convert-run.js`, shared by `convert/convert-page.js` and `js/custom-convert.js`.
- It can live on its own subdomain: `convert/` + `js/convert-run.js` + `js/convert-core.js` + `js/safetensors.js` + `js/theme.js` + `js/locale.js` + `js/i18n.js` + `js/i18n-page.js` + `js/locales/{ko,en,en.convert}.js` + `workers/convert-*.js` + `css/tokens.css` + `css/app.css` + the templates. The generation page links to it through `convert_url` in the model list.

### Registering models with the page

The model list lives in `export/model-list.yml`; `gen_models.py` injects it into `web/js/config.js`, the only file that differs between deployments (`index.html` has nothing deployment-specific). The committed `config.js` is generated from this default list (Anima only).

Keep your own deployment list separately (git-ignored) and write its result to a separate file, so the committed `config.js` stays untouched. Upload that file as `js/config.js` when you deploy, and swap it in locally with `devserver.mjs --config`.

```bash
python export/gen_models.py export/model-list.yml web/js/config.js                        # the repo's default config
python export/gen_models.py <my-list>.yml web/js/config.js --out <my-config>.js    # a deployment config in a separate file
```

```yaml
models:
  - key: myft                 # = build_dit.bat prefix → out/dit/myft_dit_{dyn32|turbo32}_q8a4f{ns,Ls}.onnx
    label: My Model
    variants: [base, turbo]
    source: https://...       # optional: footer source link
    prompt:                   # optional: this model's recommended prompts (a missing one falls back to prompt_defaults)
      positive: "masterpiece, best quality, score_7, safe"
      negative: "worst quality, low quality, nsfw"
    overrides:                # optional, per variant: steps/cfg/sampler or graph paths (dit/ditLora)
      turbo: { steps: 6 }
```

`prompt:` can also go under `overrides.<variant>`. When the user switches models, the page swaps the old model's recommended prompt for the new one only if the prompt box still starts with it (anything written after it is kept; an edited start is left alone). Top-level `prompt_defaults:` is the site-wide fallback. Top-level `defaults:` sets steps/CFG/sampler per variant (also used for custom models), `selected:` the initially selected model, and `convert_url:` the converter page address (empty = `convert/`). `tag_helper_url:` shows a "tag helper" badge next to the positive prompt linking to that address (hidden when empty), and `sources_title:` is the heading of the source links in the footer (default: "Fine-tuned model sources"). `label`, `label_suffix` and `sources_title` take either one string for every language or `{ ko: "…", en: "…" }`. `wakaaka_url:` is the wakaaka server that `${wildcard}` references are fetched from (empty = only `{a|b}` works). The browser calls it directly, so that server must send a CORS header (`Access-Control-Allow-Origin`) on `/api/w/{id}/bundle`, `/api/w/{id}/meta` and `/api/users/{username}/wildcards`.

## Page languages

The page is in Korean and English. `js/locale.js` picks the language before anything is drawn (`?lang=` → the saved choice → the browser languages → English) and writes it to `<html lang>`; changing it reloads the page.

- **Text in scripts** is a key: `$t("queue.saved", { name })`. Every language is in `js/locales/<lang>.js`, one line per key, `{name}` for a value. A key missing in another language falls back to Korean. English plurals are `{ by: "n", one: "…", other: "…" }`.
- **Text in HTML** stays Korean in the file, with a key next to it: `data-i18n` (the element's own text), `data-i18n-html` (a paragraph with links or bold text), `data-i18n-title`, `-aria-label`, `-placeholder`, `-alt`. The other languages are in `js/locales/<lang>.{page,convert,guide}.js`. The body stays hidden until they are applied.
- **CSS** cannot follow the language, so `content` draws an attribute (`attr(data-label)`), never a sentence.
- **Workers** get the language from their URL, so create them with `workerUrl("x.js")`.
- Do not branch on displayed text; compare a state value instead.
- After any change run `node tools/i18n-check.mjs`: missing or unused keys, different placeholders, and Korean text not moved to a key.
- Adding a language: add it to the list in `js/locale.js` and to the tables in `js/i18n.js`, then add the four locale files. The language button switches between two languages, so a third needs a menu.
- Tag autocomplete uses a different data file per language (`AC_CSV_URL` in `js/autocomplete.js`). When adding a language, add its file and its IndexedDB key (`AC_DB_KEY`) too. Tags can't be searched in Korean from the English UI.
- Not translated: the screenshots in the WebNN guide, and the browser's own file picker buttons.

## Deployment

```
index.html  css/  js/  workers/  convert/  webnn-guide/   ← web/ as is (js/config.js is the deployment config)
tokenizers/{qwen3,t5}/
out/
├── dit/           per graph: .onnx + _f16, shards .N.bin + .manifest.json; slot graphs also .lora_manifest.json (the page builds .lora.bin itself)
│                  (optional) WebNN: per graph _wnnd{,n}.onnx (fp16) and _wnndr{,n}.onnx (int8 ConvRot, own shards) + their _sp.onnx (n = NegPip input), shards .N.bin + .manifest.json (+ .lora_manifest.json for slot graphs), per variant _wnnd_head.onnx + .data, _wnnd_headk.onnx; older builds: static _wnn1024*
├── adapter/       anima_llm_adapter.onnx (+ .data)
├── text_encoder/  qwen3_06b_s.onnx + shards + manifest
├── vae/           qwen_image_vae_decoder_dyn32_2dc.onnx + _head/_tail/_head_a/_attn/_head_b (+ .data), (optional) WebNN: _2dc_head_wnn16.onnx + _2dc_tail_wnn16.onnx, _2dc_wnn16.onnx
│                  (optional) SnapRef: qwen_image_vae_encoder_dyn32_2d_front.onnx + _back.onnx + .onnx.data
├── snapref-assets/ (optional) SnapRef: <adapter name>.tgt.bin + .ref.bin + .json — out/dit/ also gets the per-graph _srT, _srR, … and .snapref_manifest.json
├── lllite/        (optional) composition control, inpainting: {any,pose,inpaint}.{enc.onnx,json,mod.bin}, depth_anything_v2_small.*, mhr_bodies.*, mhr.LICENSE.txt, mhr.NOTICE.txt
├── sam/           (optional) object selection: sam2.enc.onnx (GPU), sam2.enc.cpu.onnx (CPU), sam2.dec.onnx, LICENSE.txt, NOTICE.txt
└── danbooru_tags_{kr,en}_20261225.csv, danbooru_tags_kr.LICENSE.txt  (optional) tag-autocomplete data (Korean and English UI) and its license
```

- `deploy/` has a ready nginx config (`docker compose up -d`). Weights and graphs are served `immutable` for a year; the page and `js/`, `css/`, `workers/` are `no-cache`.
- Because of that, **overwriting a model file under the same name never reaches existing users.** Upload under a new name and change only `config.js`. The page cleans up caches the config no longer references in each user's browser.
- HTTPS is required (WebGPU and OPFS need a secure context; `localhost` is the only exception).
- Behind Cloudflare, add a Cache Rule that caches `.bin/.onnx/.data/.json` (not cached by default). Keep shards under 500 MB because of the free plan's per-file limit.
- Never put the unquantized model in the web root.

## Development and verification tools

- `node tools/devserver.mjs --port 5173 --upstream <weights server> --local-out out-local` — serves `web/` and proxies `/out/` to the weights server (GET only; the `ANIMA_UPSTREAM` environment variable works instead of `--upstream`). If the same path exists under `--local-out`, that file is served instead (for testing graphs before deployment; supports HTTP Range). With `--config <file>`, requests for `/js/config.js` get that file (to run the page with your own deployment config). If `tokenizers/` exists at the repo root, tokenizers are served from it too.
- `tools/harness.mjs` — golden harness. Compares pixel SHA-256 of 9 generation cases plus 8 autocomplete queries against `tools/golden.json`. Changes that alter numerics are judged by PSNR against reference images. The baseline is per environment and not in the repo: load the harness in the page console (`const h = await import("/__tools/harness.mjs")`), run `h.full()`, and once it finishes `await h.saveGolden()` writes `tools/golden.json` through the dev server; later runs use `await h.compareToGolden()`. Hashes and the total time per image work on the default path; per-stage times (`dit`, `vae`, …) and `h.bench()` need `?worker=0`, because ORT runs inside the engine worker otherwise.
- `node tools/build-wakaaka-core.mjs --wakaaka <wakaaka checkout> --node <comfyui-wakaaka checkout>` — rebuilds the prompt wildcard engine (`web/js/vendor/`). Run it only when wakaaka's expansion rules change; nothing is written if any conformance run differs. The page-side rules are in `web/js/wildcard.js` (same as the node's `text.py`). Prompts without wildcard syntax or comments bypass the engine, because its cleanup (trailing commas and so on) would change the image for the same seed.
- `node tools/check.mjs` — every check that needs no model or GPU in one go: JS syntax, whether the files that are referred to (imports, workers, HTML) exist, that the engine modules never touch the page directly and the page modules never pull the engine onto the main thread, and `i18n-check` and `spectrum-check` below. Run it before deploying. It says nothing about the generated images.
- `node tools/i18n-check.mjs` — checks the page text (see [Page languages](#page-languages)). The generation test tools read the Korean log, so open the page with `?lang=ko` for them.
- `tools/ui-snapshot.mjs` — UI snapshot. Tells whether the page looks the same before and after a style or markup cleanup: it stores every element's full computed style and position (`u.save("before")`), and `u.diff("before")` returns the elements and properties that changed. `u.fixtures()` fills the elements that are normally empty (queue, thumbnails, autocomplete, dialog) so their rules are compared too. Take one snapshot per layout width (wide, and 900px or narrower). `css/app.css` is shared with the converter page, so check that page as well.
- `tools/convert-tags-kr.py` — converts the Korean Danbooru tag CSV ([mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)) into the autocomplete format (`out/danbooru_tags_kr_<date>.csv`). Standard library only: `uv run tools/convert-tags-kr.py <src.csv> <out.csv>`.
- `tools/convert-tags-en.py` — converts a CSV with that dataset's descriptions translated into English into the file for the English UI (`out/danbooru_tags_en_<date>.csv`). It writes tags the same way as the Korean file (underscores → spaces, backslash before parentheses) and puts the category name in front of the description: `uv run tools/convert-tags-en.py <translated.csv> <out.csv>`.
- `tools/profile.mjs` — per-kernel GPU time via session profiling (open the page with `?worker=0`).
- `tools/graph/` — graph analysis and experiment scripts (`info.py`, and experiments such as `batch2.py`, `fuse_matmulnbits.py`, `split_context.py`, each with its results in the file header). Build steps, including the page post-processing (`xattn_compact.py`, `fp16_zones.py`), live in `export/`.
- `tools/webnn/` — measurement tools for the WebNN path (bench page, a runner that launches Chrome with the WebNN flag), and `webnn-guide-shots.mjs`, which retakes the screenshots of the in-page WebNN guide (`web/webnn-guide/img/`).
- `node tools/spectrum-check.mjs` — checks the Spectrum schedule and forecast (`web/js/spectrum.js`) against reference values from the original implementation (`tools/spectrum-ref-30steps.json`). Needs no model.
- Browser-converter checks: `tools/convert-check.mjs` (runs the converter core in Node and compares bytes with a build; for WebNN pass `--map web/convert/anima2b.wnn.map.json`, add `--snapref` to include the reference-image graphs), `tools/convert-folder.mjs` (writes the same result folder as the converter page to disk through the same function — `--webnn`, `--webnn-int8` and `--snapref` match the page's checkboxes), `tools/convert-compare.py` (byte-compares that folder with a pipeline build made under another name).

## Inference contract (for porting)

- Flow model, `ModelSamplingDiscreteFlow`, **shift 3.0**, **multiplier 1.0** — the DiT's timestep input is σ itself (0–1). Feeding σ×1000 gives pure noise.
- `denoised = x − σ·v` (CONST). CFG is equivalent in v space and denoised space.
- `simple`: build a 1000-entry table `σ(t) = 3t/(1+2t)` for t = j/1000, sample evenly from the top, append 0. `normal`: split σ_max…σ_min linearly, then apply the shift again (exactly as ComfyUI does).
- er_sde (CONST): λ = σ/(1−σ), α = 1−σ; σ₀ = 1 is moved to shift(1−10⁻⁴).
- `beta` (α = β = 0.6): index = rint(BetaPPF(1 − i/steps)·999) into the same 1000-entry table, skipping an index equal to the previous one, then 0 — from 139 steps on the schedule is shorter than requested (ComfyUI does the same).
- euler_ancestral: for a CONST model ComfyUI runs `sample_euler_ancestral_RF` — σ↓ = σ_{i+1}·(1 + (σ_{i+1}/σ_i − 1)·eta), an Euler step to σ↓, then x·(1−σ_{i+1})/(1−σ↓) plus noise × √(σ_{i+1}² − σ↓²(1−σ_{i+1})²/(1−σ↓)²). Step noise comes from the seeded RNG (ComfyUI draws it on the GPU), so only the initial noise matches ComfyUI.
- Dual tokenization on the text path (Qwen3 → hidden, T5 → adapter queries); adapter output × T5 token weights, then zero-padded to 512.
- Initial latent is `randn` (σ₀ = 1) — the same values as ComfyUI's CPU `torch.randn` for the seed (`torch-randn.js`); Wan21 latent (16 channels, spatial /8). Pixel sizes must be multiples of 16.

## Pitfalls (read before reimplementing)

1. **`--fp32-act` is a speed choice.** fp16 activations run without NaNs, but the model's internal autocast inserts 763 fp16↔fp32 Casts and makes it 1–2 s slower. Always export the VAE in fp32 (fp16 is known to overflow into black images, and on ORT 1.26 fp16 convs are actually slower).
2. **ORT Web may return fp16 tensors as `Float16Array` (real values).** Assuming uint16 bit patterns breaks everything (see `toF32` in `js/ort.js`).
3. **int4 RTN breaks this DiT,** even with sensitive layers excluded. int8 RTN (block 32) is effectively lossless at under 1%; blocks of 64 or 128 are worse.
4. **DP4A (`accuracy_level=4`) also quantizes the activations to int8.** That is a separate error from weight quantization, and the two timestep-embedding layers (M = 1) produce most of it. Putting just those two at `accuracy_level=1` (`--fp32-t-embed`) cuts the error to a third to a fifth at no time cost. The CPU EP does not take this path, so judge quality in the browser.
5. **The dynamo exporter anonymizes node names** (`node_linear_3`, `val_46`), so layers must be found by graph structure. Example: the t_embedder is "the linears reachable only from the timestep whose K and N are both ≥ 1024" (every adaLN goes through a rank-256 bottleneck).
6. **ComfyUI custom ops must be replaced with plain PyTorch before export:** `comfy_kitchen`'s `rms_rope_split_half` (v0.43, q/k RMSNorm + RoPE), the older `apply_rope_split_half`, and `F.rms_norm` (`aten._fused_rms_norm` has no ONNX lowering). `export/common.py` handles these.
7. **RoPE compares `max(H, W, T)` as Python ints, which freezes at trace time.** Landscape resolutions then break in a Reshape, so the embedding is replaced with an independent `arange` per axis (`common.py`).
8. **A single browser ArrayBuffer tops out around 2 GB,** hence the sharding. ORT Web's `externalData` takes a list of files.
9. **onnxruntime-web ships two WebGPU builds.** The default (JSEP) lacks the DP4A and FlashAttention kernels; the JSPI build has them.
10. **The VAE's `CausalConv3d` (rank 5) runs on a slow naive kernel.** With T = 1 it equals a 2D conv over the last temporal tap, so it is folded to 4D to take the Conv2d path.
11. **The VAE mid-block attention's score matrix causes high-resolution OOM** (2.4 GB at 1280²). head_dim 384 exceeds the FlashAttention kernel's workgroup limit, so the query axis is chunked instead (softmax is row-wise, so numerically equivalent) to shrink the score buffer.
12. **ORT WebGPU does not reuse freed buffers within a single `run()`.** The VAE's peak grows to the sum of its intermediates, so it is split into head/tail and the tail runs in strips.
13. **The GC does not see VRAM pressure.** ORT tensors are small JS objects wrapping big GPU buffers and are collected late. `dispose()` tensors as soon as they are read (guarded, since some builds lack it).
14. **ORT WebGPU's buffer cache is not freed when one session is `release()`d.** The cache belongs to the GPU context and goes away only when every session on that context is released. Swapping just the DiT grows resident VRAM from 5 to 9.7 GB and pushes the peak to the 16 GB limit, doubling VAE time. The cache mode (`storageBufferCacheMode`) cannot be changed, because ORT JS adds session config entries *after* attaching the execution provider.
15. **WebGPU `Split` uses a storage buffer per output.** With many outputs (e.g. 85) it exceeds the shader limit and fails; use `Slice` instead.
16. **Do not assume a newer ORT is faster.** 1.30 made full generation 5–6% slower for this DiT (its fp16 kernels are better, though). Measure full generations in a fresh page.
17. **Check that it is the same checkpoint.** Different checkpoints of the same family have identical graph structure and sizes. Compare against the original PyTorch output, or convert the checkpoint with `tools/convert-folder.mjs` and compare bytes with the deployed shards (the converter is byte-identical to the pipeline, so equal shards mean the same checkpoint).
18. **Chrome's WebNN (DirectML) takes static shapes only and rejects some forms.** 5D MatMul, `allowzero` Reshape and fp16 LayerNorm make session creation fail or never finish (`export/webnn/webnn_fix.py` rewrites them). That is why the WebNN graphs are built separately at a fixed resolution, and why the page puts a time limit on session creation and falls back to the standard path.
19. **Exposing an internal fp16 tensor as a graph output can change the result.** It blocks ORT Web's Cast-pair cleanup and alters the computation path (the DiT output moved by 0.08%). To tap an intermediate feature, add a new `Cast` on the fp32 side and output that (`export/webnn/spectrum_split.py`).
20. **LoRAs are merged into the weights of the live session (`web/js/lora-bake.js`).** ORT has no call for changing loaded weights, so the page records the GPU buffers created while the session is built and finds each layer's buffer by matching its first 64 bytes against the shards. If any layer does not match exactly one buffer, it falls back to the LoRA slots. After changing the ORT version, check that the log says "merged into the weights". Going back to int8 must use **stochastic rounding**: ordinary rounding erases changes smaller than one step and left only 29% of the Turbo LoRA's effect. The originals are read again from OPFS, and the merge is repeated whenever the session is recreated (low-VRAM mode, reference image, inpaint). `?lorabake=0` always uses the slots, for comparing the two.

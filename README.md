<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img src="docs/logo-light.svg" alt="Anima WebGPU" width="420">
</picture>

# Anima WebGPU — anime image generation that runs in your browser

English | [한국어](README.ko.md)

Runs [Anima](https://huggingface.co/circlestone-labs/Anima) (CircleStone Labs / Comfy Org, 2B DiT) entirely inside the browser.
No server-side inference, nothing to install. After the weights are downloaded once, every generation runs on the visitor's own GPU through WebGPU, and prompts and images never leave the device (only when wakaaka wildcards are used, the requests that fetch those wildcards carry a user ID and wildcard IDs — expansion happens in the browser).

This repo contains the whole chain: ComfyUI/PyTorch → ONNX export, quantization and graph post-processing, shard packaging, the web front end (plain ES modules, no build step), a static-server config, and the verification tools.

## At a glance

On an RTX 5070 Ti (16 GB). The first row is the default precision ("Fast"); the SPEED, larger-resolution, EasyCache and LoRA rows were measured with precision "Standard":

| Task | Time |
|---|---|
| Turbo 1024² (8 steps, CFG 1) | **11.1–11.5 s** |
| Turbo 1024², precision "Standard" | about 12.5 s |
| Turbo 1024², SPEED | 6.7–6.9 s |
| Turbo 1280² / 1536² | 24.4 s / about 45 s |
| Base 1024² (er_sde 30 steps, CFG 5), Spectrum (on by default) | **about 49 s** ("Standard": about 54 s) |
| Base 1024², Spectrum off (60 DiT calls) | about 78 s ("Standard": about 88 s) |
| Base + EasyCache (Spectrum off) / cfgpp_ud10_ab 20 steps | 60–66 s / 56–61 s |
| With a LoRA | +1.5 s per image (7 s to apply) |
| (experimental) WebNN, Turbo 1024² | about 3.4 s |
| (experimental) WebNN, Base 1024² 30 steps / + Spectrum | about 24 s / about 15 s |

- Needs a browser with WebGPU (Chrome 137 or later recommended).
- The page is in English and Korean. It follows the browser language, and a button at the top switches.
- The first visit downloads about 3.6 GB (about 5.2 GB with WebNN fp16), or about 0.5 GB less when the deployment also serves the compressed weights. Later visits load from the browser cache (OPFS).
- Peak GPU memory while generating at 1024² is about 6 GB on the standard kernel (about 7 GB with "Standard" precision), about 8.5–9 GB with WebNN fp16 and about 7 GB with WebNN int8. These are with pixel-head decode (the default); decoding with the VAE takes about 4 GB more on the standard kernel and about 2 GB more with WebNN (the figures include about 0.8 GB used by other programs).
- Samplers, schedulers and prompt weighting compute the same thing as ComfyUI. For the same input, one DiT call differs from the ComfyUI (PyTorch fp32) reference by 0.8–1.7% for Base and 1.6–3.0% for Turbo ([Accuracy](MAINTENANCE.md#accuracy-vs-comfyui)).

## Features

**Generation**
- Model picker: choose a model family, then switch between Base (er_sde · 30 steps · CFG 5) and Turbo (Turbo LoRA merged, euler · 8 steps · CFG 1). A deployment can add fine-tunes. Switching to a model that is already downloaded loads it right away (can be turned off in the advanced options).
- Resolution: multiples of 16, aspect-ratio presets. One graph handles every resolution (dynamic H/W).
- Samplers: `euler`, `euler_ancestral` (Euler a), `er_sde`, `cfgpp_ud10_ab` (for Base, CFG 2 recommended — 20 steps is 31–34% faster than er_sde at 30). Schedulers: `simple`, `normal`, `beta`.
- Batch and queue: 1–100 images per click. A `-1` seed is redrawn for every image, and one button puts the seed of the image on screen back in. A seed gives the same starting noise as ComfyUI's KSampler (bit-identical to its CPU `torch.randn`), so a seed from ComfyUI gives the same composition ([Accuracy](MAINTENANCE.md#accuracy-vs-comfyui)). Queued jobs can be cancelled one by one. `Ctrl+Enter` generates, and the remaining time is shown while generating.
- **SPEED** (opt-in): starts at low resolution and grows to full resolution mid-schedule via DCT spectrum expansion ([Xiao et al.](https://arxiv.org/abs/2605.18736)). About 45% faster for Turbo at 1024²/1280², with some risk of losing fine detail such as hands. 1024² and 1280² presets only.

**Prompt**
- Weighting follows ComfyUI's rules exactly: `(tag:1.2)` (an explicit number overrides the enclosing weight), `(tag)` = enclosing ×1.1, `\(` `\)` are literal parentheses. Tokenization also follows ComfyUI, one weighted span at a time.
- `Ctrl+↑` / `Ctrl+↓` changes the weight of the tag under the cursor by 0.1 (−3 to 3; the parentheses are removed at 1). Inside parentheses it changes the weight of that group.
- **NegPip**: at CFG 1 (Turbo) the negative prompt is normally ignored. With NegPip checked, the negative prompt is appended to the positive one with negative weights, which subtracts the concept (`blurry` counts as `(blurry:-1)`, `(blurry:1.3)` as −1.3, times the strength). A negative weight written straight into the positive prompt, like `(tag:-1)`, works the same way. This is the same method as the Anima NegPip node of [comfyui-kludge](https://github.com/joykst96/comfyui-kludge).
- Tag autocomplete: Danbooru tags with English descriptions, or Korean aliases in the Korean UI (about 186k tags, from [mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)), searched entirely in the browser (Web Worker, IndexedDB cache). Search by English prefix (`long_h`, `school u`), and in the Korean UI also by Korean (`긴 머리`, `교복`).
- **Wildcards**: `{smile|grin}`, `{3*red|blue}` (3:1) and `${name}` wildcards from [wakaaka](https://github.com/joykst96/wakaaka) work in both prompts. The wakaaka user id is set in the advanced options. Each image expands them with its own seed, so the same seed gives the same prompt; with the same text, seed and wildcard versions the result matches the [Wakaaka Text](https://github.com/joykst96/comfyui-wakaaka) ComfyUI node character for character. Lines starting with `#` are comments; write `\{` `\}` `\$` for the literal characters. The expanded prompt is shown under the image. Expansion happens in the browser; only the user id and wildcard ids are sent to wakaaka.

**Reference image (SnapRef)**
- Upload up to three pictures (file picker, drag and drop, or paste from the clipboard) and the page draws their character or art style ([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef)). For each picture pick what to follow — "character + style", "character" or "style"; the scene comes from the prompt. "Style" is offered only when the deployment has the adapter that carries that mode (v2s, v3). Picking different modes for different pictures is experimental: the adapter was never trained on that combination.
- The reference goes through the model once and the attention data from that pass is reused for every step. Changing the reference, the resolution or the model costs one preparation (about 20–30 s, started before you press Generate) — the two most recent resolutions are remembered, so switching back and forth between them does not pay it again; an image slows down by what it reads from the reference (RTX 5070 Ti, Turbo 1024², one 1 MP reference: 11 s → 16 s, WebNN 4 s → 5.5 s; two references: 21 s / 7 s).
- The slowdown and the GPU memory grow with how much of the reference is read. "Skip plain background" (on by default) leaves out the flat background of a character sheet (16 s → 13 s in the example above, WebNN 5.5 s → 4.5 s), and setting "Reference size" to 0.5 MP reads half as much (both together: 12 s / 4.1 s). Fine detail follows a little less.
- A reference set to "character" only is read in just part of the model (7 of its 28 blocks), so it costs almost nothing (16 s → 12 s in the example above, WebNN 5.5 s → 4.1 s; with "Skip plain background" 11.5 s / 3.7 s). Modes that also follow the art style read every block.
- Works on the standard kernel ("Fast" and "Standard") and on WebNN (fp16 and int8), together with LoRA, CFG and Spectrum. Not available with SPEED.
- Shown only when the deployment includes the SnapRef files (`export/snapref/`). The adapter weights are under a non-commercial licence.

**Composition control (LLLite)**
- Three slots, each usable on its own or together: **picture** (any-test-like-v2: follows the outlines and layout of a picture), **depth** (follows only what is near and far, so clothes and hair are easy to change) and **pose** (a 3D body with the pose and the camera you set).
- Preprocessing runs in the browser: greyscale, line art and depth estimation (Depth Anything V2 Small). The control picture is shown in the panel at the size you are generating.
- Pose editor: turn the joints of a 3D body, move the camera, add people, pick a body type. A 2D joint editor (with a picture to trace) or an existing OpenPose picture can be lifted into the 3D body. Detecting a pose in a photo is not included.
- Each slot has sliders for its strength and for how many of the first steps it applies to. The default is the first 40% (3 of 8 steps, 12 of 30): the control sets the composition and the model finishes the picture on its own. Turning a slot on reloads the model once; changing the picture, the strength or turning it off does not.
- Works with LoRA, CFG, Spectrum, SPEED, SnapRef and WebNN. Shown only when the deployment includes the files (`export/lllite/`). The LLLite weights are under a non-commercial licence.

**Inpainting and sketch**
- Paint directly on the picture. Paint a **region** and only that part is redrawn; use the **pen** to lay down colour and show the shape you want. Besides generated images, you can drop or paste a picture of your own.
- **Object** tool: click an object to select it as the region (SAM 2.1). Clicking the same spot again switches to a candidate of another size, and the region can be grown by 0–64 px. It runs on the CPU by default, so it takes no GPU memory and works during generation. Advanced options can move it to the GPU.
- **Sketch**: the model turns a rough drawing on a blank canvas into a picture.
- **Compare** with the original: move the mouse across the result to wipe between the two, or hold "Original" to see only the original.
- Denoise sets how much is redrawn. Shown only when the deployment includes the files (`export/lllite/`, `export/sam/`). The inpainting LLLite weights are under a non-commercial licence.

**LoRA**
- Attach any number of `.safetensors` LoRAs (kohya or `diffusion_model.` format) of any rank, each with its own strength (dropping the files onto the page works too). The model is not converted again.
- A strength change applies to the next image. With several LoRAs that image takes 1–2 s longer, because they are merged into the loaded weights again.
- With "WebNN (experimental)", ranks that add up to more than 128 in a layer are reduced to the closest rank 128 (the page tells you how much was lost), and changing the strength of several LoRAs needs [Apply LoRA] again.
- Keys that cannot be used (text-encoder LoRA, LoKr, …) are reported, not silently dropped.

**Advanced options (gear icon)** — precision defaults to "Fast", Spectrum and pixel-head decode are on (the other speed options are off); a browser that has saved its settings before keeps the saved values.
- Precision "Fast" (default): the inside of each block in fp16 (norms, residuals and int8 inputs stay fp32). −10% per step; only fine details change.
- Precision "WebNN (experimental)": runs the DiT and the VAE in fp16 through the browser's WebNN. A 1024² image takes about 3.4 s with Turbo and about 24 s with Base (30 steps) on an RTX 5070 Ti. Needs a model deployed with WebNN graphs, and Chrome, Edge or Naver Whale on Windows opened from a desktop shortcut that carries the options that make WebNN run on DirectML (`webnn-guide/` on the page shows how to create it and gives the line to paste). If WebNN is not running on DirectML, the page does not load the model and shows those steps instead. Loading a Base model on the standard kernel first shows a prompt that offers to switch to WebNN. Visitors whose setup can likely use WebNN (Chrome on Windows) but who are not using it get a one-time-per-visit suggestion with a time comparison chart (it can be hidden for 3 days). Any resolution works: changing it rebuilds the model for that size (about 12 s, started before you press Generate, no download — also when going back to a size used before). SPEED is not available; NegPip and LoRA work. The weights are fp16 (default) or int8 with ConvRot (rotated, then quantized): int8 downloads its own weights (about 2.1 GB), uses about 1.6 GB less GPU memory and is about 20–25% slower. On a GPU with 8 GB of memory pick int8: with 8 GB simulated on a 16 GB card, int8 at 1024² ran as fast as with 16 GB (Turbo about 4.4 s) while fp16 took over 2 minutes per image (with pixel-head decode; not measured on a real 8 GB card). The prompts that suggest WebNN have a checkbox that switches the weights to int8 as well. Not recommended below 8 GB. Loads as Standard where it is unavailable. The converter page can also write the WebNN files, so it works with models you convert yourself.
- Spectrum (on by default): on some steps the transformer blocks are skipped; the feature is forecast from earlier steps and only the output layer runs ([Han et al.](https://arxiv.org/abs/2603.01623)). With Base at 30 steps only 17 steps are computed in full — about 78 s → 49 s on the standard kernel, about 24 s → 15 s on WebNN — and only fine details change. Works with the euler and er_sde samplers, and with euler_ancestral on the simple scheduler (on normal or beta it blurs the image, so it stays off there); Turbo (8 steps) has no step to skip and runs as before.
- EasyCache: skips DiT calls on steps with little change and extrapolates from the previous result (port of the ComfyUI node). −25–29% for Base, 0–11% for Turbo.
- Low-VRAM mode (for 8 GB-class GPUs): unloads the models from GPU memory right before the VAE decode and loads them back once the image is out. Without it, on a GPU that is short of memory the VAE's leftover buffers push the DiT out to system memory and every image after the first gets slower. With 8 GB simulated on a 16 GB card, Turbo 1024² went from 35–38 s to about 19 s per image (the image is identical). With enough memory it only adds the reload, about 4–6 s per image. Standard and Fast only (not WebNN). With pixel-head decode on (the default) the VAE never runs, so this mode does nothing — it is for decoding with the VAE after turning the pixel head off.
- Pixel-head decode (on by default): instead of the VAE, a small pixel head ([sorryhyun/anima-pixel-decoder](https://huggingface.co/sorryhyun/anima-pixel-decoder)) reads the image straight from the DiT's last-layer features. Compared with decoding through the VAE, at 1024² the decode drops from about 0.9 s to 0.1 s and peak GPU memory while generating from about 10 GB to 6 GB (RTX 5070 Ti, standard kernel). Composition and colour match, but fine patterns such as lace, mesh and screentone come out softer than with the VAE. It also works with WebNN, where the VAE decode already takes 0.1 s, so the time stays about the same and peak GPU memory drops from about 10.5 GB to 8.5 GB (int8 weights: about 8.5 GB to 7 GB). Available only where the head file is deployed (the head weights are under a non-commercial licence). On by default; turn it off in the advanced options to decode with the VAE. Where deployed, an experimental [reduced-blotch head](https://huggingface.co/joykst96/anima-pixel-head-detile) can be chosen instead: fewer faint tiles on skies and plain backgrounds in colour images, but worse on black-and-white manga with screentone.

**Results**
- Gallery, lightbox, ZIP download. Each entry shows its generation settings (seed, size, time, options in use).
- Auto-save to a folder (Chromium): writes `{prefix}_00001.png` straight into the chosen folder. Only file names are read to continue the numbering; existing file contents are never read.
- Custom model: pick a folder and the page lists the models it finds inside (subfolders included), whether browser-converter output or build output, and loads the chosen one straight into memory (no OPFS). Chromium remembers the folder for the next visit. With a folder open, "Convert a checkpoint into this folder" converts a `.safetensors` straight into it without visiting the converter page (same options and same output), and selects the new model in the list when it finishes. The Turbo variant is built either with the official Turbo LoRA, which the browser downloads straight from Hugging Face (142 MB, once), or with a LoRA file you pick. If the folder was converted with "also make the reference-image graphs", reference images work exactly as with a server model.

## Documentation

This repo contains code only, no model weights. To convert and host the models yourself, see:

- [MAINTENANCE.md](MAINTENANCE.md) — how it works, accuracy checks, model conversion, deployment, development and verification tools, inference contract, pitfalls.
- Per-folder notes (Korean): [export/webnn/](export/webnn/README.md) (building WebNN graphs), [tools/graph/](tools/graph/README.md) (graph analysis and experiments), [tools/webnn/](tools/webnn/README.md) (WebNN measurement).

## License

- **Code in this repo**: MIT, except third-party portions listed in `LICENSE`.
- **The Anima model and every converted, quantized or merged derivative**: [CircleStone Labs Non-Commercial License](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md). Non-commercial use only; distributing derivatives requires the specified notice, a "modified" statement, and not implying official endorsement (`web/index.html` includes the required notice). Generated images may be used commercially under the license. As a Cosmos derivative, the NVIDIA Open Model License also applies ("Built on NVIDIA Cosmos").
- **Qwen3-0.6B-Base**: Apache 2.0.
- **NegPip**: the idea is [NegPiP](https://github.com/hako-mikan/sd-webui-negpip) by hako-mikan. The implementation follows the Anima NegPip node of [comfyui-kludge](https://github.com/joykst96/comfyui-kludge) (MIT).
- **LLLite**: the weights are by [kohya-ss](https://huggingface.co/kohya-ss/Anima-LLLite) (any-test-like-v2, inpainting) and [toyxyz](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite) (3D pose) — Anima derivatives under the non-commercial licence. Depth estimation is [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) (Apache 2.0), the 3D body is Meta's MHR (Apache 2.0; serve `mhr.LICENSE.txt` and `mhr.NOTICE.txt` with it), the pose editors are ported from [comfyui-kludge](https://github.com/joykst96/comfyui-kludge) (MIT) and use three.js (MIT, `web/js/vendor/LICENSE-three.txt`).
- **SAM 2.1** ([facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus)): Meta's model behind object selection in inpainting, Apache 2.0. When you deploy the converted files, serve `LICENSE.txt` and `NOTICE.txt` with them (`export/sam/README.md`).
- **SnapRef** ([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef)): the code is Apache 2.0; the adapter weights are an Anima derivative under a non-commercial licence. The code in `export/snapref/` and `web/js/snapref*.js` is a modified rewrite that follows the original node (`LICENSE-snapref`). When serving the adapter, also serve its `LICENSE.txt` and `NOTICE.txt` (`export/snapref/README.md`).
- **Tag autocomplete data** ([mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)): the 2026-12-25 release of "단보루 (danbooru) 태그 한글화" by mengod-hf, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the dataset's [LICENSE](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr/blob/main/LICENSE). The upstream material inside (Danbooru tag data, [PYU224/tagdb-updater](https://github.com/PYU224/tagdb-updater) (MIT), the Korean tag CSV by [NyanTong](https://github.com/nyantong)) keeps its own terms. The page serves a modified copy: `tools/convert-tags-kr.py` only rewrites the keyword marker (`<키워드>` → `키워드:`) and drops the trailing period. The file for the English UI is an English translation of the descriptions in the same release (without the classifications and keywords, and without 25 of the tags), also CC BY 4.0, converted with `tools/convert-tags-en.py`. When serving the converted CSV, also serve the dataset's LICENSE file. The CSV is not in this repo.
- **Wildcard engine** (`web/js/vendor/`): bundled from [wakaaka](https://github.com/joykst96/wakaaka), [comfyui-wakaaka](https://github.com/joykst96/comfyui-wakaaka) and zod, all MIT (`web/js/vendor/LICENSE.txt`).
- **Site icon and logo** (`web/css/icon.svg`, `docs/logo-*.svg`, the top bar in `web/index.html`): the mark is adapted from the [WebGPU logo](https://www.w3.org/2023/02/webgpu-logos.html) by W3C, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (flipped, recolored, with a letter A cut out).

This repo **does not include** model weights. Convert them yourself from the official releases and keep the license obligations when you distribute the results.

## Acknowledgements

CircleStone Labs & Comfy Org (Anima), NVIDIA (Cosmos-Predict2), Alibaba (Qwen3, Qwen-Image VAE), ComfyUI (sampler, scheduler and EasyCache reference implementations), sorryhyun/ComfyUI-Spectrum-KSampler (SPEED), hako-mikan (NegPiP — the idea of applying negative weights to the attention values only), [mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr) (Korean Danbooru tags for autocomplete), and the ONNX Runtime Web and transformers.js teams.

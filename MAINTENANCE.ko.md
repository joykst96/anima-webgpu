# 유지보수 문서

[English](MAINTENANCE.md) | 한국어

[README](README.ko.md)는 기능 소개만 담습니다. 이 문서는 모델을 직접 변환·배포하거나 코드를 고칠 때 알아야 하는 내용입니다.

## 동작 구조

| 단계 | 모델 | 형식 | 비고 |
|---|---|---|---|
| 텍스트 인코딩 | Qwen3-0.6B-Base | ONNX fp16, 샤드 | last hidden state |
| 컨텍스트 어댑터 | Anima LLMAdapter | ONNX fp16 | 이중 토큰화(Qwen3 → hidden, T5 → 쿼리), 출력은 512×1024로 0 패딩, T5 토큰 가중치를 곱함 |
| 디노이저 | Anima DiT 2B (Cosmos-Predict2) | ONNX, 가중치 int8(MatMulNBits) + 활성 int8(DP4A), fp16 입출력 | 동적 H/W, RoPE 그래프 내장, 어텐션은 `MultiHeadAttention`(FlashAttention)으로 융합, NegPip·LoRA 슬롯 입력 |
| 디코드 | Qwen-Image(Wan 2.1) VAE 디코더 | ONNX fp32 | CausalConv3d를 2D로 접음, head(전역 어텐션) / tail(국소 conv) 분할 |

- 모델 로드와 생성(엔진)은 워커(`web/workers/engine-worker.js`)에서 돕니다. ORT가 세션을 만드는 몇 초 동안에도 화면이 멈추지 않게 하려는 것입니다. 화면은 `web/js/engine.js`로만 엔진을 부르고, 엔진은 `web/js/host.js`로만 화면에 알립니다. 주소에 `?worker=0`을 붙이면 같은 엔진 모듈을 메인 스레드에서 돌립니다(문제가 워커 탓인지 가를 때).
- 크기 · 참조 이미지 · 구도 제어를 바꾸고 1초쯤 그대로 두면, 다음 장에 필요한 것(WebNN 세션 · 참조 K/V · 조건 벡터)을 생성 전에 미리 만들어 둡니다. 언제 할지는 `web/js/preload.js`, 하는 일은 `web/js/prepare.js`(생성과 같은 함수를 부릅니다)입니다. 준비를 가르는 설정이 늘면 `web/js/prep-gate.js`의 `prepKey`에 더합니다.
- 샘플러·스케줄러는 JavaScript로 돕니다. 스텝마다 DiT를 1회(CFG 1) 또는 2회(CFG > 1) 호출합니다.
- ORT는 `WebAssembly.Suspending`이 있으면(Chrome 137+) **JSPI 빌드**(네이티브 C++ WebGPU EP)를 씁니다. DP4A int8 matmul과 FlashAttention 커널은 이 빌드에만 있습니다. 없으면 JSEP 빌드로 폴백합니다. 버전은 1.26.0 고정(`?ort=x.y.z`로 다른 버전 시험 가능).
- **셰이더 교체** (`web/js/ort-shaders.js`, ORT보다 먼저 불러옴): NVIDIA + Windows에서는 ORT 커널 두 개(FlashAttention, DP4A int8 행렬곱)의 WGSL을 더 빠른 것으로 바꿔 넣습니다. ORT 1.26의 어텐션 셰이더는 private 배열을 반복문 변수로 읽는데, D3D12 셰이더 컴파일러가 이를 메모리로 내보내 느려집니다. 반복문을 펼치면 해결됩니다(1024², Turbo 8스텝, RTX 5070 Ti: 표준 12.9 → 8.4초, 빠르게 11.8 → 7.4초). 바인딩·유니폼·디스패치 수는 ORT 것 그대로입니다. 행렬곱은 비트까지 같고, 어텐션은 마지막 자리 반올림이 달라 픽셀 해시가 바뀝니다. 원문이 알려진 지문과 일치할 때만 바꾸므로 ORT 버전이나 커널 변형이 다르면 원래 것을 쓰고, 파이프라인 컴파일이 실패해도 원래 것을 씁니다. `?shaders=0`으로 끕니다(전후 비교용). ORT 버전을 바꿀 때는 새 커널과 비교한 뒤 지문을 갱신하거나 파일을 지우세요.
- VAE는 head를 한 번 돌리고 tail을 가로 띠로 나눠(halo 16 latent) 돌립니다. 단일 호출과 비트 단위로 같으면서 정점 메모리가 띠 크기로 묶입니다. 1024²를 넘으면 head의 어텐션도 쿼리 청크별로 나눠 돌립니다.
- DiT를 갈아 끼울 때(모델 전환·정밀도 변경·WebNN의 LoRA 반영)는 텍스트 인코더·어댑터·VAE도 함께 내렸다 올립니다. ORT WebGPU의 버퍼 캐시는 GPU 컨텍스트를 쓰는 세션이 전부 해제돼야 비워지기 때문입니다(함정 14).
- **저VRAM 모드**(고급 옵션, 표준·빠르게 전용): VAE 직전에 WebGPU 세션을 전부 내려 그 캐시를 비우고 VAE만 다시 만듭니다. 그림이 끝나면(실패한 장도) 큐가 다음 작업 전에 나머지를 다시 만듭니다. 이를 위해 세션마다 재료를 붙여 둡니다(`sessions.js` `createSession`): 그래프 바이트와, 가중치를 OPFS 캐시나 고른 파일에서 다시 읽는 함수입니다. 병합한 LoRA 바이트는 이 모드가 켜져 있을 때만 보관하므로, 모드를 켜기 전에 LoRA를 넣어 로드한 모델은 다시 로드할 때까지 이 모드를 건너뜁니다. 이유: 8GB급 카드에서는 VAE가 남긴 버퍼가 두 번째 그림부터 DiT를 공유 메모리로 밀어내고, VAE 띠를 더 잘게 나누면 캐시에 남는 버퍼 크기가 늘어 오히려 나빠집니다.
- **픽셀 헤드 디코드**(고급 옵션, 기본 켜짐 — 설정을 저장한 적이 있는 브라우저는 저장된 값을 따릅니다): VAE 대신 픽셀 헤드(`out/pixel_head/anima_pixel_head.onnx`, `PATHS.pixelHead`)로 디코드합니다. 헤드는 마지막 모델 호출의 `final_layer.linear` 입력(토큰당 2048)과 그 호출의 입력 latent를 읽습니다. 그 텐서는 서버 그래프에 없으므로, 옵션이 켜져 있으면 로더가 받은 DiT 그래프 바이트에 출력 `pixel_feat`를 덧붙여 세션을 만듭니다(`web/js/onnx-tap.js` — protobuf 끝에 Cast 노드와 출력 하나를 붙임, 서버·변환 페이지·사용자 모델 공통, 다른 출력의 값은 그대로). 그래서 옵션을 켜고 끌 때 DiT를 다시 올립니다. 샘플러는 마지막 호출임을 `denoise`의 다섯째 인자로 알리고, 큐는 그 호출에서만 `pixel_feat`를 함께 받아(CFG면 두 갈래를 `f_u + g·(f_c − f_u)`로 합침) `web/js/pixel-head.js`가 헤드를 한 번 돌립니다. 헤드 파일이 없거나, 특징을 붙이지 못했거나, 헤드 실행이 실패하면 그 장은 VAE로 디코드합니다(VAE 세션은 그대로 올려 둠). 헤드로 디코드한 장은 저VRAM 모드의 세션 내리기를 하지 않고, 워밍업도 VAE 대신 헤드를 돌립니다(VAE를 한 번이라도 돌리면 그 버퍼가 캐시에 남음). WebNN 동적 그래프(fp16·int8 ConvRot, LoRA 슬롯·Spectrum 본체 포함)에도 같은 방식으로 붙입니다. 두 가지가 다릅니다(`addPixelTap`의 `featHW`). ① 특징이 `[1, 토큰, 2048]` 3차원이라 `Reshape([1, 1, latent 높이/2, 너비/2, 2048])`를 더 붙입니다. 형상은 상수로 들어가므로 해상도를 바꿔 세션을 다시 만들 때(`resizeWebnnDit`) 그 크기로 다시 붙입니다. 5차원으로 선언만 하면 세션 생성이 형상 추론 오류로 실패합니다. ② int8 ConvRot 그래프는 마지막 선형층의 입력이 회전된 값이라 회전 전 텐서를 집습니다(회전된 값으로는 VAE 대비 14dB로 깨짐). 헤드 세션은 DiT가 WebNN이어도 WebGPU로 올립니다. 붙인 그래프를 브라우저가 거부하면 원래 그래프로 다시 만들어 그 모델만 VAE로 디코드하고, 정적 그래프(이전 빌드)에는 붙이지 않습니다. Spectrum은 마지막 스텝을 예측하지 않으므로 함께 쓸 수 있습니다. WebNN 실측(Turbo, Chrome 158): 붙여도 VAE 그림은 픽셀 동일, 헤드 그림은 VAE 대비 30.9~33.4dB, 디코드 0.11s → 0.06s, 그래픽카드 전체 사용량 최대 fp16 13.4 → 9.7GB · int8 11.7 → 8.1GB. 표준·빠르게 실측(Turbo 1024², RTX 5070 Ti): 디코드 0.86s → 0.08s, 브라우저 GPU 프로세스 정점 10.3 → 5.9GB, VAE 대비 PSNR 29~34dB(가는 무늬가 뭉개짐).
- **Spectrum**(고급 옵션, 기본 켜짐 — 설정을 저장한 적이 있는 브라우저는 저장된 값을 따릅니다): 건너뛰는 스텝에서는 블록 전체를 생략하고, 앞 스텝들의 특징으로 예측한 특징을 출력층(머리)에만 통과시킵니다(`web/js/spectrum.js`). 특징은 `final_layer`의 LayerNorm 입력(마지막 블록 출력)입니다 — 픽셀 헤드가 읽는 `final_layer.linear` 입력은 σ 변조를 거친 뒤라 쓸 수 없습니다. WebNN은 서버의 `<그래프>_sp.onnx`(특징 출력이 붙은 본체)와 머리를 로드할 때 올립니다. 표준 커널은 그래프를 새로 올리지 않고, 로드할 때 브라우저에서 특징 출력 `spectrum_feat`를 붙입니다(`web/js/onnx-tap.js` `addSpectrumTap` — 설정과 무관하게 붙이며, 읽어 오지 않으면 값과 시간이 그대로입니다). 머리는 WebNN용으로 배포한 `<dit>_q8a4fns_wnnd_head.onnx`(+ `.data`, fp16 37MB)를 Spectrum을 실제로 쓰는 첫 장에서 WebGPU 세션으로 올립니다(`loader.js` `ensureSpectrumHead`): 표준 본체(int8 가중치)가 낸 특징을 같은 σ로 통과시키면 본체 출력과 0.5% 안쪽으로 같아 표준용 머리를 따로 두지 않습니다. 표준 커널에서는 특징을 CPU로 읽어 합산합니다(베이스 30스텝 CFG 5 1024²: 78초 → 49초). 건너뛸 스텝이 없는 스텝 수(Turbo 8스텝)에서는 아무 말 없이 평소대로 계산하고, 샘플러가 맞지 않거나 머리가 없는 모델이면 로드한 모델당 한 번만 알립니다. 사용자 설정 모델은 WebNN fp16 파일을 함께 변환한 폴더에만 머리가 있습니다.
- **WebNN 경로(실험, 선택)**: 고급 옵션에서 고르면 DiT와 VAE만 ORT의 WebNN EP(`ort.all` 번들, 표준 경로와 다른 모듈 인스턴스)로 돕니다. 텍스트 인코더·어댑터·샘플러는 그대로입니다. 최근 Chrome·Edge(159에서 확인)는 Windows에서 WebNN을 DirectML이 아니라 ORT의 WebGPU 실행기로 돌리는데, 이 모델에서 3배 느리고 fp16 MatMul의 합을 fp16으로 누적해 그림이 달라집니다. 페이지에서 실행기를 고를 수 없어, 모델을 올리기 전에 작은 계산 두 개로 DirectML인지 가려(`web/js/webnn-provider.js`) 아니면 올리지 않고 바탕 화면 바로 가기를 만드는 방법을 보여 줍니다. 바로 가기는 `--webnn-ort-ignore-ihv-eps`와 `--disable-features=WebNNCompilerProcess`, WebNN 플래그, 전용 프로필 폴더, 이 페이지의 주소를 담습니다. 두 번째 옵션은 Chrome 160부터 필요합니다: 160은 그래프를 격리된 프로세스에서 컴파일하는데 거기서는 DirectML을 쓸 수 없어, 첫 옵션만으로는 LiteRT로 넘어갑니다. 바로 가기 칸은 259자까지고 넘으면 잘리므로, 페이지 주소는 32자까지만 들어갑니다(Edge용 기준). 이미 켜져 있는 브라우저에는 옵션이 먹지 않아 프로필을 따로 쓰고, 그래서 모델 캐시와 설정도 따로입니다. DiT는 동적 그래프입니다: 세션을 만들 때 latent 크기를 `freeDimensionOverrides`로 고정하고, 다른 해상도 작업이 오면 세션을 내린 뒤 다시 만듭니다(Spectrum 머리·WebNN VAE도). 가중치는 JS에 들고 있지 않고 전환 때마다 OPFS 캐시(또는 고른 파일)에서 다시 읽으므로 생성 중 RAM은 정적 그래프 수준이고, 전환은 약 12초입니다(세션 만들기는 그래프에 붙인 출력마다 늘어납니다: 아무것도 붙이지 않으면 약 6~7.5초, 픽셀 헤드용 특징 출력 +약 1.5초, Spectrum 특징 출력 +약 1초). 가중치는 두 벌: fp16(`<그래프>_wnnd.onnx`, 기본)과 ConvRot을 건 int8(`<그래프>_wnndr.onnx`, 고급 옵션의 'int8 가중치 (ConvRot)' — 자기 샤드 약 2.1GB). VAE는 fp16 계산 그래프를 씁니다. `<vae>_head_wnn16.onnx`·`<vae>_tail_wnn16.onnx`가 있으면 head를 한 번 돌리고 tail을 높이가 같은 가로 띠로 나눠 돌립니다(`vae.js` `planWebnnStrips`). DirectML은 첫 실행 때 잡은 버퍼를 세션이 살아 있는 동안 놓지 않아서, 이렇게 하면 1024²에서 한 번에 돌릴 때보다 약 2GB 덜 씁니다. 두 파일이 없으면 `<vae>_wnn16.onnx` 하나로 한 번에 돌립니다. LoRA는 표준과 같은 슬롯 방식입니다. NegPip은 같은 그래프에 `negpip_mask` 입력을 넣은 그래프(`…n.onnx`, 샤드 공유)로 씁니다. Spectrum은 본체가 내놓은 특징을 GPU 텐서로 둔 채 fp16 머리 그래프(`…_wnnd_head.onnx`·`…_headk.onnx`)만 돌려 예측 스텝을 만듭니다. 이전 정적 1024² 그래프(`<그래프>_wnn1024{,n}.onnx`)만 있는 모델도 로드합니다(1024×1024 전용). `navigator.ml`이 없거나 파일이 없거나 세션 생성이 실패하면 표준 경로로 로드합니다.

## 정확도 (ComfyUI 대비)

ComfyUI v0.43 + anima-base-v1.0을 기준(PyTorch fp32)으로 직접 대조한 결과입니다.

| 항목 | 결과 |
|---|---|
| 스케줄러 `simple`·`normal`, 샘플러 `euler`·`er_sde`·`cfgpp_ud10_ab` | 원본 수식을 옮긴 기준과 ≤2.5e-7 (float32 반올림 수준) |
| 스케줄러 `beta`, 샘플러 `euler_ancestral` | ComfyUI 함수 자체와 ≤2.2e-7 (`beta_scheduler` 1~200스텝 — 겹치는 칸을 빼 짧아지는 길이까지, `sample_euler_ancestral`은 흉내 모델과 같은 잡음을 넣어서) |
| 초기 잡음 (`web/js/torch-randn.js`) | `torch.manual_seed(seed)` + CPU `torch.randn` float32(torch 2.14.1, Windows, AVX2)와 비트까지 같음 — 32가지: 해상도 4종, 시드 0~2⁶⁴−1·음수, 16의 배수가 아닌 길이, batch 2 |
| SPEED(DCT·스펙트럼 확장) | 원본 `spd_core` 대비 4~6e-8 |
| 프롬프트 가중치·토큰화 | ComfyUI `token_weights`와 구간·가중치 일치, Qwen 토큰열 일치 |
| DiT 1회 출력 (같은 입력) | 베이스 0.8~1.7%, Turbo 1.6~3.0% |
| 그 오차의 출처 | 가중치 int8(블록 32)은 1% 미만. 활성 int8(DP4A)이 대부분이고, 그중 가장 큰 타임스텝 임베딩 2개 층은 fp32로 둡니다 |

같은 시드면 ComfyUI KSampler(batch 1)와 같은 초기 잡음이 나오므로, `euler`에서는 ComfyUI와 같은 그림이 됩니다. Turbo v1.2b, WebNN fp16, 1024², 8스텝, CFG 1, NegPip, 10장면 × 프롬프트 4가지에서 ComfyUI bf16과의 픽셀 평균 절대 차이는 7.9~12.8입니다. ComfyUI 자체의 int8 ↔ bf16(7.4~13.0)과 같은 크기이고, 예전 난수로는 62~70(다른 그림)이었습니다. 스텝마다 잡음을 더하는 샘플러(`euler_ancestral`, `er_sde`, SPEED의 재잡음)는 여전히 다릅니다. ComfyUI는 그 잡음을 그래픽카드에서 뽑고(`default_noise_sampler`, CUDA `torch.Generator`), torch의 CUDA 커널은 원소를 GPU의 SM 수에 따라 나누므로 값이 그래픽카드마다 달라 페이지에서 재현할 수 없습니다. 페이지는 스텝 잡음에 시드 mulberry32를 그대로 씁니다. `euler_ancestral`(Turbo, 8스텝)에서는 장면·화면 구성·인물 위치는 ComfyUI를 따르고 자세·세부는 다릅니다(차이 43~61, int8 ↔ bf16 5~26).

torch가 잡음을 만드는 방식(2.14.1, 헤더 `ATen/core/MT19937RNGEngine.h`, `ATen/core/TransformationHelper.h`, `ATen/native/cpu/DistributionTemplates.h`, `ATen/native/cpu/avx_mathfun.h`에서 확인): 시드의 하위 32비트로 mt19937을 초기화합니다. 먼저 모든 원소를 균등 난수 `(u32 & 0xFFFFFF)·2⁻²⁴`로 채운 뒤 16개씩 Box–Muller를 합니다(u1 = 1 − x[0..7], u2 = x[8..15], out[j] = r·cos θ, out[j+8] = r·sin θ). 길이가 16의 배수가 아니면 마지막 16칸을 새 균등 난수 16개로 다시 만듭니다(16개 미만은 다른 경로). AVX2 CPU에서 log·sin·cos는 libm이 아니라 `avx_mathfun.h`의 Cephes float32 다항식입니다. 정확한 `Math.log/cos/sin`으로는 17%가 마지막 비트에서 달라집니다. 그 특수화는 AVX2 빌드에만 있습니다. `torch.backends.cpu.get_cpu_capability()`가 다른 값(AVX-512, ARM 등)인 PC에서는 `std::log/cos/sin`을 쓰는 스칼라 판이라, 그런 PC의 ComfyUI는 페이지와 마지막 비트가 다를 수 있습니다(재 보지 않음).

## 포함하지 않은 것 — 직접 채우기

이 레포에는 코드만 들어 있습니다. 아래는 일부러 뺐고, '선택'인 것은 없어도 페이지가 동작합니다.

| 무엇 | 위치 | 채우는 법 |
|---|---|---|
| 모델 가중치·그래프 | `out/dit/`, `out/text_encoder/`, `out/adapter/`, `out/vae/` | 공식 배포본에서 '모델 변환'의 절차로 만들거나, 변환해 둔 공식 모델을 [Hugging Face](https://huggingface.co/joykst96/anima-2b-webgpu-onnx)에서 받습니다(라이선스 조건 적용). |
| 토크나이저 (선택) | `tokenizers/{qwen3,t5}/` | `export/prepare_tokenizers.py`. 없으면 Hugging Face Hub에서 받습니다. |
| 태그 자동완성 데이터 (선택) | `out/danbooru_tags_kr_20261225.csv`(한국어 화면), `out/danbooru_tags_en_20261225.csv`(영어 화면) | 레포에 없습니다. 페이지는 화면 언어에 맞는 파일 하나만 받고, 인덱스도 언어마다 따로 저장합니다. **한국어**: [mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)(CC BY 4.0)에서 `danbooru-tags-backslash-kr-2026-12-25.csv`를 받아 `uv run tools/convert-tags-kr.py <받은.csv> out/danbooru_tags_kr_20261225.csv`로 만들고, 데이터셋의 `LICENSE`를 `out/danbooru_tags_kr.LICENSE.txt`로 함께 둡니다. **영어**: 같은 데이터셋의 설명을 영어로 번역한 CSV(열 `tag,category,post_count,definition_en`, 태그는 `blue_hair`처럼 Danbooru 표기 그대로)를 `uv run tools/convert-tags-en.py <번역.csv> out/danbooru_tags_en_20261225.csv`로 변환합니다. 원본이 CC BY 4.0이라 번역본도 같은 출처 표시와 `LICENSE`가 필요합니다. 다른 판으로 바꿀 때는 **이름의 날짜도 바꿔** 새 파일로 올립니다(CSV에는 캐시 지정이 없어, 같은 이름으로 덮어쓰면 브라우저나 CDN에 남은 옛 파일로 인덱스를 만들 수 있습니다). 그리고 `web/js/autocomplete.js`의 `AC_CSV_URL`을 새 이름으로 고치고 `AC_DB_VER`를 올려 옛 파일로 만든 IndexedDB 인덱스를 버리게 합니다. CSV를 페이지 JS보다 먼저 올립니다. 형식: (선택) 헤더 `name,category,post_count,description` 다음 한 줄에 태그 하나, 한글 별칭은 따옴표 친 설명 안의 `키워드:` 뒤에 콤마로 구분. 설명에 `키워드:`가 없으면(영어 파일) 맨 앞 `[분류]`를 뗀 설명을 그대로 보입니다. 없으면 자동완성만 꺼집니다. |
| 내 모델 목록 | `web/js/config.js` | 들어 있는 파일은 Anima만 담고 있습니다. 자기 목록(`export/model-list.yml` 또는 따로 둔 배포 목록)으로 `gen_models.py`를 돌려 만드세요. |
| 변환 매핑표 | `web/convert/anima2b.map.json`, `anima2b.wnn.map.json`(WebNN용) | 들어 있는 매핑표는 관리자의 템플릿 빌드에 맞춰져 있고, 변환기가 템플릿 해시를 확인합니다. 자기 빌드로 `export/make_convert_map.py`를 돌려 다시 만들고(WebNN용은 `--webnn`), 그 그래프를 템플릿으로 올리세요. |
| 골든 기준 | `tools/golden.json` | 픽셀 해시는 빌드·ORT 버전·GPU·드라이버마다 다릅니다. 처음 실행할 때 직접 만드세요('개발·검증 도구' 참고). |

## 모델 변환

### 환경

- Anima가 도는 ComfyUI(portable 권장). 확인한 구성은 v0.43.0 + Python 3.13 + PyTorch 2.14(cu130)입니다.
- 추가 패키지: `onnx`, `onnxruntime`, `onnxscript`(portable이면 `python_embeded\python.exe -m pip install ...`).
- 파일(Hugging Face): `circlestone-labs/Anima`의 `anima-base-v1.0.safetensors`, `qwen_3_06b_base.safetensors`, `qwen_image_vae.safetensors`, `circlestone-labs/Anima-Official-LoRAs`의 `anima-turbo-lora-v0.2.safetensors`.
- GPU 16GB면 충분합니다(DiT fp32 export 정점 ~10GB). RAM은 양자화 때 10GB 안팎을 씁니다.
- Windows에서 로그를 파일로 돌릴 때는 `PYTHONIOENCODING=utf-8`을 주세요(torch.onnx 진행 표시가 cp949에서 실패).

### DiT: 한 번에

ComfyUI portable 루트에서:

```bat
export\build_dit.bat ComfyUI\models\diffusion_models\anima-base-v1.0.safetensors anima
```

베이스와 Turbo(스크립트 상단 `TURBO_LORA`를 병합) 각각에 대해 6단계를 돕니다:

1. `export_dit.py --dynamic --fp32-act` — 동적 해상도 ONNX(fp32 활성, fp16 입출력)
2. `quantize_dit.py --bits 8 --no-exclude --accuracy-level 4 --fp32-t-embed` — int8 가중치 + DP4A, t_embedder 2개 층만 활성 fp32
3. `fuse_attention.py` — 분해된 SDPA → `MultiHeadAttention`(FlashAttention). `.fuse_meta.json` 생성
4. `add_negpip.py` — NegPip용 입력 `context_v` 추가. NegPip은 [comfyui-kludge](https://github.com/joykst96/comfyui-kludge)의 Anima NegPip(MIT)을 따릅니다: 음수 가중치가 있는 프롬프트는 context를 둘로 만들어, cross-attention의 key는 `어댑터 출력 × |w|`를, value는 `어댑터 출력 × w`를 읽습니다. 그래프는 그 둘을 입력 둘로 받습니다 — `context`(k_proj가 읽음)와 `context_v`(v_proj와 그 LoRA 슬롯 가지가 읽음). 음수 가중치가 없으면 페이지가 두 입력에 같은 텐서를 주어 원래 그래프와 같은 값입니다. 부정 프롬프트를 따로 인코딩해 긍정 뒤에 잇는 규칙(가중치 × −강도, 부정의 `</s>`는 뺌)은 페이지의 `web/js/prompt.js` `negpipTokens`에 있습니다. WebNN 빌드는 샤딩이 끝난 그래프에 `--graph-only`로, LoRA 슬롯보다 먼저 겁니다
5. `shard_onnx_data.py --shard-mb 400` — 가중치를 400MB 샤드로
6. `add_lora_slots.py --rank 48` — LoRA 슬롯 그래프(샤드는 공유). 48은 서버 파일의 자리표시일 뿐입니다 — 페이지가 세션을 만들기 직전에 층마다 슬롯을 붙인 LoRA의 실제 랭크(최대 128)로 고치고, LoRA가 없는 층은 가지를 뺍니다(`web/js/onnx-lora.js`). 구조를 알아보지 못하는 그래프만 48을 그대로 씁니다. 표준·빠르게에서는 LoRA를 붙여도 세션은 일반 그래프로 만들고, 이 그래프는 층의 가중치가 샤드 어디에 있는지 알아내는 데만 씁니다(함정 20)

결과: `out/dit/{prefix}_dit_dyn32_q8a4fns.onnx`(일반) / `_q8a4fnLs.onnx`(LoRA 슬롯), Turbo는 `dit_turbo32`.

### DiT: 페이지용 후처리

페이지는 정밀도가 '빠르게'(기본값, `settings.js` — 설정을 저장한 적이 있는 브라우저는 저장된 값을 따릅니다)면 `<그래프>_f16.onnx`를, '표준'이면 `<그래프>.onnx`를 씁니다. '빠르게' 그래프가 없으면 '표준'으로 올립니다. 일반·슬롯 그래프마다:

```bash
python -I export/fp16_zones.py <그래프>.onnx <그래프>_f16.onnx --fast
```

그래프만 바꾸고 샤드는 원래 것을 그대로 참조합니다. 이미 서버에 있는 모델 전체에 한 번에 적용하려면 `export/make_fast_graphs.py`를 쓰세요.

### 2026-12-01 이전에 만든 그래프에서 옮기기

그날 두 가지가 바뀌었습니다: NegPip 입력이 부호 하나(`negpip_mask`)에서 value용 context(`context_v`)로 바뀌었고, cross-attention 패딩 압축(`<그래프>_x.onnx`, `xattn_compact.py`)을 없앴습니다(표준 커널 Turbo에서 장당 0.4~0.6초를 주는 옵션이었습니다). 이미 배포한 그래프는 체크포인트 없이 옮길 수 있습니다:

```bash
python export/migrate_negpip.py --src out/dit --out out/dit        # 그래프만 읽고 쓴다(가중치 불필요)
```

- 서버가 `.onnx`를 1년 immutable로 캐시시키므로 같은 이름으로 덮어쓸 수 없습니다. 그래서 새 형태의 그래프는 이름에 `k`를 붙인 **별칭**으로 둡니다: 표준 커널 `<b>.onnx` → `<b>_k.onnx`, `<b>_f16.onnx` → `<b>_k_f16.onnx`(`<b>_k.onnx`에서 다시 만듦), `<b>_srT`·`_srR`·`_srRs`도 같은 식, `_x`는 없앰. WebNN은 `…_wnnd[r]n…` → `…_wnnd[r]k…`(곁파일도 새 이름으로 복사).
- 가중치 샤드, 표준 커널의 곁파일(`.manifest.json` 등), 배포 구성(`config.js`)의 그래프 이름은 **그대로**입니다. 페이지가 별칭을 먼저 찾고 없으면 원래 이름으로 갑니다(`web/js/model-files.js` `ditGraphNames`, WebNN은 `k` → `n` → NegPip 없는 그래프). 방문자는 새 그래프 파일만 다시 받습니다.
- 원래 이름의 그래프가 옛 형태면(예전에 변환해 둔 사용자 폴더, 아직 옮기지 않은 모델) 페이지는 그 입력을 채워 그대로 돌리되 NegPip은 쓰지 않습니다(`dit-feed.js` `contextFeed`).
- 새로 빌드하는 모델은 처음부터 새 형태라 별칭이 필요 없습니다. 옮긴 뒤에는 변환 매핑표의 그래프 절도 다시 만듭니다(`make_convert_map.py --graphs-only --add-snapref`).

### WebNN 그래프 (선택)

고급 옵션 'WebNN (실험)'이 쓰는 그래프는 따로 만듭니다. ComfyUI portable 루트에서 `<repo>\export\webnn\build_webnn.bat <ckpt> <prefix>`를 실행하면 베이스·Turbo DiT(동적, fp16과 int8 ConvRot 가중치 각각에 NegPip·LoRA 슬롯 그래프와 Spectrum 본체 그래프, fp16 Spectrum 머리)와 VAE(fp16 계산) 그래프가 나옵니다. int8 가중치는 `export/webnn/webnn_q8.py --rot 64`가 입력 채널 64개씩 Hadamard로 회전(float64로 정확히 계산)한 뒤 블록 32로 양자화하고, NegPip·슬롯 그래프는 `--like`로 그래프만 바꿔 같은 샤드를 씁니다. 파일이 없으면 페이지는 표준 경로로 로드합니다. 자세한 것은 [export/webnn/README.md](export/webnn/README.md).

### 텍스트 인코더·어댑터·VAE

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

VAE는 fp32로 export합니다. `--size`는 trace 크기일 뿐이고(그래프는 동적), fp32 VAE를 1024로 trace하면 16GB에서 OOM이 날 수 있습니다.

### 다운로드용 압축본 (선택)

텍스트 인코더·어댑터·VAE는 fp16/fp32라 압축하면 줄어듭니다(세 가지 합계 1.56 → 1.05GB). DiT는 int8이라 거의 줄지 않아 대상이 아닙니다.

```bash
uv run --no-project --with numpy python export/pack_weights.py out/text_encoder/qwen3_06b_s.onnx.{0,1,2}.bin \
  out/adapter/anima_llm_adapter.onnx.data out/vae/qwen_image_vae_decoder_dyn32_2dc.onnx.data   # → <파일>.pack.bin, 원본과 대조까지
```

- 압축본을 원본 옆에 올리고 모델 목록에 `paths.packed: [te, adapter, vae]`를 적습니다. 적지 않으면 원본을 받습니다.
- **서버에 올려 둔 바로 그 파일로 만드세요.** 페이지는 크기가 다른 압축본만 걸러냅니다. 다시 빌드한 파일처럼 크기가 같고 내용이 다르면 알아채지 못합니다.
- **원본도 그대로 두세요.** 페이지가 원본의 크기로 캐시를 검증하고, 압축본이 없거나 손상됐으면 원본을 받습니다.
- 페이지는 받으면서 워커(`web/workers/unpack-worker.js`)에서 풀고, 캐시에는 푼 내용을 원본 이름으로 넣습니다. 이미 받은 사용자는 다시 받지 않습니다.
- 서버의 gzip 전송(`Content-Encoding`)으로 대신하지 마세요. 압축된 길이가 캐시 파일 크기와 달라 방문할 때마다 다시 받게 됩니다.

**가중치를 다른 곳에 두기(선택).** 모델 목록에 `paths.mirror: https://huggingface.co/<계정>/<저장소>/resolve/<커밋>/`을 적으면 큰 가중치(`te` · `adapter` · `vae` · DiT의 `.bin` · `.data`, 압축본 포함)를 그 주소에서만 받습니다. 자기 서버에는 묻지 않으므로 서버에 두지 않아도 됩니다. `out/…` 경로가 주소 뒤에 그대로 붙습니다.

- 그래프와 manifest, 그 밖의 파일(SnapRef · LLLite · 픽셀 헤드 · VAE 인코더)은 그대로 자기 서버에서 받습니다. 캐시 이름이 바뀌지 않아, 이미 받은 방문자는 다시 받지 않습니다.
- 파일 크기는 한 번만 묻고 브라우저에 기억해 둡니다. 다음에 불러올 때는 그 주소로 요청을 보내지 않습니다.
- 받지 못하거나, 15초 동안 아무것도 오지 않거나, 크기가 다르면 세 번까지 시도한 뒤 안내를 띄우고 멈춥니다. 자기 서버에서 대신 받지는 않습니다. 이미 캐시에 있는 가중치는 그 주소가 막혀 있어도 그대로 씁니다.
- 서버의 그래프와 맞는 파일이어야 합니다(크기만 확인합니다). 주소는 커밋 해시로 고정하세요. 페이지는 이 주소의 파일이 바뀌지 않는다고 보고 동작합니다.
- [joykst96/anima-2b-webgpu-onnx](https://huggingface.co/joykst96/anima-2b-webgpu-onnx)에 변환한 공식 모델이 이 구조로 있습니다.

### 픽셀 헤드 (선택)

고급 옵션 '픽셀 헤드 디코드'가 쓰는 헤드입니다. 가중치는 Hugging Face `sorryhyun/anima-pixel-decoder`의 `anima_pixel_head.safetensors`(×1 헤드)이고, **비상업 라이선스(Anima 파생)** 이므로 배포 전에 확인하세요.

```bash
python export/export_pixel_head.py --weights <anima_pixel_head.safetensors> --out out/pixel_head/anima_pixel_head.onnx
```

가중치를 포함한 단일 파일(fp32, 약 89MB)이 나오고, PyTorch 출력과 대조까지 합니다(`--ref <원본 pixel_head.py 폴더>`를 주면 원본 모듈과도 대조). 모델 목록의 `paths.pixel_head`가 이 파일을 가리킵니다. 파일을 두지 않으면 옵션을 켜도 VAE로 디코드합니다. DiT 그래프는 손대지 않습니다(특징 출력은 페이지가 붙임).

**얼룩 줄인 헤드 (실험, 선택)** — [joykst96/anima-pixel-head-detile](https://huggingface.co/joykst96/anima-pixel-head-detile). 위 헤드가 평평한 면에 남기는 옅은 8×8px 타일을 줄이도록 추가 학습한 것입니다. 저장소의 `onnx/anima_pixel_head_detile.onnx`를 `out/pixel_head/`에 두고 `paths.pixel_head_detile`을 적으면 고급 옵션에 체크박스가 나옵니다(기본 꺼짐). 바꾸면 DiT를 다시 로드하지 않고 다음 장부터 적용됩니다. Turbo 8스텝과 베이스 30스텝의 컬러 그림에서는 기본 헤드보다 낫고, 스크린톤을 깐 흑백 만화와 4스텝에서는 더 나쁩니다. 비상업 라이선스는 같습니다.

### 참조 이미지 — SnapRef (선택)

'참조 이미지' 묶음이 쓰는 그래프와 자산입니다([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef), 어댑터 가중치는 **비상업 라이선스** — 배포 전에 확인하세요). 참조 이미지를 DiT에 한 번 통과시켜(σ = 0, 전용 LoRA, 위치 오프셋) 블록 28개의 self-attention key/value를 받아 두고, 생성할 때 타깃의 self-attention key/value 앞에 이어 붙입니다. 조건 호출만 참조를 읽습니다.

```bash
python export/snapref/build_snapref.py --ckpt <anima-base-v1.0.safetensors> [--lora <turbo lora>] --name <key>_dit_{dyn32|turbo32} \
  --adapter <snapref_v3.safetensors> --adapter-name snapref_v3 --out out [--encoder-vae <qwen_image_vae.safetensors>]
```

- **가중치는 새로 만들지 않습니다.** 내보내기에 입력 두 개(`pos_off`, `mode_vec`)를 더하고 운영과 같은 후처리를 그대로 건 뒤, 전용 LoRA 가지·참조 K/V 입력·K/V 출력을 그래프 수술(`add_snapref.py`)로 붙입니다. 결과 그래프는 이미 배포한 샤드(표준 · WebNN fp16 · WebNN int8)를 그대로 가리킵니다. 빌드 끝에 찍히는 샤드 해시가 배포한 샤드와 같아야 합니다.
- 변형 하나에 그래프 78개(각 4~8MB, 그중 32개는 아래의 '캐릭터' 모드용 `_b14-20` — 없어도 동작합니다): 표준 커널 `_srT`·`_srT_f16`(타깃용)·`_srR`(레퍼런스 패스용) × 일반·슬롯, WebNN `_srT`·`_srTb`(참조 가림, CFG > 1)·`_srR`과 타깃용의 `_sp` × fp16·int8 × NegPip 유무 × 일반·슬롯. 모델과 무관한 자산은 어댑터 가중치(`snapref-assets/`, 364MiB)와 VAE 인코더(`vae/…encoder…`, 77MB)입니다.
- 모델 목록의 `paths.snapref_adapter`·`paths.snapref_encoder`를 둘 다 적으면 페이지에 묶음이 나옵니다. 그래프가 없는 모델은 안내를 남기고 참조 없이 생성합니다.
- 페이지 동작(`web/js/snapref.js`): 참조·모드·출력 해상도·모델(LoRA 포함)이 바뀌면 인코딩과 레퍼런스 패스를 다시 돕니다(위치 오프셋이 출력 크기에 달려 있습니다). 그동안 생성용 세션을 전부 내렸다가 다시 올립니다 — 겹쳐 올리면 ORT WebGPU의 버퍼 캐시 때문에 GPU 메모리가 3GB 가까이 늘어난 채 남습니다. K/V는 fp16으로 CPU에 두고 GPU 버퍼(WebNN은 MLTensor)로 올려 씁니다. 최근 두 출력 해상도의 K/V를 CPU에 남겨 두므로(참조 1MP에 칸마다 RAM 약 0.9GB), 두 해상도를 번갈아 쓰거나 WebNN에서 CFG 1과 CFG > 1을 오갈 때는 레퍼런스 패스 없이 다시 올리기만 합니다. GPU에는 지금 쓰는 것만 둡니다.
- 참조는 세 장까지입니다. 장마다 따로 레퍼런스 패스를 돌고 K/V를 토큰 축으로 이어 붙입니다(원본 노드의 `image_2` · kludge 노드의 `image_3`과 같습니다 — 그래프는 그대로, WebNN은 타깃용 세션의 참조 토큰 수가 모든 장의 합). 모드를 장마다 고를 수 있지만 원본 노드는 노드 하나에 모드 하나이고, 서로 다른 모드를 섞는 것은 어댑터가 학습한 적 없는 조합입니다(화면에 실험 기능이라고 알립니다). K/V 조각은 (참조·모드·출력 해상도)별로 따로 받아 두므로 한 장만 바꾸면 그 장만 다시 돕니다.
- 모드 전용 가지(SnapRef v3: `style` · `duo_ref` · `duo_tgt`). 어댑터에 그 모드의 가지가 있으면, 그 모드는 해당 쪽 LoRA 뒤에 가지를 붙인 그래프로 돕니다(`lora_scale3[2]`가 가지 칸): style → 레퍼런스 패스 `_srRs`, **두 캐릭터**(원본 노드의 `two_characters`) → 레퍼런스 패스 `_srRd`와 타깃용 `_srTd`(표준, '빠르게'는 `_srTd_f16`) · WebNN `_srTd` · `_srTbd`와 그 `_sp`. 두 캐릭터를 켜면 캐릭터 칸마다 캐릭터 하나(두 장까지 — kludge 노드의 `_DUO_MAX`와 같습니다. 가지가 두 사람으로 학습됐습니다. 셋째 장은 '그림체'로 넣고, 캐릭터 칸이 셋이면 두 캐릭터 없이 읽습니다), '캐릭터 + 그림체'는 `duo` 모드, '캐릭터'는 `char_duo`(`char` 모드 벡터 + duo 가지, 블록은 전부 읽음)가 됩니다. 타깃 쪽 가지는 참조를 읽는 호출에만 걸리므로 WebNN `_srTd` · `_srTbd`는 `lora_scale3`을 입력으로 받습니다. 체크박스는 어댑터 json에 duo 모드가 있을 때만 보이고, 그래프가 없는 모델은 참조 없이 생성합니다.
- `export/snapref/retrofit_branches.py`는 이미 배포한 그래프에 가지 변형을 전부 붙입니다(그래프 파일과 곁파일만 — 체크포인트 · 샤드 없이). 순서는 `build_snapref.py`와 같고(가지 → `fp16_zones` / `webnn_q8 --like` / `spectrum_split`), animav10 Turbo에서 새로 빌드한 것과 같은 결과입니다.
- 어댑터 바꾸기: 그래프는 어댑터 값을 품지 않습니다(전용 가중치는 전부 외부 데이터 `<어댑터>.{ref,tgt,<가지>}.bin`). 어댑터 json의 `layout`(가중치 파일마다 모듈 · rank · 오프셋 · 모양)이 그래프의 `.snapref_manifest.json`과 같으면, 페이지는 그래프가 부르는 이름과 상관없이 지금 어댑터의 같은 종류 파일을 물려 주므로 v2a로 만든 그래프가 v3로 그대로 돕니다(`web/js/snapref-state.js` `snaprefBins`, 다르면 그 모델은 참조 없이 생성). `paths.snapref_adapter`를 새 어댑터 이름으로 바꿉니다.
- 참조를 읽는 비용(스텝 시간 · GPU 메모리)은 참조 토큰 수에 비례합니다 — 표준 커널은 스텝의 절반이 self-attention이고 key가 그만큼 늘어납니다. 줄이는 설정 둘('참조 이미지' 묶음, 저장되는 설정 `snaprefTrimBg` · `snaprefMp`): **단색 배경 빼기**(기본 켬)는 레퍼런스 패스를 그림 전체로 돈 뒤 가장자리에서 이어진 단색 배경의 토큰을 K/V에서 뺍니다(시험한 캐릭터 설정화 두 장에서 토큰 −57% · −63%, 캐릭터와 구도는 그대로). **참조 크기** 0.5MP는 토큰을 절반으로 줄입니다(원본 노드의 `ref_megapixels`). WebNN은 참조 토큰 수가 8의 배수가 아니면 느린 경로를 타므로(1980개가 4056개보다 느렸습니다) 8의 배수로 맞춥니다.
- '캐릭터' 모드의 참조는 블록 14~20에서만 읽습니다(`web/js/snapref-state.js`의 `READ_BLOCKS`). 캐릭터(생김새·옷)는 그 일곱 블록이 나르고, 읽는 시간은 블록 수에 비례합니다(Turbo 1024²에서 참조가 붙이는 시간: 표준 '빠르게' 약 5초 → 1초, WebNN 2.0초 → 0.6초). 그림체는 더 넓은 블록에 퍼져 있어 '캐릭터 + 그림체'·'그림체'는 줄이지 않습니다(줄이면 그림체가 약해집니다). 표준 커널은 읽지 않는 블록에 참조 길이 0을 주고, 레퍼런스 패스에서도 그 블록의 K/V만 받아 둡니다(RAM·GPU 4분의 1). 두 장의 모드가 달라도 블록마다 읽는 참조만 이어 붙입니다. WebNN은 참조 토큰 수가 모든 블록 공용이라 길이 0을 줄 수 없어, 그 밖의 블록의 이어 붙이기를 걷어낸 타깃용 변형(`_srT_b14-20`·`_srTb_b14-20`과 그 `_sp`, `subset_ref_blocks.py` — 체크포인트 없이 기존 그래프를 고칩니다)을 씁니다. 참조가 전부 '캐릭터' 모드이고 그 변형이 있는 장에서만 쓰고, 아니면 종전대로 전부 읽습니다. WebNN의 GPU 메모리는 올려 두는 K/V만큼만 줄어듭니다(참조 한 장 약 0.7GB). 다만 nvidia-smi로 본 값은 참조 토큰 수·해상도·가중치 조합에 따라 변형 쪽이 오히려 1.35GB 크게 잡히기도 합니다(DirectML이 잡아 두는 풀의 크기 — 작은 VRAM 카드에서의 실제 한계는 확인하지 못했습니다). 범위는 `READ_BLOCKS` 한 곳에서 바꿉니다 — 페이지가 파일 이름의 범위로 변형을 찾고, `build_snapref.py`가 같은 상수를 읽어 그 이름으로 그래프를 만듭니다(이미 만든 그래프는 `subset_ref_blocks.py --blocks`로 다시 만들고 매핑표의 `--add-snapref`도 다시 돌립니다).
- WebNN은 형상이 고정이라 참조 길이 0을 받지 못합니다. 그래서 타깃용 그래프는 참조를 쓰는 장에서만 올리고(참조 토큰 수 고정), 참조 유무가 바뀌면 세션을 다시 만듭니다. 무조건 호출은 `_srTb`가 q·k 내적에 덧붙인 16칸으로 참조 key를 가립니다(GPU 메모리 약 2.4GB 추가). 세션끼리 가중치를 나누지 않으므로 레퍼런스 패스 동안 생성용 세션을 내립니다.
- 자세한 것은 [export/snapref/README.md](export/snapref/README.md).

### 구도 제어 — LLLite (선택)

```bash
python export/lllite/export_lllite.py --comfyui <ComfyUI> --out out/lllite any=<any-test-like-v2.safetensors> pose=<3dpose.safetensors> inpaint=<anima-lllite-inpainting-v2.safetensors>
python export/lllite/export_depth.py --aux <comfyui_controlnet_aux> --ckpt <depth_anything_v2_vits.pth> --out out/lllite
python export/lllite/export_rigs.py --kludge <comfyui-kludge> --mhr <models/mhr> --out out/lllite
```

- **DiT 그래프는 새로 만들지 않습니다.** 페이지가 받은 DiT 그래프에 세션을 만들기 직전에 LLLite 모듈을 끼우고(`web/js/onnx-lllite.js`, `web/js/graph-parts.js`의 `withLllite`) `<모델>.mod.bin`을 외부 데이터로 줍니다. 표준 커널 둘, LoRA 슬롯, SnapRef 타깃용, WebNN(늘어난 차원 `lllite_n`을 해상도와 함께 고정), 사용자 설정 모델이 모두 같은 코드입니다. 구조를 알아보지 못하는 그래프(예: 40블록 모델)는 로그에 안내를 남기고 제어 없이 올립니다.
- 칸마다 입력 `lllite_<칸>_cond`·`lllite_<칸>_s`가 늘어납니다. 세기 0이면 원래 그래프와 출력이 같아서 끌 때는 다시 올리지 않습니다. 적용은 스텝 번호로 끊습니다(`web/js/lllite-state.js`의 `stepRange`: 비율 × 스텝 수를 반올림, 앞에서 그만큼). ComfyUI의 `end_percent`는 σ로 비교하고 끝을 포함하므로 같은 비율이면 한 스텝 더 걸립니다. 칸을 둘 이상 켜면 모두 원래 값을 읽고 결과만 더합니다 — ComfyUI처럼 이어 붙이면 같은 모듈 둘이 신호를 증폭해 fp16을 넘습니다.
- 조건 그림은 그림·크기마다 한 번 `<모델>.enc.onnx`를 지납니다. 깊이 추정은 GPU를 쓰므로 모델 로드·생성과 겹치지 않게 합니다(`web/js/lllite-state.js`의 `runGpuWork`).
- **인페인트**도 같은 방법입니다(`web/js/inpaint.js`). `inpaint=<anima-lllite-inpainting-v2.safetensors>`로 바꾼 전용 모델을 칸 `inpaint`로 끼우고, 이 모델만 MLP 첫 층에도 더합니다. 조건은 다시 그릴 곳을 지운 RGB와 마스크의 4채널입니다. 디노이즈와 마스크는 ComfyUI의 KSampler(denoise) + SetLatentNoiseMask와 같은 식이고, 디코드 뒤 칠하지 않은 곳은 원본 화소로 덮습니다. 그림의 잠재는 SnapRef용 VAE 인코더(`paths.snapref.encoder`)로 만듭니다. 편집 화면은 `inpaint-editor.js`이고, 생성을 누를 때 `inpaint-link.js`가 그림과 마스크를 엔진에 넘깁니다. 전체를 다시 그리는 스케치에는 전용 모델을 쓰지 않습니다. 화면 조작 시험은 `tools/lllite/inpaint-ui-test.js`입니다.
- **물건 선택**(인페인트 편집 화면)은 SAM 2.1 base+입니다(`web/js/sam2.js`). 인코더는 그림마다 한 번, 디코더는 클릭마다 한 번 돕니다. 고급 옵션에서 도는 곳을 고릅니다. 기본인 CPU는 숨은 프레임 `web/finder/` 안의 워커에서 돌아 생성 중에도 찾습니다(`finder-cpu.js`). GPU는 엔진 안에서 돌고 생성·로드가 시작되면 인코더를 내립니다(`object-finder.js`). CPU 여러 개를 쓰려면 서버가 `/finder/`에 `Document-Isolation-Policy` 헤더를 붙여야 합니다(`deploy/nginx.conf`). 없어도 동작하지만 그림을 읽는 데 약 5배 걸립니다. 모델 목록에 `paths.objects`를 적으면 도구가 나옵니다. 파일은 [export/sam/README.md](export/sam/README.md)대로 만듭니다.
- 모델 목록에 `paths.lllite`를 적으면 페이지에 묶음이 나옵니다.
- 검사: `tools/lllite/`(끼운 그래프 ↔ ComfyUI, 포즈 렌더러 ↔ 파이썬 원본, 별도 Chrome에서 생성). 자세한 것은 [export/lllite/README.md](export/lllite/README.md).

### 토크나이저

```bash
python export/prepare_tokenizers.py --out tokenizers
```

Qwen3와 T5 토크나이저를 transformers.js용 `tokenizer.json`으로 저장합니다. 페이지는 `tokenizers/`를 먼저 찾고 없으면 Hugging Face Hub로 폴백합니다.

### 브라우저에서 변환 (ComfyUI 없이)

`web/convert/`는 Anima 2B(28블록) 구조의 `.safetensors` 체크포인트를 브라우저 안에서 페이지용 DiT(그래프 4개 + 400MB 샤드 6개 + manifest)로 바꾸는 독립 페이지입니다. 결과는 고른 폴더에 `<이름>_base/`(Turbo LoRA를 함께 넣으면 `<이름>_turbo/`도)로 저장되고, 생성 페이지의 '사용자 설정'에서 그 폴더를 골라 씁니다. 폴더 저장 API가 없는 브라우저는 파일별 다운로드 링크를 줍니다.

- 그래프 구조는 모든 Anima 2B 체크포인트가 같으므로, 위 파이프라인으로 만든 그래프 8개를 **템플릿**으로 두고 가중치 바이트만 다시 만듭니다(bf16 → fp32 → int8 블록 양자화를 ORT 양자화기와 같은 방식으로, Turbo는 ComfyUI와 같은 fp16 경로로 LoRA 병합). 같은 체크포인트면 파이프라인 산출물과 **바이트 단위로 같습니다**(베이스와 파인튠 두 종으로 확인).
- 템플릿: `out/dit/` 아래 베이스·Turbo 그래프 8개(`<stem>_q8a4fn{s,Ls}{,_f16}.onnx` — 옮긴 그래프면 별칭 `…_k.onnx`·`…_k_f16.onnx`, 매핑표가 실제 파일 이름을 적어 둡니다)와 `<stem>_q8a4fnLs.onnx.lora_manifest.json` 2개. 페이지 기준 `../out/dit/`에서 찾고, `?templates=<URL>`로 바꿀 수 있습니다. 샤드·TE·VAE는 필요 없습니다.
- 매핑표 `web/convert/anima2b.map.json`은 `export/make_convert_map.py`가 빌드 폴더와 원본 체크포인트로 만듭니다(`--prefix` = 빌드 접두사, 변환 결과 파일 이름도 이것을 따름. 템플릿을 해시로 확인하므로 그래프를 다시 빌드하면 함께 다시 만드세요).
- **WebNN용 파일(선택)**: 변환 페이지의 'WebNN fp16 파일도 만들기'와 'WebNN int8 (ConvRot) 파일도 만들기'는 각각 그래프 10개(일반·슬롯 × NegPip 유무, 각각의 `_sp`, fp16 Spectrum 머리 2종)와 그 샤드, 머리의 `.data`를 같은 폴더에 더 씁니다(변형당 약 3.7GB / 2.1GB). 매핑표는 `web/convert/anima2b.wnn.map.json`·`anima2b.wnnr.map.json`(`make_convert_map.py --webnn` / `--webnn-int8`으로 WebNN 빌드 폴더에서 생성), 템플릿은 `out/dit/`의 그 그래프들(`<stem>_q8a4fn{s,Ls}_{wnnd,wnndr}{,n}{,_sp}.onnx`, `<stem>_q8a4fns_wnnd_head{,k}.onnx`)과 `<stem>_q8a4fnLs_{wnnd,wnndr}{,n}.onnx.lora_manifest.json`입니다. int8 가중치는 브라우저에서 회전·양자화합니다(`convert-core.js` `quant8rot`). 둘 다 `build_webnn.bat` 산출물과 바이트 단위로 같습니다. 생성 페이지는 '사용자 설정' 모델에서도 고급 옵션 'WebNN (실험)'을 고르면 이 파일들로 로드합니다(LoRA·NegPip·Spectrum 포함).
- **참조 이미지(SnapRef)용 그래프(선택)**: '참조 이미지(SnapRef)용 그래프도 만들기'(기본 켬)는 위 '참조 이미지 — SnapRef' 절의 그래프를 같은 폴더에 더합니다 — 표준 커널 8개(`_srT`·`_srT_f16`·`_srR`·`_srRs` × 일반·슬롯, 변형당 약 40MB)와, WebNN 파일을 함께 만들면 종류(fp16·int8)마다 40개(`_srT`·`_srTb`·`_srR`·`_srRs`·타깃용의 `_sp`·`_b14-20` × 일반·슬롯 × NegPip 유무, 약 270MB). 같은 가중치 샤드를 쓰는 그래프라 가중치는 더 만들지 않고, 템플릿을 받아 그래프 안 인라인 텐서만 다시 씁니다(곁파일 `.manifest.json`·`.lora_manifest.json`·`.snapref_manifest.json`은 템플릿 것을 그대로 복사). 매핑표에는 `"snapref"` 절로 들어 있습니다 — 이미 만든 매핑표에 `make_convert_map.py --add-snapref`(+ `--webnn` / `--webnn-int8`)로 더하고, 그래프와 체크포인트만 있으면 됩니다(샤드를 읽지 않습니다). 이때 참조 이미지용 그래프가 인라인한 텐서의 (체크포인트 키, 형식) 집합이 바탕 그래프와 같은지 확인합니다. 없어도 되는 그래프(`_srRs` — 그림체 모드, `_b14-20` — 캐릭터 모드의 빠른 WebNN 그래프)는 템플릿 폴더에 없으면 건너뛰고, 생성 페이지도 그 기능만 빼고 동작합니다. 필수 템플릿(`_srT` 등)이 서버에 없으면 변환 페이지가 이 체크박스를 끕니다. 어댑터 가중치(`snapref-assets/`)와 VAE 인코더는 모델과 무관한 서버 자산이라 변환하지 않습니다 — 생성 페이지가 서버에서 받습니다. 생성 페이지는 '사용자 설정' 모델에서도 폴더에 이 그래프가 있으면 서버 모델과 같은 규칙으로 참조 이미지를 씁니다(표준 커널 `customSource`, WebNN `webnnSnaprefFiles`).
- **Turbo LoRA**: 'Turbo 변형도 만들기'를 켜면 기본은 '공식 Turbo LoRA 받아 쓰기'입니다. 사용자의 브라우저가 Hugging Face(`circlestone-labs/Anima-Official-LoRAs`의 `anima-turbo-lora-v0.2.safetensors`, 142MB)에서 직접 받아 SHA-256을 확인하고 브라우저 저장소(OPFS `anima-turbo-lora/`)에 보관합니다 — 다음 변환부터는 다시 받지 않고, 생성 페이지 고급 옵션의 '캐시 비우기'가 함께 지웁니다. 이 사이트는 그 파일을 두거나 재배포하지 않습니다. 주소(저장소 커밋으로 고정) · 크기 · 해시는 `web/js/convert-run.js`의 `TURBO_LORA` 한 곳에 있고, 관리자의 Turbo 빌드가 쓰는 파일과 같아야 변환 결과가 파이프라인 산출물과 같은 바이트입니다(새 Turbo LoRA로 바꾸면 넷을 함께 바꿉니다). 받지 못하거나 해시가 다르면 실패하고, 'LoRA 파일 직접 고르기'로 파일을 넣을 수 있습니다. 변환 페이지를 다른 서브도메인에 두면 저장소가 출처마다 따로라 그쪽에서 받은 파일은 생성 페이지의 '캐시 비우기'로 지워지지 않습니다.
- 어댑터(`llm_adapter`)는 변환하지 않습니다. 페이지는 모든 모델에 공용 어댑터를 씁니다.
- **같은 일을 하는 코드는 한 곳에 둡니다.** safetensors 읽기·fp16 ↔ fp32·LoRA 키 분류는 `web/js/safetensors.js` 하나를 변환기(`convert-core.js`)와 생성 페이지(`ort.js`·`workers/lora-worker.js`)가 같이 씁니다. 변환 결과 폴더에 무엇을 어떤 순서로 쓰는지(템플릿 확인 → 샤드 → 그래프 패치 → 샤드 목록·곁파일)는 `convert-core.js`의 `convertMap`·`outputFiles`가 정하고, 변환 페이지의 Worker(`workers/convert-worker.js`)와 Node 도구(`tools/convert-folder.mjs`)는 파일을 다루는 쪽(`io`)만 붙입니다. Worker를 띄우는 쪽(매핑표 주소 · Worker에 보내는 메시지 · 결과 폴더 이름 · 취소)은 `web/js/convert-run.js` 하나를 변환 페이지(`convert/convert-page.js`)와 생성 페이지 '사용자 설정'의 '체크포인트 변환해 넣기'(`js/custom-convert.js`)가 같이 씁니다. '캐릭터' 모드의 블록 범위는 `web/js/snapref-state.js`의 `READ_BLOCKS` 한 곳에서 정합니다(`build_snapref.py`가 그 파일에서 읽고, 매핑표 도구는 빌드 폴더에 있는 `_b<범위>` 그래프를 찾아 싣습니다).
- **생성 페이지 안에서 변환**: '사용자 설정'에서 폴더를 폴더 열기 API(`showDirectoryPicker`)로 열면 '체크포인트 변환해 넣기' 버튼이 보이고, 그 폴더 안에 변환 페이지와 같은 `<이름>_base/` · `<이름>_turbo/`를 만든 뒤 폴더를 다시 훑어 새 모델을 고릅니다. 폴더는 읽기 권한으로 열려 있어 변환을 누를 때 쓰기 권한을 청합니다(브라우저가 한 번 묻습니다). 이미 있는 이름은 덮어쓰지 않고, 취소하면 만들던 폴더를 지웁니다. 템플릿은 생성 페이지 기준 `out/dit/`에서 받습니다(변환 페이지와 같은 파일).
- 다른 서브도메인에 따로 둘 수 있습니다: `convert/` + `js/convert-run.js` + `js/convert-core.js` + `js/safetensors.js` + `js/theme.js` + `js/locale.js` + `js/i18n.js` + `js/i18n-page.js` + `js/locales/{ko,en,en.convert}.js` + `workers/convert-*.js` + `css/tokens.css` + `css/app.css` + 템플릿. 생성 페이지의 링크 주소는 모델 목록의 `convert_url`로 정합니다.

### 페이지에 모델 등록

모델 목록은 `export/model-list.yml`에 두고 `gen_models.py`가 `web/js/config.js`에 주입합니다. 배포마다 다른 것은 이 파일 하나이고, `index.html`에는 배포별 내용이 없습니다. 레포의 `config.js`는 이 기본 목록(Anima만)으로 만든 것입니다.

자기 배포 목록은 따로 두고(git 제외) 결과도 따로 쓰면 레포의 `config.js`를 건드리지 않습니다. 배포할 때 그 파일을 `js/config.js`로 올리고, 로컬에서는 `devserver.mjs --config`로 바꿔 끼웁니다.

```bash
python export/gen_models.py export/model-list.yml web/js/config.js                         # 레포 기본 구성
python export/gen_models.py <내 목록>.yml web/js/config.js --out <내 config>.js    # 배포용 구성을 다른 파일에
```

```yaml
models:
  - key: myft                 # = build_dit.bat prefix → out/dit/myft_dit_{dyn32|turbo32}_q8a4f{ns,Ls}.onnx
    label: My Model
    variants: [base, turbo]
    source: https://...       # 선택: 하단 출처 링크
    prompt:                   # 선택: 이 모델의 권장 프롬프트 (빠진 쪽은 prompt_defaults)
      positive: "masterpiece, best quality, score_7, safe"
      negative: "worst quality, low quality, nsfw"
    overrides:                # 선택: variant별 steps·cfg·sampler나 그래프 경로(dit/ditLora)
      turbo: { steps: 6 }
```

`prompt:`는 `overrides.<variant>` 아래에도 둘 수 있습니다. 모델을 바꾸면 프롬프트 칸이 이전 모델의 권장 프롬프트로 시작할 때만 그 부분을 새 모델 것으로 갈아 끼웁니다(뒤에 쓴 내용은 그대로, 앞부분을 고쳤으면 그대로 둠). 최상위 `prompt_defaults:`는 사이트 전체 기본값입니다. 최상위 `defaults:`는 변형별 스텝·CFG·샘플러 기본값(사용자 설정 모델에도 적용), `selected:`는 처음 선택될 모델, `convert_url:`은 변환 페이지 주소(비우면 `convert/`)입니다. `tag_helper_url:`을 적으면 긍정 프롬프트 옆에 그 주소로 가는 '태그 도우미' 배지가 보이고(비우면 숨김), `sources_title:`은 하단 출처 링크 묶음의 제목입니다(기본 "파인튜닝 모델 출처"). `label`·`label_suffix`·`sources_title`에는 모든 언어에 쓸 글 하나 또는 언어별 `{ ko: "…", en: "…" }`를 적습니다. `wakaaka_url:`은 프롬프트의 `${와일드카드}`를 받아 올 와카아카 서버 주소입니다(비우면 `{a|b}`만 쓸 수 있음). 브라우저가 직접 부르므로 그 서버가 `/api/w/{id}/bundle`, `/api/w/{id}/meta`, `/api/users/{username}/wildcards`에 CORS 헤더(`Access-Control-Allow-Origin`)를 붙여야 합니다.

## 화면 언어

화면은 한국어와 영어로 나옵니다. `js/locale.js`가 화면을 그리기 전에 언어를 정해(`?lang=` → 저장한 선택 → 브라우저 언어 → 영어) `<html lang>`에 적고, 언어를 바꾸면 페이지를 새로 엽니다.

- **스크립트의 문구**는 키로 부릅니다: `$t("queue.saved", { name })`. 언어마다 `js/locales/<언어>.js`에 한 줄에 하나씩 있고, 값이 들어갈 자리는 `{name}`입니다. 다른 언어에 없는 키는 한국어로 나옵니다. 영어 복수형은 `{ by: "n", one: "…", other: "…" }`로 적습니다.
- **HTML의 문구**는 한국어를 그대로 두고 옆에 키를 적습니다: `data-i18n`(그 요소의 글), `data-i18n-html`(링크·굵은 글씨가 섞인 문단), `data-i18n-title`·`-aria-label`·`-placeholder`·`-alt`. 다른 언어의 글은 `js/locales/<언어>.{page,convert,guide}.js`에 있고, 다 바꿀 때까지 본문을 가려 둡니다.
- **CSS**는 언어를 따르지 못하므로 `content`에 문장을 적지 않고 속성을 그립니다(`attr(data-label)`).
- **Worker**는 주소로 언어를 받습니다. `workerUrl("x.js")`로 만듭니다.
- 화면에 나온 글로 분기하지 않습니다. 상태 값을 비교합니다.
- 고친 뒤 `node tools/i18n-check.mjs`를 돌립니다: 없는 키·안 쓰는 키·다른 자리표·키로 옮기지 않은 한국어를 찾습니다.
- 언어 추가: `js/locale.js`의 목록과 `js/i18n.js`의 표에 넣고 언어 파일 네 개를 만듭니다. 언어 버튼은 두 언어를 오가는 방식이라 셋째부터는 메뉴가 필요합니다.
- 태그 자동완성은 언어마다 데이터 파일이 다릅니다(`js/autocomplete.js`의 `AC_CSV_URL`). 언어를 추가하면 그 파일과 IndexedDB 키(`AC_DB_KEY`)도 더합니다. 영어 화면에서는 한글로 태그를 찾을 수 없습니다.
- 옮기지 않은 것: WebNN 안내의 스크린샷, 브라우저가 그리는 파일 선택 버튼.

## 배포

```
index.html  css/  js/  workers/  convert/  webnn-guide/   ← web/ 그대로 (js/config.js가 배포 구성)
tokenizers/{qwen3,t5}/
out/
├── dit/           그래프별 .onnx + _f16, 샤드 .N.bin + .manifest.json, 슬롯 그래프는 .lora_manifest.json (.lora.bin은 페이지가 만듦)
│                  (선택) WebNN: 그래프별 _wnnd{,n}.onnx(fp16)·_wnndr{,n}.onnx(int8 ConvRot, 자기 샤드) + 각 _sp.onnx(n = NegPip 입력), 샤드 .N.bin + .manifest.json(+ 슬롯은 .lora_manifest.json), 변형별 _wnnd_head.onnx + .data, _wnnd_headk.onnx. 이전 빌드는 정적 _wnn1024*
├── adapter/       anima_llm_adapter.onnx (+ .data)
├── text_encoder/  qwen3_06b_s.onnx + 샤드 + manifest
├── vae/           qwen_image_vae_decoder_dyn32_2dc.onnx + _head/_tail/_head_a/_attn/_head_b (+ .data), (선택) WebNN: _2dc_head_wnn16.onnx + _2dc_tail_wnn16.onnx, _2dc_wnn16.onnx
│                  (선택) SnapRef: qwen_image_vae_encoder_dyn32_2d_front.onnx + _back.onnx + .onnx.data
├── snapref-assets/ (선택) SnapRef: <어댑터 이름>.tgt.bin + .ref.bin + .json — out/dit/에는 그래프별 _srT·_srR 등과 .snapref_manifest.json
├── lllite/        (선택) 구도 제어 · 인페인트: {any,pose,inpaint}.{enc.onnx,json,mod.bin}, depth_anything_v2_small.*, mhr_bodies.*, mhr.LICENSE.txt, mhr.NOTICE.txt
├── sam/           (선택) 물건 선택: sam2.enc.onnx(GPU), sam2.enc.cpu.onnx(CPU), sam2.dec.onnx, LICENSE.txt, NOTICE.txt
└── danbooru_tags_{kr,en}_20261225.csv, danbooru_tags_kr.LICENSE.txt  (선택) 태그 자동완성 데이터(한국어 · 영어 화면)와 그 라이선스
```

- `deploy/`에 바로 쓸 수 있는 nginx 설정이 있습니다(`docker compose up -d`). 가중치·그래프는 1년 `immutable`, 페이지와 `js/`·`css/`·`workers/`는 `no-cache`입니다.
- 그래서 **모델 파일을 같은 이름으로 덮어쓰면 기존 사용자에게 반영되지 않습니다.** 새 이름으로 올리고 `config.js`만 바꾸세요. 페이지는 config가 더 참조하지 않는 옛 캐시를 사용자 브라우저에서 정리합니다.
- HTTPS가 필요합니다(WebGPU·OPFS는 secure context 전용, `localhost`만 예외).
- Cloudflare 뒤에 둘 때는 `.bin/.onnx/.data/.json`을 캐시하는 Cache Rule을 추가하세요(기본적으로 캐시되지 않음). 무료 플랜 파일당 한도 때문에 샤드는 500MB 이하로 둡니다.
- 양자화 전 원본 모델은 웹 루트에 두지 마세요.

## 개발·검증 도구

- `node tools/devserver.mjs --port 5173 --upstream <가중치 서버> --local-out out-local` — `web/`을 서빙하고 `/out/`은 가중치 서버로 프록시합니다(GET만, `--upstream` 대신 환경변수 `ANIMA_UPSTREAM`도 됨). `--local-out`에 같은 경로 파일이 있으면 그것을 줍니다(배포 전 그래프 검증용, HTTP Range 지원). `--config <파일>`을 주면 `/js/config.js` 요청에 그 파일을 줍니다(자기 배포 구성으로 띄울 때). 레포 루트에 `tokenizers/`가 있으면 토크나이저도 로컬 것을 줍니다.
- `tools/harness.mjs` — 골든 하네스. 9개 생성 케이스 + 자동완성 8개 질의의 픽셀 SHA-256을 `tools/golden.json`과 비교합니다. 수치가 바뀌는 변경은 기준 이미지 대비 PSNR로 봅니다. 기준은 환경마다 달라 레포에 없습니다: 페이지 콘솔에서 하네스를 불러(`const h = await import("/__tools/harness.mjs")`) `h.full()`을 돌리고, 끝나면 `await h.saveGolden()`이 개발 서버를 통해 `tools/golden.json`을 씁니다. 이후로는 `await h.compareToGolden()`으로 비교합니다. 해시와 한 장 전체 시간은 기본 경로에서도 되지만, 단계별 시간(`dit` · `vae` 등)과 `h.bench()`는 `?worker=0`이 필요합니다(그 밖에는 ORT가 엔진 워커 안에 있습니다).
- `node tools/build-wakaaka-core.mjs --wakaaka <와카아카 저장소> --node <comfyui-wakaaka 저장소>` — 프롬프트 와일드카드 엔진(`web/js/vendor/`)을 다시 만듭니다. 와카아카의 전개 규칙이 바뀌었을 때만 돌립니다. 공통 테스트 세트와 하나라도 다르면 쓰지 않습니다. 페이지 쪽 규칙은 `web/js/wildcard.js`(노드의 `text.py`와 같음)에 있습니다. 문법도 주석도 없는 프롬프트는 엔진을 거치지 않습니다(거치면 끝 쉼표 등이 정리되어 같은 시드의 그림이 달라짐).
- `node tools/check.mjs` — 모델과 GPU 없이 도는 검사를 한 번에: JS 문법, 가리키는 파일(import · 워커 · HTML)이 있는지, 엔진 모듈이 화면을 직접 만지거나 화면 모듈이 엔진을 메인 스레드로 끌어오지 않는지, 아래의 `i18n-check`와 `spectrum-check`. 배포 전에 돌립니다. 그림이 맞는지는 보지 않습니다.
- `node tools/i18n-check.mjs` — 화면 문구 검사([화면 언어](#화면-언어)). 생성 시험 도구는 한국어 로그를 읽으므로 `?lang=ko`로 연 페이지에서 돌립니다.
- `tools/ui-snapshot.mjs` — 화면 스냅샷. 스타일·마크업을 정리한 전후로 화면이 같은지 봅니다: 요소마다 계산 스타일 전부와 위치를 저장해 두고(`u.save("before")`), 고친 뒤 `u.diff("before")`로 바뀐 요소와 속성을 받습니다. `u.fixtures()`가 평소 비어 있는 요소(큐·썸네일·자동완성·대화상자)를 채워 그 규칙들도 비교에 들어가게 합니다. 화면 폭마다(넓은 화면, 900px 이하) 따로 잽니다. `css/app.css`는 변환 페이지도 쓰므로 그쪽도 함께 봅니다.
- `tools/convert-tags-kr.py` — 한글 Danbooru 태그 CSV([mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr))를 자동완성 형식(`out/danbooru_tags_kr_<날짜>.csv`)으로 바꿉니다. 표준 라이브러리만 씁니다: `uv run tools/convert-tags-kr.py <원본.csv> <출력.csv>`.
- `tools/convert-tags-en.py` — 그 데이터셋의 설명을 영어로 번역한 CSV를 영어 화면용(`out/danbooru_tags_en_<날짜>.csv`)으로 바꿉니다. 태그 표기를 한국어 파일과 같게 맞추고(밑줄 → 공백, 소괄호 앞 역슬래시) 설명 앞에 분류 이름을 붙입니다: `uv run tools/convert-tags-en.py <번역.csv> <출력.csv>`.
- `tools/profile.mjs` — 세션 프로파일링으로 커널별 GPU 시간(페이지를 `?worker=0`으로 엽니다).
- `tools/graph/` — 그래프 분석·실험 스크립트(`info.py`, 실험용 `batch2.py`·`fuse_matmulnbits.py`·`split_context.py` 등, 각 파일 머리에 결과 기록). 페이지용 후처리(`xattn_compact.py`, `fp16_zones.py`)를 포함한 빌드 단계는 `export/`에 있습니다.
- `tools/webnn/` — WebNN 경로 측정 도구(벤치 페이지, WebNN 플래그를 켠 Chrome 실행기)와, 페이지 안 WebNN 안내의 사진(`web/webnn-guide/img/`)을 다시 찍는 `webnn-guide-shots.mjs`.
- `node tools/spectrum-check.mjs` — Spectrum의 스케줄·예측식(`web/js/spectrum.js`)을 원 구현의 기준값(`tools/spectrum-ref-30steps.json`)과 대조합니다. 모델 없이 돕니다.
- 브라우저 변환기 검증: `tools/convert-check.mjs`(변환 코어를 Node로 돌려 빌드 산출물과 바이트 대조. WebNN은 `--map web/convert/anima2b.wnn.map.json`, 참조 이미지용 그래프까지는 `--snapref`), `tools/convert-folder.mjs`(변환 페이지와 같은 함수로 같은 결과 폴더를 디스크에 — `--webnn`·`--webnn-int8`·`--snapref`가 변환 페이지의 체크박스에 대응), `tools/convert-compare.py`(그 폴더와 다른 이름으로 빌드한 파이프라인 산출물을 이름만 맞춰 바이트 대조).

## 추론 계약 (다른 환경으로 옮길 때)

- Flow 모델, `ModelSamplingDiscreteFlow`, **shift 3.0**, **multiplier 1.0** — DiT의 timestep 입력은 σ 그 자체(0~1)입니다. σ×1000을 넣으면 잡음만 나옵니다.
- `denoised = x − σ·v`(CONST). CFG는 v 공간과 denoised 공간에서 같습니다.
- `simple`: t = j/1000의 `σ(t) = 3t/(1+2t)` 테이블 1000개에서 위부터 균등 추출 후 0 추가. `normal`: σ_max~σ_min을 선형 분할한 뒤 shift를 한 번 더 적용(ComfyUI 그대로).
- er_sde(CONST): λ = σ/(1−σ), α = 1−σ, σ₀ = 1이면 shift(1−10⁻⁴)로 옮김.
- `beta`(α = β = 0.6): 같은 1000칸 테이블에서 rint(BetaPPF(1 − i/steps)·999)번째를 고르고 바로 앞과 같은 칸은 건너뛴 뒤 0 추가 — 139스텝부터는 요청보다 짧아집니다(ComfyUI도 같음).
- euler_ancestral: CONST 모델이면 ComfyUI는 `sample_euler_ancestral_RF`를 씁니다 — σ↓ = σ_{i+1}·(1 + (σ_{i+1}/σ_i − 1)·eta)까지 Euler 한 걸음, 그다음 x·(1−σ_{i+1})/(1−σ↓)에 잡음 × √(σ_{i+1}² − σ↓²(1−σ_{i+1})²/(1−σ↓)²)을 더함. 스텝 잡음은 시드 RNG라(ComfyUI는 그래픽카드에서 뽑음) ComfyUI와 같은 것은 초기 잡음까지입니다.
- 텍스트 경로는 이중 토큰화(Qwen3 → hidden, T5 → 어댑터 쿼리), 어댑터 출력 × T5 토큰 가중치 후 512로 0 패딩.
- 초기 latent는 `randn`(σ₀ = 1) — 그 시드의 ComfyUI CPU `torch.randn`과 같은 값(`torch-randn.js`), Wan21 latent(16채널, 공간 /8). 픽셀은 16의 배수.

## 함정 (다시 구현하기 전에)

1. **`--fp32-act`는 속도 선택입니다.** fp16 활성도 NaN 없이 돌지만, 모델 내부 autocast가 fp16↔fp32 Cast를 763개 박아 1~2초 느려집니다. VAE는 반드시 fp32로 export하세요(fp16이면 오버플로·검은 이미지로 알려져 있고, ORT 1.26에서는 fp16 conv가 오히려 느립니다).
2. **ORT Web은 fp16 텐서를 `Float16Array`(실제 값)로 돌려줄 수 있습니다.** 비트 패턴(uint16)으로 가정하면 깨집니다(`js/ort.js`의 `toF32`).
3. **int4 RTN은 이 DiT를 망가뜨립니다.** 민감 층을 빼도 마찬가지입니다. int8 RTN(블록 32)은 1% 미만으로 사실상 무손실이고, 블록 64·128은 더 나쁩니다.
4. **DP4A(`accuracy_level=4`)는 활성도 int8로 양자화합니다.** 가중치 양자화와 별개의 오차이고, M=1인 타임스텝 임베딩 2개 층이 그 대부분을 만듭니다. 그 둘만 `accuracy_level=1`로 두면(`--fp32-t-embed`) 시간 비용 없이 오차가 1/3~1/5로 줄어듭니다. CPU EP는 이 경로를 타지 않으니 화질은 브라우저에서 확인하세요.
5. **dynamo exporter는 노드 이름을 익명화합니다**(`node_linear_3`, `val_46`). 층은 그래프 구조로 찾아야 합니다. 예: t_embedder는 "타임스텝에서만 닿는 선형층 중 K·N이 모두 1024 이상인 것"(adaLN은 전부 랭크 256 병목).
6. **ComfyUI 커스텀 op은 export 전에 순수 PyTorch로 바꿔야 합니다.** `comfy_kitchen`의 `rms_rope_split_half`(v0.43, q/k RMSNorm + RoPE)와 예전 `apply_rope_split_half`, 그리고 `F.rms_norm`(`aten._fused_rms_norm`에 ONNX lowering 없음) — `export/common.py`가 처리합니다.
7. **RoPE가 `max(H, W, T)`를 파이썬 int로 비교해 trace 때 값이 굳습니다.** 가로로 긴 해상도에서 Reshape가 깨지므로 축별 독립 `arange`로 바꿉니다(`common.py`).
8. **브라우저 단일 ArrayBuffer는 ~2GB가 한계**라 가중치를 샤딩합니다. ORT Web의 `externalData`는 파일 목록을 받습니다.
9. **onnxruntime-web의 WebGPU 빌드는 두 갈래입니다.** 기본(JSEP)에는 DP4A·FlashAttention 커널이 없고 JSPI 빌드에 있습니다.
10. **VAE `CausalConv3d`(rank 5)는 느린 naive 커널로 돕니다.** T=1이면 마지막 시간 탭의 2D conv와 같으므로 4D로 접어 Conv2d 경로를 태웁니다.
11. **VAE mid-block 어텐션의 점수 행렬이 고해상도 OOM의 원인**입니다(1280²에서 2.4GB). head_dim 384는 FlashAttention 커널의 workgroup 한계를 넘으므로, 쿼리 축으로 나눠(소프트맥스는 행 단위라 수치 동치) 점수 버퍼를 줄입니다.
12. **ORT WebGPU는 한 번의 `run()` 안에서 해제된 버퍼를 재사용하지 않습니다.** VAE 정점이 중간 텐서 합만큼 커지므로 head/tail로 나누고 tail을 띠로 돌립니다.
13. **GC는 VRAM 압박을 모릅니다.** 큰 GPU 버퍼를 감싼 작은 JS 객체라 수거가 늦습니다. 읽은 텐서는 바로 `dispose()`하세요(일부 빌드엔 없으니 가드).
14. **ORT WebGPU의 버퍼 캐시는 세션 하나를 `release()`해도 비워지지 않습니다.** 캐시는 GPU 컨텍스트에 붙어 있고, 그 컨텍스트를 쓰는 세션이 전부 해제돼야 사라집니다. DiT만 갈아 끼우면 상주 VRAM이 5 → 9.7GB로 늘고 정점이 16GB에 닿아 VAE가 2배 느려집니다. 캐시 모드(`storageBufferCacheMode`)는 ORT JS가 실행 장치를 붙인 *뒤에* 설정을 넣어 바꿀 수 없습니다.
15. **WebGPU의 `Split`은 출력마다 storage buffer를 씁니다.** 출력이 많으면(예: 85개) 셰이더 한도를 넘어 실패하므로 `Slice`로 나눕니다.
16. **ORT 버전을 올리면 빨라진다고 가정하지 마세요.** 1.30은 이 DiT에서 전체 생성이 5~6% 느렸습니다(fp16 커널은 1.30이 더 좋음). 새 페이지에서 전체 생성으로 재야 합니다.
17. **같은 체크포인트인지 확인하세요.** 같은 계열의 다른 체크포인트도 그래프 구조·크기가 똑같아 구분이 안 됩니다. 원본 PyTorch 출력과 직접 대조하거나, 체크포인트를 `tools/convert-folder.mjs`로 변환해 배포된 샤드와 바이트를 대조하세요(변환기 결과가 파이프라인과 바이트 단위로 같으므로, 샤드가 같으면 같은 체크포인트입니다).
18. **Chrome의 WebNN(DirectML)은 정적 shape만 받고, 받지 않는 형태가 있습니다.** 5D MatMul, `allowzero` Reshape, fp16 LayerNorm은 세션 생성이 실패하거나 끝나지 않습니다(`export/webnn/webnn_fix.py`가 고침). 그래서 WebNN 그래프는 해상도를 고정해 따로 만들고, 페이지는 세션 생성에 시간 제한을 두고 표준 경로로 폴백합니다.
19. **그래프 내부의 fp16 텐서를 그대로 출력으로 내면 결과가 달라질 수 있습니다.** ORT Web이 하던 Cast 쌍 정리가 막혀 계산 경로가 바뀝니다(DiT 출력이 0.08% 달라졌음). 중간 특징을 꺼낼 때는 fp32 쪽에서 새 `Cast`를 달아 내보내세요(`export/webnn/spectrum_split.py`).
20. **LoRA를 떠 있는 세션의 가중치에 합칩니다(`web/js/lora-bake.js`).** ORT에는 올라간 가중치를 바꾸는 함수가 없어, 세션을 만드는 동안 생긴 GPU 버퍼를 적어 두고 앞 64바이트를 샤드와 맞춰 층마다 제 버퍼를 찾아 씁니다. 하나라도 정확히 하나로 정해지지 않으면 LoRA 슬롯 방식으로 돌아갑니다. ORT 버전을 바꾸면 로그에 '가중치에 합침'이 나오는지 확인하세요. 다시 int8로 만들 때는 **확률적 반올림**이어야 합니다 — 보통 반올림은 한 눈금보다 작은 변화를 지워, Turbo LoRA의 효과가 29%만 남았습니다. 원본은 OPFS에서 다시 읽고, 세션을 내렸다 올리면(저VRAM·참조 이미지·인페인트) 다시 합칩니다. 합쳐 둔 목록은 세션에 적어 두고(`loras`), 그 세션에 딸린 일(레퍼런스 패스·다시 만들기)은 화면의 목록이 아니라 이것을 씁니다 — 화면에는 아직 반영하지 않은 변경이 있을 수 있습니다. `?lorabake=0`이면 늘 슬롯 방식이라 둘을 견줄 수 있습니다.

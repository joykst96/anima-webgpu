<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img src="docs/logo-light.svg" alt="Anima WebGPU" width="420">
</picture>

# Anima WebGPU — 브라우저에서 돌리는 애니메 이미지 생성

[English](README.md) | 한국어

[Anima](https://huggingface.co/circlestone-labs/Anima)(CircleStone Labs / Comfy Org, 2B DiT)를 브라우저 안에서 통째로 실행합니다.
서버 추론도 설치도 없습니다. 가중치를 처음 한 번 받으면 이후 모든 생성은 방문자의 GPU에서 WebGPU로 돌고, 프롬프트와 그림은 기기 밖으로 나가지 않습니다(와카아카 와일드카드를 쓸 때만, 그 와일드카드를 받아 오는 요청에 유저 아이디와 와일드카드 ID가 실립니다 — 펼치기는 브라우저 안에서 합니다).

이 레포에는 전체 과정이 들어 있습니다: ComfyUI/PyTorch → ONNX 변환, 양자화·그래프 후처리, 샤드 패키징, 웹 프론트엔드(빌드 도구 없는 ES 모듈), 정적 서버 설정, 검증 도구.

## 한눈에

RTX 5070 Ti(16GB) 기준. 첫 행이 기본 정밀도('빠르게')이고, SPEED·큰 해상도·EasyCache·LoRA 행은 '표준'으로 잰 값입니다:

| 작업 | 시간 |
|---|---|
| Turbo 1024² (8스텝, CFG 1) | **11.1~11.5초** |
| Turbo 1024², 연산 정밀도 '표준' | 약 12.5초 |
| Turbo 1024², SPEED | 6.7~6.9초 |
| Turbo 1280² / 1536² | 24.4초 / 약 45초 |
| 베이스 1024² (er_sde 30스텝, CFG 5), Spectrum(기본 켬) | **약 49초** ('표준' 약 54초) |
| 베이스 1024², Spectrum 끔 (DiT 60회) | 약 78초 ('표준' 약 88초) |
| 베이스 + EasyCache(Spectrum 끔) / cfgpp_ud10_ab 20스텝 | 60~66초 / 56~61초 |
| LoRA 장착 | 장당 +1.5초 (반영 7초) |
| (실험) WebNN, Turbo 1024² | 약 3.4초 |
| (실험) WebNN, 베이스 1024² 30스텝 / + Spectrum | 약 24초 / 약 15초 |

- WebGPU가 되는 브라우저가 필요합니다(Chrome 137 이상 권장).
- 화면은 한국어와 영어로 나옵니다. 브라우저 언어를 따르고, 위쪽 버튼으로 바꿉니다.
- 첫 방문 다운로드는 약 3.6GB입니다(WebNN fp16이면 약 5.2GB). 가중치 압축본을 함께 배포하면 약 0.5GB 줄어듭니다. 이후에는 브라우저 캐시(OPFS)에서 로드합니다.
- 1024² 생성 중 GPU 메모리 최대치는 표준 커널 약 6GB('표준' 정밀도 약 7GB), WebNN fp16 약 8.5~9GB · int8 약 7GB입니다. 픽셀 헤드 디코드(기본값) 기준이고, VAE로 디코드하면 표준 커널은 약 4GB, WebNN은 약 2GB 더 듭니다(다른 프로그램이 쓰는 약 0.8GB를 포함한 값).
- 샘플러·스케줄러·프롬프트 가중치는 ComfyUI와 같은 계산을 합니다. 같은 입력에서 DiT 1회 출력은 ComfyUI(PyTorch fp32) 원본과 베이스 0.8~1.7%, Turbo 1.6~3.0% 차이입니다([정확도](MAINTENANCE.ko.md#정확도-comfyui-대비)).

## 기능

**생성**
- 모델 고르기: 계열을 고르고 베이스(er_sde · 30스텝 · CFG 5)와 Turbo(Turbo LoRA 병합, euler · 8스텝 · CFG 1)를 전환합니다. 배포 구성에 파인튠을 더 넣을 수 있습니다. 이미 내려받은 모델로 바꾸면 바로 로드합니다(고급 옵션에서 끌 수 있음).
- 해상도: 16의 배수, 종횡비 프리셋. 한 그래프가 모든 해상도를 처리합니다(동적 H/W).
- 샘플러: `euler`, `euler_ancestral`(Euler a), `er_sde`, `cfgpp_ud10_ab`(베이스용, CFG 2 권장 — 20스텝이면 er_sde 30스텝보다 31~34% 빠름). 스케줄러: `simple`, `normal`, `beta`.
- 배치·큐: 한 번에 1~100장. `-1` 시드는 장마다 새로 뽑고, 지금 보이는 그림의 시드를 버튼 하나로 다시 넣을 수 있습니다. 시드는 ComfyUI KSampler와 같은 시작 잡음을 만들므로(CPU `torch.randn`과 비트까지 같음) ComfyUI의 시드를 넣으면 같은 구도가 나옵니다([정확도](MAINTENANCE.ko.md#정확도-comfyui-대비)). 대기 중인 작업은 개별 취소 가능. `Ctrl+Enter`로 생성하고, 생성 중에는 남은 시간이 보입니다.
- **SPEED**(옵션): 저해상도에서 시작해 중간에 DCT 스펙트럼 확장으로 풀 해상도로 키웁니다([Xiao et al.](https://arxiv.org/abs/2605.18736)). Turbo 1024²/1280²에서 약 45% 단축, 손 같은 세부가 약간 손실될 수 있습니다. 1024²·1280² 프리셋에서만.

**프롬프트**
- 가중치 문법은 ComfyUI 규칙 그대로: `(태그:1.2)`(숫자는 바깥 괄호 가중치를 덮어씀), `(태그)` = 바깥 ×1.1, `\(` `\)`는 리터럴 괄호. 토큰화도 ComfyUI처럼 가중치 구간마다 따로 합니다.
- `Ctrl+↑` / `Ctrl+↓`로 커서가 놓인 태그의 가중치를 0.1씩 바꿉니다(−3~3, 1이 되면 괄호를 벗깁니다). 커서가 괄호 안이면 그 괄호의 가중치를 바꿉니다.
- **NegPip**: CFG 1(Turbo)에서는 부정 프롬프트가 원래 무시됩니다. 체크하면 부정 프롬프트를 음수 가중치로 긍정 프롬프트 뒤에 붙여 그 개념을 빼냅니다(`blurry`는 `(blurry:-1)`, `(blurry:1.3)`은 −1.3에 강도를 곱한 값). 긍정 프롬프트에 직접 쓴 `(태그:-1)`도 같은 식으로 동작합니다. [comfyui-kludge](https://github.com/joykst96/comfyui-kludge)의 Anima NegPip과 같은 방식입니다.
- 태그 자동완성: Danbooru 태그 + 한글 별칭(영어 화면에서는 영어 설명. 약 18.6만 개, [mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr))을 브라우저 안에서 검색합니다(Web Worker, IndexedDB 캐시). 영어 접두어(`long_h`, `school u`)로 찾고, 한국어 화면에서는 한글(`긴 머리`, `교복`)로도 찾을 수 있습니다.
- **와일드카드**: `{smile|grin}`, `{3*red|blue}`(3:1), [와카아카](https://github.com/joykst96/wakaaka)의 와일드카드 `${이름}`을 긍정·부정 프롬프트에 쓸 수 있습니다. 와카아카 유저 아이디는 고급 옵션에서 넣습니다. 장마다 그 시드로 펼치므로 같은 시드면 같은 프롬프트이고, 텍스트·시드·와일드카드 버전이 같으면 ComfyUI 노드 [Wakaaka Text](https://github.com/joykst96/comfyui-wakaaka)와 글자까지 같습니다. `#`로 시작하는 줄은 주석이고, 글자로 쓰려면 `\{` `\}` `\$`로 적습니다. 펼친 프롬프트는 그림 아래에서 볼 수 있습니다. 펼치기는 브라우저 안에서 하고, 와카아카에는 유저 아이디와 와일드카드 ID만 보냅니다.

**참조 이미지 (SnapRef)**
- 그림을 세 장까지 올리면(파일 선택, 끌어다 놓기, 클립보드 붙여넣기) 그 그림의 캐릭터나 그림체를 따라 그립니다([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef)). 장마다 '캐릭터 + 그림체' · '캐릭터' · '그림체' 중 따라 할 것을 고르고, 장면은 프롬프트로 정합니다. '그림체'는 그 모드가 있는 어댑터(v2s · v3)를 올린 배포에서만 나옵니다. 장마다 다른 것을 고르는 조합은 어댑터가 학습한 적이 없는 실험 기능입니다.
- 참조 이미지를 모델에 한 번 통과시켜 얻은 어텐션 정보를 생성 내내 다시 씁니다. 참조·해상도·모델을 바꾼 뒤 한 번만 준비 시간이 들고(약 20~30초, 생성을 누르기 전에 미리 시작합니다. 최근 두 해상도는 기억해 두어 번갈아 써도 다시 들지 않습니다), 참조를 읽는 만큼 한 장이 느려집니다(RTX 5070 Ti, Turbo 1024², 참조 1MP 한 장: 11초 → 16초, WebNN 4초 → 5.5초. 두 장이면 21초 / 7초).
- 느려지는 정도와 GPU 메모리는 참조에서 읽는 양에 비례합니다. '단색 배경 빼기'(기본 켬)는 캐릭터 설정화의 배경을 읽지 않고(위 예에서 16초 → 13초, WebNN 5.5초 → 4.5초), '참조 크기'를 0.5MP로 줄이면 절반만 읽습니다(둘 다 쓰면 12초 / 4.1초). 세부는 조금 덜 따라옵니다.
- '캐릭터'만 따라 하는 참조는 모델의 일부 블록(28개 중 7개)에서만 읽어 거의 느려지지 않습니다(위 예에서 16초 → 12초, WebNN 5.5초 → 4.1초. 단색 배경 빼기와 함께면 11.5초 / 3.7초). 그림체까지 따라 하는 모드는 전부 읽습니다.
- 표준 커널('빠르게'·'표준')과 WebNN(fp16·int8)에서 동작하고, LoRA·CFG·Spectrum과 같이 쓸 수 있습니다. SPEED와는 같이 쓸 수 없습니다.
- 배포 구성에 SnapRef 파일이 있을 때만 화면에 나옵니다(`export/snapref/`). 어댑터 가중치는 비상업 라이선스입니다.

**구도 제어 (LLLite)**
- 칸이 셋이고 따로 또는 함께 씁니다. **그림 구도**(any-test-like-v2 — 그림의 윤곽과 배치를 따라 그림), **깊이**(앞뒤 거리만 따라 그려 옷·머리를 바꾸기 쉬움), **포즈**(3D 몸으로 정한 자세와 시점).
- 전처리는 브라우저에서 합니다: 흑백, 선화, 깊이 추정(Depth Anything V2 Small). 모델에 들어갈 조건 그림을 생성 크기 그대로 미리 보여 줍니다.
- 포즈 편집기: 3D 몸의 관절을 돌리고 카메라를 옮기고 사람을 더하고 체형을 고릅니다. 2D 관절 편집기(밑그림을 깔고 따라 그리기)나 이미 있는 OpenPose 그림을 3D 몸으로 바꿀 수도 있습니다. 사진에서 포즈를 찾아내는 기능은 없습니다.
- 칸마다 세기와, 앞 몇 스텝까지 적용할지를 슬라이더로 정합니다. 기본은 앞 40%(8스텝 중 3, 30스텝 중 12)라 구도만 잡고 마무리는 모델에 맡깁니다. 칸을 처음 켤 때만 모델을 한 번 다시 올리고, 그림·세기를 바꾸거나 끌 때는 다시 올리지 않습니다.
- LoRA, CFG, Spectrum, SPEED, SnapRef, WebNN과 함께 쓸 수 있습니다. 배포 구성에 파일이 있을 때만 화면에 나옵니다(`export/lllite/`). LLLite 가중치는 비상업 라이선스입니다.

**인페인트 · 스케치**
- 그림 자리에서 바로 칠합니다. **영역**을 칠하면 그곳만 다시 그리고, **펜**으로 색을 얹어 원하는 모양을 알려 줄 수 있습니다. 만든 그림뿐 아니라 가지고 있는 그림도 끌어다 놓거나 붙여넣어 고칩니다.
- **물건** 도구: 클릭한 물건을 영역으로 잡습니다(SAM 2.1). 같은 자리를 다시 클릭하면 다른 크기의 후보로 바뀌고, 영역은 0~64px 넓힐 수 있습니다. 기본은 CPU에서 돌아 GPU 메모리를 쓰지 않고 생성 중에도 찾습니다. 고급 옵션에서 GPU로 바꿀 수 있습니다.
- **스케치**: 빈 캔버스에 대충 그린 것을 모델이 그림으로 바꿉니다.
- **원본과 비교**: 결과 그림 위에서 마우스를 좌우로 움직이면 경계선을 따라 원본과 결과가 나뉘어 보입니다. '원본 보기'를 누르고 있으면 원본만 보입니다.
- 다시 그릴 정도는 디노이즈로 정합니다. 배포 구성에 파일이 있을 때만 화면에 나옵니다(`export/lllite/`, `export/sam/`). 인페인트용 LLLite 가중치는 비상업 라이선스입니다.

**LoRA**
- `.safetensors` LoRA(kohya 또는 `diffusion_model.` 포맷)를 개수와 랭크 제한 없이, 각자 강도로 붙입니다(파일을 화면에 끌어다 놓아도 됩니다). 모델을 다시 변환하지 않습니다.
- 강도를 바꾸면 다음 그림에 바로 반영됩니다. 여러 개를 붙였을 때는 올라와 있는 가중치에 다시 합치느라 그 그림이 1~2초 늦습니다.
- 'WebNN (실험)'에서는 한 층의 랭크 합이 128을 넘으면 가장 가까운 랭크 128로 줄이고(얼마나 빠졌는지 알려 줍니다), 여러 개의 강도를 바꾸면 [LoRA 반영]을 다시 눌러야 합니다.
- 텍스트 인코더 LoRA·LoKr 등 쓸 수 없는 키는 버리지 않고 보고합니다.

**고급 옵션(톱니바퀴)** — 연산 정밀도는 '빠르게', Spectrum과 픽셀 헤드 디코드는 켜짐이 기본이고(그 밖의 속도 옵션은 꺼짐), 설정을 저장한 적이 있는 브라우저는 저장된 값을 따릅니다.
- 연산 정밀도 '빠르게'(기본): 블록 내부를 fp16으로(정규화·잔차·int8 입력은 fp32 유지). 스텝 −10%, 그림은 세부만 달라집니다.
- 연산 정밀도 'WebNN (실험)': DiT와 VAE를 브라우저의 WebNN으로 fp16 계산합니다. 1024² 한 장이 Turbo 약 3.4초, 베이스(30스텝) 약 24초입니다(RTX 5070 Ti). WebNN 그래프를 배포한 모델과 Windows의 Chrome · Edge · 웨일 중 하나가 필요합니다. WebNN이 DirectML로 돌도록 필요한 옵션이 든 바탕 화면 바로 가기를 만들어 엽니다(만드는 방법과 붙여 넣을 한 줄은 페이지 안의 `webnn-guide/`에 있습니다). DirectML로 돌지 않으면 모델을 올리지 않고 그 방법을 보여 줍니다. 베이스 모델을 표준 커널로 올리려 하면 WebNN으로 바꿀지 묻는 안내가 먼저 뜹니다. WebNN을 쓸 만한 환경(Windows Chrome)인데 쓰지 않고 있으면 방문할 때 시간 비교 그래프와 함께 권합니다(3일간 열지 않기 가능). 해상도는 자유이고, 바꾸면 그 크기로 모델을 다시 만드는 데 약 12초 걸립니다(생성을 누르기 전에 미리 시작합니다. 다운로드 없음, 전에 쓰던 크기로 돌아가도 같습니다). SPEED는 쓸 수 없고 NegPip·LoRA는 됩니다. 가중치는 fp16(기본)과 ConvRot(회전 후 양자화)을 건 int8 중에서 고릅니다. int8은 자기 가중치(약 2.1GB)를 따로 받고, GPU 메모리를 약 1.6GB 덜 쓰는 대신 약 20~25% 느립니다. GPU 메모리가 8GB인 그래픽카드는 int8을 고릅니다: 16GB 카드에서 8GB를 흉내 내 재면 1024²에서 int8은 16GB일 때와 속도가 같았고(Turbo 약 4.4초) fp16은 한 장에 2분이 넘었습니다(픽셀 헤드 디코드 기준, 실제 8GB 카드로 잰 값은 아닙니다). WebNN을 권하는 안내 창에는 가중치를 int8로 함께 바꾸는 체크가 있습니다. 8GB보다 작은 그래픽카드에는 권하지 않습니다. 쓸 수 없는 환경에서는 표준으로 로드됩니다. 변환 페이지에서 WebNN용 파일도 함께 만들면 직접 변환한 모델에서도 쓸 수 있습니다.
- Spectrum(기본 켬): 일부 스텝은 모델의 블록 계산을 건너뛰고, 앞 스텝들의 특징으로 예측한 특징을 출력층에만 통과시킵니다([Han et al.](https://arxiv.org/abs/2603.01623)). 베이스 30스텝이면 17스텝만 실제로 계산해 표준 커널 약 78초 → 49초, WebNN 약 24초 → 15초이고, 그림은 세부만 달라집니다. euler·er_sde 샘플러와 simple 스케줄러의 euler_ancestral에서 동작하고(euler_ancestral은 normal·beta에서 켜면 그림이 흐려져 꺼 둡니다), 건너뛸 스텝이 없는 Turbo(8스텝)는 그대로입니다.
- EasyCache: 변화가 작은 스텝의 DiT 호출을 건너뛰고 직전 결과로 추정합니다(ComfyUI 노드 포팅). 베이스 −25~29%, Turbo 0~11%.
- 저VRAM 모드(GPU 메모리 8GB급용): VAE 디코드 직전에 모델을 GPU 메모리에서 내렸다가, 그림이 나온 뒤 다시 올립니다. 메모리가 모자란 GPU에서는 이 모드 없이 VAE가 남긴 버퍼가 DiT를 시스템 메모리로 밀어내, 두 번째 그림부터 느려집니다. 16GB 카드에서 8GB를 흉내 냈을 때 Turbo 1024² 한 장이 35~38초 → 약 19초였습니다(그림은 같음). 메모리가 넉넉하면 다시 올리는 시간(장마다 약 4~6초)만 늘어납니다. 표준·빠르게에서만 동작합니다(WebNN 제외). 픽셀 헤드 디코드(기본값)가 켜져 있으면 VAE를 돌리지 않으므로 이 모드는 하는 일이 없습니다 — 픽셀 헤드를 끄고 VAE로 디코드할 때를 위한 옵션입니다.
- 픽셀 헤드 디코드(기본 켬): VAE 대신 작은 픽셀 헤드([sorryhyun/anima-pixel-decoder](https://huggingface.co/sorryhyun/anima-pixel-decoder))가 DiT의 마지막 층 특징에서 그림을 바로 읽습니다. VAE로 디코드할 때와 견주면 1024²에서 디코드가 약 0.9초 → 0.1초, 생성 중 GPU 메모리 최대치가 약 10GB → 6GB입니다(RTX 5070 Ti, 표준 커널). 구도와 색은 같지만 레이스·망사·스크린톤 같은 가는 무늬는 VAE보다 뭉개집니다. WebNN에서도 동작합니다. WebNN은 VAE 디코드가 원래 0.1초라 시간은 거의 같고, GPU 메모리 최대치가 약 10.5GB → 8.5GB입니다(int8 가중치는 약 8.5GB → 7GB). 헤드 파일을 배포한 경우에만 쓸 수 있습니다(헤드 가중치는 비상업 라이선스). 기본으로 켜져 있고, 고급 옵션에서 끄면 VAE로 디코드합니다. 파일을 배포한 곳에서는 [얼룩 줄인 헤드](https://huggingface.co/joykst96/anima-pixel-head-detile)(실험)를 대신 고를 수 있습니다. 컬러 그림의 하늘 · 단색 배경에 생기는 옅은 타일이 줄지만, 스크린톤을 깐 흑백 만화에서는 더 나쁩니다.

**결과 관리**
- 갤러리·라이트박스·ZIP 다운로드. 각 항목에 생성 조건(시드·크기·시간·켠 옵션)이 표시됩니다.
- 폴더 자동저장(Chromium): 고른 폴더에 `{prefix}_00001.png`로 바로 저장합니다. 파일 이름만 읽어 번호를 이어 가고, 기존 파일 내용은 읽지 않습니다.
- 사용자 설정 모델: 폴더를 고르면 그 안(하위 폴더 포함)에서 모델을 찾아 목록으로 보여 줍니다. 브라우저 변환 결과든 빌드 산출물이든 되고, 고른 모델은 메모리로 바로 로드합니다(OPFS 미사용). Chromium은 고른 폴더를 기억해 다음 방문에 다시 엽니다. 폴더를 연 뒤 '체크포인트 변환해 넣기'를 누르면 변환 페이지로 가지 않고 `.safetensors`를 그 폴더에 바로 변환해 넣고(선택지와 결과는 변환 페이지와 같습니다), 끝나면 새 모델이 목록에서 골라집니다. Turbo 변형은 공식 Turbo LoRA를 Hugging Face에서 브라우저가 직접 받아(142MB, 처음 한 번) 만들거나, 가진 LoRA 파일을 골라 만듭니다. 변환할 때 '참조 이미지용 그래프'를 함께 만든 폴더면 참조 이미지도 서버 모델과 똑같이 씁니다.

## 문서

이 레포에는 코드만 있고 모델 가중치는 들어 있지 않습니다. 직접 변환해 올리려면 아래 문서를 보세요.

- [MAINTENANCE.ko.md](MAINTENANCE.ko.md) — 동작 구조, 정확도 검증, 모델 변환, 배포, 개발·검증 도구, 추론 계약, 함정.
- 폴더별 설명: [export/webnn/](export/webnn/README.md)(WebNN 그래프 빌드), [tools/graph/](tools/graph/README.md)(그래프 분석·실험), [tools/webnn/](tools/webnn/README.md)(WebNN 측정).

## 라이선스

- **이 레포의 코드**: MIT, 단 `LICENSE`에 적은 제3자 부분은 제외.
- **Anima 모델과 그 변환·양자화·병합 파생물**: [CircleStone Labs Non-Commercial License](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md). 비상업 용도만 가능하고, 파생물을 배포할 때는 지정 고지문 표시, "수정함" 명시, 공식 승인으로 오인되지 않게 할 의무가 있습니다(`web/index.html`에 필수 고지 포함). 생성 이미지는 라이선스에 따라 상업적으로 쓸 수 있습니다. Cosmos 파생 모델이므로 NVIDIA Open Model License도 적용됩니다("Built on NVIDIA Cosmos").
- **Qwen3-0.6B-Base**: Apache 2.0.
- **NegPip**: 아이디어는 hako-mikan의 [NegPiP](https://github.com/hako-mikan/sd-webui-negpip)입니다. 구현은 [comfyui-kludge](https://github.com/joykst96/comfyui-kludge)의 Anima NegPip(MIT)을 따릅니다.
- **LLLite**: 가중치는 [kohya-ss](https://huggingface.co/kohya-ss/Anima-LLLite)(any-test-like-v2, 인페인트)와 [toyxyz](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite)(3D 포즈)의 것으로, Anima 파생물이라 비상업 라이선스입니다. 깊이 추정은 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)(Apache 2.0), 3D 몸은 Meta의 MHR(Apache 2.0 — `mhr.LICENSE.txt`와 `mhr.NOTICE.txt`를 함께 배포), 포즈 편집기는 [comfyui-kludge](https://github.com/joykst96/comfyui-kludge)(MIT)에서 옮긴 것이고 three.js(MIT, `web/js/vendor/LICENSE-three.txt`)를 씁니다.
- **SAM 2.1**([facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus)): 인페인트의 물건 선택에 쓰는 Meta의 모델로 Apache 2.0입니다. 변환본을 배포할 때는 `LICENSE.txt`와 `NOTICE.txt`도 함께 둡니다(`export/sam/README.md`).
- **SnapRef**([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef)): 코드는 Apache 2.0, 어댑터 가중치는 Anima 파생물로 비상업 라이선스입니다. `export/snapref/`와 `web/js/snapref*.js`는 원본 노드의 계산을 따라 고쳐 쓴 것입니다(`LICENSE-snapref`). 어댑터를 배포할 때는 `LICENSE.txt`와 `NOTICE.txt`도 함께 둡니다(`export/snapref/README.md`).
- **태그 자동완성 데이터**([mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)): mengod-hf의 "단보루 (danbooru) 태그 한글화" 2026-12-25판이며, 데이터셋 [LICENSE](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr/blob/main/LICENSE)에 따라 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)입니다. 안에 든 상위 자료(Danbooru 태그 정보, [PYU224/tagdb-updater](https://github.com/PYU224/tagdb-updater)(MIT), [NyanTong](https://github.com/nyantong)의 한글 태그 CSV)는 각자의 조건을 따릅니다. 페이지는 수정본을 씁니다: `tools/convert-tags-kr.py`가 키워드 표지(`<키워드>` → `키워드:`)만 바꾸고 끝의 마침표를 뗍니다. 영어 화면의 파일은 같은 판의 설명을 영어로 번역한 것으로(분류와 키워드는 빼고, 태그 25개 제외) 역시 CC BY 4.0이며, `tools/convert-tags-en.py`로 변환합니다. 변환본을 배포할 때는 데이터셋의 LICENSE 파일도 함께 둡니다. CSV는 이 레포에 들어 있지 않습니다.
- **와일드카드 엔진**(`web/js/vendor/`): [wakaaka](https://github.com/joykst96/wakaaka)와 [comfyui-wakaaka](https://github.com/joykst96/comfyui-wakaaka), zod를 묶은 것입니다. 모두 MIT(`web/js/vendor/LICENSE.txt`).
- **사이트 아이콘과 로고**(`web/css/icon.svg`, `docs/logo-*.svg`, `web/index.html`의 상단바): 그림은 W3C의 [WebGPU 로고](https://www.w3.org/2023/02/webgpu-logos.html)([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))를 변형한 것입니다(위아래로 뒤집고, 색을 바꾸고, 글자 A를 파냄).

이 레포에는 모델 가중치가 **들어 있지 않습니다.** 공식 배포본에서 직접 변환하고, 결과물을 배포할 때 라이선스 의무를 지키세요.

## 감사

CircleStone Labs & Comfy Org(Anima), NVIDIA(Cosmos-Predict2), Alibaba(Qwen3, Qwen-Image VAE), ComfyUI(샘플러·스케줄러·EasyCache 참조 구현), sorryhyun/ComfyUI-Spectrum-KSampler(SPEED·Spectrum), hako-mikan(NegPiP — 음수 가중치를 어텐션의 value에만 거는 아이디어), [mengod-hf/danbooru-tags-kr](https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)(자동완성용 한글 Danbooru 태그), ONNX Runtime Web·transformers.js 팀.

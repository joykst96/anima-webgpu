# export/snapref — 참조 이미지(SnapRef)용 그래프 빌드

생성 페이지의 '참조 이미지' 묶음이 쓰는 그래프와 자산을 만든다. SnapRef([ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef), 코드 Apache-2.0)는
참조 이미지 한 장을 DiT에 한 번 통과시켜(σ = 0) 블록마다 self-attention의 key/value를 받아 두고, 생성할 때 그 K/V를 타깃의 self-attention key/value 앞에 이어 붙인다.
**어댑터 가중치(Hugging Face `0ppxnhximxr/snapref-v3` — 그 전에는 `snapref-v2a` · `snapref-v2s_pre1`)는 Anima 파생물로 비상업 라이선스다 — 배포 전에 모델 카드의 조건을 직접 확인할 것.**
배포할 때는 어댑터 저장소의 `LICENSE.md`(→ `LICENSE.txt`)와 `NOTICE.txt`(끝에 ONNX 변환 사실을 덧붙임)를 `out/snapref-assets/`에 함께 둔다. 페이지 푸터가 이 두 파일을 가리킨다.

**가중치는 새로 만들지 않는다.** SnapRef용 그래프는 이미 배포한 DiT 샤드(표준 · WebNN fp16 · WebNN int8)를 그대로 가리키는 그래프 파일(4~8MB)이고,
모델과 무관한 자산은 어댑터 가중치(364MiB)와 VAE 인코더(77MB)뿐이다.

| 파일 | 용도 |
|---|---|
| `build_snapref.py` | 진입점. 모델 변형 하나의 그래프·자산을 한 번에 만든다(아래 '빌드') |
| `snapref_wrapper.py` | 내보낼 그래프의 모양을 PyTorch로 적은 것(`SnapRefDit`)과 어댑터 파일 읽기(`load_adapter`). 원본 노드와 대조해 맞춘 기준 구현 |
| `export_snapref.py` | DiT를 `pos_off`(RoPE 위치 오프셋) · `mode_vec` 입력을 더해 내보낸다. `--f16` = WebNN용(fp16 로드). 전용 LoRA·참조 K/V는 트레이스에 넣지 않는다 |
| `add_snapref.py` | 그래프 수술. 전용 LoRA 가지, 참조 K/V 입력(타깃용), K/V 출력(레퍼런스 패스용)을 붙인다. `--webnn` = WebNN용 fp16 그래프, `--bias-rows` = 참조 가림, `--const` = 입력을 상수로 |
| `add_style_branch.py` | 그래프 수술. 이미 만든 SnapRef 그래프에 어댑터의 모드 전용 가지 하나를 붙인다 — ref 쪽 가지(style · duo_ref)는 `_srR` → `_srRs` · `_srRd`, tgt 쪽 가지(duo_tgt)는 `_srT` · `_srTb` → `_srTd` · `_srTbd`(아래 '모드 전용 가지'). 체크포인트 없이 그래프만 고친다 |
| `retrofit_branches.py` | 이미 배포한 그래프 폴더에서 가지 변형 전부(`add_style_branch.py` → '빠르게' · WebNN int8 · Spectrum 변형)를 `build_snapref.py`와 같은 순서로 만든다 |
| `export_vae_encoder.py` · `split_vae_encoder.py` | 참조 이미지를 latent로 바꾸는 VAE 인코더(디코더의 거울)와, 띠 단위로 돌리기 위한 front/back 분할 |
| `check_export.py` · `check_export_wnn.py` | 만든 그래프를 PyTorch 래퍼와 ORT CPU에서 대조한다(표준 / WebNN) |

## 빌드

ComfyUI portable 루트에서(운영 빌드와 같은 환경). 변형 하나에 약 10분, 중간 산출물 약 15GB.

```bat
python_embeded\python.exe <repo>\export\snapref\build_snapref.py ^
  --ckpt ComfyUI\models\diffusion_models\anima-base-v1.0.safetensors ^
  --name animav10_dit_dyn32 --adapter <snapref_v3.safetensors> --adapter-name snapref_v3 --out out ^
  --encoder-vae ComfyUI\models\vae\qwen_image_vae.safetensors

python_embeded\python.exe <repo>\export\snapref\build_snapref.py ^
  --ckpt ComfyUI\models\diffusion_models\anima-base-v1.0.safetensors --lora ComfyUI\models\loras\anima-turbo-lora-v0.2.safetensors ^
  --name animav10_dit_turbo32 --adapter <snapref_v3.safetensors> --adapter-name snapref_v3 --out out
```

- `--name`은 **운영 그래프와 같은 접두**(`<key>_dit_dyn32` = 베이스, `<key>_dit_turbo32` = Turbo)여야 한다. 그래프가 샤드를 그 이름으로 가리킨다.
- `--encoder-vae`는 한 번만 주면 된다(VAE 인코더는 모델과 무관). `--only standard|webnn`으로 한쪽 경로만 만들 수 있다.
- 끝에 찍히는 **샤드 해시(`<work>/shards.sha1`)가 배포한 샤드와 같아야 한다.** 다르면 내보내기 환경이나 체크포인트가 배포 때와 다른 것이고, 그 모델의 SnapRef 그래프는 쓸 수 없다.
- 중간 산출물 폴더(`<out>/snapref-work/<name>/`)의 `<name>_q8a4fns.onnx` · `…_wnnd.onnx` 등(접미사 `_sr*`가 없는 것)은 **운영 그래프가 아니다**(입력이 늘어난 것). 배포하지 않는다.

| 산출물 (`<out>` 아래) | 페이지가 쓰는 곳 |
|---|---|
| `dit/<name>_q8a4f{ns,nLs}_srT.onnx` · `_srT_f16.onnx` | 표준 커널의 타깃용 그래프. 참조를 켜면 정밀도에 따라 `<DiT 그래프>_srT.onnx`('표준') · `_srT_f16.onnx`('빠르게')을 쓴다 |
| `dit/<name>_q8a4f{ns,nLs}_srR.onnx` | 표준 커널의 레퍼런스 패스용. 참조·해상도·모델이 바뀔 때 한 번 돌고 내린다('빠르게'에서도 이 그래프) |
| `dit/<name>_q8a4f{ns,nLs}_wnnd{,r}{,n}_srT.onnx` · `_srTb.onnx` · `_srR.onnx` | WebNN용(fp16 · int8 ConvRot × NegPip 유무). `_srTb`는 무조건 호출(CFG > 1)에서 참조를 가리는 변형 |
| `dit/…_srT_sp.onnx` · `_srTb_sp.onnx` | 위 타깃용에 Spectrum 특징 출력을 붙인 것(머리는 운영 것을 그대로 쓴다) |
| `dit/…_wnnd{,r}{,n}_srT_b14-20.onnx` · `_srTb_b14-20.onnx` · 그 `_sp` | WebNN 타깃용 가운데 블록 14~20만 참조를 읽는 변형 — 참조가 전부 '캐릭터' 모드인 장에서 쓴다(아래 "'캐릭터' 모드"). 곁파일 없음 |
| 그래프마다 `.manifest.json` · `.lora_manifest.json`(슬롯) · `.snapref_manifest.json` | 샤드 목록 · LoRA 슬롯 목록 · 전용 LoRA 가중치 파일 이름 |
| `dit/…_srRs` · `_srRd` · `_srTd` · `_srTd_f16` · `_srTbd` · 그 `_sp` | 어댑터에 모드 전용 가지가 있을 때(v3: style · duo_ref · duo_tgt) — 아래 '모드 전용 가지' |
| `snapref-assets/<adapter-name>.tgt.bin`(56MiB) · `.ref.bin`(308MiB) · `.<가지>.bin` · `.json` | 전용 LoRA 가중치(fp16)와 어댑터 정보(모드 · `mode_embed` · `branches` · `layout`). 모델과 무관 — `paths.snapref_adapter`가 접두를 가리킨다 |
| `vae/qwen_image_vae_encoder_dyn32_2d_front.onnx` · `_back.onnx` · `.onnx.data` | VAE 인코더 — `paths.snapref_encoder`가 접두를 가리킨다 |

변형 하나에 그래프 78개(표준 6 + WebNN 40 + WebNN `_b14-20` 32)와 곁파일, 합쳐 약 540MB다. style 모드까지 만들면 `_srRs` 10개(약 60MB)가 는다.

## '캐릭터' 모드 — 일부 블록에서만 참조 읽기

캐릭터(생김새 · 옷)는 블록 28개 가운데 **14~20**이 나른다. 그 밖의 블록에서는 참조를 읽지 않아도 같은 캐릭터가 나오고, 읽는 시간은 블록 수에 비례한다
(2026-12-01 시험: 캐릭터 7종 · Turbo/베이스 · 1024²/832×1216 · 표준/WebNN에서 유지. 0~13이나 21~27만 읽으면 캐릭터가 안 오고, 14~17 · 17~20처럼 더 줄이면 옷이 틀린다).
그림체는 더 넓게 퍼져 있어(0~20을 읽어야 전부 읽은 것과 비슷하다) '캐릭터 + 그림체' · '그림체' 모드는 줄이지 않는다.
페이지는 '캐릭터' 모드의 참조만 그 범위로 읽는다(`web/js/snapref-state.js`의 `READ_BLOCKS`).

- **표준 커널**: 그래프는 그대로다. 읽지 않는 블록에 참조 길이 0을 준다(블록마다 입력이 따로라 참조마다 범위가 달라도 된다).
- **WebNN**: 참조 토큰 수(`ref_n`)가 모든 블록 공용인 고정 형상이라 길이 0을 줄 수 없다 → 그 밖의 블록의 이어 붙이기(`refcat_k_i` · `refcat_v_i`)를 걷어내고 입력(`ref_k_i` · `ref_v_i`)을 없앤 변형을 따로 둔다.

```bat
:: 새로 빌드하면 같이 만들어진다(build_snapref.py가 페이지의 READ_BLOCKS를 읽는다). 이미 배포한 그래프에는 — 체크포인트가 필요 없다
python_embeded\python.exe <repo>\export\snapref\subset_ref_blocks.py --blocks 14-20 out\dit\*_wnnd*_srT.onnx out\dit\*_wnnd*_srT_sp.onnx out\dit\*_wnnd*_srTb.onnx out\dit\*_wnnd*_srTb_sp.onnx
```

- 산출물은 그래프뿐이다(`<…>_srT_b14-20[_sp].onnx` · `<…>_srTb_b14-20[_sp].onnx`, 각 약 6.8MB). 가중치 · 전용 LoRA bin · 곁파일은 본 그래프(`<…>_srT.onnx`)의 것을 같이 쓴다.
- 페이지는 참조가 전부 '캐릭터' 모드인 장에서 이 변형을 찾고, 없으면 종전대로 전부 읽는다(모델마다 따로 올려도 된다). 한 장이라도 그림체가 걸린 모드면 전부 읽는 그래프를 쓴다.
- 대조(ORT CPU, latent 32×48, 참조 240토큰 — Turbo fp16 `_srT` · `_srTb`, 베이스 NegPip `_srT` · `_srTb`): 본 그래프의 나머지 블록에 길이 0을 준 것과 **비트 단위로 같다**.
  ORT CPU에서 블록마다 길이를 달리 주려면 `enable_mem_pattern` · `enable_mem_reuse`를 꺼야 한다.
- 효과(RTX 5070 Ti, Turbo 1024², 참조 1MP 한 장): 표준 '빠르게' 15.7초 → 12.1초(참조 없음 약 11초), WebNN fp16 5.5초 → 4.1초(참조 없음 3.5초). WebNN의 GPU 메모리는 올려 두는 K/V만큼만 준다(약 0.7GB). nvidia-smi 값은 조합에 따라 변형 쪽이 1.35GB 크게 잡히기도 한다(DirectML 풀 — 예: fp16 4056토큰, int8 1024² 3952토큰. 작은 VRAM 카드에서는 확인하지 못했다).
- 범위는 `READ_BLOCKS`(`web/js/snapref-state.js`) 한 곳에서 정한다 — 페이지가 파일 이름의 범위로 변형을 찾고, `build_snapref.py`가 그 상수를 읽어 같은 이름으로 만든다.
- 브라우저 변환기(`web/convert/`)도 이 그래프들을 만든다('참조 이미지용 그래프도 만들기'). 템플릿은 여기서 만든 베이스 · Turbo 그래프이고, 매핑표에는 `make_convert_map.py --add-snapref`로 싣는다(MAINTENANCE '브라우저에서 변환').

## 모드 전용 가지 (style · 두 캐릭터)

어댑터에 모드 전용 가지(`anima_ref_kv.branch.<가지>`)가 있으면, 그 모드의 패스는 가지를 붙인 그래프로 돈다. 가지는 붙는 쪽(stream)의 LoRA 바로 뒤에
`+ lora_scale3[2] · MatMul(MatMul(x, A), B)`로 이어진다 — `lora_scale3[2]`는 "지금 모드의 가지" 칸이다.

| 가지 (v3) | 붙는 그래프 | 모드 | 켜는 호출 |
|---|---|---|---|
| `style` (ref, 랭크 64, 224모듈) | 레퍼런스 패스용 `_srR` → `_srRs` | style | 그 참조의 레퍼런스 패스 |
| `duo_ref` (ref, 랭크 64, 224모듈) | 레퍼런스 패스용 `_srR` → `_srRd` | duo · char_duo | 그 참조의 레퍼런스 패스 |
| `duo_tgt` (tgt, 랭크 64, self_attn 112모듈) | 타깃용 `_srT` · `_srTb` → `_srTd` · `_srTbd` | duo · char_duo | **참조를 읽는 호출만**(조건 호출 1, 무조건 호출 0). tgt LoRA 자체는 종전대로 모든 호출 |

'두 캐릭터'(원본 노드의 `two_characters`): 캐릭터 칸의 모드가 cs → duo(duo 행), char → char_duo(**char 행** + duo 가지)로 바뀐다. 참조는 칸마다 캐릭터 하나, 두 장까지.
WebNN 타깃용 그래프는 `lora_scale3`을 상수로 굳히지만, `_srTd` · `_srTbd`는 호출마다 가지 칸이 달라 **입력으로 둔다**. 일부 블록만 읽는 변형(`_b14-20`)에는 가지를 붙이지 않는다(char_duo는 줄이지 않는다).
tgt 쪽 가지는 뒤 단계(표준 '빠르게'의 `fp16_zones`, WebNN int8의 `webnn_q8 --like`, `spectrum_split`)보다 앞에서 붙이고 그 단계를 다시 돈다.

```bat
:: 새로 빌드할 때 같이 — build_snapref.py가 어댑터의 가지마다 add_style_branch.py를 부른다
python_embeded\python.exe <repo>\export\snapref\build_snapref.py … --adapter <snapref_v3.safetensors> --adapter-name snapref_v3

:: 이미 배포한 그래프에 붙일 때 — 체크포인트가 필요 없다(그래프 본체와 곁파일만 읽는다. 샤드 없이도 된다)
python_embeded\python.exe -u <repo>\export\snapref\retrofit_branches.py --dit out\dit --stem animav10_dit_turbo32 [--stem …] ^
  --adapter <snapref_v3.safetensors> --adapter-name snapref_v3 --bins out\snapref-assets
```

- `retrofit_branches.py`는 페이지가 고르는 그래프에서 붙인다: 표준은 NegPip 새 꼴의 별명 `<…>_srT_k`(산출물은 별명을 뗀 `_srTd`), WebNN NegPip은 `wnndk` → `wnndn`.
  int8의 `--like` 기준은 원본의 int8 짝(`<…>_wnndr[k]_srT[b]`) — 기본 int8 그래프는 다른 내보내기에서 나와 그래프 안 상수 이름이 달라 기준이 못 된다.
  animav10 Turbo에서 정식 빌드(309개)와 메타데이터 뺀 직렬화가 전부 같다(2026-12-14).
- `--bins` · `--stream-bin`은 이 어댑터의 ref · tgt 가중치가 그 bin과 바이트까지 같은지 확인한다.
- v2s_pre1(2026-12-02)은 v2a에 style 가지만 더한 어댑터였다: `build_snapref.py … --adapter <v2a> --style-adapter <v2s_pre1>`, 또는 `add_style_branch.py --adapter <v2s_pre1> --ref-bin <v2a.ref.bin> out\dit\*_srR.onnx`.
- 대조(Anima Turbo 표준 int8, ORT CPU, 래퍼 대비 K / V · 타깃): style 1.69 / 2.86 · 1.11%, duo 1.62 / 3.06 · 1.19%, char_duo 1.50 / 2.67 · 1.17%(cs 1.72 / 3.09 · 1.12%와 같은 수준).
  가지 스케일 0이면 가지 없는 그래프와 같은 값이다.

## 어댑터 바꾸기 — 모양이 같으면 그래프는 그대로

그래프는 어댑터 값을 품지 않는다(전용 LoRA 가중치는 전부 외부 데이터 `<만들 때의 어댑터 이름>.{ref,tgt,<가지>}.bin`, 오프셋 · 모양은 `.snapref_manifest.json`의 entries).
어댑터 json의 `layout`(가중치 파일 종류마다 모듈 · rank · A/B 오프셋 · 모양)이 그래프 manifest의 entries와 같으면, 페이지(`web/js/snapref-state.js` `snaprefBins`)는
그래프가 부르는 이름과 상관없이 **지금 어댑터의 같은 종류 파일**(`<paths.snapref_adapter>.<종류>.bin`)을 물려 준다. 다르면 그 모델은 참조 없이 생성한다.
그래서 v2a로 만든 그래프를 v3로 그대로 쓴다(2026-12-14: v3로 다시 빌드한 그래프와 배포 그래프가 bin 이름 외에 같음 — 오프셋까지). `layout`이 없는 옛 json이면 manifest의 이름 그대로 받는다.

## 페이지에 켜기

모델 목록(yml)의 `paths:`에 두 줄을 적고 `gen_models.py`를 다시 돌린다. 둘 다 없으면 페이지에 '참조 이미지' 묶음이 나오지 않는다.

```yaml
paths:
  snapref_adapter: out/snapref-assets/snapref_v3
  snapref_encoder: out/vae/qwen_image_vae_encoder_dyn32_2d
```

SnapRef용 그래프가 없는 모델은 안내를 남기고 참조 없이 생성한다. 따라서 모델을 하나씩 추가해도 된다.

## 그래프 규약 (요약)

- 트레이스에는 `pos_off` (3,) · `mode_vec` (1,1,2048)만 넣는다. 전용 LoRA 가지를 트레이스에 넣으면 운영 후처리(fuse · lora slots)의 구조 식별이 깨진다 → 수술로 붙인다.
- 전용 LoRA 가지: `y' = y + Σ_s scale[s] · MatMul(MatMul(x, A_s), B_s)`, `lora_scale3` = (ref, tgt, 모드 가지). 타깃용 그래프에는 tgt(+ tgt 쪽 가지)만, 레퍼런스 패스용에는 ref(+ ref 쪽 가지)만 둔다(한 그래프에 다 두면 스텝이 20% 느려진다).
- 표준 커널: 참조 K/V는 `(1, 토큰, 2048)` fp16. 참조를 쓰지 않는 호출(무조건 호출 포함)은 **길이 0**을 준다 — 새 입력을 전부 0으로 주면 원래 그래프와 같은 값이다.
- WebNN: 형상이 고정이라 길이 0이 없다. 타깃용 그래프는 참조를 쓰는 장에서만 올리고(`ref_n` 고정), `pos_off` · `mode_vec` · 전용 LoRA 스케일은 상수로 굳힌다(두 캐릭터용 `_srTd` · `_srTbd`만 `lora_scale3`이 입력).
  K/V는 MatMul 피연산자 레이아웃 그대로 — K `(1,16,128,토큰)` · V `(1,16,토큰,128)`. 무조건 호출은 `_srTb`로 가린다: q·k에 16칸을 덧붙이고(q 쪽 1, 타깃 key 쪽 0),
  참조 key 입력(144행)의 덧붙인 행에 b/16을 넣으면 그 key의 점수에 b가 더해진다(조건 0, 무조건 −30000). 스텝 시간은 같고 GPU 메모리를 약 2.4GB 더 쓴다.
- int8 ConvRot: fp16 그래프를 `webnn_q8.py --like`로 그래프만 바꾼다. 전용 LoRA 가중치(이름 `snapref_*`)는 양자화하지 않는다.

## 대조

```bat
python_embeded\python.exe <repo>\export\snapref\check_export.py --comfyui ComfyUI ^
  --onnx <work>\<name>_q8a4fns_srT.onnx --ref-onnx <work>\<name>_q8a4fns_srR.onnx --io <work>\<name>.onnx.io.json

python_embeded\python.exe <repo>\export\snapref\check_export_wnn.py --comfyui ComfyUI ^
  --ref-onnx <work>\<name>_q8a4fns_wnnd_srR.onnx --tgt-onnx <work>\<name>_q8a4fns_wnnd_srT.onnx --io <work>\<name>_dyn_f16.onnx.io.json
```

PyTorch 래퍼 대비 상대 오차를 찍는다. Anima Turbo 기준: 표준(int8) 타깃 1.2% · 레퍼런스 패스 K 1.6% / V 2.9%, WebNN fp16 타깃 0.06% · K 0.09% / V 0.12%,
WebNN int8 타깃 0.6% · K 1.0% / V 1.7%. 참조가 출력을 바꾸는 정도는 2~4%다.

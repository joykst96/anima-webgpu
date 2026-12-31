# 구도 제어 · 인페인트(LLLite) 자산 만들기

페이지의 "구도 제어" 묶음과 인페인트가 쓰는 파일을 만든다. 결과는 모두 `out/lllite/` 한 폴더(약 176MB)에 두고, 모델 목록에 `paths.lllite: out/lllite/`를 적는다.

| 스크립트 | 입력 | 결과 |
|---|---|---|
| `export_lllite.py` | LLLite(v2) 체크포인트 | `<이름>.json` · `<이름>.mod.bin`(any 15MB · pose 47MB · inpaint 63MB) · `<이름>.enc.onnx` |
| `export_depth.py` | `depth_anything_v2_vits.pth` | `depth_anything_v2_small.onnx`(46MB) · `.pos.bin` |
| `export_rigs.py` | comfyui-kludge, MHR 모델 폴더 | `mhr_bodies.json` · `.bin`(1.4MB) · `mhr.LICENSE.txt` · `mhr.NOTICE.txt` |

실행 방법은 각 스크립트 맨 위에 있다. torch · onnx · onnxruntime이 있는 파이썬(ComfyUI portable)이 필요하다.

이름은 셋으로 고정이다(`web/js/lllite-state.js`): `any` = any-test-like-v2(그림 구도 · 깊이 칸), `pose` = 3D 포즈(외곽선 있는 몸), `inpaint` = anima-lllite-inpainting-v2(인페인트).

## 라이선스

- LLLite 가중치: [kohya-ss/Anima-LLLite](https://huggingface.co/kohya-ss/Anima-LLLite), [toyxyz/Anima_ControlNet-LLLite](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite) — Anima 파생물, 비상업(CircleStone Labs Non-Commercial License). 배포할 때는 라이선스 사본(`LICENSE.txt`)과 출처 · 수정 고지(`NOTICE.txt`)를 같은 폴더에 함께 둔다(페이지 footer가 가리킨다).
- Depth Anything V2 **Small**만 Apache 2.0이다. Base · Large는 비상업이라 쓰지 않는다.
- MHR: Apache 2.0. `mhr.LICENSE.txt` · `mhr.NOTICE.txt`를 자산과 함께 배포한다(페이지 footer가 가리킨다).

## 검사 (`tools/lllite/`)

| 도구 | 확인하는 것 |
|---|---|
| `export_lllite.py` · `export_depth.py`의 출력 | 원본 PyTorch와의 상대 오차 |
| `patch-graph.mjs` + `check_patch.py` | 페이지 코드가 끼운 DiT 그래프 ↔ ComfyUI의 LLLite, 세기 0 = 원래 그래프 |
| `check-wiring.mjs` | 그래프 변형마다 q·k·v와 MLP 첫 층을 읽는 가지가 모두 더한 값을 읽는지(가중치 없이) |
| `check-pose.mjs` + `check_pose.py` | `web/js/pose3d.js` ↔ 파이썬 원본(관절 · 회전 · 픽셀) |
| `run-page-test.mjs <이름> '<설정 JSON>\|@파일' [--mon] [--preproc]` | 별도 Chrome에서 실제 생성(인페인트는 칸 `inpaint`), `--preproc`은 전처리기와 인코더 |

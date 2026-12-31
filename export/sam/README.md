# 물건 선택(SAM 2.1) 자산 만들기

인페인트 편집 화면의 '물건 선택'이 쓰는 파일을 만든다. 결과는 `out/sam/`에 두고, 모델 목록에 `paths.objects: out/sam/`를 적는다. 없으면 화면에 도구가 나오지 않는다.

| 파일 | 도는 곳 | 하는 일 |
|---|---|---|
| `sam2.enc.cpu.onnx`(153MB) | CPU(WASM) — 기본 | 그림마다 한 번 읽는다. 계산은 fp32 |
| `sam2.enc.onnx`(153MB) | WebGPU — 고급 옵션 | 같은 일. 계산도 fp16 |
| `sam2.dec.onnx`(12MB) | CPU(WASM) | 클릭마다 마스크 후보 셋을 낸다 |
| `LICENSE.txt` · `NOTICE.txt` | | Apache 2.0 사본과 출처 · 수정 고지(페이지 footer가 가리킨다) |

```
python export/sam/export_sam2.py --model <facebook/sam2.1-hiera-base-plus 폴더> --out out/sam
```

torch · transformers · onnx · onnxruntime이 있는 파이썬(ComfyUI portable)이 필요하다. 끝에 원본 PyTorch와의 상대 오차를 찍는다.
사용자는 고른 쪽 인코더 하나와 디코더만 받는다. 페이지 쪽 코드는 `web/js/sam2.js`다.

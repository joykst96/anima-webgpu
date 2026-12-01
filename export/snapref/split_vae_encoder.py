# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef — VAE 인코더 ONNX를 front / back 두 그래프로 나눈다 (export/split_vae.py의 거울, 그래프 후처리만).

왜: ORT WebGPU는 한 번의 run() 안에서 해제된 버퍼를 다시 쓰지 않아 정점이 중간 텐서 합만큼 커진다(1MP 인코딩 한 번에 일시 +8GB).
- front: image → mid-block 어텐션에 들어가기 직전의 특징 (1, 384, H/8, W/8). conv·정규화만(국소) → 가로 띠로 나눠 돌릴 수 있다.
- back : 그 특징 → latent. 어텐션(전역) + 뒤쪽 conv, latent 해상도라 작다.
경계: Softmax(어텐션) 뒤 첫 Add = 어텐션 residual 합. 그 Add의 residual 쪽 입력이 경계 텐서.
가중치는 원본 .data를 그대로 참조한다.

그리고 CPU(ORT)에서 확인한다: front를 띠로 나눠 돌린 것 + back == 한 번에 돌린 것, 수용영역 반경(입력 한 줄을 바꿨을 때 달라지는 출력 줄).
  python_embeded/python.exe <이 파일> --src <encoder.onnx> [--check <ref 폴더>] [--halo 16] [--rows 32]
"""
import argparse
import json
import os

import numpy as np
import onnx
from onnx import utils

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--check", default=None, help="export_vae_encoder.py --dump 폴더")
p.add_argument("--halo", type=int, default=16, help="latent 줄 단위")
p.add_argument("--rows", type=int, default=32, help="띠 하나의 코어 높이(latent 줄)")
a = p.parse_args()

m = onnx.load(a.src, load_external_data=False)
nodes = list(m.graph.node)
inp, out = m.graph.input[0].name, m.graph.output[0].name
prod = {o: n for n in nodes for o in n.output}
sms = [i for i, n in enumerate(nodes) if n.op_type == "Softmax"]
assert len(sms) == 1, f"Softmax {len(sms)}개 — 어텐션이 하나라고 가정했다"
add = next(n for n in nodes[sms[0] + 1:] if n.op_type == "Add")


def from_softmax(t, depth=0):
    n = prod.get(t)
    if n is None or depth > 12:
        return False
    return n.op_type == "Softmax" or any(from_softmax(i, depth + 1) for i in n.input)


resid = [i for i in add.input if not from_softmax(i)]
assert len(resid) == 1, resid
b = resid[0]
e = utils.Extractor(m)
front = e.extract_model([inp], [b])
back = e.extract_model([b, inp], [out])
users = {n.op_type for n in back.graph.node if inp in n.input}
assert users <= {"Shape"}, f"back이 {inp} 값을 사용함: {users}"   # 모양만 쓴다 → 페이지는 같은 크기의 0 텐서를 넘긴다
glob = {n.op_type for n in front.graph.node} & {"Softmax", "GlobalAveragePool", "ReduceMean", "MatMul"}
assert not glob, f"front에 전역 연산: {glob}"
stem = os.path.splitext(a.src)[0]
for name, mm in (("front", front), ("back", back)):
    onnx.save(mm, f"{stem}_{name}.onnx")
    ops = {}
    for n in mm.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"[split] {name}: {len(mm.graph.node)} 노드 (Conv {ops.get('Conv', 0)}, Softmax {ops.get('Softmax', 0)}, MatMul {ops.get('MatMul', 0)}) → {stem}_{name}.onnx")
print(f"[split] 경계 {b}")

if a.check:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    S = lambda path: ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    whole, sf, sb = S(a.src), S(f"{stem}_front.onnx"), S(f"{stem}_back.onnx")
    bname = sb.get_inputs()[0].name
    print(f"      front 출력 {sf.get_outputs()[0].shape}, back 입력 {sb.get_inputs()[0].shape}")
    rel = lambda y, r: float(100 * np.sqrt(((y.astype(np.float64) - r) ** 2).sum() / (r.astype(np.float64) ** 2).sum()))
    meta = json.load(open(os.path.join(a.check, "meta.json")))
    for im in meta["images"]:
        x = np.fromfile(os.path.join(a.check, im["name"] + ".image.bin"), np.float32).reshape(im["image_dims"])
        y0 = whole.run(None, {inp: x})[0].astype(np.float32)
        f0 = sf.run(None, {inp: x})[0]
        y1 = sb.run(None, {bname: f0, inp: np.zeros_like(x)})[0].astype(np.float32)
        H = x.shape[2] // 8
        # 수용영역: 가운데 latent 줄에 해당하는 픽셀 8줄을 바꾸고, 달라지는 특징 줄의 범위를 본다
        c = H // 2
        x2 = x.copy()
        x2[:, :, c * 8:c * 8 + 8] = -x2[:, :, c * 8:c * 8 + 8]
        d = np.abs(sf.run(None, {inp: x2})[0] - f0).max(axis=(0, 1, 2, 4))
        ch = np.nonzero(d > 0)[0]
        rf = (c - ch.min(), ch.max() - c)
        row = [f"[{im['name']}] {x.shape[3]}x{x.shape[2]}: front+back vs 한 번에 {rel(y1, y0):.6f}%, 수용영역(latent 줄) 위 {rf[0]} / 아래 {rf[1]}"]
        for halo in sorted({a.halo, max(rf) + 1, max(rf), max(1, max(rf) - 2)}):
            feats, n_strip = [], 0
            for s0 in range(0, H, a.rows):
                s1 = min(H, s0 + a.rows)
                i0, i1 = max(0, s0 - halo), min(H, s1 + halo)
                f = sf.run(None, {inp: x[:, :, i0 * 8:i1 * 8]})[0]
                feats.append(f[:, :, :, s0 - i0:s1 - i0])
                n_strip += 1
            ft = np.concatenate(feats, axis=3)
            yt = sb.run(None, {bname: ft, inp: np.zeros_like(x)})[0].astype(np.float32)
            row.append(f"      띠 {n_strip}개(코어 {a.rows}줄, halo {halo}): 특징 최대 절대차 {float(np.abs(ft - f0).max()):.2e}, latent vs 한 번에 {rel(yt, y0):.6f}%")
        print("\n".join(row))

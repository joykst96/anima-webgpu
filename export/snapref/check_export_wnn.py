# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef WebNN 그래프(add_snapref.py --webnn)를 PyTorch 래퍼와 대조한다. 기준은 fp32로 돈 래퍼(원본 노드와 대조해 맞춘 것), 그래프는 ORT CPU.
ComfyUI portable 루트에서:
  python_embeded/python.exe -u <이 파일> --comfyui ComfyUI --io <export가 쓴 .io.json> --ref-onnx <…_srR.onnx> --tgt-onnx <…_srT.onnx> [--mode cs] [--target 32x48] [--ref 40x24]
WebNN 그래프의 K/V 레이아웃은 표준과 다르다: K (1,16,128,S) — QK MatMul의 key 피연산자(스케일이 곱해진 뒤), V (1,16,S,128).
  W1 레퍼런스용 그래프에 새 입력을 전부 0으로 vs 모델 원래 계산       — 가지·오프셋이 0이면 원래 모델인가
  W2 레퍼런스 패스 V vs 래퍼 V(레이아웃만 바꿈), K vs 래퍼 K × 상수    — 상수는 블록마다 같아야 한다
  W3 타깃(그래프가 낸 K/V를 넣음) vs 래퍼의 타깃(참조 + tgt LoRA)
그래프에 있는 입력만 채운다(NegPip의 context_v = context, 사용자 LoRA 슬롯의 lora_scale = 0).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from common import setup_comfyui  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--comfyui", required=True)
ap.add_argument("--io", required=True)
ap.add_argument("--ref-onnx", required=True, dest="ref_onnx")
ap.add_argument("--tgt-onnx", required=True, dest="tgt_onnx")
ap.add_argument("--mode", default="cs")
ap.add_argument("--target", default="32x48")
ap.add_argument("--ref", default="40x24")
ap.add_argument("--dump", default=None, help="입력과 래퍼의 기준 출력을 이 폴더에 raw로 쓴다(브라우저 대조용)")
ap.add_argument("--dump-only", action="store_true", dest="dump_only")
ap.add_argument("--adapter", default=None, help="래퍼가 읽을 어댑터(기본: io.json의 것)")
a = ap.parse_args()
io = json.load(open(a.io))
setup_comfyui(a.comfyui)
import comfy.sd  # noqa: E402
import onnxruntime as ort  # noqa: E402
from snapref_wrapper import SnapRefDit, branches_for, load_adapter, ref_offsets, row_mode  # noqa: E402

dev = "cuda"
patcher = comfy.sd.load_diffusion_model(io["ckpt"], model_options={"dtype": torch.float32})
dm = patcher.model.diffusion_model
dm.eval().to(dev)
if io.get("lora"):
    import comfy.model_management as mm
    import comfy.utils
    patcher, _ = comfy.sd.load_lora_for_models(patcher, None, comfy.utils.load_torch_file(io["lora"], safe_load=True), 1.0, 0)
    mm.load_models_gpu([patcher], force_full_load=True)
    dm = patcher.model.diffusion_model
    dm.eval().to(dev)
N = io["blocks"]
dm.blocks = dm.blocks[:N]
ad = load_adapter(a.adapter or io["adapter"])
BRS = branches_for(ad, a.mode)        # 가지가 있는 모드(v3 style · duo · char_duo)는 가지가 붙은 그래프(--ref-onnx …_srR<접미>, duo면 --tgt-onnx …_srTd)를 준다
REF_BR = any(ad["branches"][b]["stream"] == "ref" for b in BRS)
TGT_BR = any(ad["branches"][b]["stream"] == "tgt" for b in BRS)
w = SnapRefDit(dm, ad, branches=BRS).eval()
print(f"[mode] {a.mode}: 행 {row_mode(a.mode)}, 가지 {BRS}")

th, tw = map(int, a.target.split("x"))
rh, rw = map(int, a.ref.split("x"))
g = torch.Generator(device="cpu").manual_seed(0)
rn = lambda *s: torch.randn(*s, generator=g)
lat, ref_lat = rn(1, 16, 1, th, tw).half(), rn(1, 16, 1, rh, rw).half()
ctx, ctx_ref = (rn(1, 512, 1024) * 0.1).half(), (rn(1, 512, 1024) * 0.1).half()
ts = torch.tensor([0.6])
mode_i = ad["modes"].index(row_mode(a.mode))
off = torch.tensor(ref_offsets(ad, (th, tw), (rh, rw)), dtype=torch.float32)
mode_vec = ad["mode_embed"][mode_i].reshape(1, 1, -1)
Z3, ZM = torch.zeros(3), torch.zeros(1, 1, 2048)
SC_REF, SC_TGT = torch.tensor([1.0, 0.0, float(REF_BR)]), torch.tensor([0.0, 1.0, float(TGT_BR)])   # 타깃: 참조를 읽는 호출 (0, 1, tgt 쪽 가지)
empty = [torch.zeros(1, 0, 2048)] * N


def rel(y, r):
    y, r = torch.as_tensor(np.asarray(y)).double(), torch.as_tensor(np.asarray(r)).double()
    return float(100 * ((y - r).pow(2).sum() / r.pow(2).sum()).sqrt())


def torch_run(latent, t, context, pos, mv, sc, rk, rv):
    c = lambda x: x.to(dev)
    with torch.inference_mode():
        v, kk, vv = w(c(latent).float(), c(t), c(context).float(), c(pos), c(mv), c(sc), [c(x) for x in rk], [c(x) for x in rv])
    return v.cpu().numpy(), [x.cpu().numpy() for x in kk], [x.cpu().numpy() for x in vv]


with torch.inference_mode():
    y_plain_ref = dm._forward(ref_lat.to(dev).float(), ts.to(dev), ctx_ref.to(dev).float()).cpu().numpy()
ty, tk, tv = torch_run(ref_lat, torch.zeros(1), ctx_ref, off, mode_vec, SC_REF, empty, empty)
t3, _, _ = torch_run(lat, ts, ctx, Z3, ZM, SC_TGT, [torch.as_tensor(x) for x in tk], [torch.as_tensor(x) for x in tv])
t4, _, _ = torch_run(lat, ts, ctx, Z3, ZM, torch.tensor([0.0, 1.0, 0.0]), empty, empty)
del w, dm, patcher
torch.cuda.empty_cache()
# 래퍼의 K/V (1, S, 2048) → WebNN 레이아웃
to_k = lambda x: np.ascontiguousarray(x.reshape(1, -1, 16, 128).transpose(0, 2, 3, 1))     # (1,16,128,S)
to_v = lambda x: np.ascontiguousarray(x.reshape(1, -1, 16, 128).transpose(0, 2, 1, 3))     # (1,16,S,128)
if a.dump:
    os.makedirs(a.dump, exist_ok=True)
    files = dict(latent=lat.numpy(), ref_latent=ref_lat.numpy(), context=ctx.numpy(), ref_context=ctx_ref.numpy(), mode_vec=mode_vec.numpy().astype(np.float32),
                 y_refpass=ty, y_tgt_ref=t3, y_tgt_noref=t4)
    for i in sorted({0, N // 2, N - 1}):
        files[f"kv_k_{i}"], files[f"kv_v_{i}"] = to_k(tk[i]), to_v(tv[i])
    meta = dict(timestep=float(ts[0]), pos_off=off.tolist(), sc_ref=SC_REF.tolist(), target=[th, tw], ref=[rh, rw], mode=a.mode, blocks=N, files={})
    for n, arr in files.items():
        arr.tofile(os.path.join(a.dump, n + ".bin"))
        meta["files"][n] = dict(dtype=str(arr.dtype), dims=list(arr.shape))
    json.dump(meta, open(os.path.join(a.dump, "meta.json"), "w"), indent=1)
    print(f"[dump] {a.dump}: {len(files)}개, {sum(x.nbytes for x in files.values()) / 2**20:.0f} MiB")
    if a.dump_only:
        raise SystemExit(0)

so = ort.SessionOptions()
so.log_severity_level = 3


def session(path):
    t = time.time()
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    print(f"[ort] {os.path.basename(path)}: 입력 {len(s.get_inputs())}, 출력 {len(s.get_outputs())}, 생성 {time.time() - t:.1f}s")
    return s


def onnx_run(s, latent, t, context, extra):
    base = dict(latent=latent.numpy(), timesteps=t.numpy(), context=context.numpy(), context_v=context.numpy(), **extra)
    feed = {}
    for inp in s.get_inputs():
        if inp.name == "lora_scale":
            feed[inp.name] = np.zeros([d if isinstance(d, int) else 1 for d in inp.shape], np.float32)
        elif inp.name in base:
            feed[inp.name] = base[inp.name]
        else:
            raise SystemExit(f"채울 줄 모르는 입력: {inp.name} {inp.shape}")
    outs = [o.name for o in s.get_outputs()]
    t0 = time.time()
    r = dict(zip(outs, s.run(outs, feed)))
    return r, time.time() - t0


sr = session(a.ref_onnx)
for i in sr.get_inputs():
    print(f"      in  {i.name:14s} {i.type:16s} {i.shape}")
r, dt = onnx_run(sr, ref_lat, ts, ctx_ref, dict(pos_off=Z3.numpy(), mode_vec=ZM.numpy(), lora_scale3=Z3.numpy()))
print(f"W1 레퍼런스용 그래프, 새 입력 전부 0 vs 모델 원래 계산: {rel(r['v_pred'].astype(np.float32), y_plain_ref):.4f}%   ({dt:.1f}s)")
r, dt = onnx_run(sr, ref_lat, torch.zeros(1), ctx_ref, dict(pos_off=off.numpy(), mode_vec=mode_vec.numpy().astype(np.float32), lora_scale3=SC_REF.numpy()))
gk, gv = [r[f"kv_k_{i}"] for i in range(N)], [r[f"kv_v_{i}"] for i in range(N)]
cs = []
kerr = []
for i in range(N):
    kw, kg = to_k(tk[i]).astype(np.float64), gk[i].astype(np.float64)
    c = float((kg * kw).sum() / (kw * kw).sum())
    cs.append(c)
    kerr.append(rel(kg, kw * c))
print(f"W2 레퍼런스 패스 vs 래퍼: V 최대 {max(rel(gv[i].astype(np.float32), to_v(tv[i])) for i in range(N)):.4f}%  K(× 상수) 최대 {max(kerr):.4f}%  "
      f"K 상수 {min(cs):.6f}~{max(cs):.6f} (128^-0.25 = {128 ** -0.25:.6f})  v_pred {rel(r['v_pred'].astype(np.float32), ty):.4f}%   K {gk[0].shape} V {gv[0].shape}  오프셋 {off.tolist()}  ({dt:.1f}s)")
del sr
st = session(a.tgt_onnx)
extra = {f"ref_k_{i}": gk[i] for i in range(N)} | {f"ref_v_{i}": gv[i] for i in range(N)} | {"lora_scale3": SC_TGT.numpy()}   # lora_scale3: 두 캐릭터 그래프(_srTd)만 입력
r, dt = onnx_run(st, lat, ts, ctx, extra)
y3 = r["v_pred"].astype(np.float32)
print(f"W3 타깃(그래프의 K/V + tgt LoRA) vs 래퍼: {rel(y3, t3):.4f}%   ({dt:.1f}s)")
print(f"   참고: 참조가 바꾸는 정도 {rel(t3, t4):.2f}%, fp16 반올림만의 차이 {rel(t3.astype(np.float16).astype(np.float32), t3):.4f}%")
if a.dump:
    y3.tofile(os.path.join(a.dump, "ort_tgt_ref.bin"))

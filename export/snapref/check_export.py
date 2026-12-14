# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef — 내보낸 그래프(export_snapref.py 또는 그 뒤 후처리·수술본)를 PyTorch 래퍼와 대조한다.
기준은 패치하지 않은 ComfyUI 연산으로 돈 래퍼(원본 노드와 대조해 맞춘 것), 그래프는 ORT CPU.
ComfyUI portable 루트에서:
  python_embeded/python.exe -u <이 파일> --comfyui ComfyUI --onnx <graph.onnx> --io <export가 쓴 .io.json> [--mode cs] [--target 66x90] [--ref 80x56]
  모드에 가지가 있으면(v3: style · duo · char_duo) 가지가 붙은 그래프를 준다: --ref-onnx <…_srRs / _srRd>, duo · char_duo면 --onnx <…_srTd>.
  --adapter로 io.json의 어댑터를 바꿀 수 있다(같은 모양의 어댑터 — v2a로 만든 그래프에 v3 가중치 bin을 물렸을 때의 대조).
그래프에 있는 입력만 채운다(NegPip의 context_v = context, 사용자 LoRA 슬롯의 lora_scale = 0).
  E1 전부 0(참조 길이 0)        vs 모델 원래 계산          — 원래 그래프와 같은 일을 하는가
  E2 레퍼런스 패스 K/V·v_pred   vs 래퍼
  E3 타깃(E2의 K/V를 다시 넣음) vs 래퍼
  E4 타깃(참조 길이 0)          vs 래퍼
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
ap.add_argument("--onnx", required=True)
ap.add_argument("--io", required=True)
ap.add_argument("--mode", default="cs")
ap.add_argument("--target", default="66x90")
ap.add_argument("--ref", default="80x56")
ap.add_argument("--ref-onnx", default=None, dest="ref_onnx", help="레퍼런스 패스를 다른 그래프로 돌릴 때(K/V 출력이 있는 쪽)")
ap.add_argument("--baseline-onnx", default=None, dest="baseline_onnx", help="지금 쓰는 그래프(같은 체크포인트). 전부 0일 때 이 그래프와 같은 값을 내는지 본다")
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
dm.blocks = dm.blocks[:io["blocks"]]
N = io["blocks"]
ad = load_adapter(a.adapter or io["adapter"])
BRS = branches_for(ad, a.mode)
REF_BR = any(ad["branches"][b]["stream"] == "ref" for b in BRS)
TGT_BR = any(ad["branches"][b]["stream"] == "tgt" for b in BRS)
w = SnapRefDit(dm, ad, branches=BRS).eval()
print(f"[mode] {a.mode}: 행 {row_mode(a.mode)}, 가지 {BRS}")

th, tw = map(int, a.target.split("x"))
rh, rw = map(int, a.ref.split("x"))
g = torch.Generator(device="cpu").manual_seed(0)
rn = lambda *s: torch.randn(*s, generator=g)
lat, ref_lat = rn(1, 16, 1, th, tw).half(), rn(1, 16, 1, rh, rw).half()          # 그래프 입력이 fp16이므로 기준도 fp16으로 반올림한 값을 쓴다
ctx, ctx_ref = (rn(1, 512, 1024) * 0.1).half(), (rn(1, 512, 1024) * 0.1).half()
ts = torch.tensor([0.6])
mode_i = ad["modes"].index(row_mode(a.mode))
off = torch.tensor(ref_offsets(ad, (th, tw), (rh, rw)), dtype=torch.float32)
mode_vec = ad["mode_embed"][mode_i].reshape(1, 1, -1)
Z3, ZM = torch.zeros(3), torch.zeros(1, 1, 2048)
# 레퍼런스 패스 (1, 0, ref 쪽 가지) · 참조를 읽는 타깃 호출 (0, 1, tgt 쪽 가지) · 참조를 읽지 않는 호출 (0, 1, 0)
SC_REF, SC_TGT, SC_NOREF = torch.tensor([1.0, 0.0, float(REF_BR)]), torch.tensor([0.0, 1.0, float(TGT_BR)]), torch.tensor([0.0, 1.0, 0.0])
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
    y_plain = dm._forward(lat.to(dev).float(), ts.to(dev), ctx.to(dev).float()).cpu().numpy()
ty, tk, tv = torch_run(ref_lat, torch.zeros(1), ctx_ref, off, mode_vec, SC_REF, empty, empty)
t3, _, _ = torch_run(lat, ts, ctx, Z3, ZM, SC_TGT, [torch.as_tensor(x) for x in tk], [torch.as_tensor(x) for x in tv])
t4, _, _ = torch_run(lat, ts, ctx, Z3, ZM, SC_NOREF, empty, empty)
if a.dump:
    os.makedirs(a.dump, exist_ok=True)
    files = dict(latent=lat.numpy(), ref_latent=ref_lat.numpy(), context=ctx.numpy(), ref_context=ctx_ref.numpy(), mode_vec=mode_vec.numpy().astype(np.float32),
                 y_plain=y_plain, y_refpass=ty, y_tgt_ref=t3, y_tgt_noref=t4)
    for i in sorted({0, N // 2, N - 1}):
        files[f"kv_k_{i}"], files[f"kv_v_{i}"] = tk[i], tv[i]
    meta = dict(timestep=float(ts[0]), pos_off=off.tolist(), sc_ref=SC_REF.tolist(), sc_tgt=SC_TGT.tolist(), target=[th, tw], ref=[rh, rw], mode=a.mode, blocks=N, files={})
    for n, arr in files.items():
        arr.tofile(os.path.join(a.dump, n + ".bin"))
        meta["files"][n] = dict(dtype=str(arr.dtype), dims=list(arr.shape))
    json.dump(meta, open(os.path.join(a.dump, "meta.json"), "w"), indent=1)
    print(f"[dump] {a.dump}: {len(files)}개, {sum(x.nbytes for x in files.values()) / 2**20:.0f} MiB")
    if a.dump_only:
        raise SystemExit(0)
del w, dm, patcher
torch.cuda.empty_cache()

so = ort.SessionOptions()
so.log_severity_level = 3


def session(path):
    t = time.time()
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    print(f"[ort] {os.path.basename(path)}: 입력 {len(s.get_inputs())}, 출력 {len(s.get_outputs())}, 생성 {time.time() - t:.1f}s")
    return s


sess = session(a.onnx)
sess_ref = session(a.ref_onnx) if a.ref_onnx else sess
for i in sess.get_inputs()[:8]:
    print(f"      in  {i.name:14s} {i.type:16s} {i.shape}")
for o in sess.get_outputs()[:3]:
    print(f"      out {o.name:14s} {o.type:16s} {o.shape}")


def onnx_run(s, latent, t, context, pos, mv, sc, rk, rv):
    feed, names = {}, {i.name: i for i in s.get_inputs()}
    base = dict(latent=latent.numpy(), timesteps=t.numpy(), context=context.numpy(), pos_off=pos.numpy(), mode_vec=mv.numpy(), lora_scale3=sc.numpy(),
                context_v=context.numpy(), lora_scale=np.zeros((), np.float32))
    for n, inp in names.items():
        if n in base:
            v = base[n]
            if n == "lora_scale":
                v = np.zeros([d if isinstance(d, int) else 1 for d in inp.shape], np.float32)
            feed[n] = v
        elif n.startswith("ref_k_"):
            feed[n] = np.asarray(rk[int(n[6:])], np.float16 if "16" in inp.type else np.float32)
        elif n.startswith("ref_v_"):
            feed[n] = np.asarray(rv[int(n[6:])], np.float16 if "16" in inp.type else np.float32)
        else:
            raise SystemExit(f"채울 줄 모르는 입력: {n} {inp.shape}")
    outs = [o.name for o in s.get_outputs()]
    t0 = time.time()
    r = dict(zip(outs, s.run(outs, feed)))
    kk = [r[f"kv_k_{i}"] for i in range(N)] if "kv_k_0" in r else None
    vv = [r[f"kv_v_{i}"] for i in range(N)] if "kv_v_0" in r else None
    return r["v_pred"].astype(np.float32), kk, vv, time.time() - t0


E = [x.numpy() for x in empty]
y, _, _, dt = onnx_run(sess, lat, ts, ctx, Z3, ZM, Z3, E, E)
print(f"E1 전부 0 vs 모델 원래 계산: {rel(y, y_plain):.4f}%   ({dt:.1f}s)")
if a.baseline_onnx:
    sb = session(a.baseline_onnx)
    yb, _, _, dt = onnx_run(sb, lat, ts, ctx, Z3, ZM, Z3, E, E)
    print(f"E1' 전부 0 vs 지금 쓰는 그래프: {rel(y, yb):.6f}%  최대 절대차 {float(np.abs(y - yb).max()):.6f}   (지금 그래프 vs 모델 원래 계산 {rel(yb, y_plain):.4f}%)")
    del sb

y, ok, ov, dt = onnx_run(sess_ref, ref_lat, torch.zeros(1), ctx_ref, off, mode_vec, SC_REF, E, E)
if ok is None:
    print("E2 레퍼런스 패스: 이 그래프에는 K/V 출력이 없다 — 래퍼의 K/V를 대신 넣는다")
    ok, ov = tk, tv
else:
    print(f"E2 레퍼런스 패스 vs 래퍼: K 최대 {max(rel(ok[i], tk[i]) for i in range(N)):.4f}%  V 최대 {max(rel(ov[i], tv[i]) for i in range(N)):.4f}%  "
          f"v_pred {rel(y, ty):.4f}%   오프셋 {off.tolist()}, 참조 토큰 {ok[0].shape[1]}  ({dt:.1f}s)")

y3, _, _, dt3 = onnx_run(sess, lat, ts, ctx, Z3, ZM, SC_TGT, ok, ov)
y4, _, _, dt4 = onnx_run(sess, lat, ts, ctx, Z3, ZM, SC_NOREF, E, E)
print(f"E3 타깃(참조 + tgt LoRA) vs 래퍼: {rel(y3, t3):.4f}%   ({dt3:.1f}s)")
print(f"E4 타깃(참조 길이 0 + tgt LoRA) vs 래퍼: {rel(y4, t4):.4f}%   ({dt4:.1f}s)")
print(f"   참고: 참조가 바꾸는 정도 {rel(t3, t4):.2f}%, tgt LoRA가 바꾸는 정도 {rel(t4, y_plain):.2f}%, fp16 반올림만의 차이 {rel(y_plain.astype(np.float16).astype(np.float32), y_plain):.4f}%")

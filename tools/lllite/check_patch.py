"""패치한 DiT 그래프(patch-graph.mjs) 대조 — ORT CPU.
  python check_patch.py <원본 그래프> <패치 폴더> <ComfyUI 폴더> id=<원본 LLLite.safetensors> [...]
블록마다 더한 값을 ComfyUI의 구현(comfy.ldm.anima.lllite)과, 강도 0의 v_pred를 원본 그래프와 비교한다."""
import json, os, sys
import numpy as np, onnx, onnxruntime as ort, torch
from safetensors import safe_open
src, work, comfy_dir, *specs = sys.argv[1:]
sys.path.insert(0, comfy_dir); sys.argv = sys.argv[:1] + ["--cpu"]
import comfy.ldm.anima.lllite as ref, comfy.ops
name = os.path.basename(src); d = os.path.dirname(src)
shards = json.load(open(src.replace("_f16.onnx", ".onnx").replace("_sp.onnx", ".onnx") + ".manifest.json"))["shards"]
lman = src.replace("_f16.onnx", ".onnx").replace("_sp.onnx", ".onnx") + ".lora_manifest.json"
extra = {}
if os.path.exists(lman):
    lm = json.load(open(lman)); n = max(e["B"]["offset"] + lm["rank"] * e["N"] * 4 for e in lm["entries"])
    r = np.random.default_rng(0)   # LoRA 가지도 실제로 값을 내게: 작은 난수
    extra[lm["bin"]] = (r.standard_normal(n // 4).astype(np.float32) * 2e-3).tobytes()
def session(path, outs=()):
    m = onnx.load(path, load_external_data=False)
    for o in outs: m.graph.output.append(onnx.helper.make_empty_tensor_value_info(o))
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    for x, b in extra.items(): open(os.path.join(work, x), "wb").write(b)
    p = os.path.join(work, "_t_" + name); onnx.save(m, p)
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]), m
for s in shards:
    t = os.path.join(work, s)
    if not os.path.exists(t): os.link(os.path.join(d, s), t)
LH, LW = 16, 24
g = np.random.default_rng(1)
lat = g.standard_normal((1, 16, 1, LH, LW)).astype(np.float16)
def feed(s):
    f = {}
    for i in s.get_inputs():
        n = i.name; ty = np.float16 if "float16" in i.type else np.float32
        if n == "latent": f[n] = lat.astype(ty)
        elif n == "timesteps": f[n] = np.array([0.6], ty)
        elif n.startswith("context"): f[n] = (np.random.default_rng(2).standard_normal((1, 512, 1024)) * .3).astype(ty)
        elif n == "lora_scale": f[n] = np.ones([1], ty)
        elif n.startswith("lllite"): pass
        else: raise SystemExit(f"모르는 입력 {n} {i.shape}")
    return f
def rel(y, r): y, r = np.asarray(y, np.float64), np.asarray(r, np.float64); return 100 * np.sqrt(((y - r) ** 2).sum() / max((r ** 2).sum(), 1e-30))
s0, _ = session(src); base = s0.run(["v_pred"] if "v_pred" in [o.name for o in s0.get_outputs()] else [s0.get_outputs()[0].name], feed(s0))[0]; del s0
models, probes = [], []
for sp in specs:
    i, f = sp.split("=", 1)
    with safe_open(f, "pt") as h: sd = {k: h.get_tensor(k).float() for k in h.keys()}; meta = h.metadata()
    m = ref.AnimaLLLite(sd, meta, dtype=torch.float32, operations=comfy.ops.disable_weight_init); m.load_state_dict(sd); models.append((i, m))
m = onnx.load(os.path.join(work, name), load_external_data=False)
by = {o: n for n in m.graph.node for o in n.output}
for i, mod in models:
    for b in range(28):
        for q in "qkvm":
            pre = f"lllite_{i}_b{b}{q}_"; x = pre + "x"
            if x not in by and pre + "d" in by: x = f"lllite_b{b}m_x"; assert len(models) == 1, "MLP에 바로 더하는 그래프는 하나씩만 본다"  # 표준 그래프의 MLP: X에 합을 한 번에 더한다
            if x in by: probes.append((i, mod, b, q, by[x].input[0], x, by[pre + "downm"].input[0]))  # 앞까지 더한 값 · 더한 뒤 · 모듈이 읽는 값(원래 X)
outs = sorted({o for p in probes for o in p[4:]})
s1, _ = session(os.path.join(work, name), outs)
F = feed(s1); img = torch.nn.functional.interpolate(torch.rand(1, 3, 9, 9, generator=torch.Generator().manual_seed(3)), size=(LH * 8, LW * 8), mode="bicubic").clamp(0, 1) * 2 - 1
conds = {i: mod.encode_conditioning(torch.cat([img, img[:, :1].sign()], 1) if mod.cond_in_channels == 4 else img).detach() for i, mod in models}
v = s1.get_outputs()[0].name
def go(st): return dict(zip([v] + outs, s1.run([v] + outs, {**F, **{f"lllite_{i}_cond": c.numpy() for i, c in conds.items()}, **{f"lllite_{i}_s": np.array([st], np.float32) for i in conds}})))
z = go(0.0)[v]
r = go(0.8); err = []; frac = []
for i, mod, b, q, x, y, x0 in probes:
    X = torch.from_numpy(r[x0].astype(np.float32))
    with torch.no_grad(): want = (mod.apply(X, conds[i], b, "mlp_layer1" if q == "m" else f"self_attn_{q}_proj", 0.8) - X).numpy()
    got = (r[y].astype(np.float64) - r[x].astype(np.float64)).reshape(want.shape); err.append(rel(got, want)); frac.append(np.linalg.norm(want) / np.linalg.norm(r[x].astype(np.float64)))
print(f"{name}: 탐침 {len(probes)}개, 더한 값 오차 최대 {max(err):.3f}% 중앙 {np.median(err):.3f}% (|d|/|x| {min(frac):.3f}~{max(frac):.3f}) · 강도 0 vs 원본 {rel(z, base):.6f}% · 강도 0.8이 v_pred를 바꾼 정도 {rel(r[v], base):.1f}%")

"""
Anima LLLite(v2) 체크포인트 → 웹 페이지용 자산.

LLLite는 두 부분이다.
  · 조건 인코더(lllite_conditioning1): 조건 그림 → 토큰마다 벡터 하나. 그림·해상도가 바뀔 때 한 번만 돈다 → 작은 ONNX 하나(<이름>.enc.onnx, 가중치 포함)
  · 블록마다 작은 MLP(down · cond_to_film · mid · up): self-attention의 q(k, v) 투영과 MLP 첫 층(m)의 입력에 더할 값을 만든다 → 가중치만 모은 <이름>.mod.bin(fp16)
    페이지가 세션을 만들기 직전에 DiT 그래프에 이 연산을 끼워 넣고(web/js/onnx-lllite.js) bin을 외부 데이터로 준다. 그래서 DiT 그래프·샤드는 새로 만들 것이 없다.

bin의 배치(web/js/onnx-lllite.js의 TENSORS와 같은 순서여야 한다) — 블록 0..27, 블록 안에서 projs 순서, 모듈 안에서:
  D [dim, m]  Db [m]  F [c, 3m]  Fb [3m]  W [m, m]  U [m, dim]  Ub [dim]
원래 식에서 그림과 무관한 항을 미리 합쳤다(e = depth_embed, c = 조건, x = 투영 입력):
  원식   γ, β = film(c + e);  h = silu(down x);  h = silu(mid[c + e, h]·(1 + γ) + β);  x' = x + 강도·up h
  페이지 g, β, p = c·F + Fb  (g = 1 + γ, p = mid의 조건 쪽 + 편향);  h = silu(x·D + Db);  h = silu((h·W + p)·g + β);  x' = x + 강도·(h·U + Ub)

실행(ComfyUI portable의 파이썬 — torch · onnx · onnxruntime이 있는 것):
  python_embeded/python.exe -u export_lllite.py --comfyui <ComfyUI> --out out/lllite \
      any=<anima-lllite-any-test-like-v2.safetensors> pose=<...> inpaint=<anima-lllite-inpainting-v2.safetensors>
원본 구현(comfy.ldm.anima.lllite)과의 상대 오차(%)를 찍는다.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
p.add_argument("--comfyui", required=True)
p.add_argument("--out", required=True)
p.add_argument("models", nargs="+", help="이름=파일.safetensors")
a = p.parse_args()

sys.path.insert(0, os.path.abspath(a.comfyui))
sys.argv = sys.argv[:1] + ["--cpu"]  # comfy가 명령행을 읽는다
import comfy.ldm.anima.lllite as ref  # noqa: E402
import comfy.ops  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnx import TensorProto as TP, helper as H, numpy_helper as NH  # noqa: E402

BLOCKS = 28
TARGETS = {"q": "self_attn_q_proj", "k": "self_attn_k_proj", "v": "self_attn_v_proj", "m": "mlp_layer1"}  # projs의 글자 → 모듈 이름(블록 안의 순서)


class Enc:
    """조건 인코더를 ONNX로 적는다. 계산은 fp32, 가중치는 fp16으로 담고 Cast(ORT가 세션을 만들 때 접는다)."""

    def __init__(self, sd):
        self.sd, self.nodes, self.inits, self.n = sd, [], [], 0

    def const(self, name, arr, f16=True):
        arr = np.asarray(arr)
        if f16:
            self.inits.append(NH.from_array(arr.astype(np.float16), name + "_h"))
            self.nodes.append(H.make_node("Cast", [name + "_h"], [name], to=TP.FLOAT))
        else:
            self.inits.append(NH.from_array(arr, name))
        return name

    def op(self, op, ins, **kw):
        self.n += 1
        out = f"t{self.n}"
        self.nodes.append(H.make_node(op, ins, [out], name=f"{op}_{self.n}", **kw))
        return out

    def w(self, key):
        return self.const(key, self.sd["lllite_conditioning1." + key].float().numpy())

    def conv(self, x, key, stride=1, pad=0, dil=1):
        return self.op("Conv", [x, self.w(key + ".weight"), self.w(key + ".bias")], strides=[stride] * 2, pads=[pad] * 4, dilations=[dil] * 2)

    def silu(self, x):
        return self.op("Mul", [x, self.op("Sigmoid", [x])])

    def gn(self, x, key):
        """GroupNorm = [1, G, -1]로 편 뒤 채널별 정규화 → 원래 모양 → 배율·이동"""
        c = self.sd[f"lllite_conditioning1.{key}.weight"].shape[0]
        g = 8
        while g > 1 and c % g:
            g //= 2
        s = self.const(f"gn_shape_{self.n}", np.array([1, g, -1], np.int64), f16=False)
        one, zero = self.const(f"gn_one_{self.n}", np.ones(g, np.float32)), self.const(f"gn_zero_{self.n}", np.zeros(g, np.float32))
        y = self.op("InstanceNormalization", [self.op("Reshape", [x, s]), one, zero], epsilon=1e-5)
        y = self.op("Reshape", [y, self.op("Shape", [x])])
        sd = self.sd
        wv = self.const(key + ".w4", sd[f"lllite_conditioning1.{key}.weight"].float().numpy().reshape(1, c, 1, 1))
        bv = self.const(key + ".b4", sd[f"lllite_conditioning1.{key}.bias"].float().numpy().reshape(1, c, 1, 1))
        return self.op("Add", [self.op("Mul", [y, wv]), bv])

    def build(self, dilations):
        sd = self.sd
        cna = lambda x, c, n, **kw: self.silu(self.gn(self.conv(x, c, **kw), n))  # noqa: E731
        x = cna("image", "conv1", "norm1", stride=4)
        x = cna(x, "conv2", "norm2", pad=1)
        x = cna(x, "conv3", "norm3", stride=4)
        nres = 1 + max([int(k.split(".")[2]) for k in sd if k.startswith("lllite_conditioning1.resblocks.")], default=-1)
        for i in range(nres):
            r = f"resblocks.{i}."
            h = self.conv(self.silu(self.gn(x, r + "norm1")), r + "conv1", pad=1)
            h = self.conv(self.silu(self.gn(h, r + "norm2")), r + "conv2", pad=1)
            x = self.op("Add", [x, h])
        if dilations:
            outs = [cna(x, f"aspp.branches.{i}.0", f"aspp.branches.{i}.1", pad=0 if d == 1 else d, dil=d) for i, d in enumerate(dilations)]
            g = cna(self.op("GlobalAveragePool", [x]), "aspp.global_conv.0", "aspp.global_conv.1")
            # 1×1을 [h, w]로 늘린다 (Expand의 모양은 x의 것)
            outs.append(self.op("Expand", [g, self.op("Shape", [outs[0]])]))
            x = cna(self.op("Concat", outs, axis=1), "aspp.proj.0", "aspp.proj.1")
        x = self.conv(x, "proj")
        c = sd["lllite_conditioning1.proj.weight"].shape[0]
        flat = self.const("flat_shape", np.array([1, c, -1], np.int64), f16=False)
        x = self.op("Transpose", [self.op("Reshape", [x, flat]), ], perm=[0, 2, 1])
        self.nodes.append(H.make_node("LayerNormalization", [x, self.w("out_norm.weight"), self.w("out_norm.bias")], ["cond"], axis=-1, epsilon=1e-5))
        graph = H.make_graph(self.nodes, "lllite_encoder", [H.make_tensor_value_info("image", TP.FLOAT, [1, self.sd["lllite_conditioning1.conv1.weight"].shape[1], "h", "w"])],
                             [H.make_tensor_value_info("cond", TP.FLOAT, [1, "tokens", c])], self.inits)
        m = H.make_model(graph, opset_imports=[H.make_opsetid("", 18)], producer_name="anima-webgpu")
        m.ir_version = 9
        onnx.checker.check_model(m)
        return m


def rel(y, r):
    y, r = np.asarray(y, np.float64), np.asarray(r, np.float64)
    return 100 * float(np.sqrt(((y - r) ** 2).sum() / (r ** 2).sum()))


def convert(name, path):
    with safe_open(path, "pt") as f:
        meta = f.metadata() or {}
        sd = {k: f.get_tensor(k) for k in f.keys()}
    model = ref.AnimaLLLite(sd, meta, dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    dil = tuple(int(v) for v in meta.get("lllite.aspp_dilations", "1,2,4,8").split(",")) if any(".aspp." in k for k in sd) else ()
    mods = sorted({k.split(".")[0] for k in sd if k.startswith("lllite_dit_blocks_")})
    projs = "".join(q for q, t in TARGETS.items() if f"lllite_dit_blocks_0_{t}" in mods)
    ch = model.cond_in_channels
    # 4채널 = 인페인트(RGB + 마스크). 페이지는 마스크 자리를 0으로 지운 RGB를 넣는다(web/js/inpaint.js) → 그렇게 학습한 것만 받는다
    if len(mods) != BLOCKS * len(projs) or not (ch == 3 or (ch == 4 and model.inpaint_masked_input)):
        raise SystemExit(f"{name}: 지원하지 않는 구성 — 모듈 {len(mods)}개, projs {projs}, 입력 채널 {ch}")
    m, dim = sd[mods[0] + ".down.weight"].shape
    c = sd["lllite_conditioning1.proj.weight"].shape[0]

    enc = Enc(sd).build(dil).SerializeToString()
    open(os.path.join(a.out, f"{name}.enc.onnx"), "wb").write(enc)

    parts, fused = [], {}
    for b in range(BLOCKS):
        for q in projs:
            k = f"lllite_dit_blocks_{b}_{TARGETS[q]}."
            t = {s: sd[k + s].double() for s in ("down.weight", "down.bias", "mid.weight", "mid.bias", "cond_to_film.weight", "cond_to_film.bias", "up.weight", "up.bias", "depth_embed")}
            e = t["depth_embed"].reshape(-1)
            mc, mh = t["mid.weight"][:, :c], t["mid.weight"][:, c:]  # mid의 입력은 [조건, h] 순서
            film_b = t["cond_to_film.weight"] @ e + t["cond_to_film.bias"]
            film_b[:m] += 1  # g = 1 + γ
            T = [t["down.weight"].T, t["down.bias"], torch.cat([t["cond_to_film.weight"], mc]).T, torch.cat([film_b, mc @ e + t["mid.bias"]]), mh.T, t["up.weight"].T, t["up.bias"]]
            assert [tuple(x.shape) for x in T] == [(dim, m), (m,), (c, 3 * m), (3 * m,), (m, m), (m, dim), (dim,)]
            T = [x.contiguous().numpy().astype(np.float16) for x in T]
            assert all(np.isfinite(x).all() for x in T)
            fused[b, q] = T
            parts += [x.tobytes() for x in T]
    blob = b"".join(parts)
    open(os.path.join(a.out, f"{name}.mod.bin"), "wb").write(blob)
    info = {"version": 1, "blocks": BLOCKS, "projs": projs, "dim": dim, "mlp": m, "cond": c, "bytes": len(blob)}
    json.dump(info, open(os.path.join(a.out, f"{name}.json"), "w"))

    # ── 대조 ──
    g = torch.Generator().manual_seed(0)
    s = ort.InferenceSession(enc, providers=["CPUExecutionProvider"])
    for h, w in ((512, 512), (832, 1216)):
        # 현실적인 입력: 부드러운 면 + 선 (무작위 잡음만으로는 정규화가 실제와 다르게 돈다)
        img = torch.nn.functional.interpolate(torch.rand(1, 3, 9, 9, generator=g), size=(h, w), mode="bicubic").clamp(0, 1)
        img[:, :, h // 3 : h // 3 + 4], img[:, :, :, w // 2 : w // 2 + 4] = 0, 1
        img = img * 2 - 1
        if ch == 4:
            mask = torch.zeros(1, 1, h, w)
            mask[:, :, h // 4 : h // 2, w // 3 : w // 3 * 2] = 1
            img = torch.cat([img * (1 - mask), mask * 2 - 1], 1)
        with torch.no_grad():
            rc = model.encode_conditioning(img)
        oc = s.run(None, {"image": img.numpy()})[0]
        print(f"  {name} 인코더 {w}x{h}: 상대 오차 {rel(oc, rc):.4f}%  토큰 {oc.shape}")
    worst, share = 0, []
    x = torch.randn(1, rc.shape[1], dim, generator=g)
    silu = lambda v: v / (1 + np.exp(-v))  # noqa: E731
    for (b, q), T in fused.items():
        if b % 9:
            continue
        D, Db, F, Fb, W, U, Ub = [v.astype(np.float64) for v in T]
        with torch.no_grad():
            r = model.apply(x, rc, b, TARGETS[q], 1.0) - x
        f = rc.double().numpy() @ F + Fb
        gm, be, pc = f[..., :m], f[..., m : 2 * m], f[..., 2 * m :]
        o = silu((silu(x.double().numpy() @ D + Db) @ W + pc) * gm + be) @ U + Ub
        worst = max(worst, rel(o, r))
        share.append(float(r.norm() / x.norm()))
    print(f"  {name} 모듈: 최대 상대 오차 {worst:.4f}%  (더하는 양 |d|/|x| {min(share):.3f}~{max(share):.3f})")
    print(f"  {name}: {info}  enc {len(enc) / 2**20:.1f}MB · mod {len(blob) / 2**20:.1f}MB · 메타 {({k: v for k, v in meta.items() if 'lllite' in k})}")


os.makedirs(a.out, exist_ok=True)
for spec in a.models:
    n, f = spec.split("=", 1)
    print(n, os.path.basename(f))
    convert(n, f)

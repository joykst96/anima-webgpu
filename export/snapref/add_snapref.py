# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef — 표준(융합·샤딩된) 그래프에 snapref에 필요한 것 중 '가중치 matmul이 늘어나는 것'과
'어텐션 입력을 바꾸는 것'을 그래프 수술로 붙인다. 트레이스에 넣으면 후처리 스크립트의 구조 식별이 깨지기 때문이다
(전용 LoRA를 트레이스에 넣었을 때: fuse_attention이 q/k/v 투영으로 LoRA up을 집고, output_proj의 LoRA 가지가
융합 전 어텐션 경로를 살려 둔다. add_lora_slots는 식별 단계에서 죽는다).

전제: 원본 그래프는 export_snapref.py --no-lora --no-concat --no-kv-out (입력 pos_off·mode_vec만 늘어난 것)을
      quantize → fuse → negpip → shard (→ add_lora_slots)까지 지금 스크립트 그대로 돌린 것.

붙이는 것:
  1) 전용 LoRA 가지 — 모듈 y = proj(x) 옆에  y' = y + Σ_s lora_scale3[s] · MatMul(MatMul(x, A_s), B_s)
     s = (ref, tgt, style). A_s = down^T (K, r), B_s = (alpha/r)·up^T (r, N), fp32, <out>.snapref.bin에 둔다(+ manifest).
     모듈 식별은 add_lora_slots.identify_modules를 그대로 쓴다. 슬롯 그래프(…Ls)에 붙일 때는 슬롯이 없는 그래프로
     식별하고(--map-src) 노드 이름으로 옮긴다 — 슬롯의 matmul이 식별을 흐리지 않게.
  2) self MHA의 key/value 앞에 Concat([ref_k_i, key], axis=1) / Concat([ref_v_i, value], axis=1)
  3) 출력 kv_k_i / kv_v_i = 이어 붙이기 전의 key / value (--no-kv-out이면 생략)

ComfyUI portable 루트에서:
  python_embeded/python.exe <이 파일> --src <fns.onnx> --out <out.onnx> --adapter <snapref.safetensors> --fuse-meta <f.onnx.fuse_meta.json> [--map-src <슬롯 없는 fns.onnx>]

WebNN용 fp16 그래프(--webnn, 2026-11-29): 융합 전 어텐션이라 MHA 노드가 없다 → self-attention을 Softmax 앵커로 찾아
QK MatMul의 key 피연산자 kT (1,16,128,S)와 PV MatMul의 value 피연산자 v (1,16,S,128)에 붙인다. 참조 K/V 입력·K/V 출력도 그 레이아웃 그대로(fp16)다:
  ref_k_i (1,16,128,ref_n) · ref_v_i (1,16,ref_n,128) · kv_k_i (1,16,128,S) · kv_v_i (1,16,S,128)
전용 LoRA 가지는 타깃 MatMul의 가중치가 fp16이면 fp16으로 계산한다(--f16으로 저장한 가중치를 Cast 없이 쓴다 — 표준 그래프와 같은 .bin).
WebNN은 형상이 고정이라 참조 길이 0을 못 받는다 → 타깃용 그래프는 참조가 있을 때만 쓰고, 그때 늘 같은 값인 입력은 --const로 상수로 굳힌다
(pos_off=0 · mode_vec=0 · lora_scale3=0,1,0 — 세션을 만들 때 접힌다).
무조건 호출(CFG > 1)은 참조를 읽지 않아야 하는데 참조 길이를 0으로 줄 수 없다 → --bias-rows N: q·k 내적에 N칸을 덧붙여 참조 key를 가릴 수 있게 한다.
  q' = [q, 1 × N] · 타깃 key' = [k, 0 × N] · 참조 key(ref_k_i 입력, 128+N행)의 덧붙인 N행에 호출하는 쪽이 b/N을 넣으면 그 key의 점수에 b가 더해진다
  (조건 호출 b = 0: 레퍼런스 패스가 낸 K 그대로 — 레퍼런스용 그래프의 kv_k_i가 0행 N개를 붙인 채 나온다 / 무조건 호출 b = −30000: 내용은 아무 값).
  점수 행렬에 bias를 Add하면 스텝마다 +120ms, 덧붙이는 칸이 16의 배수가 아니면 느리다(Chrome WebNN 실측).
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from add_lora_slots import build_maps, identify_modules  # noqa: E402
import fuse_attention as fa  # noqa: E402
from snapref_wrapper import STREAMS, load_adapter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--fuse-meta", default=None, dest="fuse_meta", help="표준(융합된) 그래프에는 필수. WebNN 그래프(--webnn)는 융합 전이라 없다")
ap.add_argument("--webnn", action="store_true", help="WebNN용 fp16 그래프: 어텐션을 Softmax 앵커로 찾고 K/V를 (1,16,128,S)/(1,16,S,128) 레이아웃으로 다룬다")
ap.add_argument("--bias-rows", type=int, default=0, dest="bias_rows", help="(--webnn) 참조 key를 가릴 수 있게 q·k에 N칸을 덧붙인다(위 설명). 16의 배수")
ap.add_argument("--const", action="append", default=[], metavar="입력=값[,값…]",
                help="입력을 그 값의 상수로 굳힌다(값이 하나면 전체를 그 값으로). 예: --const pos_off=0 --const mode_vec=0 --const lora_scale3=0,1,0")
ap.add_argument("--map-src", default=None, dest="map_src")
ap.add_argument("--no-kv-out", action="store_true")
ap.add_argument("--kv-f16", action="store_true", dest="kv_f16", help="참조 K/V 입력과 K/V 출력을 fp16으로(그래프 안에서 Cast) — 쥐고 있는 K/V의 GPU 메모리를 절반으로")
ap.add_argument("--no-lora", action="store_true")
ap.add_argument("--no-concat", action="store_true", help="참조 K/V 입력을 붙이지 않는다(레퍼런스 패스 전용 그래프)")
ap.add_argument("--bin", default=None, help="전용 LoRA 가중치 파일 이름(그래프와 같은 폴더에 쓴다). 기본 <out 베이스>.snapref.bin")
ap.add_argument("--f16", action="store_true", help="전용 LoRA 가중치를 fp16으로 저장(그래프 안에서 fp32로 Cast — 세션 생성 때 접힌다). 원본이 bf16이라 값 손실 없음")
ap.add_argument("--streams", default="ref,tgt,style", help="붙일 전용 LoRA 가지. 레퍼런스 패스 전용이면 ref,style / 타깃 전용이면 tgt")
a = ap.parse_args()

assert a.webnn or a.fuse_meta, "표준 그래프에는 --fuse-meta가 필요하다"
m = onnx.load(a.src, load_external_data=False)
g = m.graph
F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16
out_dir = os.path.dirname(os.path.abspath(a.out))
bin_name = a.bin or os.path.splitext(os.path.basename(a.out))[0] + ".snapref.bin"
WT, WNP = (TensorProto.FLOAT16, np.float16) if a.f16 else (TensorProto.FLOAT, np.float32)

# ── 1) 전용 LoRA 가지 ──
n_branch, offset, entries, after = 0, 0, [], {}
if not a.no_lora:
    mg = onnx.load(a.map_src, load_external_data=False).graph if a.map_src else g
    mapping, nb, _ = identify_modules(mg, fuse_meta=a.fuse_meta)
    by_name = {n.name: n for n in g.node}
    init_dtype = {i.name: i.data_type for i in g.initializer}
    used16 = False
    ad = load_adapter(a.adapter)
    _, consumers = build_maps(g)
    g.input.append(helper.make_tensor_value_info("lora_scale3", F32, [3]))
    g.initializer.append(numpy_helper.from_array(np.array([1, 1, 1], np.int64), "snapref_split"))
    scale_names = [f"snapref_scale_{s}" for s in STREAMS]
    first = [helper.make_node("Split", ["lora_scale3", "snapref_split"], scale_names, name="snapref_scale_split", axis=0)]
    blob = open(os.path.join(out_dir, bin_name), "wb")

    def ext_init(name, arr):
        global offset
        arr = np.ascontiguousarray(arr, WNP)
        t = TensorProto()
        t.name, t.data_type = name, WT
        t.dims.extend(arr.shape)
        t.data_location = TensorProto.EXTERNAL
        for k, v in (("location", bin_name), ("offset", str(offset)), ("length", str(arr.nbytes))):
            e = t.external_data.add()
            e.key, e.value = k, v
        g.initializer.append(t)
        blob.write(arr.tobytes())
        ent = dict(name=name, offset=offset, dims=list(arr.shape))
        offset += arr.nbytes
        return ent

    for name in sorted(ad["lora"], key=lambda s: (int(s.split(".")[1]), s)):
        _, b, rest = name.split(".", 2)
        b, mod = int(b), rest.replace(".", "_")
        if b >= nb:
            continue
        node = by_name[mapping[(b, mod)].name]
        if node.op_type == "MatMulNBits":
            at = {x.name: x.i for x in node.attribute}
            K, N = at["K"], at["N"]
        x_in, y, acc, new = node.input[0], node.output[0], node.output[0], []
        want = F16 if node.op_type == "MatMul" and init_dtype.get(node.input[1]) == F16 else F32    # 가지의 계산 dtype = 타깃 프로젝션의 dtype
        for si, s in enumerate(STREAMS):
            if s not in ad["lora"][name] or s not in a.streams.split(","):
                continue
            down, up, sc = ad["lora"][name][s]
            A, B = down.numpy().T, up.numpy().T * sc                       # (K, r), (r, N)
            if node.op_type == "MatMulNBits":
                assert A.shape[0] == K and B.shape[1] == N, (name, s, A.shape, B.shape, K, N)
            key = f"snapref_b{b}_{mod}_{s}"
            eA, eB = ext_init(key + "_A", A), ext_init(key + "_B", B)
            entries.append(dict(module=name, stream=s, rank=int(A.shape[1]), A=eA, B=eB))
            wa, wb, sn = key + "_A", key + "_B", scale_names[si]
            if want == F16:
                used16, sn = True, scale_names[si] + "_f16"
            if WT != want:
                sfx = "32" if want == F32 else "16"
                wa, wb = key + "_A" + sfx, key + "_B" + sfx
                new += [helper.make_node("Cast", [key + "_A"], [wa], to=want, name=key + "_ca"), helper.make_node("Cast", [key + "_B"], [wb], to=want, name=key + "_cb")]
            new += [helper.make_node("MatMul", [x_in, wa], [key + "_xa"], name=key + "_ma"),
                    helper.make_node("MatMul", [key + "_xa", wb], [key + "_xb"], name=key + "_mb"),
                    helper.make_node("Mul", [key + "_xb", sn], [key + "_xs"], name=key + "_ms"),
                    helper.make_node("Add", [acc, key + "_xs"], [key + "_y"], name=key + "_add")]
            acc = key + "_y"
            n_branch += 1
        if not new:
            continue
        for c in consumers.get(y, []):          # 원래 출력을 쓰던 곳(슬롯 그래프면 슬롯의 Add)을 새 합으로 돌린다
            for ii, inp in enumerate(c.input):
                if inp == y:
                    c.input[ii] = acc
        after[id(node)] = new
    blob.close()
    if used16:
        first += [helper.make_node("Cast", [n], [n + "_f16"], to=F16, name=n + "_cast16") for n in scale_names]
    nodes = list(first)
    for n in g.node:
        nodes.append(n)
        nodes.extend(after.get(id(n), []))
    del g.node[:]
    g.node.extend(nodes)
    with open(a.out + ".snapref_manifest.json", "w") as f:
        json.dump(dict(bin=bin_name, dtype="float16" if a.f16 else "float32", bytes=offset, adapter=os.path.basename(a.adapter), streams=list(STREAMS), entries=entries), f)

# ── 2) 참조 K/V 이어 붙이기, 3) K/V 출력 ──
before, tail, new_in, new_out = {}, [], [], []


def webnn_self_groups(graph):
    """self-attention마다 (QK MatMul 이름, PV MatMul 이름, PV의 value 입력 번호). 슬롯 그래프는 슬롯 없는 그래프(--map-src)로 찾아 이름으로 옮긴다."""
    producer, consumers = fa.build_maps(graph)
    init_names = {i.name for i in graph.initializer}
    ctx_reach = fa.reachable_fwd(["context"], consumers, init_names)
    out, n_cross = [], 0
    for sm in graph.node:
        if sm.op_type != "Softmax":
            continue
        qk = fa.back_act_matmul(sm.input[0], producer, init_names)
        pv = fa.fwd_act_matmul(sm.output, consumers, init_names)
        if qk is None or pv is None:
            continue
        v_idx = [j for j, t in enumerate(pv.input) if not fa.comes_from_softmax(t, producer, init_names)]
        assert len(v_idx) == 1, f"PV 입력 판정 실패: {pv.name}"
        k_proj = fa.back_first_projection(qk.input[1], producer, init_names)
        if k_proj is not None and k_proj.input[0] in ctx_reach:
            n_cross += 1
        else:
            out.append((qk.name, pv.name, v_idx[0]))
    assert out and len(out) == n_cross, (len(out), n_cross)
    return out


if a.webnn:
    groups = webnn_self_groups(onnx.load(a.map_src, load_external_data=False).graph if a.map_src else g)
    by_name = {}
    for n in g.node:
        assert not n.name or n.name not in by_name, f"노드 이름 중복: {n.name}"
        by_name[n.name] = n
    producer, _ = fa.build_maps(g)
    P = a.bias_rows
    if P:
        g.initializer.extend([numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, P, 0], np.int64), "snapref_pad_k"),      # key (1,16,128,S): 행(축 2) 뒤에 P칸
                              numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 0, P], np.int64), "snapref_pad_q"),      # q (1,16,S,128): 마지막 축 뒤에 P칸
                              numpy_helper.from_array(np.array(1, np.float16), "snapref_one16"), numpy_helper.from_array(np.array(0, np.float16), "snapref_zero16")])
    for i, (qkn, pvn, v_idx) in enumerate(groups):
        qk, pv = by_name[qkn], by_name[pvn]
        kT, v = qk.input[1], pv.input[v_idx]
        chain, t = [], kT      # kT를 만든 사슬로 레이아웃을 확인한다: Reshape → Transpose → Reshape → Mul(scale) = (1, 16, head_dim, S)
        for _ in range(4):
            chain.append(producer[t].op_type)
            t = producer[t].input[0]
        assert chain == ["Mul", "Reshape", "Transpose", "Reshape"], f"kT 사슬이 예상과 다름: {chain}"
        rk, rv = f"ref_k_{i}", f"ref_v_{i}"
        if not a.no_concat:
            new_in += [helper.make_tensor_value_info(rk, F16, [1, 16, 128 + P, "ref_n"]), helper.make_tensor_value_info(rv, F16, [1, 16, "ref_n", 128])]
            k_own = kT
            if P:
                k_own, q = kT + "__pad", qk.input[0]
                before.setdefault(id(qk), []).extend([helper.make_node("Pad", [kT, "snapref_pad_k", "snapref_zero16"], [k_own], name=f"refpad_k_{i}", mode="constant"),
                                                      helper.make_node("Pad", [q, "snapref_pad_q", "snapref_one16"], [q + "__pad"], name=f"refpad_q_{i}", mode="constant")])
                qk.input[0] = q + "__pad"
            before.setdefault(id(qk), []).append(helper.make_node("Concat", [rk, k_own], [kT + "__refcat"], name=f"refcat_k_{i}", axis=-1))
            before.setdefault(id(pv), []).append(helper.make_node("Concat", [rv, v], [v + "__refcat"], name=f"refcat_v_{i}", axis=-2))
            qk.input[1], pv.input[v_idx] = kT + "__refcat", v + "__refcat"
        if not a.no_kv_out:
            k_out = helper.make_node("Pad", [kT, "snapref_pad_k", "snapref_zero16"], [f"kv_k_{i}"], name=f"kvout_k_{i}", mode="constant") if P else \
                helper.make_node("Identity", [kT], [f"kv_k_{i}"], name=f"kvout_k_{i}")
            tail += [k_out, helper.make_node("Identity", [v], [f"kv_v_{i}"], name=f"kvout_v_{i}")]
            new_out += [helper.make_tensor_value_info(f"kv_k_{i}", F16, [1, 16, 128 + P, None]), helper.make_tensor_value_info(f"kv_v_{i}", F16, [1, 16, None, 128])]
    selfs = groups
else:
    selfs = [n for n in g.node if n.op_type == "MultiHeadAttention" and n.name.startswith("mha_self_")]
    assert selfs and all(len(n.input) == 3 for n in selfs), len(selfs)
for i, n in enumerate([] if a.webnn else selfs):
    assert n.name == f"mha_self_self{i}", n.name
    k, v = n.input[1], n.input[2]
    rk, rv = f"ref_k_{i}", f"ref_v_{i}"
    if not a.no_concat:
        KT = TensorProto.FLOAT16 if a.kv_f16 else F32
        new_in += [helper.make_tensor_value_info(rk, KT, [1, "ref_n", 2048]), helper.make_tensor_value_info(rv, KT, [1, "ref_n", 2048])]
        pre, rk_in, rv_in = [], rk, rv
        if a.kv_f16:
            rk_in, rv_in = rk + "__f32", rv + "__f32"
            pre = [helper.make_node("Cast", [rk], [rk_in], to=F32, name=f"refcast_k_{i}"), helper.make_node("Cast", [rv], [rv_in], to=F32, name=f"refcast_v_{i}")]
        before[id(n)] = pre + [helper.make_node("Concat", [rk_in, k], [k + "__refcat"], name=f"refcat_k_{i}", axis=1),
                               helper.make_node("Concat", [rv_in, v], [v + "__refcat"], name=f"refcat_v_{i}", axis=1)]
        n.input[1], n.input[2] = k + "__refcat", v + "__refcat"
    if not a.no_kv_out:
        for kind, t in (("k", k), ("v", v)):
            if a.kv_f16:     # MHA 바로 앞에 둔다: 끝에 모아 두면 fp32 K/V 56개가 끝까지 살아 있다가 한꺼번에 Cast된다(레퍼런스 패스 정점 +0.8GB)
                before.setdefault(id(n), []).append(helper.make_node("Cast", [t], [f"kv_{kind}_{i}"], to=TensorProto.FLOAT16, name=f"kvout_{kind}_{i}"))
            else:
                tail.append(helper.make_node("Identity", [t], [f"kv_{kind}_{i}"], name=f"kvout_{kind}_{i}"))
            new_out.append(helper.make_tensor_value_info(f"kv_{kind}_{i}", TensorProto.FLOAT16 if a.kv_f16 else F32, [1, None, 2048]))
nodes = []
for n in g.node:
    nodes.extend(before.get(id(n), []))
    nodes.append(n)
del g.node[:]
g.node.extend(nodes + tail)
# 입력 순서를 한 묶음씩: 참조 K 전부, 그다음 V 전부
g.input.extend([x for x in new_in if x.name.startswith("ref_k_")] + [x for x in new_in if x.name.startswith("ref_v_")])
g.output.extend([x for x in new_out if x.name.startswith("kv_k_")] + [x for x in new_out if x.name.startswith("kv_v_")])
# ── 4) 늘 같은 값인 입력을 상수로 (--const) ──
for spec in a.const:
    name, vals = spec.split("=")
    vi = next(x for x in g.input if x.name == name)
    dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    assert all(dims), f"{name}: 형상이 고정이어야 한다 {dims}"
    vals = [float(x) for x in vals.split(",")]
    np_t = helper.tensor_dtype_to_np_dtype(vi.type.tensor_type.elem_type)
    arr = np.full(dims, vals[0], np_t) if len(vals) == 1 else np.array(vals, np_t).reshape(dims)
    g.input.remove(vi)
    g.initializer.append(numpy_helper.from_array(arr, name))
    print(f"[const] {name} = {vals if len(vals) > 1 else vals[0]} {dims}")
onnx.save(m, a.out)
for e in (".manifest.json", ".lora_manifest.json"):
    if os.path.exists(a.src + e):
        shutil.copyfile(a.src + e, a.out + e)
print(f"[save] {a.out}: 입력 {len(g.input)}, 출력 {len(g.output)}, 노드 {len(g.node)}, self {'attn' if a.webnn else 'MHA'} {len(selfs)}, "
      f"전용 LoRA 가지 {n_branch}개 · {bin_name} {offset / 2**20:.1f} MiB ({'fp16' if a.f16 else 'fp32'})")

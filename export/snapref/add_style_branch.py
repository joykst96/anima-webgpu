#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""SnapRef — 레퍼런스 패스용 그래프(<그래프>_srR.onnx)에 모드 전용 가지(style)를 붙인 <그래프>_srRs.onnx를 만든다.

snapref_v2s_pre1은 v2a에 style 가지만 더한 파일이다(메타데이터 frozen_from: "ref / tgt LoRA and the cs / char mode rows are v2a, bit for bit"
— 2026-12-01에 텐서 1008개가 값까지 같은 것을 확인). 가지는 레퍼런스 쪽에만 있고(branches.style.stream = "ref"), ref LoRA와 같은 모듈 224개에
ref LoRA 바로 뒤에 더해진다(combine "add"). 그래서:
  - 타깃용 그래프(_srT*)와 기존 가중치(<v2a>.tgt.bin · .ref.bin)는 그대로 쓴다.
  - 레퍼런스 패스용 그래프만 가지를 하나 더 단 변형이 필요하다. 체크포인트에서 다시 내보내지 않고 이미 만든 _srR 그래프를 고친다(가중치 샤드 무관).
    _srR의 ref 가지  y' = y + scale_ref · MatMul(MatMul(x, A_ref), B_ref)  바로 뒤에
                     y'' = y' + scale_style · MatMul(MatMul(x, A_style), B_style)  를 잇는다. scale_style = lora_scale3[2] (그래프에 이미 있는 입력).
  - 가지의 가중치는 따로 둔다(<adapter-name>.style.bin, fp16 117MiB) — style 모드를 쓰지 않는 사람은 받지 않는다.
    scale_style = 0이면 _srR과 같은 값이다(더하는 값이 0).
표준(WebGPU) · WebNN fp16 · WebNN int8(webnn_q8 --like를 거친 것) 그래프 모두 노드 이름 규칙(snapref_b<블록>_<모듈>_ref_*)으로 찾는다.

  python add_style_branch.py --adapter <snapref_v2s_pre1.safetensors> --adapter-name snapref_v2s_pre1 --assets <out>/snapref-assets <…_srR.onnx> [<…_srR.onnx> …]

그래프마다 옆에 <…>_srRs.onnx(+ .manifest.json · .lora_manifest.json · .snapref_manifest.json)를 쓴다. manifest의 bins = [ref 가중치, style 가중치].
--assets를 주면 거기에 <adapter-name>.style.bin과 <adapter-name>.json(모드 · mode_embed · 가지 정보)도 쓴다.
torch가 필요하다(어댑터 읽기) — 내보내기 환경의 파이썬으로 돌린다.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapref_wrapper import load_adapter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("graphs", nargs="+", help="레퍼런스 패스용 그래프(…_srR.onnx)")
ap.add_argument("--adapter", required=True, help="style 가지가 있는 어댑터(.safetensors, 예: snapref_v2s_pre1)")
ap.add_argument("--adapter-name", default="snapref_v2s_pre1", dest="adapter_name", help="자산 이름(<이름>.style.bin · <이름>.json)")
ap.add_argument("--branch", default="style")
ap.add_argument("--assets", default=None, help="어댑터 자산 폴더(<out>/snapref-assets). 주면 .style.bin과 .json을 쓴다")
ap.add_argument("--ref-bin", default=None, dest="ref_bin", help="배포한 ref 가중치(<v2a>.ref.bin). 주면 이 어댑터의 ref 가중치와 바이트까지 같은지 확인한다")
a = ap.parse_args()

BR = a.branch
ad = load_adapter(a.adapter)
spec = (ad["meta"].get("branches") or {}).get(BR)
assert spec and spec.get("stream") == "ref" and spec.get("combine", "add") == "add", f"이 어댑터에는 레퍼런스 쪽 '{BR}' 가지가 없음: {spec}"
bin_name = f"{a.adapter_name}.{BR}.bin"
order = sorted(ad["lora"], key=lambda s: (int(s.split(".")[1]), s))      # add_snapref.py와 같은 순서


def blob_of(stream):
    """그 가지의 가중치를 add_snapref.py --f16과 같은 배치로: 모듈 순서대로 A = down^T (K, r), B = (alpha/r)·up^T (r, N), fp16."""
    parts, entries, off = [], [], 0
    for name in order:
        if stream not in ad["lora"][name]:
            continue
        down, up, sc = ad["lora"][name][stream]
        _, b, rest = name.split(".", 2)
        key = f"snapref_b{int(b)}_{rest.replace('.', '_')}_{stream}"
        ent = dict(module=name, stream=stream, rank=int(down.shape[0]))
        for tag, arr in (("A", down.numpy().T), ("B", up.numpy().T * sc)):
            arr = np.ascontiguousarray(arr, np.float16)
            ent[tag] = dict(name=f"{key}_{tag}", offset=off, dims=list(arr.shape))
            parts.append(arr.tobytes())
            off += arr.nbytes
        entries.append(ent)
    return b"".join(parts), entries


blob, entries = blob_of(BR)
assert entries, f"'{BR}' 가지의 가중치가 없음"
by_key = {e["A"]["name"][:-2]: e for e in entries}       # snapref_b0_self_attn_q_proj_style -> entry
print(f"[style] {bin_name}: 모듈 {len(entries)}개, {len(blob) / 2**20:.1f} MiB, sha1 {hashlib.sha1(blob).hexdigest()}")
if a.ref_bin:
    ref_blob, _ = blob_of("ref")
    same = hashlib.sha1(ref_blob).hexdigest() == hashlib.sha1(open(a.ref_bin, "rb").read()).hexdigest()
    print(f"[check] 이 어댑터의 ref 가중치 vs {os.path.basename(a.ref_bin)}: {'같다' if same else '다르다'}")
    assert same, "ref 가중치가 배포한 것과 다르다 — 이 어댑터로는 기존 _srR 그래프에 가지만 붙일 수 없다"
if a.assets:
    os.makedirs(a.assets, exist_ok=True)
    with open(os.path.join(a.assets, bin_name), "wb") as f:
        f.write(blob)
    with open(os.path.join(a.assets, a.adapter_name + ".json"), "w") as f:
        # branches: 그 모드를 쓰는 레퍼런스 패스는 가지가 붙은 그래프(<그래프>_srRs.onnx)로 돌아야 한다 — 페이지(snapref.js)가 읽는다
        json.dump(dict(format="anima_ref_kv/1", name=a.adapter_name, modes=ad["modes"], ref_t=ad["ref_t"],
                       streams=sorted({s for v in ad["lora"].values() for s in v}),
                       branches={BR: dict(modes=list(spec.get("modes") or []), bin=bin_name)},
                       mode_embed=[[float(x) for x in row] for row in ad["mode_embed"]]), f)
    print(f"[assets] {a.assets}: {bin_name} · {a.adapter_name}.json (모드 {ad['modes']})")

F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16
for src in a.graphs:
    assert src.endswith("_srR.onnx"), src
    out = src[:-len("_srR.onnx")] + "_srRs.onnx"
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    sm = json.load(open(src + ".snapref_manifest.json"))
    by_name = {n.name: n for n in g.node}
    init = {i.name: i for i in g.initializer}
    outputs = {o for n in g.node for o in n.output}
    assert not any(n.name.endswith(f"_{BR}_add") for n in g.node), f"{src}: 이미 '{BR}' 가지가 있음"
    after, done = {}, 0
    for e in sm["entries"]:
        if e["stream"] != "ref":
            continue
        rkey = e["A"]["name"][:-2]                         # snapref_b0_…_ref
        skey = rkey[:-len("ref")] + BR
        se = by_key.get(skey)
        if se is None:
            continue
        ma, ms, add = by_name[rkey + "_ma"], by_name[rkey + "_ms"], by_name[rkey + "_add"]
        x_in, wa_ref, sn_ref, y_ref = ma.input[0], ma.input[1], ms.input[1], add.output[0]
        assert init[rkey + "_A"].data_type == F16, "ref 가중치가 fp16(--f16)인 그래프만 다룬다"
        assert list(init[rkey + "_A"].dims) == [se["A"]["dims"][0], e["rank"]] and se["B"]["dims"][1] == list(init[rkey + "_B"].dims)[1], (rkey, se)
        sn = sn_ref.replace("snapref_scale_ref", f"snapref_scale_{BR}")
        assert sn != sn_ref and sn in outputs, (sn_ref, sn)
        new = []
        for tag in ("A", "B"):                             # 가중치: style.bin의 외부 초기값
            t = TensorProto()
            t.name, t.data_type = f"{skey}_{tag}", F16
            t.dims.extend(se[tag]["dims"])
            t.data_location = TensorProto.EXTERNAL
            for k, v in (("location", bin_name), ("offset", str(se[tag]["offset"])), ("length", str(int(np.prod(se[tag]["dims"])) * 2))):
                x = t.external_data.add()
                x.key, x.value = k, v
            g.initializer.append(t)
        wa, wb = skey + "_A", skey + "_B"
        if wa_ref != rkey + "_A":                          # ref 가지가 가중치를 Cast해 쓴다(표준 그래프: fp32 계산) — 같은 dtype으로
            sfx = wa_ref[len(rkey + "_A"):]
            assert sfx in ("32", "16"), wa_ref
            to = F32 if sfx == "32" else F16
            wa, wb = skey + "_A" + sfx, skey + "_B" + sfx
            new += [helper.make_node("Cast", [skey + "_A"], [wa], to=to, name=skey + "_ca"), helper.make_node("Cast", [skey + "_B"], [wb], to=to, name=skey + "_cb")]
        new += [helper.make_node("MatMul", [x_in, wa], [skey + "_xa"], name=skey + "_ma"),
                helper.make_node("MatMul", [skey + "_xa", wb], [skey + "_xb"], name=skey + "_mb"),
                helper.make_node("Mul", [skey + "_xb", sn], [skey + "_xs"], name=skey + "_ms"),
                helper.make_node("Add", [y_ref, skey + "_xs"], [skey + "_y"], name=skey + "_add")]
        for c in g.node:                                   # ref 가지의 합을 쓰던 곳을 새 합으로 돌린다
            for ii, inp in enumerate(c.input):
                if inp == y_ref:
                    c.input[ii] = skey + "_y"
        assert not any(o.name == y_ref for o in g.output)
        after[id(add)] = new
        done += 1
    assert done == len(entries), f"{src}: ref 가지 {done}개에만 붙음(가지 모듈 {len(entries)}개)"
    nodes = []
    for n in g.node:
        nodes.append(n)
        nodes.extend(after.get(id(n), []))
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, out)
    for e in (".manifest.json", ".lora_manifest.json"):
        if os.path.exists(src + e):
            shutil.copyfile(src + e, out + e)
    with open(out + ".snapref_manifest.json", "w") as f:
        json.dump(dict(sm, bins=[sm["bin"], bin_name], adapter=os.path.basename(a.adapter),
                       branch={BR: dict(bin=bin_name, dtype="float16", bytes=len(blob), entries=entries)}), f)
    print(f"[save] {os.path.basename(out)}: 노드 {len(g.node)}, '{BR}' 가지 {done}개 · {bin_name}")

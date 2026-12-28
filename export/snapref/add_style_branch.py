#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""SnapRef — 이미 만든 SnapRef 그래프에 모드 전용 가지(어댑터의 anima_ref_kv.branch.<가지>)를 붙인 변형을 만든다. 체크포인트 없이 그래프만 고친다.

가지는 자기 stream의 LoRA 바로 뒤에 더해진다(원본 노드 _Adapter.install: combine "add"):
  ref 쪽 가지(v2s · v3의 style, v3의 duo_ref)  레퍼런스 패스용 그래프  <…>_srR.onnx  → <…>_srR<접미>.onnx   (style → _srRs, duo_ref → _srRd)
  tgt 쪽 가지(v3의 duo_tgt)                    타깃용 그래프            <…>_srT.onnx · _srTb.onnx → <…>_srTd.onnx · _srTbd.onnx
그 stream의 가지  y' = y + scale_s · MatMul(MatMul(x, A_s), B_s)  (s = ref / tgt) 바로 뒤에
                 y'' = y' + scale_b · MatMul(MatMul(x, A_b), B_b)  를 잇는다. scale_b = lora_scale3[2] — 셋째 칸("style")은 '지금 모드의 가지' 칸이다.
  - 레퍼런스 패스: lora_scale3 = (1, 0, 가지를 타는 모드면 1). 타깃: (0, 1, 참조를 읽는 호출이면 1) — tgt 쪽 가지는 참조를 읽는 호출에만 걸린다(원본 reads_ref).
  - scale_b = 0이면 원래 그래프와 같은 값이다(더하는 값이 0).
  - WebNN 타깃용 그래프는 lora_scale3이 상수로 굳어 있다(add_snapref.py --const) — tgt 쪽 가지를 붙일 때는 그것을 다시 입력으로 돌린다
    (세션 하나로 조건 · 무조건 호출을 도는 _srTb에서 호출마다 다른 값을 줘야 한다. 표준 커널은 원래 입력이다).
  - 가지의 가중치는 따로 둔다(<adapter-name>.<가지>.bin, fp16) — 그 모드를 쓰지 않는 사람은 받지 않는다.
표준(WebGPU) · WebNN fp16 · WebNN int8(webnn_q8 --like를 거친 것) 그래프 모두 노드 이름 규칙(snapref_b<블록>_<모듈>_<stream>_*)으로 찾는다.
뒤 단계(표준 '빠르게'의 fp16_zones · WebNN int8의 webnn_q8 --like · Spectrum의 spectrum_split)는 가지를 붙인 그래프에서 다시 만드는 것이 기본이다(build_snapref.py).

  python add_style_branch.py --adapter <어댑터.safetensors> --adapter-name <이름> --branch style|duo_ref|duo_tgt --assets <out>/snapref-assets <그래프> [<그래프> …]

그래프마다 옆에 새 그래프(+ .manifest.json · .lora_manifest.json · .snapref_manifest.json)를 쓴다. manifest의 bins = [stream 가중치, 가지 가중치].
--assets를 주면 거기에 <adapter-name>.<가지>.bin과 <adapter-name>.json(모드 · mode_embed · 가지 정보 — 있던 json의 가지 정보에 더한다)도 쓴다.
--stream-bin(예전 이름 --ref-bin)은 이 어댑터의 stream 가중치가 그래프가 부르는 .ref.bin / .tgt.bin과 바이트까지 같은지 확인한다 — 다르면 멈춘다.
torch가 필요하다(어댑터 읽기) — 내보내기 환경의 파이썬으로 돌린다.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapref_wrapper import load_adapter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("graphs", nargs="+", help="ref 쪽 가지: 레퍼런스 패스용 그래프(…_srR.onnx) / tgt 쪽 가지: 타깃용 그래프(…_srT.onnx · …_srTb.onnx)")
ap.add_argument("--adapter", required=True, help="가지가 있는 어댑터(.safetensors, 예: snapref_v2s_pre1 · snapref_v3)")
ap.add_argument("--adapter-name", default="snapref_v2s_pre1", dest="adapter_name", help="자산 이름(<이름>.<가지>.bin · <이름>.json)")
ap.add_argument("--branch", default="style", help="가지 이름(style · duo_ref · duo_tgt)")
ap.add_argument("--suffix", default=None, help="새 그래프 이름에 붙일 글자(기본: 가지가 도는 첫 모드의 첫 글자 — style → s, duo → d)")
ap.add_argument("--assets", default=None, help="어댑터 자산 폴더(<out>/snapref-assets). 주면 .<가지>.bin과 .json을 쓴다")
ap.add_argument("--stream-bin", "--ref-bin", default=None, dest="stream_bin",
                help="그래프가 부르는 stream 가중치(<이름>.ref.bin / .tgt.bin). 주면 이 어댑터의 그 가중치와 바이트까지 같은지 확인한다")
a = ap.parse_args()

BR = a.branch
ad = load_adapter(a.adapter)
spec = (ad["meta"].get("branches") or {}).get(BR)
assert spec and spec.get("stream") in ("ref", "tgt") and spec.get("combine", "add") == "add", f"이 어댑터에는 '{BR}' 가지가 없음: {spec}"
ST = spec["stream"]                       # 가지가 붙는 stream: ref = 레퍼런스 패스용 그래프, tgt = 타깃용 그래프
SFX = a.suffix or (spec.get("modes") or [BR])[0][0]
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
by_key = {e["A"]["name"][:-2]: e for e in entries}       # snapref_b0_self_attn_q_proj_duo_tgt -> entry
print(f"[branch] {bin_name}: {ST} 쪽, 모듈 {len(entries)}개, {len(blob) / 2**20:.1f} MiB, sha1 {hashlib.sha1(blob).hexdigest()}")
if a.stream_bin:
    st_blob, _ = blob_of(ST)
    same = hashlib.sha1(st_blob).hexdigest() == hashlib.sha1(open(a.stream_bin, "rb").read()).hexdigest()
    print(f"[check] 이 어댑터의 {ST} 가중치 vs {os.path.basename(a.stream_bin)}: {'같다' if same else '다르다'}")
    assert same, f"{ST} 가중치가 그래프가 부르는 것과 다르다 — 이 어댑터로는 그 그래프에 가지만 붙일 수 없다"
if a.assets:
    os.makedirs(a.assets, exist_ok=True)
    with open(os.path.join(a.assets, bin_name), "wb") as f:
        f.write(blob)
    jpath = os.path.join(a.assets, a.adapter_name + ".json")
    old = json.load(open(jpath)) if os.path.exists(jpath) else {}
    # branches: 그 모드를 쓰는 패스는 가지가 붙은 그래프(stream ref → <그래프>_srR<접미>, tgt → <그래프>_srT<접미>)로 돌아야 한다 — 페이지(snapref.js)가 읽는다.
    # 같은 이름의 json이 있으면 다른 가지 정보는 남긴다(가지마다 이 스크립트를 한 번씩 돈다)
    br = {k: v for k, v in (old.get("branches") or {}).items() if k in ad["branches"]} if old.get("name") == a.adapter_name else {}
    br[BR] = dict(stream=ST, modes=list(spec.get("modes") or []), bin=bin_name, suffix=SFX)
    # layout(가중치 배치표 — build_snapref.py)이 있던 json이면 이 가지의 배치도 더한다(페이지가 그래프 manifest의 entries와 대조한다)
    lay = old.get("layout") if old.get("name") == a.adapter_name else None
    if lay is not None:
        lay[BR] = [dict(module=e["module"], rank=e["rank"], A=dict(offset=e["A"]["offset"], dims=e["A"]["dims"]),
                        B=dict(offset=e["B"]["offset"], dims=e["B"]["dims"])) for e in entries]
    with open(jpath, "w") as f:
        json.dump(dict(format="anima_ref_kv/1", name=a.adapter_name, modes=ad["modes"], ref_t=ad["ref_t"],
                       streams=sorted({s for v in ad["lora"].values() for s in v}),
                       branches=dict(sorted(br.items(), key=lambda kv: list(ad["branches"]).index(kv[0]))),
                       **({"layout": lay} if lay is not None else {}),
                       mode_embed=[[float(x) for x in row] for row in ad["mode_embed"]]), f)
    print(f"[assets] {a.assets}: {bin_name} · {a.adapter_name}.json (모드 {ad['modes']}, 가지 {list(br)})")

F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16
# 배포한 표준 그래프의 NegPip 새 꼴은 별명 <…>_srT_k.onnx · _srR_k.onnx이고 곁파일은 원래 이름(<…>_srT.onnx.*.json)에 있다(model-files.js ditGraphNames).
# 거기서 붙이면 별명을 떼어 <…>_srTd.onnx · _srRd.onnx로 낸다 — 처음 생기는 이름이라 원래 이름이 곧 새 꼴이다. WebNN(<…>_wnndk_srT.onnx)은 k가 이름 가운데라 그대로.
SRC_RE = re.compile(r"_srR(_k)?\.onnx$" if ST == "ref" else r"_srTb?(_k)?\.onnx$")
for src in a.graphs:
    mt = SRC_RE.search(src)
    assert mt, f"{src}: {ST} 쪽 가지는 {'_srR' if ST == 'ref' else '_srT · _srTb'} 그래프에 붙인다"
    side = src[:mt.start(1)] + ".onnx" if mt.group(1) else src   # 곁파일을 읽을 이름
    out = side[:-len(".onnx")] + SFX + ".onnx"
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    sm = json.load(open(side + ".snapref_manifest.json"))
    by_name = {n.name: n for n in g.node}
    init = {i.name: i for i in g.initializer}
    outputs = {o for n in g.node for o in n.output}
    assert not any(n.name.endswith(f"_{BR}_add") for n in g.node), f"{src}: 이미 '{BR}' 가지가 있음"
    unconst = False
    if "lora_scale3" in init:                              # WebNN 타깃용: 상수로 굳힌 스케일을 입력으로 돌린다(호출마다 가지 칸이 다르다)
        assert ST == "tgt", f"{src}: 레퍼런스 패스용 그래프인데 lora_scale3이 상수"
        g.initializer.remove(init.pop("lora_scale3"))
        g.input.append(helper.make_tensor_value_info("lora_scale3", F32, [3]))
        unconst = True
    after, done = {}, 0
    for e in sm["entries"]:
        if e["stream"] != ST:
            continue
        rkey = e["A"]["name"][:-2]                         # snapref_b0_…_ref / _tgt
        skey = rkey[:-len(ST)] + BR
        se = by_key.get(skey)
        if se is None:
            continue
        ma, ms, add = by_name[rkey + "_ma"], by_name[rkey + "_ms"], by_name[rkey + "_add"]
        x_in, wa_ref, sn_ref, y_ref = ma.input[0], ma.input[1], ms.input[1], add.output[0]
        assert init[rkey + "_A"].data_type == F16, f"{ST} 가중치가 fp16(--f16)인 그래프만 다룬다"
        assert list(init[rkey + "_A"].dims) == [se["A"]["dims"][0], e["rank"]] and se["B"]["dims"][1] == list(init[rkey + "_B"].dims)[1], (rkey, se)
        sn = sn_ref.replace(f"snapref_scale_{ST}", "snapref_scale_style")     # 셋째 칸 = 가지 칸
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
        if wa_ref != rkey + "_A":                          # stream 가지가 가중치를 Cast해 쓴다(표준 그래프: fp32 계산) — 같은 dtype으로
            sfx = wa_ref[len(rkey + "_A"):]
            assert sfx in ("32", "16"), wa_ref
            to = F32 if sfx == "32" else F16
            wa, wb = skey + "_A" + sfx, skey + "_B" + sfx
            new += [helper.make_node("Cast", [skey + "_A"], [wa], to=to, name=skey + "_ca"), helper.make_node("Cast", [skey + "_B"], [wb], to=to, name=skey + "_cb")]
        new += [helper.make_node("MatMul", [x_in, wa], [skey + "_xa"], name=skey + "_ma"),
                helper.make_node("MatMul", [skey + "_xa", wb], [skey + "_xb"], name=skey + "_mb"),
                helper.make_node("Mul", [skey + "_xb", sn], [skey + "_xs"], name=skey + "_ms"),
                helper.make_node("Add", [y_ref, skey + "_xs"], [skey + "_y"], name=skey + "_add")]
        for c in g.node:                                   # stream 가지의 합을 쓰던 곳을 새 합으로 돌린다
            for ii, inp in enumerate(c.input):
                if inp == y_ref:
                    c.input[ii] = skey + "_y"
        assert not any(o.name == y_ref for o in g.output)
        after[id(add)] = new
        done += 1
    assert done == len(entries), f"{src}: {ST} 가지 {done}개에만 붙음(가지 모듈 {len(entries)}개)"
    nodes = []
    for n in g.node:
        nodes.append(n)
        nodes.extend(after.get(id(n), []))
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, out)
    for e in (".manifest.json", ".lora_manifest.json"):
        if os.path.exists(side + e):
            shutil.copyfile(side + e, out + e)
    with open(out + ".snapref_manifest.json", "w") as f:
        json.dump(dict(sm, bins=[sm["bin"], bin_name], adapter=os.path.basename(a.adapter),
                       branch={BR: dict(bin=bin_name, dtype="float16", bytes=len(blob), entries=entries)}), f)
    print(f"[save] {os.path.basename(out)}: 노드 {len(g.node)}, '{BR}' 가지 {done}개 · {bin_name}{' · lora_scale3을 입력으로' if unconst else ''}")

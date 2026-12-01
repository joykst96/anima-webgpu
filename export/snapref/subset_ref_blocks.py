#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""SnapRef — WebNN 타깃용 그래프(<그래프>_srT.onnx · _srTb.onnx · 그 _sp 변형)에서 **일부 블록만 참조를 읽는** 변형을 만든다.

왜: 캐릭터(생김새 · 옷)는 블록 28개 가운데 14~20이 나른다 — 그 밖의 블록에서는 참조를 읽지 않아도 같은 캐릭터가 나오고, 읽는 시간은 블록 수에 비례한다
(페이지의 '캐릭터' 모드 — web/js/snapref-state.js READ_BLOCKS). 표준 커널은 읽지 않을 블록에 참조 길이 0을 주면 되지만,
WebNN은 참조 토큰 수(ref_n)가 모든 블록 공용인 고정 형상이라 그럴 수 없다 → 읽지 않을 블록의 이어 붙이기(refcat_k_i · refcat_v_i)를 걷어내고
그 블록의 입력(ref_k_i · ref_v_i)을 없앤 그래프를 따로 둔다. 남긴 블록은 그대로다(원래 그래프의 나머지 블록에 길이 0을 준 것과 비트까지 같은 값).

  python subset_ref_blocks.py --blocks 14-20 <…_srT.onnx> [<…_srT_sp.onnx> <…_srTb.onnx> <…_srTb_sp.onnx> …]

그래프마다 옆에 <…>_srT_b14-20[_sp].onnx · <…>_srTb_b14-20[_sp].onnx를 쓴다. 체크포인트가 필요 없다 — 이미 배포한 그래프에 그대로 돌리면 된다.
곁파일(.manifest.json 등)은 만들지 않는다. 페이지가 본 그래프(<…>_srT.onnx)의 것을 같이 쓴다(가중치 · 전용 LoRA bin이 같다).
build_snapref.py가 WebNN 그래프를 만든 뒤 이것을 부른다 — 범위는 페이지의 READ_BLOCKS(web/js/snapref-state.js)에서 읽어 넘긴다(페이지가 파일 이름의 범위로 찾는다).
"""
import argparse
import os
import re

import onnx

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--blocks", required=True, help="참조를 읽을 블록 범위 '첫-끝' (예: 14-20)")
ap.add_argument("graphs", nargs="+", help="WebNN 타깃용 그래프 (…_srT.onnx · …_srTb.onnx · …_sp.onnx)")
a = ap.parse_args()
lo, hi = (int(x) for x in a.blocks.split("-"))
assert 0 <= lo <= hi, a.blocks

for src in a.graphs:
    mm = re.search(r"(_srTb?)((?:_sp)?\.onnx)$", src)
    assert mm, f"{src}: WebNN 타깃용 그래프(_srT · _srTb · _sp)가 아님"
    out = src[: mm.start()] + mm.group(1) + f"_b{lo}-{hi}" + mm.group(2)
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    by = {n.name: n for n in g.node}
    drop, gone, i = set(), set(), 0
    while f"refcat_k_{i}" in by:
        if not lo <= i <= hi:
            for c in (by[f"refcat_k_{i}"], by[f"refcat_v_{i}"]):
                ref, tgt = c.input                     # Concat([참조, 타깃])
                assert c.op_type == "Concat" and ref in (f"ref_k_{i}", f"ref_v_{i}"), (c.name, list(c.input))
                for n in g.node:                        # 이어 붙인 것을 읽던 곳이 타깃 것을 그대로 읽게
                    for j, t in enumerate(n.input):
                        if t == c.output[0]:
                            n.input[j] = tgt
                drop.add(c.name)
                gone.add(ref)
        i += 1
    assert i, f"{src}: 참조 이어 붙이기(refcat_k_*)가 없음 — 표준 커널 그래프에는 쓰지 않는다(참조 길이 0을 주면 된다)"
    assert hi < i, f"{src}: 블록이 {i}개뿐 ({a.blocks})"
    nodes = [n for n in g.node if n.name not in drop]
    del g.node[:]
    g.node.extend(nodes)
    ins = [x for x in g.input if x.name not in gone]
    del g.input[:]
    g.input.extend(ins)
    onnx.save(m, out)
    left = sorted(int(x.name.split("_")[2]) for x in g.input if x.name.startswith("ref_k_"))
    assert left == list(range(lo, hi + 1)), left
    print(f"[save] {os.path.basename(out)}: 참조를 읽는 블록 {lo}~{hi} ({len(left)}개), 걷어낸 Concat {len(drop)}개")

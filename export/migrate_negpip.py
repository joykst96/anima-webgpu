#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""이미 만든(배포한) DiT 그래프를 새 NegPip 형태로 옮긴다 — 체크포인트도 가중치도 필요 없다(그래프만 읽고 쓴다).

2026-12-01에 두 가지가 바뀌었다:
  1. NegPip 입력이 부호(negpip_mask) 하나에서 value용 context(context_v)로 바뀌었다 — add_negpip.py 머리말.
  2. cross-attention 패딩 압축(xattn_compact.py, <그래프>_x.onnx)을 없앴다. '빠르게' 그래프(<그래프>_f16.onnx)는 그 위에 만들던 것이라
     압축 입력이 없는 그래프에서 다시 만든다.
서버는 .onnx를 1년 immutable로 캐시시키므로 같은 이름으로 덮어쓸 수 없다 → 새 형태의 그래프는 이름에 k를 붙인 **별칭**으로 둔다
(가중치 샤드 · 곁파일 · 배포 구성의 그래프 이름은 그대로다. 페이지가 별칭을 먼저 찾고, 없으면 원래 이름으로 간다 — web/js/model-files.js):

  표준 커널   <b>.onnx            →  <b>_k.onnx          ('표준' 정밀도. <b> = <stem>_q8a4fns | <stem>_q8a4fnLs)
              <b>_x.onnx          →  (없앰)
              <b>_f16.onnx        →  <b>_k_f16.onnx      (<b>_k.onnx에 fp16_zones.py --fast)
              <b>_srT.onnx        →  <b>_srT_k.onnx · <b>_srT_k_f16.onnx        (_srT_x는 없앰)
              <b>_srR.onnx · _srRs.onnx  →  <b>_srR_k.onnx · <b>_srRs_k.onnx
  WebNN       <b>_wnndn….onnx     →  <b>_wnndk….onnx     (n → k. _sp · _srT · _srTb · _srR · _srRs · _b14-20 등 뒤 접미사는 그대로)
              <b>_wnndrn….onnx    →  <b>_wnndrk….onnx
              곁파일(.manifest.json · .lora_manifest.json · .snapref_manifest.json)도 새 이름으로 복사한다(페이지가 고른 그래프 이름으로 찾는다)
  NegPip 입력이 없는 WebNN 그래프(<b>_wnnd.onnx 등)와 머리는 그대로 쓴다.

  python export/migrate_negpip.py --src <옛 그래프 폴더> --out <새 그래프를 둘 폴더(같은 폴더여도 된다)> [--match <stem 접두>]

새로 빌드하는 모델(build_dit.bat · build_webnn.bat · build_snapref.py)은 처음부터 새 형태라 별칭이 필요 없다.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

import onnx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from add_negpip import SIDE_FILES, convert_from_mask  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--match", default="", help="이 접두로 시작하는 그래프만 (예: animav10_dit_turbo32)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def new_name(name):
    """옛 그래프 파일 이름 → 새 별칭. 다시 만들 것(_x · _f16)은 None."""
    stem = name[:-len(".onnx")]
    if re.search(r"_wnndr?n(_|$)", stem):
        return re.sub(r"(_wnndr?)n(_|$)", r"\1k\2", stem, count=1) + ".onnx"
    if re.search(r"_wnnd", stem):
        raise AssertionError(name)          # NegPip 입력이 있는 WebNN 그래프는 n 변형뿐이다
    if stem.endswith(("_x", "_f16")):
        return None
    return stem + "_k.onnx"


made, skipped, std_for_f16 = [], [], []
for src in sorted(glob.glob(os.path.join(glob.escape(a.src), a.match + "*.onnx"))):
    name = os.path.basename(src)
    if re.search(r"_k(_f16)?\.onnx$|_wnndr?k(_|\.)", name):
        continue                            # 이미 새 형태
    m = onnx.load(src, load_external_data=False)
    if not any(i.name == "negpip_mask" for i in m.graph.input):
        continue                            # NegPip 입력이 없는 그래프 — 그대로 쓴다
    dst_name = new_name(name)
    if dst_name is None:
        skipped.append(name)
        continue
    convert_from_mask(m.graph, "context", "negpip_mask")
    dst = os.path.join(a.out, dst_name)
    onnx.save_model(m, dst)
    made.append(dst_name)
    if "_wnnd" in name:
        for e in SIDE_FILES:
            if os.path.exists(src + e):
                shutil.copyfile(src + e, dst + e)
    elif re.search(r"_q8a4fnL?s(_srT)?\.onnx$", name):
        std_for_f16.append(dst)             # '빠르게' 그래프를 다시 만들 것: 본 그래프와 참조 이미지 타깃용
for dst in std_for_f16:
    f16 = dst[:-len(".onnx")] + "_f16.onnx"
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "fp16_zones.py"), dst, f16, "--fast"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        sys.exit(f"fp16_zones.py {dst}: 실패\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    made.append(os.path.basename(f16))
print(f"[migrate] 새 형태 {len(made)}개 → {a.out}  (다시 만들어 건너뛴 옛 _x · _f16 {len(skipped)}개)")
for kind, pat in (("표준", r"_q8a4fnL?s(_sr[TR]s?)?_k(_f16)?\.onnx$"), ("WebNN fp16", r"_wnndk"), ("WebNN int8", r"_wnndrk")):
    print(f"   {kind}: {sum(1 for n in made if re.search(pat, n))}개")

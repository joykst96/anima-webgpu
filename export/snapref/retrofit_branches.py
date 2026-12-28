"""SnapRef — 이미 배포한 SnapRef 그래프에 어댑터의 모드 전용 가지를 붙인 변형(_srRd · _srTd · _srTbd …)을 만든다. 체크포인트가 없어도 된다.

build_snapref.py의 '어댑터의 모드 전용 가지' 단계와 같은 순서를 배포 폴더의 그래프에 그대로 돈다:
  ref 쪽 가지(duo_ref · style)  레퍼런스 패스용  <…>_srR → <…>_srR<접미>                     (표준 · WebNN fp16 · WebNN int8 전부)
  tgt 쪽 가지(duo_tgt)          타깃용          표준 <…>_srT → _srTd → fp16_zones --fast → _srTd_f16
                                               WebNN fp16 <…>_wnnd*_srT · _srTb → …d → webnn_q8 --like 원본의 int8 짝(int8 …_wnndr*_…d) → spectrum_split(_sp)
고르는 원본은 페이지가 고르는 것과 같다(model-files.js · webnn-dit.js): 표준은 별명 _k(NegPip 새 꼴)가 있으면 그것, WebNN NegPip은 k → n.
NegPip 입력이 없는 WebNN 그래프(<…>_wnnd_ · _wnndr_)도 빌드와 같이 만든다. 일부 블록만 읽는 변형(_b14-20)은 만들지 않는다.
산출물은 원본 옆(--dit)에 쓴다 — 외부 가중치(샤드 · <어댑터>.*.bin)를 이름으로 부르므로 같은 폴더여야 돈다.

  python retrofit_branches.py --dit out-local/dit --stem animav10_dit_turbo32 [--stem …] \\
      --adapter snapref_v3.safetensors --adapter-name snapref_v3 --bins <out>/snapref-assets [--branch duo_ref --branch duo_tgt]
--bins: 이 어댑터의 <이름>.ref.bin · .tgt.bin이 있는 폴더. 가지를 붙이기 전에 어댑터의 stream 가중치와 바이트까지 같은지 확인한다(add_style_branch --stream-bin).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.normpath(os.path.join(HERE, ".."))
WN = os.path.join(EX, "webnn")
PY = sys.executable
BRANCH = os.path.join(HERE, "add_style_branch.py")

ap = argparse.ArgumentParser()
ap.add_argument("--dit", required=True, help="배포한 dit 폴더(로컬 사본, 예: out-local/dit)")
ap.add_argument("--stem", action="append", required=True, help="모델 이름(<stem>_q8a4fns.onnx의 <stem>), 여러 번 줄 수 있다")
ap.add_argument("--adapter", required=True)
ap.add_argument("--adapter-name", required=True, dest="adapter_name")
ap.add_argument("--bins", required=True, help="<어댑터 이름>.ref.bin · .tgt.bin이 있는 폴더")
ap.add_argument("--branch", action="append", default=None, help="붙일 가지(기본: 어댑터의 가지 중 duo_ref · duo_tgt)")
a = ap.parse_args()

sys.path.insert(0, HERE)
from snapref_wrapper import load_adapter  # noqa: E402

ad = load_adapter(a.adapter)
branches = a.branch or [b for b in ad["branches"] if b in ("duo_ref", "duo_tgt")]
assert branches and all(b in ad["branches"] for b in branches), f"어댑터의 가지 {list(ad['branches'])}, 고른 것 {branches}"


def run(script, *args, isolated=False):
    cmd = [PY] + (["-I"] if isolated else ["-u"]) + [script] + [str(x) for x in args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1"))
    if r.returncode:
        sys.exit(f"[실패] {os.path.basename(script)} {' '.join(str(x) for x in args)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    for line in r.stdout.splitlines():
        if line.startswith(("[save]", "[check]", "[webnn_q8", "[sanity]", "[branch]")):
            print("   " + line[:200])


def first(*names):
    return next((n for n in names if os.path.exists(n)), None)


def side_files(src, dst, exts=(".manifest.json", ".lora_manifest.json", ".snapref_manifest.json")):
    for e in exts:
        if os.path.exists(src + e):
            shutil.copyfile(src + e, dst + e)


def out_name(src, sfx):
    """add_style_branch.py와 같은 이름 규칙: 표준 별명 _k는 떼고 접미를 붙인다."""
    return re.sub(r"(_sr(?:R|Tb?))(?:_k)?\.onnx$", lambda m: m.group(1) + sfx + ".onnx", src)


made = []
for stem in a.stem:
    base = os.path.join(a.dit, stem)
    for slot in ("_q8a4fns", "_q8a4fnLs"):
        P = base + slot
        if not first(P + "_srT_k.onnx", P + "_srT.onnx"):
            continue
        print(f"=== {os.path.basename(P)}")
        ref_src = [first(P + "_srR_k.onnx", P + "_srR.onnx")]
        for w in ("_wnnd", "_wnndr"):
            ref_src += [first(f"{P}{w}_srR.onnx"), first(f"{P}{w}k_srR.onnx", f"{P}{w}n_srR.onnx")]
        tgt_std = first(P + "_srT_k.onnx", P + "_srT.onnx")
        tgt_wnn = []
        for x in ("_srT", "_srTb"):
            tgt_wnn += [first(f"{P}_wnnd{x}.onnx"), first(f"{P}_wnndk{x}.onnx", f"{P}_wnndn{x}.onnx")]
        ref_src = [f for f in ref_src if f]
        tgt_wnn = [f for f in tgt_wnn if f]
        for br in branches:
            bs = ad["branches"][br]
            sfx = (bs["modes"] or [br])[0][0]
            opts = ["--adapter", a.adapter, "--adapter-name", a.adapter_name, "--branch", br,
                    "--stream-bin", os.path.join(a.bins, f"{a.adapter_name}.{bs['stream']}.bin")]
            if bs["stream"] == "ref":
                run(BRANCH, *opts, *ref_src)
                made += [out_name(f, sfx) for f in ref_src]
                continue
            run(BRANCH, *opts, tgt_std, *tgt_wnn)
            d = out_name(tgt_std, sfx)                     # 표준 '빠르게'
            f16 = d[:-len(".onnx")] + "_f16.onnx"
            run(os.path.join(EX, "fp16_zones.py"), d, f16, "--fast", isolated=True)
            side_files(d, f16)
            made += [d, f16]
            for src in tgt_wnn:
                d = out_name(src, sfx)
                n = re.search(r"_wnnd([kn]?)_", os.path.basename(d)).group(1)
                i8 = os.path.join(os.path.dirname(d), os.path.basename(d).replace(f"_wnnd{n}_", f"_wnndr{n}_"))
                # int8 배치의 기준은 원본의 int8 짝(<…>_wnndr[k]_srT[b] — 빌드 때 같은 fp16 그래프에서 --like로 만든 것).
                # 배포한 기본 int8 그래프(<…>_q8a4fns_wnndr.onnx)는 다른 내보내기에서 나와 그래프 안 상수 이름(val_N)이 달라 기준이 못 된다.
                like = os.path.join(os.path.dirname(src), os.path.basename(src).replace(f"_wnnd{n}_", f"_wnndr{n}_"))
                run(os.path.join(WN, "webnn_q8.py"), d, i8, "--like", like, isolated=True)
                side_files(d, i8, (".lora_manifest.json", ".snapref_manifest.json"))
                for gg in (d, i8):
                    run(os.path.join(WN, "spectrum_split.py"), gg, isolated=True)
                made += [d, i8, d[:-len(".onnx")] + "_sp.onnx", i8[:-len(".onnx")] + "_sp.onnx"]

missing = [f for f in made if not os.path.exists(f)]
assert not missing, f"만들지 못한 그래프: {missing}"
print(f"=== 끝: 그래프 {len(made)}개")
for f in made:
    print("  ", os.path.basename(f))

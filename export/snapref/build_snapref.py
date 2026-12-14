#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""SnapRef(참조 이미지)용 그래프·자산 빌드 — 모델 변형 하나(베이스 또는 Turbo)의 것을 한 번에 만든다.

ComfyUI portable(내보내기 환경) 루트에서, 운영 빌드(build_dit.bat · webnn/build_webnn.bat)와 같은 파이썬으로:

  python_embeded\\python.exe <repo>\\export\\snapref\\build_snapref.py --ckpt ComfyUI\\models\\diffusion_models\\anima-base-v1.0.safetensors ^
      --name animav10_dit_dyn32 --adapter <snapref_v3.safetensors> --adapter-name snapref_v3 --out out
  (Turbo: --lora ComfyUI\\models\\loras\\anima-turbo-lora-v0.2.safetensors --name animav10_dit_turbo32)
  (VAE 인코더도 같이: --encoder-vae ComfyUI\\models\\vae\\qwen_image_vae.safetensors — 한 번만 만들면 된다)
  (어댑터에 모드 전용 가지가 있으면(v3: style · duo_ref · duo_tgt) 가지마다 변형(_srRs · _srRd · _srTd …)을 같이 만든다.
   v2a + v2s_pre1처럼 가지가 다른 파일에 있으면 --style-adapter <snapref_v2s_pre1.safetensors>)

--name은 운영 그래프와 같은 접두(<key>_dit_dyn32 / <key>_dit_turbo32)여야 한다 — 가중치 샤드를 운영 것과 같은 이름으로 참조한다.

만드는 것 (<out> 아래, 전부 그래프와 작은 곁파일 — **가중치 샤드는 만들지 않고 이미 배포한 것을 쓴다**):
  dit/<name>_q8a4f{ns,nLs}_srT.onnx · _srT_f16.onnx                  표준 커널 타깃용(전용 LoRA 가지 + 참조 K/V 입력). _f16 = '빠르게'
  dit/<name>_q8a4f{ns,nLs}_srR.onnx                                  표준 커널 레퍼런스 패스용(ref 가지 + K/V 출력)
  dit/<name>_q8a4f{ns,nLs}_wnnd{,r}{,n}_srT.onnx · _srTb.onnx · _srR.onnx · _srT_sp.onnx · _srTb_sp.onnx
                                                                    WebNN용(fp16 · int8 ConvRot × NegPip 유무). _srTb = 참조 가림(CFG > 1), _sp = Spectrum 특징 출력
  dit/…_wnnd{,r}{,n}_srT_b14-20.onnx · _srTb_b14-20.onnx · 그 _sp       WebNN 타깃용 가운데 블록 14~20만 참조를 읽는 변형('캐릭터' 모드, subset_ref_blocks.py — 그래프만, 곁파일 없음)
  그래프마다 .manifest.json(샤드 목록) · .lora_manifest.json(슬롯 그래프) · .snapref_manifest.json(전용 LoRA 가중치 파일 이름)
  snapref-assets/<adapter-name>.tgt.bin · .ref.bin · .json           전용 LoRA 가중치(fp16)와 어댑터 정보(모드 · ref_t · mode_embed) — 모델과 무관, 한 번만 올리면 된다
  (--style-adapter를 줬을 때) dit/…_srRs.onnx                         레퍼런스 패스용 + style 가지(표준 · WebNN 전부, add_style_branch.py)
                             snapref-assets/<style-adapter-name>.style.bin · .json   가지의 가중치와, style 모드가 든 어댑터 정보 — 페이지의 paths.snapref_adapter를 이 이름으로 바꾼다
  vae/qwen_image_vae_encoder_dyn32_2d_front.onnx · _back.onnx · .onnx.data   (--encoder-vae를 줬을 때)

중간 산출물은 <work>(기본 <out>/snapref-work/<name>/, 변형당 약 15GB)에 둔다 — 남겨 두면 다시 돌릴 때 내보내기·양자화를 건너뛴다. 거기 생기는 <name>_q8a4fns.onnx · …_wnnd.onnx 등(접미사 _sr* 없는 것)은
**운영 그래프가 아니다**(pos_off·mode_vec 입력이 늘어난 것) — 배포하지 않는다. 같은 폴더의 샤드(.N.bin)는 운영 샤드와 바이트까지 같아야 하고,
끝에 <work>/shards.sha1에 해시를 적는다. 배포한 샤드와 다르면 그 모델의 SnapRef 그래프는 쓸 수 없다(내보내기 환경이나 체크포인트가 다르다).
전용 LoRA 가중치(.tgt.bin · .ref.bin)는 어느 모델에서 만들어도 같은 파일이어야 한다(같은 어댑터) — 해시를 같이 적는다.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.normpath(os.path.join(HERE, ".."))
WN = os.path.join(EX, "webnn")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--comfyui", default="ComfyUI")
ap.add_argument("--ckpt", required=True, help="DiT 체크포인트(.safetensors)")
ap.add_argument("--lora", default=None, help="내보내기 전에 병합할 LoRA (Turbo 변형)")
ap.add_argument("--name", required=True, help="운영 그래프와 같은 접두: <key>_dit_dyn32(베이스) / <key>_dit_turbo32(Turbo)")
ap.add_argument("--adapter", required=True, help="SnapRef 어댑터(.safetensors, anima_ref_kv/1)")
ap.add_argument("--adapter-name", default="snapref_v2a", dest="adapter_name", help="페이지가 쓰는 자산 이름(PATHS.snapref.adapter의 파일 이름 부분)")
ap.add_argument("--out", default="out", help="산출물 폴더(그 아래 dit/ · snapref-assets/ · vae/)")
ap.add_argument("--work", default=None, help="중간 산출물 폴더(기본 <out>/snapref-work/<name>)")
ap.add_argument("--only", choices=["standard", "webnn"], default=None, help="한쪽 경로만 만든다")
ap.add_argument("--encoder-vae", default=None, dest="encoder_vae", help="VAE 체크포인트를 주면 참조 이미지용 VAE 인코더도 만든다")
ap.add_argument("--style-adapter", default=None, dest="style_adapter", help="style 가지가 있는 어댑터(.safetensors, snapref_v2s_pre1). 주면 _srRs 그래프와 가지 가중치도 만든다")
ap.add_argument("--style-adapter-name", default="snapref_v2s_pre1", dest="style_adapter_name", help="style 어댑터의 자산 이름(<이름>.style.bin · <이름>.json)")
a = ap.parse_args()

PY = sys.executable
OUT = os.path.abspath(a.out)
WORK = os.path.abspath(a.work or os.path.join(OUT, "snapref-work", a.name))
os.makedirs(WORK, exist_ok=True)
AD, ADN = a.adapter, a.adapter_name
T0 = time.time()


def char_blocks():
    """'캐릭터' 모드가 참조를 읽는 블록 범위("14-20"). 페이지가 파일 이름의 범위로 변형 그래프를 찾으므로 값을 여기 따로 적지 않고
    페이지의 상수(web/js/snapref-state.js READ_BLOCKS) 한 곳에서 읽는다."""
    src = open(os.path.join(HERE, "..", "..", "web", "js", "snapref-state.js"), encoding="utf-8").read()
    m = re.search(r"READ_BLOCKS\s*=\s*\{\s*char:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", src)
    if not m:
        sys.exit("web/js/snapref-state.js에서 READ_BLOCKS(char 범위)를 찾지 못함")
    return f"{m.group(1)}-{m.group(2)}"


CHAR_BLOCKS = char_blocks()


def step(title):
    print(f"=== {title}  (+{time.time() - T0:.0f}s)", flush=True)


def run(script, *args, isolated=False):
    """스크립트 하나를 돌린다. 실패하면 출력을 보여 주고 멈춘다."""
    cmd = [PY] + (["-I"] if isolated else ["-u"]) + [script] + [str(x) for x in args]
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode:
        sys.exit(f"[실패] {os.path.basename(script)} {' '.join(str(x) for x in args)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    for line in r.stdout.splitlines():
        if line.startswith(("[save]", "[identify]", "[insert]", "[webnn_q8", "[sanity]", "[style]", "[check]", "[assets]")):
            print("   " + line[:200])
    return r.stdout


def side_files(src, dst):
    for e in (".manifest.json", ".lora_manifest.json", ".snapref_manifest.json"):
        if os.path.exists(src + e):
            shutil.copyfile(src + e, dst + e)


deliver = []      # (작업 폴더의 파일, <out>/dit 아래 이름)


def deliver_graph(path):
    deliver.append(path)
    for e in (".manifest.json", ".lora_manifest.json", ".snapref_manifest.json"):
        if os.path.exists(path + e):
            deliver.append(path + e)


SR_T = ["--adapter", AD, "--f16", "--streams", "tgt", "--no-kv-out", "--bin", ADN + ".tgt.bin"]
SR_R = ["--adapter", AD, "--f16", "--streams", "ref", "--no-concat", "--bin", ADN + ".ref.bin"]
ADD = os.path.join(HERE, "add_snapref.py")
lora_opt = ["--lora", a.lora] if a.lora else []

# ───────────────────────── 표준 커널 (WebGPU) ─────────────────────────
if a.only != "webnn":
    B = os.path.join(WORK, a.name)
    fns, fnLs, meta = B + "_q8a4fns.onnx", B + "_q8a4fnLs.onnx", B + "_q8a4f.onnx.fuse_meta.json"
    if not os.path.exists(fnLs):
        step("표준: 내보내기 (pos_off·mode_vec 입력을 가진 그래프, fp32 활성)")
        run(os.path.join(HERE, "export_snapref.py"), "--comfyui", a.comfyui, "--ckpt", a.ckpt, *lora_opt, "--adapter", AD,
            "--no-lora", "--no-concat", "--no-kv-out", "--out", B + ".onnx")
        step("표준: 운영과 같은 후처리 (quantize → fuse → negpip → shard → lora slots)")
        run(os.path.join(EX, "quantize_dit.py"), "--src", B + ".onnx", "--out", B + "_q8a4.onnx", "--bits", 8, "--no-exclude", "--accuracy-level", 4, "--fp32-t-embed")
        run(os.path.join(EX, "fuse_attention.py"), "--src", B + "_q8a4.onnx", "--out", B + "_q8a4f.onnx")
        run(os.path.join(EX, "add_negpip.py"), "--src", B + "_q8a4f.onnx", "--out", B + "_q8a4fn.onnx")
        run(os.path.join(EX, "shard_onnx_data.py"), "--src", B + "_q8a4fn.onnx", "--out", fns, "--shard-mb", 400)
        run(os.path.join(EX, "add_lora_slots.py"), "--src", fns, "--out", fnLs, "--rank", 48, "--fuse-meta", meta)
    step("표준: SnapRef 그래프 (타깃용 · 레퍼런스 패스용 · 빠르게)")
    M = ["--fuse-meta", meta, "--kv-f16"]
    for g, extra in ((fns, []), (fnLs, ["--map-src", fns])):
        stem = g[:-len(".onnx")]
        run(ADD, "--src", g, "--out", stem + "_srT.onnx", *SR_T, *M, *extra)
        run(ADD, "--src", g, "--out", stem + "_srR.onnx", *SR_R, *M, *extra)
        run(os.path.join(EX, "fp16_zones.py"), stem + "_srT.onnx", stem + "_srT_f16.onnx", "--fast", isolated=True)
        side_files(stem + "_srT.onnx", stem + "_srT_f16.onnx")
        for k in ("_srT", "_srT_f16", "_srR"):
            deliver_graph(stem + k + ".onnx")

# ───────────────────────── WebNN ─────────────────────────
if a.only != "standard":
    B = os.path.join(WORK, a.name)
    raw, fix, q8 = B + "_dyn_f16.onnx", B + "_dyn_f16w.onnx", B + "_dyn_q8r.onnx"
    fp16, int8 = B + "_q8a4fns_wnnd.onnx", B + "_q8a4fns_wnndr.onnx"
    if not os.path.exists(fp16):
        step("WebNN: 내보내기 (fp16 로드) → webnn_fix → shard")
        run(os.path.join(HERE, "export_snapref.py"), "--comfyui", a.comfyui, "--ckpt", a.ckpt, *lora_opt, "--adapter", AD,
            "--no-lora", "--no-concat", "--no-kv-out", "--f16", "--size", 1024, "--out", raw)
        run(os.path.join(WN, "webnn_fix.py"), raw, fix, isolated=True)
        run(os.path.join(EX, "shard_onnx_data.py"), "--src", fix, "--out", fp16, "--shard-mb", 400)
    step("WebNN: NegPip · LoRA 슬롯 그래프")
    run(os.path.join(EX, "add_negpip.py"), "--graph-only", "--src", fp16, "--out", B + "_q8a4fns_wnndn.onnx")
    run(os.path.join(EX, "add_lora_slots.py"), "--src", fp16, "--out", B + "_q8a4fnLs_wnnd.onnx", "--rank", 48)
    run(os.path.join(EX, "add_lora_slots.py"), "--src", B + "_q8a4fns_wnndn.onnx", "--out", B + "_q8a4fnLs_wnndn.onnx", "--rank", 48)
    if not os.path.exists(int8):
        step("WebNN: int8 ConvRot 가중치 (webnn_q8 --dq-cast --rot 64 → shard)")
        run(os.path.join(WN, "webnn_q8.py"), fp16, q8, "--dq-cast", "--rot", 64, isolated=True)
        run(os.path.join(EX, "shard_onnx_data.py"), "--src", q8, "--out", int8, "--shard-mb", 400)
        for f in (q8, q8 + ".data"):
            if os.path.exists(f):
                os.remove(f)
    step("WebNN: SnapRef 그래프 (타깃용 · 타깃용 + 가림 · 레퍼런스 패스용, fp16 → int8은 --like)")
    CONST = ["--const", "pos_off=0", "--const", "mode_vec=0", "--const", "lora_scale3=0,1,0"]
    kinds = (("srT", [*SR_T, *CONST]), ("srTb", [*SR_T, *CONST, "--bias-rows", 16]), ("srR", SR_R))
    for n in ("", "n"):
        plain = B + f"_q8a4fns_wnnd{n}.onnx"
        for g, extra in ((plain, []), (B + f"_q8a4fnLs_wnnd{n}.onnx", ["--map-src", plain])):
            stem = g[:-len(".onnx")]
            for k, opts in kinds:
                f16g = f"{stem}_{k}.onnx"
                run(ADD, "--webnn", "--src", g, "--out", f16g, *opts, *extra)
                i8g = os.path.join(WORK, os.path.basename(f16g).replace(f"_wnnd{n}_", f"_wnndr{n}_"))
                run(os.path.join(WN, "webnn_q8.py"), f16g, i8g, "--like", int8, isolated=True)
                for e in (".lora_manifest.json", ".snapref_manifest.json"):
                    if os.path.exists(f16g + e):
                        shutil.copyfile(f16g + e, i8g + e)
                for gg in (f16g, i8g):
                    deliver_graph(gg)
                    if k != "srR":      # Spectrum 특징 출력을 붙인 변형 — 머리는 운영 것을 그대로 쓴다
                        run(os.path.join(WN, "spectrum_split.py"), gg, isolated=True)
                        deliver.append(gg[:-len(".onnx")] + "_sp.onnx")
    # WebNN은 참조 토큰 수가 모든 블록 공용이라 블록별로 길이 0을 줄 수 없다 → 일부 블록만 읽는 변형을 따로 둔다(표준 커널은 페이지가 길이 0을 준다)
    step(f"WebNN: 블록 {CHAR_BLOCKS}만 참조를 읽는 타깃용 변형 (subset_ref_blocks.py)")
    tgt = [f for f in deliver if re.search(r"_srTb?(_sp)?\.onnx$", f) and "_wnnd" in os.path.basename(f)]
    run(os.path.join(HERE, "subset_ref_blocks.py"), "--blocks", CHAR_BLOCKS, *tgt)
    deliver += [re.sub(r"(_srTb?)((?:_sp)?\.onnx)$", rf"\1_b{CHAR_BLOCKS}\2", f) for f in tgt]

# ───────────────────────── 어댑터의 모드 전용 가지 (v3: style · duo_ref · duo_tgt) ─────────────────────────
# 가지는 그래프 수술로 붙인다(add_style_branch.py). ref 쪽 가지는 레퍼런스 패스용 그래프(_srR → _srR<접미>), tgt 쪽 가지는 타깃용 그래프(_srT · _srTb → _srTd · _srTbd)에.
# tgt 쪽 가지는 뒤 단계(표준 '빠르게'의 fp16_zones, WebNN int8의 webnn_q8 --like, Spectrum의 spectrum_split)보다 앞에서 붙이고 그 단계를 다시 돈다 — 그 단계가 가지까지 같이 처리하게.
# 일부 블록만 읽는 WebNN 변형(_b14-20)은 가지 변형에는 만들지 않는다('캐릭터' 줄이기는 char 모드만 — char_duo는 시험하지 않았다).
sys.path.insert(0, HERE)
from snapref_wrapper import load_adapter  # noqa: E402

ad = load_adapter(AD)
BRANCH = os.path.join(HERE, "add_style_branch.py")
ASSETS = os.path.join(OUT, "snapref-assets")
attached = {}     # 가지 → 그 가지 정보(어댑터 json의 branches)
for br, bs in ad["branches"].items():
    sfx = (bs["modes"] or [br])[0][0]
    step(f"가지 {br} ({bs['stream']} 쪽, 모드 {bs['modes']}) → 접미 {sfx}")
    opts = ["--adapter", AD, "--adapter-name", ADN, "--branch", br, "--assets", WORK]
    if bs["stream"] == "ref":
        srcs = [f for f in deliver if f.endswith("_srR.onnx")]
        run(BRANCH, *opts, "--stream-bin", os.path.join(WORK, ADN + ".ref.bin"), *srcs)
        for f in srcs:
            deliver_graph(f[:-len(".onnx")] + sfx + ".onnx")
    else:
        srcs = [f for f in deliver if re.search(r"_srTb?\.onnx$", f) and not re.search(r"_wnndr", os.path.basename(f))]   # 표준 _srT, WebNN fp16 _srT · _srTb
        run(BRANCH, *opts, "--stream-bin", os.path.join(WORK, ADN + ".tgt.bin"), *srcs)
        for f in srcs:
            d = f[:-len(".onnx")] + sfx + ".onnx"
            deliver_graph(d)
            if "_wnnd" not in os.path.basename(d):        # 표준: '빠르게'용
                run(os.path.join(EX, "fp16_zones.py"), d, d[:-len(".onnx")] + "_f16.onnx", "--fast", isolated=True)
                side_files(d, d[:-len(".onnx")] + "_f16.onnx")
                deliver_graph(d[:-len(".onnx")] + "_f16.onnx")
                continue
            n = re.search(r"_wnnd(n?)_", os.path.basename(d)).group(1)
            i8 = os.path.join(WORK, os.path.basename(d).replace(f"_wnnd{n}_", f"_wnndr{n}_"))
            run(os.path.join(WN, "webnn_q8.py"), d, i8, "--like", B + "_q8a4fns_wnndr.onnx", isolated=True)
            for e in (".lora_manifest.json", ".snapref_manifest.json"):
                if os.path.exists(d + e):
                    shutil.copyfile(d + e, i8 + e)
            deliver_graph(i8)
            for gg in (d, i8):
                run(os.path.join(WN, "spectrum_split.py"), gg, isolated=True)
                deliver.append(gg[:-len(".onnx")] + "_sp.onnx")
    attached[br] = dict(stream=bs["stream"], modes=bs["modes"], bin=f"{ADN}.{br}.bin", suffix=sfx)

# ───────────────────────── style 가지 — 따로 받은 어댑터 (선택, v2a + v2s 조합) ─────────────────────────
# v2s 어댑터는 v2a에 레퍼런스 쪽 style 가지만 더한 것이다 → 타깃용 그래프와 .tgt.bin · .ref.bin은 그대로 두고, 레퍼런스 패스용 그래프마다 가지를 붙인 변형(_srRs)만 더 만든다.
# 가지의 가중치는 따로 둔다(<style-adapter-name>.style.bin) — style 모드를 쓰지 않으면 받지 않는다. --stream-bin 대조가 "ref 가중치가 같은 어댑터"임을 확인한다.
if a.style_adapter:
    step("style 가지: 레퍼런스 패스용 그래프 → _srRs (add_style_branch.py)")
    ref_graphs = [f for f in deliver if f.endswith("_srR.onnx")]
    os.makedirs(ASSETS, exist_ok=True)
    run(BRANCH, "--adapter", a.style_adapter, "--adapter-name", a.style_adapter_name,
        "--assets", ASSETS, "--stream-bin", os.path.join(WORK, ADN + ".ref.bin"), *ref_graphs)
    for f in ref_graphs:
        deliver_graph(f[:-len("_srR.onnx")] + "_srRs.onnx")

# ───────────────────────── 배포할 파일 모으기 ─────────────────────────
step("산출물 모으기")
dit_dir = os.path.join(OUT, "dit")
os.makedirs(dit_dir, exist_ok=True)
for f in deliver:
    shutil.copyfile(f, os.path.join(dit_dir, os.path.basename(f)))
assets = os.path.join(OUT, "snapref-assets")
os.makedirs(assets, exist_ok=True)
for k in ("tgt", "ref", *attached):
    shutil.copyfile(os.path.join(WORK, f"{ADN}.{k}.bin"), os.path.join(assets, f"{ADN}.{k}.bin"))
# layout: 가중치 파일 종류(ref · tgt · 가지)마다 모듈 · rank · 오프셋 · 모양 — 그래프 manifest의 entries에서 모은다.
# 페이지는 그래프가 부르는 파일 이름(만들 때의 어댑터 이름)과 상관없이, entries가 이 배치표와 같으면 이 어댑터의 같은 종류 파일을 물려 준다(snapref-state.js snaprefBins).
# 그래서 모양 · 모듈 순서가 같은 새 어댑터(v2a → v3)는 그래프를 다시 만들지 않고 자산(.bin · .json)만 바꿔 쓸 수 있다.
def layout_of(entries):
    return [dict(module=e["module"], rank=e["rank"], A=dict(offset=e["A"]["offset"], dims=e["A"]["dims"]), B=dict(offset=e["B"]["offset"], dims=e["B"]["dims"])) for e in entries]


layout = {}
for f in deliver:
    if f.endswith(".snapref_manifest.json"):
        sm = json.load(open(f))
        lay = layout.setdefault(sm["bin"].split(".")[-2], layout_of(sm["entries"]))
        assert lay == layout_of(sm["entries"]), f"{f}: 같은 종류({sm['bin']})인데 배치가 다른 그래프"
        for br, b in (sm.get("branch") or {}).items():
            assert layout.setdefault(br, layout_of(b["entries"])) == layout_of(b["entries"]), f"{f}: 가지 {br}의 배치가 다른 그래프"
with open(os.path.join(assets, ADN + ".json"), "w") as f:
    # branches: 그 모드의 패스는 가지가 붙은 그래프(<그래프>_srR<접미> · _srT<접미>)로 돈다 — 페이지(snapref.js)가 읽는다. 가지가 없는 어댑터(v2a)는 이 칸이 없다
    json.dump(dict(format="anima_ref_kv/1", name=ADN, modes=ad["modes"], ref_t=ad["ref_t"], streams=sorted({s for v in ad["lora"].values() for s in v}),
                   **({"branches": attached} if attached else {}), layout=layout,
                   mode_embed=[[float(x) for x in row] for row in ad["mode_embed"]]), f)
print(f"   그래프·곁파일 {len(deliver)}개 → {dit_dir}")
print(f"   어댑터 자산 → {assets}  (모드 {ad['modes']}, ref_t {ad['ref_t']})")

# ───────────────────────── VAE 인코더 (선택, 한 번만) ─────────────────────────
if a.encoder_vae:
    step("VAE 인코더 (참조 이미지 → latent): 내보내기 → front/back 분할")
    enc = os.path.join(WORK, "qwen_image_vae_encoder_dyn32_2d.onnx")
    run(os.path.join(HERE, "export_vae_encoder.py"), "--comfyui", a.comfyui, "--vae", a.encoder_vae, "--out", enc)
    run(os.path.join(HERE, "split_vae_encoder.py"), "--src", enc)
    vae_dir = os.path.join(OUT, "vae")
    os.makedirs(vae_dir, exist_ok=True)
    for sfx in ("_front.onnx", "_back.onnx", ".onnx.data"):
        shutil.copyfile(enc[:-len(".onnx")] + sfx, os.path.join(vae_dir, "qwen_image_vae_encoder_dyn32_2d" + sfx))
    print(f"   VAE 인코더 3개 → {vae_dir}")

# ───────────────────────── 해시: 샤드는 배포한 것과, 전용 LoRA 가중치는 다른 모델에서 만든 것과 같아야 한다 ─────────────────────────
step("해시")


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


lines = []
for pat in (f"{a.name}_q8a4fns.onnx.*.bin", f"{a.name}_q8a4fns_wnnd.onnx.*.bin", f"{a.name}_q8a4fns_wnndr.onnx.*.bin"):
    for f in sorted(glob.glob(os.path.join(WORK, pat)), key=lambda p: int(p.rsplit(".", 2)[1])):
        lines.append(f"{sha1(f)}  {os.path.basename(f)}")
for k in ("tgt", "ref", *attached):
    lines.append(f"{sha1(os.path.join(assets, f'{ADN}.{k}.bin'))}  {ADN}.{k}.bin")
with open(os.path.join(WORK, "shards.sha1"), "w", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join("   " + x for x in lines))
print(f"   → {os.path.join(WORK, 'shards.sha1')}  (샤드 해시를 배포한 샤드와 대조할 것 — 다르면 이 모델의 SnapRef 그래프는 쓸 수 없다)")
step("끝")

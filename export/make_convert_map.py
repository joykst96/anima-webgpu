"""
브라우저 변환기(web/workers/convert-worker.js)용 매핑표 생성.

Anima 2B(28블록) 계열은 그래프 구조가 같고, 그래프의 가중치는 전부 체크포인트 텐서의 복사/전치/int8 양자화다.
그래서 기존 빌드(animav10_*) 그래프 12개를 그대로 템플릿으로 쓰고,
변환기는 체크포인트에서 가중치 바이트만 다시 만들어 템플릿과 같은 자리에 쓴다. 이 스크립트는 그 '자리'를 뽑는다.

대응은 이름이 아니라 값으로 찾는다: 체크포인트(bf16→fp32) 텐서마다 후보 바이트(그대로·전치·fp16·MLAS int8 B/scales)를
만들어 해시하고, 그래프 initializer(샤드 외부 데이터 + 그래프 안 인라인)의 바이트와 맞춘다. 같은 값의 텐서가 둘 이상이면
(예: 학습 안 된 norm이 전부 같은 값) 값으로는 못 가르므로 이름(dit.X ↔ net.X)으로 가르고, 그래도 안 되면 실패한다.
체크포인트에서 오지 않은 외부 데이터(LayerNorm 1.0, RoPE 표 등 구조 상수)는 베이스·Turbo 샤드에서 바이트가 같은지 확인하고
매핑표에 그대로 싣는다(base64). 샤드의 나머지(정렬 패딩)는 0.

검증: 생성 후 매핑표만으로 베이스 샤드·그래프를 다시 조립해(체크포인트 → 바이트) 원본과 바이트 동일한지 확인한다(--check).

사용 예 (ComfyUI portable 루트에서):
  python_embeded\\python.exe <repo>\\export\\make_convert_map.py ^
    --ckpt ComfyUI\\models\\diffusion_models\\anima-base-v1.0.safetensors ^
    --build ..\\work\\animav10 --prefix animav10 --out <repo>\\web\\convert\\anima2b.map.json --check
  --prefix: 템플릿 빌드의 build_dit.bat 접두사(그래프 이름 <prefix>_dit_{dyn32,turbo32}_*). 변환 결과 파일 이름도 이것을 따른다.

WebNN용 그래프(export/webnn/build_webnn.bat 산출물 — 동적 그래프)의 매핑표는 따로 만든다:
  … --build <WebNN 그래프 폴더> --prefix animav10 --out <repo>\\web\\convert\\anima2b.wnn.map.json --webnn --check
  … --build <WebNN 그래프 폴더> --prefix animav10 --out <repo>\\web\\convert\\anima2b.wnnr.map.json --webnn-int8 --check
  --webnn: fp16 가중치(_wnnd). kind는 f16/f16T/f32r16뿐이고, 그래프는 변형당 10개(일반·NegPip × 일반·슬롯, 각각의 _sp, Spectrum 머리 2종),
           외부 데이터는 샤드 10개 + 머리의 .data.
  --webnn-int8: int8 ConvRot 가중치(_wnndr, webnn_q8.py --rot). 선형층은 kind q8r(회전 + 블록 32 int8 — webnn_q8.py와 같은 계산),
           나머지는 fp16. 그래프는 같은 10개(머리는 fp16 머리 그대로 — int8만 고른 사용자도 Spectrum을 쓰도록), 외부 데이터는 int8 샤드 + 머리의 .data.
  슬롯 그래프의 lora.bin은 페이지가 만들므로 다루지 않는다.

참조 이미지(SnapRef)용 그래프(export/snapref/build_snapref.py 산출물)는 이미 만든 매핑표에 절 하나로 더한다:
  … --build <그래프가 모여 있는 폴더> --out <매핑표> [--webnn | --webnn-int8] --add-snapref --check
  같은 샤드를 쓰는 그래프라 가중치 배치는 그대로고, 그래프 안 인라인 텐서의 자리만 뽑는다(샤드를 읽지 않는다 — 그래프와 체크포인트만 있으면 된다).
  매핑표에 "snapref": { graphs, copies }가 생기고, 변환기는 '참조 이미지용 그래프도 만들기'를 켰을 때만 그 템플릿을 받아 패치한다.
  없어도 되는 그래프(optional — 가지 변형 _srRs · _srRd · _srTd…, 일부 블록만 읽는 WebNN 변형 _srT_b<범위>)는 --build에 있는 것만 싣고,
  변환기는 템플릿 폴더에 없으면 건너뛴다(생성 페이지도 그 그래프가 없으면 그 기능만 빼고 동작한다).
"""
import argparse
import base64
import glob
import hashlib
import json
import os
import re
import struct
import sys
import time

import numpy as np

STEMS = {}  # main()에서 --prefix로 채운다: {"base": "<prefix>_dit_dyn32", "turbo": "<prefix>_dit_turbo32"}
GRAPHS = ["_q8a4fns", "_q8a4fns_f16", "_q8a4fnLs", "_q8a4fnLs_f16"]   # '표준' · '빠르게' × 일반 · LoRA 슬롯
LAYOUT = ["_q8a4fns"]          # 외부 데이터 배치를 읽을 그래프 (샤드 목록은 첫 그래프의 manifest)


def actual(build, stem, logical):
    """그래프의 논리 이름(접미사, 예: _q8a4fns_f16 · _q8a4fnLs_wnndn_sp) → --build 폴더에 실제로 있는 파일의 접미사.
    2026-12-01에 NegPip 입력의 형태가 바뀌면서(add_negpip.py), 이미 배포한 모델의 새 그래프는 이름에 k를 붙인 별칭으로 둔다(migrate_negpip.py):
      표준 커널  <…>            → <…>_k        <…>_f16 → <…>_k_f16
      WebNN      <…>_wnnd[r]n…  → <…>_wnnd[r]k…
    별칭이 있으면 그것을, 없으면(새로 빌드한 모델) 논리 이름 그대로를 쓴다. 매핑표의 그래프 키는 늘 논리 이름이다."""
    cands = []
    m = re.match(r"^(.*_wnndr?)n((?:_.*)?)$", logical)
    if m:
        cands.append(m.group(1) + "k" + m.group(2))
    elif "_wnnd" not in logical:
        cands.append(logical[:-len("_f16")] + "_k_f16" if logical.endswith("_f16") else logical + "_k")
    cands.append(logical)
    return next((c for c in cands if os.path.exists(os.path.join(build, stem + c + ".onnx"))), logical)
# --webnn / --webnn-int8 (export/webnn/build_webnn.bat 산출물, 동적 그래프)
HEAD_WNN = "_wnnd"            # Spectrum 머리는 fp16 하나 — 두 매핑표가 같이 쓴다


def wnn_sets(w):
    """w = 그래프 접미사(_wnnd | _wnndr) → (그래프, manifest를 둘 그래프, lora_manifest를 복사할 그래프, 배치를 읽을 그래프)"""
    graphs = [f"_q8a4fns{w}", f"_q8a4fnLs{w}", f"_q8a4fns{w}_sp", f"_q8a4fnLs{w}_sp",
              # NegPip 입력이 있는 같은 그래프(add_negpip.py --graph-only, 샤드·머리 공유)
              f"_q8a4fns{w}n", f"_q8a4fnLs{w}n", f"_q8a4fns{w}n_sp", f"_q8a4fnLs{w}n_sp",
              f"_q8a4fns{HEAD_WNN}_head", f"_q8a4fns{HEAD_WNN}_headk"]
    manis = [f"_q8a4fns{w}", f"_q8a4fnLs{w}", f"_q8a4fns{w}n", f"_q8a4fnLs{w}n"]
    copies = [f"_q8a4fnLs{w}", f"_q8a4fnLs{w}n"]
    layout = [f"_q8a4fns{w}", f"_q8a4fns{HEAD_WNN}_head"]
    return graphs, manis, copies, layout


def snapref_sets(w, build, stem):
    """참조 이미지(SnapRef)용 그래프 접미사 [(접미사, 없어도 되는가)] — w = None(표준 커널) | _wnnd | _wnndr.
    일부 블록만 읽는 WebNN 변형(_srT_b<범위> — subset_ref_blocks.py)은 범위를 여기 적지 않고 --build에 있는 것을 찾는다
    (범위는 web/js/snapref-state.js READ_BLOCKS 한 곳에서 정한다)."""
    out = []
    # 없어도 되는 것: 가지 변형 — style(_srRs) · 두 캐릭터(v3 duo: _srRd 레퍼런스 패스용, _srTd 타깃용 · 그 '빠르게'/가림/Spectrum 변형)
    if w is None:
        for slot in ("_q8a4fns", "_q8a4fnLs"):
            out += [(slot + k, False) for k in ("_srT", "_srT_f16", "_srR")] + [(slot + k, True) for k in ("_srRs", "_srRd", "_srTd", "_srTd_f16")]
        return out
    for slot in ("_q8a4fns", "_q8a4fnLs"):
        for n in ("", "n"):
            g = f"{slot}{w}{n}"
            out += [(g + k, False) for k in ("_srT", "_srTb", "_srR", "_srT_sp", "_srTb_sp")]
            out += [(g + k, True) for k in ("_srRs", "_srRd", "_srTd", "_srTbd", "_srTd_sp", "_srTbd_sp")]
            ga = actual(build, stem, g) if n else g      # 블록 변형은 실제 파일(별칭)에서 찾고 논리 이름으로 싣는다
            for f in sorted(glob.glob(os.path.join(glob.escape(build), f"{stem}{ga}_srT*_b*.onnx"))):
                out.append((g + os.path.basename(f)[len(stem) + len(ga):-len(".onnx")], True))
    return out


BLOCK = 32
ROT = 64                      # webnn_q8.py --rot (build_webnn.bat)
# ONNX TensorProto.DataType
FLOAT, UINT8, FLOAT16 = 1, 2, 10


# ───────── safetensors (bf16 → fp32, torch 없이) ─────────
def read_safetensors(path, skip=lambda k: False):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__" or skip(k):
                continue
            assert v["dtype"] == "BF16", f"{k}: {v['dtype']} (BF16만 지원)"
            a, b = v["data_offsets"]
            f.seek(base + a)
            u16 = np.frombuffer(f.read(b - a), dtype="<u2")
            out[k] = (u16.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
    return out


# ───────── MLAS MlasQuantizeBlockwise<float, 8> (대칭, 열 방향) 재현 ─────────
def quant8(w):
    """w: Linear weight [N, K] (= MatMul B[K,N]의 전치). → (B uint8 [N, ceil(K/32)*32], scales f32 [N, ceil(K/32)])"""
    N, K = w.shape
    nb = (K + BLOCK - 1) // BLOCK
    Kp = nb * BLOCK
    pad = np.zeros((N, Kp), np.float32)
    pad[:, :K] = w
    blk = pad.reshape(N, nb, BLOCK)
    # 패딩 칸은 min/max에 넣지 않는다(MLAS는 행 범위만 훑음) → 패딩을 첫 원소로 채워 영향 제거
    if Kp != K:
        tmp = blk.copy().reshape(N, Kp)
        tmp[:, K:] = tmp[:, (nb - 1) * BLOCK:(nb - 1) * BLOCK + 1]
        blk_mm = tmp.reshape(N, nb, BLOCK)
    else:
        blk_mm = blk
    mn = blk_mm.min(axis=2)
    mx = blk_mm.max(axis=2)
    v = np.where(np.abs(mx) > np.abs(mn), mx, mn).astype(np.float32)
    scale = (-v / np.float32(128)).astype(np.float32)
    with np.errstate(divide="ignore"):
        recip = np.where(scale != 0, np.float32(1) / scale, np.float32(0)).astype(np.float32)
    x = (blk * recip[:, :, None]).astype(np.float32)          # float 곱
    x = (x + np.float32(128)).astype(np.float32)               # float 덧셈
    xd = x.astype(np.float64)
    r = np.sign(xd) * np.floor(np.abs(xd) + 0.5)               # roundf (0에서 먼 쪽)
    q = np.clip(r, 0, 255).astype(np.uint8).reshape(N, Kp)
    if Kp != K:
        q[:, K:] = 0  # 패딩 칸은 양자화기가 쓰지 않아 0으로 남는다
    return q, scale


# ───────── WebNN int8 ConvRot (export/webnn/webnn_q8.py --rot와 같은 계산) ─────────
def hadamard_signs(G):
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], np.int8)
    h = h4
    while h.shape[0] < G:
        h = np.kron(h, h4)
    return h


def quant8rot(w16t, G):
    """w16t: MatMul B [K, N] fp32(값은 fp16) → (q int8 [K/32,32,N], scale f32 [K/32,1,N]). K % G == 0이면 회전(H·W)부터."""
    K, N = w16t.shape
    W = w16t
    if G and K % G == 0:
        R = np.matmul(hadamard_signs(G).astype(np.float64), w16t.astype(np.float64).reshape(K // G, G, N)) * (1.0 / np.sqrt(G))
        W = R.reshape(K, N).astype(np.float32)
    W = W.reshape(K // BLOCK, BLOCK, N)
    scale = (np.abs(W).max(axis=1, keepdims=True) / np.float32(127)).astype(np.float32)
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(W / scale), -127, 127).astype(np.int8)
    return q, scale


def q8r_target(shape):
    """webnn_q8.py가 양자화할 수 있는 MatMul B인가: [K, N] = 체크포인트 [N, K]의 전치, K % 32 == 0, 원소 64K 이상"""
    if len(shape) != 2:
        return False
    N, K = shape
    return K % BLOCK == 0 and N * K >= 1 << 16


# ───────── ONNX protobuf 최소 파서 (initializer의 파일 내 바이트 위치) ─────────
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b, start, end):
    i = start
    while i < end:
        tag, i = _varint(b, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _varint(b, i)
            yield fn, wt, v, None
        elif wt == 2:
            ln, i = _varint(b, i)
            yield fn, wt, i, i + ln
            i += ln
        elif wt == 1:
            yield fn, wt, i, i + 8
            i += 8
        elif wt == 5:
            yield fn, wt, i, i + 4
            i += 4
        else:
            raise ValueError(f"wire type {wt}")


def graph_initializers(b):
    """ModelProto(7=graph) → GraphProto(5=initializer) → TensorProto.
    반환: [{name, dtype, dims, raw:(start,end)|None, ext:{location,offset,length}|None}]"""
    g = next((s, e) for fn, wt, s, e in _fields(b, 0, len(b)) if fn == 7)
    out = []
    for fn, wt, s, e in _fields(b, *g):
        if fn != 5:
            continue
        t = {"dims": [], "raw": None, "ext": None, "dtype": None, "name": None}
        ext = {}
        for f2, w2, s2, e2 in _fields(b, s, e):
            if f2 == 1:
                if w2 == 0:
                    t["dims"].append(s2)
                else:  # packed
                    j = s2
                    while j < e2:
                        v, j = _varint(b, j)
                        t["dims"].append(v)
            elif f2 == 2:
                t["dtype"] = s2
            elif f2 == 8:
                t["name"] = bytes(b[s2:e2]).decode()
            elif f2 == 9:
                t["raw"] = (s2, e2)
            elif f2 == 13:
                kv = {}
                for f3, w3, s3, e3 in _fields(b, s2, e2):
                    kv[f3] = bytes(b[s3:e3]).decode()
                ext[kv[1]] = kv[2]
            elif f2 in (4, 5, 6, 7, 10, 11):
                raise ValueError(f"{t['name']}: typed data field {f2} (raw_data만 지원)")
        if ext:
            t["ext"] = {"location": ext["location"], "offset": int(ext.get("offset", 0)),
                        "length": int(ext["length"])}
        out.append(t)
    return out


def h(x):
    return hashlib.sha1(x).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="anima-base-v1.0.safetensors (템플릿 빌드에 쓴 체크포인트)")
    p.add_argument("--build", required=True, help="템플릿 빌드 폴더 (그래프 12개 + 샤드)")
    p.add_argument("--prefix", default="animav10", help="템플릿 빌드 접두사 (build_dit.bat의 prefix)")
    p.add_argument("--out", required=True, help="매핑표 JSON")
    p.add_argument("--check", action="store_true", help="매핑표만으로 베이스 샤드·그래프를 재조립해 바이트 대조")
    p.add_argument("--webnn", action="store_true", help="WebNN fp16 동적 그래프(_wnnd, build_webnn.bat 산출물)의 매핑표를 만든다")
    p.add_argument("--webnn-int8", action="store_true", help="WebNN int8 ConvRot 동적 그래프(_wnndr)의 매핑표를 만든다")
    p.add_argument("--graphs-only", action="store_true", dest="graphs_only",
                   help="이미 만든 매핑표(--out)의 그래프 절(graphs · WebNN의 manifests/copies)만 --build의 그래프로 다시 만든다 — 샤드를 읽지 않는다. "
                        "그래프만 바뀌었을 때(NegPip 입력 형태 · 후처리 변경). --add-snapref와 같이 줄 수 있다")
    p.add_argument("--add-snapref", action="store_true", dest="add_snapref",
                   help="이미 만든 매핑표(--out)에 참조 이미지(SnapRef)용 그래프 절을 더한다 (그래프와 체크포인트만 읽는다)")
    args = p.parse_args()
    int8 = args.webnn_int8
    args.webnn = args.webnn or int8
    if args.webnn:
        graphs_list, manis_wnn, copies_wnn, layout_list = wnn_sets("_wnndr" if int8 else "_wnnd")
    else:
        graphs_list, layout_list = GRAPHS, LAYOUT
    STEMS.update(base=f"{args.prefix}_dit_dyn32", turbo=f"{args.prefix}_dit_turbo32")

    t0 = time.time()
    sd = read_safetensors(args.ckpt, skip=lambda k: ".llm_adapter." in k)
    print(f"[ckpt] DiT 텐서 {len(sd)}개 ({time.time() - t0:.1f}s)")

    # 후보 바이트 해시: (key, kind) — kind: f32 | f32T | f16 | f16T | q8B | q8S  (--webnn: f16 | f16T | f32r16 | f32r16T)
    cand = {}

    def add(key, kind, data):
        cand.setdefault(h(data), []).append((key, kind))

    for k, w in sd.items():
        add(k, "f16", w.astype(np.float16).tobytes())
        if args.webnn:
            # WebNN 그래프는 체크포인트를 fp16으로 읽은 것이라 fp32로 저장된 텐서도 값은 fp16 반올림을 거쳤다(f32r16).
            # bf16은 대부분 fp16으로 정확히 옮겨지지만 아주 작은 값(fp16 정규 범위 밖)은 달라지고, F32 체크포인트는 전부 달라진다.
            r16 = w.astype(np.float16).astype(np.float32)
            add(k, "f32r16", r16.tobytes())
        else:
            add(k, "f32", w.tobytes())
        if w.ndim == 2:
            add(k, "f16T", np.ascontiguousarray(w.T).astype(np.float16).tobytes())
            if args.webnn:
                add(k, "f32r16T", np.ascontiguousarray(r16.T).tobytes())
            else:
                add(k, "f32T", np.ascontiguousarray(w.T).tobytes())
            if not args.webnn:                 # WebNN fp16 그래프는 int8 후보가 필요 없다(시간 절약)
                q, s = quant8(w)
                add(k, "q8B", q.tobytes())
                add(k, "q8S", s.tobytes())
            elif int8 and q8r_target(w.shape):
                q, s = quant8rot(np.ascontiguousarray(r16.T), ROT)
                add(k, "q8rB", q.tobytes())
                add(k, "q8rS", s.tobytes())
    print(f"[cand] 후보 해시 {len(cand)}개 ({time.time() - t0:.1f}s)")

    def resolve(name, hits):
        if len(hits) == 1:
            return hits[0]
        # 같은 값의 텐서 여럿 — 이름으로 가른다 (dynamo는 직접 쓰는 파라미터를 'dit.<FQN>'으로 둔다)
        by_name = [x for x in hits if name.startswith("dit.") and x[0] == "net." + name[4:]]
        if len(by_name) == 1:
            return by_name[0]
        raise SystemExit(f"[모호] {name}: {hits} — 값만으로 체크포인트 키를 가를 수 없음")

    def build_graphs():
        """그래프마다 인라인 체크포인트 텐서의 자리 → {논리 키: {file, size, sha1, patches}}"""
        graphs, used_keys = {}, {}
        for variant, stem in STEMS.items():
            for g in graphs_list:
                fname = stem + actual(args.build, stem, g) + ".onnx"
                b = open(os.path.join(args.build, fname), "rb").read()
                patches = inline_patches(b, cand, resolve)
                for pt in patches:
                    used_keys.setdefault(pt["key"], set()).add(pt["kind"])
                graphs[f"{variant}{g}"] = {"file": fname, "size": len(b), "sha1": h(b), "patches": patches}
                print(f"[graph] {fname}: 인라인 체크포인트 텐서 {len(patches)}개 "
                      f"({sorted({pt['kind'] for pt in patches})})")
        return graphs, used_keys

    def wnn_side(n_mani):
        """WebNN: 변환기가 쓸 샤드 목록(manifest) 파일 이름과, 템플릿에서 그대로 복사할 LoRA 슬롯 목록 — 페이지가 고른 그래프 이름으로 찾으므로 실제 이름을 따른다"""
        b = STEMS["base"]
        return ([{"file": "{stem}" + actual(args.build, b, g) + ".onnx.manifest.json", "shards": list(range(n_mani))} for g in manis_wnn],
                ["{stem}" + actual(args.build, b, g) + ".onnx.lora_manifest.json" for g in copies_wnn])

    w_sfx = "_wnndr" if int8 else "_wnnd" if args.webnn else None
    if args.graphs_only:
        m = json.load(open(args.out))
        want = "anima2b-convert-map" + ("-webnn-int8" if int8 else "-webnn" if args.webnn else "")
        assert m["format"] == want and m["stems"] == STEMS, (m["format"], m["stems"])
        old_keys = sorted(m["graphs"])
        m["graphs"], _ = build_graphs()
        if args.webnn:
            m["manifests"], m["copies"] = wnn_side(len(m["manifests"][0]["shards"]))
        m.pop("snapref", None)
        with open(args.out, "w") as f:
            json.dump(m, f, separators=(",", ":"))
        print(f"[graphs-only] 그래프 {len(old_keys)} → {len(m['graphs'])}개 (없어진 키 {sorted(set(old_keys) - set(m['graphs']))})")
        if args.check:
            check_graphs(m["graphs"], sd, args.build)
        if args.add_snapref:
            add_snapref(args, cand, resolve, w_sfx, sd)
        return
    if args.add_snapref:
        return add_snapref(args, cand, resolve, w_sfx, sd)

    shard_cache = {}

    def shard_bytes(path):
        if path not in shard_cache:
            with open(path, "rb") as f:
                shard_cache[path] = f.read()
        return shard_cache[path]

    result = {"format": "anima2b-convert-map" + ("-webnn-int8" if int8 else "-webnn" if args.webnn else ""), "version": 2 if args.webnn else 1,
              "block": BLOCK, "stems": STEMS, **({"rot": ROT} if int8 else {})}
    used = {}  # key → set(kind)

    # ── 1) 샤드 배치 (베이스 _q8a4fns 기준, Turbo는 같은 배치인지 확인) ──
    layouts = {}
    for variant, stem in STEMS.items():
        lay, seen = [], set()
        for suf in layout_list:
            b = open(os.path.join(args.build, stem + actual(args.build, stem, suf) + ".onnx"), "rb").read()
            for t in graph_initializers(b):
                if not t["ext"]:
                    continue
                loc = t["ext"]["location"].replace(stem, "{stem}")
                if (loc, t["ext"]["offset"]) in seen:      # 같은 자리를 여러 그래프가 참조
                    continue
                seen.add((loc, t["ext"]["offset"]))
                lay.append((t["name"], t["dtype"], tuple(t["dims"]), loc, t["ext"]["offset"], t["ext"]["length"]))
        layouts[variant] = lay
    assert layouts["base"] == layouts["turbo"], "베이스·Turbo 샤드 배치가 다름"
    print(f"[layout] 외부 initializer {len(layouts['base'])}개 — 베이스·Turbo 배치 동일")

    mani = json.load(open(os.path.join(args.build, STEMS["base"] + layout_list[0] + ".onnx.manifest.json")))
    shard_names = [s.replace(STEMS["base"], "{stem}") for s in mani["shards"]]
    n_mani = len(shard_names)
    for _, _, _, loc, _, _ in layouts["base"]:               # manifest 밖의 외부 데이터 파일(머리의 .data)
        if loc not in shard_names:
            shard_names.append(loc)
    shard_sizes = [os.path.getsize(os.path.join(args.build, s.format(stem=STEMS["base"]))) for s in shard_names]
    result["shards"] = [{"name": n, "size": z} for n, z in zip(shard_names, shard_sizes)]
    sidx = {n: i for i, n in enumerate(shard_names)}
    if args.webnn:
        # 변환기가 쓸 부가 파일: 샤드 목록(manifest)은 그래프 이름마다, LoRA 슬롯 목록은 템플릿 것을 그대로 복사
        result["manifests"], result["copies"] = wnn_side(n_mani)

    entries, consts = [], []
    for name, dtype, dims, loc, off, ln in layouts["base"]:
        si = sidx[loc]
        data_b = shard_bytes(os.path.join(args.build, loc.format(stem=STEMS["base"])))[off:off + ln]
        hits = cand.get(h(data_b))
        if hits:
            key, kind = resolve(name, hits)
            used.setdefault(key, set()).add(kind)
            entries.append({"name": name, "key": key, "kind": kind, "shard": si, "offset": off, "length": ln})
        else:
            data_t = shard_bytes(os.path.join(args.build, loc.format(stem=STEMS["turbo"])))[off:off + ln]
            if data_b != data_t:
                # Turbo LoRA가 바꾼 체크포인트 가중치일 수는 없다(베이스 체크포인트와 안 맞았으므로) → 미확인 가중치
                raise SystemExit(f"[미확인] {name} {dims}: 체크포인트와 안 맞고 베이스·Turbo가 다름")
            consts.append({"name": name, "shard": si, "offset": off, "length": ln, "dtype": dtype, "dims": list(dims),
                           "data": base64.b64encode(data_b).decode()})
    # q8B/q8S는 MatMulNBits 한 쌍 — 변환기는 B 항목에서 둘을 같이 만든다
    # 같은 텐서가 같은 형식으로 여러 자리에 있을 수 있다(WebNN: 머리의 가중치는 샤드와 머리 .data 양쪽) → 첫 자리 + also
    byk, also = {}, {}
    for e in entries:
        d = byk.setdefault(e["key"], {})
        if e["kind"] in d:
            also.setdefault((e["key"], e["kind"]), []).append({"shard": e["shard"], "offset": e["offset"]})
        else:
            d[e["kind"]] = e
    ent_out = []
    for k, d in byk.items():
        w = sd[k]
        if "q8B" in d:
            assert "q8S" in d and set(d) == {"q8B", "q8S"} and not any(kk[0] == k for kk in also), (k, list(d))
            N, K = w.shape
            ent_out.append({"key": k, "kind": "q8", "N": N, "K": K, "shard": d["q8B"]["shard"], "offset": d["q8B"]["offset"],
                            "sshard": d["q8S"]["shard"], "soffset": d["q8S"]["offset"]})
        elif "q8rB" in d:
            # int8 ConvRot 한 쌍. 같은 텐서의 fp16 사본이 머리 .data에 있을 수 있다(final_layer) → 그 자리는 별도 항목
            assert "q8rS" in d and not any(kk[0] == k and kk[1].startswith("q8r") for kk in also), (k, list(d))
            N, K = w.shape
            ent_out.append({"key": k, "kind": "q8r", "N": N, "K": K, "G": ROT if K % ROT == 0 else 0,
                            "shard": d["q8rB"]["shard"], "offset": d["q8rB"]["offset"], "sshard": d["q8rS"]["shard"], "soffset": d["q8rS"]["offset"]})
            for kind, e in d.items():
                if kind in ("q8rB", "q8rS"):
                    continue
                ent_out.append({"key": k, "kind": kind, "shape": list(w.shape), "shard": e["shard"], "offset": e["offset"],
                                **({"also": also[(k, kind)]} if (k, kind) in also else {})})
        else:
            for kind, e in d.items():         # 보통 하나. 같은 텐서가 다른 형식으로 두 자리에 있을 수 있다(머리 .data 등)
                ent_out.append({"key": k, "kind": kind, "shape": list(w.shape), "shard": e["shard"], "offset": e["offset"],
                                **({"also": also[(k, kind)]} if (k, kind) in also else {})})
    result["tensors"] = ent_out
    result["consts"] = consts
    cbytes = sum(c["length"] for c in consts)
    print(f"[shard] 체크포인트 텐서 {len(ent_out)}개 "
          f"({', '.join(f'{k} {sum(1 for e in ent_out if e['kind'] == k)}' for k in sorted({e['kind'] for e in ent_out}))}), "
          f"구조 상수 {len(consts)}개 {cbytes / 1024:.0f}KB")

    # ── 2) 그래프 인라인 initializer (그래프마다) ──
    graphs, used_keys = build_graphs()
    for k, kinds in used_keys.items():
        used.setdefault(k, set()).update(kinds)
    result["graphs"] = graphs

    missing = sorted(set(sd) - set(used))
    if missing:
        raise SystemExit(f"[누락] 그래프 어디에도 안 쓰인 체크포인트 텐서 {len(missing)}개: {missing[:10]}")
    result["keys"] = {k: list(w.shape) for k, w in sd.items()}
    print(f"[cover] 체크포인트 DiT 텐서 {len(sd)}개 전부 사용됨")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, separators=(",", ":"))
    print(f"[done] {args.out} ({os.path.getsize(args.out) / 1024:.0f}KB, {time.time() - t0:.1f}s)")

    if args.check:
        check(result, sd, args.build)


def inline_patches(b, cand, resolve):
    """그래프 바이트 → 체크포인트에서 온 인라인 initializer의 자리 [{name, key, kind, offset, length}]"""
    patches = []
    for t in graph_initializers(b):
        if t["ext"] or not t["raw"]:
            continue
        s, e = t["raw"]
        hits = cand.get(h(b[s:e]))
        if not hits:
            continue
        key, kind = resolve(t["name"], hits)
        patches.append({"name": t["name"], "key": key, "kind": kind, "offset": s, "length": e - s})
    return patches


def add_snapref(args, cand, resolve, w, sd):
    """이미 만든 매핑표에 참조 이미지(SnapRef)용 그래프 절을 더한다. 샤드 배치는 본 그래프와 같으므로(같은 샤드를 가리킨다) 그래프의 인라인 텐서만 본다."""
    m = json.load(open(args.out))
    want = "anima2b-convert-map" + ("-webnn-int8" if w == "_wnndr" else "-webnn" if w else "")
    assert m["format"] == want, f"{args.out}: {m['format']} — 이 옵션({want})의 매핑표가 아님"
    assert m["stems"] == STEMS, (m["stems"], STEMS)
    # 참조 이미지용 그래프는 바탕 그래프(접미사 _sr… 앞까지. 표준의 _srT_f16은 바탕의 _f16)와 같은 텐서를 같은 형식으로 인라인하고 있어야 한다
    # — initializer 이름은 내보내기가 달라 겹치지 않으므로(값으로 찾는다) 패치 대상 (체크포인트 키, 형식)의 집합으로 견준다.
    def base_patches(variant, suf):
        b, kind = suf.split("_sr", 1)
        for cand_key in (variant + b + {"T_f16": "_f16", "Td_f16": "_f16"}.get(kind, ""), variant + b):
            if cand_key in m["graphs"]:
                return cand_key, sorted((pt["key"], pt["kind"]) for pt in m["graphs"][cand_key]["patches"])
        raise SystemExit(f"[snapref] {variant}{suf}: 매핑표에 바탕 그래프가 없음")
    shard_names = {s["name"] for s in m["shards"]}
    graphs, copies, seen_copies = {}, [], set()
    for variant, stem in STEMS.items():
        for suf, optional in snapref_sets(w, args.build, stem):
            fname = stem + actual(args.build, stem, suf) + ".onnx"
            path = os.path.join(args.build, fname)
            if not os.path.exists(path):
                if optional:
                    print(f"[snapref] {fname}: 없음 (없어도 되는 그래프 — 싣지 않음)")
                    continue
                raise SystemExit(f"[snapref] {fname}: --build에 없음")
            b = open(path, "rb").read()
            # 가중치는 본 그래프의 샤드(와 전용 LoRA bin · 페이지가 만드는 lora.bin)만 가리켜야 한다 — 다른 외부 파일을 가리키면 변환 결과로 돌 수 없다
            for t in graph_initializers(b):
                if t["ext"]:
                    loc = t["ext"]["location"].replace(stem, "{stem}")
                    assert loc in shard_names or loc.startswith("snapref_") or loc.endswith("lora.bin"), f"{fname}: 외부 데이터 {loc}"
            patches = inline_patches(b, cand, resolve)
            bk, want_p = base_patches(variant, suf)
            if sorted((pt["key"], pt["kind"]) for pt in patches) != want_p:
                raise SystemExit(f"[snapref] {fname}: 인라인 텐서의 (키, 형식)이 바탕 그래프 {bk}와 다름 — 다른 체크포인트에서 같은 값이 나온다고 볼 수 없다")
            graphs[f"{variant}{suf}"] = {"file": fname, "size": len(b), "sha1": h(b), "patches": patches, **({"optional": True} if optional else {})}
            print(f"[snapref] {fname}: 인라인 체크포인트 텐서 {len(patches)}개{' (없어도 되는 그래프)' if optional else ''}")
            # 곁파일은 페이지가 찾는 이름으로 싣는다: 표준 커널은 논리 이름(<…>_srT.onnx.manifest.json — '빠르게'용에는 따로 없다),
            # WebNN은 고른 그래프의 실제 이름(별칭)
            side = None if (w is None and suf.endswith("_f16")) else (stem + suf + ".onnx" if w is None else fname)
            for e in (".manifest.json", ".lora_manifest.json", ".snapref_manifest.json"):
                if side and os.path.exists(os.path.join(args.build, side + e)):
                    c = "{stem}" + side[len(stem):] + e
                    if variant == "base":
                        seen_copies.add(c)
                        copies.append({"file": c, **({"optional": True} if optional else {})})
                    else:
                        assert c in seen_copies, f"{fname}{e}: 베이스에는 없는 곁파일"
    assert sorted(k[4:] for k in graphs if k.startswith("base")) == sorted(k[5:] for k in graphs if k.startswith("turbo")), "베이스·Turbo의 그래프 구성이 다름"
    m["snapref"] = {"graphs": graphs, "copies": copies}
    with open(args.out, "w") as f:
        json.dump(m, f, separators=(",", ":"))
    print(f"[snapref] 그래프 {len(graphs)}개(변형당 {len(graphs) // 2}), 곁파일 {len(copies)}개/변형 — 인라인 텐서의 (키, 형식)이 전부 바탕 그래프와 같음")
    print(f"[done] {args.out} ({os.path.getsize(args.out) / 1024:.0f}KB)")
    if args.check:
        check_graphs(graphs, sd, args.build, "참조 이미지용 ")


def check_graphs(graphs, sd, build, what=""):
    """베이스 그래프의 패치 자리를 지운 뒤 체크포인트 값으로 다시 채워 원본과 같은지 본다."""
    ok = True
    for gk, g in graphs.items():
        if not gk.startswith("base"):
            continue
        ref = open(os.path.join(build, g["file"]), "rb").read()
        b = bytearray(ref)
        for pt in g["patches"]:
            b[pt["offset"]:pt["offset"] + pt["length"]] = bytes(pt["length"])
        for pt in g["patches"]:
            b[pt["offset"]:pt["offset"] + pt["length"]] = tensor_bytes(sd[pt["key"]], pt["kind"])
        same = bytes(b) == ref
        ok &= same
        if not same:
            print(f"[check] {g['file']}: 다름")
    print(f"[check] {what}베이스 그래프 {sum(1 for k in graphs if k.startswith('base'))}개 {'통과' if ok else '실패'}")
    if not ok:
        sys.exit(1)


def tensor_bytes(w, kind):
    if kind == "f32":
        return w.tobytes()
    if kind == "f32T":
        return np.ascontiguousarray(w.T).tobytes()
    if kind == "f16":
        return w.astype(np.float16).tobytes()
    if kind == "f16T":
        return np.ascontiguousarray(w.T).astype(np.float16).tobytes()
    if kind == "f32r16":
        return w.astype(np.float16).astype(np.float32).tobytes()
    if kind == "f32r16T":
        return np.ascontiguousarray(w.T).astype(np.float16).astype(np.float32).tobytes()
    raise ValueError(kind)


def check(m, sd, build):
    """매핑표 + 체크포인트만으로 베이스 샤드·그래프를 재조립해 원본과 바이트 대조 (JS 변환기와 같은 절차의 파이썬판)."""
    t0 = time.time()
    shards = [bytearray(s["size"]) for s in m["shards"]]
    for e in m["tensors"]:
        w = sd[e["key"]]
        if e["kind"] == "q8":
            q, s = quant8(w)
            shards[e["shard"]][e["offset"]:e["offset"] + q.nbytes] = q.tobytes()
            shards[e["sshard"]][e["soffset"]:e["soffset"] + s.nbytes] = s.tobytes()
        elif e["kind"] == "q8r":
            q, s = quant8rot(np.ascontiguousarray(w.astype(np.float16).astype(np.float32).T), e["G"])
            shards[e["shard"]][e["offset"]:e["offset"] + q.nbytes] = q.tobytes()
            shards[e["sshard"]][e["soffset"]:e["soffset"] + s.nbytes] = s.tobytes()
        else:
            d = tensor_bytes(w, e["kind"])
            for dst in [e] + e.get("also", []):
                shards[dst["shard"]][dst["offset"]:dst["offset"] + len(d)] = d
    for c in m["consts"]:
        shards[c["shard"]][c["offset"]:c["offset"] + c["length"]] = base64.b64decode(c["data"])
    ok = True
    for i, s in enumerate(m["shards"]):
        ref = open(os.path.join(build, s["name"].format(stem=m["stems"]["base"])), "rb").read()
        same = ref == bytes(shards[i])
        ok &= same
        print(f"[check] 샤드 {i}: {'동일' if same else '다름'} ({len(ref)}B)")
    for gk, g in m["graphs"].items():
        if not gk.startswith("base"):
            continue
        ref = open(os.path.join(build, g["file"]), "rb").read()
        b = bytearray(ref)
        for p in g["patches"]:
            b[p["offset"]:p["offset"] + p["length"]] = b"\0" * p["length"]  # 지운 뒤 다시 채워 실제로 다시 쓰는지 확인
        for p in g["patches"]:
            b[p["offset"]:p["offset"] + p["length"]] = tensor_bytes(sd[p["key"]], p["kind"])
        same = bytes(b) == ref
        ok &= same
        print(f"[check] {g['file']}: {'동일' if same else '다름'}")
    print(f"[check] {'통과' if ok else '실패'} ({time.time() - t0:.1f}s)")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

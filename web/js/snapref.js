// Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
// SnapRef(참조 이미지): 전처리 → VAE 인코딩 → 레퍼런스 패스 → K/V 보관 → 생성 호출의 입력. 상태·그래프 설명은 snapref-state.js.
//
// 한 장을 만들 때의 흐름 (queue.js runJob이 snaprefForJob을 부른다):
//   1) 참조 이미지를 원본 노드와 같은 규칙으로 줄인다(1MP 이하, 각 변 16의 배수, lanczos) — 고를 때 한 번 (setSnaprefImage)
//   2) VAE 인코더로 잠재를 만든다 — 이미지마다 한 번
//   3) 레퍼런스 패스: 그 잠재를 σ = 0, 위치 오프셋·모드 벡터·ref 전용 LoRA와 함께 레퍼런스용 그래프에 한 번 통과시켜
//      블록마다 self-attention K/V를 받는다 — (이미지, 모드, 출력 해상도, 모델·LoRA)가 바뀔 때만. 출력 해상도는 최근 두 가지 것을 들고 있다("K/V 보관" 절)
//   4) K/V를 GPU 버퍼로 올려 두고, 조건 호출의 ref_k_i·ref_v_i에 준다. 무조건 호출은 참조 길이 0(tgt 전용 LoRA는 양쪽 다 켠다).
// 출력 해상도가 조건인 이유: 참조 토큰의 위치(RoPE)를 타깃 가운데에 맞춰 옮기는데, 그 오프셋이 타깃 크기에 달렸다.
// 참조는 세 장까지(snap.slots): 2)·3)을 장마다 따로 돌고 K/V를 토큰 축으로 이어 붙인다(원본 노드의 image_2 · kludge 노드의 image_3과 같다). 모드는 장마다 고른다 —
// 원본은 노드 하나에 모드 하나이고 "캐릭터 참조와 그림체 참조를 함께 쓰는 것은 학습한 적이 없다"고 적는다(장마다 다른 모드는 kludge 노드의 mode_2와 같은 실험 기능).
// style 모드는 가지가 있는 어댑터(snapref_v2s_pre1 · v3)에서만: 레퍼런스 패스를 가지가 붙은 그래프(<그래프>_srRs.onnx)로 돈다.
// '두 캐릭터'(v3의 duo 모드, snap.duo): 칸마다 캐릭터 하나 — 캐릭터 칸의 모드가 cs → duo · char → char_duo(char의 mode 행)로 바뀐다(원본 노드 DUO_OF).
//   캐릭터 칸은 두 장까지(DUO_MAX — kludge 노드와 같다). 셋째 장은 '그림체'로 넣는다. 캐릭터 칸이 셋이면 두 캐릭터 없이 읽는다(duoActive).
//   레퍼런스 패스는 duo_ref 가지가 붙은 그래프(<그래프>_srRd), 타깃은 duo_tgt 가지가 붙은 그래프(<그래프>_srTd)로 돈다. duo_tgt는 참조를 읽는 호출에만 켠다
//   (lora_scale3[2] = 1 — 무조건 호출은 0. tgt LoRA 자체는 종전대로 모든 호출). style 칸은 그대로 style. '캐릭터' 블록 줄이기(READ_BLOCKS)는 char_duo에 쓰지 않는다.
// WebNN으로 올린 모델은 3)·4)가 다르다 — 이 파일의 "WebNN 경로" 절.
import { log } from "./dom.js";
import { PATHS } from "./config.js";
import { CTX_LEN, LAT_C } from "./constants.js";
import { HAS_F16, disposeRun, disposeTensor, f32ToF16, loadOrtWebnn, ort } from "./ort.js";
import { llliteMissing } from "./lllite-state.js";
import { cachedFetch, cacheTally, createSession, createWebnnRefSession, loadSnaprefRefSession, loadState, logTally, lowVramRestore, parkForSnapref, parkWebgpuShared, releaseWebnnGen, resizeWebnnDit, restoreWebgpuShared, sess, webnnSnaprefAvailable } from "./loader.js";
import { loraGraphScale } from "./lora.js";
import { encodePrompt } from "./prompt.js";
import { beginPrep, endPrep, prepProgress, prepStep } from "./snapref-prep.js";
import { DUO_MAX, adapterInfo, branchFor, duoActive, duoCount, duoMode, hasSnaprefInputs, idleSnaprefFeed, inBlocks, rowMode, snap } from "./snapref-state.js";

const REF_MEGAPIXELS = 1.0; // 원본 노드의 기본값 (참조를 이 넓이 이하로 줄인다 — 키우지는 않는다)
const ENC_HALO = 16; // 인코더 앞부분을 띠로 나눌 때의 겹침(latent 줄). 수용영역이 위 11 / 아래 10줄이라 11 이상이면 한 번에 돌린 것과 같다
const ENC_ROWS = 32; // 띠 하나의 코어 높이(latent 줄)
const ENC_FEAT = 384; // 인코더 앞부분 출력의 채널 수
const HIDDEN = 2048;

// ───────── 1) 전처리 ─────────
// PIL(Pillow)의 LANCZOS 리사이즈를 그대로 옮긴 것 — 원본 노드가 comfy.utils.common_upscale(…, "lanczos")로 PIL을 부른다.
// 가로 → 세로 두 번, 8비트 고정소수점(22비트) 계수, 중간 결과도 8비트로 반올림한다(Pillow src/libImaging/Resample.c).
const PRECISION_BITS = 22;
function lanczosCoeffs(inSize, outSize) {
  const scale = inSize / outSize,
    fscale = Math.max(scale, 1),
    support = 3 * fscale,
    ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2),
    kk = new Float64Array(outSize * ksize);
  const sinc = (x) => (x === 0 ? 1 : Math.sin(x * Math.PI) / (x * Math.PI));
  const lanczos = (x) => (x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale,
      ss = 1 / fscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = lanczos((x + xmin - center + 0.5) * ss);
      kk[xx * ksize + x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) {
      const k = ww !== 0 ? kk[xx * ksize + x] / ww : kk[xx * ksize + x];
      kk[xx * ksize + x] = Math.trunc(k < 0 ? -0.5 + k * (1 << PRECISION_BITS) : 0.5 + k * (1 << PRECISION_BITS));
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}
const clip8 = (v) => {
  const x = Math.floor(v / (1 << PRECISION_BITS));
  return x < 0 ? 0 : x > 255 ? 255 : x;
};
// src: Uint8 RGB 묶음(채널 3), w×h → dw×dh
function resizeLanczos(src, w, h, dw, dh) {
  let cur = src,
    cw = w;
  if (dw !== w) {
    const { bounds, kk, ksize } = lanczosCoeffs(w, dw),
      out = new Uint8Array(dw * h * 3);
    for (let y = 0; y < h; y++)
      for (let xx = 0; xx < dw; xx++) {
        const xmin = bounds[xx * 2],
          n = bounds[xx * 2 + 1];
        let s0 = 1 << (PRECISION_BITS - 1),
          s1 = s0,
          s2 = s0;
        for (let x = 0; x < n; x++) {
          const k = kk[xx * ksize + x],
            p = (y * w + xmin + x) * 3;
          s0 += cur[p] * k;
          s1 += cur[p + 1] * k;
          s2 += cur[p + 2] * k;
        }
        const q = (y * dw + xx) * 3;
        out[q] = clip8(s0);
        out[q + 1] = clip8(s1);
        out[q + 2] = clip8(s2);
      }
    cur = out;
    cw = dw;
  }
  if (dh !== h) {
    const { bounds, kk, ksize } = lanczosCoeffs(h, dh),
      out = new Uint8Array(cw * dh * 3);
    for (let yy = 0; yy < dh; yy++) {
      const ymin = bounds[yy * 2],
        n = bounds[yy * 2 + 1];
      for (let x = 0; x < cw; x++) {
        let s0 = 1 << (PRECISION_BITS - 1),
          s1 = s0,
          s2 = s0;
        for (let y = 0; y < n; y++) {
          const k = kk[yy * ksize + y],
            p = ((ymin + y) * cw + x) * 3;
          s0 += cur[p] * k;
          s1 += cur[p + 1] * k;
          s2 += cur[p + 2] * k;
        }
        const q = (yy * cw + x) * 3;
        out[q] = clip8(s0);
        out[q + 1] = clip8(s1);
        out[q + 2] = clip8(s2);
      }
    }
    cur = out;
  }
  return cur;
}
// 원본 노드 _encode_image의 크기 규칙: 넓이를 megapixels 이하로(키우지 않음), 각 변을 16의 배수로 내림
function refSize(w, h, megapixels = REF_MEGAPIXELS) {
  const s = Math.min(1, Math.sqrt((megapixels * 1024 * 1024) / (w * h)));
  return [Math.max(16, Math.floor(Math.trunc(w * s) / 16) * 16), Math.max(16, Math.floor(Math.trunc(h * s) / 16) * 16)];
}
// ComfyUI는 이미지를 float32(값/255)로 들고 있다가 리사이즈 직전에 255를 곱해 uint8로 '버림'한다 — 몇몇 값은 1 내려간다. 그대로 따른다.
const U8_ROUNDTRIP = Uint8Array.from({ length: 256 }, (_, v) => Math.trunc(Math.fround(255 * Math.fround(v / 255))));

// 이미지 파일(또는 Blob) → 참조 { seq, name, width, height, data: Float32Array CHW [-1, 1] }. 알파는 흰 배경에 합성한다.
let imageSeq = 0;
async function prepareReference(file, megapixels = snap.megapixels) {
  const bmp = await createImageBitmap(file, { colorSpaceConversion: "none" });
  const w = bmp.width,
    h = bmp.height;
  const cv = new OffscreenCanvas(w, h),
    cx = cv.getContext("2d", { willReadFrequently: true });
  cx.fillStyle = "#fff";
  cx.fillRect(0, 0, w, h);
  cx.drawImage(bmp, 0, 0);
  bmp.close();
  const rgba = cx.getImageData(0, 0, w, h).data,
    rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = U8_ROUNDTRIP[rgba[i]];
    rgb[j + 1] = U8_ROUNDTRIP[rgba[i + 1]];
    rgb[j + 2] = U8_ROUNDTRIP[rgba[i + 2]];
  }
  const [dw, dh] = refSize(w, h, megapixels);
  const out = resizeLanczos(rgb, w, h, dw, dh),
    n = dw * dh,
    data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) data[c * n + i] = Math.fround(out[i * 3 + c] / 255) * 2 - 1;
  return { seq: ++imageSeq, name: file.name ?? "", srcWidth: w, srcHeight: h, width: dw, height: dh, data };
}
// slot번 칸의 참조 이미지를 바꾼다(null이면 지움). 받아 둔 잠재·K/V는 다음 생성 때 새로 만든다.
async function setSnaprefImage(file, slot = 0) {
  const img = file ? await prepareReference(file) : null;
  snap.slots[slot].image = img;
  snap.enabled = snap.slots.some((s) => s.image);
  return img;
}

// ───────── 비용 줄이기: 단색 배경의 토큰 빼기 ─────────
// 참조를 읽는 비용은 참조 토큰 수에 비례한다(self-attention의 key가 그만큼 늘어난다). 캐릭터 설정화처럼 배경이 단색이면 토큰의 절반 넘게가 배경이다 —
// 레퍼런스 패스는 그림 전체로 돌고(값이 달라지지 않게), 받아 둔 K/V에서 배경 토큰만 뺀다. 토큰 하나 = 그림의 16×16 조각, 행 우선.
// 돌려주는 값: 조각마다 1(남김) / 0(뺌)인 Uint8Array. 배경이 단색이 아니거나 뺄 것이 적으면 null(그대로 쓴다).
const BG_TOL = 0.1; // 배경색에서 이만큼([-1, 1] 눈금, 약 13/255) 안이면 배경으로 본다
function foregroundTokens(img) {
  if (img.fg !== undefined) return img.fg;
  const W = img.width,
    H = img.height,
    wp = W / 16,
    hp = H / 16,
    n = W * H,
    d = img.data;
  // 조각의 채널별 평균 [r, g, b]
  const mean = (py, px) => {
    const s = [0, 0, 0];
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let c = 0; c < 3; c++) s[c] += d[c * n + (py * 16 + y) * W + px * 16 + x];
    return s.map((v) => v / 256);
  };
  // 조각의 모든 화소가 색 col에서 BG_TOL 안인가
  const flat = (py, px, col) => {
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) for (let c = 0; c < 3; c++) if (Math.abs(d[c * n + (py * 16 + y) * W + px * 16 + x] - col[c]) > BG_TOL) return false;
    return true;
  };
  // 배경색 = 네 귀퉁이 조각의 평균. 귀퉁이가 저마다 단색이고 서로 같은 색일 때만 단색 배경으로 본다
  const corners = [
    [0, 0],
    [0, wp - 1],
    [hp - 1, 0],
    [hp - 1, wp - 1],
  ];
  const bg = corners.map(([y, x]) => mean(y, x)).reduce((a, m) => a.map((v, c) => v + m[c] / 4), [0, 0, 0]);
  img.fg = null;
  if (!corners.every(([y, x]) => flat(y, x, bg))) return null;
  // 배경 = 배경색 단색인 조각 가운데 그림 가장자리에서 이어진 것만(4방향). 인물 안쪽의 같은 색 면(흰 배경 위의 흰 옷 등)은 윤곽에 막혀 남는다
  const fgRaw = new Uint8Array(hp * wp).fill(1),
    stack = [];
  const visit = (y, x) => {
    if (y < 0 || y >= hp || x < 0 || x >= wp || !fgRaw[y * wp + x] || !flat(y, x, bg)) return;
    fgRaw[y * wp + x] = 0;
    stack.push(y, x);
  };
  for (let x = 0; x < wp; x++) visit(0, x), visit(hp - 1, x);
  for (let y = 0; y < hp; y++) visit(y, 0), visit(y, wp - 1);
  while (stack.length) {
    const x = stack.pop(),
      y = stack.pop();
    visit(y - 1, x), visit(y + 1, x), visit(y, x - 1), visit(y, x + 1);
  }
  // 윤곽 바깥 한 칸까지 남긴다(가장자리의 문맥)
  const keep = new Uint8Array(hp * wp);
  let kept = 0;
  for (let y = 0; y < hp; y++)
    for (let x = 0; x < wp; x++) {
      let k = 0;
      for (let dy = -1; dy <= 1 && !k; dy++) for (let dx = -1; dx <= 1 && !k; dx++) k = y + dy >= 0 && y + dy < hp && x + dx >= 0 && x + dx < wp ? fgRaw[(y + dy) * wp + x + dx] : 0;
      keep[y * wp + x] = k;
      kept += k;
    }
  if (kept === 0 || kept > 0.85 * hp * wp) return null;
  // 남기는 수를 TOKEN_ALIGN의 배수로 올린다 — 남긴 것 바로 옆의 배경 조각을 더 남긴다(아래 TOKEN_ALIGN 설명)
  for (let i = 0; kept % TOKEN_ALIGN && i < hp * wp; i++) {
    const y = (i / wp) | 0,
      x = i % wp;
    if (keep[i] || !((x > 0 && keep[i - 1]) || (x < wp - 1 && keep[i + 1]) || (y > 0 && keep[i - wp]) || (y < hp - 1 && keep[i + wp]))) continue;
    keep[i] = 1;
    kept++;
  }
  img.fg = keep;
  return keep;
}
// WebNN(DirectML)은 참조 토큰 수가 8의 배수가 아니면 느린 경로를 탄다 — 2026-12-01 실측(Turbo fp16 1024², 한 장): 토큰 1760개 4.5초 · 4056개 5.6초인데
// 1980개(4의 배수)와 939개(홀수)는 6.0초였다. 그래서 토큰 수를 8의 배수로 맞춘다: 배경을 뺄 때는 배경 조각을 몇 개 더 남기고(위),
// 빼지 않는 WebNN 참조는 끝의 몇 개(7개 이하, 그림의 오른쪽 아래 구석)를 뺀다(referencePass).
const TOKEN_ALIGN = 8;
// 이 참조에서 읽게 될 토큰 수(화면 안내용 — snapref-ui.js). WebNN이 끝에서 몇 개 더 빼는 것은 세지 않는다.
function referenceTokens(img, trim = snap.trimBg) {
  const keep = trim ? foregroundTokens(img) : null;
  return keep ? keep.reduce((a, b) => a + b, 0) : (img.width / 16) * (img.height / 16);
}
// K/V 하나에서 keep인 토큰만 남긴다. 표준 (1, T, 2048) — 행을 고른다 / WebNN K (1,16,128,T) — 열을 고른다 · V (1,16,T,128) — 헤드마다 행을 고른다
function pickTokens({ data, dims }, keep, kept) {
  const T = keep.length,
    idx = [];
  for (let i = 0; i < T; i++) if (keep[i]) idx.push(i);
  if (dims.length === 3) {
    const w = dims[2],
      out = new data.constructor(kept * w);
    idx.forEach((t, j) => out.set(data.subarray(t * w, (t + 1) * w), j * w));
    return { data: out, dims: [1, kept, w] };
  }
  if (dims[3] === T) {
    const rows = dims[1] * dims[2],
      out = new data.constructor(rows * kept);
    for (let r = 0; r < rows; r++) for (let j = 0; j < kept; j++) out[r * kept + j] = data[r * T + idx[j]];
    return { data: out, dims: [1, dims[1], dims[2], kept] };
  }
  const w = dims[3],
    out = new data.constructor(dims[1] * kept * w);
  for (let h = 0; h < dims[1]; h++) idx.forEach((t, j) => out.set(data.subarray((h * T + t) * w, (h * T + t + 1) * w), (h * kept + j) * w));
  return { data: out, dims: [1, dims[1], kept, w] };
}

// ───────── 2) VAE 인코딩 ─────────
// 인코더는 앞부분(conv·정규화만 — 가로 띠로 나눠 돌린다)과 뒷부분(어텐션 + 뒤쪽 conv, latent 해상도)으로 나뉘어 있다.
// 한 번에 돌리면 실행 순간 GPU가 약 9GB까지 오르고, 띠로 나누면 약 5GB다. 결과는 같다(겹침이 수용영역보다 넓다).
// 출력은 Wan21 정규화까지 끝난 잠재(fp16) — DiT의 latent 입력에 그대로 넣는다.
// onProgress: (비율, 하는 일)
async function encodeReference(img, onProgress = () => {}) {
  const base = PATHS.snapref.encoder,
    dataUrl = base + ".onnx.data",
    opts = { executionProviders: ["webgpu"] };
  const hits = cacheTally();
  const data = await cachedFetch(dataUrl, (f) => onProgress(f * 0.3), hits);
  const ext = () => [{ path: dataUrl.split("/").pop(), data, get: () => cachedFetch(dataUrl, () => {}, true) }];
  const front = await createSession(await cachedFetch(base + "_front.onnx", () => {}, hits), opts, ext());
  let back = null;
  try {
    back = await createSession(await cachedFetch(base + "_back.onnx", () => {}, hits), opts, ext());
    logTally("참조 이미지 인코더", hits);
    const IH = img.height,
      IW = img.width,
      H = IH / 8,
      W = IW / 8,
      fOut = front.outputNames[0],
      bIn = back.inputNames.find((n) => n !== "image");
    const feat = new Float32Array(ENC_FEAT * H * W);
    for (let s0 = 0; s0 < H; s0 += ENC_ROWS) {
      const s1 = Math.min(H, s0 + ENC_ROWS),
        i0 = Math.max(0, s0 - ENC_HALO),
        i1 = Math.min(H, s1 + ENC_HALO),
        ph = (i1 - i0) * 8,
        fh = i1 - i0;
      const strip = new Float32Array(3 * ph * IW);
      for (let c = 0; c < 3; c++) strip.set(img.data.subarray(c * IH * IW + i0 * 8 * IW, c * IH * IW + i1 * 8 * IW), c * ph * IW);
      const st = new ort.Tensor("float32", strip, [1, 3, ph, IW]);
      const o = await front.run({ image: st });
      const f = o[fOut].data; // (1, 384, 1, fh, W)
      for (let c = 0; c < ENC_FEAT; c++) feat.set(f.subarray(c * fh * W + (s0 - i0) * W, c * fh * W + (s1 - i0) * W), c * H * W + s0 * W);
      disposeTensor(st);
      disposeRun(o);
      onProgress(0.3 + 0.6 * (s1 / H));
    }
    // 뒷부분은 image를 모양으로만 쓴다(값은 읽지 않는다) — 같은 크기의 0 텐서를 넘긴다
    const ft = new ort.Tensor("float32", feat, [1, ENC_FEAT, 1, H, W]),
      zt = new ort.Tensor("float32", new Float32Array(3 * IH * IW), [1, 3, IH, IW]);
    const o = await back.run({ [bIn]: ft, image: zt });
    const lat = o.latent.data.slice(); // fp16 (Float16Array 또는 비트 패턴 Uint16Array)
    disposeTensor(ft);
    disposeTensor(zt);
    disposeRun(o);
    return { seq: img.seq, data: lat, h: H, w: W };
  } finally {
    await front.release().catch(() => {});
    if (back) await back.release().catch(() => {});
  }
}

// ───────── 3) 레퍼런스 패스 ─────────
// 파이썬 round와 같은 짝수 반올림 (원본이 위치 오프셋을 round()로 구한다 — Math.round는 0.5 경계에서 한 칸 어긋난다)
const roundHalfEven = (x) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));
// 참조 토큰의 위치 오프셋 (t, h, w): 시간축은 어댑터의 ref_t, 공간은 타깃 가운데에 맞춘다. latH·latW = 타깃 latent, refH·refW = 참조 latent
function refOffsets(info, latH, latW, refH, refW) {
  const hp = Math.floor(refH / 2),
    wp = Math.floor(refW / 2);
  return [info.ref_t, roundHalfEven(Math.floor(latH / 2) / 2 - hp / 2), roundHalfEven(Math.floor(latW / 2) / 2 - wp / 2)];
}
const f16 = (f32) => (HAS_F16 ? new Float16Array(f32) : f32ToF16(f32));
// 그 모드의 레퍼런스 패스가 타는 가지의 접미("s" = style, "d" = duo_ref, "" = 가지 없음). 가지를 타는 모드는 가지가 붙은 레퍼런스 패스용 그래프(<그래프>_srR<접미>.onnx)로 돈다.
const refSfx = (info, mode) => branchFor(info, mode, "ref")?.suffix ?? "";
// 이 참조들의 타깃 호출이 duo_tgt 가지를 타는가(캐릭터 칸이 두 캐릭터 모드) — 원본 mix: 읽는 그림 가운데 하나라도 그 모드면 켠다
const usesTgtBranch = (info, refs) => refs.some((r) => branchFor(info, r.mode, "tgt"));
// 두 캐릭터용 그래프가 없는 모델: 칸의 모드를 두 캐릭터 이전으로 돌린다(duo → cs, char_duo → char)
const UNDUO = { duo: "cs", char_duo: "char" };
const withoutDuo = (refs) => refs.map((r) => (UNDUO[r.mode] ? { ...r, mode: UNDUO[r.mode] } : r));
const sayRef = (m) => log(m, "dim"); // 화면 표시는 prepStep(snapref-prep.js)이 한다
// 아직 잠재가 없는 참조를 인코딩한다 (snap.latents: 이미지 seq → 잠재)
async function ensureLatents(refs) {
  const todo = refs.filter((r, i) => !snap.latents.has(r.image.seq) && refs.findIndex((o) => o.image.seq === r.image.seq) === i);
  for (const [n, { image: img }] of todo.entries()) {
    const t0 = performance.now();
    sayRef(`참조 이미지 인코딩 (${img.width}×${img.height})...`);
    snap.latents.set(img.seq, await encodeReference(img, (f) => prepProgress((n + f) / todo.length)));
    log(`참조 이미지 인코딩 끝 (${((performance.now() - t0) / 1000).toFixed(1)}s)`, "dim");
  }
}
function checkModes(info, todo) {
  for (const { ref } of todo) {
    const ok = info.modes.includes(rowMode(ref.mode)) && (!UNDUO[ref.mode] || (info.modes.includes("duo") && !!branchFor(info, ref.mode, "ref")));
    if (!ok) throw new Error(`이 어댑터에는 "${ref.mode}" 모드가 없음 (있는 모드: ${info.modes.join(", ")})`);
  }
}

// todo([{ ref: { image, mode, trim, blocks } }])의 K/V 조각을 만든다 → [{ tokens, blocks, cpu: { ref_k_i / ref_v_i: { data(fp16 배열), dims } } }] (todo 순서).
// blocks([첫, 끝])가 있으면 그 블록의 K/V만 들어 있다.
// 참조마다 따로 돈다(원본 노드와 같다 — 장마다 자기 크기로 타깃 가운데에 놓인다). 모드도 장마다 다를 수 있다.
async function runReferencePasses(job, latH, latW, todo) {
  const info = await adapterInfo();
  checkModes(info, todo);
  // 참조 쪽 문맥은 빈 캡션(원본 노드의 기본값). 텍스트 인코더가 올라와 있는 지금 만들어 둔다
  const ctx = await encodePrompt("", false);
  // 생성용 세션을 전부 내리고(GPU를 비우고) 인코딩과 레퍼런스 패스를 돈 뒤 다시 올린다. 못 내리면 겹쳐서 돈다(GPU를 더 쓴다).
  const groups = groupRefs(todo, info, stdKey);
  const parked = await parkForSnapref(job.modelKey);
  beginPrep(prepSteps(todo, groups, parked));
  if (!parked) log("참조 이미지 — 생성용 모델을 올려 둔 채로 준비합니다(모델 캐시를 쓸 수 없어 내렸다 올리지 못함 — GPU 메모리를 더 씁니다)", "dim");
  try {
    await prepStep("encode");
    await ensureLatents(todo.map((t) => t.ref));
    const open = (lat, sfx) => loadSnaprefRefSession(job.modelKey, prepProgress, sfx);
    return await referencePasses(latH, latW, todo, info, ctx, open, groups);
  } finally {
    disposeTensor(ctx.ctx);
    if (parked) {
      sayRef("참조 이미지 — 생성용 모델 다시 올리는 중...");
      await prepStep("restore");
      await lowVramRestore(prepProgress);
    }
    endPrep();
  }
}
// 세션 하나로 돌 수 있는 참조끼리 묶어 돈다(groupRefs) — sessionKey(lat, sfx)가 같은 것끼리: 가지(그래프가 다르다), WebNN이면 참조 크기도(형상 고정).
// openRef(lat, sfx) = 레퍼런스 패스용 세션을 만든다(표준: _srR · _srRs · _srRd 그래프의 WebGPU 세션 · WebNN: 참조 크기로 고정한 WebNN 세션). 없으면 null.
function groupRefs(todo, info, sessionKey) {
  const groups = new Map();
  todo.forEach((t, i) => {
    const { image } = t.ref,
      k = sessionKey({ h: image.height / 8, w: image.width / 8 }, refSfx(info, t.ref.mode)); // 잠재의 크기 = 참조 크기 / 8 (encodeReference)
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(i);
  });
  return [...groups.values()];
}
const stdKey = (lat, sfx) => sfx;
const wnnKey = (lat, sfx) => `${sfx}|${lat.h}x${lat.w}`;
// 화면에 보일 준비 단계 (snapref-prep.js): 인코딩(할 것이 있으면) → 묶음마다 세션 올리기 · 패스 → 생성용 세션 되돌리기
const prepSteps = (todo, groups, restore) => [
  ...(todo.some((t) => !snap.latents.has(t.ref.image.seq)) ? ["encode"] : []),
  ...groups.flatMap(() => ["load", "pass"]),
  ...(restore ? ["restore"] : []),
];
async function referencePasses(latH, latW, todo, info, ctx, openRef, groups) {
  const out = new Array(todo.length);
  for (const idx of groups) {
    const first = todo[idx[0]].ref,
      sfx = refSfx(info, first.mode);
    sayRef("참조 이미지 — 레퍼런스 패스용 모델 올리는 중...");
    await prepStep("load");
    const ref = await openRef(snap.latents.get(first.image.seq), sfx);
    if (!ref) throw new Error(sfx ? `이 모델에는 "${first.mode}" 모드의 레퍼런스 패스용 그래프가 없음` : "이 모델에는 SnapRef 레퍼런스 패스용 그래프가 없음");
    try {
      await prepStep("pass");
      for (const [n, i] of idx.entries()) {
        out[i] = await referencePass(ref, todo[i].ref, latH, latW, info, ctx);
        prepProgress((n + 1) / idx.length);
      }
    } finally {
      await ref.release().catch(() => {});
    }
  }
  return out;
}
// 참조 하나를 레퍼런스용 세션에 한 번 통과시킨다. K/V는 그래프가 낸 레이아웃 그대로 받아 둔다: 표준 (1, 토큰, 2048) / WebNN K (1,16,128,토큰) · V (1,16,토큰,128).
async function referencePass(ref, { image: img, mode, trim, blocks }, latH, latW, info, ctx) {
  const lat = snap.latents.get(img.seq),
    mi = info.modes.indexOf(rowMode(mode)), // char_duo는 char 행(원본 row_mode)
    own = [];
  const t = (type, data, dims) => {
    const x = new ort.Tensor(type, data, dims);
    own.push(x);
    return x;
  };
  let out = null;
  const t0 = performance.now();
  try {
    const feed = {
      latent: t("float16", lat.data, [1, LAT_C, 1, lat.h, lat.w]),
      timesteps: t("float32", new Float32Array(1), [1]), // σ = 0
      context: ctx.ctx,
      pos_off: t("float32", Float32Array.from(refOffsets(info, latH, latW, lat.h, lat.w)), [3]),
      mode_vec: t("float32", Float32Array.from(info.mode_embed[mi]), [1, 1, HIDDEN]),
      lora_scale3: t("float32", Float32Array.of(1, 0, refSfx(info, mode) ? 1 : 0), [3]), // (ref, tgt, 가지 — style · duo_ref)
    };
    if (ref.inputNames.includes("context_v")) feed.context_v = ctx.ctx; // 참조 쪽 문맥에는 음수 가중치가 없다 — value용도 같은 텐서
    if (ref.inputNames.includes("negpip_mask")) feed.negpip_mask = t("float16", f16(new Float32Array(CTX_LEN).fill(1)), [1, CTX_LEN, 1]); // 옛 형태의 그래프
    if (ref.inputNames.includes("lora_scale")) feed.lora_scale = t("float32", Float32Array.of(loraGraphScale()), [1]); // 사용자 LoRA는 레퍼런스 패스에도 같은 강도로
    const names = ref.outputNames.filter((n) => n.startsWith("kv_") && inBlocks(blocks, n)); // 읽을 블록의 K/V만 받는다(snapref-state.js READ_BLOCKS)
    sayRef("참조 이미지 — 레퍼런스 패스...");
    out = await ref.run(feed, names);
    const cpu = {};
    for (const n of names) cpu[n.replace("kv_", "ref_")] = { data: out[n].data.slice(), dims: out[n].dims.slice() };
    const vd = out[names.find((n) => n.startsWith("kv_v_"))].dims; // V: 표준 (1, 토큰, 2048) / WebNN (1, 16, 토큰, 128)
    let tokens = vd[vd.length - 2],
      note = "";
    let keep = trim ? foregroundTokens(img) : null; // 단색 배경의 토큰을 뺀다("비용 줄이기" 절). 배경이 단색이 아니면 그대로
    if (keep && keep.length === tokens) note = "배경";
    else {
      // WebNN 레이아웃(4차원)이고 토큰 수가 TOKEN_ALIGN의 배수가 아니면 끝의 몇 개를 뺀다(느린 경로를 피한다 — TOKEN_ALIGN 설명)
      keep = vd.length === 4 && tokens % TOKEN_ALIGN ? new Uint8Array(tokens).fill(1).fill(0, tokens - (tokens % TOKEN_ALIGN)) : null;
      note = "끝";
    }
    if (keep) {
      const kept = keep.reduce((a, b) => a + b, 0);
      for (const n of Object.keys(cpu)) cpu[n] = pickTokens(cpu[n], keep, kept);
      note = ` (${note} ${tokens - kept}개 뺌)`;
      tokens = kept;
    } else note = "";
    log(`참조 준비 끝 — ${img.width}×${img.height}, 토큰 ${tokens}${note}, 모드 ${mode}${blocks ? `, 블록 ${blocks.join("~")}` : ""} (레퍼런스 패스 ${((performance.now() - t0) / 1000).toFixed(1)}s)`, "ok");
    return { tokens, cpu, blocks: blocks ?? null };
  } finally {
    disposeRun(out);
    own.forEach(disposeTensor);
  }
}

// ───────── 4) K/V를 GPU에 올려 두기 ─────────
// 세션이 전부 내려가면 ORT가 WebGPU 디바이스를 새로 만든다(모델 교체·저VRAM 모드) — 그때는 CPU 사본에서 다시 올린다.
function dropGpu(kv) {
  if (!kv || !kv.gpu) return;
  for (const b of [...(kv.gpu.bufs ?? []), ...(kv.gpu.mls ?? [])]) {
    try {
      b.destroy();
    } catch {}
  }
  kv.gpu = null;
}
// 조각들을 토큰 축으로 이어 붙여 올린다. 표준 레이아웃 (1, 토큰, 2048)은 조각을 차례로 쓰면 그대로 이어 붙인 것이다 — CPU에서 합친 사본을 만들지 않는다.
// 블록마다 그 블록을 읽는 조각만 잇는다(조각마다 읽는 블록이 다를 수 있다 — READ_BLOCKS). 아무도 읽지 않는 블록은 여기에 없다 → 호출부의 길이 0 입력이 그대로 간다.
async function uploadKv(kv) {
  const device = await ort.env.webgpu.device;
  if (kv.gpu && kv.gpu.device === device) return kv.gpu.feed;
  dropGpu(kv);
  const bufs = [],
    feed = {};
  for (const name of new Set(kv.parts.flatMap((p) => Object.keys(p.cpu)))) {
    const parts = kv.parts.filter((p) => p.cpu[name]);
    const size = parts.reduce((n, p) => n + p.cpu[name].data.byteLength, 0);
    const buf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    let off = 0;
    for (const p of parts) {
      device.queue.writeBuffer(buf, off, p.cpu[name].data);
      off += p.cpu[name].data.byteLength;
    }
    bufs.push(buf);
    feed[name] = ort.Tensor.fromGpuBuffer(buf, { dataType: "float16", dims: [1, parts.reduce((n, p) => n + p.tokens, 0), HIDDEN] });
  }
  kv.gpu = { device, bufs, feed };
  return feed;
}

// ───────── K/V 보관 ─────────
// K/V 조각 하나 = (참조 이미지, 모드, 출력 해상도)의 레퍼런스 패스 결과. 출력 해상도마다 다르다(위치 오프셋).
// 지금 고른 참조들의 조각을 최근 두 해상도까지 CPU에 들고 있어, 해상도를 번갈아 쓰거나 참조 하나만 바꿀 때 레퍼런스 패스(세션을 내렸다 올리는 것까지 수십 초)를
// 다시 돌지 않는다 — 원본 노드(68f635b)의 캐시 2칸과 같은 생각. 조각 하나가 RAM 약 0.9GB(참조 1MP, fp16) → 참조 2장 × 해상도 2가지면 약 3.7GB.
// 일부 블록만 읽는 조각(캐릭터 모드 — 7블록)은 그 4분의 1이다.
// snap.kvCache = { base, sizes, parts }: base = 조각들이 함께 따르는 조건(모델·가중치 세대, WebNN이면 레이아웃도) — 바뀌면 전부 버린다.
//   sizes = 최근에 쓴 출력 해상도("HxW" latent, 최근 것이 앞), parts = Map("<seq>|<모드>[|trim][|b<첫>-<끝>]@<HxW>" → { sig, size, tokens, blocks, cpu }).
// snap.kv = 지금 쓰는 묶음 { id, size, tokens(합), parts(참조 순서), gpu, layout } — GPU에는 이것만 올려 둔다.
const KV_SIZES = 2;
const refSig = (r) => `${r.image.seq}|${r.mode}${r.trim ? "|trim" : ""}${r.blocks ? `|b${r.blocks.join("-")}` : ""}`;
// 참조마다 읽을 블록을 붙인다(모드에 따라 — snapref-state.js READ_BLOCKS). all = 전부 읽는다(WebNN에서 줄인 그래프를 못 쓰는 장)
const withBlocks = (refs, all = false) => refs.map((r) => ({ ...r, blocks: all ? null : (snap.readBlocks[r.mode] ?? null) }));
function clearKv() {
  dropGpu(snap.kv);
  snap.kv = null;
  snap.kvCache.parts.clear();
  snap.kvCache.sizes = [];
  snap.kvCache.base = "";
}
// 묶음 하나를 버린다 (올리다 실패했을 때 — 다음 장에서 다시 만든다)
function forgetKv(kv) {
  if (!kv) return;
  dropGpu(kv);
  for (const p of kv.parts) snap.kvCache.parts.delete(`${p.sig}@${p.size}`);
  if (snap.kv === kv) snap.kv = null;
}
// refs([{ image, mode }])의 size 해상도 묶음을 지금 쓰는 묶음으로 만든다. 받아 둔 조각이 없는 참조만 make(todo)로 만든다(레퍼런스 패스).
async function ensureKv(base, size, refs, make, layout) {
  const c = snap.kvCache;
  if (c.base !== base) {
    clearKv();
    c.base = base;
  }
  c.sizes = [size, ...c.sizes.filter((s) => s !== size)].slice(0, KV_SIZES);
  const sigs = refs.map(refSig),
    seqs = refs.map((r) => r.image.seq);
  // 지금 고른 참조의, 최근 두 해상도의 조각만 남긴다. 잠재도 지금 고른 참조 것만.
  for (const [k, p] of c.parts) if (!c.sizes.includes(p.size) || !sigs.includes(p.sig)) c.parts.delete(k);
  for (const seq of [...snap.latents.keys()]) if (!seqs.includes(seq)) snap.latents.delete(seq);
  const id = `${size}#${sigs.join(",")}`;
  if (snap.kv && snap.kv.id === id) return snap.kv;
  dropGpu(snap.kv); // 다른 묶음의 GPU 사본을 놓는다 — 레퍼런스 패스가 돌 때도 GPU가 비어 있게
  snap.kv = null;
  const todo = refs.map((ref, i) => ({ ref, sig: sigs[i] })).filter((t, i, a) => !c.parts.has(`${t.sig}@${size}`) && a.findIndex((o) => o.sig === t.sig) === i);
  const px = size
    .split("x")
    .reverse()
    .map((n) => n * 8)
    .join("×");
  if (todo.length) {
    const made = await make(todo);
    todo.forEach((t, i) => c.parts.set(`${t.sig}@${size}`, { sig: t.sig, size, ...made[i] }));
    if (todo.length < new Set(sigs).size) log(`참조 이미지 — 나머지는 받아 둔 K/V를 다시 씀 (${px})`, "dim");
  } else log(`참조 이미지 — 받아 둔 K/V를 다시 씀 (${px})`, "dim");
  const parts = sigs.map((s) => c.parts.get(`${s}@${size}`));
  snap.kv = { id, size, tokens: parts.reduce((n, p) => n + p.tokens, 0), parts, gpu: null, layout };
  return snap.kv;
}

// 받아 둔 잠재·K/V 가운데 지금 칸에 없는 참조의 것을 버린다 (참조를 지우거나 바꿀 때). 칸이 다 비면 전부 버린다.
function clearSnaprefCache() {
  const seqs = snap.slots.filter((s) => s.image).map((s) => s.image.seq);
  if (!seqs.length) {
    clearKv();
    snap.latents.clear();
    return;
  }
  const keep = (sig) => seqs.includes(Number(sig.split("|")[0]));
  if (snap.kv && !snap.kv.parts.every((p) => keep(p.sig))) {
    dropGpu(snap.kv);
    snap.kv = null;
  }
  for (const [k, p] of snap.kvCache.parts) if (!keep(p.sig)) snap.kvCache.parts.delete(k);
  for (const seq of [...snap.latents.keys()]) if (!seqs.includes(seq)) snap.latents.delete(seq);
}

// ───────── 생성 한 장의 입력 ─────────
// 큐에 넣을 때의 참조 상태 (queue.js enqueueGenerate): { refs: [{ image, mode, trim }, …] } — 칸 순서대로, 채운 칸만. 참조를 쓰지 않으면 null.
// '두 캐릭터'를 켰으면(어댑터에 duo가 있고 캐릭터 칸이 두 장 이하일 때만 켜진다) 캐릭터 칸의 모드를 두 캐릭터 모드로 적는다(cs → duo, char → char_duo).
function snapshotSnapref() {
  const duo = duoActive();
  if (snap.duo && !duo && duoCount() > DUO_MAX) log(`참조 이미지 — 두 캐릭터는 캐릭터 칸 ${DUO_MAX}장까지(지금 ${duoCount()}장). 두 캐릭터 없이 생성`, "err");
  const refs = snap.slots.filter((s) => s.image).map((s) => ({ image: s.image, mode: duoMode(s.mode, duo), trim: !!snap.trimBg }));
  return snap.enabled && refs.length ? { refs } : null;
}
// 생성 정보에 적을 말: "cs" / "char+style" / "duo+duo"
const snaprefLabel = (sr) => sr.refs.map((r) => r.mode).join("+");

// 이 장의 DiT 호출에 더할 입력 { pos, neg, used, dispose }. pos = 조건 호출, neg = 무조건 호출(참조 길이 0).
// 타깃용 그래프가 아니면 빈 입력, 참조를 쓰지 않는 장이면 전부 0(원래 그래프와 같은 값).
async function snaprefForJob(job, latH, latW) {
  const none = { pos: {}, neg: {}, used: false, dispose() {} };
  if (sess.dit.precision === "webnn") return snaprefFeedWebnn(job, none); // 세션은 webnnSessionForJob이 이미 맞춰 놓았다
  if (!hasSnaprefInputs(sess.dit)) {
    // 참조를 켠 채 올렸는데도 타깃용 그래프가 아니면(requestedSnapref) 이 모델에 SnapRef용 그래프가 없는 것이다 — 다시 로드해도 달라지지 않는다.
    // 참조를 켜기 전에 올린 모델이면 다시 로드하면 적용된다(생성 중이라 자동으로 다시 올리지 못한 경우).
    if (job.snapref)
      log(
        sess.dit.requestedSnapref
          ? "참조 이미지 — 이 모델에는 SnapRef용 그래프가 없음. 참조 없이 생성"
          : "참조 이미지 — 지금 로드된 모델에는 적용되지 않음(모델을 다시 로드하면 적용). 참조 없이 생성",
        "dim",
      );
    return none;
  }
  const idle = idleSnaprefFeed(sess.dit);
  const off = { pos: idle.feed, neg: idle.feed, used: false, dispose: () => idle.own.forEach(disposeTensor) };
  if (!job.snapref) return off;
  if (job.speed) {
    log("참조 이미지 — SPEED(도중에 해상도가 바뀜)에서는 쓰지 않음. 참조 없이 생성", "dim");
    return off;
  }
  try {
    const info = await adapterInfo();
    let refs = job.snapref.refs;
    // '두 캐릭터': duo_tgt 가지가 붙은 타깃용 그래프(_srTd)로 올라와 있어야 한다. 아니면(그 모델에 없음 · 켜기 전에 올린 모델) 두 캐릭터 없이
    if (usesTgtBranch(info, refs) && sess.dit.snaprefKind !== "Td") {
      log(sess.dit.requestedSnapref === "Td" ? "참조 이미지 — 이 모델에는 두 캐릭터용 그래프가 없음. 두 캐릭터 없이 생성" : "참조 이미지 — 지금 로드된 모델에는 두 캐릭터가 적용되지 않음(모델을 다시 로드하면 적용). 두 캐릭터 없이 생성", "dim");
      refs = withoutDuo(refs);
    }
    const duo = usesTgtBranch(info, refs);
    const base = [job.modelKey, loadState.ditGen].join("|");
    const kv = await ensureKv(base, `${latH}x${latW}`, withBlocks(refs), (todo) => runReferencePasses(job, latH, latW, todo));
    const refFeed = await uploadKv(kv); // 읽지 않는 블록은 여기에 없다 → on.feed의 길이 0 입력이 간다
    idle.own.forEach(disposeTensor);
    // tgt 전용 LoRA는 참조를 쓰는 장의 모든 호출에 켠다. duo_tgt 가지(셋째 칸)는 참조를 읽는 호출(조건 호출)에만
    const on = idleSnaprefFeed(sess.dit, [0, 1, 0]),
      onRef = duo ? idleSnaprefFeed(sess.dit, [0, 1, 1]) : on;
    const dispose = () => new Set([...on.own, ...onRef.own]).forEach(disposeTensor);
    return { pos: { ...onRef.feed, ...refFeed }, neg: on.feed, used: true, dispose };
  } catch (e) {
    console.error(e);
    log(`참조 이미지를 쓰지 못함 — ${e.message}. 참조 없이 생성`, "err");
    return off;
  }
}

// ───────── WebNN 경로 ─────────
// WebNN은 형상이 고정이라 참조 길이 0을 받지 못하고, 세션끼리 가중치를 나누지 않는다(세션 하나가 가중치 한 벌). 그래서 세션을 장에 맞춰 바꾼다:
//   참조를 쓰는 장   생성용 세션 내림 → 인코딩(WebGPU) → 레퍼런스 패스용 세션(<그래프>_srR, 참조 크기) → K/V를 CPU로 → 내림
//                    → 타깃용 세션(<그래프>_srT, 타깃 크기 + 참조 토큰 수 고정) → K/V를 GPU 텐서(MLTensor)로 올림
//   참조를 안 쓰는 장 원래 그래프의 세션(해상도만 맞춘다)
// 참조가 여러 장이면 레퍼런스 패스용 세션을 참조 크기마다 만든다(크기가 같으면 한 번). 타깃용 세션의 참조 토큰 수는 모든 장의 합이다.
// K/V는 그래프의 MatMul 피연산자 레이아웃 그대로다: ref_k_i (1,16,128,토큰) · ref_v_i (1,16,토큰,128), fp16.
// 타깃용 그래프에는 pos_off·mode_vec·tgt 전용 LoRA 스케일이 상수로 굳혀 있어 입력은 참조 K/V뿐이다.
// 무조건 호출(CFG > 1)은 참조를 읽지 않아야 하는데 참조 길이를 0으로 줄 수 없다 → 가림 변형(<그래프>_srTb)을 쓴다:
//   q·k 내적에 P칸(16)이 덧붙어 있다(q 쪽 1, 타깃 key 쪽 0). 참조 key 입력은 128 + P행이고, 덧붙인 행에 b/P를 넣으면 그 key의 점수에 b가 더해진다.
//   조건 호출 = 레퍼런스 패스의 K에 0행을 붙인 것(b = 0), 무조건 호출 = 덧붙인 행이 −30000/P인 텐서 하나를 블록 28개에 같이 준다(내용은 0, V는 조건 쪽 그대로).
//   스텝 시간은 같고 GPU를 약 2.4GB 더 쓴다(2026-11-29 실측) — 그래서 CFG 1인 장은 가림 없는 그래프를 쓴다.
// 일부 블록만 읽기(READ_BLOCKS): 참조 토큰 수(ref_n)가 모든 블록 공용이라 블록별로 길이를 달리 줄 수 없다 → 참조가 전부 같은 범위만 읽는 장에서만,
//   그 밖의 블록의 이어 붙이기를 걷어낸 변형(<그래프>_srT_b14-20 · _srTb_b14-20)으로 세션을 만든다(s.refTag). 변형이 없거나 범위가 섞이면 전부 읽는다.
// queue.js runJob이 장을 시작할 때 부른다(동적 WebNN 세션일 때): 이 장의 해상도·참조에 맞는 세션으로 만들어 둔다.
async function webnnSessionForJob(job) {
  const key = job.modelKey,
    H = job.pxH / 8,
    W = job.pxW / 8;
  const mask = job.cfg > 1; // 무조건 호출이 있는 장
  const fits = (refN, tag = "", duo = false) =>
    !sess.dit.released &&
    (sess.dit.refN || 0) === refN &&
    (!refN || (!!sess.dit.refPad === mask && (sess.dit.refTag || "") === tag && !!sess.dit.refDuo === duo)) &&
    sess.dit.staticLat.h === H &&
    sess.dit.staticLat.w === W &&
    !(job.lllite && llliteMissing(sess.dit)); // 구도 제어 모듈은 세션을 만들 때 끼운다(loader.js withLllite)
  // 해상도가 바뀌었거나 참조를 지운 장 — 세션을 다시 만드는 10초 안팎도 준비로 보인다
  const plain = async () => {
    if (fits(0)) return;
    beginPrep(["restore"], "모델 준비");
    try {
      await prepStep("restore");
      await resizeWebnnDit(key, H, W, 0, false, "", prepProgress);
    } finally {
      endPrep();
    }
  };
  if (!job.snapref) return plain();
  if (!(await webnnSnaprefAvailable(key, mask))) {
    log(`참조 이미지 — 이 모델의 WebNN 그래프에는 SnapRef용 그래프가 없음${mask ? "(CFG > 1용)" : ""}. 참조 없이 생성`, "dim");
    return plain();
  }
  try {
    // K/V는 가림 여부와 무관하다(레퍼런스 패스는 같다). 올려 둔 텐서의 모양만 다르다 → 가림 여부가 바뀌면 CPU 사본에서 다시 올린다(uploadKvWebnn)
    const base = ["webnn", key, loadState.ditGen].join("|");
    // 참조가 전부 같은 블록 범위만 읽고 그 변형 그래프가 있으면 줄여 읽는다. 아니면 전부 읽는다(조각도 28블록 것으로 만든다)
    // '두 캐릭터': duo 가지가 붙은 변형(_srTd · _srTbd + _srRd)이 있어야 한다. 없으면 두 캐릭터 없이
    const info = await adapterInfo();
    let src = job.snapref.refs;
    if (usesTgtBranch(info, src) && !(await webnnSnaprefAvailable(key, mask, "", true))) {
      log(`참조 이미지 — 이 모델의 WebNN 그래프에는 두 캐릭터용 그래프가 없음${mask ? "(CFG > 1용)" : ""}. 두 캐릭터 없이 생성`, "dim");
      src = withoutDuo(src);
    }
    const duo = usesTgtBranch(info, src);
    let refs = withBlocks(src);
    const tags = new Set(refs.map((r) => (r.blocks ? r.blocks.join("-") : "")));
    let tag = tags.size === 1 && !duo ? [...tags][0] : ""; // 블록 줄인 변형에는 duo 가지가 없다(char_duo는 줄이지 않는다)
    if (tag && !(await webnnSnaprefAvailable(key, mask, tag))) tag = "";
    if (!tag) refs = withBlocks(src, true);
    const kv = await ensureKv(base, `${H}x${W}`, refs, (todo) => runReferencePassesWebnn(job, H, W, todo), "webnn");
    kv.tag = tag;
    kv.duo = duo;
    if (!fits(kv.tokens, tag, duo)) {
      beginPrep(["restore"]); // 받아 둔 K/V를 쓰는 장은 여기서 시작한다
      await prepStep("restore");
      if (!(await resizeWebnnDit(key, H, W, kv.tokens, mask, tag, prepProgress, duo))) throw new Error("타깃용 세션을 만들지 못함");
    }
  } catch (e) {
    console.error(e);
    log(`참조 이미지를 쓰지 못함 — ${e.message}. 참조 없이 생성`, "err");
    await plain();
  } finally {
    endPrep();
  }
}
async function runReferencePassesWebnn(job, latH, latW, todo) {
  const info = await adapterInfo();
  checkModes(info, todo);
  const ctx = await encodePrompt("", false); // 참조 쪽 문맥은 빈 캡션
  const groups = groupRefs(todo, info, wnnKey);
  beginPrep(prepSteps(todo, groups, true)); // 끝은 webnnSessionForJob (타깃용 세션까지 만든 뒤)
  // 생성용 WebNN 세션을 먼저 내려 GPU를 비운다(인코딩은 WebGPU에서 돈다). 다시 올리는 것은 webnnSessionForJob의 몫이다.
  try {
    await releaseWebnnGen(job.modelKey);
    // 인코딩은 WebGPU에서 돈다 — 남아 있는 WebGPU 세션(TE·어댑터·VAE·픽셀 헤드)을 내렸다가 인코딩 뒤 다시 올려야 인코더의 실행 버퍼가 GPU에 남지 않는다
    if (todo.some((t) => !snap.latents.has(t.ref.image.seq))) {
      await prepStep("encode");
      const parked = await parkWebgpuShared();
      try {
        await ensureLatents(todo.map((t) => t.ref));
      } finally {
        if (parked) await restoreWebgpuShared(parked);
      }
    }
    const open = (lat, sfx) => createWebnnRefSession(job.modelKey, lat.h, lat.w, sfx, prepProgress);
    return await referencePasses(latH, latW, todo, info, ctx, open, groups);
  } finally {
    disposeTensor(ctx.ctx);
  }
}
// K/V를 MLTensor로 올려 둔다(세션과 같은 MLContext). CPU 사본은 그대로 둔다 — 해상도나 가림 여부가 바뀌면 거기서 다시 올린다("K/V 보관" 절).
// 컨텍스트를 못 만든 브라우저에서는 CPU 텐서를 그대로 넘긴다(스텝마다 올라가 느리다).
// 가림 변형 세션(s.refPad = P)이면 K를 128 + P행으로 올리고(덧붙인 행 0), 무조건 호출용 입력(feedNeg)도 만든다.
// 두 캐릭터 세션(s.refDuo)은 lora_scale3이 입력이다 — 조건 호출 (0, 1, 1) · 무조건 호출 (0, 1, 0)(duo_tgt 가지는 참조를 읽는 호출에만).
const MASK_BIAS = -30000; // 참조 key의 점수에 더할 값 (fp16 범위 안에서 softmax 가중치가 0이 된다)
const F16 = HAS_F16 ? Float16Array : null;
// 조각들을 토큰 축으로 이어 붙인 텐서 하나의 데이터: K (1,16,128 + P,R) — 행마다 조각을 차례로 / V (1,16,R,128) — 헤드마다 조각을 차례로. R = 토큰 합
function joinWebnn(parts, name, R, P) {
  const isK = name.startsWith("ref_k_");
  if (parts.length === 1 && !(isK && P)) return parts[0].cpu[name].data;
  const rows = 128 + P,
    out = new parts[0].cpu[name].data.constructor(isK ? 16 * rows * R : 16 * R * 128);
  let off = 0;
  for (const p of parts) {
    const d = p.cpu[name].data,
      r = p.tokens;
    if (isK) for (let h = 0; h < 16; h++) for (let i = 0; i < 128; i++) out.set(d.subarray((h * 128 + i) * r, (h * 128 + i + 1) * r), (h * rows + i) * R + off);
    else for (let h = 0; h < 16; h++) out.set(d.subarray(h * r * 128, (h + 1) * r * 128), (h * R + off) * 128);
    off += r;
  }
  return out;
}
async function uploadKvWebnn(kv, s) {
  const mlctx = s.wnnDyn.ctx,
    ortW = await loadOrtWebnn(),
    P = s.refPad || 0;
  if (kv.gpu && kv.gpu.ctx === mlctx && kv.gpu.pad === P && kv.gpu.duo === !!s.refDuo) return kv.gpu;
  if (P && !F16) throw new Error("이 브라우저에는 Float16Array가 없어 무조건 호출용 가림 입력을 만들 수 없음");
  dropGpu(kv);
  const mls = [];
  const put = async (data, dims) => {
    if (!mlctx) return new ortW.Tensor("float16", data, dims);
    const ml = await mlctx.createTensor({ dataType: "float16", shape: dims, writable: true });
    mlctx.writeTensor(ml, data);
    mls.push(ml);
    return ortW.Tensor.fromMLTensor(ml, { dataType: "float16", dims });
  };
  const feed = {},
    R = kv.tokens,
    rows = 128 + P;
  for (const name of Object.keys(kv.parts[0].cpu)) {
    const isK = name.startsWith("ref_k_");
    feed[name] = await put(joinWebnn(kv.parts, name, R, P), isK ? [1, 16, rows, R] : [1, 16, R, 128]); // K의 덧붙인 P행은 0
  }
  let feedNeg = feed;
  if (P) {
    const m = new F16(16 * rows * R);
    for (let h = 0; h < 16; h++) m.fill(MASK_BIAS / P, (h * rows + 128) * R, (h + 1) * rows * R);
    const mt = await put(m, [1, 16, rows, R]);
    feedNeg = { ...feed };
    for (const name of Object.keys(feed)) if (name.startsWith("ref_k_")) feedNeg[name] = mt;
  }
  if (s.refDuo) {
    feed.lora_scale3 = new ortW.Tensor("float32", Float32Array.of(0, 1, 1), [3]);
    if (feedNeg === feed) feedNeg = { ...feed };
    feedNeg.lora_scale3 = new ortW.Tensor("float32", Float32Array.of(0, 1, 0), [3]);
  }
  kv.gpu = { ctx: mlctx, mls, feed, feedNeg, pad: P, duo: !!s.refDuo };
  return kv.gpu;
}
async function snaprefFeedWebnn(job, none) {
  const s = sess.dit;
  if (!job.snapref) return none;
  if (!s.wnnDyn) log("참조 이미지 — 이 모델의 WebNN 그래프(정적)에서는 쓰지 않음. 참조 없이 생성", "dim");
  else if (job.speed) log("참조 이미지 — SPEED(도중에 해상도가 바뀜)에서는 쓰지 않음. 참조 없이 생성", "dim");
  if (!s.refN || !snap.kv || snap.kv.layout !== "webnn" || snap.kv.tokens !== s.refN || (snap.kv.tag || "") !== (s.refTag || "") || !!snap.kv.duo !== !!s.refDuo) return none; // 참조 없이 만드는 까닭은 webnnSessionForJob이 이미 알렸다
  try {
    const g = await uploadKvWebnn(snap.kv, s);
    return { pos: g.feed, neg: g.feedNeg, used: true, dispose() {} };
  } catch (e) {
    // 타깃용 세션은 참조 입력 없이 돌 수 없다 — 이 장은 실패로 끝나고(큐가 알린다), 받아 둔 K/V를 버려 다음 장에서 다시 만든다
    forgetKv(snap.kv);
    throw e;
  }
}
// 모델을 다시 로드하면(다른 모델·LoRA 반영·옵션 변경) WebNN 컨텍스트가 바뀐다 — 옛 컨텍스트에 올려 둔 K/V를 놓는다(GPU 약 1GB).
// CPU 사본은 남지만 다시 로드하면 가중치 세대(loadState.ditGen)가 달라져, 다음에 참조를 쓰는 장에서 전부 버리고 새로 만든다.
if (typeof document !== "undefined")
  document.addEventListener("anima:load-done", () => {
    const g = snap.kv && snap.kv.gpu;
    if (g && "mls" in g && !(sess.dit && sess.dit.wnnDyn && sess.dit.wnnDyn.ctx === g.ctx)) dropGpu(snap.kv);
  });

export { adapterInfo, clearSnaprefCache, prepareReference, referenceTokens, refOffsets, refSize, resizeLanczos, setSnaprefImage, snaprefForJob, snaprefLabel, snapshotSnapref, webnnSessionForJob };

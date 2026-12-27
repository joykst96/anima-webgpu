// 구도 제어(LLLite)의 전처리기: 그림 파일 → 생성 크기의 조건 그림(RGB 바이트).
//   as    그대로 — 선화·깊이 그림처럼 이미 만들어 둔 조건 그림
//   gray  흑백 — 밝기(RGB → YUV의 Y). 사진·일러스트의 구도와 명암을 함께 넘긴다
//   line  선화 — 밝기를 주변 평균으로 나눠 선만 남긴다(흰 바탕에 검은 선). 모델을 쓰지 않는다
//   canny 외곽선 — OpenCV의 Canny와 같은 절차(소벨 3×3 · |gx| + |gy| · 문턱 100/200, 검은 바탕에 흰 선)
//   depth 깊이 — Depth Anything V2 Small(Apache-2.0, 46MB). 가까울수록 밝다
// 비율이 다르면 가운데를 기준으로 자른 뒤(ComfyUI의 crop="center") Lanczos로 맞춘다.
import { PATHS } from "./config.js";
import { cachedFetch } from "./loader.js";
import { disposeRun, disposeTensor, f16ToF32, ort } from "./ort.js";
import { resizeLanczos } from "./snapref.js";

let seq = 0;
const nextSeq = () => ++seq; // 조건 그림의 재료마다 하나 — 인코딩 결과를 다시 쓸지 가리는 열쇠(lllite.js)

// w×h 그림에서 W:H 비율로 자를 가운데 부분
function cropBox(w, h, W, H) {
  const cw = Math.min(w, Math.round((h * W) / H)),
    ch = Math.min(h, Math.round((w * H) / W));
  return { width: w, height: h, cw, ch, x0: (w - cw) >> 1, y0: (h - ch) >> 1 };
}
function cropCenter(rgb, w, h, W, H) {
  const { cw, ch, x0, y0 } = cropBox(w, h, W, H);
  if (cw === w && ch === h) return { rgb, w, h };
  const out = new Uint8Array(cw * ch * 3);
  for (let y = 0; y < ch; y++) out.set(rgb.subarray(((y0 + y) * w + x0) * 3, ((y0 + y) * w + x0 + cw) * 3), y * cw * 3);
  return { rgb: out, w: cw, h: ch };
}
const spread = (g, n, f = (v) => v) => {
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = Math.max(0, Math.min(255, Math.round(f(g[i]))));
  return out;
};
function luma(rgb, n) {
  const g = new Float32Array(n);
  for (let i = 0; i < n; i++) g[i] = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2];
  return g;
}
function blur(g, w, h, sigma) {
  const r = Math.max(1, Math.ceil(sigma * 3)),
    k = Float32Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = k.reduce((a, b) => a + b, 0);
  const pass = (src, n, m, step, line) => {
    const out = new Float32Array(src.length);
    for (let j = 0; j < m; j++)
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let d = -r; d <= r; d++) s += k[d + r] * src[j * line + Math.max(0, Math.min(n - 1, i + d)) * step];
        out[j * line + i * step] = s / sum;
      }
    return out;
  };
  return pass(pass(g, w, h, 1, w), h, w, w, 1);
}
// 선화: 미리 살짝 흐려 잡티를 줄이고, 주변보다 어두운 정도를 선의 진하기로 쓴다. 선 굵기가 해상도를 따라가게 σ를 짧은 변에 맞춘다
function lineArt(rgb, W, H) {
  const n = W * H,
    s = Math.min(W, H) / 1024,
    fine = blur(luma(rgb, n), W, H, 0.8 * s + 0.2),
    wide = blur(fine, W, H, 4 * s),
    out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = 1 - (fine[i] + 8) / (wide[i] + 8); // 8: 어두운 면의 잡음을 선으로 키우지 않게
    out[i] = 255 * (1 - Math.max(0, Math.min(1, (d - 0.03) * 6)));
  }
  return spread(out, n);
}
function canny(rgb, W, H, low = 100, high = 200) {
  const n = W * H,
    g = luma(rgb, n).map(Math.round),
    mag = new Float32Array(n),
    gx = new Float32Array(n),
    gy = new Float32Array(n);
  const at = (x, y) => g[Math.max(0, Math.min(H - 1, y)) * W + Math.max(0, Math.min(W - 1, x))];
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      gx[i] = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1);
      gy[i] = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1);
      mag[i] = Math.abs(gx[i]) + Math.abs(gy[i]);
    }
  const m = (x, y) => (x < 0 || y < 0 || x >= W || y >= H ? 0 : mag[y * W + x]);
  const out = new Uint8Array(n),
    stack = [];
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = y * W + x,
        v = mag[i];
      if (v <= low) continue;
      const ax = Math.abs(gx[i]),
        ay = Math.abs(gy[i]);
      let a, b; // 기울기 방향의 앞뒤 화소보다 커야 선(비최대 억제)
      if (ay < ax * 0.4142) [a, b] = [m(x - 1, y), m(x + 1, y)];
      else if (ay > ax * 2.4142) [a, b] = [m(x, y - 1), m(x, y + 1)];
      else {
        const d = gx[i] * gy[i] < 0 ? -1 : 1;
        [a, b] = [m(x - d, y - 1), m(x + d, y + 1)];
      }
      if (!(v > a && v >= b)) continue;
      out[i] = 1;
      if (v > high) {
        out[i] = 2;
        stack.push(i);
      }
    }
  while (stack.length) {
    const i = stack.pop(),
      x = i % W,
      y = (i / W) | 0;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const X = x + dx,
          Y = y + dy,
          j = Y * W + X;
        if (X < 0 || Y < 0 || X >= W || Y >= H || out[j] !== 1) continue;
        out[j] = 2;
        stack.push(j);
      }
  }
  return spread(out, n, (v) => (v === 2 ? 255 : 0));
}

// ── 깊이 (Depth Anything V2 Small — export/lllite/export_depth.py) ──
const POS_GRID = 37,
  POS_DIM = 384;
// DINOv2의 위치 임베딩 보간: 37×37을 rows×cols로 bicubic(a = −0.75), 배율은 (rows + 0.1) / 37 · (cols + 0.1) / 37 (PyTorch의 scale_factor 식)
function depthPos(pos, rows, cols) {
  const out = new Float32Array((1 + rows * cols) * POS_DIM);
  out.set(pos.subarray(0, POS_DIM));
  const A = -0.75;
  const near = (t) => (A + 2) * t ** 3 - (A + 3) * t ** 2 + 1,
    far = (t) => A * t ** 3 - 5 * A * t ** 2 + 8 * A * t - 4 * A;
  const axis = (n) =>
    Array.from({ length: n }, (_, i) => {
      const x = ((i + 0.5) * POS_GRID) / (n + 0.1) - 0.5,
        x0 = Math.floor(x),
        t = x - x0;
      return [far(1 + t), near(t), near(1 - t), far(2 - t)].map((w, k) => [Math.max(0, Math.min(POS_GRID - 1, x0 - 1 + k)), w]);
    });
  const ys = axis(rows),
    xs = axis(cols);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const o = (1 + r * cols + c) * POS_DIM;
      for (const [y, wy] of ys[r])
        for (const [x, wx] of xs[c]) {
          const p = (1 + y * POS_GRID + x) * POS_DIM,
            w = wy * wx;
          for (let d = 0; d < POS_DIM; d++) out[o + d] += w * pos[p + d];
        }
    }
  return out;
}
async function depthRaw(crop, onProgress) {
  // 짧은 변 518 이상, 14의 배수 (원본 전처리의 lower_bound)
  const s = 518 / Math.min(crop.w, crop.h),
    w = Math.max(518, Math.round((crop.w * s) / 14) * 14),
    h = Math.max(518, Math.round((crop.h * s) / 14) * 14),
    n = w * h;
  const small = resizeLanczos(crop.rgb, crop.w, crop.h, w, h),
    chw = new Float32Array(3 * n);
  const mean = [0.485, 0.456, 0.406],
    std = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) chw[c * n + i] = (small[i * 3 + c] / 255 - mean[c]) / std[c];
  const base = PATHS.lllite + "depth_anything_v2_small";
  const [graph, posBytes] = [await cachedFetch(base + ".onnx", onProgress, true), await cachedFetch(base + ".pos.bin", () => {}, true)];
  const pos = depthPos(f16ToF32(new Uint16Array(posBytes.buffer, posBytes.byteOffset, posBytes.byteLength / 2)), h / 14, w / 14);
  const sess = await ort.InferenceSession.create(graph, { executionProviders: ["webgpu"] });
  const feed = { image: new ort.Tensor("float32", chw, [1, 3, h, w]), pos: new ort.Tensor("float32", pos, [1, pos.length / POS_DIM, POS_DIM]) };
  let out, d;
  try {
    out = await sess.run(feed);
    d = Float32Array.from(out.depth.data);
  } finally {
    Object.values(feed).forEach(disposeTensor);
    disposeRun(out);
    await sess.release();
  }
  let lo = Infinity,
    hi = -Infinity;
  for (const v of d) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return { d: d.map((v) => ((v - lo) / (hi - lo || 1)) * 255), w, h };
}
// 추정 결과(그림 전체, 0~255) → 그림의 (x0, y0, cw, ch) 부분을 W×H로 선형 보간(모서리 맞춤)
function depthFit({ d, w, h }, { width, height, x0: cx, y0: cy, cw, ch }, W, H) {
  const g = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = ((cy + (y * (ch - 1)) / (H - 1)) * (h - 1)) / (height - 1),
      y0 = Math.min(h - 2, Math.floor(fy)),
      ty = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = ((cx + (x * (cw - 1)) / (W - 1)) * (w - 1)) / (width - 1),
        x0 = Math.min(w - 2, Math.floor(fx)),
        tx = fx - x0,
        i = y0 * w + x0;
      g[y * W + x] = (d[i] * (1 - tx) + d[i + 1] * tx) * (1 - ty) + (d[i + w] * (1 - tx) + d[i + w + 1] * tx) * ty;
    }
  }
  return spread(g, W * H, Math.floor);
}

// 파일 → 조건 그림의 재료 { seq, name, width, height, map(kind, W, H, onProgress) → RGB 바이트 }. 투명한 곳은 흰색으로 본다.
async function imageSource(file) {
  const bm = await createImageBitmap(file),
    { width, height } = bm,
    cv = new OffscreenCanvas(width, height),
    cx = cv.getContext("2d", { willReadFrequently: true });
  cx.fillStyle = "#fff";
  cx.fillRect(0, 0, width, height);
  cx.drawImage(bm, 0, 0);
  bm.close();
  const px = cx.getImageData(0, 0, width, height).data,
    rgb = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    rgb[i * 3] = px[i * 4];
    rgb[i * 3 + 1] = px[i * 4 + 1];
    rgb[i * 3 + 2] = px[i * 4 + 2];
  }
  const made = new Map(); // 최근에 만든 조건 그림 (전처리 · 크기별)
  let depth = null; // 깊이 추정은 그림마다 한 번
  const make = async (kind, W, H, onProgress) => {
    if (kind === "depth") {
      depth ??= depthRaw({ rgb, w: width, h: height }, onProgress).catch((e) => {
        depth = null;
        throw e;
      });
      return depthFit(await depth, cropBox(width, height, W, H), W, H);
    }
    const crop = cropCenter(rgb, width, height, W, H);
    const fit = resizeLanczos(crop.rgb, crop.w, crop.h, W, H);
    if (kind === "gray") return spread(luma(fit, W * H), W * H);
    if (kind === "line") return lineArt(fit, W, H);
    if (kind === "canny") return canny(fit, W, H);
    return fit;
  };
  return {
    seq: nextSeq(),
    name: file.name,
    width,
    height,
    map: (kind, W, H, onProgress = () => {}) => {
      const key = `${kind}|${W}x${H}`;
      if (!made.has(key)) {
        const p = make(kind, W, H, onProgress);
        made.set(key, p);
        p.catch(() => made.delete(key));
        if (made.size > 4) made.delete(made.keys().next().value);
      }
      return made.get(key);
    },
  };
}
// 조건 그림을 캔버스에 (미리보기)
function drawRgb(canvas, rgb, W, H) {
  canvas.width = W;
  canvas.height = H;
  const cx = canvas.getContext("2d"),
    im = cx.createImageData(W, H);
  for (let i = 0; i < W * H; i++) {
    im.data[i * 4] = rgb[i * 3];
    im.data[i * 4 + 1] = rgb[i * 3 + 1];
    im.data[i * 4 + 2] = rgb[i * 3 + 2];
    im.data[i * 4 + 3] = 255;
  }
  cx.putImageData(im, 0, 0);
}

export { drawRgb, imageSource, nextSeq };

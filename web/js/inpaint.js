// 인페인트: 그림의 칠한 곳만 다시 그린다. 화면은 편집한 그림과 마스크를 넘기고(addInpaint), 생성(generate.js)은 여기 것을 세 군데서 쓴다.
//   1) 시작 전   그림을 VAE로 인코딩해 둔다 (encodeEdit — 그림마다 한 번)
//   2) 샘플링    뒤쪽 시그마만 돌고(tailSigmas), 스텝마다 칠하지 않은 곳을 원본으로 되돌린다(createInpaint) — ComfyUI의 KSampler(denoise) + SetLatentNoiseMask와 같은 식
//   3) 디코드 뒤 칠하지 않은 곳을 원본 화소로 덮는다 (composite) — VAE를 한 번 거치며 흐려지는 것을 막는다. 경계는 넓힌 띠 안에서 섞는다
// 디노이즈가 높으면 칠한 곳이 원본을 거의 못 보고 그려져 주변과 어긋난다 → 전용 LLLite(kohya-ss anima-lllite-inpainting-v2)가 주변을 읽게 한다.
// 구도 제어와 같은 방법으로 그래프에 끼운다(lllite-state.js의 칸 "inpaint"). 끼울 수 없는 모델에서는 2)만으로 돈다.
import { $t } from "./i18n.js";
import { PATHS } from "./config.js";
import { LAT_C } from "./constants.js";
import { addSource, sourceMap } from "./control-map.js";
import { log } from "./host.js";
import { isActive, ll } from "./lllite-state.js";
import { toF32 } from "./ort.js";
import { checkPrep } from "./prep-gate.js";
import { lowVramRestore, parkForSnapref, parkWebgpuShared, restoreWebgpuShared, sess } from "./sessions.js";
import { encodePixels } from "./snapref.js";
import { beginPrep, endPrep, prepProgress, prepStep } from "./snapref-prep.js";

// 칠한 곳을 이만큼(화소) 넓혀 다시 그린다: 지울 물건의 테두리가 마스크 바로 밖에 남지 않게, 그리고 경계를 섞을 자리로 쓴다
const GROW = 16;

// ── 편집 결과 읽기 ──
async function readPixels(blob) {
  const bm = await createImageBitmap(blob, { colorSpaceConversion: "none" }),
    { width, height } = bm,
    cx = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  cx.drawImage(bm, 0, 0);
  bm.close();
  return { width, height, px: cx.getImageData(0, 0, width, height).data };
}
// 반지름 r의 정사각형 평균 (그림 밖은 세지 않는다). 가로 · 세로로 나눠 누적합으로 구한다
function boxMean(src, W, H, r) {
  const pass = (a, n, lines, step, line) => {
    const out = new Float32Array(a.length),
      sum = new Float64Array(n + 1);
    for (let j = 0; j < lines; j++) {
      for (let i = 0; i < n; i++) sum[i + 1] = sum[i] + a[j * line + i * step];
      for (let i = 0; i < n; i++) {
        const lo = Math.max(0, i - r),
          hi = Math.min(n, i + r + 1);
        out[j * line + i * step] = (sum[hi] - sum[lo]) / (hi - lo);
      }
    }
    return out;
  };
  return pass(pass(src, W, H, 1, W), H, W, W, 1);
}
const dilate = (mask, W, H, r) => (r > 0 ? boxMean(mask, W, H, r).map((v) => (v > 1e-7 ? 1 : 0)) : mask);
// 칠한 곳(0 · 1) → { area: 다시 그릴 곳(0 · 1), blend: 결과를 얹는 비율(0~1) }. blend는 칠한 곳에서 1이고 넓힌 띠 안에서 0까지 내려간다 — area 밖은 늘 0
function growMask(mask, W, H, grow) {
  const area = dilate(mask, W, H, grow),
    r = grow >> 2; // 반지름 r로 두 번 흐리면 2r까지 번진다: 칠한 곳 + 2r에서 시작해 + 4r(≤ grow)에서 끝난다
  if (!r) return { area, blend: mask };
  return { area, blend: boxMean(boxMean(dilate(mask, W, H, 2 * r), W, H, r), W, H, r) };
}
let reads = 0;
let lastRead = null; // 마지막 그림의 화소와 잠재 { id, width, px, latent } — 칠한 곳만 바꾼 것이면 인코딩을 다시 하지 않는다
function encodedOf(width, px) {
  const a = new Uint32Array(px.buffer),
    b = lastRead?.width === width && new Uint32Array(lastRead.px.buffer);
  return b && a.length === b.length && a.every((v, i) => v === b[i]) ? lastRead : (lastRead = { id: ++reads, width, px, latent: null });
}
// 화면이 부른다: { image, mask } = 같은 크기의 PNG(흰색 = 다시 그릴 곳), 크기는 생성 크기 그대로 → { seq, image: 그림의 번호(칠한 곳만 다르면 같다), width, height, full: 전체를 다시 그리는가 }.
// mask가 없으면 초안(draft): 편집하는 동안 모델과 그림 인코딩만 미리 준비한다(prepare.js · encodeBeforeLoad). 생성에는 쓰지 않는다 — 생성을 누르면 화면이 마스크와 함께 다시 넘긴다
// grow = 0이면 넓히지도 섞지도 않는다(ComfyUI와 견줄 때)
async function addInpaint({ image, mask, grow = GROW }) {
  const { width: W, height: H, px } = await readPixels(image);
  if (W % 16 || H % 16) throw new Error($t("queue.resNotMultiple16"));
  const put = (edit) => ({ seq: addSource(Object.assign(() => condition(edit), { edit })), image: edit.read.id, width: W, height: H });
  if (!mask) return { ...put({ width: W, height: H, px, read: encodedOf(W, px) }), draft: true };
  const m = await readPixels(mask);
  if (m.width !== W || m.height !== H) throw new Error($t("inpaint.sizeMismatch"));
  const painted = new Float32Array(W * H);
  for (let i = 0; i < painted.length; i++) painted[i] = m.px[i * 4] >= 128 ? 1 : 0;
  if (!painted.includes(1)) throw new Error($t("inpaint.emptyMask"));
  return { ...put({ width: W, height: H, px, ...growMask(painted, W, H, grow), read: encodedOf(W, px) }), full: !painted.includes(0) };
}
const inpaintSlot = (job) => job.lllite?.find((s) => s.id === "inpaint") ?? null;
const editOf = (slot) => sourceMap(slot.source.seq).edit;

// 전용 LLLite의 조건 [4, H, W]: 다시 그릴 곳을 0으로 지운 RGB([-1, 1]) + 마스크(다시 그릴 곳 1, 나머지 −1)
function condition({ width, height, px, area }) {
  const n = width * height,
    out = new Float32Array(4 * n);
  for (let i = 0; i < n; i++) {
    if (!area[i]) for (let c = 0; c < 3; c++) out[c * n + i] = px[i * 4 + c] / 127.5 - 1;
    out[3 * n + i] = area[i] ? 1 : -1;
  }
  return out;
}

// ── 1) 인코딩 ──
async function encodeNow(edit, onProgress) {
  if (!PATHS.snapref?.encoder) throw new Error($t("inpaint.noFiles"));
  const { width: W, height: H, px } = edit,
    n = W * H,
    chw = new Float32Array(3 * n),
    t0 = performance.now();
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) chw[c * n + i] = px[i * 4 + c] / 127.5 - 1;
  edit.read.latent = toF32((await encodePixels(chw, W, H, onProgress)).data);
  log($t("inpaint.encoded", { sec: ((performance.now() - t0) / 1000).toFixed(1) }), "dim");
}
// 이 장의 그림을 인코딩해 둔다. 인코더는 WebGPU에서 돌며 GPU를 많이 쓴다 → 참조 이미지처럼 생성용 세션을 내렸다가 다시 올린다(sessions.js parkForSnapref · parkWebgpuShared)
async function encodeEdit(job) {
  const slot = inpaintSlot(job),
    edit = slot && editOf(slot);
  if (!edit || edit.read.latent) return;
  await checkPrep();
  const webnn = sess.dit.precision === "webnn";
  beginPrep(["encode", "restore"], "inpaint");
  try {
    await prepStep("encode");
    const shared = webnn ? await parkWebgpuShared() : null;
    if (!webnn) await parkForSnapref(job.modelKey, $t("inpaint.name"));
    try {
      await encodeNow(edit, prepProgress);
    } finally {
      await prepStep("restore");
      if (shared) await restoreWebgpuShared(shared);
      if (!webnn) await lowVramRestore(prepProgress);
    }
  } finally {
    endPrep();
  }
}
// 모델을 올리기 직전, GPU가 비어 있을 때(loader.js): 지금 고른 그림을 인코딩해 두면 생성할 때 세션을 또 내렸다 올리지 않는다.
// 처음 인페인트를 켜면 전용 모델을 끼우느라 어차피 모델을 다시 올린다. 실패해도 생성할 때 다시 한다
async function encodeBeforeLoad() {
  const edit = isActive("inpaint") && editOf(ll.inpaint);
  if (edit && !edit.read.latent) await encodeNow(edit).catch(console.error);
}

// ── 2) 샘플링 ──
// ComfyUI KSampler의 denoise: 스케줄을 int(steps / denoise)개로 만들어 뒤쪽 steps개만 돈다
const tailSigmas = (schedule, steps, denoise) => (denoise > 0.9999 ? schedule(steps) : schedule(Math.trunc(steps / denoise)).slice(-(steps + 1)));
// latent 칸마다의 마스크: 8×8 화소의 가운데 넷의 평균 (torch의 bilinear 축소와 같은 값 — ComfyUI가 그렇게 줄인다)
function latentMask({ width: W, height: H, area }) {
  const w = W / 8,
    h = H / 8,
    out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * 8 + 3) * W + x * 8 + 3;
      out[y * w + x] = (area[i] + area[i + 1] + area[i + W] + area[i + W + 1]) / 4;
    }
  return out;
}
// 이 장이 인페인트면 { denoise, start(잡음, σ), wrap(denoise 함수, 잡음), composite(그림) }, 아니면 null
function createInpaint(job) {
  const slot = inpaintSlot(job);
  if (!slot) return null;
  const edit = editOf(slot),
    { latent } = edit.read,
    m = latentMask(edit),
    n = m.length;
  const noised = (noise, sigma, k) => sigma * noise[k] + (1 - sigma) * latent[k];
  return {
    denoise: slot.denoise,
    start: (noise, sigma) => noise.map((_, k) => noised(noise, sigma, k)),
    // 칠하지 않은 곳: 모델에는 그 σ만큼 잡음을 섞은 원본을 보여 주고, 결과는 원본으로 바꾼다
    wrap: (denoise, noise) => async (x, sigma, ...rest) => {
      const xi = new Float32Array(x.length);
      for (let c = 0, k = 0; c < LAT_C; c++) for (let i = 0; i < n; i++, k++) xi[k] = x[k] * m[i] + noised(noise, sigma, k) * (1 - m[i]);
      const den = await denoise(xi, sigma, ...rest);
      for (let c = 0, k = 0; c < LAT_C; c++) for (let i = 0; i < n; i++, k++) den[k] = den[k] * m[i] + latent[k] * (1 - m[i]);
      return den; // CFG++용 den.uncond는 모델이 낸 그대로 둔다(ComfyUI도 섞기 전 값을 쓴다)
    },
    composite({ data }) {
      const { px, blend } = edit;
      for (let i = 0; i < blend.length; i++) {
        const a = blend[i];
        if (a < 1) for (let c = i * 4; c < i * 4 + 3; c++) data[c] = Math.round(px[c] + (data[c] - px[c]) * a);
      }
    },
  };
}

export { addInpaint, createInpaint, encodeBeforeLoad, encodeEdit, tailSigmas };

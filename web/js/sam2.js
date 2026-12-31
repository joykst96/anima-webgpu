// SAM 2.1 base+(export/sam/export_sam2.py)로 그림에서 클릭한 자리의 물건을 찾는다. 도는 곳은 부르는 쪽이 정한다:
//   GPU  엔진 안에서 (object-finder.js)     CPU  따로 띄운 워커에서 (finder-cpu.js → workers/finder-worker.js)
// 그림을 읽는 인코더(153MB)는 그림마다 한 번, 마스크 후보 셋을 내는 디코더(12MB, 늘 CPU)는 클릭마다 한 번 돈다.
import { PATHS } from "./config.js";
import { disposeRun, disposeTensor, ort, tensorPool, toF32 } from "./ort.js";
import { cachedFetch } from "./weights.js";

const SIZE = 1024, // 모델이 보는 크기. 그림은 비율을 지키지 않고 여기에 맞춘다(원본 전처리와 같다)
  LOW = 256; // 마스크가 나오는 크기
const MEAN = [0.485, 0.456, 0.406],
  STD = [0.229, 0.224, 0.225];
const FEATS = { embed: [1, 256, 64, 64], high1: [1, 64, 128, 128], high0: [1, 32, 256, 256] };
// 인코더는 계산하는 형이 달라 파일이 둘이다: GPU는 fp16(메모리가 절반), CPU는 fp32(fp16 계산이 없어 매번 바꾸느라 더 느리다). 고른 쪽만 받는다
const ENCODER = { webgpu: "sam2.enc.onnx", wasm: "sam2.enc.cpu.onnx" };

const fetchPart = (name, onProgress = () => {}) => cachedFetch(PATHS.objects + name, onProgress, true);

function toInput({ data, width, height }) {
  const src = new OffscreenCanvas(width, height),
    cx = new OffscreenCanvas(SIZE, SIZE).getContext("2d", { willReadFrequently: true });
  src.getContext("2d").putImageData(new ImageData(data, width, height), 0, 0);
  cx.imageSmoothingQuality = "high";
  cx.drawImage(src, 0, 0, SIZE, SIZE);
  const px = cx.getImageData(0, 0, SIZE, SIZE).data,
    n = SIZE * SIZE,
    chw = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) chw[c * n + i] = (px[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  return new ort.Tensor("float32", chw, [1, 3, SIZE, SIZE]);
}
// 잔구멍을 메우고 부스러기를 지운다. 물건이 아니라 '이 언저리 전부' 같은 애매한 후보는 원본 모델도 격자처럼 얼룩진 마스크를 낸다.
// 기준은 물건 넓이의 5%, 많아야 100칸 — 눈이나 전구처럼 작은 물건은 그대로 둔다. 부호만 뒤집어 키울 때 경계가 부드럽게 남는다
function tidy(logits) {
  const n = LOW * LOW,
    v = Float32Array.from(logits),
    limit = Math.min(100, 0.05 * v.reduce((c, x) => c + (x > 0), 0));
  for (const inside of [false, true]) {
    const seen = new Uint8Array(n),
      cells = new Int32Array(n);
    for (let start = 0; start < n; start++) {
      if (seen[start] || v[start] > 0 !== inside) continue;
      let count = 0;
      const add = (i) => {
        if (!seen[i] && v[i] > 0 === inside) (seen[i] = 1), (cells[count++] = i);
      };
      add(start);
      for (let k = 0; k < count; k++) {
        const i = cells[k],
          x = i % LOW;
        if (x) add(i - 1);
        if (x < LOW - 1) add(i + 1);
        if (i >= LOW) add(i - LOW);
        if (i < n - LOW) add(i + LOW);
      }
      if (count < limit) for (let k = 0; k < count; k++) v[cells[k]] = -v[cells[k]];
    }
  }
  return v;
}
// 로짓 [LOW, LOW] → 그림 크기의 마스크(0 · 255). 쌍선형으로 키운 뒤 0보다 큰 곳
function enlarge(logits, W, H) {
  const axis = (n) =>
    Array.from({ length: n }, (_, i) => {
      const f = Math.min(LOW - 1, Math.max(0, ((i + 0.5) * LOW) / n - 0.5)),
        a = Math.floor(f);
      return [a, Math.min(LOW - 1, a + 1), f - a];
    });
  const xs = axis(W),
    out = new Uint8Array(W * H);
  axis(H).forEach(([y0, y1, b], y) => {
    for (let x = 0; x < W; x++) {
      const [x0, x1, a] = xs[x],
        row = (r) => logits[r * LOW + x0] * (1 - a) + logits[r * LOW + x1] * a;
      if (row(y0) * (1 - b) + row(y1) * b > 0) out[y * W + x] = 255;
    }
  });
  return out;
}
// ep: "webgpu" | "wasm"
function createFinder(ep) {
  let encoder = null,
    decoder = null,
    seen = null; // 마지막으로 읽은 그림 { rev, feats }
  async function readImage(image, onProgress) {
    if (!encoder) {
      const graph = await fetchPart(ENCODER[ep], (fraction) => fraction < 1 && onProgress({ stage: "download", fraction }));
      onProgress({ stage: "prepare", fraction: null });
      encoder = await ort.InferenceSession.create(graph, { executionProviders: [ep] });
    }
    onProgress({ stage: "prepare", fraction: null });
    const input = toInput(image);
    let out;
    try {
      out = await encoder.run({ image: input });
      return Object.fromEntries(Object.keys(FEATS).map((k) => [k, Float32Array.from(toF32(out[k].data))]));
    } finally {
      disposeTensor(input);
      disposeRun(out);
    }
  }
  // { image: ImageData, rev: 그림이 바뀌면 달라지는 번호, x, y } → { masks: [Uint8Array(W·H) × 3], best }
  async function find({ image, rev, x, y }, onProgress = () => {}) {
    const { width: W, height: H } = image;
    if (seen?.rev !== rev) {
      seen = null;
      seen = { rev, feats: await readImage(image, onProgress) };
    }
    decoder ??= await ort.InferenceSession.create(await fetchPart("sam2.dec.onnx"), { executionProviders: ["wasm"] });
    const pool = tensorPool(),
      feed = { point: pool.t("float32", Float32Array.of((x * SIZE) / W, (y * SIZE) / H), [1, 1, 1, 2]) };
    for (const [k, dims] of Object.entries(FEATS)) feed[k] = pool.t("float32", seen.feats[k], dims);
    let out;
    try {
      out = await decoder.run(feed);
      const iou = Array.from(out.iou.data),
        logits = out.masks.data;
      return { masks: iou.map((_, i) => enlarge(tidy(logits.subarray(i * LOW * LOW, (i + 1) * LOW * LOW)), W, H)), best: iou.indexOf(Math.max(...iou)) };
    } finally {
      pool.dispose();
      disposeRun(out);
    }
  }
  // 인코더만 내린다. 읽은 결과와 디코더는 남아 같은 그림이면 바로 찾는다
  async function release() {
    const s = encoder;
    encoder = null;
    await s?.release();
  }
  return { find, release };
}

export { createFinder };

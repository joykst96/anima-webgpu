// LLLite: 조건 그림을 인코더에 통과시켜 DiT의 늘어난 입력(lllite_<칸>_cond · _s)을 만든다. 상태는 lllite-state.js, 그래프에 끼우는 일은 onnx-lllite.js.
// 인코더(1~4MB)는 필요할 때 WebGPU 세션으로 올려 한 번 돌리고 바로 내린다. 결과(토큰별 벡터 — 832×1216에서 1MB 이하)는 그림·전처리·크기별로 들고 있다.
import { $t } from "./i18n.js";
import { log } from "./dom.js";
import { PATHS } from "./config.js";
import { condName, strengthName } from "./onnx-lllite.js";
import { disposeRun, disposeTensor, ort } from "./ort.js";
import { cachedFetch, sess } from "./loader.js";
import { SLOT_LABEL, llliteLabel, stepRange, tokensOf } from "./lllite-state.js";

const conds = new Map(); // "모델|전처리|그림|h×w" → Float32Array
const CONDS_MAX = 12;

// RGB 바이트(W×H) → 인코더 입력 [1, 3, H, W], 값 범위 [-1, 1]
function toChw(rgb, n) {
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = rgb[i * 3 + c] / 127.5 - 1;
  return out;
}
async function encode(model, rgb, W, H) {
  const s = await ort.InferenceSession.create(await cachedFetch(`${PATHS.lllite}${model}.enc.onnx`, () => {}, true), { executionProviders: ["webgpu"] });
  let image, out;
  try {
    image = new ort.Tensor("float32", toChw(rgb, W * H), [1, 3, H, W]);
    out = await s.run({ image });
    return Float32Array.from(out.cond.data);
  } finally {
    disposeTensor(image);
    disposeRun(out);
    await s.release();
  }
}
// 칸의 조건 벡터 (latent h×w용)
async function condFor(s, h, w) {
  const key = `${s.model}|${s.kind}|${s.source.seq}|${h}x${w}`;
  let c = conds.get(key);
  if (!c) c = await encode(s.model, await s.source.map(s.kind, w * 8, h * 8), w * 8, h * 8);
  conds.delete(key); // 최근에 쓴 것을 뒤로
  conds.set(key, c);
  if (conds.size > CONDS_MAX) conds.delete(conds.keys().next().value);
  return c;
}

// 이 장의 입력을 만드는 도우미: feed(스텝 번호, h, w)는 스텝마다 부른다(SPEED는 도중에 크기가 바뀐다). 텐서는 dispose가 한꺼번에 놓는다.
async function llliteForJob(job, H, W, steps) {
  const mods = sess.dit.lllite ?? []; // 지금 세션에 끼워진 모듈들
  const want = (job.lllite ?? []).filter((s) => {
    if (mods.some((m) => m.id === s.id && m.model === s.model)) return true;
    log($t("lllite.slotNotApplied", { v: SLOT_LABEL[s.id] }), "err");
    return false;
  });
  const active = (s, step) => {
    const { from, to } = stepRange(s, steps);
    return step >= from && step < to;
  };
  const tensors = new Map();
  const tensor = (key, make) => {
    if (!tensors.has(key)) tensors.set(key, make());
    return tensors.get(key);
  };
  const scalar = (v) => tensor("s" + v, () => new ort.Tensor("float32", Float32Array.of(v), [1]));
  const bySize = new Map();
  const prepare = async (h, w) => {
    const c = {};
    for (const s of want) c[s.id] = await condFor(s, h, w);
    bySize.set(`${h}x${w}`, c);
    return c;
  };
  if (want.length) {
    const t0 = performance.now();
    await prepare(H, W);
    log($t("lllite.ready", { llliteLabel: llliteLabel(want, steps), sec: ((performance.now() - t0) / 1000).toFixed(1) }), "dim");
  }
  return {
    used: want,
    feed: async (step, h, w) => {
      if (!mods.length) return {};
      const c = bySize.get(`${h}x${w}`) ?? (await prepare(h, w)),
        n = tokensOf(h, w),
        out = {};
      for (const m of mods) {
        const s = want.find((x) => x.id === m.id);
        out[condName(m.id)] = tensor(`${m.id}|${n}|${h}`, () => new ort.Tensor("float32", s ? c[m.id] : new Float32Array(n * m.cond), [1, n, m.cond]));
        out[strengthName(m.id)] = scalar(s && active(s, step) ? s.strength : 0);
      }
      return out;
    },
    dispose: () => {
      for (const t of tensors.values()) disposeTensor(t);
      tensors.clear();
    },
  };
}

export { llliteForJob };

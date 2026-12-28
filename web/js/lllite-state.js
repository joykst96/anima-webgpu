// LLLite(구도·깊이·포즈 제어) — 상태와, 로더·큐·화면이 함께 쓰는 작은 도우미. 무거운 일(전처리·조건 인코딩)은 lllite.js · control-map.js.
//
// 가중치(kohya-ss/Anima-LLLite, toyxyz/Anima_ControlNet-LLLite — 비상업)는 export/lllite/export_lllite.py가 바꾼 것이고, PATHS.lllite 폴더에 있다:
//   <모델>.json(크기 정보) · <모델>.mod.bin(블록마다의 작은 MLP) · <모델>.enc.onnx(조건 그림 → 토큰별 벡터)
// DiT 그래프는 서버에 새로 두지 않는다 — 올릴 때 브라우저가 모듈을 끼워 넣는다(onnx-lllite.js · loader.js withLllite).
//
// 칸(slot)은 셋이고 칸마다 LLLite 하나를 쓴다. 같은 모델을 두 칸에서 써도 된다(칸마다 따로 끼운다).
//   ref   그림 따라가기 — any-test-like-v2에 그림을 흑백 · 선화 · 외곽선 · 그대로 넣는다
//   depth 깊이 — 깊이 그림을 any-test-like-v2(기본) 또는 depth 전용 모델에 넣는다. 전용 모델은 ComfyUI 시험(2026-12-27)에서 강도 1로 구도가 거의 안 잡혔다
//   pose  포즈 — 3D 몸 그림(pose3d.js)을 3dpose_outline에 넣는다
import { $t } from "./i18n.js";
import { PATHS } from "./config.js";
import { ort } from "./ort.js";
import { condName, strengthName } from "./onnx-lllite.js";

const LLLITE_SLOTS = ["ref", "depth", "pose"];
const SLOT_LABEL = { ref: $t("llliteState.slotPicture"), depth: $t("llliteState.slotDepth"), pose: $t("llliteState.slotPose") };
// source: 조건 그림의 재료(control-map.js · pose3d-source.js가 만든다) { seq, name, map(kind, W, H) → Promise<Uint8Array RGB> }. 비었으면 null
// on: 사용 여부 · kind: 전처리 · model: LLLite 이름 · start·end: 적용 구간(전체 스텝에 대한 비율 0~1 — 스텝 수를 바꿔도 같은 비율. stepRange가 스텝 번호로 바꾼다)
// 기본은 앞 40%(Turbo 8스텝 중 3 · 베이스 30스텝 중 12): 구도는 앞쪽 스텝에서 다 잡히고, 끝까지 적용하면 원본의 세부까지 끌려오고 색과 윤곽이 뿌예진다(2026-12-28 스텝별 비교)
const slot = (kind, model) => ({ source: null, on: true, kind, model, strength: 1, start: 0, end: 0.4 });
const ll = { ref: slot("gray", "any"), depth: slot("depth", "any"), pose: slot("body", "pose") };

const llliteAvailable = () => !!PATHS.lllite;
const isActive = (id) => ll[id].on && !!ll[id].source;
// 지금 설정에 필요한 모듈들 [{ id, model }]. 큐에서 도는 장이 있으면 그 장의 설정이 먼저다(그사이 화면에서 바꿨을 수 있다 — WebNN은 장 도중에 세션을 만든다)
let jobSlots = null;
const setLlliteJob = (job) => {
  jobSlots = job?.lllite ?? null;
};
function llliteWanted() {
  if (!llliteAvailable()) return [];
  const m = new Map(LLLITE_SLOTS.filter(isActive).map((id) => [id, ll[id].model]));
  for (const s of jobSlots ?? []) m.set(s.id, s.model);
  return LLLITE_SLOTS.filter((id) => m.has(id)).map((id) => ({ id, model: m.get(id) }));
}
const tag = (m) => `${m.id}:${m.model}`;

// 미리보기를 만드느라 GPU를 쓰는 일(깊이 추정). 모델 로드와 생성은 이것이 끝난 뒤에 시작한다 — ORT의 WebGPU 세션 둘이 동시에 돌지 않게
let gpuWork = Promise.resolve();
const llliteGpuIdle = () => gpuWork;
const runGpuWork = (fn) => {
  const p = gpuWork.then(fn);
  gpuWork = p.catch(() => {});
  return p;
};
// 올라간 세션에 필요한 모듈이 빠져 있는가. 남는 모듈은 강도 0으로 두면 원래 그래프와 같은 값이라(2026-12-27 대조) 끌 때는 다시 올리지 않는다.
// requested = 올릴 때 요청한 것 — 끼우지 못한 모델에서 다시 올리기를 되풀이하지 않게 실제로 끼운 것이 아니라 요청과 비교한다
const llliteMissing = (dit) => llliteWanted().some((m) => !(dit.requestedLllite ?? []).includes(tag(m)));
const llliteRequest = () => llliteWanted().map(tag);

// 생성 버튼을 누를 때의 설정 (queue.js 작업에 붙는다)
const snapshotLllite = () => {
  const s = LLLITE_SLOTS.filter((id) => llliteAvailable() && isActive(id) && ll[id].strength !== 0 && ll[id].end > ll[id].start).map((id) => ({ id, ...ll[id] }));
  return s.length ? s : null;
};
const llliteLabel = (job, steps) =>
  job
    .map((s) => {
      const { from, to } = stepRange(s, steps);
      return `${SLOT_LABEL[s.id]} ${s.strength}${from ? $t("llliteState.stepRange", { v: from + 1, to }) : to < steps ? $t("llliteState.firstSteps", { to }) : ""}`;
    })
    .join(" · ");

// 적용 구간을 스텝 번호로: [from, to) — 전체 steps 중 앞에서 from개를 지나 to번째 스텝까지. 적어도 한 스텝은 적용한다.
// (ComfyUI의 start_percent · end_percent는 비율을 σ로 바꿔 끝을 포함하므로, 같은 비율이면 여기보다 한 스텝 더 걸린다)
function stepRange(s, steps) {
  const from = Math.min(steps - 1, Math.round(s.start * steps));
  return { from, to: Math.max(from + 1, Math.round(s.end * steps)) };
}

const tokensOf = (h, w) => (h / 2) * (w / 2); // latent h×w의 토큰 수(패치 2)
const f32 = (data, dims) => new ort.Tensor("float32", data, dims);
// 모듈을 끼운 세션인데 쓰지 않을 때의 입력: 조건 0 · 강도 0
function idleLllite(dit, h, w) {
  const feed = {};
  for (const m of dit?.lllite ?? []) {
    feed[condName(m.id)] = f32(new Float32Array(tokensOf(h, w) * m.cond), [1, tokensOf(h, w), m.cond]);
    feed[strengthName(m.id)] = f32(new Float32Array(1), [1]);
  }
  return { feed, own: Object.values(feed) };
}

export { LLLITE_SLOTS, SLOT_LABEL, idleLllite, isActive, ll, llliteAvailable, llliteGpuIdle, llliteLabel, llliteMissing, llliteRequest, llliteWanted, runGpuWork, setLlliteJob, snapshotLllite, stepRange, tokensOf };

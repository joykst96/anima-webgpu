// 생성 전 미리 준비를 언제 시킬지(화면 쪽). 크기 · 참조 이미지 · 구도 제어를 바꾸고 잠시 그대로 있으면 엔진에 지금 설정을 준비해 두라고 한다(prepare.js).
// 인페인트는 편집하는 그림이 정해질 때까지 잠시 멈춘다(holdPreload — inpaint-link.js).
// 도는 동안 설정이 또 바뀌면 바로 그만두게 하고 새 설정으로 다시 시킨다. 생성을 누르면 엔진이 하던 준비를 이어받는다(구성이 같을 때).
import { $ } from "./dom.js";
import { ditSessions, loadState, prepare, stopPrepare } from "./engine.js";
import { inpaintSize, snapshotLllite } from "./lllite-state.js";
import { prepKey } from "./prep-gate.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload } from "./reload.js";
import { snapshotSnapref } from "./snapref-state.js";

const DELAY = 1000; // 크기를 치는 중이거나 그림을 잇달아 넣을 때마다 시작하지 않게
let asked = null, // 마지막으로 시켰거나 생성한 구성(prepKey) — 같은 것은 다시 시키지 않는다
  running = null, // 도는 준비의 Promise
  timer = 0,
  held = false;

// 지금 화면의 설정으로 만들 장 가운데 준비에 필요한 것. 만들 수 없는 크기면 null (queue.js enqueueGenerate와 같은 기준)
function nextJob() {
  const edit = inpaintSize(),
    pxW = edit?.width ?? +$("width").value,
    pxH = edit?.height ?? +$("height").value;
  if (pxW % 16 || pxH % 16 || Math.max(pxW, pxH) > 2048 || Math.min(pxW, pxH) < 384) return null;
  return { modelKey: $("modelSel").value, pxW, pxH, steps: +$("steps").value, cfg: +$("cfg").value, speed: $("speedChk").checked && !edit, snapref: snapshotSnapref(true), lllite: snapshotLllite() };
}

function planPreload() {
  if (queueBusy() || loadState.loading) return; // 끝나면 다시 온다
  const job = held ? null : nextJob(),
    key = job && prepKey(job);
  if (key === asked) return;
  clearTimeout(timer);
  asked = key;
  if (running) stopPrepare();
  if (key) timer = setTimeout(() => start(job, key), DELAY);
}
async function start(job, key) {
  await running;
  if (asked !== key) return;
  const dit = ditSessions[job.modelKey];
  // 아직 올리지 않은 모델이거나 다시 올려야 하는 설정이면 로드가 끝난 뒤에 다시 온다
  if (queueBusy() || loadState.loading || !dit || ditNeedsReload(dit)) return void (asked = null);
  running = prepare(job)
    .catch(console.error)
    .finally(() => (running = null));
}
// 멈추면 도는 준비도 그만두고, 풀 때까지 새로 시키지 않는다
const holdPreload = (on) => void (held !== on && ((held = on), planPreload()));
// 준비가 도는 동안에는 모델이 잠시 내려가 있어 올라온 모델과 설정을 견줄 수 없다 — 견주기 전에 기다린다. 설정이 바뀌었으면 곧 멈춘다
const preloadSettled = () => (planPreload(), running);

for (const type of ["input", "change", "click"]) document.addEventListener(type, () => setTimeout(planPreload));
document.addEventListener("anima:load-busy", ({ detail: { busy } }) => {
  asked = null;
  if (busy) clearTimeout(timer);
  else planPreload();
});
document.addEventListener("anima:queue-idle", ({ detail: { key } }) => {
  asked = key; // 마지막 장의 구성은 이미 준비돼 있다
  planPreload();
});

export { holdPreload, planPreload, preloadSettled };

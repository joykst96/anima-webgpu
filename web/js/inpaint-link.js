// 인페인트 편집 화면(inpaint-editor.js)과 엔진을 잇는다: 생성을 누르면 그 순간의 그림 · 마스크를 엔진에 넘기고(engine.js inpaintSource) 상태(lllite-state.js ll.inpaint)에 놓는다.
// 편집하는 동안에는 그림만 먼저 넘겨(초안) 전용 모델과 인코딩을 미리 준비한다(아래 '미리 준비').
// 전용 모델이 그래프에 없으면 모델을 한 번 다시 올린다. WebNN은 장을 시작할 때 세션을 맞춰 만들므로 해당 없다(reload.js).
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { PATHS } from "./config.js";
import { ditSessions, findObject, inpaintSource, isDitCached, loadAll, loadState, releaseFinder, syncEngine } from "./engine.js";
import { closeCpuFinder, findOnCpu } from "./finder-cpu.js";
import { inpaintActive, inpaintDraft, inpaintValue, setObjectPicker } from "./inpaint-editor.js";
import { ll, llliteAvailable } from "./lllite-state.js";
import { lora } from "./lora.js";
import { holdPreload, planPreload, preloadSettled } from "./preload.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload, reloadReasons } from "./reload.js";
import { settings } from "./settings.js";

let given = null; // 엔진에 넘긴 것 { image, mask, grow, before }. 그림이 그대로면 편집 화면이 같은 Blob을 준다 → 재료를 다시 쓴다
function clear() {
  cancelStage();
  staged = wanted = null;
  holdPreload(false);
  if (!ll.inpaint.source) return;
  given = ll.inpaint.source = null;
  syncEngine();
  planPreload();
}

// ── 미리 준비 ──
// 그림이 정해지면(편집을 열면 바로, 펜으로 그렸으면 커서가 편집 화면을 벗어난 뒤) 초안을 놓는다. 전용 모델이 빠져 있으면 모델을 다시 올리면서(그때 그림도 인코딩한다), 아니면 preload.js가 준비한다.
// 영역만 칠하는 것은 그림을 바꾸지 않아 준비한 것이 그대로 쓰인다. 생성 · 로드 중에는 하지 않고 끝난 뒤에 다시 본다
const OPEN_DELAY = 300,
  PEN_DELAY = 1000; // 펜으로 바뀐 그림을 준비하려면 모델을 내렸다 올린다(약 12초, 도중에 못 멈춘다). 그사이 더 그리고 바로 생성하면 준비하지 않은 것보다 늦다(첫 스텝까지 30초, 아니면 15초) → 그리는 중일 때는 시작하지 않는다
let wanted = null, // 지금 편집하는 그림의 번호. 편집 중이 아니면 null
  drawn = false, // 그 그림에 펜으로 그린 것이 있다
  over = false, // 커서가 편집 화면 위에 있다
  staged = null, // ll.inpaint.source에 놓은 그림의 번호
  turn = 0, // 늦게 온 초안을 가린다
  applying = false, // 생성을 눌렀다 — 큐에 들어갈 때까지(inpaintQueued) 놓은 그림을 바꾸지 않는다
  timer = 0;
function cancelStage() {
  clearTimeout(timer);
  timer = 0;
  turn++;
}
function planStage(delay) {
  cancelStage();
  timer = setTimeout(() => stage().catch(console.error), delay); // 실패하면 생성을 누를 때 다시 한다
}
async function stage() {
  timer = 0;
  if (wanted === null || applying || !llliteAvailable() || !PATHS.snapref?.encoder || queueBusy() || loadState.loading) return;
  const mine = ++turn,
    image = wanted,
    stale = () => mine !== turn || queueBusy() || loadState.loading;
  if (staged !== image) {
    if (drawn && over) return; // 벗어나면 다시 온다(initInpaintLink)
    const v = await inpaintDraft();
    if (!v || stale()) return;
    const source = await inpaintSource({ image: v.image });
    if (stale()) return;
    Object.assign(ll.inpaint, { source, model: v.sketch ? null : "inpaint" });
    given = null;
    staged = image;
    syncEngine();
  }
  holdPreload(false);
  await preloadSettled();
  // 빠진 것이 전용 모델뿐일 때만 스스로 다시 올린다. 아직 반영하지 않은 설정 · LoRA를 말없이 반영하거나, 지운 캐시를 다시 내려받지 않게
  const key = $("modelSel").value,
    onlyModule = () => {
      const { lllite, ...others } = ditSessions[key] ? reloadReasons(ditSessions[key]) : {};
      return lllite && !Object.values(others).some(Boolean) && !lora.dirty;
    };
  if (stale() || !onlyModule() || !(await isDitCached(key))) return;
  if (stale() || $("modelSel").value !== key || !onlyModule()) return;
  await loadAll();
}
function onEdit({ image, drawn: pen }) {
  drawn = pen;
  if (image === staged && image === wanted) return;
  if (image === wanted && timer) return; // 이미 기다리는 중 — 영역을 칠하는 동안 미루지 않는다
  wanted = image;
  if (applying) return;
  holdPreload(true); // 앞 그림을 준비하고 있었으면 그만둔다
  planStage(drawn ? PEN_DELAY : OPEN_DELAY);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// 지금 편집한 것을 생성에 쓰도록 놓는다. 편집 중이 아니면 비운다. 생성하지 말아야 하면(편집을 닫음 · 모델을 못 올림) false
async function applyInpaint() {
  applying = true;
  if (!inpaintActive()) return clear(), true;
  if (!llliteAvailable() || !PATHS.snapref?.encoder) throw new Error($t("inpaint.noFiles"));
  const image = wanted,
    v = await inpaintValue();
  if (!v) return false;
  cancelStage();
  if (!given || given.image !== v.image || given.mask !== v.mask || given.grow !== v.grow) {
    const source = await inpaintSource(v);
    if (!inpaintActive()) return false;
    ll.inpaint.source = source;
    given = v;
    staged = image;
  }
  // 전체를 다시 그리면(스케치) 전용 모델이 읽을 주변이 없다 → 마스크만으로 돈다
  Object.assign(ll.inpaint, { denoise: v.denoise, model: ll.inpaint.source.full ? null : "inpaint" });
  syncEngine();
  holdPreload(false);
  const needsReload = () => ditSessions[$("modelSel").value] && ditNeedsReload(ditSessions[$("modelSel").value]);
  await preloadSettled(); // 미리 준비하는 동안에는 모델이 잠시 내려가 있어 견줄 수 없다
  if (queueBusy() && needsReload()) log($t("inpaint.afterQueue"), "dim");
  while (loadState.loading || (queueBusy() && needsReload() !== false)) {
    await sleep(300);
    if (!inpaintActive()) return false;
  }
  if (!needsReload()) return true;
  await loadAll();
  return inpaintActive() && !!ditSessions[$("modelSel").value];
}

// 생성을 누른 처리가 끝났다(큐에 들어갔거나 그만뒀다). 그사이 그림을 더 고쳤으면 다시 준비한다
function inpaintQueued() {
  applying = false;
  if (wanted !== staged) planStage(PEN_DELAY);
}

// 지금 놓은 인페인트의 원본(PNG Blob) — 결과와 견줄 때 쓴다. 없으면 null
const inpaintBefore = () => given?.before ?? null;

// 물건 선택(고급 옵션에서 CPU · GPU를 고른다). GPU면 생성 · 로드가 도는 동안 기다린다. 찾는 모델은 처음 클릭할 때 받는다
const pickObject = (req, onProgress) => (settings.finder === "gpu" ? findOnGpu : findOnCpu)(req, onProgress);
async function findOnGpu({ signal, ...req }, onProgress) {
  for (;;) {
    signal.throwIfAborted();
    const found = queueBusy() || loadState.loading ? null : await findObject(req, onProgress);
    if (found) return found;
    onProgress({ stage: "wait", fraction: null });
    await sleep(300);
  }
}

function closeFinders() {
  if (!PATHS.objects) return;
  closeCpuFinder();
  releaseFinder().catch(console.error);
}

function initInpaintLink() {
  if (PATHS.objects) setObjectPicker(pickObject);
  let was = false;
  document.addEventListener("anima:inpaint-change", ({ detail }) => {
    const { active } = detail;
    if (active) onEdit(detail);
    if (was && !active) {
      clear();
      closeFinders();
    }
    was = active;
  });
  const again = () => wanted !== null && planStage(OPEN_DELAY);
  document.addEventListener("anima:queue-idle", again);
  document.addEventListener("anima:load-busy", ({ detail: { busy } }) => busy || again());
  for (const type of ["pointerdown", "pointermove"]) $("ipBox").addEventListener(type, () => (over = true));
  $("ipBox").addEventListener("pointerleave", () => {
    over = false;
    if (wanted !== staged && !timer) planStage(PEN_DELAY);
  });
  let kind = settings.finder;
  document.addEventListener("anima:settings", () => kind !== settings.finder && ((kind = settings.finder), closeFinders()));
}

export { applyInpaint, inpaintBefore, inpaintQueued, initInpaintLink };

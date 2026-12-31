// 인페인트 편집 화면(inpaint-editor.js)과 엔진을 잇는다: 생성을 누르면 그 순간의 그림 · 마스크를 엔진에 넘기고(engine.js inpaintSource) 상태(lllite-state.js ll.inpaint)에 놓는다.
// 전용 모델이 그래프에 없으면 모델을 한 번 다시 올린다. WebNN은 장을 시작할 때 세션을 맞춰 만들므로 해당 없다(reload.js).
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { PATHS } from "./config.js";
import { ditSessions, findObject, inpaintSource, loadAll, loadState, releaseFinder, syncEngine } from "./engine.js";
import { closeCpuFinder, findOnCpu } from "./finder-cpu.js";
import { inpaintActive, inpaintValue, setObjectPicker } from "./inpaint-editor.js";
import { ll, llliteAvailable } from "./lllite-state.js";
import { planPreload, preloadSettled } from "./preload.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload } from "./reload.js";
import { settings } from "./settings.js";

let given = null; // 엔진에 넘긴 것 { image, mask, grow, before }. 그림이 그대로면 편집 화면이 같은 Blob을 준다 → 재료를 다시 쓴다
function clear() {
  if (!ll.inpaint.source) return;
  given = ll.inpaint.source = null;
  syncEngine();
  planPreload();
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// 지금 편집한 것을 생성에 쓰도록 놓는다. 편집 중이 아니면 비운다. 생성하지 말아야 하면(편집을 닫음 · 모델을 못 올림) false
async function applyInpaint() {
  if (!inpaintActive()) return clear(), true;
  if (!llliteAvailable() || !PATHS.snapref?.encoder) throw new Error($t("inpaint.noFiles"));
  const v = await inpaintValue();
  if (!v) return false;
  if (!given || given.image !== v.image || given.mask !== v.mask || given.grow !== v.grow) {
    const source = await inpaintSource(v);
    if (!inpaintActive()) return false;
    ll.inpaint.source = source;
    given = v;
  }
  // 전체를 다시 그리면(스케치) 전용 모델이 읽을 주변이 없다 → 마스크만으로 돈다
  Object.assign(ll.inpaint, { denoise: v.denoise, model: ll.inpaint.source.full ? null : "inpaint" });
  syncEngine();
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
  document.addEventListener("anima:inpaint-change", ({ detail: { active } }) => {
    if (was && !active) {
      clear();
      closeFinders();
    }
    was = active;
  });
  let kind = settings.finder;
  document.addEventListener("anima:settings", () => kind !== settings.finder && ((kind = settings.finder), closeFinders()));
}

export { applyInpaint, inpaintBefore, initInpaintLink };

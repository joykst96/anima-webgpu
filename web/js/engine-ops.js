// 엔진 쪽 창구: 화면(engine.js)이 부르는 일들과, 화면과 주고받는 상태. 워커(workers/engine-worker.js)가 불러온다 —
// ?worker=0이면 engine.js가 이 모듈을 메인 스레드에서 그대로 쓴다(같은 코드 — 문제를 가를 때와 전후를 견줄 때).
import "./tokenizer.js"; // transformers.js를 ORT보다 먼저 평가한다
import "./model-labels.js";
import { addImage, addScene, dropSource, sourceMap } from "./control-map.js";
import { cancelGenerate, finishJob, generate } from "./generate.js";
import { addInpaint } from "./inpaint.js";
import { ll, llliteGpuIdle, runGpuWork } from "./lllite-state.js";
import { loadAll, reloadDit } from "./loader.js";
import { addLoraFile, dropLoraFile, lora } from "./lora.js";
import { setCustomFiles } from "./model-files.js";
import { findObject, releaseFinder } from "./object-finder.js";
import { cacheCleared, prepare, stopPrepare } from "./prepare.js";
import { jobState } from "./queue-state.js";
import { ditSessions, loadState, sess } from "./sessions.js";
import { settings } from "./settings.js";
import { clearSnaprefCache, dropReference, prepareReference } from "./snapref.js";
import { snap } from "./snapref-state.js";
import { clearCache, isDitCached } from "./weights.js";

// 화면이 부르는 일. 인자와 결과는 워커를 건너가므로 복사할 수 있는 값이어야 한다(함수 · 세션 · 텐서는 안 된다).
// onProgress는 progress에 적은 것만 마지막 인자로 받는다
const ops = {
  loadAll,
  reloadDit,
  prepare,
  stopPrepare,
  generate,
  finishJob,
  cancelGenerate,
  setCustomFiles,
  clearCache: async () => (await llliteGpuIdle(), await clearCache(), cacheCleared()), // 미리 준비가 캐시를 읽는 중에 지우지 않게
  isDitCached,
  addLoraFile,
  prepareReference,
  clearSnaprefCache: () => runGpuWork(clearSnaprefCache), // 미리 준비가 쓰는 중이면 끝난 뒤에
  addImage,
  addScene,
  addInpaint,
  findObject,
  releaseFinder: () => runGpuWork(releaseFinder), // 찾는 중이면 끝난 뒤에
  // 깊이 추정은 GPU를 쓴다 — 워밍업이 끝난 뒤에, 로드 · 생성과 겹치지 않게(lllite-state.js runGpuWork)
  conditionMap: (seq, kind, W, H, onProgress = () => {}) => {
    const map = sourceMap(seq), // 차례를 기다리는 동안 화면이 그림을 빼도(drop) 시작한 것은 끝낸다
      make = () => map(kind, W, H, onProgress);
    return kind === "depth" ? runGpuWork(() => loadState.warmup).then(() => runGpuWork(make)) : make();
  },
  // 화면이 더 쓰지 않는 파일들의 번호
  drop({ sources = [], references = [], loras = [] }) {
    sources.forEach(dropSource);
    references.forEach(dropReference);
    loras.forEach(dropLoraFile);
  },
};
const progress = new Set(["conditionMap", "findObject"]);

// ── 상태 ──
// 화면에 알리는 것: 올라온 DiT의 설명(세션 자체는 건너갈 수 없다). 화면이 새 항목을 읽게 되면 여기에 더한다(reload.js · advanced.js · gpu-info.js)
const SHOWN = ["precision", "weights", "requested", "requestedWeights", "requestedPixel", "requestedSnapref", "requestedLllite", "staticLat", "outputNames"];
const describeDit = (d) => ({ ...Object.fromEntries(SHOWN.map((k) => [k, d[k]])), wnnDyn: !!d.wnnDyn, loraBaked: !!d.loraBake?.applied.length, spectrum: !!d.spectrum, spHead: !!d.spHead });
const describe = () => ({
  dits: Object.fromEntries(Object.entries(ditSessions).map(([k, d]) => [k, describeDit(d)])),
  pixelHead: !!sess.pixelHead,
  loading: loadState.loading,
});
// 화면에서 온 것(engine.js snapshot)을 엔진의 상태 모듈에 넣는다. 워커에서만 부른다 — 메인 스레드에서는 화면과 엔진이 같은 모듈을 본다
function applyScreenState(s) {
  Object.assign(settings, s.settings);
  lora.items = s.lora;
  Object.assign(snap, s.snap);
  for (const [id, slot] of Object.entries(s.ll)) Object.assign(ll[id], slot);
  jobState.cur = s.busy || null; // queueBusy()가 보는 것
}

export { applyScreenState, describe, ops, progress };

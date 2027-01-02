// 화면이 엔진을 부르는 창구. 엔진(모델 로드 · 생성)은 워커에서 돈다 — 세션을 만들고 디코드하는 몇 초 동안에도 화면이 멈추지 않게.
// 화면 모듈은 loader.js · generate.js 등 엔진 모듈을 직접 부르지 않는다(불러오면 메인 스레드에 엔진이 하나 더 생긴다).
//   화면이 원본을 갖는 것: 설정 · LoRA 목록 · 참조 칸 · 구도 제어 칸 · 큐 · 고른 모델과 크기 → 바뀌면 사본을 보낸다(syncEngine)
//   엔진이 원본을 갖는 것: 세션 · 파일 바이트 · 그림의 화소 → 화면에는 설명과 번호만 온다(ditSessions · sess · loadState, source · image의 seq)
// 주소에 ?worker=0을 붙이면 같은 엔진 모듈을 메인 스레드에서 돌린다. 워커에서 WebGPU나 WebNN을 쓸 수 없는 브라우저에서도 그렇게 한다.
import { $t, workerUrl } from "./i18n.js";
import { HAS_WEBNN } from "./caps.js";
import { $, log } from "./dom.js";
import { STORE_KEYS, connectHost } from "./host.js";
import { ll, setLlliteJob } from "./lllite-state.js";
import { lora } from "./lora.js";
import { genQueue, jobState, queueBusy } from "./queue-state.js";
import { settings } from "./settings.js";
import { snap } from "./snapref-state.js";
import { ensurePersistentCache } from "./weights.js";

// ── 엔진 상태의 사본 ──
const ditSessions = {}; // 모델 키 → 올라온 DiT의 설명 (engine-ops.js describe). 세션이 아니다
const sess = { pixelHead: false };
const loadState = { loading: false };
let starting = false; // 로드를 부탁했고 엔진이 아직 시작을 알리지 않았다
function applyEngineState(s) {
  for (const k of Object.keys(ditSessions)) if (!s.dits[k]) delete ditSessions[k];
  Object.assign(ditSessions, s.dits);
  sess.pixelHead = s.pixelHead;
  engineLoading = s.loading;
  loadState.loading = engineLoading || starting;
}
let engineLoading = false;
const setStarting = (v) => {
  starting = v;
  loadState.loading = engineLoading || starting;
};

// ── 엔진의 알림 받기 ──
const emit = (type, detail) => {
  if (type === "anima:load-busy") setStarting(false);
  document.dispatchEvent(new CustomEvent(type, { detail }));
};
const readScreen = () => ({ modelKey: $("modelSel").value, width: +$("width").value, height: +$("height").value, preview: $("previewChk").checked });
const recall = (key) => {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};
const remember = (key, text) => {
  try {
    localStorage.setItem(key, text);
  } catch {
    /* 저장소를 못 쓰면 이 페이지에서만 기억한다 */
  }
};

// ── 화면 상태 보내기 ──
const slim = ({ source, ...s }) => ({ ...s, source: source && { seq: source.seq, name: source.name, image: source.image, draft: source.draft } }); // image · draft는 인페인트에만 있다(inpaint.js addInpaint)
const snapshot = () => ({
  settings,
  lora: lora.items,
  snap: { enabled: snap.enabled, duo: snap.duo, slots: snap.slots, megapixels: snap.megapixels, trimBg: snap.trimBg },
  ll: Object.fromEntries(Object.entries(ll).map(([id, s]) => [id, slim(s)])),
  screen: readScreen(),
  busy: queueBusy(),
});

// ── 엔진 띄우기 ──
// 돌려주는 값: { call(이름, 인자, 진행) → Promise, sync() }
function startWorker() {
  const url = workerUrl("engine-worker.js"),
    page = new URLSearchParams(location.search);
  for (const k of ["ort", "shaders", "lorabake"]) if (page.has(k)) url.searchParams.set(k, page.get(k)); // ORT 버전 바꿔 보기(ort.js) · 셰이더 교체 끄기(ort-shaders.js) · LoRA를 늘 슬롯으로(model-files.js)
  const wk = new Worker(url, { type: "module" }),
    calls = new Map(); // 번호 → { resolve, reject, onProgress }
  let seq = 0,
    sent = "",
    sentInfo = null;
  const sync = () => {
    const state = snapshot(),
      text = JSON.stringify(state);
    if (text === sent && sentInfo === snap.info) return;
    sent = text;
    if (sentInfo !== snap.info) state.snap.info = sentInfo = snap.info; // 어댑터 정보는 크다 — 받았을 때 한 번만
    wk.postMessage({ state });
  };
  const call = (op, args, onProgress) =>
    new Promise((resolve, reject) => {
      calls.set(++seq, { resolve, reject, onProgress });
      sync();
      wk.postMessage({ id: seq, op, args });
    });
  return new Promise((resolve, fail) => {
    const reject = (e) => (wk.terminate(), fail(e));
    wk.onmessage = ({ data: m }) => {
      if (m.ready) {
        if (!m.ready.gpu || (HAS_WEBNN && !m.ready.ml)) return reject(new Error("no WebGPU/WebNN in worker"));
        wk.onerror = null; // 이 뒤의 것은 아무도 받지 않은 오류다 — 콘솔에만 남는다
        wk.postMessage({ state: snapshot(), store: Object.fromEntries(STORE_KEYS.map((k) => [k, recall(k)])) });
        return resolve({ call, sync });
      }
      if (m.state) applyEngineState(m.state);
      if (m.log !== undefined) log(m.log, m.cls);
      else if (m.event) emit(m.event, m.detail);
      else if (m.remember) remember(m.remember, m.text);
      else if (m.progress !== undefined) calls.get(m.id)?.onProgress?.(m.progress);
      else {
        const c = calls.get(m.id);
        calls.delete(m.id);
        if (m.error) c.reject(Object.assign(new Error(m.error.message), { stack: m.error.stack }));
        else c.resolve(m.result);
      }
    };
    // 엔진을 다 불러오기 전의 오류(파일이나 ORT를 못 받음)면 워커를 버리고 메인 스레드에서 돌린다(startHere)
    wk.onerror = (e) => reject(new Error(e.message || $t("engine.startFailed")));
  });
}
async function startHere() {
  const { describe, ops } = await import("./engine-ops.js");
  const push = () => applyEngineState(describe());
  connectHost({ log: (m, c) => (push(), log(m, c)), emit: (t, d) => (push(), emit(t, d)), screen: readScreen, recall, remember });
  return {
    call: async (op, args, onProgress) => {
      try {
        return await ops[op](...args, onProgress);
      } finally {
        push();
      }
    },
    sync() {},
  };
}
// 메인 스레드에서도 도는 엔진 모듈(weights.js · snapref-state.js)이 쓸 것
connectHost({ log, emit, screen: readScreen, recall, remember });
let live = null; // 준비된 엔진
const inWorker = new URLSearchParams(location.search).get("worker") !== "0";
const engine = (inWorker ? startWorker().catch((e) => (console.warn(e), startHere())) : startHere()).then((e) => (live = e));
engine.catch((e) => {
  console.error(e);
  log($t("engine.startFailedLog", { error: e.message }), "err");
});
const call = async (op, args = [], onProgress) => (await engine).call(op, args, onProgress);

// 바뀐 화면 상태를 엔진에 알린다. 일을 부탁할 때마다 저절로 하고, 도는 동안 바뀐 것은 아래 듣는 쪽과 화면 모듈의 refresh가 부른다
function syncEngine() {
  live?.sync();
  clearTimeout(sweeping);
  sweeping = setTimeout(sweep, 1000);
}
for (const type of ["input", "change", "click"]) document.addEventListener(type, () => setTimeout(syncEngine));

// ── 엔진이 들고 있는 파일 놓기 ──
// 칸에도 큐에도 없는 것은 놓는다. 방금 만들어 아직 칸에 넣지 않은 것을 놓지 않게 조금 뒤에 본다
const held = { sources: new Set(), references: new Set(), loras: new Set() };
const hold = (kind, v) => (held[kind].add(v.seq), v);
let sweeping = 0;
function sweep() {
  const jobs = [jobState.cur, ...genQueue].filter(Boolean);
  const used = {
    sources: [...Object.values(ll), ...jobs.flatMap((j) => j.lllite ?? [])].map((s) => s.source),
    references: [...snap.slots, ...jobs.flatMap((j) => j.snapref?.refs ?? [])].map((r) => r.image),
    loras: lora.items.map((i) => i.src),
  };
  const drop = {};
  for (const [kind, set] of Object.entries(held)) {
    const keep = new Set(used[kind].map((v) => v?.seq)),
      gone = [...set].filter((seq) => !keep.has(seq));
    gone.forEach((seq) => set.delete(seq));
    if (gone.length) drop[kind] = gone;
  }
  if (Object.keys(drop).length) call("drop", [drop]);
}

// ── 화면이 부르는 일 ──
// 고른 모델을 올린다(loader.js). 생성 중이면 엔진이 안내하고 그만둔다
async function loadAll() {
  if (!queueBusy()) {
    // 엔진의 답을 기다리지 않고 바로 잠근다 — 엔진을 아직 불러오는 중이거나 워밍업 중이면 답이 늦다
    setStarting(true);
    document.dispatchEvent(new CustomEvent("anima:load-busy", { detail: { busy: true } }));
    await ensurePersistentCache(); // 영구 보관은 화면에서만 부탁할 수 있다
  }
  try {
    await call("loadAll");
  } catch (e) {
    log($t("loader.loadFailed", { error: e.message }), "err"); // 엔진을 띄우지 못했다(로드의 오류는 loader.js가 알린다)
    emit("anima:load-busy", { busy: false });
  } finally {
    setStarting(false);
  }
}
const reloadDit = () => call("reloadDit");
// 한 장 만들기(generate.js). 끝나면(실패해도) finishJob을 부른다
const forEngine = (job) => ({ ...job, lllite: job.lllite?.map(slim) ?? null });
const generate = (job) => (setLlliteJob(job), call("generate", [forEngine(job)]));
const finishJob = () => call("finishJob").finally(() => setLlliteJob(null));
const cancelGenerate = () => call("cancelGenerate");
// 다음 장에 필요한 것을 미리 만들어 둔다(prepare.js). 언제 부를지는 preload.js
const prepare = (job) => call("prepare", [forEngine(job)]);
const stopPrepare = () => call("stopPrepare");
const clearCache = () => call("clearCache");
const isDitCached = (key) => call("isDitCached", [key]);
const setCustomFiles = (files) => call("setCustomFiles", [[...files]]);
const readLora = async (file) => hold("loras", await call("addLoraFile", [file]));
// 참조 이미지: 파일 → { seq, name, 크기, tokens } (snapref.js prepareReference)
const readReference = async (file, megapixels) => hold("references", await call("prepareReference", [file, megapixels]));
// 칸에서 뺀 참조의 잠재 · K/V 놓기. 큐가 도는 동안에는 그 장이 쓰고 있을 수 있어 끝난 뒤에 한다
let clearLater = false;
const clearSnaprefCache = () => (queueBusy() ? void (clearLater = true) : call("clearSnaprefCache"));
document.addEventListener("anima:queue-idle", () => clearLater && ((clearLater = false), clearSnaprefCache()));
// 구도 제어의 재료: 그림 파일 · 3D 포즈 장면 → { seq, name, … } (control-map.js)
const imageSource = async (file) => ({ ...hold("sources", await call("addImage", [file])), name: file.name });
const sceneSource = async (scene, name = $t("pose3dSource.pose3dName")) => ({ ...hold("sources", { seq: await call("addScene", [scene]) }), name, scene });
// 인페인트: { image, mask } PNG, 미리 준비할 때는 { image }(inpaint.js addInpaint) → ll.inpaint.source에 넣을 재료
const inpaintSource = async (edit) => ({ ...hold("sources", await call("addInpaint", [edit])), name: $t("inpaint.name") });
// 물건 선택(object-finder.js). 생성 · 로드 중이면 null
const findObject = (req, onProgress) => call("findObject", [req], onProgress);
const releaseFinder = () => call("releaseFinder");
const conditionMap = (source, kind, W, H, onProgress) => call("conditionMap", [source.seq, kind, W, H], onProgress);

export { cancelGenerate, clearCache, clearSnaprefCache, conditionMap, ditSessions, findObject, finishJob, generate, imageSource, inpaintSource, isDitCached, loadAll, loadState, prepare, readLora, readReference, releaseFinder, reloadDit, sceneSource, sess, setCustomFiles, stopPrepare, syncEngine };

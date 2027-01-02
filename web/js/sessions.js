// 올라와 있는 세션들과 그 수명: 만들기 · 내리기 · 내렸다가 다시 올리기.
import { $t } from "./i18n.js";
import { emit, log } from "./host.js";
import { WEBGPU, ort } from "./ort.js";
import { isActive } from "./lllite-state.js";
import { settings } from "./settings.js";
import { snaprefWanted } from "./snapref-state.js";
import { opfsUnavailable } from "./weights.js";

// sess: 지금 생성에 쓰는 세션들 — dit(= 고른 모델의 ditSessions 항목) · te · adapter · vae(또는 vaeHead · vaeTail · …) · vaeWebnn · pixelHead · ditHead · ditHeadK
const sess = {};
const tok = {}; // 토크나이저: qwen · t5
const ditSessions = {}; // 모델 키 → 상주 DiT 세션 (단일 상주라 많아야 하나)
// loading: 로드 진행 중 여부 — 큐가 끝날 때 로드 버튼을 다시 켜도 되는지 판단에 쓴다 (queue.js)
// warmup: 로드 직후 백그라운드 셰이더 워밍업의 Promise. 세션을 쓰거나 내리기 전에 기다린다.
// ditGen: DiT를 새로 올리거나 LoRA를 가중치에 다시 합칠 때마다 1씩 는다(저VRAM 모드의 다시 만들기는 세지 않는다 — 같은 가중치).
//   SnapRef가 받아 둔 참조 K/V가 지금 가중치(모델·LoRA)로 만든 것인지 가리는 데 쓴다 (snapref.js).
// shared: 공용 세션(TE · 어댑터 · VAE)이 올라와 있는가
const loadState = { loading: false, warmup: null, ditGen: 0, shared: false };

// ── 만들기 ──
// WebGPU 세션을 만들고, 같은 입력으로 다시 만들 재료(recipe)를 붙여 둔다(저VRAM 모드 — 아래 lowVramBeforeVae).
// ext: [{ path, data, get }] — get()은 같은 바이트를 다시 읽는다(OPFS 캐시·고른 파일). get이 없는 것(병합한 LoRA)은
// 세션을 내렸다 올릴 일이 있을 때만 바이트를 붙잡아 둔다(RAM을 그만큼 쓴다): 저VRAM 모드가 켜져 있거나, 참조 이미지(SnapRef) · 인페인트를 켰을 때
// (참조를 준비하는 동안 생성용 세션을 내린다 — parkForSnapref). 못 붙잡으면 재료가 불완전해 내리지 않는다.
const create = (graph, opts, ext) => ort.InferenceSession.create(graph, ext.length ? { ...opts, externalData: ext.map(({ path, data }) => ({ path, data })) } : opts);
// baker: LoRA를 가중치에 합치는 쪽(lora-bake.js, DiT만). 만드는 동안 생긴 GPU 버퍼를 적어 두고, 다시 만들면 합쳐져 있던 것을 다시 합친다
async function createSession(graph, ext = [], opts = WEBGPU, baker = null) {
  const s = await (baker ? baker.track(() => create(graph, opts, ext)) : create(graph, opts, ext));
  const keep = settings.lowVram || snaprefWanted() || isActive("inpaint");
  s.recipe = { graph, opts, baker, ext: ext.map(({ path, data, get }) => ({ path, get: get ?? (keep ? () => data : null) })) };
  return s;
}
const recipeComplete = (s) => !!(s && s.recipe && s.recipe.ext.every((e) => e.get));
// onProgress: (비율, 하는 일) — 파일을 읽는 동안 0~0.5, 그 뒤는 세션 만들기라 비율을 알 수 없다
async function recreateSession(r, onProgress = () => {}) {
  const ext = [];
  for (const e of r.ext) {
    ext.push({ path: e.path, data: await e.get() });
    onProgress((ext.length / r.ext.length) * 0.5);
  }
  await onProgress(0.5, $t("loader.preparingShaders"));
  const make = () => create(r.graph, r.opts, ext);
  const s = await (r.baker ? r.baker.track(make) : make());
  try {
    await r.baker?.restore(new Map(ext.map((e) => [e.path, e.data])));
  } catch (e) {
    await releaseQuietly(s); // 아무도 들고 있지 않은 세션이 GPU 메모리를 잡고 있지 않게
    throw e;
  }
  s.recipe = r;
  return s;
}

// DiT 세션에 붙여 두는 정보. 세션을 다시 만들 때(저VRAM · 참조 이미지 준비 · WebNN 크기 바꾸기) 새 세션으로 옮긴다 — 항목을 더하면 여기에도 적는다.
//   실제로 올린 것: precision · weights(WebNN: "fp16" | "int8") · loraManifest · snaprefKind(타깃용 그래프: "" · "T" · "Td") · lllite(끼운 모듈들) · loras(들어가 있는 LoRA들 — lora.js activeLoras의 모양) · loraBake(그것을 가중치에 합치는 쪽)
//                  io(파일을 얻는 곳) · spHead(Spectrum 머리의 위치) · spectrum(false | { gpu }) · customVersion(사용자 모델의 파일 선택)
//   요청했던 것: requested* — 그래프가 없어 다른 것으로 내려간 경우에 다시 올리기를 되풀이하지 않게, 설정이 바뀌었는지는 이것과 견준다(loader.js reloadReasons)
const DIT_META = ["io", "loraManifest", "precision", "weights", "requested", "requestedWeights", "requestedPixel", "requestedSnapref", "requestedLllite", "snaprefKind", "lllite", "loras", "loraBake", "customVersion", "spHead", "spectrum"];
const ditMeta = (s) => Object.fromEntries(DIT_META.map((k) => [k, s[k]]));

// ── 내리기 ──
const isSession = (s) => typeof s?.release === "function";
const sharedKeys = () => Object.keys(sess).filter((k) => k !== "dit" && isSession(sess[k])); // DiT는 ditSessions가 관리
const settle = () => new Promise((r) => setTimeout(r, 300)); // GPU 버퍼 반납 정리 시간
async function releaseQuietly(s) {
  try {
    await s.release();
  } catch (e) {
    console.warn($t("loader.releaseFailed"), e);
  }
}
async function releaseShared() {
  for (const k of sharedKeys()) {
    await releaseQuietly(sess[k]);
    sess[k] = null;
  }
  loadState.shared = false;
}
// DiT를 내릴 때는 공용 세션(TE·어댑터·VAE)도 함께 내린다(다음 loadAll이 OPFS 캐시에서 다시 올림).
// ORT WebGPU EP는 실행 중간 버퍼를 GPU 컨텍스트의 버킷 캐시에 남겨 두는데(생성 1회 후 ~3.6GB), 이 캐시는 세션 하나를
// release()해도 그대로이고 컨텍스트를 쓰는 세션이 전부 해제돼야 사라진다(ORT 1.26 WebGpuContextFactory::ReleaseContext).
// DiT만 갈아 끼우면 상주 VRAM이 8.6 → 9.7GB로 늘고 생성 정점이 16GB 상한에 닿아 VAE가 느려진다.
// 캐시 모드(storageBufferCacheMode)는 ORT JS가 EP를 붙인 뒤에 설정을 넣어 바꿀 수 없다.
async function releaseDit(key) {
  if (sess.dit === ditSessions[key]) sess.dit = null;
  await releaseQuietly(ditSessions[key]);
  delete ditSessions[key];
  await releaseShared();
  await settle();
}

// ── 저VRAM 모드 (고급 옵션 settings.lowVram, 표준·빠르게 경로) ──
// ORT WebGPU는 실행 중간 버퍼를 GPU 컨텍스트 캐시에 남기고, 그 캐시는 컨텍스트의 세션이 전부 풀려야 사라진다(releaseDit 주석).
// VRAM 8GB급에서는 VAE 디코드 때 생긴 버퍼가 캐시에 남아, 다음 장부터 DiT 가중치가 시스템 메모리로 밀려나 2배 가까이 느려진다.
// 띠를 더 잘게 나누면 VAE는 빨라져도 캐시에 남는 크기 종류가 늘어 DiT가 더 느려진다. 그래서 VAE 직전에 세션을 전부 내려
// 캐시를 비우고 VAE만 다시 만들어 디코드한 뒤, 장이 끝나면(generate.js finishJob) 나머지를 재료(recipe)로 다시 만든다.
// 8GB 흉내 실측(2026-11-14, Turbo 1024², 2장째부터): 35~38s → 약 19.4s(그림 14.8s + 다시 만들기 4.6s), 그림 비트 동일(LoRA 포함).
// 16GB에서는 다시 만드는 시간(3.7~4.3s)과 그 뒤 첫 실행의 셰이더 준비(약 1s)만큼 느려진다(12.6 → 약 18s). 다시 읽은 가중치 사본 때문에 물리 RAM이 약 3GB 더 잡힌다(GC 전까지).
// WebNN DiT에는 쓰지 않는다(별도 장치라 이 캐시와 무관하다. 8GB에서 WebNN은 픽셀 헤드 디코드 + int8 가중치일 때만 들어간다 — 2026-12-02 흉내 실측).
let parked = null; // 내린 상태: { key, label, dit: { recipe, meta }, items: [[sess 키, recipe]] }
const allRestorable = () => [sess.dit, ...sharedKeys().map((k) => sess[k])].every(recipeComplete);
let lowVramWarned = "";
function lowVramReady() {
  if (!settings.lowVram || parked || !sess.dit || sess.dit.staticLat) return false;
  // OPFS 캐시가 없으면(사생활 모드 등) 다시 올릴 때마다 가중치를 네트워크로 다시 받게 된다
  const msg = opfsUnavailable() ? $t("loader.lowVramNoOpfs") : allRestorable() ? "" : $t("loader.lowVramIncomplete");
  if (msg && msg !== lowVramWarned) log($t("loader.lowVramWarn", { msg: (lowVramWarned = msg) }), "dim");
  return !msg;
}
// 세션을 전부 내린다(GPU 캐시까지 비워진다). 다시 올리기는 lowVramRestore. label = 다시 올릴 때 로그에 붙일 말.
async function parkSessions(key, label) {
  const d = ditSessions[key];
  parked = { key, label, dit: { recipe: d.recipe, meta: ditMeta(d) }, items: [] };
  sess.dit = null;
  delete ditSessions[key];
  await d.release();
  for (const k of sharedKeys()) {
    parked.items.push([k, sess[k].recipe]);
    await sess[k].release();
    sess[k] = null;
  }
  await settle();
}
// VAE 디코드 직전: 세션을 전부 내리고 VAE만 다시 만든다.
async function lowVramBeforeVae(key) {
  await parkSessions(key, $t("loader.lowVramLabel"));
  for (const [k, r] of parked.items) if (k.startsWith("vae")) sess[k] = await recreateSession(r);
}
// SnapRef(참조 이미지)의 인코딩·레퍼런스 패스 직전: 세션을 전부 내려 GPU를 비운다(snapref.js — 끝나면 lowVramRestore로 다시 올린다).
// 레퍼런스 패스용 세션을 생성용 세션과 겹쳐 올리면 GPU 사용량이 3GB 가까이 늘어난 채로 남는다(겹쳐도 내릴 수 없는 캐시 — releaseDit 주석).
// 세션을 다시 만들 재료가 다 있을 때만(모델 캐시 사용 가능 + 병합한 LoRA 가중치를 보관 중) 내리고 true. 아니면 그대로 두고 false.
async function parkForSnapref(key, label = $t("loader.snaprefLabel")) {
  if (parked || !sess.dit || sess.dit !== ditSessions[key] || sess.dit.staticLat || opfsUnavailable() || !allRestorable()) return false;
  await parkSessions(key, label);
  return true;
}
// 장이 끝난 뒤(실패해도): 내린 세션을 다시 만든다. 실패하면 모델을 내린 상태로 두고 다시 로드를 안내한다.
// onProgress: (비율, 하는 일) — 참조 준비의 마지막 단계 표시(snapref.js)
async function lowVramRestore(onProgress = () => {}) {
  const p = parked;
  if (!p) return;
  const t0 = performance.now();
  try {
    // 공용 세션(텍스트 인코더·VAE 등)이 앞의 40%, DiT가 나머지
    for (const [i, [k, r]] of p.items.entries()) {
      if (!sess[k]) sess[k] = await recreateSession(r);
      await onProgress(((i + 1) / p.items.length) * 0.4);
    }
    const d = Object.assign(await recreateSession(p.dit.recipe, (f, note) => onProgress(0.4 + f * 0.6, note)), p.dit.meta);
    ditSessions[p.key] = d;
    sess.dit = d;
    log($t("loader.modelRestored", { label: p.label, sec: ((performance.now() - t0) / 1000).toFixed(1) }), "dim");
  } catch (e) {
    console.error(e);
    log($t("loader.modelRestoreFailed", { label: p.label, error: e.message }), "err");
    await releaseShared();
  }
  parked = null;
  emit("anima:model-restored", { loaded: Object.keys(ditSessions) }); // 내린 동안에는 '반영 필요'를 가릴 수 없었다 (snapref-ui.js)
}

// WebNN으로 올린 모델에서 참조 이미지를 인코딩할 때(snapref.js): 인코더는 WebGPU에서 돌고, 그 실행 버퍼 캐시는 WebGPU 세션이 전부 내려가야 사라진다
// (위 저VRAM 모드 설명). DiT가 WebNN이면 WebGPU에는 TE·어댑터·VAE·픽셀 헤드만 있다 — 그것들을 내렸다가 인코딩 뒤 다시 올린다.
// 안 내리면 인코딩 한 번에 GPU 사용량이 약 2.3GB 늘어난 채로 남는다(2026-11-29 실측). 재료가 불완전하면(모델 캐시를 쓸 수 없음) 내리지 않고 null.
async function parkWebgpuShared() {
  if (opfsUnavailable()) return null;
  const keys = sharedKeys().filter((k) => sess[k].recipe); // 재료가 없는 것은 WebNN 세션이다
  if (!keys.every((k) => recipeComplete(sess[k]))) return null;
  const items = [];
  for (const k of keys) {
    items.push([k, sess[k].recipe]);
    await sess[k].release();
    sess[k] = null;
  }
  await settle();
  return items;
}
async function restoreWebgpuShared(items) {
  try {
    for (const [k, r] of items) if (!sess[k]) sess[k] = await recreateSession(r);
  } catch (e) {
    loadState.shared = false; // 다음 모델 로드가 공용 세션을 다시 올린다
    throw new Error($t("loader.sharedReloadFailed", { error: e.message }));
  }
}

export { createSession, ditMeta, ditSessions, loadState, lowVramBeforeVae, lowVramReady, lowVramRestore, parkForSnapref, parkWebgpuShared, releaseDit, releaseQuietly, restoreWebgpuShared, sess, tok };

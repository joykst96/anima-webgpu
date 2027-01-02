// 모델 로드: 토크나이저 · 공용 세션(TE · 어댑터 · VAE) · DiT를 올리고, 설정이 바뀌면 다시 올린다. DiT는 하나만 상주한다.
//   weights.js 내려받기 · 캐시   model-files.js 파일 이름 고르기   graph-parts.js 그래프에 붙이는 것 · 외부 가중치
//   sessions.js 올라온 세션의 수명   webnn-dit.js WebNN 세션   warmup.js 셰이더 워밍업
// 화면은 이 파일을 직접 부르지 않는다 — engine.js를 거친다(엔진은 워커에서 돈다).
import { $t } from "./i18n.js";
import { HAS_WEBNN } from "./caps.js";
import { MODELS, PATHS } from "./config.js";
import { buildLoraExternal, loraMergeNote, readShards, snaprefExternal, withLllite, withLoraSlots, withPixelTap, withSpectrumTap } from "./graph-parts.js";
import { emit, log, nextPaint, screen } from "./host.js";
import { encodeBeforeLoad } from "./inpaint.js";
import { llliteGpuIdle, llliteRequest } from "./lllite-state.js";
import { createBaker } from "./lora-bake.js";
import { activeLoras, lora, withCurrentWeights } from "./lora.js";
import { bakesLora, customFilesVersion, ditBase, firstCustomGraph, ioFor, loraBake, pickDitGraph, serverIO, slotBase, spectrumHeadFor, standardBase } from "./model-files.js";
import { PIXEL_FEAT, SPECTRUM_FEAT } from "./onnx-tap.js";
import { WEBGPU } from "./ort.js";
import { wantPrep } from "./prep-gate.js";
import { BUSY_MSG, queueBusy } from "./queue-state.js";
import { createSession, ditSessions, loadState, releaseDit, releaseQuietly, sess, tok } from "./sessions.js";
import { releaseFinder } from "./object-finder.js";
import { ditNeedsReload, reloadReasons } from "./reload.js";
import { PRECISION_LABEL, settings } from "./settings.js";
import { snaprefTargetKind, snaprefWanted } from "./snapref-state.js";
import { loadTokenizer } from "./tokenizer.js";
import { warmup } from "./warmup.js";
import { loadWebnnDit, loadWebnnVae } from "./webnn-dit.js";
import { webnnIsDirectml } from "./webnn-provider.js";
import { baseName, cacheStats, cacheTally, logTally, pruneOldCache } from "./weights.js";

// ── 세션 하나 올리기 (WebGPU) ──
// 그래프의 외부 가중치. 샤드 manifest(shard_onnx_data.py 산출물 — ArrayBuffer 2GB 상한 우회)가 먼저고, 없으면 단일 .data(dynamo exporter 기본 산출물).
// sharded = manifest가 있을 수 있는 그래프인가(DiT · te). adapter/vae는 단일 .data라 manifest를 묻지 않아 404를 피한다.
async function readWeights(io, base, sharded, hits, onProgress) {
  const mani = sharded ? await io.json(base + ".manifest.json") : null;
  if (mani) return readShards(io, base, mani.shards, hits, onProgress);
  const dataUrl = base + ".data";
  if (!(await io.has(dataUrl))) return [];
  return [{ path: baseName(dataUrl), data: await io.bytes(dataUrl, onProgress, hits), get: () => io.bytes(dataUrl, undefined, true), open: () => io.open?.(dataUrl) }];
}
async function compile(name, graph, ext, onProgress, baker = null) {
  log($t("loader.compilingShaders", { name }), "dim");
  onProgress(0.95, $t("loader.preparingShaders"));
  await nextPaint(); // 바로 뒤에 메인 스레드가 몇 초 막힌다 — 문구가 먼저 그려지게
  const s = await createSession(graph, ext, WEBGPU, baker);
  onProgress(1);
  return s;
}
// 공용 세션(TE · 어댑터 · 분할하지 않은 VAE)
async function loadShared(name, url, onProgress) {
  log($t("loader.readingGraph", { name }), "dim");
  const hits = cacheTally();
  const graph = await serverIO.bytes(url, (f) => onProgress(f * 0.05), hits);
  const ext = await readWeights(serverIO, url, name === "te", hits, (f) => onProgress(0.05 + f * 0.85));
  logTally(name, hits);
  const s = await compile(name, graph, ext, onProgress);
  log(`${name} OK`, "ok");
  return s;
}
// LoRA를 가중치에 합치는 쪽(lora-bake.js). 층의 자리는 슬롯 그래프에서 읽으므로 그것이 없는 모델이면 null
async function bakerFor(key, io, ext) {
  const base = slotBase(key, io),
    url = base && (await pickDitGraph(io, base, false));
  if (!url) return null;
  return createBaker(async () => ({ graph: await io.bytes(url, undefined, true), lman: await io.json(base + ".lora_manifest.json") }), new Map(ext.map(({ path, get, open }) => [path, { get, open }])));
}
// loras를 baker의 세션에 합친다(비었으면 원본으로 되돌린다). data: 이미 읽어 둔 샤드
async function bakeLoras(baker, loras, onProgress, data) {
  const t0 = performance.now(),
    r = await baker.apply(loras, { data, onProgress });
  lora.lastReport = !loras.length ? "" : $t("loader.loraBaked", { n: loras.length, applied: r.applied, total: r.total, x: r.notes ? ` (${r.notes})` : "" });
  if (loras.length) log(`${lora.lastReport} · ${((performance.now() - t0) / 1000).toFixed(1)}s`, r.applied ? "ok" : "err");
}
// 합치지 못했다: 이 페이지에서는 슬롯 방식으로만 한다
function bakeFailed(e) {
  console.error(e);
  loraBake.failed = true;
  log($t("loader.loraBakeFailed", { error: e.message }), "err");
}
// DiT. sr = 참조 이미지(SnapRef)용 그래프의 종류(model-files.js standardBase — "" 원래 그래프 · "T" · "Td" 타깃용 · "R…" 레퍼런스 패스용)
// io = 파일을 얻는 곳(model-files.js ioFor). 세션에 적어 두고, 나중에 같은 모델의 다른 그래프를 읽을 때도 그것을 쓴다
// loras = 넣을 LoRA들. 이것도 세션에 적어 둔다
async function loadDit(key, io, name, sr, onProgress, loras = activeLoras()) {
  const isRef = sr.startsWith("R");
  // WebNN: 되면 그 세션을 쓰고, 안 되면 아래 표준 경로를 그대로 탄다. 참조 이미지를 켰어도 원래 그래프로 올리고, 참조를 쓰는 장에서
  // 세션을 고쳐 만든다(webnn-dit.js resizeWebnnDit). 표준 커널의 레퍼런스 패스용은 WebNN으로 올리지 않는다.
  if (settings.precision === "webnn" && !isRef) {
    const url = ditBase(key, io, loras.length > 0); // 사용자 모델이 변환 묶음이 아니면 null
    const s = url && (await loadWebnnDit(name, url, onProgress, io, loras));
    if (s) return Object.assign(s, { io, loras });
  }
  const base = await standardBase(key, io, sr, loras.length > 0);
  if (!base) throw new Error($t("loader.noSnaprefGraphInFolder"));
  // 같은 가중치(샤드 · 곁파일 공유)를 쓰는 그래프 가운데 고른다: '빠르게'면 블록 내부 fp16 그래프, 없으면 '표준'.
  // 레퍼런스 패스용은 '빠르게'가 없다 — '빠르게'로 올린 모델도 레퍼런스 패스는 블록 내부 fp32로 한 번 돈다.
  const fast = settings.precision === "fast" && !isRef ? await pickDitGraph(io, base, true) : null;
  const graphUrl = fast ?? (await pickDitGraph(io, base, false)) ?? base,
    precision = fast ? "fast" : "standard";
  if (key === "custom") log($t("loader.loadingUserFile", { name, onnxFile: baseName(graphUrl) }), "dim");
  else log($t("loader.readingGraph", { name }), "dim");
  if (!isRef && !fast) {
    if (key === "custom" && settings.precision !== precision) log($t("loader.precisionGraphMissingInFiles", { v: PRECISION_LABEL[settings.precision], v2: PRECISION_LABEL[precision] }), "dim");
    else if (settings.precision === "fast") log($t("loader.fastGraphMissing", { fast: PRECISION_LABEL.fast, standard: PRECISION_LABEL.standard }), "err");
  }
  const hits = cacheTally();
  let graph = await io.bytes(graphUrl, (f) => onProgress(f * 0.05), hits);
  if (!isRef) graph = withPixelTap(name, withSpectrumTap(graph)); // 레퍼런스 패스는 v_pred를 쓰지 않는다
  const ext = await readWeights(io, base, true, hits, (f) => onProgress(0.05 + f * 0.85));
  // LoRA 슬롯 목록은 슬롯 그래프에만 있다(그 밖에는 묻지 않아 404를 피한다). 사용자 모델은 이름 규칙을 따르지 않을 수 있어 늘 찾아본다
  const lman = base.includes("_q8a4fnLs") || key === "custom" ? await io.json(base + ".lora_manifest.json") : null;
  if (lman) {
    const loraExt = await buildLoraExternal(graph, lman, loras, (f) => onProgress(0.9, loraMergeNote(f)));
    graph = withLoraSlots(graph, lman, loraExt);
    ext.push(loraExt);
  }
  if (sr) ext.push(...(await snaprefExternal(io, base, hits, (f) => onProgress(0.9 + f * 0.05, $t("loader.readingSnaprefAdapter")))));
  const lllite = isRef ? { graph, ext: [], mods: [] } : await withLllite(name, graph, (f) => onProgress(0.9 + f * 0.05, $t("loader.readingLlliteShort")));
  ext.push(...lllite.ext);
  logTally(name, hits);
  const baker = lman ? null : await bakerFor(key, io, ext),
    s = await compile(name, lllite.graph, ext, onProgress, baker);
  if (baker && loras.length) {
    try {
      await bakeLoras(baker, loras, (f) => onProgress(0.95, loraMergeNote(f)), new Map(ext.map((e) => [e.path, e.data])));
    } catch (e) {
      bakeFailed(e);
      await releaseQuietly(s);
      return loadDit(key, io, name, sr, onProgress, loras);
    }
  }
  s.loras = loras;
  s.loraBake = baker;
  s.io = io;
  s.lllite = lllite.mods;
  s.loraManifest = lman;
  s.precision = precision;
  s.snaprefKind = sr;
  // Spectrum 머리의 위치(ensureSpectrumHead가 처음 쓸 때 받는다). 사용자 모델이면 WebNN fp16 파일을 함께 변환한 폴더에 있다 — 없으면 Spectrum만 못 쓴다
  const headUrl = isRef ? null : spectrumHeadFor(base);
  if (headUrl) s.spHead = { io, url: headUrl };
  log(`${name} OK (${PRECISION_LABEL[precision]})`, "ok");
  return s;
}
// SnapRef 레퍼런스 패스용 세션을 만든다(snapref.js가 한 번 돌리고 내린다). 가중치 샤드는 캐시에서 다시 읽는다. 그래프가 없으면 null.
// sfx = 모드 전용 가지의 접미("s" = style, "d" = 두 캐릭터 duo_ref): 가지가 붙은 그래프(<그래프>_srR<sfx>.onnx)로 — 그 가지의 가중치 파일을 더 받는다.
// io · loras = 생성에 쓰는 세션의 것(올린 뒤에 사용자가 다른 모델을 골랐거나 LoRA 목록을 바꿨어도 같은 모델로 돈다)
async function loadSnaprefRefSession(key, { io, loras }, onProgress = () => {}, sfx = "") {
  const sr = "R" + sfx;
  return (await standardBase(key, io, sr, loras.length > 0)) ? loadDit(key, io, $t("loader.refSessionName", { key }), sr, onProgress, loras) : null;
}

// ── VAE · 머리 ──
// VAE 분할 그래프(<vae>_head.onnx / <vae>_tail.onnx, export/split_vae.py)가 서버에 있으면 둘을 올린다.
// 가중치는 원본 .data를 함께 쓴다. 없으면 null → 기존 단일 VAE (web/js/vae.js가 경로를 고른다).
async function loadVaeSplit(url, onProgress) {
  const files = (sfxs) => sfxs.map((s) => url.replace(/\.onnx$/, s + ".onnx"));
  const present = async (urls) => (await Promise.all(urls.map(serverIO.has))).every(Boolean);
  const main = files(["_head", "_tail"]);
  if (!(await present(main))) return null;
  log($t("loader.vaeSplit"), "dim");
  const hits = cacheTally(),
    read = (u) => serverIO.bytes(u, undefined, hits);
  const ext = await readWeights(serverIO, url, false, hits, (f) => onProgress(f * 0.9));
  const split = { vaeHead: await createSession(await read(main[0]), ext), vaeTail: await createSession(await read(main[1]), ext) };
  // head 어텐션 청크 분할 조각(_head_a/_attn/_head_b)이 있으면 1536² 이상에서 쓴다 (vae.js runHead)
  const chunked = files(["_head_a", "_attn", "_head_b"]);
  if (await present(chunked)) {
    const [a, attn, b] = await Promise.all(chunked.map(read));
    split.vaeHeadA = await createSession(a, ext, { ...WEBGPU, preferredOutputLocation: "gpu-buffer" });
    split.vaeAttn = await createSession(attn);
    split.vaeHeadB = await createSession(b, ext);
  }
  onProgress(1);
  logTally("vae", hits);
  log("vae OK", "ok");
  return split;
}
// 픽셀 헤드(export/export_pixel_head.py 산출물, 가중치 포함 단일 파일 약 89MB)를 올린다. 없거나 실패하면 null → VAE로 디코드.
// detile: 얼룩을 줄인 헤드(실험, settings.pixelDetile). 이 배포에 없거나 못 올리면 기본 헤드로 — VAE로 내려가면 GPU 메모리가 약 4GB 더 든다.
// loaded: 지금 올라와 있는 헤드. 올릴 것과 같으면 그대로 돌려준다. 어느 헤드인지는 recipe.url에 적는다(세션을 내렸다 올려도 남는다 — sessions.js)
let detileFailed = false; // 못 올린 헤드를 장마다 다시 받지 않게. 모델을 다시 로드하면 다시 시도한다
const isDetile = (s) => !!s && s.recipe.url === PATHS.pixelHeadDetile;
async function loadPixelHead(detile, onProgress, loaded = null) {
  const url = (detile && !detileFailed && PATHS.pixelHeadDetile) || PATHS.pixelHead;
  if (url && loaded?.recipe.url === url) return loaded;
  if (!url) {
    log($t("loader.pixelHeadNotDeployed"), "err");
    return null;
  }
  try {
    log($t("loader.pixelHeadLoading"), "dim");
    const graph = await serverIO.bytes(url, (f) => onProgress($t("loader.pixelHeadProgress", { v: (f * 100) | 0 })));
    const s = await createSession(graph);
    s.recipe.url = url;
    log(isDetile(s) ? $t("loader.pixelDetileOk") : $t("loader.pixelHeadOk"), "ok");
    return s;
  } catch (e) {
    console.error(e);
    if (url === PATHS.pixelHeadDetile && PATHS.pixelHead) {
      detileFailed = true;
      log($t("loader.pixelDetileFailed", { error: e.message }), "err");
      return loadPixelHead(false, onProgress, loaded);
    }
    log($t("loader.pixelHeadFailed", { error: e.message }), "err");
    return null;
  }
}
// 이 장이 쓸 헤드가 올라와 있는 것과 다르면 바꿔 끼운다(generate.js가 샘플링 전에 부른다). DiT는 그대로다 — 두 헤드의 입력이 같다.
// 돌려주는 값: 얼룩을 줄인 헤드로 디코드하는가(생성 정보에 적는다)
async function ensurePixelHead(detile, onProgress) {
  const old = sess.pixelHead;
  if (!old) return false;
  sess.pixelHead = (await loadPixelHead(detile, onProgress, old)) ?? old;
  if (sess.pixelHead !== old) await releaseQuietly(old);
  return isDetile(sess.pixelHead);
}
// 표준 커널의 Spectrum 머리(final_layer: 특징 · timesteps → v_pred)를 처음 쓸 때 올린다 (generate.js가 Spectrum을 실제로 쓸 장에서 부른다).
// 머리는 WebNN용으로 배포한 <dit>_q8a4fns_wnnd_head.onnx + .data(fp16, 37MB)를 WebGPU 세션으로 그대로 쓴다 — 표준 본체(int8 가중치)가 낸 특징을
// 같은 σ로 통과시키면 본체의 v_pred와 0.5% 안쪽으로 같다(2026-12-01 실측, 양자화 수준). 그래서 표준용 머리를 따로 만들지 않는다.
// 특징은 CPU로 읽어 spectrum.js가 합산한다(sess.dit.spectrum.gpu = false). 세션은 createSession으로 만들어 저VRAM 모드의 내렸다 올리기에 같이 실린다.
// WebNN 세션은 로드 때 이미 머리가 올라와 있다(webnn-dit.js loadSpectrumHead). 돌려주는 값: 지금 세션에서 Spectrum을 쓸 수 있는가.
async function ensureSpectrumHead() {
  const d = sess.dit;
  if (!d) return false;
  if (d.spectrum) return !!sess.ditHead;
  if (!d.spHead || !d.outputNames.includes(SPECTRUM_FEAT)) return false;
  const { io, url } = d.spHead;
  if (!sess.ditHead) {
    try {
      if (!((await io.has(url)) && (await io.has(url + ".data")))) throw new Error($t("loader.headGraphMissing", { where: io.where }));
      const t0 = performance.now();
      log($t("loader.spectrumHeadLoading"), "dim");
      sess.ditHead = await createSession(await io.bytes(url), await readWeights(io, url, false));
      sess.ditHeadK = null;
      log($t("loader.spectrumHeadOk", { sec: ((performance.now() - t0) / 1000).toFixed(1) }), "ok");
    } catch (e) {
      console.warn(e);
      d.spHead = null; // 다시 시도하지 않는다 (모델을 다시 로드하면 다시 본다)
      d.spWhy = e.message;
      return false;
    }
  }
  d.spectrum = { gpu: false };
  return true;
}

// ── 다시 올려야 하는가 ──
// 다시 올리는 까닭을 알린다. 여럿이면 앞의 것 하나만
function announceReload(dit) {
  const why = reloadReasons(dit),
    onOff = (v) => (v ? $t("loader.on") : $t("loader.off"));
  const say = (text, reason) => {
    log(text, "dim");
    if (reason) emit("anima:load-reason", { text: reason });
  };
  if (why.precision) return say($t("loader.precisionChanged", { v: PRECISION_LABEL[settings.precision], x: settings.precision === "webnn" ? " " + settings.webnnWeights : "" }));
  if (why.snapref) {
    const duoOnly = !!dit.requestedSnapref && snaprefWanted(); // 참조는 그대로 켜져 있고 '두 캐릭터'만 바뀜
    return say(
      duoOnly ? $t("loader.snaprefDuoChanged", { x: onOff(snaprefTargetKind() === "Td") }) : $t("loader.snaprefChanged", { x: onOff(snaprefWanted()) }),
      snaprefWanted() ? $t("loader.applyingSnapref") : $t("loader.removingSnapref"),
    );
  }
  if (why.lllite) return say($t("loader.llliteChanged"), $t("loader.applyingLllite"));
  say($t("loader.pixelHeadChanged", { x: onOff(settings.pixelHead) }));
}
// 참조 이미지(SnapRef)를 켰으면 타깃용 그래프로 — 같은 샤드를 쓰므로 추가로 받는 것은 그래프와 어댑터 가중치뿐이다.
// '두 캐릭터'면 duo_tgt 가지가 붙은 것(_srTd)으로, 없으면 _srT로(그 모델에서는 두 캐릭터 없이 — snapref.js가 알린다).
// 이 모델에 그 그래프가 없으면 원래 그래프로 올리고, 생성할 때 참조는 건너뛴다(snapref.js).
async function pickSnaprefKind(key, io) {
  const want = snaprefTargetKind();
  if (!want) return "";
  for (const k of want === "Td" ? ["Td", "T"] : ["T"]) if (await standardBase(key, io, k)) return k;
  if (key !== "custom") log($t("loader.snaprefNoGraphForModel"), "err");
  else if (settings.precision !== "webnn") log($t("loader.snaprefNoGraphInFolder"), "err"); // WebNN은 참조를 쓰는 장에서 제 그래프를 따로 찾는다
  return "";
}

// ── 모델 로드 ──
// 화면에서 고른 모델을 올린다. 이미 올라와 있고 설정이 그대로면 공용 세션만 확인한다. 오류는 로그로 남기고 삼킨다.
async function loadAll() {
  if (queueBusy()) {
    log(BUSY_MSG, "err");
    return;
  }
  wantPrep(null); // 도는 미리 준비를 멈춘다(prepare.js)
  await loadState.warmup; // 워밍업이 쓰는 세션을 release하지 않도록
  await llliteGpuIdle();
  if (queueBusy()) {
    // 기다리는 동안 생성을 눌렀다 — 그 장이 쓰는 세션을 내리지 않는다
    log(BUSY_MSG, "err");
    return emit("anima:load-busy", { busy: false });
  }
  loadState.loading = true;
  emit("anima:load-busy", { busy: true });
  try {
    await releaseFinder();
    await loadSelected(screen().modelKey);
  } catch (e) {
    log($t("loader.loadFailed", { error: e.message }), "err");
    console.error(e);
  }
  loadState.loading = false;
  emit("anima:load-busy", { busy: false });
}
async function loadSelected(key) {
  const t0 = performance.now();
  Object.assign(cacheStats, { hit: 0, miss: 0, downloaded: 0 });
  if (!tok.qwen) {
    log($t("loader.tokenizerLoading"), "dim");
    tok.qwen = await loadTokenizer("qwen3");
    tok.t5 = await loadTokenizer("t5");
    log($t("loader.tokenizerOk"), "ok");
  }
  if (key === "custom" && !firstCustomGraph()) return log($t("loader.customPickModel"), "err");
  // WebNN이 DirectML이 아닌 실행기로 돌면 올리지 않는다(webnn-provider.js). 표준으로 대신 올리지도 않는다 —
  // WebNN을 고른 까닭은 속도이고, 브라우저를 옵션과 함께 다시 켜면 되기 때문이다. 상주 모델을 내리기 전에 검사한다.
  if (settings.precision === "webnn" && HAS_WEBNN && (await webnnIsDirectml()) === false) {
    log($t("loader.notDirectml"), "err");
    emit("anima:webnn-not-directml");
    return;
  }

  // 단일 상주 정책: 다른 DiT가 VRAM에 있으면 새 모델 로드 전에 내린다.
  // (가중치는 OPFS에 남아 있어 재전환 시 다운로드 없이 컴파일만 다시 함)
  for (const k of Object.keys(ditSessions)) {
    if (k === key) continue;
    log($t("loader.freeingVram", { label: MODELS[k].label }), "dim");
    await releaseDit(k);
  }
  if (ditSessions[key] && ditNeedsReload(ditSessions[key])) {
    announceReload(ditSessions[key]);
    await releaseDit(key);
  }
  if (key === "custom" && ditSessions.custom && ditSessions.custom.customVersion !== customFilesVersion()) {
    log($t("loader.customFilesChanged"), "dim");
    await releaseDit(key);
  }

  if (!loadState.shared && !Object.keys(ditSessions).length) await encodeBeforeLoad();

  const items = []; // [이름, (진행) => 올리기]
  if (!loadState.shared)
    items.push(
      ["te", async (p) => (sess.te = await loadShared("te", PATHS.te, p))],
      ["adapter", async (p) => (sess.adapter = await loadShared("adapter", PATHS.adapter, p))],
      ["vae", async (p) => Object.assign(sess, (await loadVaeSplit(PATHS.vae, p)) ?? { vae: await loadShared("vae", PATHS.vae, p) })],
    );
  const ditReloaded = !ditSessions[key]; // 이번 호출에서 DiT를 새로 올리는지 (LoRA 목록이 실제 반영되는 시점)
  if (ditReloaded) {
    // 요청한 값들 — 실제로 올린 것과 다를 수 있다(sessions.js DIT_META). 올리는 동안 화면에서 바꾼 것을 올렸다고 적지 않게 시작할 때 읽는다
    const asked = { requested: settings.precision, requestedWeights: settings.webnnWeights, requestedPixel: settings.pixelHead, requestedSnapref: snaprefTargetKind(), requestedLllite: llliteRequest(), customVersion: customFilesVersion() };
    const io = ioFor(key),
      sr = await pickSnaprefKind(key, io);
    items.push([`dit:${key}`, async (p) => {
      const s = await loadDit(key, io, `dit:${key}`, sr, p);
      Object.assign(s, asked);
      loadState.ditGen++;
      ditSessions[key] = s;
    }]);
  }
  for (const [i, [name, load]] of items.entries())
    // stage: 비율을 알 수 없는 일을 하는 중이면 그 이름(셰이더 준비 · LoRA 병합 …)
    await load((fraction, stage = "") => emit("anima:load-progress", { name, index: i, count: items.length, fraction, downloaded: cacheStats.downloaded, stage }));
  loadState.shared = true;
  sess.dit = ditSessions[key];
  // WebNN DiT면 VAE도 WebNN으로(같은 크기 전용). releaseDit가 다른 세션과 함께 내리므로 DiT를 새로 올릴 때마다 다시 만든다.
  if (sess.dit.staticLat && !sess.vaeWebnn) sess.vaeWebnn = await loadWebnnVae(PATHS.vae, sess.dit.staticLat);
  // 픽셀 헤드(고급 옵션): DiT가 특징 출력을 가진 세션일 때만 올린다(헤드 자체는 WebGPU 세션 — DiT가 WebNN이어도 같다).
  // releaseDit가 다른 세션과 함께 내리므로 DiT를 새로 올릴 때마다 다시 만든다(파일은 캐시).
  if (settings.pixelHead && !sess.pixelHead) {
    if (sess.dit.outputNames.includes(PIXEL_FEAT)) {
      detileFailed = false;
      sess.pixelHead = await loadPixelHead(settings.pixelDetile, (text) => emit("anima:load-status", { text }));
    }
    else if (sess.dit.staticLat && !sess.dit.wnnDyn) log($t("loader.pixelHeadStaticSkip"), "dim");
  }
  // LoRA 상태는 DiT를 새로 올렸을 때만 갱신한다. 이미 상주한 모델이면 LoRA 목록이 반영되지 않았으므로
  // 변경 표시(dirty)를 지우면 안 된다. LoRA를 전부 지운 경우도 여기서 '해제·컴파일...' 문구를 정리한다.
  if (ditReloaded) {
    emit("anima:lora-applied", { text: !sess.dit.loras.length ? "" : sess.dit.loraManifest || sess.dit.loraBake?.applied.length ? lora.lastReport : $t("loader.noLoraSlots") });
  }
  const { hit, miss, downloaded } = cacheStats;
  if (hit + miss) log($t("loader.cacheUsedCount", { hit, v: hit + miss, v2: miss ? $t("loader.downloadedSize", { mb: (downloaded / 2 ** 20).toFixed(0) }) : "" }), miss ? "dim" : "ok");
  log($t("loader.loadDone", { sec: ((performance.now() - t0) / 1000).toFixed(1) }), "ok");
  const { label } = MODELS[key];
  emit("anima:load-done", { key, label }); // 올라간 그래프 구성이 바뀌었을 수 있다 (snapref-ui.js가 '반영 필요' 표시를 맞춘다)
  loadState.warmup = warmup(label);
  pruneOldCache(); // 백그라운드 — 로드가 끝난 뒤라 쓰는 중인 캐시 파일이 없다
}

// 올라온 세션을 그대로 두고 지금 LoRA 목록을 가중치에 합친다. 그럴 수 없으면(슬롯을 쓰는 세션이거나 쓸 차례 · 다른 설정도 바뀜) false → 다시 올린다
async function rebakeInPlace(key) {
  const d = ditSessions[key],
    loras = activeLoras();
  if (!d.loraBake || (loras.length && !bakesLora(key)) || ditNeedsReload(d) || (key === "custom" && d.customVersion !== customFilesVersion())) return false;
  loadState.loading = true;
  emit("anima:load-busy", { busy: true });
  try {
    await bakeLoras(d.loraBake, loras, (f) => emit("anima:load-progress", { name: "LoRA", index: 0, count: 1, fraction: f, downloaded: 0, stage: "" }));
    d.loras = loras;
    emit("anima:lora-applied", { text: lora.lastReport });
    emit("anima:load-status", { text: $t("loader.modelReady", { label: MODELS[key].label }) });
    return true;
  } catch (e) {
    bakeFailed(e);
    return false;
  } finally {
    loadState.ditGen++;
    loadState.loading = false;
    emit("anima:load-busy", { busy: false });
  }
}
// 바뀐 LoRA 강도를 올라온 세션에 반영한다(generate.js · prepare.js가 장을 시작할 때 부른다 — 슬라이더만 움직이면 [LoRA 반영] 없이 바뀐다).
// 가중치에 합쳤으면 다시 합치고, 슬롯에 하나면 적어 두기만 한다(그래프 입력으로 간다 — lora.js loraGraphScale). 슬롯에 여러 개면 [LoRA 반영]을 눌러야 한다.
// 목록에 더하거나 뺀 것은 반영하지 않는다 — 그것도 [LoRA 반영]이 한다
async function syncLoraStrength() {
  const d = sess.dit,
    baker = d?.loraBake;
  if (!d?.loras.length || (!baker && d.loras.length > 1)) return;
  const loras = withCurrentWeights(d.loras);
  if (!baker) return void (d.loras = loras);
  if (baker.isCurrent(loras)) return;
  const t0 = performance.now();
  loadState.ditGen++;
  try {
    await baker.apply(loras, { onProgress: (f) => emit("anima:gen-status", { text: loraMergeNote(f), fraction: 0 }) });
    d.loras = loras;
  } catch (e) {
    // 반쯤 바뀐 가중치로는 그리지 않는다. [LoRA 반영]을 누르면 슬롯 방식으로 다시 올린다
    bakeFailed(e);
    emit("anima:lora-dirty");
    throw e;
  }
  log($t("loader.loraStrengthApplied", { sec: ((performance.now() - t0) / 1000).toFixed(1) }), "dim");
}

// 선택된 모델의 DiT에 현재 LoRA 목록을 반영한다: 가중치만 바꿀 수 있으면 그렇게 하고, 아니면 내렸다 다시 올린다.
// 반환: "ok" | "busy"(생성 중) | "not-loaded"(선택 모델이 상주하지 않음 — 다음 로드 때 반영) | "failed"
async function reloadDit() {
  // 실행 중인 job이 쓰는 세션을 release()하면 run()이 깨지고 남은 큐도 sess.dit=null로 전부 실패한다
  if (queueBusy()) {
    log(BUSY_MSG, "err");
    return "busy";
  }
  wantPrep(null);
  await loadState.warmup; // 워밍업이 쓰는 세션을 release하지 않도록
  await llliteGpuIdle();
  if (queueBusy()) {
    log(BUSY_MSG, "err");
    return "busy";
  }
  const key = screen().modelKey;
  if (!ditSessions[key]) return "not-loaded"; // 미로드 상태면 다음 로드 때 자동 반영
  if (await rebakeInPlace(key)) return "ok";
  await releaseDit(key);
  await loadAll(); // 실패는 loadAll이 로그로 남기고 삼킨다 → 세션 유무로 판정
  return ditSessions[key] ? "ok" : "failed";
}

export { ensurePixelHead, ensureSpectrumHead, loadAll, loadSnaprefRefSession, reloadDit, syncLoraStrength };

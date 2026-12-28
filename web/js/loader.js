// 모델 다운로드·OPFS 캐시·세션 생성·단일 상주 로드
import { $t, workerUrl } from "./i18n.js";
import { $, log } from "./dom.js";
import { MODELS, PATHS } from "./config.js";
import { loadTokenizer } from "./tokenizer.js";
import { HAS_WEBNN, disposeRun, disposeTensor, f16ToF32, loadOrtWebnn, makeF16Tensor, ort } from "./ort.js";
import { CTX_DIM, CTX_LEN, LAT_C } from "./constants.js";
import { buildLoraBinAsync, lora } from "./lora.js";
import { BUSY_MSG, queueBusy } from "./queue-state.js";
import { PRECISION_LABEL, settings } from "./settings.js";
import { PIXEL_FEAT, SPECTRUM_FEAT, addPixelTap, addSpectrumTap } from "./onnx-tap.js";
import { idleSnaprefFeed, snaprefBins, snaprefTargetKind, snaprefWanted } from "./snapref-state.js";
import { LLLITE_DIM, addLllite, binName } from "./onnx-lllite.js";
import { idleLllite, llliteGpuIdle, llliteMissing, llliteRequest, llliteWanted, tokensOf } from "./lllite-state.js";
import { nextPaint } from "./snapref-prep.js";
import { webnnIsDirectml } from "./webnn-provider.js";

// 로드 진행 중 여부 — 큐가 끝날 때 btnLoad를 다시 켜도 되는지 판단에 쓴다 (queue.js)
// warmup: 로드 직후 백그라운드 셰이더 워밍업의 Promise. 세션을 쓰거나 내리기 전에 기다린다.
// ditGen: DiT를 새로 올릴 때마다 1씩 는다(저VRAM 모드의 다시 만들기는 세지 않는다 — 같은 가중치).
//   SnapRef가 받아 둔 참조 K/V가 지금 가중치(모델·LoRA)로 만든 것인지 가리는 데 쓴다 (snapref.js).
const loadState = { loading: false, warmup: null, ditGen: 0 };
// 화면이 진행 상황을 따로 그릴 수 있게 알린다 (page-ui.js). 듣는 쪽이 없으면 아무 일도 없다.
const emit = (type, detail) => document.dispatchEvent(new CustomEvent(type, { detail }));

// 사용자설정: 직접 선택한 DiT 파일들 (파일명 → File). loadSession이 URL 대신 사용.
const customFiles = new Map();
// ───────── 모델 로드 ─────────
let sess = {},
  tok = {};

const SHARD_PARALLEL = 3; // 샤드 동시 다운로드 수

// 이번 로드의 캐시 통계 (로드 끝에 요약 로그 — 캐시가 비워졌는지 사용자가 알 수 있게)
const cacheStats = { hit: 0, miss: 0, downloaded: 0 };

async function fetchWithProgress(url, onProgress, opts, onData = () => {}) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`${url} → HTTP ${res.status}`);
  const total = +res.headers.get("Content-Length") || 0;
  const reader = res.body.getReader();
  // 길이를 알면 버퍼 하나를 미리 잡고 그 자리에 쓴다 — 청크를 모았다가 합치면 샤드(~400MB)마다 메모리가 2배로 든다.
  // 압축 전송 등으로 길이가 어긋나면 청크 모으기로 전환.
  let buf = total ? new Uint8Array(total) : null,
    chunks = buf ? null : [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    onData();
    if (buf && got + value.length <= buf.length) buf.set(value, got);
    else {
      if (buf) {
        chunks = [buf.subarray(0, got)];
        buf = null;
      }
      chunks.push(value);
    }
    got += value.length;
    cacheStats.downloaded += value.length; // 받는 도중에도 누적 (진행 표시가 읽는다). 끝났을 때의 합은 종전과 같다
    if (total) onProgress(Math.min(1, got / total));
  }
  if (buf) return got === buf.length ? buf : buf.slice(0, got);
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

// 압축본(<파일>.pack.bin, export/pack_weights.py)이 있는 가중치인가 — 구성의 PATHS.packed가 그래프 경로를 나열한다(없으면 전부 원본으로 받는다).
const PACK_SUFFIX = ".pack.bin";
const isPacked = (url) => !!PATHS.packed?.some((p) => url.startsWith(p + "."));

// 압축본을 받아 원본 바이트로 푼다(workers/unpack-worker.js). expected = 원본 크기(모르면 -1), 다르면 오류.
// src = 받을 주소(기본: 사이트의 것) · stall > 0이면 그 시간(ms) 동안 아무것도 오지 않을 때 그만둔다
function fetchPacked(url, expected, onProgress, src = url, stall = 0) {
  return new Promise((resolve, reject) => {
    let timer = 0;
    const alive = () => {
      clearTimeout(timer);
      if (stall) timer = setTimeout(() => end(reject, new Error(STALL_MSG)), stall);
    };
    const wk = new Worker(workerUrl("unpack-worker.js"), { type: "module" });
    const end = (fn, v) => {
      clearTimeout(timer);
      wk.terminate();
      fn(v);
    };
    let got = 0;
    wk.onmessage = ({ data }) => {
      alive();
      if (data.buf) return end(resolve, new Uint8Array(data.buf));
      if (data.error) return end(reject, new Error(data.error));
      got += data.bytes;
      cacheStats.downloaded += data.bytes; // 실제로 받은 양(압축된 크기)
      if (data.total) onProgress(Math.min(1, got / data.total));
    };
    wk.onerror = (e) => end(reject, new Error(e.message || $t("loader.unpackWorkerError")));
    alive();
    wk.postMessage({ url: new URL(src + PACK_SUFFIX, document.baseURI).href, expected });
  });
}

// 큰 가중치를 두는 다른 곳(PATHS.mirror — Hugging Face 저장소의 resolve 주소). 적어 두면 가중치는 거기서만 받고 이 사이트에는 묻지 않는다.
// 그래프 · manifest는 사이트 것이고 캐시 이름도 사이트 경로로 만들므로, 전에 이 사이트에서 받아 둔 캐시도 그대로 쓴다.
const STALL_MSG = $t("loader.responseStalled");
const MIRROR_STALL_MS = 15000;
const MIRROR_TRIES = 3;
const mirrorStems = [PATHS.te, PATHS.adapter, PATHS.vae, ...Object.values(MODELS).map((m) => m.dit)].filter(Boolean).map((p) => p.replace(/\.onnx$/, ""));
const isMirrored = (url) => !!PATHS.mirror && /\.(bin|data)$/.test(url) && mirrorStems.some((s) => url.startsWith(s + ".") || url.startsWith(s + "_"));

// 한 번 확인한 크기는 기억해 두고 다시 묻지 않는다 — 다른 곳에 묻는 데는 파일마다 1초쯤 걸리고, 주소에 커밋이 박혀 있어 파일이 바뀌지 않는다.
const SIZES_KEY = "anima.mirrorSizes"; // { mirror, sizes: { 경로: 바이트 } } — 주소가 바뀌면 버린다
let mirrorSizes = {};
try {
  const saved = JSON.parse(localStorage.getItem(SIZES_KEY));
  if (saved?.mirror === PATHS.mirror) mirrorSizes = saved.sizes ?? {};
} catch {
  /* 저장소를 못 쓰면 이 페이지에서만 기억한다 */
}
// 파일 크기(바이트). 0 = 없음, -1 = 알 수 없음(오프라인 등)
async function remoteSize(url) {
  const mirrored = isMirrored(url);
  if (mirrored && mirrorSizes[url]) return mirrorSizes[url];
  const res = await fetch(mirrored ? PATHS.mirror + url : url, { method: "HEAD", signal: mirrored ? AbortSignal.timeout(MIRROR_STALL_MS) : undefined }).catch(() => null);
  if (!res?.ok) return res?.status === 404 ? 0 : -1;
  const size = +res.headers.get("Content-Length") || -1;
  if (mirrored && size > 0) {
    mirrorSizes[url] = size;
    try {
      localStorage.setItem(SIZES_KEY, JSON.stringify({ mirror: PATHS.mirror, sizes: mirrorSizes }));
    } catch {
      /* 위와 같음 */
    }
  }
  return size;
}
// 파일이 있는가. 다른 곳에 물어 답을 못 들었으면 있다고 본다 — 캐시에 있으면 그대로 쓰고, 없으면 받을 때 까닭을 알린다.
async function remoteHas(url) {
  if (isMirrored(url)) return (await remoteSize(url)) !== 0;
  const res = await fetch(url, { method: "HEAD" }).catch(() => null);
  return !!res?.ok;
}

async function fetchMirror(url, packed, expected, onProgress) {
  const src = PATHS.mirror + url;
  if (packed) return fetchPacked(url, expected, onProgress, src, MIRROR_STALL_MS);
  const ac = new AbortController();
  let timer = 0;
  const alive = () => {
    clearTimeout(timer);
    timer = setTimeout(() => ac.abort(new Error(STALL_MSG)), MIRROR_STALL_MS);
  };
  alive();
  try {
    // no-store: 서명이 붙은 일회용 주소로 넘겨져 HTTP 캐시에 남아도 다시 쓰이지 않는다(디스크만 두 배로 든다)
    const buf = await fetchWithProgress(src, onProgress, { signal: ac.signal, cache: "no-store" }, alive);
    if (expected > 0 && buf.length !== expected) throw new Error($t("loader.mirrorSizeMismatch", { n: buf.length, expected }));
    return buf;
  } finally {
    clearTimeout(timer);
  }
}
// 끊기거나 멈추면 다시 받는다. 압축본이 있어도 마지막에는 원본을 받아 본다.
async function downloadMirror(url, expected, onProgress) {
  const host = new URL(PATHS.mirror).host;
  for (let n = 1; ; n++) {
    const packed = isPacked(url) && n < MIRROR_TRIES;
    try {
      return await fetchMirror(url, packed, expected, onProgress);
    } catch (e) {
      const why = e.message.replace(/^\S+ → /, ""); // 앞에 붙은 긴 주소는 뺀다
      if (n === MIRROR_TRIES || (!packed && why === "HTTP 404"))
        throw new Error($t("loader.mirrorDownloadFailed", { host, baseName: baseName(url), why }));
      log($t("loader.mirrorRetry", { host, v: n + 1, mirrorTries: MIRROR_TRIES, baseName: baseName(url), why }), "dim");
      onProgress(0);
      await new Promise((r) => setTimeout(r, 1000 * n));
    }
  }
}

// 가중치 하나를 내려받는다. 압축본을 못 쓰면(없음 · 손상 · 크기 불일치) 원본을 받는다.
async function download(url, expected, onProgress) {
  if (isMirrored(url)) return downloadMirror(url, expected, onProgress);
  if (isPacked(url)) {
    try {
      return await fetchPacked(url, expected, onProgress);
    } catch (e) {
      log($t("loader.packedFallback", { baseName: baseName(url), error: e.message }), "dim");
    }
  }
  return fetchWithProgress(url, onProgress);
}

// ───────── OPFS 캐시 ─────────
// 가중치를 디스크(Origin Private File System)에 저장 → 재방문 시 다운로드 0.
// 검증: 받을 곳의 Content-Length와 캐시 파일 크기 대조 (불일치 시 재다운로드).
let opfsDir = null;
async function getOpfs() {
  if (opfsDir !== null) return opfsDir;
  try {
    const root = await navigator.storage.getDirectory();
    opfsDir = await root.getDirectoryHandle("anima-cache", {
      create: true,
    });
  } catch {
    opfsDir = false;
  } // 미지원/거부 → 캐시 없이 동작
  return opfsDir;
}
const cacheName = (url) => url.replace(/[^a-zA-Z0-9._-]/g, "_");

// hits: 캐시 히트를 어떻게 남길지 — false: 파일마다 한 줄 · true: 남기지 않음(저VRAM 모드가 장마다 다시 읽을 때)
//   · cacheTally(): 모아 두었다가 logTally로 한 줄(샤드가 여럿인 세션 — 파일마다 남기면 로그가 같은 줄로 찬다). 내려받은 파일은 그대로 한 줄씩 남긴다.
const cacheTally = () => ({ n: 0, bytes: 0 });
const fmtSize = (b) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)}GB` : `${(b / 2 ** 20).toFixed(0)}MB`);
function logTally(name, t) {
  if (t.n) log($t("loader.cacheTally", { name, n: t.n, fmtSize: fmtSize(t.bytes) }), "dim");
  t.n = t.bytes = 0;
}
async function cachedFetch(url, onProgress, hits = false) {
  const dir = await getOpfs();
  if (!dir) return download(url, -1, onProgress);

  const name = cacheName(url);
  const expected = (await remoteSize(url)) || -1; // 알 수 없으면(오프라인 등) 캐시가 있을 때 그걸 신뢰

  try {
    const fh = await dir.getFileHandle(name);
    const file = await fh.getFile();
    if (file.size > 0 && (expected < 0 || file.size === expected)) {
      const buf = new Uint8Array(await file.arrayBuffer());
      onProgress(1);
      cacheStats.hit++;
      if (typeof hits === "object") {
        hits.n++;
        hits.bytes += file.size;
      } else if (!hits) log($t("loader.cacheHit", { mb: (file.size / 2 ** 20).toFixed(0) }), "ok");
      return buf;
    }
  } catch {
    /* 캐시 없음 */
  }

  cacheStats.miss++;
  if (typeof hits === "object") log($t("loader.downloading", { baseName: baseName(url) }), "dim");
  const buf = await download(url, expected, onProgress); // 캐시에는 늘 푼 바이트가 원본 이름으로 들어간다
  // createWritable()은 임시 파일에 쓰고 close() 때 한 번에 바꿔치기한다(OPFS 명세) → 중간에 끊겨도
  // 반쯤 쓴 캐시 파일은 남지 않는다. 실패하면 abort로 임시 파일을 버린다.
  let w = null;
  try {
    const fh = await dir.getFileHandle(name, { create: true });
    w = await fh.createWritable();
    await w.write(buf);
    await w.close();
  } catch (e) {
    try {
      await w?.abort();
    } catch {
      /* 이미 닫힘 */
    }
    log($t("loader.cacheSaveFailed", { error: e.message }), "dim");
  }
  return buf;
}

// 캐시를 브라우저의 '영구 보관'으로 요청한다. 기본(best-effort) 저장소는 브라우저가 공간이 부족하면
// 통째로 지울 수 있다(실측: 세션 중 3.5GB가 사라져 재다운로드 45s). Chrome은 묻지 않고 사이트 사용 이력 등으로 판단.
let persistChecked = false;
async function ensurePersistentCache() {
  if (persistChecked || !navigator.storage?.persist) return;
  persistChecked = true;
  try {
    let ok = await navigator.storage.persisted();
    if (!ok) ok = await navigator.storage.persist();
    const est = await navigator.storage.estimate();
    log(
      $t("loader.cacheStorage", { x: ok ? $t("loader.storagePersistent") : $t("loader.storageTemporary"), gb: (est.usage / 2 ** 30).toFixed(1), gb2: (est.quota / 2 ** 30).toFixed(1) }),
      "dim",
    );
  } catch {
    /* 미지원 — 조용히 진행 */
  }
}

// 지금 배포(config.js)가 참조하지 않는 옛 캐시 파일을 지운다 (파일명 교체 배포 정책 → 옛 가중치가 쌓임).
// 캐시 이름은 URL에서 만들어지므로, 알려진 그래프 경로의 '.onnx 앞부분'으로 시작하면 유지
// (샤드 .N.bin, .data, _f16/_head/_tail 변형, manifest 모두 같은 앞부분).
let pruned = false;
async function pruneOldCache() {
  const dir = await getOpfs();
  if (!dir || pruned) return;
  pruned = true;
  // PATHS 값은 경로 문자열이거나 경로 묶음(PATHS.snapref = { adapter, encoder })
  const stems = [...Object.values(PATHS).flatMap((v) => (v && typeof v === "object" ? Object.values(v) : [v])), ...Object.values(MODELS).flatMap((m) => [m.dit, m.ditLora])]
    .filter(Boolean)
    .map((p) => cacheName(p.replace(/\.onnx$/, "")));
  let n = 0,
    bytes = 0;
  for await (const [name, handle] of dir.entries()) {
    if (stems.some((s) => name.startsWith(s))) continue;
    try {
      if (handle.kind === "file") bytes += (await handle.getFile()).size;
      await dir.removeEntry(name, { recursive: true });
      n++;
    } catch {
      /* 다른 탭이 쓰는 중 등 — 다음 기회에 */
    }
  }
  if (n) log($t("loader.oldCacheRemoved", { n, mb: (bytes / 2 ** 20).toFixed(0) }), "dim");
}

async function clearCache() {
  const dir = await getOpfs();
  if (!dir) {
    log($t("loader.opfsUnsupported"), "dim");
    return;
  }
  let n = 0;
  for await (const key of dir.keys()) {
    await dir.removeEntry(key);
    n++;
  }
  log($t("loader.cacheCleared", { n }), "ok");
}

// 이 모델의 DiT 가중치가 전부 브라우저 캐시에 있는가 (= 내려받지 않고 올릴 수 있는가).
// 샤드 목록은 서버의 manifest(수백 바이트)로 알고, 샤드 자체는 OPFS에 있는지만 본다. 그래프(.onnx, 수 MB)는 세지 않는다 —
// 정밀도 모드에 따라 받는 그래프가 달라서('빠르게'는 _f16), 가중치만 있으면 '받은 모델'로 본다. 확인할 수 없으면 false.
async function isDitCached(key) {
  const url = key !== "custom" && MODELS[key]?.dit;
  const dir = url && (await getOpfs());
  if (!dir) return false;
  const has = async (u) => {
    try {
      return (await (await dir.getFileHandle(cacheName(u))).getFile()).size > 0;
    } catch {
      return false;
    }
  };
  try {
    const res = await fetch(url + ".manifest.json");
    if (!res.ok) return has(url + ".data");
    const base = url.slice(0, url.lastIndexOf("/") + 1);
    for (const s of (await res.json()).shards) if (!(await has(base + s))) return false;
    return true;
  } catch {
    return false;
  }
}


// 선택된 모델의 DiT를 내렸다 다시 올려 현재 LoRA 목록을 반영한다.
// 반환: "ok" | "busy"(생성 중) | "not-loaded"(선택 모델이 상주하지 않음 — 다음 로드 때 반영) | "failed"
async function reloadDit() {
  // 실행 중인 job이 쓰는 세션을 release()하면 run()이 깨지고 남은 큐도 sess.dit=null로 전부 실패한다
  if (queueBusy()) {
    log(BUSY_MSG, "err");
    return "busy";
  }
  await loadState.warmup; // 워밍업이 쓰는 세션을 release하지 않도록
  const key = $("modelSel").value;
  if (!ditSessions[key]) return "not-loaded"; // 미로드 상태면 다음 로드 때 자동 반영
  await releaseDit(key);
  await loadAll(); // 실패는 loadAll이 로그로 남기고 삼킨다 → 세션 유무로 판정
  return ditSessions[key] ? "ok" : "failed";
}

// DiT를 내릴 때는 공용 세션(TE·어댑터·VAE)도 함께 내린다(다음 loadAll이 OPFS 캐시에서 다시 올림).
// ORT WebGPU EP는 실행 중간 버퍼를 GPU 컨텍스트의 버킷 캐시에 남겨 두는데(생성 1회 후 ~3.6GB), 이 캐시는 세션 하나를
// release()해도 그대로이고 컨텍스트를 쓰는 세션이 전부 해제돼야 사라진다(ORT 1.26 WebGpuContextFactory::ReleaseContext).
// DiT만 갈아 끼우면 상주 VRAM이 8.6 → 9.7GB로 늘고 생성 정점이 16GB 상한에 닿아 VAE가 느려진다.
// 캐시 모드(storageBufferCacheMode)는 ORT JS가 EP를 붙인 뒤에 설정을 넣어 바꿀 수 없다.
async function releaseDit(key) {
  if (sess.dit === ditSessions[key]) sess.dit = null;
  try {
    await ditSessions[key].release();
  } catch (e) {
    console.warn($t("loader.releaseFailed"), e);
  }
  delete ditSessions[key];
  for (const k of Object.keys(sess)) {
    if (k === "dit" || !sess[k] || typeof sess[k].release !== "function") continue; // DiT는 ditSessions가 관리
    try {
      await sess[k].release();
    } catch (e) {
      console.warn($t("loader.releaseFailed"), e);
    }
    sess[k] = null;
  }
  sharedLoaded = false;
  await new Promise((r) => setTimeout(r, 300)); // GPU 버퍼 반납 정리 시간
}
// 파일명에서 디렉터리 제거 (manifest는 베이스명으로 샤드를 참조)
function baseName(p) {
  return p.split("/").pop();
}

async function readFileBytes(file) {
  return new Uint8Array(await file.arrayBuffer());
}

// 사용자설정 파일 선택을 바꾼다. 상주 중인 사용자 모델은 다음 로드 때 다시 올린다(customVersion).
let customVersion = 0;
function setCustomFiles(fileList) {
  customFiles.clear();
  for (const f of fileList) customFiles.set(f.name, f);
  customVersion++;
  return customStem();
}

// 변환 페이지(web/convert/) 결과처럼 '<stem>_q8a4fns.onnx' 묶음이면 그 stem (예: animav10_dit_turbo32)
function customStem() {
  const stems = [...new Set([...customFiles.keys()].map((n) => /^(.*)_q8a4fns(?:_k)?\.onnx$/.exec(n)?.[1]).filter(Boolean))];
  if (stems.length > 1) throw new Error($t("loader.oneModelOnly", { v: stems.join(", ") }));
  return stems[0] ?? null;
}

// DiT 그래프 하나(<…>.onnx)를 실제로 받을 파일 이름의 후보들, 앞의 것부터 찾는다.
//   fast = '빠르게'(블록 내부 fp16, fp16_zones.py): <…>_k_f16 → <…>_f16      아니면 '표준': <…>_k → <…>
// 이름 끝의 _k는 2026-12-01에 바뀐 그래프(NegPip 입력이 context_v — export/add_negpip.py, 패딩 압축 입력 없음)의 별칭이다.
// 서버가 .onnx를 1년 immutable로 캐시시켜 같은 이름으로 바꿔 올릴 수 없어서 붙였다(export/migrate_negpip.py). 새로 빌드한 모델은
// 별칭 없이 원래 이름이 곧 새 형태다. 원래 이름의 그래프가 옛 형태면(부호 입력 negpip_mask · 패딩 압축 입력) NegPip 없이 돈다(queue.js crossFeed).
// 가중치 샤드와 곁파일(.manifest.json 등)은 늘 원래 이름으로 찾는다.
const ditGraphNames = (u, fast) => (fast ? [u.replace(/\.onnx$/, "_k_f16.onnx"), u.replace(/\.onnx$/, "_f16.onnx")] : [u.replace(/\.onnx$/, "_k.onnx"), u]);

// 사용자설정에서 올릴 그래프. 묶음이 갖춰져 있으면 서버 모델과 같은 규칙(LoRA 장착 → 슬롯 그래프 _q8a4fnLs,
// '빠르게' → _f16, 그 외 → 원래 그래프 — 별칭은 ditGraphNames)으로 고르고, 아니면 선택한 .onnx 그대로. 샤드·manifest는 원본 그래프(base) 이름 기준.
// sr = 참조 이미지(SnapRef)용 그래프: "T" · "Td" 타깃용(<그래프>_srT · _srTd — '빠르게'면 _f16을 붙인 것) / "R" · "Rs" · "Rd" 레퍼런스 패스용(<그래프>_srR · _srRs · _srRd, 정밀도와 무관).
//   변환 페이지에서 '참조 이미지용 그래프도 만들기'를 켠 묶음에만 있다 — 없으면 null.
function customSource(slot, sr = null) {
  const stem = customStem();
  if (!stem) {
    if (sr) return null;
    const onnx = [...customFiles.keys()].find((n) => n.endsWith(".onnx"));
    if (!onnx) throw new Error($t("loader.noOnnxFile"));
    return { graph: onnx, base: onnx, precision: "standard" };
  }
  // 그래프 이름의 별칭(ditGraphNames): 새 형태(…_k)를 먼저, 없으면 원래 이름
  const pick = (b, fast) => ditGraphNames(b, fast).find((g) => customFiles.has(g)) ?? null;
  const base = `${stem}${slot && pick(`${stem}_q8a4fnLs.onnx`, false) ? "_q8a4fnLs" : "_q8a4fns"}${sr ? "_sr" + sr : ""}.onnx`;
  const std = pick(base, false);
  if (sr && !std) return null;
  if (sr && sr[0] !== "T") return { graph: std, base, precision: "standard" };
  const fast = settings.precision === "fast" ? pick(base, true) : null;
  if (fast) return { graph: fast, base, precision: "fast" };
  return { graph: std ?? base, base, precision: "standard" };
}

// ── WebNN DiT (고급 옵션 'WebNN', 실험) ──
// 그래프(export/webnn/build_webnn.bat): 동적 그래프가 기본이다 — 세션을 만들 때 latent 크기를 freeDimensionOverrides로 고정하고,
// 다른 해상도 작업이 오면 resizeWebnnDit가 다시 만든다.
//   <dit>_wnnd.onnx  = fp16 가중치(샤드 <그래프>.manifest.json, 약 3.7GB)
//   <dit>_wnndr.onnx = int8 ConvRot 가중치(webnn_q8.py --rot 64, 자기 샤드 약 2.1GB) — 고급 옵션 'int8 가중치 (ConvRot)'
//   이름 뒤 n(또는 별칭 k) = NegPip 입력(context_v)이 있는 같은 그래프(샤드 공유). 없으면 NegPip 없는 그래프로 — 음수 가중치가 없으면 결과는 같다.
// 동적 그래프가 없는 모델(이전 빌드·이전 변환 묶음)은 정적 1024² fp16 그래프(<dit>_wnn1024{,n}.onnx)로 로드하고 1024×1024로만 생성한다.
// 이름이 <dit> 앞부분으로 시작해 pruneOldCache가 지우지 않는다.
// LoRA를 붙였으면 호출부가 슬롯 그래프 주소(<ditLora> = …_q8a4fnLs.onnx)를 주므로 여기서도 …_q8a4fnLs_<접미사>.onnx(슬롯 그래프, 샤드 공유)를 쓴다.
// 슬롯 레이아웃(lora_manifest)은 표준 슬롯 그래프와 같아 변환 워커·lora_scale 입력을 그대로 쓴다(export/add_lora_slots.py).
// 쓸 수 없으면(브라우저 미지원·그래프 없음·생성 실패·시간 초과) null → 호출부가 표준 경로로 로드한다.
// ORT Web 1.26은 브라우저가 그래프를 거부하면 create가 끝나지 않으므로 시간 제한을 둔다(ort.js loadOrtWebnn 주석).
const WEBNN_CREATE_TIMEOUT_MS = 180000;

const loraBar = (f) => {
  $("loadBar").style.width = f * 100 + "%";
  $("loadStat").textContent = $t("loader.loraMergeProgress", { v: (f * 100) | 0 });
};
// LoRA 슬롯 그래프의 외부 데이터(lora.bin): 장착된 LoRA를 manifest 레이아웃으로 변환한다(Worker). 없으면 0으로 채움(다운로드 0).
// 표준(WebGPU)·WebNN 슬롯 그래프가 같은 레이아웃을 쓴다.
// onFrac: 병합 진행을 어디에 보일지. 안 주면 상단 바(모델 로드 중의 종전 표시).
async function buildLoraExternal(lman, onFrac = loraBar) {
  const total = lman.entries.reduce((m, e) => Math.max(m, e.B.offset + lman.rank * e.N * 4), 0);
  let bytes;
  const active = lora.items.filter((i) => i.src);
  if (active.length) {
    log($t("loader.loraMergeWorker", { n: active.length }), "dim");
    const c = await buildLoraBinAsync(lman, active, onFrac);
    bytes = c.bytes;
    lora.lastReport =
      $t("loader.loraReportApplied", { n: active.length, applied: c.report.applied, total: c.report.total, x: c.report.notes ? ` (${c.report.notes})` : "" });
    log(lora.lastReport, c.report.applied ? "ok" : "err");
  } else {
    bytes = new Uint8Array(total); // 제로 = LoRA 없음 (다운로드 0)
    return { path: lman.bin, data: bytes, get: async () => new Uint8Array(total) };
  }
  return { path: lman.bin, data: bytes };
}

// WebNN 로더가 파일을 얻는 곳. 서버 모델은 주소(URL)로 받아 OPFS에 캐시하고, 사용자 설정 모델은 고른 폴더의 파일을 이름으로 바로 읽는다
// (변환 페이지가 'WebNN용 파일도 만들기'로 같은 폴더에 써 둔 것 — 파일 이름 규칙은 서버 모델과 같다).
const serverIO = {
  where: $t("loader.onServer"),
  has: remoteHas,
  json: async (u) => {
    const r = await fetch(u).catch(() => null);
    return r && r.ok ? await r.json() : null;
  },
  bytes: (u, onProgress = () => {}, hits = false) => cachedFetch(u, onProgress, hits),
};
const customIO = {
  where: $t("loader.inChosenFolder"),
  has: async (n) => customFiles.has(baseName(n)),
  json: async (n) => (customFiles.has(baseName(n)) ? JSON.parse(new TextDecoder().decode(await readFileBytes(customFiles.get(baseName(n))))) : null),
  bytes: async (n, onProgress = () => {}) => {
    const b = await readFileBytes(customFiles.get(baseName(n)));
    onProgress(1);
    return b;
  },
};

// Spectrum 머리 세션. DiT·VAE와 또 다른 ORT 인스턴스("head")에 올린다. releaseDit가 sess의 다른 세션과 함께 내린다.
//   sess.ditHead  : 특징(fp32, CPU에서 예측해 올림), timesteps → v_pred
//   sess.ditHeadK : feat0..K-1(fp16, 본체가 낸 GPU 텐서 그대로), coef[K], timesteps → v_pred — 가중합까지 GPU에서(<머리>k.onnx).
//                   본체와 같은 MLContext(ctx)여야 텐서를 넘길 수 있다. 없거나 못 올리면 ditHead(CPU 경로)만 쓴다.
// 돌려주는 값: false(Spectrum 불가) | { gpu: 가중합 머리를 쓸 수 있는지 }
async function loadSpectrumHead(headUrl, ctx, io = serverIO, dims = null) {
  // dims: 동적 머리면 특징 차원 {feat_h, feat_w}(= latent의 절반)를 고정한다
  const create = async (ortW, graph, data, ep) => {
    let timer;
    return await Promise.race([
      ortW.InferenceSession.create(graph, { executionProviders: [ep], externalData: [{ path: baseName(headUrl) + ".data", data }], ...(dims ? { freeDimensionOverrides: dims } : {}) }),
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error($t("loader.sessionTimeout"))), WEBNN_VAE_CREATE_TIMEOUT_MS);
      }),
    ]).finally(() => clearTimeout(timer));
  };
  const ep = { name: "webnn", deviceType: "gpu", powerPreference: "high-performance" };
  try {
    const hits = cacheTally(),
      read = (u) => io.bytes(u, undefined, hits);
    const [graph, data] = await Promise.all([read(headUrl), read(headUrl + ".data")]);
    const ortW = await loadOrtWebnn("head");
    sess.ditHead = await create(ortW, graph, data, ep);
    sess.ditHeadK = null;
    const kUrl = headUrl.replace(/\.onnx$/, "k.onnx");
    if (ctx && (await io.has(kUrl))) {
      try {
        const hk = await create(ortW, await read(kUrl), data, { ...ep, context: ctx });
        hk.slots = hk.inputNames.filter((n) => /^feat\d+$/.test(n)).length;
        hk.wrap = (t) => ortW.Tensor.fromMLTensor(t.mlTensor, { dataType: t.type, dims: t.dims }); // 본체 인스턴스의 GPU 텐서를 이 인스턴스의 입력으로
        sess.ditHeadK = hk;
      } catch (e) {
        console.error(e);
        log($t("loader.spectrumSumHeadFailed", { error: e.message }), "dim");
      }
    }
    logTally($t("loader.spectrumHead"), hits);
    return { gpu: !!sess.ditHeadK };
  } catch (e) {
    console.error(e);
    log($t("loader.spectrumHeadFailed", { error: e.message }), "err");
    sess.ditHead = sess.ditHeadK = null;
    return false;
  }
}

// 불러올 때 세션을 만들 latent 크기 = 화면에서 고른 크기. 1024²로 고정해 두면 다른 크기를 쓸 때 첫 장에서 세션을 한 번 더 만든다(약 10초).
// 생성할 수 없는 값(queue.js enqueueGenerate의 규칙)이거나 프리셋보다 큰 크기면 1024² — 큰 크기에서 실패해 불러오기까지 막히지 않게(그 크기는 장을 시작할 때 만든다).
const WEBNN_LOAD_MAX_PX = 1280 * 1280;
function webnnLoadLat() {
  const w = +$("width").value,
    h = +$("height").value;
  const ok = w % 16 === 0 && h % 16 === 0 && Math.min(w, h) >= 384 && Math.max(w, h) <= 2048 && w * h <= WEBNN_LOAD_MAX_PX;
  return ok ? { h: h / 8, w: w / 8 } : { h: 128, w: 128 };
}

async function loadWebnnDit(name, url, onProgress, io = serverIO) {
  const fallback = (why) => {
    log($t("loader.webnnUnavailable", { why, standard: PRECISION_LABEL.standard }), "err");
    return null;
  };
  if (!HAS_WEBNN) return fallback($t("loader.webnnMissingInBrowser"));
  const isSlot = url.includes("_q8a4fnLs"); // LoRA 장착 → 슬롯 그래프
  // 그래프 고르기: 동적(int8을 골랐으면 _wnndr 먼저, 그다음 _wnnd) → 정적(_wnn1024). 각각 NegPip판이 있으면 그것을 —
  // 이름 뒤 k(새 형태의 별칭, ditGraphNames 설명) → n(새로 빌드한 것이면 새 형태, 예전 것이면 옛 형태) → NegPip 입력이 없는 그래프.
  // 서버가 .onnx를 immutable로 캐시시키므로 바뀐 그래프는 새 이름이다.
  const g = (sfx) => url.replace(/\.onnx$/, sfx + ".onnx");
  const pick = async (sfx) => {
    for (const s of [sfx + "k", sfx + "n", sfx]) if (await io.has(g(s))) return g(s);
    return null;
  };
  const wantInt8 = settings.webnnWeights === "int8";
  let gUrl = wantInt8 ? await pick("_wnndr") : null,
    weights = "int8",
    isDyn = true;
  if (!gUrl) {
    if (wantInt8) log($t("loader.webnnNoInt8Graph", { name, where: io.where }), "dim");
    weights = "fp16";
    gUrl = await pick("_wnnd");
  }
  if (!gUrl) {
    isDyn = false; // 동적 그래프가 없는 이전 빌드 — 정적 1024²
    gUrl = await pick("_wnn1024");
  }
  if (!gUrl) return fallback(isSlot ? $t("loader.webnnNoLoraGraph", { where: io.where }) : $t("loader.webnnNoGraph", { where: io.where }));
  const mani = await io.json(gUrl + ".manifest.json");
  if (!mani) return fallback($t("loader.webnnNoManifest"));
  const lman = isSlot ? await io.json(gUrl + ".lora_manifest.json") : null;
  if (isSlot && !lman) return fallback($t("loader.webnnNoLoraManifest"));
  // Spectrum(spectrum.js): 본체 = 같은 그래프 + 특징 출력(<그래프>_sp.onnx, 샤드·manifest 공유), 머리 = 특징·timesteps → v_pred
  // (<비슬롯 그래프>_head.onnx + .data, LoRA와 무관 — 동적은 fp16·int8이 fp16 머리 <dit>_wnnd_head.onnx 하나를 같이 쓴다).
  // 둘 다 있으면 본체를 _sp로 올린다 — 특징 출력을 안 읽으면 결과·시간은 같다.
  const spUrl = gUrl.replace(/\.onnx$/, "_sp.onnx"),
    headUrl = url.replace("_q8a4fnLs", "_q8a4fns").replace(/\.onnx$/, isDyn ? "_wnnd_head.onnx" : "_wnn1024_head.onnx");
  const useSp = (await io.has(spUrl)) && (await io.has(headUrl)) && (await io.has(headUrl + ".data"));
  try {
    log($t("loader.webnnReadingGraph", { name }), "dim");
    const hits = cacheTally();
    const graph = await io.bytes(useSp ? spUrl : gUrl, (f) => onProgress(f * 0.05), hits);
    const dir = gUrl.slice(0, gUrl.lastIndexOf("/") + 1);
    const n = mani.shards.length,
      ext = new Array(n),
      frac = new Array(n).fill(0);
    let next = 0;
    const worker = async () => {
      for (let i; (i = next++) < n; ) {
        ext[i] = {
          path: mani.shards[i],
          data: await io.bytes(dir + mani.shards[i], (f) => {
            frac[i] = f;
            onProgress(0.05 + (frac.reduce((a, b) => a + b, 0) / n) * 0.85);
          }, hits),
        };
      }
    };
    await Promise.all(Array.from({ length: Math.min(SHARD_PARALLEL, n) }, worker));
    logTally(name, hits);
    const loraExt = lman ? await buildLoraExternal(lman, (f) => onProgress(0.9, $t("loader.loraMergingProgress", { v: (f * 100) | 0 }))) : null;
    if (loraExt) ext.push(loraExt);
    // 구도 제어는 형상이 고정되는 동적 그래프에만 끼운다(정적 그래프는 이전 빌드). 특징 출력을 붙인 그래프에도 같은 가중치를 쓴다
    const lllite = isDyn ? await withLllite(name, graph, (f) => onProgress(0.9, $t("loader.readingLllite", { v: (f * 100) | 0 }))) : { ext: [], mods: [] };
    ext.push(...lllite.ext);
    const ortW = await loadOrtWebnn();
    const lat0 = webnnLoadLat(); // 읽는 동안 화면에서 바꾼 크기까지 반영되게 만들기 직전에 읽는다
    log($t("loader.webnnCompiling", { name }), "dim");
    onProgress(0.9, $t("loader.compiling"));
    await nextPaint(); // 바로 뒤에 메인 스레드가 몇 초 막힌다 — 문구가 먼저 그려지게
    // Spectrum용 본체는 MLContext를 직접 만들어 넘기고 특징(fp16)을 GPU 텐서로 내게 한다 — 같은 컨텍스트의 가중합 머리에 그대로 넣기 위해.
    // (안 읽는 출력은 비용이 없다. 컨텍스트를 못 만들면 특징을 CPU로 읽는 경로만 쓴다.)
    const ep = { name: "webnn", deviceType: "gpu", powerPreference: "high-performance" };
    const ctx = useSp ? await navigator.ml.createContext({ deviceType: ep.deviceType, powerPreference: ep.powerPreference }).catch(() => null) : null;
    let timer;
    const create = (g) =>
      ortW.InferenceSession.create(lllite.mods.length ? addLllite(g, lllite.mods).graph : g, {
        executionProviders: [ctx ? { ...ep, context: ctx } : ep],
        externalData: ext.map(({ path, data }) => ({ path, data })),
        ...(ctx ? { preferredOutputLocation: { spectrum_feat16: "ml-tensor" } } : {}),
        ...(isDyn ? { freeDimensionOverrides: { lat_h: lat0.h, lat_w: lat0.w, ...(lllite.mods.length ? { [LLLITE_DIM]: tokensOf(lat0.h, lat0.w) } : {}) } } : {}),
      });
    // 픽셀 헤드(옵션): 동적 그래프에만 특징 출력을 붙인다(정적 그래프는 latent 크기를 세션을 만든 뒤에야 안다 — 이전 빌드, VAE로 디코드).
    // 붙인 그래프를 브라우저가 거부하면 원래 그래프로 한 번 더 만든다 — WebNN 자체는 살리고 그 모델만 VAE로 디코드.
    const tapped = isDyn ? withPixelTap(name, graph, [lat0.h / 2, lat0.w / 2]) : graph;
    const s = await Promise.race([
      create(tapped).catch((e) => {
        if (tapped === graph) throw e;
        console.warn(e);
        log($t("loader.webnnPixelTapRejected", { name, error: e.message }), "err");
        return create(graph);
      }),
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error($t("loader.sessionTimeoutRejected"))), WEBNN_CREATE_TIMEOUT_MS);
      }),
    ]).finally(() => clearTimeout(timer));
    const shape = s.inputMetadata?.find((m) => m.name === "latent")?.shape;
    s.staticLat = isDyn ? lat0 : { h: Number(shape?.[3] ?? 128), w: Number(shape?.[4] ?? 128) }; // 세션이 받는 latent 크기
    // 다시 만들 때 필요한 것만 기억한다. 가중치(ext)는 들고 있지 않고 해상도를 바꿀 때 OPFS 캐시에서 다시 읽는다 — 생성 중 RAM을 정적 그래프와 같게
    // gUrl = 고른 그래프의 주소(Spectrum 출력을 붙이기 전) — SnapRef용 그래프(<gUrl>_srT·_srR)를 찾는 데 쓴다(webnnSnaprefFiles)
    // loraExt: 병합한 LoRA 가중치 — 참조 이미지를 켠 동안만 붙잡아 둔다(wnnLoraExternal)
    if (isDyn) s.wnnDyn = { graph, gUrl, shards: mani.shards, dir, lman, ep, ctx, useSp, headUrl, io, loraExt: loraExt && !loraExt.get && snaprefWanted() ? loraExt : null };
    s.lllite = lllite.mods;
    s.loraManifest = lman;
    s.precision = "webnn";
    s.weights = weights; // "fp16" | "int8"(ConvRot) — 실제로 올린 가중치 (메타데이터·고급 옵션 표시)
    s.spectrum = useSp ? await loadSpectrumHead(headUrl, ctx, io, isDyn ? { feat_h: lat0.h / 2, feat_w: lat0.w / 2 } : null) : false; // 머리를 못 올리면 Spectrum만 못 쓴다
    onProgress(1);
    log(`${name} OK (WebNN · ${weights === "int8" ? "int8 ConvRot" : "fp16"} · ${isDyn ? $t("loader.anyResolutionNow") : ""}${s.staticLat.w * 8}×${s.staticLat.h * 8}${isDyn ? "" : $t("loader.onlySuffix")}${s.spectrum ? $t("loader.spectrumAvailable") : ""})`, "ok");
    return s;
  } catch (e) {
    console.error(e);
    return fallback(e.message);
  }
}

// WebGPU 세션을 만들고, 같은 입력으로 다시 만들 재료(recipe)를 붙여 둔다(저VRAM 모드 — 아래 lowVramBeforeVae).
// ext: [{ path, data, get }] — get()은 같은 바이트를 다시 읽는다(OPFS 캐시·고른 파일). get이 없는 것(병합한 LoRA)은
// 세션을 내렸다 올릴 일이 있을 때만 바이트를 붙잡아 둔다(RAM을 그만큼 쓴다): 저VRAM 모드가 켜져 있거나, 참조 이미지(SnapRef)를 켰을 때
// (참조를 준비하는 동안 생성용 세션을 내린다 — parkForSnapref). 못 붙잡으면 재료가 불완전해 내리지 않는다.
async function createSession(graph, opts, ext = []) {
  const s = await ort.InferenceSession.create(graph, ext.length ? { ...opts, externalData: ext.map(({ path, data }) => ({ path, data })) } : opts);
  const keep = settings.lowVram || snaprefWanted();
  s.recipe = { graph, opts, ext: ext.map(({ path, data, get }) => ({ path, get: get ?? (keep ? () => data : null) })) };
  return s;
}
const recipeComplete = (s) => !!(s && s.recipe && s.recipe.ext.every((e) => e.get));
// onProgress: (비율, 하는 일) — 파일을 읽는 동안 0~0.5, 그 뒤는 세션 만들기라 비율을 알 수 없다
async function recreateSession(r, onProgress = () => {}) {
  const ext = [];
  for (const e of r.ext) {
    ext.push({ path: e.path, data: await e.get(), get: e.get });
    onProgress((ext.length / r.ext.length) * 0.5);
  }
  await onProgress(0.5, $t("loader.preparingShaders"));
  const s = await ort.InferenceSession.create(r.graph, ext.length ? { ...r.opts, externalData: ext.map(({ path, data }) => ({ path, data })) } : r.opts);
  s.recipe = r;
  return s;
}

// Spectrum(표준 커널): DiT 그래프 바이트에 특징 출력 spectrum_feat를 붙인다(onnx-tap.js — 다른 출력의 값은 그대로).
// 설정과 무관하게 붙인다 — 읽어 오지 않으면 값도 시간도 그대로이고(큐가 v_pred만 받는다), 옵션을 나중에 켜도 모델을 다시 올릴 필요가 없다.
// 구조를 못 찾으면 받은 그래프 그대로다(그 모델은 Spectrum을 못 쓴다). WebNN은 서버의 <그래프>_sp.onnx를 쓴다(loadWebnnDit).
function withSpectrumTap(graph) {
  try {
    return addSpectrumTap(graph) ?? graph;
  } catch (e) {
    console.warn(e);
    return graph;
  }
}
// 표준 커널의 Spectrum 머리(final_layer: 특징 · timesteps → v_pred)를 처음 쓸 때 올린다 (queue.js가 Spectrum을 실제로 쓸 장에서 부른다).
// 머리는 WebNN용으로 배포한 <dit>_q8a4fns_wnnd_head.onnx + .data(fp16, 37MB)를 WebGPU 세션으로 그대로 쓴다 — 표준 본체(int8 가중치)가 낸 특징을
// 같은 σ로 통과시키면 본체의 v_pred와 0.5% 안쪽으로 같다(2026-12-01 실측, 양자화 수준). 그래서 표준용 머리를 따로 만들지 않는다.
// 특징은 CPU로 읽어 spectrum.js가 합산한다(sess.dit.spectrum.gpu = false). 세션은 createSession으로 만들어 저VRAM 모드의 내렸다 올리기에 같이 실린다.
// WebNN 세션은 로드 때 이미 머리가 올라와 있다(loadSpectrumHead). 돌려주는 값: 지금 세션에서 Spectrum을 쓸 수 있는가.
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
      const get = () => io.bytes(url + ".data");
      sess.ditHead = await createSession(await io.bytes(url), { executionProviders: ["webgpu"] }, [{ path: baseName(url) + ".data", data: await get(), get }]);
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

// 픽셀 헤드(고급 옵션 settings.pixelHead): DiT 그래프 바이트에 특징 출력 pixel_feat를 붙인다(onnx-tap.js — 다른 출력의 값은 그대로).
// 옵션이 꺼져 있으면 받은 그래프 그대로다. 구조를 못 찾으면 그대로 올리고, 그 모델은 VAE로 디코드한다.
// featHW: WebNN 그래프일 때 특징 크기 [latent 높이/2, 너비/2] — 특징이 3차원이라 그 크기로 펴는 노드가 더 붙는다(onnx-tap.js).
function withPixelTap(name, graph, featHW = null) {
  if (!settings.pixelHead) return graph;
  let out = null;
  try {
    out = addPixelTap(graph, { featHW });
  } catch (e) {
    console.warn(e);
  }
  if (!out) log($t("loader.pixelTapFailed", { name }), "err");
  return out ?? graph;
}

// LLLite(구도 제어 — lllite-state.js): 켠 칸의 모듈을 DiT 그래프에 끼우고 가중치를 외부 데이터로 준다(onnx-lllite.js). 켠 것이 없으면 받은 그대로.
// 표준 커널 · WebNN · 사용자 모델 모두 같은 방법이다. 구조를 못 찾거나 파일을 못 받으면 제어 없이 올린다.
// 돌려주는 값: { graph, ext: [{ path, data, get }], mods: 끼운 모듈들(세션의 .lllite) }
async function withLllite(name, graph, onProgress = () => {}) {
  const want = llliteWanted();
  const none = { graph, ext: [], mods: [] };
  if (!want.length) return none;
  try {
    const mods = [];
    for (const m of want) {
      const r = await fetch(`${PATHS.lllite}${m.model}.json`);
      if (!r.ok) throw new Error($t("loader.llliteJsonMissing", { model: m.model }));
      mods.push({ ...(await r.json()), ...m });
    }
    const r = addLllite(graph, mods);
    if (!r) throw new Error($t("loader.llliteNoFit"));
    const ext = [];
    for (const [i, m] of mods.entries()) {
      const get = async (onP = () => {}) => {
        const b = await cachedFetch(`${PATHS.lllite}${m.model}.mod.bin`, onP, true);
        return r.f16 ? b : new Uint8Array(f16ToF32(new Uint16Array(b.buffer, b.byteOffset, b.byteLength / 2)).buffer); // 블록 내부가 fp32인 그래프
      };
      ext.push({ path: binName(m.id), data: await get((f) => onProgress((i + f) / mods.length)), get: () => get() });
    }
    return { graph: r.graph, ext, mods };
  } catch (e) {
    console.error(e);
    log($t("loader.llliteFailed", { name, error: e.message }), "err");
    return none;
  }
}

async function loadSession(name, url, onProgress) {
  const opts = { executionProviders: ["webgpu"] };
  const ext = []; // 외부 가중치 [{ path, data, get }] — createSession이 opts.externalData로 넘긴다
  const hits = cacheTally();

  // 0) 사용자설정: 메모리 파일맵에서 직접 조립 (네트워크/OPFS 미사용). url = { custom: true, slot: LoRA 장착 여부, sr: 참조 이미지용 그래프(customSource) }
  if (url?.custom && name.startsWith("dit:")) {
    const refPass = url.sr === "R" || url.sr === "Rs"; // 레퍼런스 패스용 세션 (표준 커널에서 돈다 — WebNN은 createWebnnRefSession)
    // WebNN(실험): 변환 묶음에 WebNN용 파일이 있으면 그 세션을 쓴다. 없거나 안 되면 아래 표준 경로.
    // (참조 이미지는 원래 그래프로 올리고, 참조를 쓰는 장에서 세션을 타깃용 그래프로 고쳐 만든다 — resizeWebnnDit)
    if (settings.precision === "webnn" && !refPass) {
      const stem = customStem();
      const s = stem ? await loadWebnnDit(name, `${stem}${url.slot ? "_q8a4fnLs" : "_q8a4fns"}.onnx`, onProgress, customIO) : null;
      if (s) {
        s.customVersion = customVersion;
        return s;
      }
    }
    const files = customFiles;
    const src = customSource(url.slot, url.sr);
    if (!src) throw new Error($t("loader.noSnaprefGraphInFolder"));
    const onnxFile = src.graph;
    log($t("loader.loadingUserFile", { name, onnxFile }), "dim");
    // 레퍼런스 패스용에는 픽셀 헤드 출력을 붙이지 않는다(v_pred를 쓰지 않는다) — 서버 모델과 같다
    let graph = refPass ? await readFileBytes(files.get(onnxFile)) : withPixelTap(name, withSpectrumTap(await readFileBytes(files.get(onnxFile))));
    const maniName = src.base + ".manifest.json";
    if (files.has(maniName)) {
      const mani = JSON.parse(
        new TextDecoder().decode(
          await readFileBytes(files.get(maniName)),
        ),
      );
      for (const sName of mani.shards) {
        const fh =
          files.get(sName) || files.get(baseName(sName));
        if (!fh)
          throw new Error(
            $t("loader.shardMissing", { sName }),
          );
        ext.push({
          path: baseName(sName),
          data: await readFileBytes(fh),
          get: () => readFileBytes(fh),
        });
      }
    } else if (files.has(onnxFile + ".data")) {
      const fh = files.get(onnxFile + ".data");
      ext.push({ path: onnxFile + ".data", data: await readFileBytes(fh), get: () => readFileBytes(fh) });
    }
    // 사용자 모델의 LoRA manifest (선택)
    const lmanName = src.base + ".lora_manifest.json";
    let lman = files.has(lmanName)
      ? JSON.parse(
          new TextDecoder().decode(
            await readFileBytes(files.get(lmanName)),
          ),
        )
      : null;
    if (lman) {
      const total = lman.entries.reduce(
        (m, e) => Math.max(m, e.B.offset + lman.rank * e.N * 4),
        0,
      );
      const active = lora.items.filter((i) => i.src);
      let bytes;
      if (active.length) {
        log($t("loader.loraMergeWorker", { n: active.length }), "dim");
        const c = await buildLoraBinAsync(lman, active, (f) => onProgress(0.9, $t("loader.loraMergingProgress", { v: (f * 100) | 0 })));
        bytes = c.bytes;
        lora.lastReport = $t("loader.loraReport", { n: active.length, applied: c.report.applied, total: c.report.total });
        ext.push({ path: lman.bin, data: bytes });
      } else ext.push({ path: lman.bin, data: new Uint8Array(total), get: async () => new Uint8Array(total) });
    }
    // SnapRef 전용 LoRA 가중치: 그래프 옆의 .snapref_manifest.json이 파일 이름을 알려 주고, 파일은 서버의 어댑터 폴더에서 받는다(모델과 무관한 자산)
    if (url.sr) {
      const smName = src.base + ".snapref_manifest.json";
      if (!files.has(smName)) throw new Error($t("loader.snaprefSideFileMissing", { smName }));
      const sm = JSON.parse(new TextDecoder().decode(await readFileBytes(files.get(smName))));
      for (const bin of await snaprefBins(sm)) {
        ext.push({ path: bin.path, data: await cachedFetch(bin.url, (f) => onProgress(0.9 + f * 0.05, $t("loader.readingSnaprefAdapter")), hits), get: () => cachedFetch(bin.url, () => {}, true) });
      }
      logTally($t("loader.snaprefAdapterName", { name }), hits);
    }
    let lllite = [];
    if (!refPass) {
      const l = await withLllite(name, graph, (f) => onProgress(0.9 + f * 0.05, $t("loader.readingLlliteShort")));
      graph = l.graph;
      lllite = l.mods;
      ext.push(...l.ext);
    }
    log($t("loader.compilingName", { name }), "dim");
    onProgress(0.95, $t("loader.preparingShaders"));
    await nextPaint(); // 바로 뒤에 메인 스레드가 몇 초 막힌다 — 문구가 먼저 그려지게
    const s = await createSession(graph, opts, ext);
    s.lllite = lllite;
    s.loraManifest = lman;
    s.precision = src.precision;
    s.customVersion = customVersion;
    // Spectrum 머리는 WebNN fp16 파일을 함께 변환한 폴더에 있다(<stem>_q8a4fns_wnnd_head.onnx) — 없으면 Spectrum만 못 쓴다
    if (!refPass && customStem()) s.spHead = { io: customIO, url: `${customStem()}_q8a4fns_wnnd_head.onnx` };
    if (!refPass && settings.precision !== src.precision)
      log($t("loader.precisionGraphMissingInFiles", { v: PRECISION_LABEL[settings.precision], v2: PRECISION_LABEL[src.precision] }), "dim");
    onProgress(1);
    log(`${name} OK`, "ok");
    return s;
  }

  // WebNN(실험): 되면 그 세션을 쓰고, 안 되면 아래 표준 경로를 그대로 탄다
  // 참조 이미지(SnapRef)를 켰으면 호출부가 표준 타깃용 그래프 주소(…_srT.onnx)를 준다. WebNN은 원래 그래프로 올리고 참조를 쓰는 장에서
  // 세션을 고쳐 만든다(resizeWebnnDit) — WebNN으로 못 올리면 받은 주소 그대로 표준 경로를 탄다. 표준 레퍼런스 패스용(…_srR.onnx)은 WebNN으로 올리지 않는다.
  if (name.startsWith("dit:") && settings.precision === "webnn" && !/_srR[a-z]?\.onnx$/.test(url)) {
    const s = await loadWebnnDit(name, url.replace(/_srTd?\.onnx$/, ".onnx"), onProgress);
    if (s) return s;
  }

  log($t("loader.readingGraph", { name }), "dim");
  // 같은 가중치(샤드 · 곁파일 공유)를 쓰는 그래프 가운데 고른다(ditGraphNames): '빠르게'면 블록 내부 fp16 그래프, 아니면 '표준'.
  // 서버가 .onnx를 1년 immutable로 캐시시키므로 바뀐 그래프는 반드시 새 이름이다. 없으면 다음 후보로.
  // SnapRef 레퍼런스 패스용 그래프(…_srR · …_srRs · …_srRd)는 '빠르게'가 없다 — '빠르게'로 올린 모델도 레퍼런스 패스는 블록 내부 fp32로 한 번 돈다.
  let graphUrl = url,
    precision = "standard";
  if (name.startsWith("dit:")) {
    const head = async (u) => {
      const r = await fetch(u, { method: "HEAD" }).catch(() => null);
      return !!(r && r.ok);
    };
    const first = async (urls) => {
      for (const u of urls) if (await head(u)) return u;
      return null;
    };
    const fastUrl = settings.precision === "fast" && !/_srR[a-z]?\.onnx$/.test(url) ? await first(ditGraphNames(url, true)) : null;
    if (fastUrl) {
      graphUrl = fastUrl;
      precision = "fast";
    } else {
      if (settings.precision === "fast" && !/_srR[a-z]?\.onnx$/.test(url))
        log($t("loader.fastGraphMissing", { fast: PRECISION_LABEL.fast, standard: PRECISION_LABEL.standard }), "err");
      graphUrl = (await first(ditGraphNames(url, false))) ?? url;
    }
  }
  let graph = await cachedFetch(graphUrl, (f) => onProgress(f * 0.05), hits);
  // SnapRef 그래프(_srT · _srTd 타깃용 / _srR · _srRs · _srRd 레퍼런스 패스용 — snapref-state.js). 레퍼런스 패스용에는 픽셀 헤드 출력을 붙이지 않는다(v_pred를 쓰지 않는다).
  const srKind = name.startsWith("dit:") ? (/_srTd?\.onnx$/.test(url) ? "target" : /_srR[a-z]?\.onnx$/.test(url) ? "ref" : null) : null; // 접미 s = style 가지, d = 두 캐릭터(duo) 가지
  if (name.startsWith("dit:") && srKind !== "ref") graph = withPixelTap(name, withSpectrumTap(graph));

  // 샤드 manifest는 DiT와 te(text_encoder) 산출물에 존재.
  // adapter/vae는 단일 .data라 manifest 요청을 보내지 않아 404를 피한다.
  const isSharded = name.startsWith("dit") || name === "te";
  // LoRA 슬롯 manifest는 슬롯 모델(_q8a4fnLs)에만 존재. 비슬롯엔 요청 안 함.
  const isSlot = url.includes("_q8a4fnLs");

  // 1) 샤드 manifest 우선 (shard_onnx_data.py 산출물 — ArrayBuffer 2GB 상한 우회)
  const maniRes = isSharded
    ? await fetch(url + ".manifest.json").catch(() => null)
    : null;
  if (maniRes && maniRes.ok) {
    const mani = await maniRes.json();
    const dir = url.slice(0, url.lastIndexOf("/") + 1);
    // 샤드는 SHARD_PARALLEL개씩 동시에 받는다(첫 방문 다운로드 단축). 진행률은 샤드별 진척의 평균.
    const n = mani.shards.length,
      frac = new Array(n).fill(0);
    const report = () => onProgress(0.05 + (frac.reduce((a, b) => a + b, 0) / n) * 0.85);
    let next = 0;
    const worker = async () => {
      for (let i; (i = next++) < n; ) {
        const sName = mani.shards[i];
        const data = await cachedFetch(dir + sName, (f) => {
          frac[i] = f;
          report();
        }, hits);
        frac[i] = 1;
        report();
        ext[i] = { path: sName, data, get: () => cachedFetch(dir + sName, () => {}, true) };
      }
    };
    await Promise.all(Array.from({ length: Math.min(SHARD_PARALLEL, n) }, worker));
  } else {
    // 2) 단일 .data 폴백 (dynamo exporter 기본 산출물 — te/adapter/vae)
    const dataUrl = url + ".data";
    if (await remoteHas(dataUrl)) {
      const data = await cachedFetch(dataUrl, (f) => onProgress(0.05 + f * 0.85), hits);
      ext.push({ path: dataUrl.split("/").pop(), data, get: () => cachedFetch(dataUrl, () => {}, true) });
    }
  }
  // LoRA 슬롯 manifest는 슬롯 모델에만 있으므로 그때만 요청 (비슬롯 404 회피)
  let lman = null;
  const lres = isSlot
    ? await fetch(url + ".lora_manifest.json").catch(() => null)
    : null;
  if (lres && lres.ok) {
    lman = await lres.json();
    ext.push(await buildLoraExternal(lman, (f) => onProgress(0.9, $t("loader.loraMergingProgress", { v: (f * 100) | 0 }))));
  }
  // SnapRef 전용 LoRA 가중치: 그래프 옆의 .snapref_manifest.json이 파일 이름(bin)을 알려 주고, 파일은 어댑터 폴더(PATHS.snapref.adapter)에 있다.
  if (srKind) {
    const sm = await (await fetch(url + ".snapref_manifest.json")).json();
    for (const bin of await snaprefBins(sm)) {
      const data = await cachedFetch(bin.url, (f) => onProgress(0.9 + f * 0.05, $t("loader.readingSnaprefAdapter")), hits);
      ext.push({ path: bin.path, data, get: () => cachedFetch(bin.url, () => {}, true) });
    }
  }
  let lllite = [];
  if (name.startsWith("dit:") && srKind !== "ref") {
    const l = await withLllite(name, graph, (f) => onProgress(0.9 + f * 0.05, $t("loader.readingLlliteShort")));
    graph = l.graph;
    lllite = l.mods;
    ext.push(...l.ext);
  }
  logTally(name, hits);
  log($t("loader.compilingShaders", { name }), "dim");
  onProgress(0.95, $t("loader.preparingShaders"));
  await nextPaint(); // 바로 뒤에 메인 스레드가 몇 초 막힌다 — 문구가 먼저 그려지게
  const s = await createSession(graph, opts, ext);
  s.lllite = lllite;
  s.loraManifest = lman;
  s.precision = precision;
  // Spectrum 머리의 위치(ensureSpectrumHead가 처음 쓸 때 받는다): 슬롯 · 참조 이미지용 그래프도 그 모델의 머리 하나를 같이 쓴다
  if (name.startsWith("dit:") && srKind !== "ref") s.spHead = { io: serverIO, url: url.replace(/_q8a4fnL?s(_srTd?)?\.onnx$/, "_q8a4fns_wnnd_head.onnx") };
  onProgress(1);
  log(`${name} OK${name.startsWith("dit:") ? ` (${PRECISION_LABEL[precision]})` : ""}`, "ok");
  return s;
}

// ── 셰이더 워밍업 ──
// 세션을 새로 만든 직후의 첫 생성은 셰이더 파이프라인 준비로 느리다(1024² 17.1s vs 이후 12.4s).
// 이 비용은 해상도와 무관하게 세션당 한 번이라(워밍업 안 한 832×1216도 패널티 없음 확인),
// 작은 해상도(256²)로 TE → 어댑터 → DiT 1회 → VAE 1회를 미리 돌려 둔다 (첫 생성 17.1 → 13.3s, 워밍업 5.7s).
// 로드 완료 후 백그라운드로 돌고, 생성·재로드는 끝날 때까지 기다린다. 입력 값은 결과와 무관(커널 준비용).
const WARMUP_LAT = 32; // latent 32×32 = 256px
async function warmup(label) {
  const t0 = performance.now();
  const stat = $("loadStat");
  const preparing = (stat.textContent = $t("loader.readyPreparingShaders", { label }));
  const tensors = [],
    outs = [];
  const t = (type, data, dims) => {
    const x = new ort.Tensor(type, data, dims);
    tensors.push(x);
    return x;
  };
  try {
    const te = await sess.te.run({
      input_ids: t("int64", BigInt64Array.of(1n, 2n, 3n), [1, 3]),
      attention_mask: t("int64", BigInt64Array.of(1n, 1n, 1n), [1, 3]),
    });
    outs.push(te);
    outs.push(
      await sess.adapter.run({
        qwen_hidden_states: te[Object.keys(te)[0]],
        t5_input_ids: t("int64", BigInt64Array.of(1n), [1, 1]),
      }),
    );
    const lat = makeF16Tensor(new Float32Array(LAT_C * WARMUP_LAT * WARMUP_LAT), [1, LAT_C, 1, WARMUP_LAT, WARMUP_LAT]);
    tensors.push(lat);
    const names = sess.dit.inputNames;
    // 정적 그래프(WebNN)는 자기 해상도만 받는다 — DiT와 픽셀 헤드는 그 크기로 (VAE는 아래에서 종전대로 256²)
    const sl = sess.dit.staticLat;
    const ditLat = sl ? makeF16Tensor(new Float32Array(LAT_C * sl.h * sl.w), [1, LAT_C, 1, sl.h, sl.w]) : lat;
    if (sl) tensors.push(ditLat);
    const feed = {
      latent: ditLat,
      timesteps: t("float32", Float32Array.of(1), [1]),
      context: makeF16Tensor(new Float32Array(CTX_LEN * CTX_DIM), [1, CTX_LEN, CTX_DIM]),
    };
    tensors.push(feed.context);
    if (names.includes("context_v")) feed.context_v = feed.context; // NegPip의 value용 context — 음수 가중치가 없으면 같은 텐서
    // (아래 둘은 옛 형태의 그래프용 — queue.js crossFeed)
    if (names.includes("negpip_mask")) {
      feed.negpip_mask = makeF16Tensor(new Float32Array(CTX_LEN).fill(1), [1, CTX_LEN, 1]);
      tensors.push(feed.negpip_mask);
    }
    if (names.includes("lora_scale")) feed.lora_scale = t("float32", Float32Array.of(1), [1]);
    if (names.includes("xattn_index")) {
      feed.xattn_index = t("int64", BigInt64Array.from({ length: CTX_LEN }, (_, i) => BigInt(i)), [CTX_LEN]);
      feed.xattn_bias_row = t("float32", new Float32Array(CTX_LEN), [1, 1, 1, CTX_LEN]);
    }
    // SnapRef 타깃용 그래프면 늘어난 입력을 0으로(참조 길이 0) 채운다
    const idle = idleSnaprefFeed(sess.dit);
    Object.assign(feed, idle.feed);
    tensors.push(...idle.own);
    const idleL = sl ? idleLllite(sess.dit, sl.h, sl.w) : idleLllite(sess.dit, WARMUP_LAT, WARMUP_LAT); // 구도 제어 입력도 0으로
    Object.assign(feed, idleL.feed);
    tensors.push(...idleL.own);
    const ditOut = await sess.dit.run(feed);
    outs.push(ditOut);
    if (sess.pixelHead && ditOut[PIXEL_FEAT]) {
      // 픽셀 헤드로 디코드할 구성: 헤드를 데우고 VAE는 돌리지 않는다 — VAE를 한 번이라도 돌리면 그 중간 버퍼가 GPU 캐시에 남는다(releaseDit 주석)
      // latent는 DiT에 넣은 것과 같은 크기여야 한다(헤드가 특징의 크기에 맞춰 latent를 나눈다). WebNN은 256²가 아니라 세션의 크기라
      // lat을 넘기면 헤드의 Reshape가 실패해 워밍업이 매번 건너뛰어졌다(2026-12-02 고침)
      outs.push(await sess.pixelHead.run({ feat: ditOut[PIXEL_FEAT], latent: ditLat }));
    } else {
      if (sess.vaeWebnn) {
        const wl = makeF16Tensor(new Float32Array(LAT_C * sess.vaeWebnn.lat.h * sess.vaeWebnn.lat.w), [1, LAT_C, 1, sess.vaeWebnn.lat.h, sess.vaeWebnn.lat.w]);
        tensors.push(wl);
        outs.push(await sess.vaeWebnn.run({ latent: wl }));
      }
      if (sess.vaeHead) {
        const ho = await sess.vaeHead.run({ latent: lat });
        outs.push(ho);
        const midName = sess.vaeTail.inputNames.find((n) => n !== "latent");
        outs.push(await sess.vaeTail.run({ [midName]: ho[Object.keys(ho)[0]], latent: lat }));
      } else outs.push(await sess.vae.run({ latent: lat }));
    }
    log($t("loader.warmupDone", { sec: ((performance.now() - t0) / 1000).toFixed(1) }), "dim");
  } catch (e) {
    // 워밍업 실패는 생성에 영향 없음 (첫 생성이 느릴 뿐)
    log($t("loader.warmupSkipped", { error: e.message }), "dim");
  }
  outs.forEach(disposeRun);
  tensors.forEach(disposeTensor);
  if (stat.textContent === preparing) stat.textContent = $t("loader.modelReady", { label });
}

// ── WebNN VAE (WebNN DiT와 함께 쓴다, 실험) ──
// <vae>_wnn16.onnx = 같은 동적 그래프를 fp16 계산으로 바꾼 것(export/webnn/vae_fp16.py all latent — build_webnn.bat). 가중치는 원본 .data(fp32)를 그대로 쓰고
// ORT가 세션 생성 때 fp16으로 접는다 → 추가 다운로드는 그래프 0.8MB뿐. WebNN은 정적 shape만 받아 freeDimensionOverrides로 크기를 고정한다.
// 1024² 실측(2026-11-13, RTX 5070 Ti, Chrome 157 플래그): WebGPU fp32 742ms·일시 VRAM +7~8GB → WebNN fp16 111ms. fp32 대비 PSNR 67.7dB.
// 실패하면 null → vae.js가 기존 WebGPU 경로로 디코드한다. DiT와 다른 ORT 인스턴스("vae")에 올린다(ort.js loadOrtWebnn 주석).
const WEBNN_VAE_CREATE_TIMEOUT_MS = 60000;
async function loadWebnnVae(url, lat) {
  const gUrl = url.replace(/\.onnx$/, "_wnn16.onnx");
  try {
    const r = await fetch(gUrl, { method: "HEAD" }).catch(() => null);
    if (!(r && r.ok)) {
      log($t("loader.vaeWebnnNoGraph"), "dim");
      return null;
    }
    const hits = cacheTally();
    const [graph, data] = await Promise.all([cachedFetch(gUrl, () => {}, hits), cachedFetch(url + ".data", () => {}, hits)]);
    logTally("vae (WebNN)", hits);
    const ortW = await loadOrtWebnn("vae");
    let timer;
    const s = await Promise.race([
      ortW.InferenceSession.create(graph, {
        executionProviders: [{ name: "webnn", deviceType: "gpu", powerPreference: "high-performance" }],
        externalData: [{ path: baseName(url) + ".data", data }],
        freeDimensionOverrides: { lat_h: lat.h, lat_w: lat.w },
      }),
      new Promise((_, rej) => {
        timer = setTimeout(() => rej(new Error($t("loader.sessionTimeout"))), WEBNN_VAE_CREATE_TIMEOUT_MS);
      }),
    ]).finally(() => clearTimeout(timer));
    s.lat = { ...lat };
    log($t("loader.vaeWebnnOk", { v: lat.w * 8, v2: lat.h * 8 }), "ok");
    return s;
  } catch (e) {
    console.error(e);
    log($t("loader.vaeWebnnUnavailable", { error: e.message }), "err");
    return null;
  }
}

// VAE 분할 그래프(<vae>_head.onnx / <vae>_tail.onnx, export/split_vae.py)가 서버에 있으면 둘을 올린다.
// 가중치는 원본 .data를 함께 쓴다. 없으면 null → 기존 단일 VAE (web/js/vae.js가 경로를 고른다).
async function loadVaeSplit(url, onProgress) {
  const stem = url.replace(/\.onnx$/, "");
  const urls = [`${stem}_head.onnx`, `${stem}_tail.onnx`];
  const probes = await Promise.all(urls.map((u) => fetch(u, { method: "HEAD" }).catch(() => null)));
  if (!probes.every((r) => r && r.ok)) return null;
  log($t("loader.vaeSplit"), "dim");
  const hits = cacheTally();
  const data = await cachedFetch(url + ".data", (f) => onProgress(f * 0.9), hits);
  const opts = { executionProviders: ["webgpu"] };
  const ext = [{ path: baseName(url) + ".data", data, get: () => cachedFetch(url + ".data", () => {}, true) }];
  const out = [];
  for (const u of urls) out.push(await createSession(await cachedFetch(u, () => {}, hits), opts, ext));
  const split = { head: out[0], tail: out[1] };
  // head 어텐션 청크 분할 조각(_head_a/_attn/_head_b)이 있으면 1536² 이상에서 쓴다 (vae.js runHead)
  const aUrls = ["_head_a", "_attn", "_head_b"].map((s) => `${stem}${s}.onnx`);
  const aProbes = await Promise.all(aUrls.map((u) => fetch(u, { method: "HEAD" }).catch(() => null)));
  if (aProbes.every((r) => r && r.ok)) {
    const [ga, gattn, gb] = await Promise.all(aUrls.map((u) => cachedFetch(u, () => {}, hits)));
    split.headA = await createSession(ga, { ...opts, preferredOutputLocation: "gpu-buffer" }, ext);
    split.attn = await createSession(gattn, opts);
    split.headB = await createSession(gb, opts, ext);
  }
  onProgress(1);
  logTally("vae", hits);
  log("vae OK", "ok");
  return split;
}

let sharedLoaded = false;
const ditSessions = {};
// 상주 DiT를 고급 옵션의 지금 설정으로 다시 올려야 하는가: 정밀도 모드, 또는 WebNN이면 가중치(fp16/int8)가 만들 때와 다르면
// (requested·requestedWeights = 요청했던 값. int8 그래프가 없어 fp16으로 폴백한 경우에도 반복 재로드하지 않도록 실제 값이 아니라 요청값과 비교)
// 픽셀 헤드 옵션은 세션의 그래프를 바꾸므로(특징 출력) 켜고 끌 때도 다시 올린다 — WebGPU 세션과 WebNN 동적 그래프 세션.
// WebNN 정적 그래프(이전 빌드)에는 붙이지 않으니 무관하다.
function ditNeedsReload(dit) {
  return (
    dit.requested !== settings.precision ||
    (settings.precision === "webnn" && dit.requestedWeights !== settings.webnnWeights) ||
    ((!dit.staticLat || !!dit.wnnDyn) && !!dit.requestedPixel !== settings.pixelHead) ||
    // 참조 이미지를 켜고 끌 때: 타깃용 그래프 ↔ 원래 그래프('두 캐릭터'를 켜고 끌 때: _srT ↔ _srTd). WebNN 세션은 장마다 맞춰 다시 만들므로 해당 없다
    (dit.precision !== "webnn" && (dit.requestedSnapref || "") !== snaprefTargetKind()) ||
    // 구도 제어(LLLite): 켠 칸의 모듈이 세션에 없을 때만. 끌 때는 강도 0으로 두면 원래 그래프와 같은 값이라 다시 올리지 않는다.
    // WebNN은 장을 시작할 때 세션을 맞춰 만든다(snapref.js webnnSessionForJob)
    (dit.precision !== "webnn" && llliteMissing(dit))
  );
}
const headOk = async (u) => {
  const r = await fetch(u, { method: "HEAD" }).catch(() => null);
  return !!(r && r.ok);
};
// 이 모델·LoRA 상태에서 쓸 DiT 그래프 경로 (사용자 설정 모델 제외). LoRA가 있으면 슬롯 그래프.
function ditUrlFor(key) {
  const hasLora = lora.items.some((i) => i.src);
  return hasLora && MODELS[key].ditLora ? MODELS[key].ditLora : MODELS[key].dit;
}
// SnapRef 레퍼런스 패스용 세션을 만든다(snapref.js가 한 번 돌리고 내린다). 가중치 샤드는 캐시에서 다시 읽는다. 그래프가 없으면 null.
// sfx = 모드 전용 가지의 접미("s" = style, "d" = 두 캐릭터 duo_ref): 가지가 붙은 그래프(<그래프>_srR<sfx>.onnx)로 — 그 가지의 가중치 파일을 더 받는다.
async function loadSnaprefRefSession(key, onProgress = () => {}, sfx = "") {
  if (key === "custom") {
    const url = { custom: true, slot: lora.items.some((i) => i.src), sr: "R" + sfx };
    return customSource(url.slot, url.sr) ? loadSession($t("loader.refSessionName", { key }), url, onProgress) : null;
  }
  const url = ditUrlFor(key).replace(/\.onnx$/, `_srR${sfx}.onnx`);
  if (!(await headOk(url))) return null;
  return loadSession($t("loader.refSessionName", { key }), url, onProgress);
}

// 픽셀 헤드(export/export_pixel_head.py 산출물, 가중치 포함 단일 파일 약 89MB)를 올린다. 없거나 실패하면 null → VAE로 디코드.
async function loadPixelHead() {
  const url = PATHS.pixelHead;
  if (!url) {
    log($t("loader.pixelHeadNotDeployed"), "err");
    return null;
  }
  try {
    log($t("loader.pixelHeadLoading"), "dim");
    const graph = await cachedFetch(url, (f) => {
      $("loadStat").textContent = $t("loader.pixelHeadProgress", { v: (f * 100) | 0 });
    });
    const s = await createSession(graph, { executionProviders: ["webgpu"] });
    log($t("loader.pixelHeadOk"), "ok");
    return s;
  } catch (e) {
    console.error(e);
    log($t("loader.pixelHeadFailed", { error: e.message }), "err");
    return null;
  }
}
async function loadAll() {
  if (queueBusy()) {
    log(BUSY_MSG, "err");
    return;
  }
  await loadState.warmup; // 워밍업이 쓰는 세션을 release하지 않도록
  await llliteGpuIdle();
  loadState.loading = true;
  Object.assign(cacheStats, { hit: 0, miss: 0, downloaded: 0 });
  await ensurePersistentCache();
  $("btnLoad").disabled = true;
  const t0 = performance.now();
  try {
    if (!tok.qwen) {
      log($t("loader.tokenizerLoading"), "dim");
      tok.qwen = await loadTokenizer("qwen3");
      tok.t5 = await loadTokenizer("t5");
      log($t("loader.tokenizerOk"), "ok");
    }

    const key = $("modelSel").value;
    if (
      key === "custom" &&
      ![...customFiles.keys()].some(
        (n) => n.endsWith(".onnx") && !n.endsWith(".data"),
      )
    ) {
      log($t("loader.customPickModel"), "err");
      loadState.loading = false;
      $("btnLoad").disabled = false;
      return;
    }

    // WebNN이 DirectML이 아닌 실행기로 돌면 올리지 않는다(webnn-provider.js). 표준으로 대신 올리지도 않는다 —
    // WebNN을 고른 까닭은 속도이고, 브라우저를 옵션과 함께 다시 켜면 되기 때문이다. 상주 모델을 내리기 전에 검사한다.
    if (settings.precision === "webnn" && HAS_WEBNN && (await webnnIsDirectml()) === false) {
      log($t("loader.notDirectml"), "err");
      emit("anima:webnn-not-directml");
      loadState.loading = false;
      $("btnLoad").disabled = false;
      return;
    }

    // 단일 상주 정책: 다른 DiT가 VRAM에 있으면 새 모델 로드 전에 내린다.
    // (가중치는 OPFS에 남아 있어 재전환 시 다운로드 없이 컴파일만 다시 함)
    for (const k of Object.keys(ditSessions)) {
      if (k !== key) {
        log($t("loader.freeingVram", { label: MODELS[k].label }), "dim");
        await releaseDit(k);
      }
    }
    // 고급 옵션의 정밀도 모드가 상주 DiT를 만들 때와 다르면 다시 올린다
    // (requested = 요청한 모드. 서버에 '빠르게' 그래프가 없어 표준으로 폴백한 경우에도 반복 재로드하지 않도록)
    if (ditSessions[key] && ditNeedsReload(ditSessions[key])) {
      const d = ditSessions[key];
      const precisionChanged = d.requested !== settings.precision || (settings.precision === "webnn" && d.requestedWeights !== settings.webnnWeights);
      const snaprefChanged = d.precision !== "webnn" && (d.requestedSnapref || "") !== snaprefTargetKind();
      const llliteChanged = !precisionChanged && !snaprefChanged && d.precision !== "webnn" && llliteMissing(d);
      const duoOnly = snaprefChanged && !!d.requestedSnapref && snaprefWanted(); // 참조는 그대로 켜져 있고 '두 캐릭터'만 바뀜
      log(
        precisionChanged
          ? $t("loader.precisionChanged", { v: PRECISION_LABEL[settings.precision], x: settings.precision === "webnn" ? " " + settings.webnnWeights : "" })
          : snaprefChanged
            ? duoOnly
              ? $t("loader.snaprefDuoChanged", { x: snaprefTargetKind() === "Td" ? $t("loader.on") : $t("loader.off") })
              : $t("loader.snaprefChanged", { x: snaprefWanted() ? $t("loader.on") : $t("loader.off") })
            : llliteChanged
              ? $t("loader.llliteChanged")
              : $t("loader.pixelHeadChanged", { x: settings.pixelHead ? $t("loader.on") : $t("loader.off") }),
        "dim",
      );
      if (snaprefChanged && !precisionChanged) emit("anima:load-reason", { text: snaprefWanted() ? $t("loader.applyingSnapref") : $t("loader.removingSnapref") });
      if (llliteChanged) emit("anima:load-reason", { text: $t("loader.applyingLllite") });
      await releaseDit(key);
    }
    // 사용자설정 파일 선택이 바뀌었으면 다시 올린다
    if (key === "custom" && ditSessions.custom && ditSessions.custom.customVersion !== customVersion) {
      log($t("loader.customFilesChanged"), "dim");
      await releaseDit(key);
    }

    const items = [];
    if (!sharedLoaded)
      items.push(
        ["te", PATHS.te],
        ["adapter", PATHS.adapter],
        ["vae", PATHS.vae],
      );
    const ditReloaded = !ditSessions[key]; // 이번 호출에서 DiT를 새로 올리는지 (LoRA 목록이 실제 반영되는 시점)
    if (ditReloaded) {
      // LoRA 장착 시에만 슬롯 스켈레톤 사용 — 샤드는 동일 파일이라 추가 다운로드 없음.
      // 비장착 기본 상태는 슬롯 디스패치 오버헤드가 없는 빠른 그래프로.
      const hasLora = lora.items.some((i) => i.src);
      let ditUrl = key === "custom" ? { custom: true, slot: hasLora } : ditUrlFor(key);
      // 참조 이미지(SnapRef)를 켰으면 타깃용 그래프로 — 같은 샤드를 쓰므로 추가로 받는 것은 그래프와 어댑터 가중치뿐이다.
      // '두 캐릭터'면 duo_tgt 가지가 붙은 것(_srTd)으로, 없으면 _srT로(그 모델에서는 두 캐릭터 없이 — snapref.js가 알린다).
      // 이 모델에 그 그래프가 없으면 원래 그래프로 올리고, 생성할 때 참조는 건너뛴다(snapref.js).
      let srGot = "";
      const want = snaprefTargetKind();
      if (want) {
        const kinds = want === "Td" ? ["Td", "T"] : ["T"];
        if (key === "custom") {
          // 사용자 설정: 변환 묶음에 참조 이미지용 그래프가 있으면 그것으로 (WebNN은 원래 그래프로 올리고 참조를 쓰는 장에서 바꾼다 — loadSession)
          srGot = kinds.find((k) => customSource(hasLora, k)) ?? "";
          if (srGot) ditUrl = { ...ditUrl, sr: srGot };
          else if (settings.precision !== "webnn")
            log($t("loader.snaprefNoGraphInFolder"), "err");
        } else {
          for (const k of kinds) {
            const srUrl = ditUrl.replace(/\.onnx$/, `_sr${k}.onnx`);
            if (await headOk(srUrl)) {
              ditUrl = srUrl;
              srGot = k;
              break;
            }
          }
          if (!srGot) log($t("loader.snaprefNoGraphForModel"), "err");
        }
      }
      items.push([`dit:${key}`, ditUrl, srGot]);
    }

    for (let i = 0; i < items.length; i++) {
      const [name, url, srGot] = items[i];
      // stage: 비율을 알 수 없는 일을 하는 중이면 그 이름(셰이더 준비 · LoRA 병합 …)
      const prog = (f, stage = "") => {
        $("loadBar").style.width = ((i + f) / items.length) * 100 + "%";
        $("loadStat").textContent = `${name} ${(f * 100) | 0}%`;
        emit("anima:load-progress", { name, index: i, count: items.length, fraction: f, downloaded: cacheStats.downloaded, stage });
      };
      if (name === "vae") {
        const split = await loadVaeSplit(url, prog);
        if (split) {
          sess.vaeHead = split.head;
          sess.vaeTail = split.tail;
          sess.vaeHeadA = split.headA ?? null;
          sess.vaeAttn = split.attn ?? null;
          sess.vaeHeadB = split.headB ?? null;
          continue;
        }
      }
      const s = await loadSession(name, url, prog);
      if (name.startsWith("dit:")) {
        s.requested = settings.precision;
        s.requestedWeights = settings.webnnWeights;
        s.requestedPixel = settings.pixelHead;
        s.requestedSnapref = snaprefTargetKind(); // 요청한 타깃용 그래프("" · "T" · "Td"). 실제로 올린 것은 snaprefKind(WebNN이면 "")
        s.snaprefKind = s.precision === "webnn" ? "" : srGot;
        s.requestedLllite = llliteRequest(); // 요청한 구도 제어 칸들. 실제로 끼운 것은 s.lllite
        loadState.ditGen++;
        ditSessions[key] = s;
      } else sess[name] = s;
    }
    sharedLoaded = true;
    sess.dit = ditSessions[key];
    // WebNN DiT면 VAE도 WebNN으로(같은 크기 전용). releaseDit가 sess의 다른 세션과 함께 내리므로 DiT를 새로 올릴 때마다 다시 만든다.
    if (sess.dit.staticLat && !sess.vaeWebnn) sess.vaeWebnn = await loadWebnnVae(PATHS.vae, sess.dit.staticLat);
    // 픽셀 헤드(고급 옵션): DiT가 특징 출력을 가진 세션일 때만 올린다(헤드 자체는 WebGPU 세션 — DiT가 WebNN이어도 같다).
    // releaseDit가 다른 세션과 함께 내리므로 DiT를 새로 올릴 때마다 다시 만든다(파일은 캐시).
    if (settings.pixelHead && !sess.pixelHead) {
      if (sess.dit.outputNames.includes(PIXEL_FEAT)) sess.pixelHead = await loadPixelHead();
      else if (sess.dit.staticLat && !sess.dit.wnnDyn) log($t("loader.pixelHeadStaticSkip"), "dim");
    }
    // LoRA 상태는 DiT를 새로 올렸을 때만 갱신한다. 이미 상주한 모델이면 LoRA 목록이 반영되지 않았으므로
    // 변경 표시(dirty)를 지우면 안 된다. LoRA를 전부 지운 경우도 여기서 '해제·컴파일...' 문구를 정리한다.
    if (ditReloaded) {
      lora.dirty = false;
      const ab = $("btnLoraApply");
      if (ab) {
        ab.disabled = true;
        ab.textContent = $t("loader.loraApply");
      }
      $("loraStat").textContent = !lora.items.some((i) => i.src)
        ? ""
        : sess.dit.loraManifest
          ? lora.lastReport
          : $t("loader.noLoraSlots");
    }
    if (cacheStats.hit + cacheStats.miss)
      log(
        $t("loader.cacheUsedCount", { hit: cacheStats.hit, v: cacheStats.hit + cacheStats.miss, v2: cacheStats.miss ? $t("loader.downloadedSize", { mb: (cacheStats.downloaded / 2 ** 20).toFixed(0) }) : "" }),
        cacheStats.miss ? "dim" : "ok",
      );
    log(
      $t("loader.loadDone", { sec: ((performance.now() - t0) / 1000).toFixed(1) }),
      "ok",
    );
    $("btnGen").disabled = false;
    $("loadStat").textContent = $t("loader.modelReady", { label: MODELS[key].label });
    emit("anima:load-done", { key }); // 올라간 그래프 구성이 바뀌었을 수 있다 (snapref-ui.js가 '반영 필요' 표시를 맞춘다)
    loadState.warmup = warmup(MODELS[key].label);
    pruneOldCache(); // 백그라운드 — 로드가 끝난 뒤라 쓰는 중인 캐시 파일이 없다
  } catch (e) {
    log($t("loader.loadFailed", { error: e.message }), "err");
    console.error(e);
  }
  loadState.loading = false;
  $("btnLoad").disabled = false;
}

// ── 저VRAM 모드 (고급 옵션 settings.lowVram, 표준·빠르게 경로) ──
// ORT WebGPU는 실행 중간 버퍼를 GPU 컨텍스트 캐시에 남기고, 그 캐시는 컨텍스트의 세션이 전부 풀려야 사라진다(releaseDit 주석).
// VRAM 8GB급에서는 VAE 디코드 때 생긴 버퍼가 캐시에 남아, 다음 장부터 DiT 가중치가 시스템 메모리로 밀려나 2배 가까이 느려진다.
// 띠를 더 잘게 나누면 VAE는 빨라져도 캐시에 남는 크기 종류가 늘어 DiT가 더 느려진다. 그래서 VAE 직전에 세션을 전부 내려
// 캐시를 비우고 VAE만 다시 만들어 디코드한 뒤, 장이 끝나면(queue.js pumpQueue) 나머지를 재료(recipe)로 다시 만든다.
// 8GB 흉내 실측(2026-11-14, Turbo 1024², 2장째부터): 35~38s → 약 19.4s(그림 14.8s + 다시 만들기 4.6s), 그림 비트 동일(LoRA 포함).
// 16GB에서는 다시 만드는 시간(3.7~4.3s)과 그 뒤 첫 실행의 셰이더 준비(약 1s)만큼 느려진다(12.6 → 약 18s). 다시 읽은 가중치 사본 때문에 물리 RAM이 약 3GB 더 잡힌다(GC 전까지).
// WebNN DiT에는 쓰지 않는다(별도 장치라 이 캐시와 무관하다. 8GB에서 WebNN은 픽셀 헤드 디코드 + int8 가중치일 때만 들어간다 — 2026-12-02 흉내 실측).
let lowVramParked = null; // 내린 상태: { key, dit: { recipe, meta }, items: [[sess 키, recipe]] }
function lowVramReady() {
  if (!settings.lowVram || lowVramParked || !sess.dit || sess.dit.staticLat) return false;
  const warn = (msg) => {
    if (lowVramReady.warned === msg) return false;
    lowVramReady.warned = msg;
    log($t("loader.lowVramWarn", { msg }), "dim");
    return false;
  };
  // OPFS 캐시가 없으면(사생활 모드 등) 다시 올릴 때마다 가중치를 네트워크로 다시 받게 된다
  if (opfsDir === false) return warn($t("loader.lowVramNoOpfs"));
  const all = [sess.dit, ...Object.values(sess).filter((s) => s && typeof s.release === "function")];
  if (all.every(recipeComplete)) return true;
  return warn($t("loader.lowVramIncomplete"));
}
// 세션을 전부 내린다(GPU 캐시까지 비워진다). 다시 올리기는 lowVramRestore. label = 다시 올릴 때 로그에 붙일 말.
async function parkSessions(key, label) {
  const d = ditSessions[key];
  const meta = {};
  for (const k of ["loraManifest", "precision", "requested", "requestedWeights", "requestedPixel", "requestedSnapref", "snaprefKind", "lllite", "requestedLllite", "customVersion", "spHead", "spectrum"]) meta[k] = d[k];
  const parked = { key, label, dit: { recipe: d.recipe, meta }, items: [] };
  lowVramParked = parked;
  sess.dit = null;
  delete ditSessions[key];
  await d.release();
  for (const k of Object.keys(sess)) {
    if (!sess[k] || typeof sess[k].release !== "function") continue;
    parked.items.push([k, sess[k].recipe]);
    await sess[k].release();
    sess[k] = null;
  }
  await new Promise((r) => setTimeout(r, 300)); // GPU 버퍼 반납 정리 시간 (releaseDit와 같게)
  return parked;
}
// VAE 디코드 직전: 세션을 전부 내리고 VAE만 다시 만든다.
async function lowVramBeforeVae(key) {
  const parked = await parkSessions(key, $t("loader.lowVramLabel"));
  for (const [k, r] of parked.items) if (k.startsWith("vae")) sess[k] = await recreateSession(r);
}
// SnapRef(참조 이미지)의 인코딩·레퍼런스 패스 직전: 세션을 전부 내려 GPU를 비운다(snapref.js — 끝나면 lowVramRestore로 다시 올린다).
// 레퍼런스 패스용 세션을 생성용 세션과 겹쳐 올리면 GPU 사용량이 3GB 가까이 늘어난 채로 남는다(겹쳐도 내릴 수 없는 캐시 — releaseDit 주석).
// 세션을 다시 만들 재료가 다 있을 때만(모델 캐시 사용 가능 + 병합한 LoRA 가중치를 보관 중) 내리고 true. 아니면 그대로 두고 false.
async function parkForSnapref(key) {
  if (lowVramParked || !sess.dit || sess.dit !== ditSessions[key] || sess.dit.staticLat || opfsDir === false) return false;
  const all = [sess.dit, ...Object.values(sess).filter((s) => s && typeof s.release === "function")];
  if (!all.every(recipeComplete)) return false;
  await parkSessions(key, $t("loader.snaprefLabel"));
  return true;
}
// WebNN으로 올린 모델에서 참조 이미지를 인코딩할 때(snapref.js): 인코더는 WebGPU에서 돌고, 그 실행 버퍼 캐시는 WebGPU 세션이 전부 내려가야 사라진다
// (위 저VRAM 모드 설명). DiT가 WebNN이면 WebGPU에는 TE·어댑터·VAE·픽셀 헤드만 있다 — 그것들을 내렸다가 인코딩 뒤 다시 올린다.
// 안 내리면 인코딩 한 번에 GPU 사용량이 약 2.3GB 늘어난 채로 남는다(2026-11-29 실측). 재료가 불완전하면(모델 캐시를 쓸 수 없음) 내리지 않고 null.
async function parkWebgpuShared() {
  if (opfsDir === false) return null;
  const keys = Object.keys(sess).filter((k) => k !== "dit" && sess[k] && sess[k].recipe);
  if (!keys.every((k) => recipeComplete(sess[k]))) return null;
  const items = [];
  for (const k of keys) {
    items.push([k, sess[k].recipe]);
    await sess[k].release();
    sess[k] = null;
  }
  await new Promise((r) => setTimeout(r, 300)); // GPU 버퍼 반납 정리 시간 (releaseDit와 같게)
  return items;
}
async function restoreWebgpuShared(items) {
  try {
    for (const [k, r] of items) if (!sess[k]) sess[k] = await recreateSession(r);
  } catch (e) {
    sharedLoaded = false; // 다음 모델 로드가 공용 세션을 다시 올린다
    throw new Error($t("loader.sharedReloadFailed", { error: e.message }));
  }
}
// 장이 끝난 뒤(실패해도): 내린 세션을 다시 만든다. 실패하면 모델을 내린 상태로 두고 다시 로드를 안내한다.
// onProgress: (비율, 하는 일) — 참조 준비의 마지막 단계 표시(snapref.js)
async function lowVramRestore(onProgress = () => {}) {
  const p = lowVramParked;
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
    for (const k of Object.keys(sess)) {
      try {
        if (sess[k] && typeof sess[k].release === "function") await sess[k].release();
      } catch {}
      sess[k] = null;
    }
    sharedLoaded = false;
  }
  lowVramParked = null;
  // 내린 동안 다른 동작(LoRA 반영 시도 등)이 생성 버튼 상태를 바꿨을 수 있다 — 선택한 모델 기준으로 다시 맞춘다(model-ui onModelChange와 같은 기준)
  const ready = !!ditSessions[$("modelSel").value];
  $("btnGen").disabled = !ready;
  emit("anima:model-restored"); // 내린 동안에는 '반영 필요'를 가릴 수 없었다 (snapref-ui.js)
}

// 동적 WebNN DiT를 다른 모양으로 다시 만든다: 세션을 내리고, 같은 그래프에 가중치를 OPFS 캐시(사용자 설정 모델은 고른 파일)에서 다시 읽어 차원만 바꿔 생성한다.
// 가중치를 JS에 들고 있지 않으므로 생성 중 RAM은 정적 그래프와 같다(2026-11-14 실측: Turbo fp16 6.7GB, 들고 있으면 10.4~11.4GB). 전환 비용은 다시 읽기만큼 +1s 안팎.
// 걸리는 시간(2026-12-02, RTX 5070 Ti · Chrome 158, Turbo fp16 · int8): DiT 10~12초(OPFS 읽기 1~2.5초 + 세션 만들기 8~10초) + 머리 0.3~1.3초 + VAE 0.8~1.1초
// = 생성을 눌러 그림이 나올 때까지 평소보다 약 12초 더(잰 범위 11~14초). 세션 만들기는 그래프에 붙은 출력마다 늘었다 — 아무것도 안 붙인 그래프 6~7.5초,
// 픽셀 헤드용 특징 출력 +약 1.5초, Spectrum 특징 출력(+ 페이지가 만든 MLContext) +약 1초. 화면 · 문서의 "약 12초"가 이 값이다.
// Spectrum 머리와 VAE(WebNN)도 그 크기로 다시 만든다.
// refTokens > 0이면 SnapRef 타깃용 그래프(<그래프>_srT.onnx — 참조 K/V 입력 + tgt 전용 LoRA 가지)로 만들고 참조 토큰 수를 고정한다(s.refN).
// WebNN은 형상이 고정이라 참조를 쓰는 장과 안 쓰는 장의 세션이 다르다(snapref.js webnnSessionForJob).
// Spectrum은 타깃용 그래프에 특징 출력을 붙인 변형(<그래프>_srT_sp.onnx)이 있을 때만 그 세션에서도 쓴다(머리는 같은 것).
// mask = 무조건 호출(CFG > 1)이 있는 장: 참조 key를 가릴 수 있는 변형(<그래프>_srTb.onnx, s.refPad = 덧붙인 칸 수)으로 만든다 — GPU를 약 2.4GB 더 쓴다.
// tag = 참조를 읽는 블록 범위("14-20" — snapref-state.js READ_BLOCKS): 그 블록만 참조를 읽는 변형(<그래프>_srT_b14-20.onnx)으로 만든다(s.refTag). 입력도 그 블록 것만 있다.
// duo = '두 캐릭터': duo_tgt 가지가 붙은 변형(<그래프>_srTd · _srTbd, s.refDuo)으로 만든다. 이 그래프만 lora_scale3이 입력이다(참조를 읽는 호출 (0,1,1), 아니면 (0,1,0) — snapref.js).
// 타깃용 세션을 못 만들면 원래 그래프로 만들고 false.
async function resizeWebnnDit(key, h, w, refTokens = 0, mask = false, tag = "", onProgress = () => {}, duo = false) {
  const old = ditSessions[key], d = old && old.wnnDyn;
  if (!d) return false;
  const sr = refTokens ? await webnnSnaprefFiles(d, (mask ? "Tb" : "T") + (duo ? "d" : ""), tag) : null;
  const t0 = performance.now();
  log($t("loader.webnnRebuilding", { v: w * 8, v2: h * 8, x: sr ? $t("loader.refTokens", { refTokens, x: tag ? $t("loader.refBlocks", { v: tag.replace("-", "~") }) : "", x2: duo ? $t("loader.twoCharacters") : "", x3: mask ? $t("loader.maskedUncond") : "" }) : "" }), "dim");
  const sameSize = old.staticLat.h === h && old.staticLat.w === w; // 크기가 그대로면(참조만 바뀜) VAE는 그대로 둔다
  if (sess.vaeWebnn && !sameSize) {
    await sess.vaeWebnn.release().catch(() => {});
    sess.vaeWebnn = null;
  }
  const hadPixel = await releaseWebnnGen(key); // 픽셀 헤드용 특징 출력 — 새 크기로 다시 붙인다(형상이 그래프에 상수로 들어간다)
  // 옛 세션을 내린 뒤 가중치를 OPFS 캐시에서 다시 읽는다(받은 적이 있으니 다운로드 없음). LoRA를 붙였으면 lora.bin도 다시 만든다.
  const tr = performance.now();
  const hits = cacheTally();
  let ext = await readWnnShards(d, hits, onProgress);
  if (d.lman) ext.push(await wnnLoraExternal(d, (f) => onProgress(0.4, $t("loader.loraMergingProgress", { v: (f * 100) | 0 }))));
  // 구도 제어: 지금 켜진 칸에 맞춘다(그래프와 가중치는 아래 create에서 끼운다)
  const lllite = await withLllite($t("loader.genSession"), d.graph);
  ext.push(...lllite.ext.map(({ path, data }) => ({ path, data })));
  const tRead = performance.now() - tr;
  const ortW = await loadOrtWebnn();
  // 참조 K/V를 GPU 텐서(MLTensor)로 넘기려면 세션이 페이지가 만든 MLContext 위에 있어야 한다. 못 만들면 CPU 텐서로 넘긴다(snapref.js).
  if (sr && !d.ctx) d.ctx = await navigator.ml.createContext({ deviceType: d.ep.deviceType, powerPreference: d.ep.powerPreference }).catch(() => null);
  const create = (g, refN) =>
    ortW.InferenceSession.create(lllite.mods.length ? addLllite(g, lllite.mods).graph : g, {
      executionProviders: [d.ctx ? { ...d.ep, context: d.ctx } : d.ep],
      externalData: refN ? [...ext, ...sr.ext] : ext,
      freeDimensionOverrides: { lat_h: h, lat_w: w, ...(lllite.mods.length ? { [LLLITE_DIM]: tokensOf(h, w) } : {}), ...(refN ? { ref_n: refN } : {}) },
      ...(d.ctx && d.useSp && (!refN || sr.sp) ? { preferredOutputLocation: { spectrum_feat16: "ml-tensor" } } : {}),
    });
  // d.graph는 받은 그대로(특징 출력 없음)다. 붙인 그래프가 거부되면 원래 그래프로 — 그 크기에서는 VAE로 디코드한다.
  const createTapped = (g, refN) => {
    const tapped = hadPixel ? addPixelTap(g, { featHW: [h / 2, w / 2] }) : null;
    return tapped
      ? create(tapped, refN).catch((e) => {
          console.warn(e);
          log($t("loader.resizePixelTapRejected", { error: e.message }), "err");
          return create(g, refN);
        })
      : create(g, refN);
  };
  let s = null,
    refN = 0;
  if (sr) {
    try {
      sr.ext = [];
      for (const bin of sr.bins) sr.ext.push({ path: bin.path, data: await cachedFetch(bin.url, () => {}, hits) }); // tgt 가중치(+ duo_tgt 가지)
      logTally($t("loader.genSession"), hits);
      await onProgress(0.4, $t("loader.compiling"));
      s = await withTimeout(createTapped(sr.graph, refTokens), WEBNN_CREATE_TIMEOUT_MS, $t("loader.sessionTimeoutRejected"));
      refN = refTokens;
    } catch (e) {
      console.error(e);
      log($t("loader.snaprefTargetFailed", { error: e.message }), "err");
    }
    sr.ext = null;
  }
  logTally($t("loader.genSession"), hits);
  if (!s) await onProgress(0.4, $t("loader.compiling"));
  s ??= await createTapped(d.graph, 0);
  ext = null; // 세션이 만들어지면 읽은 가중치를 놓는다
  // 가림 변형이면 참조 key 입력이 128 + P행이다 (snapref.js가 K를 그 모양으로 올린다)
  const refPad = refN && mask ? Number(s.inputMetadata?.find((m) => m.name === "ref_k_0")?.shape?.[2] ?? 144) - 128 : 0;
  Object.assign(s, { staticLat: { h, w }, refN, refPad, refTag: refN ? tag : "", refDuo: !!refN && duo, loraManifest: old.loraManifest, precision: old.precision, requested: old.requested,
    requestedWeights: old.requestedWeights, requestedPixel: old.requestedPixel, requestedSnapref: old.requestedSnapref, weights: old.weights, wnnDyn: d,
    lllite: lllite.mods, requestedLllite: llliteRequest() });
  const t1 = performance.now();
  // Spectrum 머리(특징 차원 = latent의 절반)도 그 크기로 다시
  const useSp = d.useSp && (!refN || sr.sp);
  s.spectrum = useSp ? await loadSpectrumHead(d.headUrl, d.ctx, d.io, { feat_h: h / 2, feat_w: w / 2 }) : false;
  ditSessions[key] = s;
  if (sess.dit === old) sess.dit = s;
  const t2 = performance.now();
  if (!sess.vaeWebnn) sess.vaeWebnn = await loadWebnnVae(PATHS.vae, { h, w });
  log($t("loader.webnnRebuilt", { sec: ((t1 - t0) / 1000).toFixed(1), sec2: (tRead / 1000).toFixed(1), v: useSp ? $t("loader.headTime", { sec: ((t2 - t1) / 1000).toFixed(1) }) : "", v2: sameSize ? "" : ` + VAE ${((performance.now() - t2) / 1000).toFixed(1)}s` }), "ok");
  return !refTokens || refN === refTokens;
}
// 샤드를 다시 읽는다(OPFS 캐시 또는 고른 파일). 진행은 0~0.4로 알린다 — 나머지는 세션 만들기
async function readWnnShards(d, hits, onProgress) {
  let done = 0;
  return Promise.all(
    d.shards.map(async (p) => {
      const data = await d.io.bytes(d.dir + p, () => {}, hits);
      onProgress((++done / d.shards.length) * 0.4);
      return { path: p, data };
    }),
  );
}
// 동적 WebNN 세션을 다시 만들 때 넣을 LoRA 슬롯 가중치(lora.bin). 병합(SVD)은 LoRA가 여럿이면 수십 초가 걸린다 — 참조 이미지를 켠 동안에는
// 장마다 세션을 다시 만들 수 있으므로(레퍼런스 패스용 → 타깃용) 병합한 바이트를 붙잡아 둔다(RAM을 lora.bin만큼, 약 400MB).
// LoRA를 바꾸면 모델을 다시 로드하므로 d와 함께 버려진다. 참조를 쓰지 않으면 종전대로 그때그때 만든다.
async function wnnLoraExternal(d, onFrac) {
  if (d.loraExt) {
    const e = d.loraExt;
    if (!snaprefWanted()) d.loraExt = null; // 참조를 껐다 — 이번에 쓰고 놓는다
    return e;
  }
  const e = await buildLoraExternal(d.lman, onFrac);
  if (!e.get && snaprefWanted()) d.loraExt = e; // get이 있으면 0으로 채운 것(LoRA 없음) — 붙잡을 것이 없다
  return e;
}
const withTimeout = (p, ms, msg) => {
  let timer;
  return Promise.race([p, new Promise((_, rej) => (timer = setTimeout(() => rej(new Error(msg)), ms)))]).finally(() => clearTimeout(timer));
};
// 생성용 WebNN DiT 세션과 Spectrum 머리를 내린다(ditSessions에는 내린 세션을 그대로 둔다 — 다시 만들 재료 wnnDyn을 들고 있다. released 표시).
// 돌려주는 값: 그 세션에 픽셀 헤드용 특징 출력이 붙어 있었는지.
async function releaseWebnnGen(key) {
  const old = ditSessions[key];
  for (const k of ["ditHead", "ditHeadK"]) {
    if (sess[k]) await sess[k].release().catch(() => {});
    sess[k] = null;
  }
  if (old.released) return old.hadPixel;
  old.hadPixel = old.outputNames.includes(PIXEL_FEAT);
  old.released = true;
  await old.release();
  return old.hadPixel;
}

// ── SnapRef(참조 이미지) — WebNN ──
// 이 세션의 그래프에 딸린 SnapRef용 그래프: kind "T" = 타깃용(<그래프>_srT.onnx), "Tb" = 타깃용 + 참조 가림(<그래프>_srTb.onnx, CFG > 1),
// "R" = 레퍼런스 패스용(<그래프>_srR.onnx). 끝에 가지 접미가 붙을 수 있다 — "Rs" · "Rd" · "Td" · "Tbd"(s = style, d = 두 캐릭터). 샤드는 원래 그래프의 것을 같이 쓰고,
// 전용 LoRA 가중치(.snapref_manifest.json의 bin)는 표준 경로와 같은 파일이다(PATHS.snapref.adapter 폴더). 없으면 null.
// 본체를 Spectrum 그래프로 올린 모델이면(d.useSp) 타깃용 그래프도 특징 출력이 붙은 변형(…_sp.onnx)을 먼저 찾는다(sp: true).
// tag("14-20")를 주면 그 블록만 참조를 읽는 타깃용 변형(<그래프>_srT_b14-20.onnx · _srTb_b14-20.onnx — subset_ref_blocks.py)이다. 그래프만 다르고 곁파일은 본 그래프 것을 쓴다.
async function webnnSnaprefFiles(d, kind, tag = "") {
  if (!d || !d.gUrl || !PATHS.snapref) return null;
  d.sr ??= {};
  const base = d.gUrl.replace(/\.onnx$/, `_sr${kind}.onnx`);
  if (tag) kind += "_b" + tag;
  if (d.sr[kind] !== undefined) return d.sr[kind];
  const url = d.gUrl.replace(/\.onnx$/, `_sr${kind}.onnx`);
  let r = null;
  if (await d.io.has(url)) {
    const sm = await d.io.json(base + ".snapref_manifest.json");
    const spUrl = url.replace(/\.onnx$/, "_sp.onnx"),
      sp = !kind.startsWith("R") && d.useSp && (await d.io.has(spUrl));
    // 블록 변형은 Spectrum을 쓰는 모델이면 _sp까지 있어야 쓴다 — 없으면 본 그래프로 간다(블록을 줄이려고 Spectrum을 끄지 않는다)
    if (sm && !(tag && d.useSp && !sp)) {
      // 전용 LoRA 배치가 지금 어댑터와 다르면(snaprefBins) 이 그래프는 없는 것으로 본다 — 참조 없이 생성
      const bins = await snaprefBins(sm).catch((e) => (log(e.message, "err"), null));
      if (bins) r = { graph: await d.io.bytes(sp ? spUrl : url), sp, bins };
    }
  }
  return (d.sr[kind] = r);
}
// 이 모델의 WebNN 세션에서 참조 이미지를 쓸 수 있는가(타깃용·레퍼런스 패스용 그래프가 둘 다 있다). mask = 무조건 호출이 있는 장(가림 변형이 필요)
// tag = 일부 블록만 읽는 변형이 있는가 · duo = '두 캐릭터' 변형(_srTd · _srTbd + _srRd)이 있는가
async function webnnSnaprefAvailable(key, mask = false, tag = "", duo = false) {
  const d = ditSessions[key] && ditSessions[key].wnnDyn;
  return !!((await webnnSnaprefFiles(d, (mask ? "Tb" : "T") + (duo ? "d" : ""), tag)) && (await webnnSnaprefFiles(d, duo ? "Rd" : "R")));
}
// 레퍼런스 패스용 WebNN 세션을 참조 이미지의 latent 크기로 만든다. WebNN은 세션끼리 가중치를 나누지 않으므로 생성용 세션을 먼저 내린다 —
// 돌린 뒤 호출한 쪽이 이 세션을 내리고 resizeWebnnDit로 생성용 세션을 다시 만든다(snapref.js). K/V 출력은 CPU로 받는다.
async function createWebnnRefSession(key, h, w, sfx = "", onProgress = () => {}) {
  const d = ditSessions[key].wnnDyn,
    sr = await webnnSnaprefFiles(d, "R" + sfx); // 가지가 붙은 그래프: Rs = style, Rd = 두 캐릭터(duo_ref)
  if (!sr) return null;
  await releaseWebnnGen(key);
  const hits = cacheTally();
  const ext = await readWnnShards(d, hits, onProgress);
  if (d.lman) ext.push(await wnnLoraExternal(d, (f) => onProgress(0.4, $t("loader.loraMergingProgress", { v: (f * 100) | 0 }))));
  for (const bin of sr.bins) ext.push({ path: bin.path, data: await cachedFetch(bin.url, (f) => onProgress(0.4 + f * 0.1, $t("loader.readingSnaprefAdapter")), hits) });
  logTally($t("loader.referenceModel"), hits);
  const ortW = await loadOrtWebnn();
  await onProgress(0.5, $t("loader.compiling"));
  return withTimeout(
    ortW.InferenceSession.create(sr.graph, { executionProviders: [d.ep], externalData: ext, freeDimensionOverrides: { lat_h: h, lat_w: w } }),
    WEBNN_CREATE_TIMEOUT_MS,
    $t("loader.sessionTimeoutRejected"),
  );
}

export { cachedFetch, cacheTally, clearCache, createSession, createWebnnRefSession, customFiles, ditNeedsReload, ditSessions, ensureSpectrumHead, isDitCached, loadAll, loadSnaprefRefSession, loadState, logTally, lowVramBeforeVae, lowVramReady, lowVramRestore, parkForSnapref, parkWebgpuShared, releaseWebnnGen, reloadDit, resizeWebnnDit, restoreWebgpuShared, sess, setCustomFiles, tok, webnnSnaprefAvailable };

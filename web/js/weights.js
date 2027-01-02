// 가중치 · 그래프 파일 받기: 내려받기(압축본 · 다른 곳) + 브라우저 캐시(OPFS)
import { $t, workerUrl } from "./i18n.js";
import { MODELS, PATHS } from "./config.js";
import { log, recall, remember } from "./host.js";
import { siteUrl } from "./site-url.js";

// 파일명에서 디렉터리 제거 (manifest는 베이스명으로 샤드를 참조)
const baseName = (p) => p.split("/").pop();

// 이번 로드의 캐시 통계 (로드 끝에 요약 로그 — 캐시가 비워졌는지 사용자가 알 수 있게)
const cacheStats = { hit: 0, miss: 0, downloaded: 0 };

async function fetchWithProgress(url, onProgress, opts, onData = () => {}) {
  const res = await fetch(siteUrl(url), opts);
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
    wk.postMessage({ url: siteUrl(src + PACK_SUFFIX), expected });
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
let mirrorSizes = null;
function knownSizes() {
  if (!mirrorSizes) {
    mirrorSizes = {};
    try {
      const saved = JSON.parse(recall(SIZES_KEY));
      if (saved?.mirror === PATHS.mirror) mirrorSizes = saved.sizes ?? {};
    } catch {
      /* 저장소를 못 쓰면 이 페이지에서만 기억한다 */
    }
  }
  return mirrorSizes;
}
// 파일 크기(바이트). 0 = 없음, -1 = 알 수 없음(오프라인 등)
async function remoteSize(url) {
  const mirrored = isMirrored(url);
  if (mirrored && knownSizes()[url]) return mirrorSizes[url];
  const res = await fetch(mirrored ? PATHS.mirror + url : siteUrl(url), { method: "HEAD", signal: mirrored ? AbortSignal.timeout(MIRROR_STALL_MS) : undefined }).catch(() => null);
  if (!res?.ok) return res?.status === 404 ? 0 : -1;
  const size = +res.headers.get("Content-Length") || -1;
  if (mirrored && size > 0) {
    mirrorSizes[url] = size;
    remember(SIZES_KEY, JSON.stringify({ mirror: PATHS.mirror, sizes: mirrorSizes }));
  }
  return size;
}
// 파일이 있는가. 다른 곳에 물어 답을 못 들었으면 있다고 본다 — 캐시에 있으면 그대로 쓰고, 없으면 받을 때 까닭을 알린다.
async function remoteHas(url) {
  if (isMirrored(url)) return (await remoteSize(url)) !== 0;
  const res = await fetch(siteUrl(url), { method: "HEAD" }).catch(() => null);
  return !!res?.ok;
}
// 서버의 JSON. 없으면 null
async function fetchJson(url) {
  const res = await fetch(siteUrl(url)).catch(() => null);
  return res?.ok ? res.json() : null;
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
// 캐시를 쓸 수 없는 브라우저(사생활 모드 등)로 확인됐는가 — 그러면 다시 읽을 때마다 네트워크로 받게 된다
const opfsUnavailable = () => opfsDir === false;
const cacheName = (url) => url.replace(/[^a-zA-Z0-9._-]/g, "_");

// 캐시에 있는 파일을 조각으로 읽는다 → { read(위치, 담을 배열), close() }. 통째로 받는 cachedFetch보다 네 배쯤 빠르다(1.0 → 3.9GB/s, 2027-01-02 실측).
// 워커에서만 된다. 못 열면(워커 밖 · 캐시에 없음) null
async function openCached(url) {
  try {
    const h = await (await (await getOpfs()).getFileHandle(cacheName(url))).createSyncAccessHandle({ mode: "read-only" });
    return {
      read(at, into) {
        if (h.read(into, { at }) !== into.length) throw new Error(`${baseName(url)}: short read`);
        return into;
      },
      close: () => h.close(),
    };
  } catch {
    return null;
  }
}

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

// 캐시를 브라우저의 '영구 보관'으로 요청한다(화면에서만 할 수 있어 engine.js가 부른다). 기본(best-effort) 저장소는 브라우저가 공간이 부족하면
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
    const mani = await fetchJson(url + ".manifest.json");
    if (!mani) return has(url + ".data");
    const base = url.slice(0, url.lastIndexOf("/") + 1);
    for (const s of mani.shards) if (!(await has(base + s))) return false;
    return true;
  } catch {
    return false;
  }
}

export { baseName, cacheStats, cacheTally, cachedFetch, clearCache, ensurePersistentCache, fetchJson, isDitCached, logTally, openCached, opfsUnavailable, pruneOldCache, remoteHas };

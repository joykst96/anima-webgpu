// WebNN으로 올리는 세션들: DiT · Spectrum 머리 · VAE · 참조 이미지(SnapRef)용 변형. 표준 커널(WebGPU)은 loader.js.
import { $t } from "./i18n.js";
import { PATHS } from "./config.js";
import { log, nextPaint, screen } from "./host.js";
import { buildLoraExternal, loraMergeNote, readShards, readSnaprefBins, withLllite, withLoraSlots, withPixelTap } from "./graph-parts.js";
import { llliteRequest, tokensOf } from "./lllite-state.js";
import { serverIO } from "./model-files.js";
import { LLLITE_DIM, addLllite } from "./onnx-lllite.js";
import { PIXEL_FEAT, addPixelTap } from "./onnx-tap.js";
import { HAS_WEBNN } from "./caps.js";
import { loadOrtWebnn } from "./ort.js";
import { checkPrep } from "./prep-gate.js";
import { ditMeta, ditSessions, sess } from "./sessions.js";
import { PRECISION_LABEL, settings } from "./settings.js";
import { snaprefBins, snaprefWanted } from "./snapref-state.js";
import { planWebnnStrips } from "./vae.js";
import { baseName, cacheTally, logTally } from "./weights.js";

// ── 세션 만들기 (공통) ──
// ORT Web 1.26은 브라우저가 그래프를 거부하면 create가 끝나지 않으므로 시간 제한을 둔다(ort.js loadOrtWebnn 주석).
const DIT_TIMEOUT_MS = 180000,
  SMALL_TIMEOUT_MS = 60000; // 머리 · VAE
const withTimeout = (p, ms, msg) => {
  let timer;
  return Promise.race([p, new Promise((_, rej) => (timer = setTimeout(() => rej(new Error(msg)), ms)))]).finally(() => clearTimeout(timer));
};
const DEVICE = { deviceType: "gpu", powerPreference: "high-performance" };
// ctx = 페이지가 만든 MLContext(세션끼리 GPU 텐서를 주고받을 때). 없으면 ORT가 만든다
const webnnEp = (ctx) => ({ name: "webnn", ...DEVICE, ...(ctx ? { context: ctx } : {}) });
const createContext = () => navigator.ml.createContext(DEVICE).catch(() => null);
const plain = (ext) => ext.map(({ path, data }) => ({ path, data }));

// DiT 세션. lat = 고정할 latent 크기(정적 그래프면 null) · mods = 끼울 구도 제어 모듈 · refN = 참조 토큰 수 · gpuFeat = Spectrum 특징을 GPU 텐서로 낸다
const createDit = (ortW, graph, ext, { ctx, lat, mods = [], refN = 0, gpuFeat = false }) =>
  ortW.InferenceSession.create(mods.length ? addLllite(graph, mods).graph : graph, {
    executionProviders: [webnnEp(ctx)],
    externalData: plain(ext),
    ...(gpuFeat ? { preferredOutputLocation: { spectrum_feat16: "ml-tensor" } } : {}),
    ...(lat ? { freeDimensionOverrides: { lat_h: lat.h, lat_w: lat.w, ...(mods.length ? { [LLLITE_DIM]: tokensOf(lat.h, lat.w) } : {}), ...(refN ? { ref_n: refN } : {}) } } : {}),
  });
// 픽셀 헤드용 특징 출력을 붙인 그래프(tapped)로 만들고, 브라우저가 거부하면 원래 그래프로 한 번 더 만든다 —
// WebNN 자체는 살리고 그 세션만 VAE로 디코드한다. rejected(까닭) = 그때 남길 말
const createDitTapped = (ortW, tapped, graph, ext, opts, rejected) =>
  withTimeout(
    createDit(ortW, tapped, ext, opts).catch((e) => {
      if (tapped === graph) throw e;
      console.warn(e);
      log(rejected(e.message), "err");
      return createDit(ortW, graph, ext, opts);
    }),
    DIT_TIMEOUT_MS,
    $t("loader.sessionTimeoutRejected"),
  );

// Spectrum 머리 세션. DiT·VAE와 또 다른 ORT 인스턴스("head")에 올린다. releaseDit가 sess의 다른 세션과 함께 내린다.
//   sess.ditHead  : 특징(fp32, CPU에서 예측해 올림), timesteps → v_pred
//   sess.ditHeadK : feat0..K-1(fp16, 본체가 낸 GPU 텐서 그대로), coef[K], timesteps → v_pred — 가중합까지 GPU에서(<머리>k.onnx).
//                   본체와 같은 MLContext(ctx)여야 텐서를 넘길 수 있다. 없거나 못 올리면 ditHead(CPU 경로)만 쓴다.
// 돌려주는 값: false(Spectrum 불가) | { gpu: 가중합 머리를 쓸 수 있는지 }
async function loadSpectrumHead(headUrl, ctx, io, dims) {
  // dims: 동적 머리면 특징 차원 {feat_h, feat_w}(= latent의 절반)를 고정한다
  const create = (ortW, graph, data, ep) =>
    withTimeout(
      ortW.InferenceSession.create(graph, { executionProviders: [ep], externalData: [{ path: baseName(headUrl) + ".data", data }], ...(dims ? { freeDimensionOverrides: dims } : {}) }),
      SMALL_TIMEOUT_MS,
      $t("loader.sessionTimeout"),
    );
  try {
    const hits = cacheTally(),
      read = (u) => io.bytes(u, undefined, hits);
    const [graph, data] = await Promise.all([read(headUrl), read(headUrl + ".data")]);
    const ortW = await loadOrtWebnn("head");
    sess.ditHead = await create(ortW, graph, data, webnnEp());
    sess.ditHeadK = null;
    const kUrl = headUrl.replace(/\.onnx$/, "k.onnx");
    if (ctx && (await io.has(kUrl))) {
      try {
        const hk = await create(ortW, await read(kUrl), data, webnnEp(ctx));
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

// ── VAE ──
// <vae>_wnn16.onnx = 같은 동적 그래프를 fp16 계산으로 바꾼 것(export/webnn/vae_fp16.py all latent — build_webnn.bat). 가중치는 원본 .data(fp32)를 그대로 쓰고
// ORT가 세션 생성 때 fp16으로 접는다 → 추가 다운로드는 그래프 0.8MB뿐. WebNN은 정적 shape만 받아 freeDimensionOverrides로 크기를 고정한다.
// 1024² 실측(2026-11-13, RTX 5070 Ti, Chrome 157 플래그): WebGPU fp32 742ms·일시 VRAM +7~8GB → WebNN fp16 111ms. fp32 대비 PSNR 67.7dB.
// 실패하면 null → vae.js가 기존 WebGPU 경로로 디코드한다. DiT와 다른 ORT 인스턴스("vae")에 올린다(ort.js loadOrtWebnn 주석).
//
// 분할 그래프(<vae>_head_wnn16.onnx · <vae>_tail_wnn16.onnx = split_vae.py 산출물을 같은 방법으로 바꾼 것)가 있으면 head 한 번 + tail 띠로 돌린다.
// DirectML은 첫 실행 때 잡은 버퍼를 세션이 살아 있는 동안 놓지 않아, 통째로 돌리면 1024²에서 4.3GB가 계속 잡혀 있다.
// 띠 4개면 2.3GB, 시간은 0.11 → 약 0.25초, fp32 대비 오차는 같다(2027-01-01 실측). 분할 그래프가 없으면 종전대로 _wnn16 하나로 한 번에.
async function loadWebnnVae(url, lat) {
  const file = (sfx) => url.replace(/\.onnx$/, sfx + "_wnn16.onnx"),
    split = [file("_head"), file("_tail")];
  const made = [];
  try {
    const strips = (await Promise.all(split.map(serverIO.has))).every(Boolean) ? planWebnnStrips(lat.h, lat.w) : null;
    if (!strips && !(await serverIO.has(file("")))) {
      log($t("loader.vaeWebnnNoGraph"), "dim");
      return null;
    }
    const hits = cacheTally();
    const [data, ...graphs] = await Promise.all([url + ".data", ...(strips ? split : [file("")])].map((u) => serverIO.bytes(u, undefined, hits)));
    logTally("vae (WebNN)", hits);
    const ortW = await loadOrtWebnn("vae");
    const create = async (graph, h) => {
      const s = await withTimeout(
        ortW.InferenceSession.create(graph, {
          executionProviders: [webnnEp()],
          externalData: [{ path: baseName(url) + ".data", data }],
          freeDimensionOverrides: { lat_h: h, lat_w: lat.w },
        }),
        SMALL_TIMEOUT_MS,
        $t("loader.sessionTimeout"),
      );
      made.push(s);
      return s;
    };
    let s = await create(graphs[0], lat.h);
    if (strips) {
      const head = s,
        tail = await create(graphs[1], strips[0][3] - strips[0][2]); // 띠 높이는 모두 같다
      s = { head, tail, strips, release: () => Promise.all([head.release(), tail.release()]) };
    }
    s.lat = { ...lat };
    log($t("loader.vaeWebnnOk", { v: lat.w * 8, v2: lat.h * 8 }) + (strips?.length > 1 ? $t("loader.vaeWebnnStrips", { n: strips.length }) : ""), "ok");
    return s;
  } catch (e) {
    made.forEach((s) => s.release().catch(() => {}));
    console.error(e);
    log($t("loader.vaeWebnnUnavailable", { error: e.message }), "err");
    return null;
  }
}

// ── DiT (고급 옵션 'WebNN') ──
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

// 불러올 때 세션을 만들 latent 크기 = 화면에서 고른 크기. 1024²로 고정해 두면 다른 크기를 쓸 때 첫 장에서 세션을 한 번 더 만든다(약 10초).
// 생성할 수 없는 값(queue.js enqueueGenerate의 규칙)이거나 프리셋보다 큰 크기면 1024² — 큰 크기에서 실패해 불러오기까지 막히지 않게(그 크기는 장을 시작할 때 만든다).
const WEBNN_LOAD_MAX_PX = 1280 * 1280;
function webnnLoadLat() {
  const { width: w, height: h } = screen();
  const ok = w % 16 === 0 && h % 16 === 0 && Math.min(w, h) >= 384 && Math.max(w, h) <= 2048 && w * h <= WEBNN_LOAD_MAX_PX;
  return ok ? { h: h / 8, w: w / 8 } : { h: 128, w: 128 };
}

// 올릴 그래프 고르기: 동적(int8을 골랐으면 _wnndr 먼저, 그다음 _wnnd) → 정적(_wnn1024). 각각 NegPip판이 있으면 그것을 —
// 이름 뒤 k(새 형태의 별칭, model-files.js ditGraphNames 설명) → n(새로 빌드한 것이면 새 형태, 예전 것이면 옛 형태) → NegPip 입력이 없는 그래프.
// 서버가 .onnx를 immutable로 캐시시키므로 바뀐 그래프는 새 이름이다.
async function pickWebnnGraph(name, url, io) {
  const g = (sfx) => url.replace(/\.onnx$/, sfx + ".onnx");
  const pick = async (sfx) => {
    for (const s of [sfx + "k", sfx + "n", sfx]) if (await io.has(g(s))) return g(s);
    return null;
  };
  let gUrl;
  if (settings.webnnWeights === "int8") {
    if ((gUrl = await pick("_wnndr"))) return { gUrl, weights: "int8", isDyn: true };
    log($t("loader.webnnNoInt8Graph", { name, where: io.where }), "dim");
  }
  if ((gUrl = await pick("_wnnd"))) return { gUrl, weights: "fp16", isDyn: true };
  return { gUrl: await pick("_wnn1024"), weights: "fp16", isDyn: false }; // 동적 그래프가 없는 이전 빌드 — 정적 1024²
}

// url = 그래프의 원래 이름(model-files.js ditBase), io = 파일을 얻는 곳, loras = 넣을 LoRA들
async function loadWebnnDit(name, url, onProgress, io, loras) {
  const fallback = (why) => {
    log($t("loader.webnnUnavailable", { why, standard: PRECISION_LABEL.standard }), "err");
    return null;
  };
  if (!HAS_WEBNN) return fallback($t("loader.webnnMissingInBrowser"));
  const isSlot = url.includes("_q8a4fnLs"); // LoRA 장착 → 슬롯 그래프
  const { gUrl, weights, isDyn } = await pickWebnnGraph(name, url, io);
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
    const ext = await readShards(io, gUrl, mani.shards, hits, (f) => onProgress(0.05 + f * 0.85));
    logTally(name, hits);
    const loraExt = lman ? await buildLoraExternal(graph, lman, loras, (f) => onProgress(0.9, loraMergeNote(f))) : null;
    if (loraExt) ext.push(loraExt);
    const slotted = withLoraSlots(graph, lman, loraExt); // 기억해 두는 것(wnnDyn.graph)은 받은 그대로다 — 다시 만들 때 그때의 배치로 고친다
    // 구도 제어는 형상이 고정되는 동적 그래프에만 끼운다(정적 그래프는 이전 빌드). 특징 출력을 붙인 그래프에도 같은 가중치를 쓴다
    const lllite = isDyn ? await withLllite(name, slotted, (f) => onProgress(0.9, $t("loader.readingLllite", { v: (f * 100) | 0 }))) : { ext: [], mods: [] };
    ext.push(...lllite.ext);
    const ortW = await loadOrtWebnn();
    const lat = isDyn ? webnnLoadLat() : null; // 읽는 동안 화면에서 바꾼 크기까지 반영되게 만들기 직전에 읽는다
    log($t("loader.webnnCompiling", { name }), "dim");
    onProgress(0.9, $t("loader.compiling"));
    await nextPaint(); // 바로 뒤에 메인 스레드가 몇 초 막힌다 — 문구가 먼저 그려지게
    // Spectrum용 본체는 MLContext를 직접 만들어 넘기고 특징(fp16)을 GPU 텐서로 내게 한다 — 같은 컨텍스트의 가중합 머리에 그대로 넣기 위해.
    // (안 읽는 출력은 비용이 없다. 컨텍스트를 못 만들면 특징을 CPU로 읽는 경로만 쓴다.)
    const ctx = useSp ? await createContext() : null;
    // 픽셀 헤드(옵션)의 특징 출력은 동적 그래프에만 붙인다(정적 그래프는 latent 크기를 세션을 만든 뒤에야 안다 — 이전 빌드, VAE로 디코드).
    const tapped = isDyn ? withPixelTap(name, slotted, [lat.h / 2, lat.w / 2]) : slotted;
    const s = await createDitTapped(ortW, tapped, slotted, ext, { ctx, lat, mods: lllite.mods, gpuFeat: !!ctx }, (error) => $t("loader.webnnPixelTapRejected", { name, error }));
    const shape = s.inputMetadata?.find((m) => m.name === "latent")?.shape;
    s.staticLat = lat ?? { h: Number(shape?.[3] ?? 128), w: Number(shape?.[4] ?? 128) }; // 세션이 받는 latent 크기
    // 다시 만들 때 필요한 것만 기억한다. 가중치(ext)는 들고 있지 않고 해상도를 바꿀 때 OPFS 캐시에서 다시 읽는다 — 생성 중 RAM을 정적 그래프와 같게
    // gUrl = 고른 그래프의 주소(Spectrum 출력을 붙이기 전) — SnapRef용 그래프(<gUrl>_srT·_srR)를 찾는 데 쓴다(webnnSnaprefFiles)
    // loraExt: 병합한 LoRA 가중치 — 참조 이미지를 켠 동안만 붙잡아 둔다(webnnLoraExternal)
    if (isDyn) s.wnnDyn = { graph, gUrl, shards: mani.shards, lman, loras, ctx, useSp, headUrl, io, loraExt: loraExt && !loraExt.get && snaprefWanted() ? loraExt : null };
    s.lllite = lllite.mods;
    s.loraManifest = lman;
    s.precision = "webnn";
    s.snaprefKind = ""; // 참조용 그래프는 참조를 쓰는 장에서 올린다
    s.weights = weights; // "fp16" | "int8"(ConvRot) — 실제로 올린 가중치 (메타데이터·고급 옵션 표시)
    s.spectrum = useSp ? await loadSpectrumHead(headUrl, ctx, io, lat && { feat_h: lat.h / 2, feat_w: lat.w / 2 }) : false; // 머리를 못 올리면 Spectrum만 못 쓴다
    onProgress(1);
    log(`${name} OK (WebNN · ${weights === "int8" ? "int8 ConvRot" : "fp16"} · ${isDyn ? $t("loader.anyResolutionNow") : ""}${s.staticLat.w * 8}×${s.staticLat.h * 8}${isDyn ? "" : $t("loader.onlySuffix")}${s.spectrum ? $t("loader.spectrumAvailable") : ""})`, "ok");
    return s;
  } catch (e) {
    console.error(e);
    return fallback(e.message);
  }
}

// ── 동적 세션 다시 만들기 ──
// 다시 만들 때 넣을 가중치: 샤드(OPFS 캐시 또는 고른 파일에서 전부 동시에) + LoRA. 진행은 0~0.4로 알린다 — 나머지는 세션 만들기
async function readWebnnWeights(d, hits, onProgress) {
  const ext = await readShards(d.io, d.gUrl, d.shards, hits, (f) => onProgress(f * 0.4), d.shards.length);
  if (d.lman) ext.push(await webnnLoraExternal(d, (f) => onProgress(0.4, loraMergeNote(f))));
  return ext;
}
const loraIn = (ext, d) => ext.find((e) => e.path === d.lman?.bin); // 그 가운데 LoRA
// 동적 WebNN 세션을 다시 만들 때 넣을 LoRA 슬롯 가중치(lora.bin). 만드는 데 보통 1초 안팎이지만, 랭크 합이 128을 넘어 줄여야 하면 몇 분까지 걸린다 — 참조 이미지를 켠 동안에는
// 장마다 세션을 다시 만들 수 있으므로(레퍼런스 패스용 → 타깃용) 병합한 바이트를 붙잡아 둔다(RAM을 lora.bin만큼, 많으면 약 1.1GB).
// LoRA를 바꾸면 모델을 다시 로드하므로 d와 함께 버려진다. 참조를 쓰지 않으면 종전대로 그때그때 만든다.
async function webnnLoraExternal(d, onFrac) {
  if (d.loraExt) {
    const e = d.loraExt;
    if (!snaprefWanted()) d.loraExt = null; // 참조를 껐다 — 이번에 쓰고 놓는다
    return e;
  }
  const e = await buildLoraExternal(d.graph, d.lman, d.loras, onFrac);
  if (!e.get && snaprefWanted()) d.loraExt = e; // get이 있으면 0으로 채운 것(LoRA 없음) — 붙잡을 것이 없다
  return e;
}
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
async function resizeWebnnDit(key, h, w, { refTokens = 0, mask = false, tag = "", duo = false, onProgress = () => {} } = {}) {
  const old = ditSessions[key], d = old?.wnnDyn, lat = { h, w };
  if (!d) return false;
  const sr = refTokens ? await webnnSnaprefFiles(d, targetKind(mask, duo), tag) : null;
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
  let ext = await readWebnnWeights(d, hits, onProgress);
  // 구도 제어: 지금 켜진 칸에 맞춘다(그래프와 가중치는 createDit에서 끼운다)
  const slotted = (g) => withLoraSlots(g, d.lman, loraIn(ext, d));
  const requestedLllite = llliteRequest(); // 만드는 동안 화면에서 켠 칸을 끼웠다고 적지 않게 여기서 읽는다
  const lllite = await withLllite($t("loader.genSession"), slotted(d.graph));
  ext.push(...lllite.ext);
  const tRead = performance.now() - tr;
  await checkPrep(); // 세션 만들기(약 10초)는 도중에 멈출 수 없다
  const ortW = await loadOrtWebnn();
  // 참조 K/V를 GPU 텐서(MLTensor)로 넘기려면 세션이 페이지가 만든 MLContext 위에 있어야 한다. 못 만들면 CPU 텐서로 넘긴다(snapref.js).
  if (sr && !d.ctx) d.ctx = await createContext();
  // graph는 받은 그대로(특징 출력 없음)다. 붙인 그래프가 거부되면 원래 그래프로 — 그 크기에서는 VAE로 디코드한다.
  const create = async (raw, extra, refN, sp) => {
    await onProgress(0.4, $t("loader.compiling"));
    const graph = slotted(raw);
    const tapped = (hadPixel && addPixelTap(graph, { featHW: [h / 2, w / 2] })) || graph;
    return createDitTapped(ortW, tapped, graph, extra ? [...ext, ...extra] : ext, { ctx: d.ctx, lat, mods: lllite.mods, refN, gpuFeat: !!(d.ctx && sp) }, (error) => $t("loader.resizePixelTapRejected", { error }));
  };
  let s = null,
    refN = 0;
  if (sr) {
    try {
      const bins = await readSnaprefBins(sr.bins, hits); // tgt 가중치(+ duo_tgt 가지)
      s = await create(sr.graph, bins, refTokens, d.useSp && sr.sp);
      refN = refTokens;
    } catch (e) {
      console.error(e);
      log($t("loader.snaprefTargetFailed", { error: e.message }), "err");
    }
  }
  logTally($t("loader.genSession"), hits);
  s ??= await create(d.graph, null, 0, d.useSp);
  ext = null; // 세션이 만들어지면 읽은 가중치를 놓는다
  // 가림 변형이면 참조 key 입력이 128 + P행이다 (snapref.js가 K를 그 모양으로 올린다)
  const refPad = refN && mask ? Number(s.inputMetadata?.find((m) => m.name === "ref_k_0")?.shape?.[2] ?? 144) - 128 : 0;
  Object.assign(s, ditMeta(old), { staticLat: lat, refN, refPad, refTag: refN ? tag : "", refDuo: !!refN && duo, wnnDyn: d, lllite: lllite.mods, requestedLllite });
  const t1 = performance.now();
  // Spectrum 머리(특징 차원 = latent의 절반)도 그 크기로 다시
  const useSp = d.useSp && (!refN || sr.sp);
  s.spectrum = useSp ? await loadSpectrumHead(d.headUrl, d.ctx, d.io, { feat_h: h / 2, feat_w: w / 2 }) : false;
  ditSessions[key] = s;
  if (sess.dit === old) sess.dit = s;
  const t2 = performance.now();
  if (!sess.vaeWebnn) sess.vaeWebnn = await loadWebnnVae(PATHS.vae, lat);
  log($t("loader.webnnRebuilt", { sec: ((t1 - t0) / 1000).toFixed(1), sec2: (tRead / 1000).toFixed(1), v: useSp ? $t("loader.headTime", { sec: ((t2 - t1) / 1000).toFixed(1) }) : "", v2: sameSize ? "" : ` + VAE ${((performance.now() - t2) / 1000).toFixed(1)}s` }), "ok");
  return !refTokens || refN === refTokens;
}

// ── SnapRef(참조 이미지) ──
const targetKind = (mask, duo) => (mask ? "Tb" : "T") + (duo ? "d" : "");
// 이 세션의 그래프에 딸린 SnapRef용 그래프: kind "T" = 타깃용(<그래프>_srT.onnx), "Tb" = 타깃용 + 참조 가림(<그래프>_srTb.onnx, CFG > 1),
// "R" = 레퍼런스 패스용(<그래프>_srR.onnx). 끝에 가지 접미가 붙을 수 있다 — "Rs" · "Rd" · "Td" · "Tbd"(s = style, d = 두 캐릭터). 샤드는 원래 그래프의 것을 같이 쓰고,
// 전용 LoRA 가중치(.snapref_manifest.json의 bin)는 표준 경로와 같은 파일이다(PATHS.snapref.adapter 폴더). 없으면 null.
// 본체를 Spectrum 그래프로 올린 모델이면(d.useSp) 타깃용 그래프도 특징 출력이 붙은 변형(…_sp.onnx)을 먼저 찾는다(sp: true).
// tag("14-20")를 주면 그 블록만 참조를 읽는 타깃용 변형(<그래프>_srT_b14-20.onnx · _srTb_b14-20.onnx — subset_ref_blocks.py)이다. 그래프만 다르고 곁파일은 본 그래프 것을 쓴다.
async function webnnSnaprefFiles(d, kind, tag = "") {
  if (!d || !PATHS.snapref) return null;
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
  const d = ditSessions[key]?.wnnDyn;
  return !!((await webnnSnaprefFiles(d, targetKind(mask, duo), tag)) && (await webnnSnaprefFiles(d, duo ? "Rd" : "R")));
}
// 레퍼런스 패스용 WebNN 세션을 참조 이미지의 latent 크기로 만든다. WebNN은 세션끼리 가중치를 나누지 않으므로 생성용 세션을 먼저 내린다 —
// 돌린 뒤 호출한 쪽이 이 세션을 내리고 resizeWebnnDit로 생성용 세션을 다시 만든다(snapref.js). K/V 출력은 CPU로 받는다.
async function createWebnnRefSession(key, lat, sfx = "", onProgress = () => {}) {
  const d = ditSessions[key].wnnDyn,
    sr = await webnnSnaprefFiles(d, "R" + sfx); // 가지가 붙은 그래프: Rs = style, Rd = 두 캐릭터(duo_ref)
  if (!sr) return null;
  await releaseWebnnGen(key);
  const hits = cacheTally();
  const ext = await readWebnnWeights(d, hits, onProgress);
  ext.push(...(await readSnaprefBins(sr.bins, hits, (f) => onProgress(0.4 + f * 0.1, $t("loader.readingSnaprefAdapter")))));
  logTally($t("loader.referenceModel"), hits);
  await checkPrep();
  const ortW = await loadOrtWebnn();
  await onProgress(0.5, $t("loader.compiling"));
  const s = await withTimeout(createDit(ortW, withLoraSlots(sr.graph, d.lman, loraIn(ext, d)), ext, { lat }), DIT_TIMEOUT_MS, $t("loader.sessionTimeoutRejected"));
  return Object.assign(s, { loras: ditSessions[key].loras });
}

export { createWebnnRefSession, loadWebnnDit, loadWebnnVae, releaseWebnnGen, resizeWebnnDit, webnnSnaprefAvailable };

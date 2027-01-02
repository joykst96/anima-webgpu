// DiT 세션을 만들 재료: 가중치 샤드 · LoRA · 참조 이미지용 가중치 · 그래프에 덧붙이는 출력(Spectrum · 픽셀 헤드)과 구도 제어 모듈.
// 표준 커널(loader.js)과 WebNN(webnn-dit.js)이 같이 쓴다. 외부 가중치는 [{ path, data, get }]로 모은다(get — sessions.js createSession, 샤드에는 open도 — lora-bake.js).
import { $t } from "./i18n.js";
import { PATHS } from "./config.js";
import { log } from "./host.js";
import { buildLoraBinAsync, lora } from "./lora.js";
import { llliteWanted } from "./lllite-state.js";
import { addLllite, binName } from "./onnx-lllite.js";
import { canSizeLora, sizeLoraSlots } from "./onnx-lora.js";
import { addPixelTap, addSpectrumTap } from "./onnx-tap.js";
import { f16ToF32 } from "./ort.js";
import { settings } from "./settings.js";
import { snaprefBins } from "./snapref-state.js";
import { baseName, cachedFetch, fetchJson } from "./weights.js";

const SHARD_PARALLEL = 3; // 샤드 동시 다운로드 수
// base의 샤드들을 parallel개씩 동시에 읽는다. onProgress = 샤드별 진척의 평균(0~1)
async function readShards(io, base, shards, hits, onProgress, parallel = SHARD_PARALLEL) {
  const dir = base.slice(0, base.lastIndexOf("/") + 1),
    n = shards.length,
    ext = new Array(n),
    frac = new Array(n).fill(0);
  let next = 0;
  const report = (i, f) => {
    frac[i] = f;
    onProgress(frac.reduce((a, b) => a + b, 0) / n);
  };
  const worker = async () => {
    for (let i; (i = next++) < n; ) {
      const url = dir + shards[i];
      ext[i] = { path: baseName(url), data: await io.bytes(url, (f) => report(i, f), hits), get: () => io.bytes(url, undefined, true), open: () => io.open?.(url) };
      report(i, 1);
    }
  };
  await Promise.all(Array.from({ length: Math.min(parallel, n) }, worker));
  return ext;
}

// LoRA 슬롯 그래프의 외부 데이터(lora.bin): 장착된 LoRA를 슬롯에 넣을 모양으로 변환한다(Worker). 표준(WebGPU)·WebNN 슬롯 그래프가 같은 구조다.
// 슬롯은 붙인 LoRA의 실제 랭크에 맞춘다 — 돌려주는 layout으로 그래프도 고쳐야 한다(withLoraSlots). 안 쓰는 슬롯은 그래프에서 빠지므로
// LoRA가 없으면 가중치도 없다. 그래프의 구조를 알아보지 못하면(layout 없음) 원래 크기(랭크 48)로 채운다.
// loras: 넣을 LoRA들(lora.js activeLoras의 모양)
// onFrac: 병합 진행을 어디에 보일지. 안 주면 상단 바(모델 로드 중의 종전 표시).
async function buildLoraExternal(graph, lman, loras, onFrac) {
  const sized = canSizeLora(graph, lman);
  if (!loras.length) {
    const total = sized ? 0 : lman.entries.reduce((m, e) => Math.max(m, e.B.offset + lman.rank * e.N * 4), 0);
    const zeros = async () => new Uint8Array(total); // 제로 = LoRA 없음 (다운로드 0)
    return { path: lman.bin, data: await zeros(), get: zeros, layout: sized ? {} : null };
  }
  log($t("loader.loraMergeWorker", { n: loras.length }), "dim");
  const { bytes, layout, report } = await buildLoraBinAsync(lman, loras, sized, onFrac);
  lora.lastReport = $t("loader.loraReportApplied", { n: loras.length, applied: report.applied, total: report.total, x: report.notes ? ` (${report.notes})` : "" });
  log(lora.lastReport, report.applied ? "ok" : "err");
  return { path: lman.bin, data: bytes, layout };
}
// 그래프의 슬롯을 loraExt(buildLoraExternal의 결과)의 배치로 고친다
function withLoraSlots(graph, lman, loraExt) {
  if (!loraExt?.layout) return graph;
  const out = sizeLoraSlots(graph, lman, loraExt.layout);
  if (!out) throw new Error("LoRA slot layout"); // 같은 모델의 다른 그래프(참조 이미지용)만 구조가 다를 때 — 슬롯과 가중치가 어긋난 채로 올리지 않는다
  return out;
}
const loraMergeNote = (f) => $t("loader.loraMergingProgress", { v: (f * 100) | 0 });

// SnapRef 전용 LoRA 가중치. bins = snaprefBins(그래프 옆의 .snapref_manifest.json) — 파일은 모델과 무관하게 서버의 어댑터 폴더(PATHS.snapref.adapter)에 있다
async function readSnaprefBins(bins, hits, onProgress = () => {}) {
  const ext = [];
  for (const { path, url } of bins) ext.push({ path, data: await cachedFetch(url, onProgress, hits), get: () => cachedFetch(url, () => {}, true) });
  return ext;
}
async function snaprefExternal(io, base, hits, onProgress) {
  const sm = await io.json(base + ".snapref_manifest.json");
  if (!sm) throw new Error($t("loader.snaprefSideFileMissing", { smName: baseName(base) + ".snapref_manifest.json" }));
  return readSnaprefBins(await snaprefBins(sm), hits, onProgress);
}

// Spectrum(표준 커널): DiT 그래프 바이트에 특징 출력 spectrum_feat를 붙인다(onnx-tap.js — 다른 출력의 값은 그대로).
// 설정과 무관하게 붙인다 — 읽어 오지 않으면 값도 시간도 그대로이고(큐가 v_pred만 받는다), 옵션을 나중에 켜도 모델을 다시 올릴 필요가 없다.
// 구조를 못 찾으면 받은 그래프 그대로다(그 모델은 Spectrum을 못 쓴다). WebNN은 서버의 <그래프>_sp.onnx를 쓴다(webnn-dit.js).
function withSpectrumTap(graph) {
  try {
    return addSpectrumTap(graph) ?? graph;
  } catch (e) {
    console.warn(e);
    return graph;
  }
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
      const info = await fetchJson(`${PATHS.lllite}${m.model}.json`);
      if (!info) throw new Error($t("loader.llliteJsonMissing", { model: m.model }));
      mods.push({ ...info, ...m });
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

export { buildLoraExternal, loraMergeNote, readShards, readSnaprefBins, snaprefExternal, withLllite, withLoraSlots, withPixelTap, withSpectrumTap };

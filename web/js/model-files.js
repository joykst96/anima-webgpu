// 모델의 파일이 어디에 어떤 이름으로 있는가: 서버(config.js의 경로) 또는 사용자가 고른 폴더(사용자 설정 모델). 파일 이름 규칙은 둘이 같다.
import { $t } from "./i18n.js";
import { MODELS } from "./config.js";
import { HAS_JSPI } from "./caps.js";
import { MAX_RANK } from "./lora-plan.js";
import { lora } from "./lora.js";
import { settings } from "./settings.js";
import { baseName, cachedFetch, fetchJson, openCached, opfsUnavailable, remoteHas } from "./weights.js";

// ── 사용자 설정 모델: 직접 고른 파일들 ──
let customFiles = new Map(); // 지금 고른 파일들: 파일명 → File
let customVersion = 0;
// 파일 선택을 바꾼다. 상주 중인 사용자 모델은 다음 로드 때 다시 올린다(customVersion).
// 목록을 고치지 않고 새로 만든다 — 상주 모델은 자기를 올린 목록을 계속 들고 있다(customIO).
function setCustomFiles(fileList) {
  customFiles = new Map(Array.from(fileList, (f) => [f.name, f]));
  customVersion++;
  return customStem();
}
const customFilesVersion = () => customVersion;
const firstCustomGraph = (files = customFiles) => [...files.keys()].find((n) => n.endsWith(".onnx")) ?? null;
// 변환 페이지(web/convert/) 결과처럼 '<stem>_q8a4fns.onnx' 묶음이면 그 stem (예: animav10_dit_turbo32)
function customStem(files = customFiles) {
  const stems = [...new Set([...files.keys()].map((n) => /^(.*)_q8a4fns(?:_k)?\.onnx$/.exec(n)?.[1]).filter(Boolean))];
  if (stems.length > 1) throw new Error($t("loader.oneModelOnly", { v: stems.join(", ") }));
  return stems[0] ?? null;
}

// ── 파일을 얻는 곳 ──
// 서버 모델은 주소로 받아 OPFS에 캐시하고, 사용자 설정 모델은 고른 파일을 이름으로 바로 읽는다(네트워크 · 캐시를 쓰지 않는다).
//   has(이름) · json(이름) → 없으면 null · bytes(이름, 진행, hits — weights.js cachedFetch) · open(이름): 조각으로 읽기(서버 모델만) · where: 문구에 넣을 말("서버에" · "선택한 폴더에")
const serverIO = {
  where: $t("loader.onServer"),
  has: remoteHas,
  json: fetchJson,
  bytes: (u, onProgress = () => {}, hits = false) => cachedFetch(u, onProgress, hits),
  open: openCached,
};
// 사용자 설정 모델은 그때 고른 파일 목록(files)에 묶인다. 상주 모델을 내렸다 다시 올리거나(저VRAM · 참조 이미지 · 인페인트) 곁 그래프를 나중에 읽을 때
// 그사이 바꾼 선택의 파일이 섞이지 않게 — 변환 결과는 모델이 달라도 파일 이름과 크기가 같아 섞여도 오류가 나지 않는다.
const customIO = (files) => {
  const read = async (n) => {
    const f = files.get(baseName(n));
    if (!f) throw new Error($t("loader.shardMissing", { sName: baseName(n) }));
    return new Uint8Array(await f.arrayBuffer());
  };
  return {
    files,
    where: $t("loader.inChosenFolder"),
    has: async (n) => files.has(baseName(n)),
    json: async (n) => (files.has(baseName(n)) ? JSON.parse(new TextDecoder().decode(await read(n))) : null),
    bytes: async (n, onProgress = () => {}) => {
      const b = await read(n);
      onProgress(1);
      return b;
    },
  };
};
// 지금 고른 것으로 새로 올릴 때 쓴다. 이미 올라온 모델의 파일은 그 세션의 io(loader.js loadDit)로 읽는다
const ioFor = (key) => (key === "custom" ? customIO(customFiles) : serverIO);

// ── DiT 그래프 고르기 ──
// 그래프 하나(<…>.onnx)를 실제로 받을 파일 이름의 후보들, 앞의 것부터 찾는다.
//   fast = '빠르게'(블록 내부 fp16, fp16_zones.py): <…>_k_f16 → <…>_f16      아니면 '표준': <…>_k → <…>
// 이름 끝의 _k는 2026-12-01에 바뀐 그래프(NegPip 입력이 context_v — export/add_negpip.py, 패딩 압축 입력 없음)의 별칭이다.
// 서버가 .onnx를 1년 immutable로 캐시시켜 같은 이름으로 바꿔 올릴 수 없어서 붙였다(export/migrate_negpip.py). 새로 빌드한 모델은
// 별칭 없이 원래 이름이 곧 새 형태다. 원래 이름의 그래프가 옛 형태면(부호 입력 negpip_mask · 패딩 압축 입력) NegPip 없이 돈다(dit-feed.js).
// 가중치 샤드와 곁파일(.manifest.json 등)은 늘 원래 이름으로 찾는다.
const ditGraphNames = (u, fast) => (fast ? ["_k_f16", "_f16"] : ["_k", ""]).map((sfx) => u.replace(/\.onnx$/, sfx + ".onnx"));
async function pickDitGraph(io, base, fast) {
  for (const u of ditGraphNames(base, fast)) if (await io.has(u)) return u;
  return null;
}

const hasLora = () => lora.items.some((i) => i.src);
// LoRA를 붙이는 방법은 둘이다.
//   슬롯(onnx-lora.js)         LoRA 하나, 랭크 128 이하. 값을 그대로 쓰고(다시 반올림하지 않는다) 강도가 그래프 입력이라 바로 바뀐다. WebNN은 늘 이쪽이다
//   가중치에 합치기(lora-bake.js) 여러 개이거나 랭크가 128을 넘을 때. 슬롯 없는 그래프를 쓴다
// 합치려면 원본 가중치를 다시 읽어야 한다 — 모델 캐시를 쓸 수 없는 브라우저에서는 그때마다 내려받게 되므로 슬롯으로 한다.
// ?lorabake=0: 늘 슬롯으로(두 방법을 견줄 때). 합치지 못한 적이 있으면 이 페이지에서는 더 시도하지 않는다(loraBake.failed)
const loraBake = { failed: new URLSearchParams(location.search).get("lorabake") === "0" };
function bakesLora(key) {
  const on = lora.items.filter((i) => i.src);
  return (on.length > 1 || on[0]?.src.rank > MAX_RANK) && settings.precision !== "webnn" && HAS_JSPI && !loraBake.failed && (key === "custom" || !opfsUnavailable());
}
const usesSlots = (key) => hasLora() && !bakesLora(key);
// 슬롯 그래프의 원래 이름(없으면 null). 슬롯 목록(….lora_manifest.json)이 그 옆에 있다
function slotBase(key, io) {
  if (key !== "custom") return MODELS[key].ditLora ?? null;
  const stem = customStem(io.files);
  return stem && `${stem}_q8a4fnLs.onnx`;
}
// 이 모델·LoRA 상태에서 쓸 DiT 그래프의 원래 이름. 슬롯을 쓰면 슬롯 그래프(…_q8a4fnLs) — 샤드는 같은 파일이라 추가 다운로드가 없고,
// 안 쓰면 슬롯 디스패치 오버헤드가 없는 그래프다. 사용자 모델이 변환 묶음이 아니면(그냥 .onnx) null.
function ditBase(key, io) {
  if (key !== "custom") return (usesSlots(key) && MODELS[key].ditLora) || MODELS[key].dit;
  const stem = customStem(io.files);
  return stem && `${stem}${usesSlots(key) ? "_q8a4fnLs" : "_q8a4fns"}.onnx`;
}
// 표준 커널로 올릴 그래프의 원래 이름(샤드 · 곁파일 이름의 기준). 없으면 null.
// sr = 참조 이미지(SnapRef)용 그래프: "T" · "Td" 타깃용(<그래프>_srT · _srTd) / "R" · "Rs" · "Rd" 레퍼런스 패스용(<그래프>_srR · _srRs · _srRd).
//   사용자 모델은 변환 페이지에서 '참조 이미지용 그래프도 만들기'를 켠 묶음에만 있다.
async function standardBase(key, io, sr = "") {
  const withSr = (b) => (sr ? b.replace(/\.onnx$/, `_sr${sr}.onnx`) : b);
  let base = ditBase(key, io);
  if (key === "custom") {
    if (!base) return sr ? null : firstCustomGraph(io.files); // 묶음이 아니면 고른 .onnx 그대로
    if (usesSlots(key) && !(await pickDitGraph(io, base, false))) base = base.replace("_q8a4fnLs", "_q8a4fns"); // 슬롯 그래프가 없는 묶음
    return !sr || (await pickDitGraph(io, withSr(base), false)) ? withSr(base) : null;
  }
  return !sr || (await io.has(withSr(base))) ? withSr(base) : null;
}
// Spectrum 머리(<dit>_q8a4fns_wnnd_head.onnx): 슬롯 · 참조 이미지용 그래프도 그 모델의 머리 하나를 같이 쓴다. 이름 규칙을 따르지 않는 그래프면 null
const spectrumHeadFor = (base) => (/_q8a4fnL?s(_srTd?)?\.onnx$/.test(base) ? base.replace(/_q8a4fnL?s(_srTd?)?\.onnx$/, "_q8a4fns_wnnd_head.onnx") : null);

export { bakesLora, customFilesVersion, ditBase, firstCustomGraph, hasLora, ioFor, loraBake, pickDitGraph, serverIO, setCustomFiles, slotBase, spectrumHeadFor, standardBase };

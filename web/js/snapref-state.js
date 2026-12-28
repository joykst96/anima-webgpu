// Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
// SnapRef(참조 이미지) — 상태와, 로더·큐가 함께 쓰는 작은 도우미. 무거운 일(인코딩·레퍼런스 패스)은 snapref.js.
//
// SnapRef(ArcAnima/SnapRef, 코드 Apache-2.0 · 어댑터 가중치는 비상업)는 참조 이미지를 DiT에 한 번 통과시켜(σ = 0)
// 블록 28개의 self-attention key/value를 받아 두고, 생성할 때 그 K/V를 타깃의 self-attention key/value 앞에 이어 붙인다.
// 그래프는 둘이다(export 쪽 add_snapref.py, 가중치 샤드는 원래 그래프와 같은 파일):
//   <dit>_srT.onnx  타깃용 — 입력 pos_off·mode_vec·lora_scale3·ref_k_i·ref_v_i가 늘고, tgt 전용 LoRA 가지가 붙는다
//   <dit>_srR.onnx  레퍼런스 패스용 — ref 전용 LoRA 가지가 붙고, 출력 kv_k_i·kv_v_i가 늘어난다
//   <dit>_srRs.onnx 레퍼런스 패스용 + style 가지(v2s · v3 어댑터, add_style_branch.py) — style 모드의 참조만 이 그래프로 돈다(가중치 <adapter>.style.bin을 더 받는다)
//   <dit>_srRd.onnx · <dit>_srTd.onnx  '두 캐릭터'(v3 어댑터의 duo 가지) — 레퍼런스 패스용 + duo_ref 가지 / 타깃용 + duo_tgt 가지. tgt 쪽 가지는 참조를 읽는 호출에만 켠다(lora_scale3[2])
// 타깃용 그래프는 늘어난 입력을 전부 0(참조 길이 0)으로 주면 원래 그래프와 같은 값을 낸다.
// WebNN(<dit>_wnnd…_srT.onnx / _srR.onnx)은 형상이 고정이라 참조 길이 0을 못 받는다 → 타깃용 그래프는 참조를 쓰는 장에서만 올리고
// (참조 토큰 수까지 고정), pos_off·mode_vec·lora_scale3은 그래프에 상수로 굳혀 있다. K/V 레이아웃도 다르다(snapref.js의 WebNN 절).
import { $t } from "./i18n.js";
import { PATHS } from "./config.js";
import { log } from "./host.js";
import { siteUrl } from "./site-url.js";

// duo: '두 캐릭터' 체크(어댑터에 duo 모드가 있을 때만 보인다) — 켜면 칸마다 캐릭터를 하나씩 맡고, 모드가 cs → duo · char → char_duo로 바뀐다(style은 그대로).
// slots: 참조 칸 셋 — { image, mode }. image = { seq, name, width, height, tokens, … } — 전처리가 끝난 참조의 번호와 크기 (engine.js readReference), 비었으면 null. 화소는 엔진(snapref.js)이 들고 있다
// enabled: 채운 칸이 있다 · info: 어댑터 정보(<adapter>.json — 모드 · mode_embed · 가지) · latents: 인코딩한 잠재(image.seq → 잠재)
// kv: 지금 GPU에 올려 쓰는 K/V 묶음 · kvCache: 받아 둔 K/V 조각(참조·모드·출력 해상도별) — snapref.js의 "K/V 보관" 절
const SNAPREF_SLOTS = 3;
// '두 캐릭터'를 켰을 때 캐릭터 칸(cs · char)은 이 수까지 — 가지가 두 사람으로 학습됐다(kludge 노드의 _DUO_MAX). 넘으면 두 캐릭터 없이 읽는다(duoActive).
const DUO_MAX = 2;
// 참조를 읽는 블록을 모드별로 줄인다. 캐릭터(생김새 · 옷)는 28개 블록 가운데 14~20이 나른다 — 그 밖의 블록에서는 참조를 읽지 않아도 같은 캐릭터가 나오고,
// 읽는 시간은 블록 수에 비례한다(2026-12-01 시험: 캐릭터 7종 · cs/char · Turbo/베이스 · 표준/WebNN 23쌍 모두 유지. 14~17 · 17~20처럼 더 줄이면 옷이 틀린다).
// 그림체는 더 넓은 블록에 퍼져 있어(0~20을 읽어야 전부 읽은 것과 비슷) 그림체가 걸린 모드(cs · style)는 줄이지 않는다.
// 표준 커널은 읽지 않는 블록에 참조 길이 0을 준다. WebNN은 그 블록의 이어 붙이기를 걷어낸 그래프(<그래프>_srT_b14-20.onnx — export/snapref/subset_ref_blocks.py)가 있어야 한다.
const READ_BLOCKS = { char: [14, 20] };
const blockOf = (name) => Number(name.split("_")[2]); // "ref_k_14" · "kv_v_14" → 14
const inBlocks = (blocks, name) => !blocks || (blockOf(name) >= blocks[0] && blockOf(name) <= blocks[1]);
// '두 캐릭터'를 켰을 때 칸의 모드가 바뀌는 것 — 원본 노드 DUO_OF. char_duo는 char의 mode 행에 duo 가지를 쓴다(학습하지 않은 조합이지만 원본이 허용)
const DUO_OF = { cs: "duo", char: "char_duo" };
const duoMode = (mode, on) => (on ? (DUO_OF[mode] ?? mode) : mode);
// '두 캐릭터'를 켰을 때 캐릭터를 맡는 칸의 수(그림체 칸은 그대로 그림체라 세지 않는다)
const duoCount = () => snap.slots.filter((s) => s.image && DUO_OF[s.mode]).length;
// 레퍼런스 패스가 더하는 mode_embed 행 — 원본 row_mode (char_duo → char)
const rowMode = (mode) => (mode === "char_duo" ? "char" : mode);
// 그 모드에서 도는 어댑터의 가지 중 stream 쪽 것(ref = 레퍼런스 패스 · tgt = 타깃 호출) — 원본 branches_for (char_duo → duo의 가지). 없으면 null.
// 옛 어댑터 정보(v2s)의 가지에는 stream이 없다 — ref 쪽이다. 반환 { name, bin, suffix(그래프 이름 _srR<suffix> · _srT<suffix>) }
function branchFor(info, mode, stream) {
  const m = mode === "char_duo" ? "duo" : mode;
  for (const [name, b] of Object.entries(info?.branches ?? {}))
    if ((b.stream ?? "ref") === stream && b.modes.includes(m)) return { name, bin: b.bin, suffix: b.suffix ?? (name === "style" ? "s" : name[0]) };
  return null;
}
const snap = {
  enabled: false,
  duo: false,
  slots: Array.from({ length: SNAPREF_SLOTS }, () => ({ image: null, mode: "cs" })),
  // 참조를 읽는 비용(시간 · GPU 메모리는 참조 토큰 수에 비례한다)을 줄이는 설정 — snapref.js의 "비용 줄이기" 절
  megapixels: 1.0, // 참조를 줄일 넓이(원본 노드의 ref_megapixels, 기본 1.0). 다음에 고르는 참조부터
  trimBg: false, // 단색 배경의 토큰을 뺀다
  readBlocks: READ_BLOCKS, // 모드 → 참조를 읽는 블록 범위 [첫, 끝] (없는 모드는 28개 전부)
  info: null,
  latents: new Map(),
  kv: null,
  kvCache: { base: "", sizes: [], parts: new Map() },
};

// 어댑터 정보(<PATHS.snapref.adapter>.json — 모드 · ref_t · mode_embed · 가지 · 가중치 배치표). 한 번 받아 둔다.
async function adapterInfo() {
  if (!snap.info) {
    const res = await fetch(siteUrl(PATHS.snapref.adapter + ".json"));
    if (!res.ok) throw new Error($t("snaprefState.adapterInfoFailed", { adapter: PATHS.snapref.adapter, status: res.status }));
    snap.info = await res.json();
  }
  return snap.info;
}

// 그래프의 전용 LoRA 가중치 파일을 지금 어댑터의 파일로 물려 준다.
// SnapRef 그래프는 어댑터 값을 품지 않는다 — 가중치는 전부 외부 파일(<어댑터 이름>.<종류>.bin, 종류 = ref · tgt · style · duo_ref · duo_tgt)이고,
// 그래프는 만들 때의 이름(예: snapref_v2a.tgt.bin)으로 부른다. 어댑터 json에 배치표(layout: 종류 → 모듈 · rank · 오프셋 · 모양)가 있으면,
// 그래프 manifest의 entries가 그 배치표와 같은지 확인하고 지금 어댑터의 같은 종류 파일을 그 이름으로 넘긴다(v2a로 만든 그래프에 v3 가중치 —
// 모양 · 모듈 순서가 같아 그래프가 같다: 2026-12-14 대조, export/snapref/README "어댑터 교체"). 다르면 오류 — 그 모델은 참조 없이 생성된다.
// 배치표가 없는 옛 어댑터 정보(v2a · v2s)는 종전대로 manifest의 이름 그대로 받는다.
// 반환 [{ path(그래프가 부르는 이름), url }]. 가지가 붙은 그래프(_srR<접미> · _srT<접미>)는 bins에 둘(stream 가중치 + 가지 가중치), 나머지는 bin 하나.
const binKind = (path) => path.split(".").slice(-2)[0]; // "snapref_v2a.tgt.bin" → "tgt"
const sameLayout = (a, b) =>
  !!a && !!b && a.length === b.length && a.every((e, i) => e.module === b[i].module && e.rank === b[i].rank && ["A", "B"].every((t) => e[t].offset === b[i][t].offset && e[t].dims.join() === b[i][t].dims.join()));
async function snaprefBins(sm) {
  const adapter = PATHS.snapref.adapter,
    dir = adapter.slice(0, adapter.lastIndexOf("/") + 1),
    name = adapter.slice(adapter.lastIndexOf("/") + 1);
  const info = await adapterInfo();
  return (sm.bins ?? [sm.bin]).map((path) => {
    if (!info.layout) return { path, url: dir + path };
    const kind = binKind(path),
      entries = path === sm.bin ? sm.entries : Object.values(sm.branch ?? {}).find((b) => b.bin === path)?.entries;
    if (!sameLayout(entries, info.layout[kind])) throw new Error($t("snaprefState.loraLayoutMismatch", { path, name }));
    return { path, url: `${dir}${name}.${kind}.bin` };
  });
}

// 이 배포에 SnapRef 파일이 있는가 (config의 PATHS.snapref = { adapter, encoder })
const snaprefAvailable = () => !!(PATHS.snapref && PATHS.snapref.adapter && PATHS.snapref.encoder);
// 타깃용 그래프로 올려야 하는가(표준 커널 — '표준'은 <dit>_srT.onnx, '빠르게'는 <dit>_srT_f16.onnx. 레퍼런스 패스는 둘 다 <dit>_srR.onnx로 돈다).
// WebNN은 여기에 걸리지 않는다 — 원래 그래프로 올리고, 참조를 쓰는 장에서 세션을 타깃용 그래프로 고쳐 만든다(webnn-dit.js resizeWebnnDit).
// WebNN을 골랐지만 못 올려 표준 커널로 내려간 경우에는 이 값대로 표준 커널의 타깃용 그래프를 쓴다.
const snaprefWanted = () => snaprefAvailable() && snap.enabled;
// 올릴 타깃용 그래프의 접미: "" = 참조 안 씀 · "T" = <dit>_srT · "Td" = <dit>_srTd('두 캐릭터' — 캐릭터 칸이 duo 가지를 쓴다). 모델을 다시 올릴지 가리는 데 쓴다(loader.js)
const snaprefTargetKind = () => {
  if (!snaprefWanted()) return "";
  const duo = duoActive() && snap.slots.some((s) => s.image && branchFor(snap.info, duoMode(s.mode, true), "tgt"));
  return duo ? "Td" : "T";
};
// '두 캐릭터'가 실제로 켜지는가: 체크했고, 어댑터에 duo가 있고, 캐릭터 칸이 DUO_MAX 이하
const duoActive = () => snap.duo && !!snap.info?.modes?.includes("duo") && duoCount() <= DUO_MAX;
// 이 참조에서 읽게 될 토큰 수(화면 안내용). image.tokens는 참조를 읽을 때 엔진이 센 것이다(snapref.js prepareReference). WebNN이 끝에서 몇 개 더 빼는 것은 세지 않는다.
const referenceTokens = (image, trim = snap.trimBg) => (trim ? image.tokens.kept : image.tokens.all);
// slot번 칸의 참조를 바꾼다(null이면 지움). 받아 둔 잠재·K/V는 다음 생성 때 새로 만든다.
function setReference(slot, image) {
  snap.slots[slot].image = image;
  snap.enabled = snap.slots.some((s) => s.image);
}
// 큐에 넣을 때의 참조 상태 (queue.js enqueueGenerate): { refs: [{ image, mode, trim }, …] } — 칸 순서대로, 채운 칸만. 참조를 쓰지 않으면 null.
// '두 캐릭터'를 켰으면(어댑터에 duo가 있고 캐릭터 칸이 두 장 이하일 때만 켜진다) 캐릭터 칸의 모드를 두 캐릭터 모드로 적는다(cs → duo, char → char_duo).
function snapshotSnapref(quiet = false) {
  const duo = duoActive();
  if (!quiet && snap.duo && !duo && duoCount() > DUO_MAX) log($t("snapref.duoTooMany", { duoMax: DUO_MAX, duoCount: duoCount() }), "err");
  const refs = snap.slots.filter((s) => s.image).map((s) => ({ image: s.image, mode: duoMode(s.mode, duo), trim: !!snap.trimBg }));
  return snap.enabled && refs.length ? { refs } : null;
}

export { DUO_MAX, SNAPREF_SLOTS, adapterInfo, branchFor, duoActive, duoCount, duoMode, inBlocks, referenceTokens, rowMode, setReference, snap, snapshotSnapref, snaprefAvailable, snaprefBins, snaprefTargetKind, snaprefWanted };

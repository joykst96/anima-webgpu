// Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
// SnapRef(참조 이미지) — 상태와, 로더·큐가 함께 쓰는 작은 도우미. 무거운 일(인코딩·레퍼런스 패스)은 snapref.js.
//
// SnapRef(ArcAnima/SnapRef, 코드 Apache-2.0 · 어댑터 가중치는 비상업)는 참조 이미지를 DiT에 한 번 통과시켜(σ = 0)
// 블록 28개의 self-attention key/value를 받아 두고, 생성할 때 그 K/V를 타깃의 self-attention key/value 앞에 이어 붙인다.
// 그래프는 둘이다(export 쪽 add_snapref.py, 가중치 샤드는 원래 그래프와 같은 파일):
//   <dit>_srT.onnx  타깃용 — 입력 pos_off·mode_vec·lora_scale3·ref_k_i·ref_v_i가 늘고, tgt 전용 LoRA 가지가 붙는다
//   <dit>_srR.onnx  레퍼런스 패스용 — ref 전용 LoRA 가지가 붙고, 출력 kv_k_i·kv_v_i가 늘어난다
//   <dit>_srRs.onnx 레퍼런스 패스용 + style 가지(v2s 어댑터, add_style_branch.py) — style 모드의 참조만 이 그래프로 돈다(가중치 <adapter>.style.bin을 더 받는다)
// 타깃용 그래프는 늘어난 입력을 전부 0(참조 길이 0)으로 주면 원래 그래프와 같은 값을 낸다.
// WebNN(<dit>_wnnd…_srT.onnx / _srR.onnx)은 형상이 고정이라 참조 길이 0을 못 받는다 → 타깃용 그래프는 참조를 쓰는 장에서만 올리고
// (참조 토큰 수까지 고정), pos_off·mode_vec·lora_scale3은 그래프에 상수로 굳혀 있다. K/V 레이아웃도 다르다(snapref.js의 WebNN 절).
import { PATHS } from "./config.js";
import { HAS_F16, ort } from "./ort.js";

// slots: 참조 칸 둘 — { image, mode }. image = { seq, name, width, height, data(Float32Array, [-1,1], CHW) } — 전처리가 끝난 참조 (snapref.js setSnaprefImage), 비었으면 null
// enabled: 채운 칸이 있다 · info: 어댑터 정보(<adapter>.json — 모드 · mode_embed · 가지) · latents: 인코딩한 잠재(image.seq → 잠재)
// kv: 지금 GPU에 올려 쓰는 K/V 묶음 · kvCache: 받아 둔 K/V 조각(참조·모드·출력 해상도별) — snapref.js의 "K/V 보관" 절
const SNAPREF_SLOTS = 2;
// 참조를 읽는 블록을 모드별로 줄인다. 캐릭터(생김새 · 옷)는 28개 블록 가운데 14~20이 나른다 — 그 밖의 블록에서는 참조를 읽지 않아도 같은 캐릭터가 나오고,
// 읽는 시간은 블록 수에 비례한다(2026-12-01 시험: 캐릭터 7종 · cs/char · Turbo/베이스 · 표준/WebNN 23쌍 모두 유지. 14~17 · 17~20처럼 더 줄이면 옷이 틀린다).
// 그림체는 더 넓은 블록에 퍼져 있어(0~20을 읽어야 전부 읽은 것과 비슷) 그림체가 걸린 모드(cs · style)는 줄이지 않는다.
// 표준 커널은 읽지 않는 블록에 참조 길이 0을 준다. WebNN은 그 블록의 이어 붙이기를 걷어낸 그래프(<그래프>_srT_b14-20.onnx — export/snapref/subset_ref_blocks.py)가 있어야 한다.
const READ_BLOCKS = { char: [14, 20] };
const blockOf = (name) => Number(name.split("_")[2]); // "ref_k_14" · "kv_v_14" → 14
const inBlocks = (blocks, name) => !blocks || (blockOf(name) >= blocks[0] && blockOf(name) <= blocks[1]);
const snap = {
  enabled: false,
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

// 이 배포에 SnapRef 파일이 있는가 (config의 PATHS.snapref = { adapter, encoder })
const snaprefAvailable = () => !!(PATHS.snapref && PATHS.snapref.adapter && PATHS.snapref.encoder);
// 타깃용 그래프로 올려야 하는가(표준 커널 — '표준'은 <dit>_srT.onnx, '빠르게'는 <dit>_srT_f16.onnx. 레퍼런스 패스는 둘 다 <dit>_srR.onnx로 돈다).
// WebNN은 여기에 걸리지 않는다 — 원래 그래프로 올리고, 참조를 쓰는 장에서 세션을 타깃용 그래프로 고쳐 만든다(loader.js resizeWebnnDit).
// WebNN을 골랐지만 못 올려 표준 커널로 내려간 경우에는 이 값대로 표준 커널의 타깃용 그래프를 쓴다.
const snaprefWanted = () => snaprefAvailable() && snap.enabled;
// 세션이 타깃용 그래프인가
const hasSnaprefInputs = (s) => !!(s && s.inputNames && s.inputNames.includes("ref_k_0"));

const emptyF16 = () => (HAS_F16 ? new Float16Array(0) : new Uint16Array(0));
// 참조를 쓰지 않는 호출의 입력(전부 0, 참조 길이 0 — 원래 그래프와 같은 값). scale3 = 전용 LoRA 스케일 (ref, tgt, style).
// 반환 { feed, own } — own은 호출한 쪽이 다 쓴 뒤 놓는다.
function idleSnaprefFeed(s, scale3 = [0, 0, 0]) {
  const feed = {},
    own = [];
  if (!hasSnaprefInputs(s)) return { feed, own };
  const t = (type, data, dims) => {
    const x = new ort.Tensor(type, data, dims);
    own.push(x);
    return x;
  };
  feed.pos_off = t("float32", new Float32Array(3), [3]);
  feed.mode_vec = t("float32", new Float32Array(2048), [1, 1, 2048]);
  feed.lora_scale3 = t("float32", Float32Array.from(scale3), [3]);
  const empty = t("float16", emptyF16(), [1, 0, 2048]);
  for (const n of s.inputNames) if (n.startsWith("ref_k_") || n.startsWith("ref_v_")) feed[n] = empty;
  return { feed, own };
}

export { SNAPREF_SLOTS, hasSnaprefInputs, inBlocks, idleSnaprefFeed, snap, snaprefAvailable, snaprefWanted };

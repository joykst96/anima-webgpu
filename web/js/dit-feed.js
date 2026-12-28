// DiT 호출에 늘 들어가는 입력: 문맥 · LoRA 강도 · (참조 이미지 · 구도 제어를 쓰지 않을 때의) 빈 입력. 생성(generate.js) · 셰이더 워밍업(warmup.js) · 레퍼런스 패스(snapref.js)가 함께 쓴다.
import { HAS_F16 } from "./caps.js";
import { CTX_LEN } from "./constants.js";
import { tokensOf } from "./lllite-state.js";
import { condName, strengthName } from "./onnx-lllite.js";
import { makeF16Tensor, ort, tensorPool } from "./ort.js";

// ctx = key용, ctxV = value용(NegPip — prompt.js "NegPip" 절. 음수 가중치가 없으면 null = 같은 텐서).
// 옛 형태의 그래프(2026-12 이전에 만든 것 — 서버에 새 그래프가 없는 모델, 예전에 변환해 둔 사용자 폴더)도 돌 수 있게 그 입력을 채운다:
//   negpip_mask(부호 입력) = 전부 1, xattn_index · xattn_bias_row(패딩 압축 입력) = 압축하지 않는 값. 그런 그래프에서는 NegPip을 쓰지 않는다.
// 반환 { feed, dispose } — dispose는 여기서 만든 텐서만 놓는다(ctx · ctxV는 부른 쪽 것).
function contextFeed(session, ctx, ctxV = null) {
  const names = session.inputNames,
    feed = { context: ctx },
    { t, keep, dispose } = tensorPool();
  if (names.includes("context_v")) feed.context_v = ctxV ?? ctx;
  if (names.includes("negpip_mask")) feed.negpip_mask = keep(makeF16Tensor(new Float32Array(CTX_LEN).fill(1), [1, CTX_LEN, 1]));
  if (names.includes("xattn_index")) {
    feed.xattn_index = t("int64", BigInt64Array.from({ length: CTX_LEN }, (_, i) => BigInt(i)), [CTX_LEN]);
    feed.xattn_bias_row = t("float32", new Float32Array(CTX_LEN), [1, 1, 1, CTX_LEN]);
  }
  return { feed, dispose };
}
// 슬롯 그래프의 LoRA 강도 입력(슬롯이 없는 그래프면 빈 입력)
function loraFeed(session, scale) {
  const { t, dispose } = tensorPool();
  return { feed: session.inputNames.includes("lora_scale") ? { lora_scale: t("float32", Float32Array.of(scale), [1]) } : {}, dispose };
}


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

const f32 = (data, dims) => new ort.Tensor("float32", data, dims);
// 모듈을 끼운 세션인데 쓰지 않을 때의 입력: 조건 0 · 강도 0
function idleLllite(dit, h, w) {
  const feed = {};
  for (const m of dit?.lllite ?? []) {
    feed[condName(m.id)] = f32(new Float32Array(tokensOf(h, w) * m.cond), [1, tokensOf(h, w), m.cond]);
    feed[strengthName(m.id)] = f32(new Float32Array(1), [1]);
  }
  return { feed, own: Object.values(feed) };
}

export { contextFeed, hasSnaprefInputs, idleLllite, idleSnaprefFeed, loraFeed };

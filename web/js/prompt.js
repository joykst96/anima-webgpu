// 프롬프트 가중치 파싱 + 텍스트 인코딩(TE → 어댑터)
import { $t } from "./i18n.js";
import { log } from "./host.js";
import { CTX_DIM, CTX_LEN } from "./constants.js";
import { HAS_F16 } from "./caps.js";
import { disposeRun, disposeTensor, f16ToF32, f32ToF16, ort } from "./ort.js";
import { sess, tok } from "./sessions.js";
import { FLOAT_RE } from "./prompt-weight.js";

const QWEN_PAD_ID = 151643n; // Qwen3 패딩 토큰 (ComfyUI text_encoders/anima.py Qwen3Tokenizer의 pad_token)

// ───────── 추론 ─────────
// ───────── 프롬프트 가중치 ─────────
// ComfyUI comfy/sd1_clip.py escape_important / parse_parentheses / token_weights 포팅 (규칙 그대로):
//   (x) = 바깥 가중치 ×1.1, (x:w) = w로 **덮어씀**(바깥 가중치와 곱하지 않음), \( \) = 리터럴 괄호,
//   짝이 안 맞는 괄호는 글자로 남는다. w는 Python float()처럼 앞뒤 공백·지수 표기 허용(inf/nan은 글자로 취급).
const escapeImportant = (t) => t.replaceAll("\\)", "\u0000\u0001").replaceAll("\\(", "\u0000\u0002");
const unescapeImportant = (t) => t.replaceAll("\u0000\u0001", ")").replaceAll("\u0000\u0002", "(");

function parseParentheses(s) {
  const result = [];
  let cur = "",
    level = 0;
  for (const ch of s) {
    if (ch === "(") {
      if (level === 0) {
        if (cur) result.push(cur);
        cur = "(";
      } else cur += ch;
      level++;
    } else if (ch === ")") {
      level--;
      if (level === 0) {
        result.push(cur + ")");
        cur = "";
      } else cur += ch;
    } else cur += ch;
  }
  if (cur) result.push(cur);
  return result;
}

function tokenWeights(s, current) {
  const out = [];
  for (let x of parseParentheses(s)) {
    let w = current;
    if (x.length >= 2 && x[0] === "(" && x[x.length - 1] === ")") {
      x = x.slice(1, -1);
      const xx = x.lastIndexOf(":");
      w *= 1.1;
      if (xx > 0 && FLOAT_RE.test(x.slice(xx + 1))) {
        w = parseFloat(x.slice(xx + 1));
        x = x.slice(0, xx);
      }
      out.push(...tokenWeights(x, w));
    } else out.push([x, current]);
  }
  return out;
}

// 반환: [{text, weight}] — ComfyUI가 토큰화하는 구간 단위 그대로 (Qwen·T5 모두 구간마다 따로 토큰화)
function parsePromptWeights(text) {
  return tokenWeights(escapeImportant(text), 1.0).map(([t, w]) => ({ text: unescapeImportant(t), weight: w }));
}

// 프롬프트 하나의 토큰 — ComfyUI의 Anima 토크나이저(text_encoders/anima.py)가 조건에 싣는 것과 같은 값.
//   q: Qwen id(BigInt). 구간마다 따로 토큰화해 이어 붙인다(가중치는 Qwen엔 쓰지 않는다).
//      문법을 지운 전체 문자열을 한 번에 토큰화하면 구간 경계의 BPE가 달라져 context가 5~12% 달라진다.
//      빈 프롬프트면 길이 0(ComfyUI는 패딩 토큰 하나로 채운다 — qwenStates가 처리).
//   t5 · tw: T5 id(BigInt)와 토큰별 가중치. 구간마다 따로 토큰화하고 EOS(</s>, 가중치 1)는 맨 끝에 한 번.
function tokenizePrompt(text) {
  const segs = parsePromptWeights(text).filter((s) => s.text);
  const q = segs.flatMap((s) => Array.from(tok.qwen(s.text).input_ids.data));
  const eosIds = Array.from(tok.t5("").input_ids.data);
  const EOS_ID = eosIds.length ? eosIds[eosIds.length - 1] : null;
  const t5 = [],
    tw = [];
  for (const sgm of segs) {
    const enc = Array.from(tok.t5(sgm.text).input_ids.data);
    if (EOS_ID !== null && enc.length && enc[enc.length - 1] === EOS_ID) enc.pop();
    for (const id of enc) {
      t5.push(id);
      tw.push(sgm.weight);
    }
  }
  for (const id of eosIds) {
    t5.push(id);
    tw.push(1);
  }
  return { q, t5, tw };
}

// ───────── NegPip ─────────
// CFG 1(Turbo)에서도 듣는 부정 프롬프트, 그리고 (tag:-1) 같은 음수 가중치. 아이디어는 hako-mikan의 NegPiP이고,
// 구현은 comfyui-kludge의 Anima NegPip(negpip.py, MIT — https://github.com/joykst96/comfyui-kludge)을 따른다. 두 부분이다:
//   조건 쪽 (여기 negpipTokens — kludge의 _join과 같은 규칙):
//     부정 프롬프트를 **따로** 토큰화 · 인코딩해 긍정 뒤에 잇는다. Qwen의 hidden state는 긍정 것 뒤에 부정 것을 그대로 이어 붙이고,
//     T5 토큰은 긍정 것(끝의 </s> 포함) 뒤에 부정 것을 붙이되 가중치에 −strength를 곱한다. 어댑터는 이은 것 전체로 한 번 돈다.
//     부정의 </s>(id 1)와 패딩(id 0)은 뺀다 — 부호가 뒤집힌 </s>는 그림 전체를 뿌옇게 만든다.
//     부정에 진짜 토큰이 없으면(빈 칸) 아무것도 붙이지 않는다 — 긍정만 쓴 것과 같은 값.
//   모델 쪽 (encodePrompt의 가중치 적용 + 그래프 export/add_negpip.py):
//     cross-attention의 key는 그 태그를 평소대로 보고(가중치 |w|), value만 반대로 민다(가중치 w).
//     kludge는 두 context [adapter·|w|, adapter·w]를 한 텐서에 쌓아 key · value에 나눠 준다. 그래프는 그 둘을 입력 둘로 받는다:
//     context = adapter·|w| (k_proj가 읽는다) · context_v = adapter·w (v_proj가 읽는다). 음수 가중치가 없으면 둘은 같은 텐서다.
// 반환 { pos, neg(붙였을 때만), t5, tw, joined } — pos · neg는 tokenizePrompt의 결과, t5 · tw는 어댑터에 줄 것
function negpipTokens(text, negative = null) {
  const pos = tokenizePrompt(text);
  if (!negative) return { pos, neg: null, t5: pos.t5, tw: pos.tw, joined: false };
  const neg = tokenizePrompt(negative.text);
  const keep = neg.t5.map((id) => id > 1n); // T5: 0 패딩, 1 </s>
  if (!keep.some(Boolean)) return { pos, neg: null, t5: pos.t5, tw: pos.tw, joined: false };
  return {
    pos,
    neg,
    t5: [...pos.t5, ...neg.t5.filter((_, i) => keep[i])],
    tw: [...pos.tw, ...neg.tw.filter((_, i) => keep[i]).map((w) => w * -negative.strength)],
    joined: true,
  };
}

// Qwen id → 텍스트 인코더의 hidden state (fp16, (1, S, 1024)). 반환 { data, len }
async function qwenStates(q) {
  let ids, mask;
  if (q.length) {
    ids = BigInt64Array.from(q);
    mask = new BigInt64Array(q.length).fill(1n);
  } else {
    // 빈 프롬프트: ComfyUI는 Qwen 토큰을 최소 1개로 채우고(min_length = 1, 패딩 토큰 151643), 맨 앞의 패딩 토큰은
    // 어텐션 마스크가 0이다(sd1_clip.process_tokens의 left_pad). 토크나이저가 주는 길이 0 입력은 텍스트 인코더가 받지 못한다(Reshape 오류).
    ids = BigInt64Array.of(QWEN_PAD_ID);
    mask = BigInt64Array.of(0n);
  }
  const teIdsT = new ort.Tensor("int64", ids, [1, ids.length]);
  const teMaskT = new ort.Tensor("int64", mask, [1, mask.length]);
  const teOut = await sess.te.run({
    input_ids: teIdsT,
    attention_mask: teMaskT,
  });
  const hidden = teOut[Object.keys(teOut)[0]]; // fp16 (1,S,1024)
  const data = hidden.data.slice(); // Float16Array 또는 Uint16Array(비트패턴) — 복사해 두고 세션 텐서는 놓는다
  disposeTensor(teIdsT);
  disposeTensor(teMaskT);
  disposeRun(teOut);
  return { data, len: ids.length };
}

// 그래프의 문맥은 512토큰 고정이라 넘는 만큼 뒤에서부터 버린다(ComfyUI는 자르지 않는다). 부정은 긍정 뒤에 붙으므로 먼저 잘린다.
function warnCut({ pos, t5, joined }) {
  const cut = t5.length - CTX_LEN,
    neg = t5.length - pos.t5.length; // 붙인 부정의 토큰 수
  if (!joined) log($t("prompt.cut", { n: t5.length, max: CTX_LEN, cut }), "err");
  else if (cut >= neg) log($t("prompt.negativeLost", { n: pos.t5.length, max: CTX_LEN }), "err");
  else log($t("prompt.negativeCut", { n: t5.length, max: CTX_LEN, cut, neg }), "err");
}

// 프롬프트 → cross-attention context. negative = { text, strength } 를 주면 NegPip으로 긍정 뒤에 붙인다(위 "NegPip" 절).
async function encodePrompt(text, negpipOK, negative = null) {
  const tk = negpipTokens(text, negative);
  let { t5: t5arr, tw } = tk;

  // Qwen: 긍정과 부정을 따로 인코딩하고 hidden state를 순서대로 잇는다(부정을 붙이지 않으면 긍정 것만)
  let { data: hdata, len: hlen } = await qwenStates(tk.pos.q);
  if (tk.joined) {
    const n = await qwenStates(tk.neg.q);
    const joined = new hdata.constructor(hdata.length + n.data.length);
    joined.set(hdata);
    joined.set(n.data, hdata.length);
    hdata = joined;
    hlen += n.len;
  }
  const hidden = new ort.Tensor("float16", hdata, [1, hlen, CTX_DIM]);

  if (t5arr.length > CTX_LEN) {
    warnCut(tk);
    t5arr = t5arr.slice(0, CTX_LEN);
    tw = tw.slice(0, CTX_LEN);
  }
  const t5ids = BigInt64Array.from(t5arr);

  const adT5T = new ort.Tensor("int64", t5ids, [1, t5ids.length]);
  const adOut = await sess.adapter.run({
    qwen_hidden_states: hidden,
    t5_input_ids: adT5T,
  });
  const ctx = adOut[Object.keys(adOut)[0]]; // fp16 (1,S,1024)

  // 가중치 적용 — ComfyUI Anima 동일 지점: out = out * t5xxl_weights (512 패딩 전)
  let cdata = ctx.data;
  let hasW = false,
    hasNeg = false;
  for (const w of tw) {
    if (w !== 1) hasW = true;
    if (w < 0) hasNeg = true;
  }
  if (hasNeg && !negpipOK)
    log($t("prompt.negpipNoInput"), "dim");
  if (hasW) {
    const S = Math.min(tw.length, (cdata.length / CTX_DIM) | 0);
    const f = HAS_F16 ? cdata : f16ToF32(cdata); // 사실 3: u16 비트패턴 분기
    for (let t = 0; t < S; t++) {
      // NegPip: key가 보는 context에는 크기 |w|를 싣는다. value가 보는 것(adapter·w)은 아래에서 음수 토큰의 부호만 뒤집어 만든다(위 "NegPip" 절)
      let w = negpipOK ? Math.abs(tw[t]) : Math.max(0, tw[t]);
      if (w === 1) continue;
      const off = t * CTX_DIM;
      for (let d = 0; d < CTX_DIM; d++) f[off + d] *= w;
    }
    cdata = HAS_F16 ? f : f32ToF16(f);
  }

  const padded = HAS_F16
    ? new Float16Array(CTX_LEN * CTX_DIM)
    : new Uint16Array(CTX_LEN * CTX_DIM); // zero-pad → 512
  padded.set(cdata.subarray(0, Math.min(cdata.length, padded.length)));

  // cdata 복사 완료 → 어댑터의 입력·출력 텐서를 반환(텍스트 인코더 것은 qwenStates가 이미 놓았다).
  // 반환되는 ctx는 아래에서 padded로 새로 만드는 별개 텐서이므로 여기서 원본을 놓아도 안전.
  disposeTensor(hidden);
  disposeTensor(adT5T);
  disposeRun(adOut); // 원본 ctx 포함

  // value용 context = adapter·w: 음수 가중치 토큰의 행만 부호를 뒤집은 사본(|w|를 곱한 뒤의 부호 뒤집기라 adapter·w와 비트까지 같다).
  // 음수 가중치가 없으면 만들지 않는다 — 호출한 쪽이 key용 context를 그대로 넣는다.
  let paddedV = null;
  if (negpipOK && hasNeg) {
    paddedV = padded.slice();
    for (let t = 0; t < Math.min(tw.length, CTX_LEN); t++) {
      if (!(tw[t] < 0)) continue;
      const off = t * CTX_DIM;
      if (HAS_F16) for (let d = 0; d < CTX_DIM; d++) paddedV[off + d] = -paddedV[off + d];
      else for (let d = 0; d < CTX_DIM; d++) paddedV[off + d] ^= 0x8000; // fp16 비트패턴의 부호 비트
    }
  }
  return {
    ctx: new ort.Tensor("float16", padded, [1, CTX_LEN, CTX_DIM]), // key용 (adapter·|w|)
    ctxV: paddedV ? new ort.Tensor("float16", paddedV, [1, CTX_LEN, CTX_DIM]) : null, // value용 (adapter·w). null이면 ctx와 같다
    len: Math.min(tw.length, CTX_LEN), // 실제 토큰 수 (나머지는 0 패딩)
  };
}

export { encodePrompt, negpipTokens, parsePromptWeights };

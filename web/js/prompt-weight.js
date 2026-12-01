// 프롬프트 칸에서 Ctrl+↑/↓로 커서가 놓인 태그의 가중치를 0.1씩 바꾼다: smile → (smile:1.1), 1이 되면 괄호를 벗긴다.
// 괄호 · 가중치를 읽는 규칙은 prompt.js의 파서(ComfyUI)와 같다 — 여기서 만든 글이 파서에서 그 가중치로 읽혀야 한다.
// 와일드카드 문법도 본다: {a|b} 안에서는 | 도 태그 경계이고, 밖에서는 {a|b} 전체가 태그의 일부다. ${참조}와 주석 줄은 건드리지 않는다.
import { tokenize } from "./vendor/wakaaka-text.js";

// 가중치 숫자 — Python float()처럼 앞뒤 공백 · 지수 표기 허용(inf/nan은 글자로 취급)
const FLOAT_RE = /^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$/;

const STEP = 0.1,
  MIN = -3,
  MAX = 3;
const round = (w) => Math.round(w * 100) / 100 + 0; // + 0: -0 → 0

// 글을 괄호 · 중괄호 트리로. 노드 { type: "(" | "{" | "root", open, close, parent, kids, seps: [{ from, to }] }
// open · close는 괄호 글자의 자리(root는 -1 · 글 길이). loose는 짝이 없어 글자로 남는 소괄호의 자리.
function parse(text) {
  const masked = text.replace(/^#.*$/gm, (m) => " ".repeat(m.length)); // 주석 줄은 문법으로 읽지 않는다
  const wild = new Map(); // 시작 자리 → 와일드카드 토큰
  if (/[{}]/.test(masked)) for (const t of tokenize(masked)) if (t.type !== "foreign" && t.type !== "comment") wild.set(t.from, t);
  const root = { type: "root", open: -1, close: text.length, parent: null, kids: [], seps: [] };
  const loose = [];
  let cur = root;
  const push = (type, open) => {
    cur = { type, open, close: -1, parent: cur, kids: [], seps: [] };
  };
  const pop = (close) => {
    cur.close = close;
    cur.parent.kids.push(cur);
    cur = cur.parent;
  };
  // 닫히지 않은 노드를 없던 것으로: 안의 것은 부모로 옮긴다
  const drop = () => {
    if (cur.type === "(") loose.push(cur.open);
    const p = cur.parent;
    p.kids.push(...cur.kids);
    p.seps.push(...cur.seps);
    if (cur.type === "{") p.seps.push({ from: cur.open, to: cur.open + 1 });
    cur = p;
  };
  for (let i = 0; i < masked.length; i++) {
    const t = wild.get(i);
    const c = masked[i];
    if (t?.type === "brace" && c === "{") push("{", i);
    else if (t?.type === "brace") {
      let n = cur;
      while (n && n.type !== "{") n = n.parent;
      if (n) {
        while (cur !== n) drop();
        pop(i);
      } else cur.seps.push({ from: i, to: i + 1 });
    } else if (t && (t.type === "bar" || t.type === "weight")) {
      cur.seps.push({ from: t.from, to: t.to });
      i = t.to - 1;
    } else if (t) i = t.to - 1; // 참조 · 이스케이프
    else if (c === "," || c === "\n") cur.seps.push({ from: i, to: i + 1 });
    else if ((c === "(" || c === ")") && masked[i - 1] === "\\") continue; // \( \) = 글자
    else if (c === "(") push("(", i);
    else if (c === ")") {
      if (cur.type === "(") pop(i);
      else loose.push(i);
    }
  }
  while (cur !== root) drop();
  return { root, loose, masked };
}

const trimRange = (s, from, to) => {
  while (from < to && /\s/.test(s[from])) from++;
  while (to > from && /\s/.test(s[to - 1])) to--;
  return { from, to };
};

// 소괄호 노드의 내용 범위와 적힌 가중치(없으면 null)
function body(text, n) {
  const from = n.open + 1;
  const x = text.slice(from, n.close);
  const k = x.lastIndexOf(":");
  if (k > 0 && FLOAT_RE.test(x.slice(k + 1))) return { from, to: from + k, weight: parseFloat(x.slice(k + 1)) };
  return { from, to: n.close, weight: null };
}
const outerParen = (n) => {
  let p = n.parent;
  while (p && p.type !== "(") p = p.parent;
  return p;
};
// 이 노드 안의 글이 받는 가중치 — 적힌 숫자는 바깥을 덮어쓰고, 없으면 바깥 × 1.1
const weightOf = (text, n) => (n ? (body(text, n).weight ?? 1.1 * weightOf(text, outerParen(n))) : 1);

// 커서(caret)의 태그에 delta만큼. 바꿀 것이 없으면 null, 있으면 { from, to, insert, map } — map은 옛 글의 자리 → 새 글의 자리
export function shiftWeight(text, caret, delta) {
  const lineStart = caret > 0 ? text.lastIndexOf("\n", caret - 1) + 1 : 0;
  if (text[lineStart] === "#") return null; // 주석 줄
  const { root, loose, masked } = parse(text);
  // 커서를 담는 가장 안쪽 노드
  let node = root;
  for (let next = root; next; ) {
    node = next;
    next = node.kids.find((k) => k.open < caret && caret <= k.close);
  }
  // 그 안에서 커서가 속한 쉼표 구간
  let from = node.open + 1,
    to = node.close;
  for (const s of node.seps) {
    if (s.to <= caret) from = Math.max(from, s.to);
    else if (s.from >= caret) to = Math.min(to, s.from);
    else return null; // 보기 가중치(3*) 안
  }
  ({ from, to } = trimRange(masked, from, to));

  // 고칠 괄호: 구간이 괄호 하나뿐이면 그것(커서가 괄호 바깥 가장자리), 아니면 커서를 담는 괄호
  let target = node.kids.find((k) => k.type === "(" && k.open === from && k.close === to - 1);
  if (!target) {
    target = node.type === "(" ? node : null;
    if (!target && from === to) return null; // 빈 자리
  }
  let weight,
    inner, // 괄호 안에 남을 글
    outer; // 고칠 괄호를 감싸는 소괄호
  if (target) {
    // ((smile)) · ((smile):1.2)처럼 겹친 괄호는 하나로 — 가장 안쪽의 내용과 가장 바깥의 자리를 쓴다
    let inmost = target;
    for (;;) {
      const b = body(text, inmost);
      const r = trimRange(masked, b.from, b.to);
      const kid = inmost.kids.find((k) => k.type === "(" && k.open === r.from && k.close === r.to - 1);
      if (!kid) break;
      inmost = kid;
    }
    for (let p = target.parent; p?.type === "("; p = p.parent) {
      const b = body(text, p);
      const r = trimRange(masked, b.from, b.to);
      if (r.from !== target.open || r.to !== target.close + 1) break;
      target = p;
    }
    inner = body(text, inmost);
    if (trimRange(text, inner.from, inner.to).from >= inner.to) return null; // 내용 없는 괄호
    weight = weightOf(text, inmost);
    outer = outerParen(target);
    from = target.open;
    to = target.close + 1;
  } else {
    inner = { from, to };
    outer = outerParen(node);
    weight = weightOf(text, outer);
  }

  const next = round(Math.min(MAX, Math.max(MIN, round(weight) + delta)));
  if (delta > 0 ? next <= weight : next >= weight) return null; // 범위 끝
  // 짝이 없는 소괄호(":)" 등)는 글자이므로 이스케이프한다 — 그대로 감싸면 새 괄호와 짝이 된다
  const esc = loose.filter((p) => p >= inner.from && p < inner.to);
  let content = "",
    at = inner.from;
  for (const p of esc.sort((a, b) => a - b)) {
    content += text.slice(at, p) + "\\";
    at = p;
  }
  content += text.slice(at, inner.to);

  const bare = next === 1 && round(weightOf(text, outer)) === 1; // 바깥 괄호가 있으면 벗긴 글이 1이 아니므로 :1을 남긴다
  const insert = bare ? content : `(${content}:${next})`;
  const map = (p) => {
    if (p <= from && from !== inner.from) return p; // 괄호 앞
    if (p < inner.from) return p < from ? p : from + (bare ? 0 : 1);
    if (p <= inner.to) return from + (bare ? 0 : 1) + (p - inner.from) + esc.filter((q) => q < p).length;
    if (p < to) return from + insert.length - (bare ? 0 : 1); // 가중치 숫자 안
    return p - to + from + insert.length;
  };
  return { from, to, insert, map };
}

// keydown 처리. 이 단축키였으면 true(바꿀 것이 없었어도)
export function handleWeightKey(ta, e) {
  if (!e.ctrlKey || e.altKey || e.shiftKey || e.metaKey || e.isComposing) return false;
  if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return false;
  e.preventDefault();
  const { selectionStart: s, selectionEnd: t } = ta;
  const r = shiftWeight(ta.value, s, e.key === "ArrowUp" ? STEP : -STEP);
  if (!r) return true;
  ta.setSelectionRange(r.from, r.to);
  // execCommand라야 Ctrl+Z로 되돌릴 수 있다(value · setRangeText는 되돌리기 기록을 끊는다). input 이벤트도 함께 난다
  if (!document.execCommand("insertText", false, r.insert)) {
    ta.setRangeText(r.insert);
    ta.dispatchEvent(new Event("input", { bubbles: true }));
  }
  ta.setSelectionRange(r.map(s), r.map(t));
  return true;
}

export { FLOAT_RE };

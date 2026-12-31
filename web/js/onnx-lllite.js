// DiT 그래프(ONNX protobuf 바이트)에 LLLite 모듈을 끼워 넣는다 — 세션을 만들기 직전에, 브라우저 안에서(onnx-tap.js와 같은 방식).
//
// LLLite(kohya-ss의 Anima ControlNet-LLLite v2)는 블록마다 self-attention의 q(k, v) 투영과 MLP 첫 층(m)의 **입력** x에 작은 MLP의 결과를 더한다:
//   g, β, p = cond·F + Fb;   h = silu(x·D + Db);   h = silu((h·W + p)·g + β);   x' = x + 강도·(h·U + Ub)
// (export/lllite/export_lllite.py가 원래 식에서 그림과 무관한 항을 합쳐 둔 모양.) cond는 조건 그림을 인코더에 한 번 통과시킨 토큰별 벡터다(lllite.js).
//
// 어디에 끼우나 — 모든 그래프 변형(표준 · 빠르게 · LoRA 슬롯 · SnapRef · WebNN fp16/int8 · Spectrum)에서 같은 규칙으로 찾힌다(2026-12-27 확인):
//   블록의 self-attention 입력 X는 Add(adaLN)의 출력이고, 가중치를 곱하는 선형층(이름이 lora_ · snapref_인 가지 제외) 정확히 3개가
//   모양·형만 바꾸는 노드(Reshape · Cast · int8 ConvRot의 회전 MatMul)를 거쳐 X를 읽는다. 노드 순서가 q, k, v다. 그런 묶음이 블록 수(28)만큼 있다.
//   X를 [1, 토큰, 2048]로 편 첫 Reshape의 출력 바로 뒤에서 더하고, 그 뒤의 노드(형 변환 · 회전)는 투영별로 복제해 새 값을 지나가게 한다.
//   LoRA · SnapRef 가지도 같은 투영의 입력을 읽으므로 같이 새 값으로 바꾼다(ComfyUI도 투영 앞에서 더하므로 LoRA가 바뀐 입력을 본다).
//   MLP 첫 층(인페인트 모델만 쓴다)은 X를 혼자 읽고 출력이 GELU로 가는 선형층이다. 표준 그래프에서는 편 적 없는 X [1, 1, h, w, 2048]를 바로 읽는다
//   → 더할 값만 펴서 계산한 뒤 X의 모양으로 되돌려 더한다(X는 늘 fp32다 — 2027-01-01 확인).
//
// 여러 개를 켜면 모두 원래 x를 읽고 더한 값만 합친다. ComfyUI에서 노드를 이어 붙이면 뒤의 것이 앞의 결과를 읽는데, 그러면 같은 모듈 둘
// (그림 구도 + 깊이 = any 둘)이 신호를 증폭해(블록 0에서 6천 → 35만) fp16을 넘고 그림이 검게 나온다. 하나만 켜면 ComfyUI와 같다.
// 늘어나는 입력: lllite_<id>_cond float32 [1, lllite_n, C], lllite_<id>_s float32 [1](강도 — 적용 구간 밖의 스텝에서는 0).
// 가중치는 외부 데이터 lllite_<id>.bin(fp16, 블록 내부가 fp32인 그래프면 fp32로 펴서 — llliteExternal)으로 준다.

import { concat, fields, floatInfo, intField, lenField, str, varint } from "./onnx-tap.js";

const BLOCKS = 28;
const FLOAT = 1,
  FLOAT16 = 10;
const TARGETS = "qkvm"; // 블록 안의 순서 — mod.bin의 배치와 같다. m = MLP 첫 층
const PASS = new Set(["Reshape", "Cast", "Identity"]);
const LINEAR = new Set(["MatMul", "MatMulNBits", "Gemm"]);
const WEIGHT_OPS = new Set(["Cast", "DequantizeLinear", "Transpose", "Reshape", "Mul"]); // 가중치 쪽(초기값을 펴는 노드)
// 모듈 하나의 텐서들 — export_lllite.py가 쓰는 순서와 같다. m = mlp, c = cond, dim = 2048
const TENSORS = ({ dim, mlp: m, cond: c }) => [["D", [dim, m]], ["Db", [m]], ["F", [c, 3 * m]], ["Fb", [3 * m]], ["W", [m, m]], ["U", [m, dim]], ["Ub", [dim]]];
const size = (d) => d.reduce((a, b) => a * b, 1);
const condName = (id) => `lllite_${id}_cond`,
  strengthName = (id) => `lllite_${id}_s`,
  binName = (id) => `lllite_${id}.bin`;
const LLLITE_DIM = "lllite_n"; // 토큰 수의 이름 있는 차원 — WebNN 세션은 freeDimensionOverrides로 고정한다

// ── protobuf 쓰기 ──
const node = (op, ins, out, attrs = []) =>
  lenField(1, concat([...ins.map((i) => lenField(1, i)), lenField(2, out), lenField(3, out), lenField(4, op), ...attrs.map((a) => lenField(5, a))]));
const intAttr = (name, v) => concat([lenField(1, name), intField(3, v), intField(20, 2)]);
const cast = (src, out, to) => node("Cast", [src], out, [intAttr("to", to)]);
const MINUS_ONE = [...Array(9).fill(0xff), 1]; // int64 −1의 varint
const constInt64 = (name, vals) => lenField(5, concat([intField(1, vals.length), intField(2, 7), lenField(7, Uint8Array.from(vals.flatMap((v) => (v === -1 ? MINUS_ONE : varint(v))))), lenField(8, name)]));
const kv = (k, v) => lenField(13, concat([lenField(1, k), lenField(2, String(v))]));
const external = (name, dims, type, path, offset, length) =>
  lenField(5, concat([...dims.map((d) => intField(1, d)), intField(2, type), lenField(8, name), kv("location", path), kv("offset", offset), kv("length", length), intField(14, 1)]));

// ── 그래프 읽기 ──
function parse(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let graph = null;
  for (const f of fields(b, 0, b.length)) if (f.field === 7 && f.wire === 2) graph = f;
  if (!graph) return null;
  const nodes = [],
    inits = new Set(),
    producer = new Map();
  for (const f of fields(b, graph.p0, graph.p1)) {
    if (f.wire !== 2) continue;
    if (f.field === 1) {
      const n = { f, i: nodes.length, ins: [], outs: [], op: "", name: "", to: 0 };
      for (const g of fields(b, f.p0, f.p1)) {
        if (g.wire !== 2) continue;
        if (g.field === 1) n.ins.push(str(b, g));
        else if (g.field === 2) n.outs.push(str(b, g));
        else if (g.field === 3) n.name = str(b, g);
        else if (g.field === 4) n.op = str(b, g);
        else if (g.field === 5) for (const a of fields(b, g.p0, g.p1)) if (a.field === 3 && a.wire === 0) n.to = a.value; // Cast의 to만 쓴다
      }
      nodes.push(n);
      for (const o of n.outs) producer.set(o, n);
    } else if (f.field === 5) for (const g of fields(b, f.p0, f.p1)) if (g.field === 8 && g.wire === 2) inits.add(str(b, g));
  }
  return { b, graph, nodes, inits, producer };
}

// 블록마다 { q, k, v, m } — 각각 그 투영(MLP 첫 층) 입력을 읽는 선형층들 [{ node, chain(X 다음부터 선형층 앞까지의 노드들) }]. 구조가 다르면 null.
// MLP를 못 찾으면 m만 빠진다(m을 쓰는 모듈은 끼울 수 없다)
function findTargets({ nodes, inits, producer }) {
  const isRot = (n) => n.op === "MatMul" && /^rot_H/.test(n.ins[1]);
  const groups = new Map();
  for (const n of nodes) {
    if (!LINEAR.has(n.op) || isRot(n)) continue;
    const w = producer.get(n.ins[1]);
    if (w ? !WEIGHT_OPS.has(w.op) : !inits.has(n.ins[1])) continue;
    const chain = [];
    let x = n.ins[0];
    for (let p; (p = producer.get(x)) && (PASS.has(p.op) || isRot(p)); x = p.ins[0]) chain.unshift(p);
    if (producer.get(x)?.op !== "Add") continue;
    if (!groups.has(x)) groups.set(x, []);
    groups.get(x).push({ node: n, chain });
  }
  const readers = new Map(); // 값 → 그것을 첫 입력으로 읽는 노드들
  for (const n of nodes) readers.set(n.ins[0], [...(readers.get(n.ins[0]) ?? []), n]);
  // 선형층의 출력이 (형 변환 · 모양 · LoRA를 더하는 노드를 지나) GELU로 가는가 — GELU는 Div → Erf로 풀려 있다
  const toGelu = (n) =>
    n.outs.some((o) =>
      (readers.get(o) ?? []).some((r) => r.op === "Gelu" || (r.op === "Div" && readers.get(r.outs[0])?.some((e) => e.op === "Erf")) || ((PASS.has(r.op) || r.op === "Add") && toGelu(r))),
    );
  const blocks = [],
    mlps = [];
  for (const users of groups.values()) {
    const branch = (u) => /^(?:lora|snapref)_b\d+_/.test(u.node.name);
    const main = users.filter((u) => !branch(u));
    if (main.length === 1 && toGelu(main[0].node)) mlps.push(users);
    if (main.length !== 3) continue;
    const g = { q: [main[0]], k: [main[1]], v: [main[2]] };
    for (const u of users.filter(branch)) {
      const m = /_self_attn_([qkv])_proj_/.exec(u.node.name);
      if (!m) return null;
      g[m[1]].push(u);
    }
    blocks.push(g);
  }
  if (blocks.length !== BLOCKS) return null;
  if (mlps.length === BLOCKS) blocks.forEach((g, i) => (g.m = mlps[i]));
  return blocks;
}

// 노드 바이트를 옮겨 적으며 입력 0번 · 출력 0번 · 이름만 바꾼다 (null이면 그대로)
function rewrite(b, n, { in0, out0, name }) {
  const parts = [];
  let i = 0,
    o = 0,
    p = n.f.p0;
  for (const g of fields(b, n.f.p0, n.f.p1)) {
    const end = g.p1 ?? null;
    if (end === null) continue;
    const to = g.field === 1 && i++ === 0 ? in0 : g.field === 2 && o++ === 0 ? out0 : g.field === 3 ? name : null;
    if (to == null) continue;
    parts.push(b.subarray(p, g.start), lenField(g.field, to));
    p = end;
  }
  parts.push(b.subarray(p, n.f.p1));
  return lenField(1, concat(parts));
}

// 그래프 바이트 + 켠 LLLite들 → { graph(새 바이트), f16(가중치를 fp16으로 줄지) }. 구조를 못 찾으면 null.
// mods: [{ id, projs: "q" | "qkv" | "qkvm", mlp, cond, dim }] — export_lllite.py의 <이름>.json에 id를 붙인 것. 적용 순서대로.
function addLllite(bytes, mods) {
  const g = parse(bytes);
  const blocks = g && findTargets(g);
  if (!blocks || (!blocks[0].m && mods.some((m) => m.projs.includes("m")))) return null;
  const { b, graph, nodes } = g;
  const before = new Map(); // 노드 번호 → 그 앞에 넣을 노드들
  const replaced = new Map(); // 노드 번호 → 새 바이트
  const inits = [];
  const flatOf = (u) => u.chain.findIndex((n) => n.op === "Reshape");
  const typeAt = (u, k) => u.chain.slice(0, k + 1).reduce((t, n) => (n.op === "Cast" ? n.to : t), FLOAT);
  const type = typeAt(blocks[0].q[0], flatOf(blocks[0].q[0]));
  const bpe = type === FLOAT16 ? 2 : 4;
  const offsets = new Map(mods.map((m) => [m.id, 0]));
  let madeFlat = false; // lllite_flat을 쓰는가

  for (const [bi, block] of blocks.entries()) {
    for (const q of TARGETS) {
      const users = block[q],
        used = mods.filter((m) => m.projs.includes(q));
      if (!used.length) continue;
      const k0 = flatOf(users[0]);
      if (k0 < 0 && q !== "m") return null;
      const at = Math.min(...users.map((u) => u.node.i));
      if (k0 >= 0 && users[0].chain[k0].i >= at) return null;
      const out = [];
      const add = (o, ins, name, attrs) => (out.push(node(o, ins, name, attrs)), name);
      // 편 X. 그래프에 없으면(표준 그래프의 MLP) 만든다
      const X = users[0].chain[0]?.ins[0] ?? users[0].node.ins[0],
        at0 = `lllite_b${bi}${q}_`;
      if (k0 < 0) madeFlat = true;
      const flat = k0 >= 0 ? users[0].chain[k0].outs[0] : add("Reshape", [bpe === 2 ? add("Cast", [X], at0 + "xt", [intAttr("to", type)]) : X, "lllite_flat"], at0 + "flat");
      let sum = null, // 더할 값의 합 (편 X가 없을 때)
        cur = flat;
      for (const m of used) {
        const pre = `lllite_${m.id}_b${bi}${q}_`;
        for (const [t, dims] of TENSORS(m)) {
          const len = size(dims) * bpe,
            off = offsets.get(m.id);
          inits.push(external(pre + t, dims, type, binName(m.id), off, len));
          offsets.set(m.id, off + len);
        }
        const op = (o, ins, name, attrs) => (out.push(node(o, ins, pre + name, attrs)), pre + name);
        const linear = (x, w, name) => op("Add", [op("MatMul", [x, pre + w], name + "m"), pre + w + "b"], name);
        const silu = (x, name) => op("Mul", [x, op("Sigmoid", [x], name + "s")], name);
        const c = condName(m.id) + (bpe === 2 ? "16" : ""),
          s = strengthName(m.id) + (bpe === 2 ? "16" : "");
        const f = linear(c, "F", "film");
        const part = (i, name) => op("Slice", [f, `lllite_${m.id}_at${i}`, `lllite_${m.id}_at${i + 1}`, "lllite_axis"], name);
        const h = op("Add", [op("MatMul", [silu(linear(flat, "D", "down"), "h0"), pre + "W"], "midm"), part(2, "p")], "mid");
        const h1 = silu(op("Add", [op("Mul", [h, part(0, "g")], "hg"), part(1, "beta")], "hb"), "h1");
        const d = op("Mul", [linear(h1, "U", "up"), s], "d");
        if (k0 >= 0) cur = op("Add", [cur, d], "x");
        else sum = sum ? op("Add", [sum, d], "sum") : d;
      }
      if (sum) {
        const back = add("Reshape", [sum, add("Shape", [X], at0 + "shape")], at0 + "back");
        cur = add("Add", [X, bpe === 2 ? add("Cast", [back], at0 + "backt", [intAttr("to", FLOAT)]) : back], at0 + "x");
      }
      // 편 X를 읽던 자리를 새 값으로: 선형층이 바로 읽으면 입력만 바꾸고, 사이에 노드가 있으면 이 투영용으로 복제한다
      const made = new Map(); // 원래 출력 이름 → 복제한 출력 이름
      for (const u of users) {
        const k = k0 < 0 ? -1 : flatOf(u);
        if (k0 >= 0 && (k < 0 || typeAt(u, k) !== type)) return null;
        let x = cur;
        for (const n of u.chain.slice(k + 1)) {
          const o = n.outs[0];
          if (!made.has(o)) {
            made.set(o, `lllite_b${bi}${q}_${o}`);
            out.push(rewrite(b, n, { in0: x, out0: made.get(o), name: made.get(o) }));
          }
          x = made.get(o);
        }
        replaced.set(u.node.i, rewrite(b, u.node, { in0: x }));
      }
      before.set(at, [...(before.get(at) ?? []), ...out]);
    }
  }

  const head = [], // 조건·강도를 블록 내부의 형으로
    inputs = [];
  inits.push(constInt64("lllite_axis", [2]));
  if (madeFlat) inits.push(constInt64("lllite_flat", [1, -1, mods[0].dim]));
  for (const m of mods) {
    inputs.push(lenField(11, floatInfo(condName(m.id), [1, LLLITE_DIM, m.cond])), lenField(11, floatInfo(strengthName(m.id), [1])));
    for (let i = 0; i < 4; i++) inits.push(constInt64(`lllite_${m.id}_at${i}`, [i * m.mlp]));
    if (bpe === 2) head.push(cast(condName(m.id), condName(m.id) + "16", FLOAT16), cast(strengthName(m.id), strengthName(m.id) + "16", FLOAT16));
  }
  // 새 GraphProto: 노드는 위상 순서를 지켜 제자리에 넣고(소비하는 노드가 뒤에 있다), 초기값·입력은 끝에 붙인다
  const parts = [...head];
  let i = 0,
    p = graph.p0;
  for (const f of fields(b, graph.p0, graph.p1)) {
    if (f.field !== 1) continue;
    const add = before.get(i),
      rep = replaced.get(i);
    if (add || rep) {
      parts.push(b.subarray(p, f.start), ...(add ?? []));
      p = f.start;
      if (rep) {
        parts.push(rep);
        p = f.p1;
      }
    }
    i++;
  }
  parts.push(b.subarray(p, graph.p1), ...inits, ...inputs);
  return { graph: concat([b.subarray(0, graph.start), lenField(7, concat(parts)), b.subarray(graph.p1)]), f16: bpe === 2 };
}

export { LLLITE_DIM, addLllite, binName, condName, strengthName };

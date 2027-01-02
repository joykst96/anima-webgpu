// LoRA 슬롯 그래프(…_q8a4fnLs*.onnx)의 슬롯을 붙인 LoRA에 맞는 크기로 고친다 — 세션을 만들기 직전에, 브라우저 안에서.
//
// 슬롯 하나는 선형층 옆의 가지다(export/add_lora_slots.py):   y' = y + ((x · A) · B) × lora_scale      A [K, 48] · B [48, N]
// 서버의 그래프는 모든 슬롯이 랭크 48로 굳어 있어, 랭크 4짜리 LoRA도 안 건드리는 층까지 48칸을 다 계산하고(스텝당 +13%), 48을 넘는 LoRA는 잘라야 했다.
// 여기서 층마다 A · B의 형상과 lora.bin 안의 위치를 실제 랭크로 바꾸고, LoRA가 없는 층은 가지를 없앤다(Add → Identity, 나머지 노드와 초기값은 뺀다).
// 비용은 랭크보다 가지의 수가 정한다(2027-01-02, 5070 Ti, 1024² 빠르게, 한 스텝): 없음 815 · 전 층 랭크 16 920 · 48 960 · 128 990ms.
// 표준 · '빠르게' · WebNN · 참조 이미지용 그래프가 모두 같은 구조다('빠르게' · WebNN은 A · B 뒤에 Cast가 하나 더 있다).
// 구조를 알아보지 못하면 null — 부른 쪽이 원래 크기(48)로 채운다(graph-parts.js buildLoraExternal).
import { concat, fields, intField, lenField, str } from "./onnx-tap.js";

// 슬롯마다 [A, B, 없앨 노드들, Add]를 찾는다. 하나라도 구조가 다르면 null.
function readSlots(b, lman) {
  let graph = null;
  for (const f of fields(b, 0, b.length)) if (f.field === 7 && f.wire === 2) graph = f;
  if (!graph) return null;
  const nodes = [],
    inits = new Map(), // 이름 → GraphProto 안의 initializer 필드
    users = new Map(), // 텐서 이름 → 그것을 읽는 노드들
    wanted = new Set(lman.entries.flatMap((e) => [e.A.name, e.B.name]));
  for (const f of fields(b, graph.p0, graph.p1)) {
    if (f.wire !== 2) continue;
    if (f.field === 1) {
      const n = { f, ins: [], outs: [], op: "" };
      for (const g of fields(b, f.p0, f.p1)) {
        if (g.wire !== 2) continue;
        if (g.field === 1) n.ins.push(str(b, g));
        else if (g.field === 2) n.outs.push(str(b, g));
        else if (g.field === 4) n.op = str(b, g);
      }
      nodes.push(n);
      for (const i of n.ins) users.has(i) ? users.get(i).push(n) : users.set(i, [n]);
    } else if (f.field === 5) {
      for (const g of fields(b, f.p0, f.p1)) if (g.field === 8 && g.wire === 2 && wanted.has(str(b, g))) inits.set(str(b, g), f);
    }
  }
  const only = (name) => (users.get(name)?.length === 1 ? users.get(name)[0] : null);
  // 가중치(뒤에 Cast가 있을 수 있다)를 읽는 MatMul
  const matmulOf = (name) => {
    const cast = only(name)?.op === "Cast" ? only(name) : null,
      mm = only(cast ? cast.outs[0] : name);
    return mm?.op === "MatMul" ? { mm, nodes: cast ? [cast, mm] : [mm] } : null;
  };
  const slots = new Map();
  for (const e of lman.entries) {
    if (!inits.has(e.A.name) || !inits.has(e.B.name)) return null;
    const a = matmulOf(e.A.name),
      c = matmulOf(e.B.name);
    if (!a || !c || only(a.mm.outs[0]) !== c.mm) return null;
    const mul = only(c.mm.outs[0]),
      add = mul?.op === "Mul" ? only(mul.outs[0]) : null;
    if (add?.op !== "Add") return null;
    const base = add.ins.find((i) => i !== mul.outs[0]);
    if (!base) return null;
    slots.set(e.key, { e, drop: [...a.nodes, ...c.nodes, mul], add, base });
  }
  return { graph, nodes, inits, slots };
}
const toBytes = (x) => (x instanceof Uint8Array ? x : new Uint8Array(x));
const canSizeLora = (bytes, lman) => !!readSlots(toBytes(bytes), lman);

// 슬롯이 붙은 층의 원래 가중치가 샤드 어디에 있는가 → [{ e(슬롯 목록의 항목), q, s }] — q · s = { path, offset, length }(int8 · scale). 구조를 모르면 null
// 슬롯이 없는 그래프도 같은 샤드를 쓰므로 그대로 맞는다(lora-bake.js가 LoRA를 가중치에 합칠 때 쓴다)
function slotWeights(bytes, lman) {
  const b = toBytes(bytes),
    g = readSlots(b, lman);
  if (!g) return null;
  const from = new Map(g.nodes.flatMap((n) => n.outs.map((o) => [o, n]))),
    where = new Map();
  for (const f of fields(b, g.graph.p0, g.graph.p1)) {
    if (f.field !== 5 || f.wire !== 2) continue;
    let name = "";
    const at = {};
    for (const h of fields(b, f.p0, f.p1)) {
      if (h.field === 8 && h.wire === 2) name = str(b, h);
      else if (h.field === 13) {
        let k = "",
          v = "";
        for (const x of fields(b, h.p0, h.p1)) x.field === 1 ? (k = str(b, x)) : x.field === 2 && (v = str(b, x));
        at[k] = v;
      }
    }
    if (at.location) where.set(name, { path: at.location, offset: +(at.offset ?? 0), length: +at.length });
  }
  const out = [];
  for (const { e, base } of g.slots.values()) {
    let n = from.get(base);
    while (n && (n.op === "Reshape" || n.op === "Cast")) n = from.get(n.ins[0]);
    const [q, s] = n?.op === "MatMulNBits" ? [where.get(n.ins[1]), where.get(n.ins[2])] : [];
    if (q?.length !== e.N * e.K || s?.length !== q.length / 8) return null; // 8비트 · 블록 32 · fp32 scale
    out.push({ e, q, s });
  }
  return out;
}

// TensorProto의 형상과 외부 데이터 위치만 바꾼다
function movedTensor(b, f, dims, offset) {
  const keep = [];
  for (const g of fields(b, f.p0, f.p1)) {
    if (g.field === 1) continue; // dims
    const end = g.wire === 2 ? g.p1 : null;
    if (g.field === 13) {
      // external_data { key, value } — location만 그대로 둔다
      let key = "";
      for (const h of fields(b, g.p0, g.p1)) if (h.field === 1) key = str(b, h);
      if (key === "offset" || key === "length") continue;
    }
    keep.push(end === null ? intField(g.field, g.value) : lenField(g.field, b.subarray(g.p0, end)));
  }
  const entry = (k, v) => lenField(13, concat([lenField(1, k), lenField(2, String(v))]));
  return lenField(5, concat([...dims.map((d) => intField(1, d)), ...keep, entry("offset", offset), entry("length", dims[0] * dims[1] * 4)]));
}

// layout: 슬롯 key → { r, a, b }(랭크와 lora.bin 안의 A · B 바이트 위치). 없는 key는 가지를 없앤다. 구조를 모르면 null
function sizeLoraSlots(bytes, lman, layout) {
  const b = toBytes(bytes),
    g = readSlots(b, lman);
  if (!g) return null;
  const swap = new Map(); // 필드 → 바꿀 바이트(null = 뺀다)
  for (const [key, { e, drop, add, base }] of g.slots) {
    const at = layout[key],
      [fa, fb] = [g.inits.get(e.A.name), g.inits.get(e.B.name)];
    if (at) {
      swap.set(fa.start, movedTensor(b, fa, [e.K, at.r], at.a));
      swap.set(fb.start, movedTensor(b, fb, [at.r, e.N], at.b));
      continue;
    }
    for (const x of [fa, fb, ...drop.map((n) => n.f)]) swap.set(x.start, null);
    swap.set(add.f.start, lenField(1, concat([lenField(1, base), lenField(2, add.outs[0]), lenField(3, add.outs[0] + "_noop"), lenField(4, "Identity")])));
  }
  const out = [];
  let from = g.graph.p0;
  for (const f of fields(b, g.graph.p0, g.graph.p1)) {
    if (f.wire !== 2 || !swap.has(f.start)) continue;
    out.push(b.subarray(from, f.start));
    if (swap.get(f.start)) out.push(swap.get(f.start));
    from = f.p1;
  }
  out.push(b.subarray(from, g.graph.p1));
  return concat([b.subarray(0, g.graph.start), lenField(7, concat(out)), b.subarray(g.graph.p1)]);
}

export { canSizeLora, sizeLoraSlots, slotWeights };

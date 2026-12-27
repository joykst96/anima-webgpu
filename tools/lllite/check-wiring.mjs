// 끼운 그래프의 배선 전수 검사(가중치 없이): 블록마다 self-attention q·k·v 투영을 읽는 선형층 — 본체 · LoRA · SnapRef 가지 — 이 모두 LLLite를 더한 값을 읽는가,
// 모듈이 손대지 않은 투영은 원래 값을 읽는가, 원래 입력 X를 읽는 다른 노드는 무엇인가.
//   node tools/lllite/check-wiring.mjs <자산 폴더> <그래프.onnx> [...]
import { readFileSync } from "node:fs";
import { basename, join } from "node:path";
import { addLllite } from "../../web/js/onnx-lllite.js";
import { fields, str } from "../../web/js/onnx-tap.js";
const [assets, ...files] = process.argv.slice(2);
const read = (b) => {
  let g;
  for (const f of fields(b, 0, b.length)) if (f.field === 7 && f.wire === 2) g = f;
  const nodes = [], prod = new Map();
  for (const f of fields(b, g.p0, g.p1)) {
    if (f.field !== 1 || f.wire !== 2) continue;
    const n = { ins: [], outs: [], op: "", name: "" };
    for (const x of fields(b, f.p0, f.p1)) if (x.wire === 2) x.field === 1 ? n.ins.push(str(b, x)) : x.field === 2 ? n.outs.push(str(b, x)) : x.field === 3 ? (n.name = str(b, x)) : x.field === 4 ? (n.op = str(b, x)) : 0;
    nodes.push(n);
    for (const o of n.outs) prod.set(o, n);
  }
  return { nodes, prod };
};
const PASS = new Set(["Reshape", "Cast", "Identity"]);
const root = (g, x) => { for (let p; (p = g.prod.get(x)) && (PASS.has(p.op) || (p.op === "MatMul" && /^rot_H/.test(p.ins[1]))); x = p.ins[0]); return x; };
let bad = 0;
for (const f of files) {
  const src = new Uint8Array(readFileSync(f)), a = read(src);
  for (const model of ["any", "pose"]) {
    const m = { id: "t", ...JSON.parse(readFileSync(join(assets, model + ".json"))) };
    const r = addLllite(src, [m]);
    if (!r) { console.log(basename(f), "구조를 찾지 못함"); bad++; continue; }
    const p = read(r.graph), seen = new Map(p.nodes.map((n) => [n.outs[0], n])), order = new Map();
    p.nodes.forEach((n, i) => n.outs.forEach((o) => order.set(o, i)));
    const count = {}, stray = {};
    let late = 0;
    p.nodes.forEach((n, i) => n.ins.forEach((x) => { if (order.get(x) > i) late++; }));
    // 바뀐 선형층에서 거꾸로: 새 값 lllite_t_b<블록><투영>_x
    const hit = new Set();
    for (const n of a.nodes) {
      const q = seen.get(n.outs[0]);
      if (!q || q.ins[0] === n.ins[0] || n.op === "Reshape") continue;
      const to = root(p, q.ins[0]), k = /^lllite_t_b(\d+)([qkv])_x$/.exec(to);
      const kind = /^(lora|snapref)_/.exec(n.name)?.[1] ?? "본체", named = /self_attn_([qkv])_proj/.exec(n.name)?.[1], blk = /_b(\d+)_/.exec(n.name)?.[1];
      if (!k || (named && named !== k[2]) || (kind !== "본체" && blk !== undefined && blk !== k[1])) { bad++; console.log("  잘못된 배선", n.name, to); continue; }
      count[kind + " " + k[2]] = (count[kind + " " + k[2]] ?? 0) + 1;
      hit.add(n.name);
    }
    // self-attention q·k·v 가지인데 새 값을 읽지 않는 것
    for (const n of a.nodes) { const k = /^(lora|snapref)_b\d+_self_attn_([qkv])_proj_/.exec(n.name); if (k && m.projs.includes(k[2]) && n.op === "MatMul" && !hit.has(n.name)) { const x = root(p, seen.get(n.outs[0]).ins[0]); if (!/lllite_t/.test(x) && a.prod.get(x)?.op === "Add") stray[k[1] + " " + k[2]] = (stray[k[1] + " " + k[2]] ?? 0) + 1; } }
    if (late || Object.keys(stray).length || Object.entries(count).some(([, c]) => c % 28)) bad++;
    console.log(basename(f), model, m.projs, JSON.stringify(count), "빠진 가지", JSON.stringify(stray), "순서 어긋남", late);
  }
}
console.log(bad ? `문제 ${bad}` : "전부 통과");

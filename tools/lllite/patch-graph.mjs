// web/js/onnx-lllite.js를 Node에서 돌려 패치한 그래프와 외부 데이터를 폴더에 쓴다 (check_patch.py가 ORT CPU로 대조한다).
//   node tools/lllite/patch-graph.mjs <그래프.onnx> <자산 폴더> <any,pose,…> <출력 폴더>
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { basename, join } from "node:path";
import { addLllite, binName } from "../../web/js/onnx-lllite.js";
import { f16ArrayToF32 } from "../../web/js/safetensors.js";
const [src, assets, ids, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const mods = ids.split(",").map((id) => ({ id, ...JSON.parse(readFileSync(join(assets, id + ".json"))) }));
const t0 = performance.now();
const r = addLllite(new Uint8Array(readFileSync(src)), mods);
if (!r) {
  console.log(basename(src), "구조를 찾지 못함");
  process.exit(1);
}
console.log(basename(src), `패치 ${(performance.now() - t0).toFixed(0)}ms`, r.f16 ? "fp16" : "fp32");
writeFileSync(join(out, basename(src)), r.graph);
for (const m of mods) {
  const b = readFileSync(join(assets, m.id + ".mod.bin"));
  const data = r.f16 ? b : new Uint8Array(f16ArrayToF32(new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))).buffer);
  writeFileSync(join(out, binName(m.id)), data);
}

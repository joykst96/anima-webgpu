// 브라우저 변환기 코어(web/js/convert-core.js)를 Node에서 돌려 기존 빌드와 바이트 대조한다.
//   node tools/convert-check.mjs --ckpt <anima-base-v1.0.safetensors> [--lora <turbo.safetensors>]
//        [--ref out-local/dit] [--out <임시 폴더>] [--only base|turbo] [--map web/convert/anima2b.wnn.map.json] [--snapref]
// --map: 다른 매핑표(기본은 운영 그래프용 anima2b.map.json). WebNN 그래프는 anima2b.wnn.map.json.
// --snapref: 참조 이미지(SnapRef)용 그래프(매핑표의 snapref 절)도 대조한다. 없어도 되는 그래프는 --ref에 있을 때만 본다.
// 무엇을 만드는지(그래프 · 샤드 목록 · 곁파일)는 변환기와 같은 함수(convert-core.js outputFiles)에서 받는다.
// 템플릿 그래프는 --ref의 원본을 쓰되, 패치 자리를 먼저 0으로 지운 뒤 채워서 실제로 다시 쓰는지 확인한다.
import { createHash } from "node:crypto";
import { mkdirSync, openSync, closeSync, readFileSync, readSync, writeSync, fstatSync, ftruncateSync, existsSync } from "node:fs";
import { join } from "node:path";
import { convertDit, mapGraphs, outputFiles, patchGraph } from "../web/js/convert-core.js";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, arr) => (x.startsWith("--") ? [...a, [x.slice(2), x === "--snapref" ? true : arr[i + 1]]] : a), []));
const snapref = !!args.snapref;
const map = JSON.parse(readFileSync(args.map || new URL("../web/convert/anima2b.map.json", import.meta.url)));
const ref = args.ref || "out-local/dit";
const outDir = args.out || "out-local/convert-check";
mkdirSync(outDir, { recursive: true });

const reader = (path) => {
  const fd = openSync(path, "r");
  const read = async (off, len) => {
    const b = Buffer.allocUnsafe(len);
    for (let got = 0, n; got < len; got += n) if (!(n = readSync(fd, b, got, len - got, off + got))) throw new Error(`${path}: ${off + got}에서 파일이 끝남`);
    return new Uint8Array(b.buffer, b.byteOffset, len);
  };
  return Object.assign(read, { size: fstatSync(fd).size });
};

const variants = args.only ? [args.only] : args.lora ? ["base", "turbo"] : ["base"];
const outs = {},
  fds = {};
for (const v of variants) {
  const stem = map.stems[v];
  fds[v] = map.shards.map((s) => {
    const fd = openSync(join(outDir, s.name.replace("{stem}", stem)), "w+");
    ftruncateSync(fd, s.size); // 정렬 패딩 = 0
    return fd;
  });
  outs[v] = { write: (i, off, bytes) => void writeSync(fds[v][i], bytes, 0, bytes.length, off) };
}

const t0 = performance.now();
let lastLog = 0;
// 없어도 되는 그래프는 --ref에 있는 것만 만든다(변환기도 템플릿이 없으면 건너뛴다)
const graphs = Object.fromEntries(Object.entries(mapGraphs(map, { snapref })).filter(([, g]) => !g.optional || existsSync(join(ref, g.file))));
const res = await convertDit({
  map,
  graphs,
  read: reader(args.ckpt),
  lora: args.lora ? { read: reader(args.lora), strength: 1.0 } : null,
  outs,
  onProgress: (f) => {
    const now = performance.now();
    if (now - lastLog > 5000) {
      lastLog = now;
      console.log(`  ${(f * 100).toFixed(0)}% (${((now - t0) / 1000).toFixed(0)}s)`);
    }
  },
});
for (const v of variants) fds[v].forEach(closeSync);
const tConv = (performance.now() - t0) / 1000;
console.log(`[convert] ${variants.join("+")} ${tConv.toFixed(1)}s, LoRA 모듈 ${res.loraModules}개`);

const sha = (b) => createHash("sha256").update(b).digest("hex");
let ok = true;
for (const v of variants) {
  const stem = map.stems[v];
  for (const s of map.shards) {
    const name = s.name.replace("{stem}", stem);
    const a = sha(readFileSync(join(outDir, name))),
      b = sha(readFileSync(join(ref, name)));
    ok &&= a === b;
    console.log(`[shard] ${name}: ${a === b ? "동일" : "다름"} ${a.slice(0, 16)}`);
  }
  const plan = outputFiles(map, v, { snapref });
  for (const { key: gk } of plan.graphs) {
    const g = graphs[gk];
    if (!g) {
      console.log(`[graph] ${mapGraphs(map, { snapref })[gk].file}: --ref에 없음 (없어도 되는 그래프 — 건너뜀)`);
      continue;
    }
    const tpl = new Uint8Array(readFileSync(join(ref, g.file)));
    if (createHash("sha1").update(tpl).digest("hex") !== g.sha1) {
      console.log(`[graph] ${g.file}: 템플릿 sha1 불일치`);
      ok = false;
      continue;
    }
    const wiped = tpl.slice();
    for (const p of g.patches) wiped.fill(0, p.offset, p.offset + p.length);
    const out = patchGraph(wiped, res.patches[gk]);
    const same = Buffer.compare(Buffer.from(out), Buffer.from(tpl)) === 0;
    ok &&= same;
    console.log(`[graph] ${g.file}: ${same ? "동일" : "다름"} (패치 ${g.patches.length}개)`);
  }
  for (const m of plan.manifests) {
    const f = join(ref, m.file);
    const same = existsSync(f) && readFileSync(f, "utf8") === m.text;
    ok &&= same;
    console.log(`[manifest] ${m.file}: ${same ? "동일" : "다름"}`);
  }
  // 곁파일은 템플릿 폴더에서 그대로 복사한다 — 있는지만 본다
  for (const c of plan.copies) {
    const has = existsSync(join(ref, c.file));
    if (!has && !c.optional) ok = false;
    if (!has) console.log(`[copy] ${c.file}: 없음${c.optional ? " (없어도 되는 파일)" : ""}`);
  }
  console.log(`[copy] 곁파일 ${plan.copies.length}개 확인`);
}
console.log(ok ? "[check] 통과" : "[check] 실패");
process.exit(ok ? 0 : 1);

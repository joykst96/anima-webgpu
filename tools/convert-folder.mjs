// 브라우저 변환기와 같은 결과 폴더를 Node로 만든다 — 변환 페이지의 Worker와 같은 함수(web/js/convert-core.js convertMap)에 파일 다루는 쪽만 Node fs로 붙인 것.
//   node tools/convert-folder.mjs --ckpt <체크포인트> [--lora <turbo.safetensors>] --out <폴더> [--templates out-local/dit]
//        [--webnn] [--webnn-int8] [--snapref]
//   → <out>/base/, <out>/turbo/ 에 변환 페이지가 쓰는 것과 같은 파일들(convert-meta.json은 생략)
//   --webnn / --webnn-int8: WebNN fp16 · int8 ConvRot 파일도 (변환 페이지의 두 체크박스), --snapref: 참조 이미지(SnapRef)용 그래프도
// 다른 파이프라인 산출물과 비교하거나(tools/convert-compare.py), 브라우저 없이 '사용자 설정' 폴더를 만들 때 쓴다.
import { createHash } from "node:crypto";
import { mkdirSync, openSync, closeSync, readFileSync, readSync, writeSync, writeFileSync, fstatSync, ftruncateSync, existsSync, rmSync } from "node:fs";
import { join } from "node:path";
import { convertMap, missingTemplates } from "../web/js/convert-core.js";

const argv = process.argv.slice(2);
const FLAGS = new Set(["webnn", "webnn-int8", "snapref"]);
const args = {};
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith("--")) continue;
  const k = argv[i].slice(2);
  args[k] = FLAGS.has(k) ? true : argv[++i];
}
if (!args.ckpt || !args.out) throw new Error("--ckpt, --out 필요");
const tplDir = args.templates || "out-local/dit";
const mapFile = (n) => JSON.parse(readFileSync(new URL(`../web/convert/${n}`, import.meta.url)));
const maps = [mapFile("anima2b.map.json"), ...(args.webnn ? [mapFile("anima2b.wnn.map.json")] : []), ...(args["webnn-int8"] ? [mapFile("anima2b.wnnr.map.json")] : [])];

const reader = (path) => {
  const fd = openSync(path, "r");
  const read = async (off, len) => {
    const b = Buffer.allocUnsafe(len);
    for (let got = 0, n; got < len; got += n) if (!(n = readSync(fd, b, got, len - got, off + got))) throw new Error(`${path}: ${off + got}에서 파일이 끝남`);
    return new Uint8Array(b.buffer, b.byteOffset, len);
  };
  return Object.assign(read, { size: fstatSync(fd).size });
};

const variants = args.lora ? ["base", "turbo"] : ["base"];
// 꼭 있어야 하는 템플릿이 다 있는지 먼저 본다(변환 페이지와 같은 검사)
for (const map of maps) {
  const miss = await missingTemplates({ map, variants, io: { exists: async (name) => existsSync(join(tplDir, name)) }, snapref: !!args.snapref });
  if (miss.length) throw new Error(`${tplDir}에 템플릿이 없음 (${map.format}): ${miss.slice(0, 4).join(", ")}${miss.length > 4 ? ` 외 ${miss.length - 4}개` : ""}`);
}
for (const v of variants) {
  if (existsSync(join(args.out, v))) throw new Error(`${join(args.out, v)} 이미 있음`);
  mkdirSync(join(args.out, v), { recursive: true });
}
const io = {
  template: async (name) => (existsSync(join(tplDir, name)) ? new Uint8Array(readFileSync(join(tplDir, name))) : null),
  sha1: async (bytes) => createHash("sha1").update(bytes).digest("hex"),
  open: async (v, name, size) => {
    const fd = openSync(join(args.out, v, name), "w+");
    ftruncateSync(fd, size); // 정렬 패딩 = 0
    return { write: (off, bytes) => void writeSync(fd, bytes, 0, bytes.length, off), close: () => closeSync(fd), abort: () => closeSync(fd) };
  },
  writeFile: async (v, name, bytes) => writeFileSync(join(args.out, v, name), bytes),
};

try {
  for (const map of maps) {
    const t0 = performance.now();
    const r = await convertMap({ map, variants, read: reader(args.ckpt), lora: args.lora ? { read: reader(args.lora), strength: 1.0 } : null, io, snapref: !!args.snapref });
    console.log(`[convert] ${map.format} ${variants.join("+")} ${((performance.now() - t0) / 1000).toFixed(1)}s, LoRA 모듈 ${r.loraModules}개` + (r.skipped.length ? `, 템플릿이 없어 건너뜀 ${r.skipped.length}개: ${r.skipped.join(" ")}` : ""));
  }
} catch (e) {
  for (const v of variants) rmSync(join(args.out, v), { recursive: true, force: true }); // 반쯤 쓴 결과는 남기지 않는다
  throw e;
}
console.log(`[done] ${args.out}`);

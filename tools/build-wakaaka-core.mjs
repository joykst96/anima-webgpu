// 와카아카(https://github.com/joykst96/wakaaka, MIT) 전개 엔진을 브라우저용 파일 하나로 묶는다 → web/js/vendor/wakaaka-core.js
// 자동완성 자리 판정(textcore.js)은 ComfyUI 노드(https://github.com/joykst96/comfyui-wakaaka, MIT)의 파일을 그대로 복사한다 → web/js/vendor/wakaaka-text.js
// 페이지는 빌드 도구 없이 돌아가므로 결과물을 커밋한다. 엔진 규칙이 바뀌었을 때만 다시 만든다.
//
//   node tools/build-wakaaka-core.mjs --wakaaka <저장소> --node <노드 저장소>
//   번들러는 와카아카 저장소에 깔린 것(vite의 rolldown)을 쓴다. 만든 뒤 공통 테스트 세트(conformance/expand)로 확인하고, 하나라도 다르면 쓰지 않는다.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? path.resolve(args[i + 1]) : null;
};
const WK = opt("--wakaaka"),
  NODE = opt("--node");
if (!WK || !NODE) {
  console.error("node tools/build-wakaaka-core.mjs --wakaaka <저장소> --node <노드 저장소>");
  process.exit(1);
}
const OUT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../web/js/vendor");
const commit = (dir) => execFileSync("git", ["-C", dir, "log", "-1", "--format=%h %cs"], { encoding: "utf8" }).trim();
// 묶는 소스에 커밋하지 않은 수정이 있으면 출처 표시가 거짓이 된다
const assertClean = (dir, sub) => {
  if (execFileSync("git", ["-C", dir, "status", "--porcelain", "--", sub], { encoding: "utf8" }).trim()) throw new Error(`${dir}/${sub}에 커밋하지 않은 수정이 있음`);
};
assertClean(WK, "packages/core/src");
assertClean(NODE, "web/lib/textcore.js");

const req = createRequire(path.join(WK, "apps/web/package.json"));
const { rolldown } = await import(pathToFileURL(createRequire(req.resolve("vite")).resolve("rolldown")).href);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "wakaaka-core-"));
try {
  const core = path.join(WK, "packages/core/src").replaceAll("\\", "/");
  const entry = path.join(tmp, "entry.ts");
  fs.writeFileSync(entry, `export { parse } from "${core}/parser.ts";\nexport { expand } from "${core}/expand.ts";\n`);
  const bundle = await rolldown({ input: entry, platform: "browser" });
  const file = path.join(tmp, "core.mjs");
  await bundle.write({ file, format: "esm", minify: true });

  const mod = await import(pathToFileURL(file).href);
  const dir = path.join(WK, "packages/core/conformance/expand");
  let runs = 0;
  for (const f of fs.readdirSync(dir)) {
    const t = JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
    for (const run of t.runs) {
      const r = mod.expand(t.bundle, run.seed, t.limits ? { limits: t.limits } : {});
      const same = run.error !== undefined ? !r.ok && r.error.code === run.error : r.ok && r.text === run.text;
      if (!same) throw new Error(`공통 테스트와 다름: ${f} seed ${run.seed}`);
      runs++;
    }
  }

  const zod = JSON.parse(fs.readFileSync(createRequire(path.join(WK, "packages/core/package.json")).resolve("zod/package.json"), "utf8")).version;
  const banner = `/*! 만들어진 파일 — tools/build-wakaaka-core.mjs. 와카아카 packages/core (${commit(WK)}), MIT, Copyright (c) 2026 joykst96. zod ${zod}, MIT, Copyright (c) 2025 Colin McDonnell. 라이선스 전문은 LICENSE.txt */\n`;
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(path.join(OUT, "wakaaka-core.js"), banner + fs.readFileSync(file, "utf8"));
  fs.writeFileSync(
    path.join(OUT, "wakaaka-text.js"),
    `/*! 복사한 파일 — tools/build-wakaaka-core.mjs. comfyui-wakaaka web/lib/textcore.js (${commit(NODE)}), MIT, Copyright (c) 2026 joykst96. 라이선스 전문은 LICENSE.txt */\n` +
      fs.readFileSync(path.join(NODE, "web/lib/textcore.js"), "utf8").replaceAll("\r\n", "\n"),
  );
  const lic = (title, p) => `${title}\n\n${fs.readFileSync(p, "utf8").replaceAll("\r\n", "\n").trim()}\n`;
  fs.writeFileSync(
    path.join(OUT, "LICENSE.txt"),
    [
      lic("wakaaka (wakaaka-core.js)", path.join(WK, "LICENSE")),
      lic("comfyui-wakaaka (wakaaka-text.js)", path.join(NODE, "LICENSE")),
      lic("zod (wakaaka-core.js)", path.join(path.dirname(createRequire(path.join(WK, "packages/core/package.json")).resolve("zod/package.json")), "LICENSE")),
    ].join("\n----\n\n"),
  );
  console.log(`공통 테스트 ${runs}회 일치 · ${fs.statSync(path.join(OUT, "wakaaka-core.js")).size} bytes`);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

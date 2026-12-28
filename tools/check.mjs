// 모델 · GPU 없이 도는 검사를 한 번에 돌린다 (의존성 없음): node tools/check.mjs [--root <레포 사본>]
//   - JS 문법: web/ · tools/의 .js · .mjs 전부 (페이지 코드는 모두 ES 모듈)
//   - web/의 상대 경로 import · Worker · <script src> · <link href>가 가리키는 파일이 있는가 (새 파일을 커밋하지 않은 경우를 잡는다)
//   - 엔진 모듈(js/engine-ops.js가 가져오는 것)이 화면 요소를 직접 만지지 않는가, 화면 모듈(js/main.js가 가져오는 것)이 엔진을 메인 스레드로 끌어오지 않는가
//   - tools/i18n-check.mjs (화면 문구) · tools/spectrum-check.mjs (Spectrum 스케줄 · 예측식)
// 하나라도 실패하면 종료 코드 1. --root는 다른 폴더의 레포(예: git archive로 푼 커밋)를 검사할 때 쓴다.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const i = process.argv.indexOf("--root");
const ROOT = i >= 0 ? path.resolve(process.argv[i + 1]) : path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
let failed = 0;
const report = (ok, name, detail = "") => {
  if (!ok) failed++;
  console.log(`${ok ? "통과" : "실패"}  ${name}${detail ? "\n" + detail.trimEnd().replace(/^/gm, "      ") : ""}`);
};

// 문법: 확장자와 상관없이 모듈로 읽히도록 표준 입력으로 넘긴다
const syntax = (file) =>
  new Promise((done) => {
    const p = spawn(process.execPath, ["--input-type=module", "--check"], { stdio: ["pipe", "ignore", "pipe"] });
    let err = "";
    p.stderr.on("data", (d) => (err += d));
    p.stdin.on("error", () => {});
    p.on("close", (code) => done(code ? `${path.relative(ROOT, file)}\n${err.split("\n").slice(0, 5).join("\n")}` : ""));
    p.stdin.end(fs.readFileSync(file));
  });
const files = ["web", "tools"].flatMap((dir) =>
  fs.readdirSync(path.join(ROOT, dir), { recursive: true, withFileTypes: true })
    .filter((e) => e.isFile() && /\.m?js$/.test(e.name))
    .map((e) => path.join(e.parentPath, e.name)));
const errors = [], queue = [...files];
await Promise.all(Array.from({ length: Math.min(8, os.availableParallelism()) }, async () => {
  for (let f; (f = queue.pop()); ) {
    const e = await syntax(f);
    if (e) errors.push(e);
  }
}));
report(files.length > 0 && !errors.length, `JS 문법 (${files.length}개)`, errors.join("\n"));

// 가리키는 파일: 코드는 그 파일 기준, HTML은 그 페이지 기준 (주소 · 절대 경로 · 만들어 붙이는 경로는 뺀다)
const missing = [];
let refs = 0;
const inWeb = files.filter((f) => f.startsWith(path.join(ROOT, "web") + path.sep));
const pages = fs.readdirSync(path.join(ROOT, "web"), { recursive: true }).filter((f) => f.endsWith(".html")).map((f) => path.join(ROOT, "web", f));
for (const f of [...inWeb, ...pages]) {
  const src = fs.readFileSync(f, "utf8");
  const found = [...src.matchAll(/(?:\bfrom\s*|\bimport\s*\(?\s*|\bnew URL\(\s*)["'](\.\.?\/[^"'${}]+)["']/g)];
  for (const m of src.matchAll(/\bworkerUrl\(\s*"([^"]+)"/g)) found.push([m[0], path.relative(path.dirname(f), path.join(ROOT, "web/workers", m[1]))]); // js/i18n.js workerUrl()
  if (f.endsWith(".html")) found.push(...src.matchAll(/<(?:script|link|img)\b[^>]*?\s(?:src|href)="(?![a-z]+:|\/|#)([^"]+)"/g));
  for (const [, ref] of found) {
    refs++;
    if (!fs.existsSync(path.join(path.dirname(f), ref.replace(/[?#].*$/, "")))) missing.push(`${path.relative(ROOT, f)} → ${ref}`);
  }
}
report(refs > 0 && !missing.length, `가리키는 파일 (${refs}곳)`, missing.join("\n"));

// 엔진과 화면의 경계: 엔진은 워커에서 돈다(js/engine.js). 엔진이 가져오는 모듈은 화면 요소를 만지지 않아야 하고(js/host.js로만 알린다),
// 화면이 가져오는 모듈에 ORT를 불러오는 것이 섞이면 메인 스레드에 엔진이 하나 더 생긴다
const graphFrom = (name) => {
  const seen = new Set([path.join(ROOT, "web/js", name)].filter((f) => fs.existsSync(f)));
  for (const f of seen) for (const m of fs.readFileSync(f, "utf8").matchAll(/(?:\bfrom|^import)\s*"(\.\.?\/[^"]+)"/gm)) seen.add(path.join(path.dirname(f), m[1])); // 도는 중에 더한 것도 이어서 본다
  return [...seen];
};
const engine = graphFrom("engine-ops.js"), page = graphFrom("main.js");
const crossed = [
  ...engine.filter((f) => /\bdom\.js"|\bdocument\.(getElementById|querySelector|createElement|body)/.test(fs.readFileSync(f, "utf8"))).map((f) => `엔진이 화면을 만짐: ${path.relative(ROOT, f)}`),
  ...page.filter((f) => ["ort.js", "tokenizer.js", "loader.js", "generate.js"].includes(path.basename(f))).map((f) => `화면이 엔진을 불러옴: ${path.relative(ROOT, f)}`),
];
report(engine.length > 1 && page.length > 1 && !crossed.length, `엔진과 화면의 경계 (엔진 ${engine.length}개 · 화면 ${page.length}개)`, crossed.join("\n"));

for (const name of ["i18n-check.mjs", "spectrum-check.mjs"]) {
  const r = spawnSync(process.execPath, [path.join(ROOT, "tools", name)], { encoding: "utf8" });
  report(r.status === 0, `tools/${name}`, r.status === 0 ? "" : r.stdout + r.stderr);
}
process.exitCode = failed ? 1 : 0;

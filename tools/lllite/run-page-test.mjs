// 구도 제어 페이지 시험 실행: node tools/lllite/run-page-test.mjs <이름> '<CFG json>|@파일' [--url http://localhost:5179/] [--mon]
// 그림은 out-local/lllite-test/out/<이름>/<label>.png, 요약은 같은 폴더의 result.json. 저장소 루트에서(dev 서버가 떠 있어야 한다).
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
const [name, cfg, ...rest] = process.argv.slice(2);
const url = rest.includes("--url") ? rest[rest.indexOf("--url") + 1] : "http://localhost:5179/";
const dir = `out-local/lllite-test/out/${name}`;
mkdirSync(dir, { recursive: true });
const js = readFileSync(new URL(rest.includes("--preproc") ? "preproc-test.js" : "page-test.js", import.meta.url), "utf8").replace("/*CFG*/{}", () => (cfg.startsWith("@") ? readFileSync(cfg.slice(1), "utf8") : cfg));
writeFileSync(`${dir}/run.js`, js);
const raw = execFileSync("node", ["tools/webnn/webnn-bench-run.mjs", url, `${dir}/run.js`, "--timeout", "560000", ...(rest.includes("--mon") ? ["--mon"] : []), ...(/"precision": *"webnn"/.test(js) ? ["--extra", "--webnn-ort-ignore-ihv-eps --disable-features=WebNNCompilerProcess"] : [])], { encoding: "utf8", maxBuffer: 1 << 28 });
let j;
try {
  j = JSON.parse(raw.replace(/^[^{]*/, ""));
} catch {
  console.log(raw.slice(0, 3000));
  process.exit(1);
}
for (const r of j.runs ?? []) {
  writeFileSync(`${dir}/${r.label}.png`, Buffer.from(r.png.split(",")[1], "base64"));
  delete r.png;
  console.log(r.label.padEnd(16), `${r.s}s`, "로드", r.reload, r.precision, `[${r.mods}]`, r.hash, "|", r.stat, r.log.length ? "\n    " + r.log.join("\n    ") : "");
}
writeFileSync(`${dir}/result.json`, JSON.stringify(j, null, 1));
if (j.errors?.length) console.log(rest.includes("--preproc") ? "결과:" : "오류:", j.errors, "\n", (j.log ?? []).join("\n "));
if (j.mon) for (const m of j.mon) console.log(m.label, "GPU 최대", m.gpu_max_gb, "GB");

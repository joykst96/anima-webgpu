// WebNN 안내 페이지(web/webnn-guide/)에 넣는 사진을 다시 찍는다 (Node 22+). Chrome 화면이 바뀌면 다시 돌린다.
// 별도 Chrome(임시 프로필)을 띄워 CDP로 화면을 받는다 — 평소 프로필은 건드리지 않는다.
//   node tools/webnn/webnn-guide-shots.mjs flags                       → flags-1.png(찾은 직후) · flags-2.png(Enabled로 바꾼 뒤)
//   node tools/webnn/webnn-guide-shots.mjs app http://localhost:5176/  → app-1.png(고급 옵션에서 WebNN을 고른 화면)   (dev 서버가 떠 있어야 한다. 모델은 올리지 않는다)
//   [--out web/webnn-guide/img] [--chrome <path>] [--port 9334] [--probe]   (--probe: flags 화면의 플래그 정보만 출력)
import { spawn, execSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const args = process.argv.slice(2);
const opt = (n, d) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : d; };
const mode = args[0];
const FLAG = "web-machine-learning-neural-network";
const url = mode === "flags" ? `chrome://flags/#${FLAG}` : args[1];
const outDir = opt("--out", path.join(import.meta.dirname, "..", "..", "web", "webnn-guide", "img"));
const PORT = +opt("--port", "9334");
const CHROME = opt("--chrome", "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe");
const profile = path.join(import.meta.dirname, "chrome-profile-" + Date.now());
const [W, H] = mode === "flags" ? [1000, 560] : [1100, 760];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const chrome = spawn(CHROME, [
  `--user-data-dir=${profile}`, `--remote-debugging-port=${PORT}`, "--no-first-run", "--no-default-browser-check", `--window-size=${W + 40},${H + 160}`,
  ...(mode === "app" ? ["--enable-features=WebMachineLearningNeuralNetwork"] : []), mode === "flags" ? "about:blank" : url,
], { stdio: "ignore" }); // chrome:// 주소는 명령줄로 주면 열리지 않는다(새 탭이 뜬다) → 빈 탭을 열고 CDP로 옮겨 간다

try {
  let t = null;
  for (let i = 0; i < 60 && !t; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`, { signal: AbortSignal.timeout(1500) })).json();
      t = list.find((x) => x.type === "page" && (mode === "flags" || x.url.startsWith(url.split("#")[0])));
    } catch {}
    if (!t) await sleep(500);
  }
  if (!t) throw new Error("CDP 대상 페이지를 찾지 못함: " + JSON.stringify(await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json().then((l) => l.map((x) => [x.type, x.url])).catch((e) => String(e))));
  const ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let id = 0; const pending = new Map();
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
  const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evalJs = async (expression) => {
    const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.error || r.result.exceptionDetails) throw new Error(JSON.stringify(r.error ?? r.result.exceptionDetails.exception?.description ?? r.result.exceptionDetails));
    return r.result.result.value;
  };
  const shot = async (name) => {
    const r = await send("Page.captureScreenshot", { format: "png" });
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, name), Buffer.from(r.result.data, "base64"));
    console.log("[save]", path.join(outDir, name));
  };
  await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  if (mode === "flags") {
    const nav = await send("Page.navigate", { url });
    if (nav.error || nav.result.errorText) throw new Error("chrome://flags로 가지 못함: " + JSON.stringify(nav.error ?? nav.result.errorText));
  }
  await sleep(2500);

  if (mode === "flags") {
    // 그림자 DOM을 따라 내려가며 이 플래그의 항목을 찾는다
    const FIND = `(() => { const walk = (root) => { for (const el of root.querySelectorAll("*")) { if (el.id === "${FLAG}") return el; if (el.shadowRoot) { const r = walk(el.shadowRoot); if (r) return r; } } return null; }; return walk(document); })()`;
    const info = await evalJs(`(() => { const el = ${FIND}; if (!el) return null; const root = el.shadowRoot ?? el; const sel = root.querySelector("select"); return { tag: el.tagName, text: (root.textContent || "").replace(/\\s+/g, " ").trim().slice(0, 400), options: sel ? [...sel.options].map((o) => o.textContent.trim()) : null, value: sel ? sel.options[sel.selectedIndex].textContent.trim() : null }; })()`);
    console.log(JSON.stringify({ chrome: await evalJs("navigator.userAgent"), flag: info }, null, 1));
    if (!info) throw new Error(`chrome://flags에서 #${FLAG} 항목을 찾지 못함 — 플래그 이름이 바뀌었을 수 있다`);
    if (!args.includes("--probe")) {
      await evalJs(`(() => { ${FIND}.scrollIntoView({ block: "center" }); })()`);
      await sleep(600);
      await shot("flags-1.png");
      await evalJs(`(() => { const el = ${FIND}; const sel = (el.shadowRoot ?? el).querySelector("select"); const i = [...sel.options].findIndex((o) => /^Enabled$/i.test(o.textContent.trim())); sel.selectedIndex = i; sel.dispatchEvent(new Event("change", { bubbles: true })); })()`);
      await sleep(1200);
      await shot("flags-2.png");
    }
  } else {
    await evalJs(`new Promise((r) => { const w = () => (document.getElementById("btnAdvanced") ? r(1) : setTimeout(w, 200)); w(); })`);
    await sleep(3000);
    await evalJs('document.getElementById("webnnDialog")?.close()'); // 방문 권유 모달(webnn-suggest.js)이 떠 있으면 닫는다
    console.log(JSON.stringify({ webnn: await evalJs('"ml" in navigator') }));
    await evalJs(`(() => { document.getElementById("btnAdvanced").click(); const r = document.querySelector('#advDialog input[name="precision"][value="webnn"]'); r.click(); })()`);
    await sleep(800);
    await shot("app-1.png");
    // 시험용 Chrome의 설정 저장소는 프로필과 함께 지워진다
  }
  ws.close();
} catch (e) {
  console.error("실패:", e.message);
  process.exitCode = 1;
} finally {
  try { execSync(`taskkill /PID ${chrome.pid} /T /F`, { stdio: "ignore" }); } catch {}
  await sleep(2500);
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch {}
  process.exit();
}

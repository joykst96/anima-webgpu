// 베이스 모델을 표준 커널(WebGPU — 연산 정밀도 '빠르게'·'표준')로 올리려 할 때 WebNN을 권하는 안내 모달.
// 베이스 모델은 30스텝 × (조건 + 무조건)이라 표준 커널에서 한 장에 1분이 넘고, WebNN에서는 3배쯤 빠르다
// (RTX 5070 Ti · 1024² 실측 2026-11-29: '빠르게' 78.4초 · '표준' 87.8초 → WebNN fp16 25.8초).
// '모델 로드' 버튼에서만 묻는다 — LoRA 반영·옵션 적용처럼 이미 올린 모델을 다시 올리는 경로(loadAll 직접 호출)는 묻지 않는다.
import { $ } from "./dom.js";
import { MODELS } from "./config.js";
import { ditSessions, loadAll } from "./loader.js";
import { HAS_WEBNN } from "./ort.js";
import { saveSettings, settings } from "./settings.js";

// 베이스 모델인가: Turbo가 아니고 기본 CFG가 1보다 큰 서버 모델. 사용자 설정(직접 고른) 모델은 묻지 않는다.
const isBase = (key) => {
  const m = MODELS[key];
  return key !== "custom" && !!m && !!m.dit && !/_turbo\d*_/.test(m.dit) && m.cfg > 1;
};
const headOk = async (u) => {
  const r = await fetch(u, { method: "HEAD" }).catch(() => null);
  return !!(r && r.ok);
};
// 이 모델에 WebNN 그래프가 있는가 — 없으면 권할 것이 없다 (loader.js loadWebnnDit가 찾는 이름: NegPip판 먼저)
const hasWebnnGraph = async (key) => {
  const stem = MODELS[key].dit.replace(/\.onnx$/, "");
  return (await headOk(stem + "_wnndn.onnx")) || (await headOk(stem + "_wnnd.onnx"));
};

async function shouldWarn(key) {
  if (settings.baseKernelWarn === false || settings.precision === "webnn") return false;
  if (!isBase(key) || ditSessions[key]) return false; // 이미 올라와 있으면 다시 묻지 않는다
  return hasWebnnGraph(key);
}

// 모달을 띄우고 고른 것을 돌려준다: "webnn"(WebNN으로 바꿔서 로드) | "keep"(지금 설정으로 로드) | "cancel"(닫음 — 로드하지 않는다)
function ask() {
  const dlg = $("kernelDialog");
  $("kernelSkip").checked = false;
  $("btnKernelWebnn").hidden = !HAS_WEBNN;
  $("kernelNote").textContent = HAS_WEBNN
    ? "WebNN 전용 가중치(약 3.7GB)를 처음 한 번 따로 내려받습니다. GPU 메모리가 8GB 이하이면 권하지 않습니다. 고급 옵션(톱니바퀴)에서 언제든 되돌릴 수 있습니다."
    : "이 브라우저에서는 WebNN이 꺼져 있습니다. 'WebNN 켜는 방법'대로 켜고(브라우저를 한 번 다시 시작합니다) 돌아와, 고급 옵션(톱니바퀴)에서 WebNN을 고르세요.";
  return new Promise((resolve) => {
    $("btnKernelWebnn").onclick = () => dlg.close("webnn");
    $("btnKernelKeep").onclick = () => dlg.close("keep");
    dlg.addEventListener(
      "close",
      () => {
        if ($("kernelSkip").checked) {
          settings.baseKernelWarn = false;
          saveSettings();
        }
        resolve(dlg.returnValue === "webnn" || dlg.returnValue === "keep" ? dlg.returnValue : "cancel");
      },
      { once: true },
    );
    dlg.returnValue = "";
    dlg.showModal();
  });
}

// '모델 로드' 버튼
async function loadWithKernelCheck() {
  const key = $("modelSel").value;
  if (!(await shouldWarn(key).catch(() => false))) return loadAll();
  const choice = await ask();
  if (choice === "cancel") return;
  if (choice === "webnn") {
    settings.precision = "webnn";
    saveSettings();
  }
  return loadAll();
}

export { loadWithKernelCheck };

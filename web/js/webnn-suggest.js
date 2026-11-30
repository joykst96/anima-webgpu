// 방문했을 때 WebNN을 쓰고 있지 않으면 권하는 모달 (#webnnDialog). 그래프의 막대는 index.html에 실측값(--v, 초)으로 적혀 있다.
// 두 경우가 있고 권하는 행동이 다르다:
//   flag   — 브라우저에 WebNN이 없음(Chrome 플래그 꺼짐) → 켜는 방법 안내 페이지
//   switch — 브라우저에는 있는데 연산 정밀도 설정이 WebNN이 아님 → 설정을 바꾼다
// 권하지 않는 환경은 webnn-support.js가 거른다. '베이스 모델 + 표준 커널' 안내(kernel-warn.js)와 같은 권유라,
// 이번 방문에 이 모달을 띄웠거나 3일간 숨긴 동안에는 그 안내를 띄우지 않고(webnnSuggestMuted),
// 그 안내에서 '다시 보지 않기'를 누른 사람에게는 이 모달도 띄우지 않는다.
import { $, log } from "./dom.js";
import { ditSessions, loadState } from "./loader.js";
import { HAS_WEBNN } from "./ort.js";
import { PRECISION_LABEL, saveSettings, settings } from "./settings.js";
import { HIDE_KEY, gpuOk, hasWebnnGraph, isGuidedChrome, isHidden, isWindowsDesktop, webglRenderer } from "./webnn-support.js";

let shown = false; // 이번 방문에 띄웠는가
let hiddenNow = false; // 이번 방문에 '3일간 열지 않기'를 골랐는가 (저장소가 막혀 있어도 이번 방문에는 지킨다)

const hidden = () => {
  if (hiddenNow) return true;
  try {
    return isHidden(localStorage.getItem(HIDE_KEY), Date.now());
  } catch {
    return false;
  }
};
const hide = () => {
  hiddenNow = true;
  try {
    localStorage.setItem(HIDE_KEY, String(Date.now()));
  } catch {
    /* 저장 불가 — 이번 방문에서만 유지 */
  }
};
const webnnSuggestMuted = () => shown || hidden();

// 무엇을 권할지: "flag" | "switch" | null(권하지 않음)
async function suggestKind(adapter) {
  if (HAS_WEBNN && settings.precision === "webnn") return null;
  if (settings.baseKernelWarn === false || settings.lowVram || hidden()) return null; // 저VRAM 모드 = 8GB급이라고 스스로 고른 것
  const ua = navigator.userAgentData;
  if (!(HAS_WEBNN ? isWindowsDesktop(ua) : isGuidedChrome(ua))) return null;
  if (!gpuOk(adapter.info, webglRenderer())) return null;
  if (!(await hasWebnnGraph($("modelSel").value))) return null;
  return HAS_WEBNN ? "switch" : "flag";
}

function open(kind) {
  const dlg = $("webnnDialog"),
    isSwitch = kind === "switch";
  $("webnnLead").textContent = isSwitch
    ? `이 브라우저는 WebNN을 쓸 수 있는데, 지금 연산 정밀도는 '${PRECISION_LABEL[settings.precision]}'(표준 커널)입니다. WebNN으로 바꾸면 한 장 만드는 시간이 3분의 1쯤으로 줄어듭니다.`
    : "이 브라우저는 WebNN이 꺼져 있어 표준 커널로 만듭니다. WebNN을 켜면 같은 GPU로 한 장 만드는 시간이 3분의 1쯤으로 줄어듭니다.";
  $("webnnNote").textContent =
    (isSwitch ? "고급 옵션(톱니바퀴)에서 언제든 되돌릴 수 있습니다. " : "Chrome 설정 하나를 바꾸고 다시 시작하면 됩니다(1분). 받아 둔 모델은 지워지지 않습니다. ") +
    "WebNN 전용 가중치(약 3.7GB)는 처음 한 번 따로 내려받습니다. GPU 메모리가 8GB 이하이면 권하지 않습니다.";
  $("btnWebnnSwitch").hidden = !isSwitch;
  $("lnkWebnnGuide").hidden = isSwitch;
  $("webnnSkip").checked = false;
  $("btnWebnnClose").onclick = () => dlg.close();
  $("lnkWebnnGuide").onclick = () => dlg.close(); // 안내는 새 탭에서 열린다
  $("btnWebnnSwitch").onclick = () => {
    settings.precision = "webnn";
    saveSettings();
    log("연산 정밀도를 WebNN으로 바꿈 — 모델을 로드할 때 적용", "ok");
    dlg.close();
  };
  dlg.addEventListener("close", () => $("webnnSkip").checked && hide(), { once: true });
  shown = true;
  dlg.showModal();
  dlg.focus(); // 처음 초점을 버튼에 두지 않는다 — 글을 쓰던 사람의 Enter·스페이스가 무언가를 누르지 않게
}

// adapter: main.js가 쓸 수 있다고 확인한 WebGPU 어댑터
async function suggestWebnn(adapter) {
  const kind = await suggestKind(adapter);
  if (!kind) return;
  // 확인하는 사이에 다른 창을 열었거나 로드를 시작했으면 끼어들지 않는다
  if (document.querySelector("dialog[open]") || loadState.loading || Object.keys(ditSessions).length) return;
  open(kind);
}

export { suggestWebnn, webnnSuggestMuted };

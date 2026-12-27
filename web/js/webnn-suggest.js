// 방문했을 때 WebNN을 쓰고 있지 않으면 권하는 모달 (#webnnDialog). 그래프의 막대는 index.html에 실측값(--v, 초)으로 적혀 있다.
// 세 경우가 있고 권하는 행동이 다르다:
//   flag   — 브라우저에 WebNN이 없음(Chrome 플래그 꺼짐) → 바로 가기 만드는 방법 안내 페이지
//   switch — 브라우저에는 있는데 연산 정밀도 설정이 WebNN이 아님 → 설정을 바꾼다
//   ep     — switch와 같지만 WebNN이 DirectML이 아닌 실행기로 돎 → DirectML로 여는 바로 가기 만드는 방법(#webnnEpDialog). 모델 로드가 이 이유로 막혔을 때도 같은 창을 띄운다
// 권하지 않는 환경은 webnn-support.js가 거른다. '베이스 모델 + 표준 커널' 안내(kernel-warn.js)와 같은 권유라,
// 이번 방문에 이 모달을 띄웠거나 3일간 숨긴 동안에는 그 안내를 띄우지 않고(webnnSuggestMuted),
// 그 안내에서 '다시 보지 않기'를 누른 사람에게는 이 모달도 띄우지 않는다.
// GPU 메모리 8GB: fp16 가중치는 들어가지 않고 int8 가중치는 들어간다. 16GB 카드(RTX 5070 Ti)에서 다른 프로세스가 메모리를 잡아 브라우저 몫을
// 6.7~7.2GB로 줄여 잰 값(2026-12-02, 픽셀 헤드 디코드 · 1024²): int8 Turbo 4.4초 · 베이스 18~19초로 16GB일 때와 같고, fp16은 한 장 127초.
// 실제 8GB 카드로 잰 값은 없다. 그래서 두 안내 창에 'int8 가중치로' 체크를 두고(바꾸는 버튼이 가중치도 함께 정한다), 8GB 이하가 확실한 GPU에
// 먼저 권하지 않는 것(webnn-support.js gpuOk)은 그대로 둔다.
import { $, log } from "./dom.js";
import { ditSessions, loadState } from "./loader.js";
import { HAS_WEBNN } from "./ort.js";
import { PRECISION_LABEL, saveSettings, settings } from "./settings.js";
import { HIDE_KEY, gpuOk, hasWebnnGraph, isGuidedChrome, isHidden, isSmallGpu, isWindowsDesktop, webglRenderer } from "./webnn-support.js";
import { shortcutBrowser, shortcutLine, webnnIsDirectml } from "./webnn-provider.js";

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

// ── 두 안내 창(이 모달 · kernel-warn.js)이 같이 쓰는 것: 가중치 안내 글과 'int8 가중치로' 체크 ──
// check: 창에 'int8 가중치로' 체크가 보이는가 (WebNN이 꺼진 브라우저에서는 바꿀 것이 없어 고급 옵션을 가리킨다)
const weightsNote = (check) =>
  "WebNN 전용 가중치는 처음 한 번 따로 내려받습니다(fp16 약 3.7GB · int8 약 2GB). " +
  `GPU 메모리가 8GB이면 ${check ? "아래의 'int8 가중치로'를 체크하세요" : "WebNN을 고른 뒤 고급 옵션에서 int8 가중치를 고르세요"} — ` +
  "fp16은 8GB에 다 들어가지 않아 한 장에 2분쯤 걸립니다(16GB 카드에서 8GB를 흉내 내 잰 값이고, 실제 8GB 카드로는 재지 못했습니다). 8GB보다 작으면 권하지 않습니다.";
let adapterInfo = null; // suggestWebnn이 받아 둔 GPUAdapter.info
let rendererName; // WebGL의 그래픽 이름 — 처음 물을 때 한 번만 읽는다(읽으려면 WebGL 컨텍스트를 만든다)
const renderer = () => (rendererName ??= webglRenderer());
// 이름으로 보아 GPU 메모리가 8GB 이하인 것이 확실한가 — 방문 모달은 이런 GPU에 뜨지 않으므로, 베이스 모델 안내(kernel-warn.js)에서만 참이 된다
const smallGpu = () => !!adapterInfo && isSmallGpu(adapterInfo, renderer());
// 체크의 처음 값: 이미 int8을 골라 둔 사람, 8GB 이하가 확실한 GPU
const int8Default = () => settings.webnnWeights === "int8" || smallGpu();
// 연산 정밀도를 WebNN으로 바꾼다. int8 = 'int8 가중치로' 체크 상태 — 가중치도 그에 맞춘다
function switchToWebnn(int8) {
  settings.precision = "webnn";
  settings.webnnWeights = int8 ? "int8" : "fp16";
  saveSettings();
}

// 무엇을 권할지: "flag" | "switch" | "ep" | null(권하지 않음)
async function suggestKind(adapter) {
  if (HAS_WEBNN && settings.precision === "webnn") return null;
  if (settings.baseKernelWarn === false || settings.lowVram || hidden()) return null; // 저VRAM 모드 = 8GB급이라고 스스로 고른 것
  const ua = navigator.userAgentData;
  if (!(HAS_WEBNN ? isWindowsDesktop(ua) : isGuidedChrome(ua))) return null;
  if (!gpuOk(adapter.info, renderer())) return null;
  if (!(await hasWebnnGraph($("modelSel").value))) return null;
  if (!HAS_WEBNN) return "flag";
  return (await webnnIsDirectml()) === false ? "ep" : "switch";
}

function open(kind) {
  const dlg = $("webnnDialog"),
    isSwitch = kind === "switch";
  $("webnnLead").textContent = isSwitch
    ? `이 브라우저는 WebNN을 쓸 수 있는데, 지금 연산 정밀도는 '${PRECISION_LABEL[settings.precision]}'(표준 커널)입니다. WebNN으로 바꾸면 한 장 만드는 시간이 3분의 1쯤으로 줄어듭니다.`
    : "이 브라우저는 WebNN이 꺼져 있어 표준 커널로 만듭니다. WebNN을 켜면 같은 GPU로 한 장 만드는 시간이 3분의 1쯤으로 줄어듭니다.";
  $("webnnNote").textContent =
    (isSwitch ? "고급 옵션(톱니바퀴)에서 언제든 되돌릴 수 있습니다. " : "바탕 화면에 바로 가기를 하나 만들고 그것으로 열면 됩니다(1분). ") + weightsNote(isSwitch);
  $("webnnInt8Row").hidden = !isSwitch;
  $("webnnInt8").checked = int8Default();
  $("btnWebnnSwitch").hidden = !isSwitch;
  $("lnkWebnnGuide").hidden = isSwitch;
  $("webnnSkip").checked = false;
  $("btnWebnnClose").onclick = () => dlg.close();
  $("lnkWebnnGuide").onclick = () => dlg.close(); // 안내는 새 탭에서 열린다
  $("btnWebnnSwitch").onclick = () => {
    const int8 = $("webnnInt8").checked;
    switchToWebnn(int8);
    log(`연산 정밀도를 WebNN${int8 ? "(int8 가중치)" : ""}으로 바꿈 — 모델을 로드할 때 적용`, "ok");
    dlg.close();
  };
  dlg.addEventListener("close", () => $("webnnSkip").checked && hide(), { once: true });
  shown = true;
  dlg.showModal();
  dlg.focus(); // 처음 초점을 버튼에 두지 않는다 — 글을 쓰던 사람의 Enter·스페이스가 무언가를 누르지 않게
}

// DirectML로 여는 바로 가기 만드는 방법. visit = 방문했을 때 권하는 것(아니면 모델 로드가 막혀서 뜬 것)
function openEp(visit) {
  const dlg = $("webnnEpDialog");
  if (dlg.open) return;
  $("webnnEpLead").textContent = visit
    ? "WebNN을 쓰면 한 장 만드는 시간이 3분의 1쯤으로 줄어듭니다. 다만 이 브라우저는 WebNN을 느린 방식으로 돌리고 있어, 바탕 화면에 바로 가기를 만들어 그것으로 열어야 합니다."
    : "WebNN으로 모델을 올리지 않았습니다. 이 브라우저는 WebNN을 다른 방식(WebGPU)으로 돌려서 3배쯤 느리고 그림도 달라질 수 있습니다. 바탕 화면에 바로 가기를 만들어 그것으로 열면 제 속도(DirectML)로 돕니다.";
  const picks = $("webnnEpPick").querySelectorAll("button");
  const pick = (browser) => {
    $("webnnEpCmd").textContent = shortcutLine(browser);
    for (const p of picks) p.setAttribute("aria-pressed", String(p.dataset.browser === browser));
  };
  for (const p of picks) p.onclick = () => pick(p.dataset.browser);
  pick(shortcutBrowser());
  $("webnnEpSkipRow").hidden = !visit;
  $("webnnEpSkip").checked = false;
  $("btnWebnnEpClose").onclick = () => dlg.close();
  $("btnWebnnEpCopy").onclick = async () => {
    const ok = await navigator.clipboard.writeText($("webnnEpCmd").textContent).then(
      () => true,
      () => false,
    );
    $("btnWebnnEpCopy").textContent = ok ? "복사됨" : "직접 복사하세요";
    setTimeout(() => ($("btnWebnnEpCopy").textContent = "복사"), 2000);
  };
  dlg.addEventListener("close", () => $("webnnEpSkip").checked && hide(), { once: true });
  dlg.showModal();
  dlg.focus();
}
document.addEventListener("anima:webnn-not-directml", () => {
  $("advDialog").close(); // '지금 적용'으로 불렀으면 고급 옵션 창이 열려 있다
  openEp(false);
});

// adapter: main.js가 쓸 수 있다고 확인한 WebGPU 어댑터
async function suggestWebnn(adapter) {
  adapterInfo = adapter.info; // 베이스 모델 안내(kernel-warn.js)가 'int8 가중치로'의 처음 값을 정할 때 쓴다
  const kind = await suggestKind(adapter);
  if (!kind) return;
  // 확인하는 사이에 다른 창을 열었거나 로드를 시작했으면 끼어들지 않는다
  if (document.querySelector("dialog[open]") || loadState.loading || Object.keys(ditSessions).length) return;
  if (kind === "ep") {
    shown = true;
    openEp(true);
  } else open(kind);
}

export { int8Default, suggestWebnn, switchToWebnn, webnnSuggestMuted, weightsNote };

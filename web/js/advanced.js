// 고급 옵션 모달 (모델 행의 톱니바퀴). 연산 정밀도(표준/빠르게/WebNN) + 속도 옵션(EasyCache, Spectrum) + 메모리(픽셀 헤드 디코드, 저VRAM 모드).
// 설정은 settings.js에 저장되고, 실제 반영은 모델 로드 시점(loader.js loadAll — 상주 DiT의 요청 모드와 다르면 다시 올림).
import { $t } from "./i18n.js";
import { $ } from "./dom.js";
import { PATHS } from "./config.js";
import { ditSessions, loadAll, loadState, sess } from "./engine.js";
import { PIXEL_FEAT } from "./onnx-tap.js";
import { HAS_WEBNN } from "./caps.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload } from "./reload.js";
import { PRECISION_LABEL, saveSettings, settings } from "./settings.js";

function refresh() {
  const dlg = $("advDialog");
  for (const r of dlg.querySelectorAll('input[name="precision"]')) {
    r.checked = r.value === settings.precision;
    r.disabled = loadState.loading || (r.value === "webnn" && !HAS_WEBNN); // 로드 도중 바꾸면 요청 모드와 실제 그래프가 어긋난다
  }
  // WebNN 가중치(fp16/int8)는 WebNN을 골랐을 때만 의미가 있다
  for (const r of dlg.querySelectorAll('input[name="webnnWeights"]')) {
    r.checked = r.value === settings.webnnWeights;
    r.disabled = loadState.loading || !HAS_WEBNN || settings.precision !== "webnn";
  }
  if (!HAS_WEBNN)
    $("advWebnnNote").textContent =
      $t("advanced.webnnOff");
  const dit = ditSessions[$("modelSel").value];
  const btn = $("btnAdvApply");
  let status;
  if (!dit) {
    status = $t("advanced.modelNotLoaded");
    btn.hidden = true;
  } else {
    status = $t("advanced.loadedModel", { v: PRECISION_LABEL[dit.precision], x: dit.weights ? " " + dit.weights : "" });
    if (dit.precision !== dit.requested)
      status += dit.requested === "webnn" ? $t("advanced.webnnFellBack") : $t("advanced.graphNotOnServer", { v: PRECISION_LABEL[dit.requested] });
    else if (dit.weights && dit.weights !== dit.requestedWeights) status += $t("advanced.int8Missing");
    const pending = ditNeedsReload(dit);
    if (pending) {
      const what = [];
      if (dit.requested !== settings.precision || (settings.precision === "webnn" && dit.requestedWeights !== settings.webnnWeights))
        what.push(`${PRECISION_LABEL[settings.precision]}${settings.precision === "webnn" ? " " + settings.webnnWeights : ""}`);
      if ((!dit.staticLat || !!dit.wnnDyn) && !!dit.requestedPixel !== settings.pixelHead) what.push($t("advanced.pixelHead", { x: settings.pixelHead ? $t("advanced.on") : $t("advanced.off") }));
      status += $t("advanced.fromNextLoad", { v: what.join(" · ") });
    }
    btn.hidden = !pending;
    btn.disabled = queueBusy() || loadState.loading;
  }
  $("advEasyCache").checked = settings.easyCache;
  // Spectrum은 특징 출력이 있는 본체와 머리 그래프가 있을 때 동작한다 — WebNN: <그래프>_sp + 머리(로드 때 올림) / 표준 커널: 로드할 때 붙인 특징 출력 + 머리(처음 쓸 때 올림, loader.js ensureSpectrumHead)
  $("advSpectrum").checked = settings.spectrum;
  if (settings.spectrum && dit && !dit.spectrum && !(dit.spHead && dit.outputNames.includes("spectrum_feat")))
    status += $t("advanced.spectrumUnavailable");
  // 픽셀 헤드는 특징 출력을 붙여 올린 세션(WebGPU, WebNN 동적 그래프) + 헤드 파일이 있을 때만 동작 (graph-parts.js withPixelTap · loader.js loadPixelHead)
  $("advPixelHead").checked = settings.pixelHead;
  if (settings.pixelHead && dit && dit.requestedPixel) {
    if (dit.staticLat && !dit.wnnDyn) status += $t("advanced.pixelHeadStatic");
    else if (!(dit.outputNames.includes(PIXEL_FEAT) && sess.pixelHead)) status += $t("advanced.pixelHeadFallback");
  }
  // 얼룩 줄인 헤드(실험)는 픽셀 헤드로 디코드할 때만 뜻이 있다. 다시 로드하지 않고 다음 장부터 바뀐다 (loader.js ensurePixelHead)
  $("advPixelDetile").checked = settings.pixelDetile;
  $("advPixelDetile").disabled = !settings.pixelHead;
  // 저VRAM 모드는 WebGPU 세션(표준·빠르게)에만 적용된다 (sessions.js lowVramBeforeVae)
  $("advLowVram").checked = settings.lowVram;
  if (settings.lowVram && dit && dit.staticLat) status += $t("advanced.lowVramWebnn");
  for (const r of dlg.querySelectorAll('input[name="finder"]')) r.checked = r.value === settings.finder;
  $("advStatus").textContent = status;
}

function initAdvanced() {
  const dlg = $("advDialog");
  $("advFinder").hidden = !PATHS.objects;
  $("advPixelDetileRow").hidden = !PATHS.pixelHeadDetile;
  $("btnAdvanced").onclick = () => {
    refresh();
    dlg.showModal();
  };
  dlg.addEventListener("change", (e) => {
    if (e.target.name === "precision") settings.precision = e.target.value;
    else if (e.target.name === "webnnWeights") settings.webnnWeights = e.target.value;
    else if (e.target.name === "finder") settings.finder = e.target.value;
    else if (e.target.id === "advEasyCache") settings.easyCache = e.target.checked;
    else if (e.target.id === "advSpectrum") settings.spectrum = e.target.checked;
    else if (e.target.id === "advLowVram") settings.lowVram = e.target.checked;
    else if (e.target.id === "advPixelHead") settings.pixelHead = e.target.checked;
    else if (e.target.id === "advPixelDetile") settings.pixelDetile = e.target.checked;
    else return;
    saveSettings();
    refresh();
  });
  $("btnAdvApply").onclick = () => {
    dlg.close();
    loadAll(); // 상주 DiT만 새 모드로 다시 올린다 (진행·오류는 로그)
  };
  // 바깥(배경) 클릭으로 닫기 — 대화상자 안쪽 여백 클릭은 무시
  dlg.addEventListener("click", (e) => {
    // 배경 클릭의 target은 대화상자 자신이다. 안쪽 요소의 클릭은 여기서 거른다 —
    // 키보드(스페이스·엔터)로 누른 클릭은 좌표가 (0,0)이라 아래 검사만으로는 바깥 클릭으로 보여 대화상자가 닫혔다.
    if (e.target !== dlg) return;
    const r = dlg.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dlg.close();
  });
}

export { initAdvanced };

// 진입점: 모듈 로드 후 원래 순서대로 초기화
// transformers.js(tokenizer.js)를 ORT보다 먼저 평가 — 원본의 정적 import → ORT 동적 import 순서 유지
import "./tokenizer.js";
import { $, askDialog, log } from "./dom.js";
import { clearCache } from "./loader.js";
import { applyModelSettings, initModelUI, onModelChange } from "./model-ui.js";
import { initCustomUI } from "./custom-ui.js";
import { clearOfficialTurboLora } from "./convert-run.js";
import { downloadAllZip, initFolderMode, initLightbox } from "./gallery.js";
import { cancelCurrent, runBatch } from "./queue.js";
import { initPresets } from "./presets.js";
import { initLoraUI } from "./lora-ui.js";
import { initSnaprefUI } from "./snapref-ui.js";
import { initLlliteUI } from "./lllite-ui.js";
import { initAutocomplete } from "./autocomplete.js";
import { initWildcardUI } from "./wildcard-ui.js";
import { renderSiteDefaults } from "./site.js";
import { initAdvanced } from "./advanced.js";
import { loadWithKernelCheck } from "./kernel-warn.js";
import { initPageUI } from "./page-ui.js";
import { initGpuInfo } from "./gpu-info.js";
import { suggestWebnn } from "./webnn-suggest.js";

let gpuPreference = "high-performance"; // 고정 (GPU 선호도 UI 제거 — 대부분 환경서 무시됨)

// 배포 구성 → 드롭다운/프롬프트/출처 링크. modelSel.value를 읽는 어떤 코드보다 먼저.
renderSiteDefaults();

initLightbox();

// ───────── 초기화 ─────────
(async () => {
  const fail = (msg) => {
    $("gpuInfo").innerHTML =
      `<span class="text-danger">${msg}</span>`;
    $("btnLoad").disabled = true;
  };
  if (!window.isSecureContext)
    return fail(
      "보안 컨텍스트가 아닙니다 (http + IP 접속). WebGPU는 HTTPS 또는 localhost에서만 동작합니다 — https 주소로 접속하세요.",
    );
  if (!navigator.gpu)
    return fail(
      "이 브라우저는 WebGPU를 지원하지 않습니다. 데스크톱 Chrome/Edge 최신 버전이 필요합니다.",
    );
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: gpuPreference,
  });
  if (!adapter)
    return fail(
      "GPU 어댑터를 찾을 수 없습니다. GPU 드라이버를 확인하세요.",
    );
  const f16 = adapter.features.has("shader-f16");
  if (!f16)
    return fail(
      "이 GPU/드라이버는 shader-f16을 지원하지 않아 모델 실행이 불가능합니다.",
    );
  initGpuInfo(adapter).catch(console.error);
  suggestWebnn(adapter).catch(console.error); // 여기까지 왔으면 모델을 돌릴 수 있는 기기다. WebNN을 쓰지 않고 있으면 권한다
})();

$("btnLoad").onclick = loadWithKernelCheck; // 베이스 모델 + 표준 커널이면 WebNN을 권하는 안내를 먼저 띄운다
$("btnClearCache").onclick = async () => {
  // 다시 받으려면 수 GB라 먼저 묻는다. 용량은 브라우저가 알려 주는 이 사이트 전체의 어림값
  const used = (await navigator.storage?.estimate?.().catch(() => null))?.usage || 0;
  $("cacheUsed").textContent = used >= 2 ** 20 ? `지금 약 ${used >= 2 ** 30 ? `${(used / 2 ** 30).toFixed(1)}GB` : `${Math.round(used / 2 ** 20)}MB`}를 보관하고 있습니다. ` : "";
  if (!(await askDialog($("cacheDialog"), $("btnCacheOk"), $("btnCacheCancel")))) return;
  await clearCache();
  // 체크포인트 변환 때 받아 둔 공식 Turbo LoRA(다른 OPFS 폴더 — convert-run.js)도 함께
  if (await clearOfficialTurboLora()) log("받아 둔 Turbo LoRA 삭제됨", "ok");
};
$("modelSel").onchange = onModelChange;
applyModelSettings();
initPresets();

$("btnGen").onclick = runBatch;
$("btnCancel").onclick = cancelCurrent;
$("btnSaveAll").onclick = () => downloadAllZip($("btnSaveAll"));

initFolderMode();

$("btnSave").onclick = () => {
  const a = document.createElement("a");
  a.download = `anima_${Date.now()}.png`;
  a.href = $("canvas").toDataURL("image/png");
  a.click();
};

initCustomUI();
initLoraUI();
initSnaprefUI();
initLlliteUI();
initModelUI();
initAutocomplete();
initWildcardUI();
initAdvanced();
initPageUI(); // 화면 틀 — 위 초기화가 채운 값(모델 목록·기본값)을 읽으므로 맨 뒤


// 고급 옵션 설정값 (톱니바퀴 모달). loader·advanced가 함께 읽으므로 의존성 없는 모듈로 둔다.
// 브라우저 저장소는 막혀 있을 수 있어(사생활 모드 등) 읽기·쓰기 실패는 기본값으로 진행한다.
const KEY = "anima.settings.v1";
// precision: "standard" | "fast" | "webnn" (다음 로드부터) · xattnCompact: cross-attention 패딩 압축 (다음 생성부터, 재로드 불필요)
//   fast('빠르게') = 표준 커널(WebGPU)에서 블록 내부를 fp16으로 계산하는 그래프(<dit>_f16.onnx). standard('표준') = 블록 내부도 fp32.
//   기본은 fast(2026-11-29): 약 10% 빠르고 GPU 메모리를 덜 쓴다. 그 그래프가 없는 모델은 표준으로 로드된다(loader.js).
//   설정을 한 번이라도 저장한 브라우저는 저장된 값을 따른다.
// easyCache: 변화가 작은 스텝의 DiT 호출 건너뛰기 (다음 생성부터)
// spectrum: 건너뛰는 스텝의 특징을 예측해 머리만 돌리기 (다음 생성부터. WebNN으로 로드했고 Spectrum 그래프가 있을 때만 — spectrum.js)
// webnnWeights: "fp16" | "int8" — WebNN 가중치 (다음 로드부터). int8은 ConvRot(회전 후 int8) 가중치의 동적 그래프(<dit>_wnndr*.onnx,
//   export/webnn/webnn_q8.py --rot)로 자기 샤드(약 2.1GB)를 따로 받는다. 그 그래프가 없으면 fp16으로 로드한다(loader.js loadWebnnDit).
// lowVram: VAE 직전에 세션을 전부 내렸다가 장이 끝나면 다시 올린다(VRAM 8GB급용, 다음 생성부터. 표준·빠르게에서만 — loader.js lowVramBeforeVae).
//   LoRA를 쓴 모델은 켠 뒤 다시 로드해야 적용된다(병합한 LoRA 가중치를 켰을 때만 보관).
// pixelHead: VAE 대신 픽셀 헤드로 디코드한다(다음 로드부터 — DiT 그래프에 특징 출력을 붙여 올려야 한다. 표준·빠르게·WebNN(동적 그래프) — pixel-head.js).
//   헤드 파일(PATHS.pixelHead)이 없거나 특징을 받지 못한 장은 VAE로 디코드한다.
//   기본 켬(2026-11-28): 생성 중 GPU 메모리 최대치를 낮추는 쪽을 기본으로 둔다. 설정을 한 번이라도 저장한 브라우저는 저장된 값을 따른다.
// baseKernelWarn: 베이스 모델을 표준 커널(WebGPU)로 올리려 할 때 WebNN을 권하는 안내 모달을 띄운다(kernel-warn.js). 모달의 '다시 보지 않기'가 끈다.
const DEFAULTS = { precision: "fast", xattnCompact: false, easyCache: false, spectrum: false, webnnWeights: "fp16", lowVram: false, pixelHead: true, baseKernelWarn: true };

function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
    return { ...DEFAULTS, ...saved };
  } catch {
    return { ...DEFAULTS };
  }
}

const settings = load();

function saveSettings() {
  try {
    localStorage.setItem(KEY, JSON.stringify(settings));
  } catch {
    /* 저장 불가 — 이번 세션에서만 유지 */
  }
  document.dispatchEvent(new CustomEvent("anima:settings")); // 설정을 보여 주는 화면이 따라오게 한다 (gpu-info.js)
}

// 정밀도 모드 표시 이름 (모달·로그·이미지 메타데이터 공용)
// webnn: WebNN 가속(실험) — 브라우저에 navigator.ml이 있고 모델에 WebNN 그래프가 있을 때만. 없으면 표준으로 로드된다(loader.js).
const PRECISION_LABEL = { standard: "표준", fast: "빠르게", webnn: "WebNN" };

export { PRECISION_LABEL, saveSettings, settings };

// 기기 정보(#gpuInfo — 첫 안내와 상태 줄의 팝오버): 엔진 · 권장 VRAM · 다운로드 크기.
// 표준 커널(WebGPU)과 WebNN은 엔진·가중치 크기·쓰는 GPU 메모리가 달라 나눠 적는다. 고른 모델이 올라와 있으면 실제로 올라간 쪽을,
// 아니면 지금 설정으로 올릴 쪽을 보인다. WebNN이어도 텍스트 인코더·어댑터·픽셀 헤드는 WebGPU에서 돈다(shader-f16이 필요한 것은 같다).
import { $ } from "./dom.js";
import { MODELS, PATHS } from "./config.js";
import { ditSessions, sess } from "./loader.js";
import { PIXEL_FEAT } from "./onnx-tap.js";
import { HAS_JSPI, HAS_WEBNN } from "./ort.js";
import { PRECISION_LABEL, settings } from "./settings.js";
import { hasWebnnGraph } from "./webnn-support.js";

// 처음 받는 크기(GB = 2^30, 2026-11-30 운영 파일): 공통 1.56(텍스트 인코더 1.12 + 어댑터 0.25 + VAE 0.10 + 픽셀 헤드 0.09)
// + DiT 하나(표준 2.05 · WebNN fp16 3.65 · WebNN int8 2.06).
const SIZE = {
  standard: { first: 3.61, more: "2" },
  fp16: { first: 5.24, more: "3.7" },
  int8: { first: 3.62, more: "2.1" },
};
// 압축본(PATHS.packed — loader.js fetchPacked)으로 받으면 줄어드는 양(GB, 2026-12-22 운영 파일). 셋 다면 0.48 — 실측 3.6 → 3.1, WebNN fp16 5.2 → 4.8
const PACK_SAVES = { te: 0.34, adapter: 0.08, vae: 0.06 };
const saved = Object.entries(PACK_SAVES).reduce((sum, [k, gb]) => sum + (PATHS.packed?.includes(PATHS[k]) ? gb : 0), 0);
const downNote = (kind) => ` · 최초 로드 시 ~${(SIZE[kind].first - saved).toFixed(1)}GB 다운로드, 다른 모델은 ~${SIZE[kind].more}GB씩 추가 (이후 캐시)`;
// 생성 중 GPU 메모리 최대치(GB). 2026-12-01 RTX 5070 Ti(16GB) · 1024² · nvidia-smi 전체 사용량(다른 프로그램 약 0.8GB 포함)으로 잰 값을 반올림했다.
// pixel = 픽셀 헤드 디코드(기본값), vae = 픽셀 헤드를 끄고 VAE로 디코드. webnn-guide · 고급 옵션 · README의 값과 같다.
//   표준 커널 '빠르게' 6.1 / 10.2 · '표준' 6.9 / 10.4 · WebNN fp16 Turbo 8.5(베이스 CFG 5는 9.0) / 13.2 · WebNN int8 6.9 / 11.5
const VRAM = {
  fast: { pixel: "6", vae: "10" },
  standard: { pixel: "7", vae: "10.5" },
  fp16: { pixel: "8.5~9", vae: "13" },
  int8: { pixel: "7", vae: "11.5" },
};
// 디코드 방식: 모델이 올라와 있으면 실제로 쓰는 쪽(특징 출력을 붙여 올렸고 헤드가 있는가 — advanced.js와 같은 판단), 아니면 설정
const pixelOn = (dit) => (dit ? !!(dit.outputNames?.includes(PIXEL_FEAT) && sess.pixelHead) : settings.pixelHead);
const vramNote = (kind, dit) => {
  const px = pixelOn(dit);
  return `생성 중 GPU 메모리 약 ${VRAM[kind][px ? "pixel" : "vae"]}GB${px ? "" : " — 픽셀 헤드 디코드를 꺼서 VAE로 변환합니다"}`;
};

let bufGB = 0;

const graphKnown = new Map(); // 모델 key → WebNN 그래프가 있는가
async function webnnPlanned(key) {
  if (settings.precision !== "webnn" || !HAS_WEBNN) return false;
  if (key === "custom") return true; // 고른 파일에 달려 있다 — 올린 뒤에는 실제 값을 보인다
  if (!graphKnown.has(key)) graphKnown.set(key, await hasWebnnGraph(key));
  return graphKnown.get(key);
}

function standardHtml(dit) {
  const kind = (dit?.precision ?? settings.precision) === "fast" ? "fast" : "standard"; // WebNN을 골랐지만 쓸 수 없으면 '표준'으로 올라간다
  const warn = bufGB < 2 ? ' · <span class="text-danger">maxBufferSize가 작아 DiT 로드가 실패할 수 있음</span>' : "";
  const engine = HAS_JSPI
    ? '<span class="text-success">native EP (jspi)</span>'
    : '<span class="text-warning">JSEP ⚠ — DP4A·FlashAttention 가속 불가 (Chrome/Edge 권장)</span>';
  return (
    `WebGPU OK · shader-f16 <span class="text-success">지원</span> · maxBufferSize ${bufGB.toFixed(1)}GB · 엔진 ${engine}${warn}` +
    `<br><span class="text-muted">권장: VRAM 8GB 이상 (${vramNote(kind, dit)})${downNote("standard")}</span>`
  );
}

function webnnHtml(weights, custom, dit) {
  const down = custom ? "" : downNote(weights === "int8" ? "int8" : "fp16");
  // 8GB 그래픽카드: int8 가중치 + 픽셀 헤드 디코드면 들어가고 fp16은 넘친다 (8GB 흉내 실측 2026-12-02 — webnn-suggest.js 머리말)
  const int8 = weights === "int8";
  return (
    `WebGPU OK · shader-f16 <span class="text-success">지원</span> · 엔진 <span class="text-success">WebNN (${weights} 가중치)</span> · 텍스트 인코더는 WebGPU` +
    `<br><span class="text-muted">권장: VRAM ${int8 ? "8GB 이상" : "8GB 초과"} (${vramNote(int8 ? "int8" : "fp16", dit)})${int8 ? "" : " · 8GB 그래픽카드는 int8 가중치"}${down}</span>`
  );
}

let turn = 0;
async function render() {
  const mine = ++turn,
    key = $("modelSel").value,
    dit = ditSessions[key];
  const webnn = dit ? dit.precision === "webnn" : await webnnPlanned(key);
  if (mine !== turn) return; // 그래프를 확인하는 사이에 모델이나 설정이 또 바뀌었다
  let html = webnn ? webnnHtml(dit?.weights ?? settings.webnnWeights, !MODELS[key]?.dit, dit) : standardHtml(dit);
  const toWebnn = settings.precision === "webnn";
  if (dit && (dit.requested !== settings.precision || (toWebnn && dit.requestedWeights !== settings.webnnWeights)))
    html += `<br><span class="text-muted">지금 올라간 모델 기준입니다 — 다음 로드부터 ${PRECISION_LABEL[settings.precision]}${toWebnn ? " " + settings.webnnWeights : ""}</span>`;
  else if (toWebnn && !webnn)
    html += `<br><span class="text-warning">연산 정밀도가 WebNN이지만 ${HAS_WEBNN ? (dit ? "쓸 수 없어 표준으로 올라갔습니다 (이유는 로그)" : "이 모델에 WebNN 그래프가 없어 표준으로 로드됩니다") : "이 브라우저에 WebNN이 없어 표준으로 로드됩니다"}</span>`;
  $("gpuInfo").innerHTML = html;
}

// adapter: main.js가 쓸 수 있다고 확인한 WebGPU 어댑터. 쓸 수 없는 기기에서는 부르지 않는다(오류 문구가 남는다).
function initGpuInfo(adapter) {
  bufGB = adapter.limits.maxBufferSize / 2 ** 30;
  for (const ev of ["anima:settings", "anima:load-done"]) document.addEventListener(ev, render);
  $("modelSel").addEventListener("change", render);
  return render();
}

export { initGpuInfo };

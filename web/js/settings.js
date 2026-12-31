// 고급 옵션 설정값 (톱니바퀴 모달). loader·advanced가 함께 읽으므로 문구(i18n.js) 말고는 의존성 없는 모듈로 둔다.
// 브라우저 저장소는 막혀 있을 수 있어(사생활 모드 등) 읽기·쓰기 실패는 기본값으로 진행한다.
import { $t } from "./i18n.js";

const KEY = "anima.settings.v1";
// precision: "standard" | "fast" | "webnn" (다음 로드부터)
//   fast('빠르게') = 표준 커널(WebGPU)에서 블록 내부를 fp16으로 계산하는 그래프(<dit>_f16.onnx). standard('표준') = 블록 내부도 fp32.
//   기본은 fast(2026-11-29): 약 10% 빠르고 GPU 메모리를 덜 쓴다. 그 그래프가 없는 모델은 표준으로 로드된다(loader.js).
//   설정을 한 번이라도 저장한 브라우저는 저장된 값을 따른다.
// easyCache: 변화가 작은 스텝의 DiT 호출 건너뛰기 (다음 생성부터)
// spectrum: 건너뛰는 스텝의 특징을 예측해 머리만 돌리기 (다음 생성부터, 기본 켬 — spectrum.js). 건너뛸 스텝이 있는 스텝 수(베이스 30스텝 등)와
//   euler·er_sde 샘플러(euler_ancestral은 simple 스케줄러일 때만)에서만 듣고, 아니면 조용히 그냥 계산한다. 표준 커널(로드할 때 특징 출력을 붙인다)과 WebNN(<그래프>_sp) 모두.
// webnnWeights: "fp16" | "int8" — WebNN 가중치 (다음 로드부터). int8은 ConvRot(회전 후 int8) 가중치의 동적 그래프(<dit>_wnndr*.onnx,
//   export/webnn/webnn_q8.py --rot)로 자기 샤드(약 2.1GB)를 따로 받는다. 그 그래프가 없으면 fp16으로 로드한다(webnn-dit.js pickWebnnGraph).
// lowVram: VAE 직전에 세션을 전부 내렸다가 장이 끝나면 다시 올린다(VRAM 8GB급용, 다음 생성부터. 표준·빠르게에서만 — sessions.js lowVramBeforeVae).
//   LoRA를 쓴 모델은 켠 뒤 다시 로드해야 적용된다(병합한 LoRA 가중치를 켰을 때만 보관).
// pixelHead: VAE 대신 픽셀 헤드로 디코드한다(다음 로드부터 — DiT 그래프에 특징 출력을 붙여 올려야 한다. 표준·빠르게·WebNN(동적 그래프) — pixel-head.js).
//   헤드 파일(PATHS.pixelHead)이 없거나 특징을 받지 못한 장은 VAE로 디코드한다.
//   기본 켬(2026-11-28): 생성 중 GPU 메모리 최대치를 낮추는 쪽을 기본으로 둔다. 설정을 한 번이라도 저장한 브라우저는 저장된 값을 따른다.
// pixelDetile(실험): 평평한 면의 타일 얼룩을 줄이도록 추가 학습한 헤드(PATHS.pixelHeadDetile)로 디코드한다(다음 생성부터 — loader.js ensurePixelHead).
//   스크린톤을 깐 흑백 만화와 4스텝 생성에서는 기본 헤드보다 나쁘다(2027-01-01 실측). 그래서 기본은 끔.
// baseKernelWarn: 베이스 모델을 표준 커널(WebGPU)로 올리려 할 때 WebNN을 권하는 안내 모달을 띄운다(kernel-warn.js). 모달의 '다시 보지 않기'가 끈다.
// snaprefMp · snaprefTrimBg: 참조 이미지를 읽는 비용 줄이기('참조 이미지' 묶음의 설정 — snapref-ui.js, 다음 생성부터).
//   비용(시간 · GPU 메모리)은 참조 토큰 수에 비례한다. snaprefMp = 참조를 줄일 넓이(MP, 원본 노드의 ref_megapixels — 1이 학습 기준, 0.5면 토큰 절반).
//   snaprefTrimBg = 단색 배경의 토큰을 뺀다(캐릭터 설정화면 토큰의 절반 넘게가 배경이다 — snapref.js foregroundTokens).
// finder: "cpu" | "gpu" — 인페인트의 물건 선택이 도는 곳(바로 적용 — inpaint-link.js). 기본은 cpu: GPU 메모리를 쓰지 않고 그림을 만드는 중에도 찾는다. 대신 그림마다 처음 한 번 몇 초 걸린다.
const DEFAULTS = { precision: "fast", easyCache: false, spectrum: true, webnnWeights: "fp16", lowVram: false, pixelHead: true, pixelDetile: false, baseKernelWarn: true, snaprefMp: 1, snaprefTrimBg: true, finder: "cpu" };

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
const PRECISION_LABEL = { standard: $t("settings.standard"), fast: $t("settings.fast"), webnn: "WebNN" };

export { PRECISION_LABEL, saveSettings, settings };

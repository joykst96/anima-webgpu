// WebNN을 권해도 되는 환경인가 — 화면을 만지지 않는 판정만 모은다 (webnn-suggest.js · kernel-warn.js가 쓴다).
import { MODELS } from "./config.js";

// 이 페이지의 WebNN 경로를 확인한 가장 낮은 Chrome. Edge는 플래그를 켜면 navigator.ml이 생기는 것까지만 보았고
// (2026-11-30, Edge 158) 실제 생성은 확인하지 않아, 플래그를 켜라고 권하지 않는다.
const MIN_CHROME = 157;

const headOk = async (u) => {
  const r = await fetch(u, { method: "HEAD" }).catch(() => null);
  return !!(r && r.ok);
};
// 이 모델에 WebNN 그래프가 있는가 — 없으면 권할 것이 없다 (webnn-dit.js pickWebnnGraph가 찾는 이름: NegPip판 먼저)
const hasWebnnGraph = async (key) => {
  const dit = MODELS[key]?.dit;
  if (!dit) return false;
  const stem = dit.replace(/\.onnx$/, "");
  return (await headOk(stem + "_wnndn.onnx")) || (await headOk(stem + "_wnnd.onnx"));
};

// Windows 데스크톱인가 (Firefox·Safari에는 userAgentData가 없다). 이 페이지의 WebNN은 Windows에서만 확인했다.
const isWindowsDesktop = (ua) => !!ua && ua.platform === "Windows" && !ua.mobile;
// WebNN 플래그를 켜라고 권할 수 있는 브라우저인가
const isGuidedChrome = (ua) =>
  isWindowsDesktop(ua) && (ua.brands ?? []).some((b) => b.brand === "Google Chrome" && parseInt(b.version, 10) >= MIN_CHROME);

// ── GPU 메모리 8GB 이하 거르기 ──
// 브라우저는 GPU 메모리 크기를 알려 주지 않는다 → 제품 이름으로 확실한 것만 거른다.
// 같은 이름에 8GB를 넘는 판도 흔한 것(RTX 3060·4060 Ti·5060 Ti, RX 9060 XT 등)과 모르는 이름은 남긴다 — 모달 문구가 8GB를 말한다.
const SMALL_GPU = [
  // NVIDIA
  /\bGTX\b(?! (?:1080 Ti|TITAN))/i,
  /GeForce (?:GT|MX) ?\d/i,
  /RTX (?:20[5-8]0(?! Ti)|3050|3060 (?:Ti|Laptop)|3070|40[56]0(?! Ti)|4070 Laptop|50[56]0(?! Ti)|5070 Laptop)/i,
  // AMD (내장 그래픽 · Vega · 8GB 이하 RX)
  /Radeon(?:\(TM\))?(?: R\d)?(?: \d{3}M)? Graphics/i,
  /Vega/i,
  /RX (?:[45]\d0\b|5[3-7]00|6[3-5]00|66[05]0|7600(?! XT)|7700S)/i,
  // Intel (내장 그래픽 · Arc A750 이하)
  /(?:UHD|HD|Iris).*Graphics/i,
  /Arc\(TM\) (?:Pro )?(?:Graphics|1[34]0[TV]|A3|A5|A750)/i,
];
// info: GPUAdapter.info(vendor·architecture), renderer: WebGL의 그래픽 이름. 두 GPU를 쓰는 노트북에서는 WebGL이 다른 GPU를
// 가리킬 수 있으므로, 이름은 제조사가 같을 때만 본다.
// GPU 메모리가 8GB 이하인 것이 확실한가 (내장 그래픽 포함). 8GB 카드에서 WebNN은 int8 가중치여야 들어간다(webnn-suggest.js 머리말) —
// 방문 모달은 이런 GPU에 먼저 권하지 않고(gpuOk), 베이스 모델 안내는 'int8 가중치로'를 미리 체크해 둔다.
function isSmallGpu(info, renderer) {
  const vendor = (info?.vendor ?? "").toLowerCase();
  if (vendor === "intel" && /^gen-|lpg/.test(info.architecture ?? "")) return true; // 내장 그래픽
  const name = String(renderer ?? "");
  return !!vendor && name.toLowerCase().includes(vendor) && SMALL_GPU.some((re) => re.test(name));
}
function gpuOk(info, renderer) {
  const vendor = (info?.vendor ?? "").toLowerCase();
  if (!["nvidia", "amd", "intel"].includes(vendor)) return false;
  return !isSmallGpu(info, renderer);
}
function webglRenderer() {
  try {
    const gl = document.createElement("canvas").getContext("webgl", { powerPreference: "high-performance" });
    const ext = gl?.getExtension("WEBGL_debug_renderer_info");
    const name = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "";
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return name;
  } catch {
    return "";
  }
}

// ── 3일간 열지 않기 ──
const HIDE_KEY = "anima.webnnSuggest.hiddenAt"; // 체크하고 닫은 시각(ms)
const HIDE_MS = 3 * 24 * 60 * 60 * 1000;
// at: 저장된 값. 미래의 시각(기기 시계가 바뀜)이나 숫자가 아닌 값은 없는 것으로 본다.
const isHidden = (at, now) => {
  const t = Number(at);
  return t > 0 && t <= now && now - t < HIDE_MS;
};

export { HIDE_KEY, gpuOk, hasWebnnGraph, isGuidedChrome, isHidden, isSmallGpu, isWindowsDesktop, webglRenderer };

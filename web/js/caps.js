// 브라우저가 할 수 있는 것 — 화면도 엔진도 본다(엔진 코드를 불러오지 않고 볼 수 있게 따로 둔다)
export const HAS_JSPI = typeof WebAssembly.Suspending === "function"; // Chrome 137+: 네이티브 WebGPU 실행기 (ort.js)
export const HAS_WEBNN = typeof navigator !== "undefined" && "ml" in navigator; // Chrome 157 기준 플래그 뒤
export const HAS_F16 = typeof Float16Array !== "undefined";

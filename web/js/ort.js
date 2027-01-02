// ONNX Runtime Web 로드 + fp16 변환·텐서 해제 헬퍼
import { HAS_F16, HAS_JSPI } from "./caps.js";
import "./ort-shaders.js"; // ORT를 불러오기 전에 — 느린 셰이더 둘을 빠른 판으로 바꿔 끼운다
import { f16ArrayToF32, f32ArrayToF16 } from "./safetensors.js";

// ── ORT 로드 ──
// JSPI 지원 브라우저(Chrome 137+): 네이티브 C++ WebGPU EP 빌드(jspi).
//   → DP4A MatMulNBits / FlashAttention 커널은 이 빌드에만 존재 (인수인계 사실 10, 14).
// 미지원: 기존 JSEP 빌드 폴백 (동작 동일, 최적화 커널 없음).
// EP 교체기라 latest 추적은 회귀 위험 → 버전 고정 (인수인계 '기타' 항목).
// ?ort=1.30.0 처럼 정확한 버전을 주면 그 버전으로 로드한다 (A/B 측정용, 기본은 고정 버전).
const ORT_PIN = "1.26.0"; // 고정 (EP 교체기라 latest 추적은 회귀 위험)
const ORT_Q = new URLSearchParams(location.search).get("ort");
const ORT_VER = ORT_Q && /^\d+\.\d+\.\d+$/.test(ORT_Q) ? ORT_Q : ORT_PIN;
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
const ort = await import(
  ORT_BASE + (HAS_JSPI ? "ort.jspi.bundle.min.mjs" : "ort.webgpu.min.mjs")
);
ort.env.wasm.wasmPaths = ORT_BASE;
ort.env.wasm.proxy = false; // ORT의 프록시 워커는 쓰지 않는다 — 엔진이 통째로 워커에서 돈다(engine.js)
const WEBGPU = { executionProviders: ["webgpu"] }; // WebGPU 세션의 기본 옵션

// ── WebNN 전용 ORT (고급 옵션 'WebNN'일 때만 로드) ──
// 위 ort와 **다른 인스턴스**로 둔다. ORT Web 1.26은 브라우저가 WebNN 그래프 build()를 거부하면 세션 생성이
// 영원히 대기하는데, 같은 인스턴스(jspi 번들도 WebNN EP가 있음)에서 그 일이 나면 이미 만든 WebGPU 세션의 run()까지
// "WebGPU validation failed"로 깨진다. 인스턴스를 나누면 영향이 없다(2026-11-13 실측).
// 다른 인스턴스가 만든 Tensor를 그대로 feed로 받는 것도 확인했다 — 호출부는 위 ort.Tensor를 계속 쓴다.
// tag가 다르면 인스턴스도 따로다(같은 번들을 다른 URL로 import). DiT와 VAE를 나눠 올려, 한쪽 세션 생성이 멈춰도 다른 쪽이 살아 있게 한다.
const ortWebnnPromises = {};
function loadOrtWebnn(tag = "") {
  return (ortWebnnPromises[tag] ??= (async () => {
    const m = await import(ORT_BASE + "ort.all.bundle.min.mjs" + (tag ? "?i=" + tag : ""));
    m.env.wasm.wasmPaths = ORT_BASE;
    m.env.wasm.proxy = false;
    return m;
  })());
}
// ───────── fp16 ↔ fp32 ─────────
// 최신 ORT Web은 브라우저가 네이티브 Float16Array를 지원하면 fp16 텐서 .data를
// 비트패턴(Uint16Array)이 아닌 Float16Array(실제 float)로 반환한다. 양쪽 모두 대응.

function toF32(data) {
  if (HAS_F16 && data instanceof Float16Array)
    return Float32Array.from(data);
  if (data instanceof Float32Array) return data;
  return f16ToF32(data); // Uint16Array 비트패턴
}

// ── 텐서 메모리 반환 헬퍼 (native WebGPU EP GPU 버퍼 누적 방지) ──
// ORT 빌드에 따라 dispose가 없을 수 있어 옵셔널 처리. 이미 놓인 텐서 재호출도 안전.
function disposeTensor(t) {
  try {
    if (t && typeof t.dispose === "function") t.dispose();
  } catch (_) {}
}
// run() 결과 객체({name: Tensor})의 모든 출력 텐서를 놓는다.
function disposeRun(out) {
  if (!out) return;
  for (const k in out) disposeTensor(out[k]);
}

// 함께 쓰고 함께 놓을 텐서들: t(형, 값, 모양)로 만들고, keep(텐서)로 맡기고, 다 쓰면 dispose()
function tensorPool() {
  const own = [];
  const keep = (x) => (own.push(x), x);
  return { keep, t: (type, data, dims) => keep(new ort.Tensor(type, data, dims)), dispose: () => own.splice(0).forEach(disposeTensor) };
}
// WebGPU 세션을 올려 한 번만 돌리고 내린다. read(출력) = 텐서를 놓기 전에 값을 꺼내는 함수
async function runOnce(graph, feed, read) {
  const s = await ort.InferenceSession.create(graph, WEBGPU);
  let out;
  try {
    out = await s.run(feed);
    return read(out);
  } finally {
    Object.values(feed).forEach(disposeTensor);
    disposeRun(out);
    await s.release();
  }
}

function makeF16Tensor(f32, dims) {
  const payload = HAS_F16 ? new Float16Array(f32) : f32ToF16(f32);
  return new ort.Tensor("float16", payload, dims);
}

// fp16 ↔ fp32 (Float16Array가 없는 브라우저용): 변환기 · LoRA Worker와 같은 함수(safetensors.js)를 쓴다.
// f32ToF16은 최근접 짝수 반올림 — new Float16Array(f32)와 같은 값이다(종전 구현은 정확히 중간인 값을 늘 올렸다).
const f16ToF32 = f16ArrayToF32,
  f32ToF16 = f32ArrayToF16;

export { WEBGPU, disposeRun, disposeTensor, f16ToF32, f32ToF16, loadOrtWebnn, makeF16Tensor, ort, runOnce, tensorPool, toF32 };

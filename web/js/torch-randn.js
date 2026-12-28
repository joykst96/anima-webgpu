// ComfyUI KSampler의 시작 잡음과 같은 값: torch.manual_seed(seed) 뒤 torch.randn(shape, float32, device="cpu").
// (comfy/sample.py prepare_noise → prepare_noise_inner, batch 1)
//
// torch 2.14.1(Windows, CPU capability AVX2) 헤더에서 옮겼다 — 기억이 아니라 소스 그대로:
//   ATen/core/MT19937RNGEngine.h          mt19937 (시드는 하위 32비트만 쓴다: state[0] = seed & 0xffffffff)
//   ATen/core/TransformationHelper.h      uniform_real<float>: (random32 & (2^24−1)) · 2^−24  → [0, 1)
//   ATen/native/cpu/DistributionTemplates.h normal_fill: 먼저 n개 전부 균등 난수로 채우고, 16개씩
//                                          [u1 0..7 | u2 8..15] Box-Muller(AVX2 NormalFill16). n이 16의 배수가 아니면
//                                          마지막 16칸을 새 균등 난수 16개로 다시 만든다. (n < 16은 다른 경로 — 지원하지 않음)
//   ATen/native/cpu/avx_mathfun.h          log256_ps · sincos256_ps (Cephes 다항식, float32) — std::log/cos가 아니다
// 모든 연산을 Math.fround로 float32에 맞춰 비트까지 같게 한다(double로 한 번 계산하고 float로 내리는 +,−,×,√는
// float에서 바로 한 것과 같다). Latent는 16채널이라 크기가 늘 16의 배수다.
//
// 주의(같은 시드라도 torch와 다를 수 있는 경우): AVX2 특수화만 있어, get_cpu_capability()가 AVX2가 아닌 PC(AVX512·ARM 등)는 std::log/cos를 쓰는
// 스칼라 NormalFill16이라 마지막 비트가 다를 수 있다. 이 PC(5070 Ti, torch get_cpu_capability() = AVX2)의 ComfyUI 기준.

import { $t } from "./i18n.js";

const f = Math.fround;
const F32 = new Float32Array(1),
  I32 = new Int32Array(F32.buffer);
const bits = (x) => ((F32[0] = x), I32[0]);
const fromBits = (b) => ((I32[0] = b), F32[0]);

// ── mt19937 (at::mt19937_engine) ──
function mt19937(seed) {
  const N = 624,
    M = 397;
  const st = new Uint32Array(N);
  st[0] = seed >>> 0;
  for (let j = 1; j < N; j++) {
    const p = st[j - 1] ^ (st[j - 1] >>> 30);
    st[j] = (Math.imul(1812433253, p) + j) >>> 0;
  }
  let left = 1,
    next = 0;
  const twist = (u, v) => (((u & 0x80000000) | (v & 0x7fffffff)) >>> 1) ^ (v & 1 ? 0x9908b0df : 0);
  const nextState = () => {
    left = N;
    next = 0;
    let p = 0;
    for (let j = N - M + 1; --j; p++) st[p] = st[p + M] ^ twist(st[p], st[p + 1]);
    for (let j = M; --j; p++) st[p] = st[p + M - N] ^ twist(st[p], st[p + 1]);
    st[p] = st[p + M - N] ^ twist(st[p], st[0]);
  };
  return () => {
    if (--left === 0) nextState();
    let y = st[next++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  };
}

// ── avx_mathfun.h 상수 (static const float — double 리터럴을 float로 내린 값) ──
const SQRTHF = f(0.707106781186547524);
const LP = [7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1].map(f);
const LQ1 = f(-2.12194440e-4),
  LQ2 = f(0.693359375);
const MIN_NORM = fromBits(0x00800000);
const DP1 = f(-0.78515625),
  DP2 = f(-2.4187564849853515625e-4),
  DP3 = f(-3.77489497744594108e-8);
const SP0 = f(-1.9515295891e-4),
  SP1 = f(8.3321608736e-3),
  SP2 = f(-1.6666654611e-1);
const CP0 = f(2.443315711809948e-5),
  CP1 = f(-1.388731625493765e-3),
  CP2 = f(4.166664568298827e-2);
const FOPI = f(1.27323954473516);
const TWO_PI = f(2 * Math.PI); // _mm256_set1_ps(2.0f * c10::pi<double>)

// log256_ps (x > 0 만 — Box-Muller의 u1 ∈ (0, 1])
function log256(x) {
  x = Math.max(x, MIN_NORM);
  const b = bits(x);
  let e = f((b >>> 23) - 0x7f);
  x = fromBits((b & ~0x7f800000) | 0x3f000000); // 가수만 남기고 0.5를 OR
  e = f(e + 1);
  const mask = x < SQRTHF;
  const tmp = mask ? x : 0;
  x = f(x - 1);
  e = f(e - (mask ? 1 : 0));
  x = f(x + tmp);
  const z = f(x * x);
  let y = LP[0];
  for (let k = 1; k < 9; k++) y = f(f(y * x) + LP[k]);
  y = f(y * x);
  y = f(y * z);
  y = f(y + f(e * LQ1));
  y = f(y - f(z * 0.5));
  x = f(x + y);
  return f(x + f(e * LQ2));
}

// sincos256_ps → [sin, cos]
const SC = [0, 0];
function sincos256(x) {
  let signSin = bits(x) & 0x80000000;
  x = Math.abs(x);
  let y = f(x * FOPI);
  let j = y | 0; // cvttps (|x|가 작아 int32 범위)
  j = (j + 1) & ~1;
  y = j; // cvtepi32_ps (작은 정수라 정확)
  const swapSin = (j & 4) << 29;
  const polyMask = (j & 2) === 0;
  x = f(x + f(y * DP1));
  x = f(x + f(y * DP2));
  x = f(x + f(y * DP3));
  const signCos = (~(j - 2) & 4) << 29;
  signSin ^= swapSin;
  const z = f(x * x);
  let yc = CP0;
  yc = f(yc * z);
  yc = f(yc + CP1);
  yc = f(yc * z);
  yc = f(yc + CP2);
  yc = f(yc * z);
  yc = f(yc * z);
  yc = f(yc - f(z * 0.5));
  yc = f(yc + 1);
  let ys = SP0;
  ys = f(ys * z);
  ys = f(ys + SP1);
  ys = f(ys * z);
  ys = f(ys + SP2);
  ys = f(ys * z);
  ys = f(ys * x);
  ys = f(ys + x);
  // 두 다항식 고르기(and/andnot + 빼기·더하기를 그대로 — ±0의 부호까지 맞춘다)
  const ysin2 = polyMask ? ys : 0,
    ysin1 = polyMask ? 0 : yc;
  const y2 = f(ys - ysin2),
    y1 = f(yc - ysin1);
  const s = f(ysin1 + ysin2),
    c = f(y1 + y2);
  SC[0] = fromBits(bits(s) ^ signSin);
  SC[1] = fromBits(bits(c) ^ signCos);
  return SC;
}

// NormalFill16<float> AVX2 (mean 0, std 1: fmadd(n, 1, 0) = n + 0)
function normalFill16(d, o) {
  for (let j = 0; j < 8; j++) {
    const u1 = f(1 - d[o + j]),
      u2 = d[o + j + 8];
    const radius = f(Math.sqrt(f(-2 * log256(u1))));
    const sc = sincos256(f(TWO_PI * u2));
    d[o + j] = f(radius * sc[1]) + 0;
    d[o + j + 8] = f(radius * sc[0]) + 0;
  }
}

// 시드를 torch.manual_seed가 실제로 쓰는 32비트로. 음수는 torch처럼 2^64를 더한 것(하위 32비트는 2의 보수와 같다).
// Number는 2^53까지 정확하다(ComfyUI 화면이 만드는 랜덤 시드는 그 안). 더 큰 수는 문자열·BigInt로 넘긴다.
function seedLow32(seed) {
  if (typeof seed === "bigint") return Number(BigInt.asUintN(32, seed));
  if (typeof seed === "string") return Number(BigInt.asUintN(32, BigInt(seed.trim())));
  return Number(BigInt.asUintN(32, BigInt(Math.trunc(seed))));
}

// torch.manual_seed(seed); torch.randn(n) (CPU float32) — out은 Float32Array(길이 ≥ 16).
// skip: 같은 생성기에서 앞서 뽑은 원소 수(ComfyUI batch의 k번째 장 = skip k·n). 16의 배수여야 한다.
function torchRandn(out, seed, skip = 0) {
  const n = out.length;
  if (n < 16) throw new Error($t("torchRandn.tooFewValues"));
  if (skip % 16) throw new Error($t("torchRandn.skipMultiple"));
  const rnd = mt19937(seedLow32(seed));
  for (let i = 0; i < skip; i++) rnd();
  const U = 1 / 16777216;
  for (let i = 0; i < n; i++) out[i] = (rnd() & 0xffffff) * U;
  for (let i = 0; i + 16 <= n; i += 16) normalFill16(out, i);
  if (n % 16) {
    const o = n - 16;
    for (let i = 0; i < 16; i++) out[o + i] = (rnd() & 0xffffff) * U;
    normalFill16(out, o);
  }
  return out;
}

export { mt19937, seedLow32, torchRandn };

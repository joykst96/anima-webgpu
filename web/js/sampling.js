// 시드 RNG, 시그마 스케줄, 샘플러(euler, er_sde) — run_pipeline.py 포팅
import { SHIFT } from "./constants.js";

// ───────── 시드 RNG + 가우시안 ─────────
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gaussianFill(arr, rand) {
  for (let i = 0; i < arr.length; i += 2) {
    const u1 = Math.max(rand(), 1e-12),
      u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1)),
      th = 2 * Math.PI * u2;
    arr[i] = r * Math.cos(th);
    if (i + 1 < arr.length) arr[i + 1] = r * Math.sin(th);
  }
}

// ───────── 스케줄러 (run_pipeline.py 포팅) ─────────
const shiftSigma = (t) => (SHIFT * t) / (1 + (SHIFT - 1) * t);
function simpleSchedule(steps) {
  const table = Array.from({ length: 1000 }, (_, j) =>
    shiftSigma((j + 1) / 1000),
  );
  const ss = table.length / steps,
    sigs = [];
  for (let x = 0; x < steps; x++)
    sigs.push(table[table.length - 1 - Math.floor(x * ss)]);
  sigs.push(0);
  return sigs;
}
// ComfyUI normal_scheduler (ModelSamplingDiscreteFlow, multiplier 1 → timestep(σ) = σ):
// σ_max(=1)~σ_min(=shift(1/1000))를 timestep으로 선형 분할한 뒤 sigma(t) = shift(t)를 한 번 더 적용하고 0을 붙인다.
// (σ에 shift가 두 번 걸리는 게 ComfyUI 동작 그대로다. 종전 구현 shift(1 − i/n)은 simple과 같은 값이었다)
function normalSchedule(steps) {
  const start = shiftSigma(1),
    end = shiftSigma(1 / 1000);
  const sigs = [];
  for (let i = 0; i < steps; i++) {
    const t = steps === 1 ? start : start + ((end - start) * i) / (steps - 1); // torch.linspace(start, end, steps)
    sigs.push(shiftSigma(t));
  }
  sigs.push(0);
  return sigs;
}
// ComfyUI beta_scheduler(alpha = beta = 0.6, arXiv:2407.12173) 포팅:
//   ts = rint(BetaPPF(1 − linspace(0, 1, steps, endpoint=False)) · 999) → model_sampling.sigmas[ts] (위 simple의 1000칸 표),
//   바로 앞과 같은 칸은 건너뛰고 0을 붙인다. 그래서 스텝이 많으면(Anima 표에서 139스텝부터) 시그마가 요청보다 적다 — ComfyUI도 같다.
//   scipy.stats.beta.ppf는 정칙화 불완전 베타 I_x(a, b)를 이분법으로 뒤집어 계산하고, numpy.rint처럼 .5는 짝수 쪽으로 반올림한다.
function lnGamma(z) {
  // Lanczos (g = 7, n = 9)
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z);
  z -= 1;
  let a = c[0];
  const t = z + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}
// 정칙화 불완전 베타 I_x(a, b) — 연분수(Lentz), Numerical Recipes betacf
function betaInc(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x > (a + 1) / (a + b + 2)) return 1 - betaInc(1 - x, b, a);
  const TINY = 1e-300;
  let c = 1,
    d = 1 - ((a + b) * x) / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let f = d;
  for (let m = 1; m <= 500; m++) {
    const m2 = 2 * m;
    let num = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 + num * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + num / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    f *= d * c;
    num = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 + num * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + num / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    f *= del;
    if (Math.abs(del - 1) < 1e-16) break;
  }
  return (front * f) / a;
}
function betaPpf(q, a, b) {
  if (q <= 0) return 0;
  if (q >= 1) return 1;
  let lo = 0,
    hi = 1;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    if (betaInc(mid, a, b) < q) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}
function rintHalfEven(v) {
  const f = Math.floor(v),
    r = v - f;
  if (r > 0.5) return f + 1;
  if (r < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
function betaSchedule(steps, alpha = 0.6, beta = 0.6) {
  const table = Array.from({ length: 1000 }, (_, j) => shiftSigma((j + 1) / 1000));
  const total = table.length - 1;
  const sigs = [];
  let last = -1;
  for (let i = 0; i < steps; i++) {
    const t = rintHalfEven(betaPpf(1 - i / steps, alpha, beta) * total);
    if (t !== last) sigs.push(table[t]);
    last = t;
  }
  sigs.push(0);
  return sigs;
}
const SCHEDULES = { simple: simpleSchedule, normal: normalSchedule, beta: betaSchedule };

// ───────── 샘플러 (run_pipeline.py 포팅) ─────────
// denoise(x, σ, curH, curW, last): last = 이번이 마지막 모델 호출(다음 σ가 0) — 픽셀 헤드가 그 호출의 특징을 읽는다(generate.js). 해상도는 기본값(전체).
async function sampleEuler(denoise, x, sigmas, rand, onStep) {
  for (let i = 0; i < sigmas.length - 1; i++) {
    const s = sigmas[i],
      sn = sigmas[i + 1];
    const den = await denoise(x, s, undefined, undefined, sn === 0);
    if (sn === 0) x.set(den);
    else
      for (let k = 0; k < x.length; k++)
        x[k] += ((sn - s) * (x[k] - den[k])) / s;
    if ((await onStep(i, s, sn, den)) === false) return null; // 중단
  }
  return x;
}

// ComfyUI k_diffusion/sampling.py sample_euler_ancestral 포팅. Anima는 CONST(flow)라 ComfyUI 안에서 sample_euler_ancestral_RF로
// 갈라지므로 그 식을 옮겼다(eta 1, s_noise 1 × model_sampling.noise_scale(Anima는 1)):
//   σ↓ = σ_{i+1}·(1 + (σ_{i+1}/σ_i − 1)·eta),  x ← (σ↓/σ_i)·x + (1 − σ↓/σ_i)·den,
//   x ← ((1−σ_{i+1})/(1−σ↓))·x + 잡음·s_noise·√(σ_{i+1}² − σ↓²·(1−σ_{i+1})²/(1−σ↓)²).  마지막 스텝(σ_{i+1} = 0)은 x = den.
// 잡음은 er_sde처럼 시드 RNG에서 스텝마다 뽑는다(fillNoise는 대조 시험이 미리 정한 잡음을 넣을 때만 바꾼다).
async function sampleEulerAncestral(denoise, x, sigmas, rand, onStep, eta = 1.0, sNoise = 1.0, fillNoise = (arr) => gaussianFill(arr, rand)) {
  const noise = new Float32Array(x.length);
  for (let i = 0; i < sigmas.length - 1; i++) {
    const s = sigmas[i],
      sn = sigmas[i + 1];
    const den = await denoise(x, s, undefined, undefined, sn === 0);
    if (sn === 0) x.set(den);
    else {
      const sDown = sn * (1 + (sn / s - 1) * eta);
      const aNext = 1 - sn,
        aDown = 1 - sDown;
      const r = sDown / s;
      if (eta > 0) {
        const renoise = Math.sqrt(sn * sn - (sDown * sDown * aNext * aNext) / (aDown * aDown));
        const k = aNext / aDown,
          c = sNoise * renoise;
        fillNoise(noise);
        for (let j = 0; j < x.length; j++) x[j] = k * (r * x[j] + (1 - r) * den[j]) + c * noise[j];
      } else for (let j = 0; j < x.length; j++) x[j] = r * x[j] + (1 - r) * den[j];
    }
    if ((await onStep(i, s, sn, den)) === false) return null; // 중단
  }
  return x;
}

async function sampleErSde(
  denoise,
  x,
  sigmas,
  rand,
  onStep,
  sNoise = 1.0,
  maxStage = 3,
) {
  sigmas = sigmas.slice();
  if (sigmas[0] >= 1.0) sigmas[0] = shiftSigma(1 - 1e-4); // logit 발산 방지
  const ns = (l) => l * (Math.exp(Math.pow(l, 0.3)) + 10);
  const lam = sigmas.map((s) => s / (1 - s)); // CONST: λ = σ/(1-σ)
  const NI = 200;
  let oldDen = null,
    oldDenD = null;
  const noise = new Float32Array(x.length);

  for (let i = 0; i < sigmas.length - 1; i++) {
    const den = await denoise(x, sigmas[i], undefined, undefined, sigmas[i + 1] === 0);
    const stage = Math.min(maxStage, i + 1);
    if (sigmas[i + 1] === 0) {
      x.set(den);
    } else {
      const ls = lam[i],
        lt = lam[i + 1];
      const aS = sigmas[i] / ls,
        aT = sigmas[i + 1] / lt; // = 1-σ
      const rA = aT / aS,
        r = ns(lt) / ns(ls);
      const c1 = rA * r,
        c2 = aT * (1 - r);
      for (let k = 0; k < x.length; k++) x[k] = c1 * x[k] + c2 * den[k];

      if (stage >= 2) {
        const dt = lt - ls,
          step = -dt / NI;
        let sInt = 0,
          sUInt = 0;
        for (let p = 0; p < NI; p++) {
          const pos = lt + p * step,
            sp = ns(pos);
          sInt += 1 / sp;
          sUInt += (pos - ls) / sp;
        }
        sInt *= step;
        sUInt *= step;
        const dCoef = 1 / (ls - lam[i - 1]);
        const c3 = aT * (dt + sInt * ns(lt));
        const denD = new Float32Array(x.length);
        for (let k = 0; k < x.length; k++) {
          denD[k] = (den[k] - oldDen[k]) * dCoef;
          x[k] += c3 * denD[k];
        }
        if (stage >= 3) {
          const uCoef = 1 / ((ls - lam[i - 2]) / 2);
          const c4 = aT * ((dt * dt) / 2 + sUInt * ns(lt));
          for (let k = 0; k < x.length; k++)
            x[k] += c4 * (denD[k] - oldDenD[k]) * uCoef;
        }
        oldDenD = denD;
      }
      if (sNoise > 0) {
        const v = Math.max(lt * lt - ls * ls * r * r, 0);
        const c5 = aT * sNoise * Math.sqrt(v);
        gaussianFill(noise, rand);
        for (let k = 0; k < x.length; k++) x[k] += c5 * noise[k];
      }
    }
    oldDen = den;
    if ((await onStep(i, sigmas[i], sigmas[i + 1], den)) === false)
      return null; // 중단
  }
  return x;
}

// ComfyUI k_diffusion/sampling.py sample_cfgpp_ud10_ab (_sample_cfgpp_history: history_weight 0.25, zero_weight 1.0,
// zero_order 1, uncond_history_weight 0.1) 포팅 — 베이스 Anima용(ComfyUI 3ac5d79, CFG 2.0 권장).
// CFG++ Euler + 가변 간격 AB2 이력 + 마지막 스텝 σ=0 외삽. 결정적(잡음 없음).
// denoise 결과의 .uncond = 부정 프롬프트 denoised (CFG 1이면 긍정과 같음 — ComfyUI post_cfg와 같은 규칙).
// CONST(flow): half-logSNR λ = −logit(σ) → α = σ·e^λ = 1 − σ.
async function sampleCfgppUd10Ab(denoise, x, sigmas, rand, onStep) {
  const HISTORY_W = 0.25,
    UNCOND_HISTORY_W = 0.1;
  // linear_multistep_coeff(2, σ, i, j): 1차 라그랑주 기저의 [σ_i, σ_i+1] 적분 (ComfyUI는 quad, 1차라 닫힌 식과 같다)
  const ab2 = (i, j) => {
    const a = j === 0 ? sigmas[i - 1] : sigmas[i],
      b = j === 0 ? sigmas[i] : sigmas[i - 1];
    const s0 = sigmas[i] - a,
      s1 = sigmas[i + 1] - a;
    return (s1 * s1 - s0 * s0) / 2 / (b - a);
  };
  const derivs = [],
    denHist = [];
  let oldUncondD = null;
  for (let i = 0; i < sigmas.length - 1; i++) {
    const s = sigmas[i],
      sn = sigmas[i + 1],
      dt = sn - s;
    const den = await denoise(x, s, undefined, undefined, sn === 0);
    const unc = den.uncond || den;
    const aS = 1 - s,
      aT = 1 - sn;
    const curUncondD = new Float32Array(x.length);
    for (let k = 0; k < x.length; k++) curUncondD[k] = (x[k] - aS * unc[k]) / s;
    const ratio = i > 0 ? (UNCOND_HISTORY_W * dt) / (s - sigmas[i - 1]) : 0;
    const d = new Float32Array(x.length),
      eul = new Float32Array(x.length);
    for (let k = 0; k < x.length; k++) {
      const ud = ratio ? curUncondD[k] + ratio * (curUncondD[k] - oldUncondD[k]) : curUncondD[k];
      eul[k] = aT * den[k] + sn * ud - x[k];
      d[k] = eul[k] / dt;
    }
    derivs.push(d);
    if (derivs.length > 2) derivs.shift();
    if (derivs.length === 1) for (let k = 0; k < x.length; k++) x[k] += eul[k];
    else {
      const c0 = ab2(i, 0),
        c1 = ab2(i, 1),
        [dPrev, dCur] = derivs;
      for (let k = 0; k < x.length; k++) {
        const hist = c0 * dCur[k] + c1 * dPrev[k];
        x[k] += eul[k] + HISTORY_W * (hist - eul[k]);
      }
    }
    if (sn === 0 && denHist.length) {
      // σ=0 외삽 (zero_order 1, zero_weight 1 → x를 예측값으로 교체)
      const prev = denHist[denHist.length - 1],
        inv = 1 / (s - sigmas[i - 1]);
      for (let k = 0; k < x.length; k++) x[k] = den[k] - s * (den[k] - prev[k]) * inv;
    }
    denHist.push(den);
    if (denHist.length > 2) denHist.shift();
    oldUncondD = curUncondD;
    if ((await onStep(i, s, sn, den)) === false) return null; // 중단
  }
  return x;
}

export { betaSchedule, gaussianFill, mulberry32, normalSchedule, sampleCfgppUd10Ab, sampleErSde, sampleEuler, sampleEulerAncestral, SCHEDULES, simpleSchedule };

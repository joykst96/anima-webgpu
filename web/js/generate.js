// 그림 한 장 만들기: 인코딩 → 샘플링 → 디코드. 큐 · 저장 · 화면은 queue.js.
import { $t } from "./i18n.js";
import { LAT_C } from "./constants.js";
import { contextFeed, loraFeed } from "./dit-feed.js";
import { createEasyCache } from "./easycache.js";
import { emit, log, screen } from "./host.js";
import { createInpaint, encodeEdit, tailSigmas } from "./inpaint.js";
import { llliteForJob } from "./lllite.js";
import { llliteGpuIdle, llliteLabel, setLlliteJob } from "./lllite-state.js";
import { ensurePixelHead, ensureSpectrumHead, syncLoraStrength } from "./loader.js";
import { loraGraphScale } from "./lora.js";
import { customFilesVersion } from "./model-files.js";
import { releaseFinder } from "./object-finder.js";
import { PIXEL_FEAT } from "./onnx-tap.js";
import { disposeRun, disposeTensor, makeF16Tensor, ort, toF32 } from "./ort.js";
import { decodePixelHead } from "./pixel-head.js";
import { prepKey, wantPrep } from "./prep-gate.js";
import { latentPreview } from "./preview.js";
import { encodePrompt } from "./prompt.js";
import { mulberry32, sampleCfgppUd10Ab, sampleErSde, sampleEuler, sampleEulerAncestral, SCHEDULES } from "./sampling.js";
import { ditSessions, loadState, lowVramBeforeVae, lowVramReady, lowVramRestore, sess } from "./sessions.js";
import { PRECISION_LABEL } from "./settings.js";
import { snaprefForJob, snaprefLabel, webnnSessionForJob } from "./snapref.js";
import { createSpectrum, predictedSteps } from "./spectrum.js";
import { sampleSpeed } from "./speed.js";
import { torchRandn } from "./torch-randn.js";
import { decodeLatent } from "./vae.js";

const SAMPLERS = { er_sde: sampleErSde, cfgpp_ud10_ab: sampleCfgppUd10Ab, euler_ancestral: sampleEulerAncestral, euler: sampleEuler };
const secondsSince = (t0) => ((performance.now() - t0) / 1000).toFixed(1);

// ── 준비 ──
// 이 장을 돌 수 있는 세션인가. WebNN이면 이 장의 크기 · 참조에 맞는 세션으로 만들어 둔다. 못 돌면 까닭을 알리고 false.
async function prepareSession(job) {
  // job은 큐에 넣을 때의 모델로만 돈다. 그 사이 상주 DiT가 바뀌었으면(정상 흐름에선 잠금으로 불가) 건너뛴다.
  if (!sess.dit || sess.dit !== ditSessions[job.modelKey]) {
    log($t("queue.skipModelNotLoaded", { modelKey: job.modelKey }), "err");
    return false;
  }
  if (job.modelKey === "custom" && sess.dit.customVersion !== customFilesVersion()) log($t("queue.customModelNotLoaded"), "err");
  await encodeEdit(job); // 인페인트: 고칠 그림의 잠재. 세션을 내렸다 올리므로 크기를 맞추기 전에
  // 정적 그래프(WebNN)는 한 해상도만 받는다. SPEED는 도중에 해상도가 바뀌어 쓸 수 없다.
  // 동적 그래프(webnn-dit.js)면 해상도가 다를 때 세션을 그 크기로 다시 만든다(약 12초, 다운로드 없음 — resizeWebnnDit).
  // 참조 이미지(SnapRef)를 쓰는 장이면 여기서 레퍼런스 패스를 돌고 타깃용 그래프의 세션으로 바꾼다(snapref.js webnnSessionForJob).
  if (sess.dit.staticLat && sess.dit.wnnDyn && !job.speed) await webnnSessionForJob(job);
  const { staticLat: sl, wnnDyn } = sess.dit;
  if (!sl || (!job.speed && job.pxH / 8 === sl.h && job.pxW / 8 === sl.w)) return true;
  log(wnnDyn ? $t("queue.skipWebnnSpeed") : $t("queue.skipWebnnSize", { v: sl.w * 8, v2: sl.h * 8, x: job.speed ? $t("queue.andNoSpeed") : "" }), "err");
  return false;
}

// NegPip 체크박스: CFG=1일 때 부정 프롬프트를 음수 가중치로 긍정 뒤에 붙인다(prompt.js "NegPip" 절 — comfyui-kludge의 Anima NegPip과 같은 규칙).
// 부정 프롬프트 안의 (tag:1.2)는 그 가중치에 −강도를 곱한 −1.2가 된다. 부정 칸이 비었으면 아무것도 붙지 않는다.
function negpipJoin(job, negpipOK, useCfg) {
  if (!job.negpip || !job.negative.trim()) return null;
  if (!negpipOK || useCfg) {
    log(negpipOK ? $t("queue.negpipCfgIgnored") : $t("queue.negpipNoInput"), "dim");
    return null;
  }
  let w = job.negpipW;
  if (!(w < 0)) {
    log($t("queue.negpipMustBeNegative"), "dim");
    w = -1;
  }
  log($t("queue.negpipApplied", { w }), "dim");
  return { text: job.negative, strength: -w };
}

// ── DiT의 특징을 쓰는 기능 ──
// 픽셀 헤드(선택): 마지막 모델 호출의 특징(pixel_feat)과 그 호출의 입력 latent로 VAE 없이 디코드한다 (pixel-head.js).
// DiT 세션이 특징 출력을 가지고(로드 때 옵션이 켜져 있었음) 헤드가 올라와 있을 때만. 특징을 못 받은 장은 VAE로 디코드한다.
// 돌려주는 값: { keep(갈래, 출력), x, decode(cfg, H, W) → 그림 또는 null } 또는 null(이 장은 VAE로)
function pixelFeatures(job, H, W) {
  if (!job.pixelHead) return null;
  if (!(sess.dit.outputNames.includes(PIXEL_FEAT) && sess.pixelHead)) return log($t("queue.pixelNotLoaded"), "dim"), null;
  if (H % 2 || W % 2) return log($t("queue.pixelOddLatent"), "dim"), null;
  let got = {}; // { fc, fu, dims, x } — pixel-head.js
  return {
    // 마지막 호출의 입력. 앞서 받아 둔 것은 버린다
    start: (xf32) => (got = { fc: null, fu: null, dims: null, x: xf32.slice() }),
    // 특징을 받아 둔다(CPU로 읽은 텐서 — run 결과에서 떼어 내 disposeRun이 건드리지 않게). branch: "fc" 조건 · "fu" 무조건
    keep(branch, o) {
      const t = o[PIXEL_FEAT];
      delete o[PIXEL_FEAT];
      got[branch] = t.data;
      got.dims = t.dims;
    },
    async decode(cfg) {
      const p = got;
      got = {}; // 특징(1024²에서 갈래당 34MB)을 붙잡고 있지 않게
      if (!p.fc || (cfg > 1 && !p.fu)) return log($t("queue.pixelNoFeatures"), "dim"), null;
      log($t("queue.pixelDecoding"), "dim");
      try {
        return await decodePixelHead(p, cfg, H, W);
      } catch (e) {
        console.error(e);
        log($t("queue.pixelFailed", { error: e.message }), "err");
        return null;
      }
    },
  };
}

// Spectrum(선택): 일부 스텝은 블록 계산을 건너뛰고, 저장한 특징으로 예측한 특징을 머리(sess.ditHead)에만 통과시킨다 (spectrum.js).
// 본체가 특징 출력을 가진 세션이고(WebNN: <그래프>_sp · 표준 커널: 로드할 때 붙인 spectrum_feat), 머리가 있고,
// 스텝당 모델을 한 번 부르는 샘플러(euler·er_sde, 그리고 simple 스케줄러의 euler_ancestral)일 때만. 기본값이 켬이라 못 쓰는 경우는 조용히 넘어간다:
//   euler_ancestral은 normal·beta에서 켜면 그림이 흐려지거나 얼룩진다(베이스 30스텝 실측: 선명도 −27~−49%, er_sde·euler는 같은 스케줄러에서 −15~+15%).
//   예측한 스텝이 직전에 넣은 잡음에 반응하지 못하는 탓으로 본다 — 참조 구현이 SDE 다단계 샘플러를 막는 까닭과 같다.
//   건너뛸 스텝이 없는 스텝 수(Turbo 8스텝 등)는 아무 말도 하지 않고, 그 밖의 까닭은 로드한 모델당 한 번만 알린다.
async function spectrumFor(job, steps) {
  if (!job.spectrum || !predictedSteps(steps).length) return null;
  const note = (m) => {
    if (sess.dit.spNoted !== m) log((sess.dit.spNoted = m), "dim");
    return null;
  };
  const sampler = job.sampler === "euler" || job.sampler === "er_sde" || (job.sampler === "euler_ancestral" && job.scheduler === "simple");
  if (job.speed || !sampler) return note($t("queue.spectrumSamplerUnsupported"));
  if (!(await ensureSpectrumHead())) return note($t("queue.spectrumNotLoaded", { x: sess.dit.spWhy ? `(${sess.dit.spWhy})` : "" }));
  const sp = createSpectrum(steps);
  // 특징을 두는 곳: 가중합 머리(sess.ditHeadK)가 있으면 GPU — 본체가 낸 fp16 텐서를 갈래별로 최근 K개 들고 있다가 그대로 머리에 넣는다
  // (JS는 계수 K개만 계산). 없으면 CPU — 특징(fp32)을 읽어 와 spectrum.js가 누적·합산하고 머리에 올린다.
  const hk = sess.dit.spectrum.gpu ? sess.ditHeadK : null;
  const output = hk ? "spectrum_feat16" : "spectrum_feat"; // 본체에서 함께 받을 출력 (GPU면 fp16 텐서, CPU면 fp32 값)
  const slots = { cond: [], uncond: [] }; // GPU 경로: [{ own: 본체 출력 텐서(해제 책임), t: 머리 인스턴스용 }]
  let step = -1,
    dims = null;
  return {
    output,
    // 스텝당 한 번: 이번 스텝을 예측할지(true) 실제로 계산할지
    nextIsPredicted: () => sp.beginStep(++step) === "cached",
    // 실제로 계산한 스텝의 특징을 이력에 넣는다
    keep(branch, o) {
      if (!hk) {
        dims ??= o[output].dims;
        return sp.store(branch, o[output].data);
      }
      const own = o[output],
        list = slots[branch];
      delete o[output]; // disposeRun(o)이 놓지 않게 — 슬롯에서 밀려나거나 생성이 끝날 때 놓는다
      list.push({ own, t: hk.wrap(own) });
      if (list.length > hk.slots) disposeTensor(list.shift().own);
    },
    // 예측 스텝: 갈래(조건·무조건)의 특징을 예측해 그 스텝의 σ로 머리만 돌린다 → v_pred
    async predict(branch, timesteps) {
      let o, ft;
      if (hk) {
        // 이력 K개의 가중치만 계산해 넘긴다. 빈 칸은 계수 0 + 아무 특징.
        const list = slots[branch],
          coef = new Float32Array(hk.slots);
        coef.set(sp.weights(step, hk.slots));
        const feed = { coef: (ft = new ort.Tensor("float32", coef, [hk.slots])), timesteps };
        for (let k = 0; k < hk.slots; k++) feed["feat" + k] = (list[k] ?? list[0]).t;
        o = await hk.run(feed);
      } else {
        ft = new ort.Tensor("float32", sp.predict(branch, step), dims);
        o = await sess.ditHead.run({ spectrum_feat: ft, timesteps });
      }
      const v = toF32(o[Object.keys(o)[0]].data);
      disposeTensor(ft);
      disposeRun(o);
      return v;
    },
    summary: () => $t("queue.spectrumSummary", { steps, n: sp.stats.predicted.length, v: sp.stats.predicted.join(", "), x: hk ? "" : $t("queue.featureSumCpu") }),
    dispose() {
      for (const list of Object.values(slots)) for (const e of list.splice(0)) disposeTensor(e.own);
    },
  };
}

// ── 샘플러가 부르는 모델 ──
// 반환 denoise(x, σ, h, w, last) → x − σ·v (CFG++ 샘플러면 .uncond에 부정 쪽 것도).
//   feeds = { pos, neg|null }(스텝마다 같은 입력) · lll = 구도 제어(스텝마다 다르다) · pix · sp · ec = 위 기능들과 EasyCache(없으면 null)
function makeDenoiser(job, H, W, { feeds, lll, pix, sp, ec }) {
  const { cfg } = job,
    useCfg = !!feeds.neg,
    dit = sess.dit,
    vName = dit.outputNames[0];
  // 본체에서 받을 출력: Spectrum을 안 쓰면 v_pred만(특징을 읽어 오지 않게), 쓰면 v_pred + 특징(GPU면 fp16 텐서, CPU면 fp32 값)
  // 픽셀 헤드용 특징 출력이 붙은 세션도 평소에는 v_pred만 받고, 마지막 스텝에서만 특징을 함께 받는다(아래 denoise).
  // (특징 출력이 붙은 세션에서 출력 목록을 주지 않으면 특징까지 전부 읽어 온다 — 표준 커널은 Spectrum용 · 픽셀 헤드용 출력이 늘 붙어 있다)
  const baseFetch = sp ? [vName, sp.output] : dit.outputNames.length > 1 ? [vName] : undefined;
  const run = (feed, fetches) => (fetches ? dit.run(feed, fetches) : dit.run(feed));
  let stepNo = 0; // denoise를 부른 횟수 = 스텝 번호(모든 샘플러가 스텝당 한 번 부른다)

  // DiT를 돌려 [v 조건, v 무조건]을 얻는다
  const compute = async (xf32, timesteps, step, h, w, last) => {
    const latent = makeF16Tensor(xf32, [1, LAT_C, 1, h, w]);
    let pos = null,
      neg = null;
    try {
      const common = { latent, timesteps, ...(await lll.feed(step, h, w)) }; // 구도 제어는 조건·무조건 호출에 똑같이 준다(ComfyUI와 같다)
      // 마지막 모델 호출(샘플러가 알려 준다, 최종 해상도)이면 픽셀 헤드가 읽을 특징도 받는다
      const wantFeat = !!pix && last && h === H && w === W;
      // (Spectrum을 쓰는 WebNN 세션이면 그 특징 출력도 그대로 받는다 — 아래에서 이력에 저장한다)
      const fetches = wantFeat ? [...(baseFetch ?? [vName]), PIXEL_FEAT] : baseFetch;
      pos = await run({ ...common, ...feeds.pos }, fetches);
      const v = toF32(pos[vName].data);
      if (wantFeat) {
        pix.start(xf32);
        pix.keep("fc", pos);
      }
      // 무조건 갈래를 먼저 보내 두고, GPU가 그것을 계산하는 동안 조건 갈래의 특징을 저장한다(특징 누적은 CPU에서 수십 ms)
      const pending = useCfg ? run({ ...common, ...feeds.neg }, fetches) : null;
      sp?.keep("cond", pos);
      if (!pending) return [v, null];
      neg = await pending;
      const vu = toF32(neg[vName].data);
      if (wantFeat) pix.keep("fu", neg);
      sp?.keep("uncond", neg);
      return [v, vu];
    } finally {
      // 매 스텝 새로 만들어진 입력/출력 텐서 반환 (native EP GPU 버퍼 누적 방지). 스텝마다 같은 입력(feeds)은 장이 끝날 때 놓는다
      disposeTensor(latent);
      disposeRun(pos);
      disposeRun(neg);
    }
  };

  return async (xf32, sigma, h = H, w = W, last = false) => {
    const step = stepNo++;
    const predicted = !!sp?.nextIsPredicted();
    let vs = ec?.before(xf32, sigma, h, w); // 직전 결과를 재사용할 수 있으면 [v, vu]
    if (!vs) {
      const timesteps = new ort.Tensor("float32", Float32Array.of(sigma), [1]); // t = σ
      try {
        if (predicted) vs = [await sp.predict("cond", timesteps), useCfg ? await sp.predict("uncond", timesteps) : null];
        else {
          vs = await compute(xf32, timesteps, step, h, w, last);
          ec?.after(xf32, ...vs);
        }
      } finally {
        disposeTensor(timesteps);
      }
    }
    const [v, vu] = vs,
      n = xf32.length;
    // CFG++ 샘플러(cfgpp_ud10_ab)는 부정 프롬프트 denoised도 쓴다 → den.uncond (CFG 1이면 없음 = 긍정과 같음)
    let denU = null;
    if (useCfg) {
      if (job.sampler === "cfgpp_ud10_ab") {
        denU = new Float32Array(n);
        for (let k = 0; k < n; k++) denU[k] = xf32[k] - sigma * vu[k];
      }
      for (let k = 0; k < n; k++) v[k] = vu[k] + cfg * (v[k] - vu[k]);
    }
    const den = new Float32Array(n);
    for (let k = 0; k < n; k++) den[k] = xf32[k] - sigma * v[k];
    if (denU) den.uncond = denU;
    return den; // denoised = x - σ·v
  };
}
// 스텝이 끝날 때마다 샘플러가 부른다: 진행과 미리보기를 알린다. false를 돌려주면 샘플러가 멈춘다
function stepReporter(steps, t0, H, W) {
  let lastPreview = 0;
  return (i, s, sn, den, h = H, w = W) => {
    if (cancelled) return false;
    const text = `step ${i + 1}/${steps}  σ ${s.toFixed(4)} → ${sn.toFixed(4)}  ${w * 8}×${h * 8}  (${secondsSince(t0)}s)`;
    emit("anima:gen-step", { step: i + 1, steps, elapsed: performance.now() - t0, text });
    // latent 프리뷰: 체크박스 ON일 때만, ~250ms 간격으로 (마지막 스텝은 항상).
    const now = performance.now();
    if (den && (now - lastPreview > 250 || sn === 0) && screen().preview) {
      lastPreview = now;
      try {
        emit("anima:gen-preview", { image: latentPreview(den, h, w) });
      } catch (_) {}
    }
    return true;
  };
}

// ── 디코드 ──
// fp32 (1,3,h,w) [-1,1] → ImageData
function toImage(img, w, h) {
  const im = new ImageData(w, h),
    n = w * h,
    to8 = (v) => Math.min(255, Math.max(0, (v + 1) * 127.5));
  for (let p = 0; p < n; p++) {
    im.data[p * 4] = to8(img[p]);
    im.data[p * 4 + 1] = to8(img[n + p]);
    im.data[p * 4 + 2] = to8(img[2 * n + p]);
    im.data[p * 4 + 3] = 255;
  }
  return im;
}
async function decodeVae(job, xf, H, W) {
  // 저VRAM 모드는 VAE가 남기는 GPU 버퍼 때문에 있는 것이라, 픽셀 헤드로 디코드한 장에서는 세션을 내리지 않는다
  if (lowVramReady()) {
    log($t("queue.lowVramDecoding"), "dim");
    await lowVramBeforeVae(job.modelKey);
  } else log($t("queue.vaeDecoding"), "dim");
  return decodeLatent(xf, H, W);
}

// ── 한 장 ──
// job = queue.js enqueueGenerate의 스냅샷. 도는 동안 cancelGenerate()를 부르면 다음 스텝에서 멈춘다.
// 반환 { image: ImageData, meta: 생성 정보 } — 건너뛰었거나 취소했으면 null(까닭은 이미 알렸다). 끝나면(실패해도) finishJob을 부른다.
let cancelled = false;
const cancelGenerate = () => void (cancelled = true);
async function generate(job) {
  cancelled = false;
  wantPrep(prepKey(job)); // 도는 미리 준비가 이 장의 것이면 이어받고, 아니면 단계 사이에서 멈춘다
  emit("anima:gen-status", { fraction: 0 }); // 앞 그림의 100%가 준비하는 동안 남지 않게
  await loadState.warmup; // 로드 직후 셰이더 워밍업이 아직 돌고 있으면 끝난 뒤에 시작
  await llliteGpuIdle();
  await releaseFinder();
  setLlliteJob(job);
  await syncLoraStrength();
  if (!(await prepareSession(job))) return null;
  emit("anima:gen-start", { expanded: job.expanded });
  const cleanup = []; // 장이 끝나면(중단 · 오류 포함) 놓을 것들
  try {
    return await run(job, cleanup);
  } finally {
    cleanup.forEach((f) => f());
  }
}
async function run(job, cleanup) {
  const t0 = performance.now();
  const { pxW, pxH, seed, cfg } = job,
    W = pxW / 8,
    H = pxH / 8;
  const { precision, weights } = sess.dit; // 저VRAM 모드는 VAE 직전에 sess.dit를 내리므로 미리 읽어 둔다
  // 시그마 스케줄. beta는 스텝이 많으면 겹치는 칸을 빼 요청보다 짧아질 수 있어(ComfyUI와 같음) 실제 스텝 수는 시그마 수로 센다.
  const inpaint = createInpaint(job),
    sigmas = tailSigmas(SCHEDULES[job.scheduler] || SCHEDULES.simple, job.steps, inpaint?.denoise ?? 1),
    steps = sigmas.length - 1,
    useCfg = cfg > 1.0;
  log($t("queue.generationStart", { seed, pxW, pxH }), "dim");
  if (job.expanded) log($t("queue.wildcardExpanded", { prompt: job.expanded.prompt }), "dim");

  // 텍스트 → 문맥 입력
  const negpipOK = sess.dit.inputNames.includes("context_v"); // NegPip을 쓸 수 있는 그래프 = value용 context 입력이 따로 있다(export/add_negpip.py)
  const encode = async (text, neg = null) => {
    const c = await encodePrompt(text, negpipOK, neg);
    const cross = contextFeed(sess.dit, c.ctx, c.ctxV);
    cleanup.push(cross.dispose, () => [c.ctx, c.ctxV].forEach(disposeTensor));
    return cross.feed;
  };
  const xPos = await encode(job.prompt, negpipJoin(job, negpipOK, useCfg)),
    xNeg = useCfg ? await encode(job.negative) : null;
  // 슬롯에 넣은 LoRA의 강도 — 하나: 그래프 lora_scale로 전달(슬라이더 즉시 반영) / 여러 개: 슬롯 가중치에 이미 들어갔으므로 1.0. 가중치에 합쳤으면 빈 입력
  const lf = loraFeed(sess.dit, loraGraphScale(sess.dit));
  cleanup.push(lf.dispose);
  // 참조 이미지(SnapRef): 타깃용 그래프의 늘어난 입력. 참조 K/V가 없으면 여기서 레퍼런스 패스를 한 번 돈다(snapref.js).
  const sr = await snaprefForJob(job, H, W);
  cleanup.push(() => sr.dispose());
  // 구도 제어(LLLite): 조건 그림을 만들고 인코딩한다(lllite.js). 그래프에 끼운 모듈이 없으면 빈 입력
  const lll = await llliteForJob(job, H, W, steps);
  cleanup.push(() => lll.dispose());

  const detile = job.pixelHead && (await ensurePixelHead(job.pixelDetile, (text) => emit("anima:gen-status", { text, fraction: 0 })));
  const pix = pixelFeatures(job, H, W),
    sp = await spectrumFor(job, steps);
  if (job.easyCache && sp) log($t("queue.spectrumNoEasyCache"), "dim");
  // EasyCache(선택): 변화가 작은 스텝의 DiT 호출을 건너뛰고 직전 (출력 − 입력) 차이를 재사용 (easycache.js)
  const ec = job.easyCache && !sp ? createEasyCache(LAT_C, sigmas[sigmas.length - 2]) : null;
  const feeds = { pos: { ...xPos, ...lf.feed, ...sr.pos }, neg: useCfg ? { ...xNeg, ...lf.feed, ...sr.neg } : null };
  const model = makeDenoiser(job, H, W, { feeds, lll, pix, sp, ec }),
    onStep = stepReporter(steps, t0, H, W);

  // 시작 잡음: ComfyUI KSampler와 같은 값 — torch.manual_seed(seed) → torch.randn(CPU float32), batch 1. σ_max = 1.0
  const noise = new Float32Array(LAT_C * H * W);
  torchRandn(noise, seed);
  // 인페인트면 원본에 σ만큼 잡음을 섞은 데서 시작하고, 칠하지 않은 곳은 스텝마다 원본으로 되돌린다
  const x = inpaint ? inpaint.start(noise, sigmas[0]) : noise,
    denoise = inpaint ? inpaint.wrap(model, noise) : model;
  const rand = mulberry32(seed); // 스텝 잡음(er_sde · euler_ancestral · SPEED)의 시드 RNG (ComfyUI가 GPU 생성기로 만들어 맞추지 않는다)
  let xf;
  try {
    xf = job.speed
      ? await sampleSpeed(denoise, x, sigmas, rand, onStep, { stages: job.speedStages, transSig: job.speedTransSig, fullH: H, fullW: W, C: LAT_C, patch: 2 }) // SPEED: 멀티해상도
      : await (SAMPLERS[job.sampler] ?? sampleEuler)(denoise, x, sigmas, rand, onStep);
  } finally {
    sp?.dispose(); // GPU에 들고 있던 특징 텐서 반납 (중단·오류 포함) — 디코드 전에
  }
  if (xf === null) {
    log($t("queue.generationCancelled", { seed }), "dim");
    emit("anima:gen-status", { text: $t("queue.cancelled"), fraction: 0 });
    return null;
  }
  if (ec) log($t("queue.easyCacheSummary", { calls: ec.calls, n: ec.skipped.length, x: ec.skipped.length ? $t("queue.easyCacheSkippedList", { v: ec.skipped.join(", ") }) : "" }), "dim");
  if (sp) log(sp.summary(), "dim");

  const pixelImg = await pix?.decode(cfg);
  const dec = pixelImg ?? (await decodeVae(job, xf, H, W));
  const image = toImage(dec.img, pxW, pxH);
  inpaint?.composite(image);
  dec.release(); // img는 VAE 출력 버퍼 참조일 수 있으므로 반드시 판독 후에 놓는다
  log($t("queue.done", { sec: secondsSince(t0), seed }), "ok");
  const control = lll.used.filter((s) => s.id !== "inpaint");
  // 같은 시드라도 정밀도 모드가 다르면 그림이 달라 생성 정보에 남긴다
  const meta = $t("queue.resultMeta", {
    seed, pxW, pxH, steps, cfg,
    x: precision !== "standard" ? ` · ${PRECISION_LABEL[precision]}` : "",
    x2: weights === "int8" ? " int8" : "",
    x3: ec ? " · EasyCache" : "",
    x4: sp ? " · Spectrum" : "",
    x5: !pixelImg ? "" : detile ? $t("queue.metaPixelDetile") : $t("queue.metaPixelHead"),
    x6: sr.used ? $t("queue.metaReference", { snaprefLabel: snaprefLabel(job.snapref) }) : "",
    x7: (inpaint ? $t("queue.metaInpaint", { denoise: inpaint.denoise }) : "") + (control.length ? $t("queue.metaControl", { llliteLabel: llliteLabel(control, steps) }) : ""),
  });
  return { image, meta };
}
// 장이 끝난 뒤(실패한 장도): 저VRAM 모드로 VAE 직전에 내린 세션을 다시 올린다. 큐가 잠긴 채로 끝내야 다음 장이 안전하다
async function finishJob() {
  await lowVramRestore();
  setLlliteJob(null);
}

export { cancelGenerate, finishJob, generate };

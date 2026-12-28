// 생성 큐 + 작업 실행(인코딩 → 샘플링 → VAE → 갤러리)
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { genQueue, jobState } from "./queue-state.js";
import { CTX_LEN, LAT_C } from "./constants.js";
import { disposeRun, disposeTensor, makeF16Tensor, ort, toF32 } from "./ort.js";
import { mulberry32, sampleCfgppUd10Ab, sampleErSde, sampleEuler, sampleEulerAncestral, SCHEDULES } from "./sampling.js";
import { sampleSpeed } from "./speed.js";
import { torchRandn } from "./torch-randn.js";
import { createEasyCache } from "./easycache.js";
import { createSpectrum, predictedSteps } from "./spectrum.js";
import { previewLatent } from "./preview.js";
import { lora, loraGraphScale } from "./lora.js";
import { ditSessions, ensureSpectrumHead, loadState, lowVramBeforeVae, lowVramReady, lowVramRestore, sess } from "./loader.js";
import { encodePrompt } from "./prompt.js";
import { getUser, hasSyntax, prepareWildcards } from "./wildcard.js";
import { showExpanded } from "./wildcard-ui.js";
import { decodeLatent } from "./vae.js";
import { PIXEL_FEAT } from "./onnx-tap.js";
import { decodePixelHead } from "./pixel-head.js";
import { PRECISION_LABEL, settings } from "./settings.js";
import { snaprefForJob, snaprefLabel, snapshotSnapref, webnnSessionForJob } from "./snapref.js";
import { llliteForJob } from "./lllite.js";
import { llliteGpuIdle, llliteLabel, setLlliteJob, snapshotLllite } from "./lllite-state.js";
import { canvasToBlob, folderMode, pushToGallery, pushToGalleryFromBlob, refreshPickDirBtn, saveBlobToFolder } from "./gallery.js";

// ───────── 생성 큐 + 러너 ─────────
let curCancel = false; // 현재 작업 중단 신호
let jobSeq = 0;

// '생성' = 현재 설정을 스냅샷해 큐에 추가. 비어있으면 러너가 즉시 시작.
// 성공하면 true, 검증 실패로 큐에 넣지 못하면 false (배치 루프가 조기중단에 사용).
// expandFor: 와일드카드를 쓸 때만 — 이 장의 시드로 [긍정, 부정]을 전개하는 함수 (wildcard.js prepareWildcards)
function enqueueGenerate(expandFor = null) {
  const pxW = +$("width").value,
    pxH = +$("height").value;
  if (pxW % 16 || pxH % 16) {
    log($t("queue.resNotMultiple16"), "err");
    return false;
  }
  if (Math.max(pxW, pxH) > 2048 || Math.min(pxW, pxH) < 384) {
    log(
      $t("queue.resOutOfRange"),
      "err",
    );
    return false;
  }
  const seedIn = $("seed").value.trim();
  let seed = +seedIn;
  if (seed < 0) seed = (Math.random() * 0x7fffffff) | 0;
  // ComfyUI 시드는 2^64−1까지다. Number로 정확하지 않은 큰 정수는 글자 그대로 둔다 — 시작 잡음(torch-randn.js)이 하위 32비트를 정확히 써야 같은 그림이 나온다
  else if (/^\d+$/.test(seedIn) && !Number.isSafeInteger(seed)) seed = seedIn;

  // SPEED 스케줄 파싱 (개발패널 입력). 켜졌을 때만.
  const speedOn = $("speedChk").checked;
  let speedStages = null,
    speedTransSig = null;
  if (speedOn) {
    const parseList = (s) =>
      s
        .split(",")
        .map((v) => parseFloat(v.trim()))
        .filter((v) => !isNaN(v));
    speedStages = parseList($("speedStages").value);
    speedTransSig = parseList($("speedTransSigmas").value);
    // 검증: stages 오름차순+1.0끝, transSig 길이=stages-1, 모두 0<σ<범위
    if (
      speedStages.length < 2 ||
      speedStages[speedStages.length - 1] !== 1.0 ||
      speedStages.some((v, i) => i > 0 && v <= speedStages[i - 1]) ||
      speedTransSig.length !== speedStages.length - 1
    ) {
      log(
        $t("queue.speedScheduleError"),
        "err",
      );
      return false;
    }
  }

  let prompt = $("prompt").value,
    negative = $("negative").value,
    expanded = null;
  if (expandFor) {
    try {
      [prompt, negative] = expandFor(seed);
    } catch (e) {
      log(e.message, "err");
      return false;
    }
    expanded = { prompt, negative };
  }

  const job = {
    id: ++jobSeq,
    pxW,
    pxH,
    seed,
    steps: +$("steps").value,
    cfg: +$("cfg").value,
    sampler: $("sampler").value,
    scheduler: $("scheduler").value,
    prompt,
    negative,
    expanded, // 와일드카드를 펼친 프롬프트(화면 표시용). 쓰지 않은 장은 null
    negpip: $("negpipChk").checked,
    negpipW: +$("negpipW").value,
    modelKey: $("modelSel").value,
    speed: speedOn,
    speedStages,
    speedTransSig,
    easyCache: settings.easyCache,
    spectrum: settings.spectrum,
    pixelHead: settings.pixelHead,
    snapref: snapshotSnapref(), // 참조 이미지(SnapRef): { refs: [{ image, mode }, …] } 또는 null
    lllite: snapshotLllite(), // 구도 제어(LLLite): [{ id, model, kind, source, strength, start, end }] 또는 null
    // LoRA는 현재 반영 상태를 그대로 씀(스냅샷 시점 lora.bin) — 별도 복사 불필요.
  };
  genQueue.push(job);
  renderQueue();
  refreshPickDirBtn(); // 첫 생성이 큐에 들어가면 폴더 지정 잠금
  pumpQueue();
  return true;
}

let pumping = false;
async function pumpQueue() {
  if (pumping) return;
  pumping = true;
  $("btnCancel").style.display = "";
  // 큐가 도는 동안 DiT 세션을 내리는 동작 잠금 (loadAll/applyLora도 queueBusy()로 거부)
  $("btnLoad").disabled = true;
  $("btnLoraApply").disabled = true;
  while (genQueue.length) {
    jobState.cur = genQueue.shift();
    curCancel = false;
    renderQueue();
    try {
      await runJob(jobState.cur);
    } catch (e) {
      log($t("queue.generationFailed", { error: e.message }), "err");
      if (/external Instance|[Dd]evice.*lost|mapAsync/.test(e.message))
        log($t("queue.gpuContextLost"), "err");
      console.error(e);
    }
    await lowVramRestore(); // 저VRAM 모드로 VAE 직전에 내린 세션을 다시 올린다(실패한 장도). 큐가 잠긴 채로 끝내야 다음 장이 안전하다
    jobState.cur = null;
    setLlliteJob(null);
    renderQueue();
  }
  pumping = false;
  $("btnCancel").style.display = "none";
  $("btnLoad").disabled = loadState.loading;
  $("btnLoraApply").disabled = !lora.dirty || loadState.loading;
}

function cancelCurrent() {
  if (jobState.cur) {
    curCancel = true;
    log($t("queue.cancelRequested"), "dim");
  }
}

// 큐 UI: 실행 중 + 대기 항목. 대기 항목은 줄을 클릭하거나 '✕ 제거' 버튼(키보드)으로 뺀다.
function renderQueue() {
  const box = $("queueList");
  // 다시 그리면 초점이 사라진다 → 같은 작업의 버튼으로, 그 작업이 빠졌으면 그 자리에 온 작업의 버튼으로 되돌린다
  const hadFocus = [...box.children].findIndex((c) => c.contains(document.activeElement));
  const focusedJob = box.children[hadFocus]?.job;
  box.innerHTML = "";
  const rows = [];
  if (jobState.cur) rows.push({ job: jobState.cur, running: true });
  for (const j of genQueue) rows.push({ job: j, running: false });
  for (const { job, running } of rows) {
    const el = document.createElement("div");
    el.className = "qitem" + (running ? " running" : "");
    el.job = job;
    const meta = document.createElement("span");
    meta.className = "qmeta";
    meta.textContent = $t("queue.jobSummary", { x: running ? "▶ " : "", pxW: job.pxW, pxH: job.pxH, steps: job.steps, cfg: job.cfg, seed: job.seed });
    el.appendChild(meta);
    if (!running) {
      // 대기 항목: 클릭하면 제거, hover · 초점이 오면 '✕ 제거'가 보인다 (버튼 클릭은 줄의 onclick으로 올라간다)
      el.classList.add("removable");
      el.title = $t("queue.clickToRemove");
      const hint = document.createElement("button");
      hint.type = "button";
      hint.className = "qhint";
      hint.textContent = $t("queue.removeHint");
      hint.setAttribute("aria-label", $t("queue.removeFromQueue", { textContent: meta.textContent }));
      el.appendChild(hint);
      el.onclick = () => {
        const i = genQueue.indexOf(job);
        if (i >= 0) genQueue.splice(i, 1);
        renderQueue();
      };
    }
    box.appendChild(el);
  }
  if (hadFocus >= 0) {
    const items = [...box.children];
    const row = items.find((c) => c.job === focusedJob && c.querySelector(".qhint")) || items[Math.min(hadFocus, items.length - 1)];
    (row?.querySelector(".qhint") || box.querySelector(".qhint"))?.focus();
  }
}

// DiT의 cross-attention 입력. context = key용, context_v = value용(NegPip — prompt.js "NegPip" 절. 음수 가중치가 없으면 같은 텐서).
// 옛 형태의 그래프(2026-12 이전에 만든 것 — 서버에 새 그래프가 없는 모델, 예전에 변환해 둔 사용자 폴더)도 돌 수 있게 그 입력을 채운다:
//   negpip_mask(부호 입력) = 전부 1, xattn_index · xattn_bias_row(패딩 압축 입력) = 압축하지 않는 값. 그런 그래프에서는 NegPip을 쓰지 않는다.
function crossFeed(c) {
  const names = sess.dit.inputNames,
    feed = { context: c.ctx },
    own = [];
  if (names.includes("context_v")) feed.context_v = c.ctxV ?? c.ctx;
  if (names.includes("negpip_mask")) own.push((feed.negpip_mask = makeF16Tensor(new Float32Array(CTX_LEN).fill(1), [1, CTX_LEN, 1])));
  if (names.includes("xattn_index")) {
    feed.xattn_index = new ort.Tensor("int64", BigInt64Array.from({ length: CTX_LEN }, (_, i) => BigInt(i)), [CTX_LEN]);
    feed.xattn_bias_row = new ort.Tensor("float32", new Float32Array(CTX_LEN), [1, 1, 1, CTX_LEN]);
    own.push(feed.xattn_index, feed.xattn_bias_row);
  }
  return { feed, own };
}

async function runJob(job) {
  $("genBar").style.width = "0%"; // 앞 그림의 100%가 준비하는 동안 남지 않게
  await loadState.warmup; // 로드 직후 셰이더 워밍업이 아직 돌고 있으면 끝난 뒤에 시작
  await llliteGpuIdle();
  setLlliteJob(job);
  // job은 큐에 넣을 때의 모델로만 돈다. 그 사이 상주 DiT가 바뀌었으면(정상 흐름에선 잠금으로 불가) 건너뛴다.
  if (!sess.dit || sess.dit !== ditSessions[job.modelKey]) {
    log($t("queue.skipModelNotLoaded", { modelKey: job.modelKey }), "err");
    return;
  }
  // 정적 그래프(WebNN)는 한 해상도만 받는다. SPEED는 도중에 해상도가 바뀌어 쓸 수 없다.
  // 동적 그래프(loader.js loadWebnnDit)면 해상도가 다를 때 세션을 그 크기로 다시 만든다(약 12초, 다운로드 없음 — loader.js resizeWebnnDit).
  // 참조 이미지(SnapRef)를 쓰는 장이면 여기서 레퍼런스 패스를 돌고 타깃용 그래프의 세션으로 바꾼다(snapref.js webnnSessionForJob).
  if (sess.dit.staticLat && sess.dit.wnnDyn && !job.speed) await webnnSessionForJob(job);
  const sl = sess.dit.staticLat;
  if (sl && (job.speed || job.pxH / 8 !== sl.h || job.pxW / 8 !== sl.w)) {
    log(
      sess.dit.wnnDyn
        ? $t("queue.skipWebnnSpeed")
        : $t("queue.skipWebnnSize", { v: sl.w * 8, v2: sl.h * 8, x: job.speed ? $t("queue.andNoSpeed") : "" }),
      "err",
    );
    return;
  }
  $("btnSave").disabled = true;
  const t0 = performance.now();
  {
    const pxW = job.pxW,
      pxH = job.pxH;
    const W = pxW / 8,
      H = pxH / 8,
      LAT_N = LAT_C * H * W;

    const precision = sess.dit.precision; // 같은 시드라도 모드가 다르면 그림이 달라 메타데이터에 남긴다
    const weights = sess.dit.weights; // 저VRAM 모드는 VAE 직전에 sess.dit를 내리므로 미리 읽어 둔다
    // 시그마 스케줄. beta는 스텝이 많으면 겹치는 칸을 빼 요청보다 짧아질 수 있어(ComfyUI와 같음) 실제 스텝 수는 시그마 수로 센다.
    const sigmas = (SCHEDULES[job.scheduler] || SCHEDULES.simple)(job.steps);
    const steps = sigmas.length - 1,
      cfg = job.cfg;
    let seed = job.seed;
    // 스텝 잡음(er_sde · euler_ancestral · SPEED)의 시드 RNG. 시작 잡음은 아래 torchRandn — ComfyUI와 같은 값(스텝 잡음은 ComfyUI가 GPU 생성기로 만들어 맞추지 않는다)
    const rand = mulberry32(seed);
    const useCfg = cfg > 1.0;

    log($t("queue.generationStart", { seed, pxW, pxH }), "dim");
    if (job.expanded) log($t("queue.wildcardExpanded", { prompt: job.expanded.prompt }), "dim");
    showExpanded(job.expanded);
    // NegPip을 쓸 수 있는 그래프 = value용 context 입력이 따로 있다(export/add_negpip.py)
    const negpipOK = !!(sess.dit.inputNames && sess.dit.inputNames.includes("context_v"));
    // 멀티 LoRA는 강도를 변환 단계(scale)에서 반영하므로 그래프 스칼라는 1.0 고정.
    // 단일 LoRA: 강도를 그래프 lora_scale로 전달(재컴파일 없이 슬라이더 즉시 반영).
    // 멀티 LoRA: 강도는 SVD 병합 단계에 흡수됐으므로 1.0 고정.
    const loraScale = loraGraphScale();
    const loraFeed = sess.dit.inputNames.includes("lora_scale")
      ? {
          lora_scale: new ort.Tensor(
            "float32",
            Float32Array.of(loraScale),
            [1],
          ),
        }
      : {};

    // NegPip 체크박스: CFG=1일 때 부정 프롬프트를 음수 가중치로 긍정 뒤에 붙인다(prompt.js "NegPip" 절 — comfyui-kludge의 Anima NegPip과 같은 규칙).
    // 부정 프롬프트 안의 (tag:1.2)는 그 가중치에 −강도를 곱한 −1.2가 된다. 부정 칸이 비었으면 아무것도 붙지 않는다.
    let negJoin = null;
    if (job.negpip && job.negative.trim()) {
      if (!negpipOK) {
        log($t("queue.negpipNoInput"), "dim");
      } else if (useCfg) {
        log(
          $t("queue.negpipCfgIgnored"),
          "dim",
        );
      } else {
        let w = job.negpipW;
        if (!(w < 0)) {
          log($t("queue.negpipMustBeNegative"), "dim");
          w = -1;
        }
        negJoin = { text: job.negative, strength: -w };
        log($t("queue.negpipApplied", { w }), "dim");
      }
    }
    const ctxPos = await encodePrompt(job.prompt, negpipOK, negJoin);
    const ctxNeg = useCfg
      ? await encodePrompt(job.negative, negpipOK)
      : null;
    const xPos = crossFeed(ctxPos),
      xNeg = ctxNeg ? crossFeed(ctxNeg) : null;
    const disposeCross = () => [...xPos.own, ...(xNeg ? xNeg.own : [])].forEach(disposeTensor);
    // 참조 이미지(SnapRef): 타깃용 그래프의 늘어난 입력. 참조 K/V가 없으면 여기서 레퍼런스 패스를 한 번 돈다(snapref.js).
    const sr = await snaprefForJob(job, H, W);
    // 구도 제어(LLLite): 조건 그림을 만들고 인코딩한다(lllite.js). 그래프에 끼운 모듈이 없으면 빈 입력
    const lll = await llliteForJob(job, H, W, steps);
    let stepNo = 0; // denoise를 부른 횟수 = 스텝 번호(모든 샘플러가 스텝당 한 번 부른다)

    const x = new Float32Array(LAT_N);
    torchRandn(x, seed); // σ_max = 1.0. ComfyUI KSampler와 같은 시작 잡음: torch.manual_seed(seed) → torch.randn(CPU float32), batch 1

    // 픽셀 헤드(선택): 마지막 모델 호출의 특징(pixel_feat)과 그 호출의 입력 latent로 VAE 없이 디코드한다 (pixel-head.js).
    // DiT 세션이 특징 출력을 가지고(로드 때 옵션이 켜져 있었음) 헤드가 올라와 있을 때만. 특징을 못 받은 장은 VAE로 디코드한다.
    const tapped = sess.dit.outputNames.includes(PIXEL_FEAT);
    let pix = null;
    if (job.pixelHead) {
      if (!(tapped && sess.pixelHead)) log($t("queue.pixelNotLoaded"), "dim");
      else if (H % 2 || W % 2) log($t("queue.pixelOddLatent"), "dim");
      else pix = { fc: null, fu: null, dims: null, x: null };
    }
    // 특징을 받아 둔다(CPU로 읽은 텐서 — run 결과에서 떼어 내 disposeRun이 건드리지 않게)
    const pixKeep = (o, branch) => {
      const t = o[PIXEL_FEAT];
      delete o[PIXEL_FEAT];
      pix[branch] = t.data;
      pix.dims = t.dims;
    };

    // Spectrum(선택): 일부 스텝은 블록 계산을 건너뛰고, 저장한 특징으로 예측한 특징을 머리(sess.ditHead)에만 통과시킨다 (spectrum.js).
    // 본체가 특징 출력을 가진 세션이고(WebNN: <그래프>_sp · 표준 커널: 로드할 때 붙인 spectrum_feat), 머리가 있고,
    // 스텝당 모델을 한 번 부르는 샘플러(euler·er_sde, 그리고 simple 스케줄러의 euler_ancestral)일 때만. 기본값이 켬이라 못 쓰는 경우는 조용히 넘어간다:
    //   euler_ancestral은 normal·beta에서 켜면 그림이 흐려지거나 얼룩진다(베이스 30스텝 실측: 선명도 −27~−49%, er_sde·euler는 같은 스케줄러에서 −15~+15%).
    //   예측한 스텝이 직전에 넣은 잡음에 반응하지 못하는 탓으로 본다 — 참조 구현이 SDE 다단계 샘플러를 막는 까닭과 같다.
    //   건너뛸 스텝이 없는 스텝 수(Turbo 8스텝 등)는 아무 말도 하지 않고, 그 밖의 까닭은 로드한 모델당 한 번만 알린다.
    let sp = null;
    if (job.spectrum && predictedSteps(steps).length) {
      const note = (m) => {
        if (sess.dit.spNoted === m) return;
        sess.dit.spNoted = m;
        log(m, "dim");
      };
      const spSampler = job.sampler === "euler" || job.sampler === "er_sde" || (job.sampler === "euler_ancestral" && job.scheduler === "simple");
      if (job.speed || !spSampler) note($t("queue.spectrumSamplerUnsupported"));
      else if (!(await ensureSpectrumHead())) note($t("queue.spectrumNotLoaded", { x: sess.dit.spWhy ? `(${sess.dit.spWhy})` : "" }));
      else sp = createSpectrum(steps);
    }
    let spStep = 0,
      spDims = null;
    // 특징을 두는 곳: 가중합 머리(sess.ditHeadK)가 있으면 GPU — 본체가 낸 fp16 텐서를 갈래별로 최근 K개 들고 있다가 그대로 머리에 넣는다
    // (JS는 계수 K개만 계산). 없으면 CPU — 특징(fp32)을 읽어 와 spectrum.js가 누적·합산하고 머리에 올린다.
    const hk = sp && sess.dit.spectrum.gpu ? sess.ditHeadK : null;
    const spSlots = { cond: [], uncond: [] }; // GPU 경로: [{ own: 본체 출력 텐서(해제 책임), t: 머리 인스턴스용 }]
    const spKeep = (branch, o) => {
      const own = o.spectrum_feat16;
      delete o.spectrum_feat16; // disposeRun(o)이 놓지 않게 — 슬롯에서 밀려나거나 생성이 끝날 때 놓는다
      const list = spSlots[branch];
      list.push({ own, t: hk.wrap(own) });
      if (list.length > hk.slots) disposeTensor(list.shift().own);
    };
    const spCleanup = () => {
      for (const list of Object.values(spSlots)) for (const e of list.splice(0)) disposeTensor(e.own);
    };
    const vName = sess.dit.outputNames[0];
    // 본체에서 받을 출력: Spectrum을 안 쓰면 v_pred만(특징을 읽어 오지 않게), 쓰면 v_pred + 특징(GPU면 fp16 텐서, CPU면 fp32 값)
    // 픽셀 헤드용 특징 출력이 붙은 세션도 평소에는 v_pred만 받고, 마지막 스텝에서만 특징을 함께 받는다(아래 denoise).
    // (특징 출력이 붙은 세션에서 출력 목록을 주지 않으면 특징까지 전부 읽어 온다 — 표준 커널은 Spectrum용 · 픽셀 헤드용 출력이 늘 붙어 있다)
    const ditFetch = sp ? [vName, hk ? "spectrum_feat16" : "spectrum_feat"] : sess.dit.outputNames.length > 1 ? [vName] : undefined;
    // EasyCache(선택): 변화가 작은 스텝의 DiT 호출을 건너뛰고 직전 (출력 − 입력) 차이를 재사용 (easycache.js)
    if (job.easyCache && sp) log($t("queue.spectrumNoEasyCache"), "dim");
    const ec = job.easyCache && !sp ? createEasyCache(LAT_C, sigmas[sigmas.length - 2]) : null;
    const denoise = async (xf32, sigma, curH = H, curW = W, last = false) => {
      const step = stepNo++;
      const spMode = sp ? sp.beginStep(spStep++) : null; // 스텝당 한 번: 이번 스텝을 실제로 계산할지 예측할지
      const cached = ec && ec.before(xf32, sigma, curH, curW);
      let v,
        vu = null,
        lat = null,
        t = null,
        o1 = null,
        o2 = null;
      if (cached) [v, vu] = cached;
      else if (spMode === "cached") {
        // 예측 스텝: 갈래(조건·무조건)마다 특징을 예측해 그 스텝의 σ로 머리만 돌린다
        t = new ort.Tensor("float32", new Float32Array([sigma]), [1]);
        const head = async (branch) => {
          let o, ft;
          if (hk) {
            // 이력 K개의 가중치만 계산해 넘긴다. 빈 칸은 계수 0 + 아무 특징.
            const list = spSlots[branch],
              coef = new Float32Array(hk.slots);
            coef.set(sp.weights(spStep - 1, hk.slots));
            const feed = { coef: (ft = new ort.Tensor("float32", coef, [hk.slots])), timesteps: t };
            for (let k = 0; k < hk.slots; k++) feed["feat" + k] = (list[k] ?? list[0]).t;
            o = await hk.run(feed);
          } else {
            ft = new ort.Tensor("float32", sp.predict(branch, spStep - 1), spDims);
            o = await sess.ditHead.run({ spectrum_feat: ft, timesteps: t });
          }
          const r = toF32(o[Object.keys(o)[0]].data);
          disposeTensor(ft);
          disposeRun(o);
          return r;
        };
        v = await head("cond");
        if (useCfg) vu = await head("uncond");
      } else {
        lat = makeF16Tensor(xf32, [1, LAT_C, 1, curH, curW]);
        t = new ort.Tensor("float32", new Float32Array([sigma]), [1]); // t = σ
        const lf = await lll.feed(step, curH, curW); // 조건·무조건 호출에 똑같이 준다(ComfyUI와 같다)
        const feedPos = { latent: lat, timesteps: t, ...xPos.feed, ...loraFeed, ...sr.pos, ...lf };
        // 마지막 모델 호출(샘플러가 알려 준다, 최종 해상도)이면 픽셀 헤드가 읽을 특징도 받는다
        const wantFeat = !!pix && last && curH === H && curW === W;
        // (Spectrum을 쓰는 WebNN 세션이면 그 특징 출력도 그대로 받는다 — 아래에서 이력에 저장한다)
        const fetches = wantFeat ? [...(ditFetch ?? [vName]), PIXEL_FEAT] : ditFetch;
        o1 = await (fetches ? sess.dit.run(feedPos, fetches) : sess.dit.run(feedPos));
        v = toF32(o1[vName].data);
        if (wantFeat) {
          pix.x = xf32.slice();
          pix.fu = null;
          pixKeep(o1, "fc");
        }
        // 무조건 갈래를 먼저 보내 두고, GPU가 그것을 계산하는 동안 조건 갈래의 특징을 저장한다(특징 누적은 CPU에서 수십 ms)
        const feedNeg = useCfg ? { latent: lat, timesteps: t, ...xNeg.feed, ...loraFeed, ...sr.neg, ...lf } : null;
        const p2 = feedNeg ? (fetches ? sess.dit.run(feedNeg, fetches) : sess.dit.run(feedNeg)) : null;
        if (hk) spKeep("cond", o1);
        else if (sp) {
          spDims ??= o1.spectrum_feat.dims;
          sp.store("cond", o1.spectrum_feat.data);
        }
        if (p2) {
          o2 = await p2;
          vu = toF32(o2[vName].data);
          if (wantFeat) pixKeep(o2, "fu");
          if (hk) spKeep("uncond", o2);
          else if (sp) sp.store("uncond", o2.spectrum_feat.data);
        }
        if (ec) ec.after(xf32, v, vu);
      }
      // CFG++ 샘플러(cfgpp_ud10_ab)는 부정 프롬프트 denoised도 쓴다 → den.uncond (CFG 1이면 없음 = 긍정과 같음)
      let denU = null;
      if (useCfg) {
        if (job.sampler === "cfgpp_ud10_ab") {
          denU = new Float32Array(xf32.length);
          for (let k = 0; k < denU.length; k++) denU[k] = xf32[k] - sigma * vu[k];
        }
        for (let k = 0; k < v.length; k++)
          v[k] = vu[k] + cfg * (v[k] - vu[k]);
      }
      const den = new Float32Array(xf32.length);
      for (let k = 0; k < den.length; k++)
        den[k] = xf32[k] - sigma * v[k];
      if (denU) den.uncond = denU;
      // 매 스텝 새로 만들어진 입력/출력 텐서 반환 (native EP GPU 버퍼 누적 방지).
      // context/mask/loraFeed는 job 내내 재사용 → 여기서 놓지 않음(job 끝에 정리).
      disposeTensor(lat);
      disposeTensor(t);
      disposeRun(o1);
      disposeRun(o2);
      return den; // denoised = x - σ·v
    };

    let lastPreview = 0;
    const onStep = (i, s, sn, den, curH = H, curW = W) => {
      if (curCancel) return false; // 중단 신호 → 샘플러 루프 탈출
      $("genBar").style.width = ((i + 1) / steps) * 100 + "%";
      $("genStat").textContent =
        `step ${i + 1}/${steps}  σ ${s.toFixed(4)} → ${sn.toFixed(4)}  ` +
        `${curW * 8}×${curH * 8}  ` +
        `(${((performance.now() - t0) / 1000).toFixed(1)}s)`;
      // 화면이 남은 시간을 따로 그릴 수 있게 알린다 (page-ui.js). 듣는 쪽이 없으면 아무 일도 없다.
      document.dispatchEvent(new CustomEvent("anima:gen-step", { detail: { step: i + 1, steps, elapsed: performance.now() - t0 } }));
      // latent 프리뷰: 체크박스 ON일 때만, ~250ms 간격으로 (마지막 스텝은 항상).
      const now = performance.now();
      if (
        den &&
        $("previewChk").checked &&
        (now - lastPreview > 250 || sn === 0)
      ) {
        lastPreview = now;
        try {
          previewLatent(den, curH, curW);
        } catch (_) {}
      }
      return true;
    };

    let xf;
    if (job.speed) {
      // SPEED: 멀티해상도. 목표 H/W 기준, stages/transSig는 job에서.
      xf = await sampleSpeed(denoise, x, sigmas, rand, onStep, {
        stages: job.speedStages,
        transSig: job.speedTransSig,
        fullH: H,
        fullW: W,
        C: LAT_C,
        patch: 2,
      });
    } else {
      const sampler =
        { er_sde: sampleErSde, cfgpp_ud10_ab: sampleCfgppUd10Ab, euler_ancestral: sampleEulerAncestral }[job.sampler] || sampleEuler;
      try {
        xf = await sampler(denoise, x, sigmas, rand, onStep);
      } finally {
        spCleanup(); // GPU에 들고 있던 특징 텐서 반납 (중단·오류 포함)
      }
    }

    if (xf === null) {
      // 중단됨 — VAE 디코드 스킵
      disposeCross();
      sr.dispose();
      lll.dispose();
      disposeTensor(ctxPos.ctx);
      disposeTensor(ctxPos.ctxV);
      if (ctxNeg) {
        disposeTensor(ctxNeg.ctx);
        disposeTensor(ctxNeg.ctxV);
      }
      log($t("queue.generationCancelled", { seed }), "dim");
      $("genStat").textContent = $t("queue.cancelled");
      $("genBar").style.width = "0%";
      return;
    }

    if (ec)
      log(
        $t("queue.easyCacheSummary", { calls: ec.calls, n: ec.skipped.length, x: ec.skipped.length ? $t("queue.easyCacheSkippedList", { v: ec.skipped.join(", ") }) : "" }),
        "dim",
      );
    if (sp)
      log(
        $t("queue.spectrumSummary", { steps, n: sp.stats.predicted.length, v: sp.stats.predicted.join(", "), x: hk ? "" : $t("queue.featureSumCpu") }),
        "dim",
      );
    let dec = null;
    if (pix) {
      if (!pix.fc || (useCfg && !pix.fu)) log($t("queue.pixelNoFeatures"), "dim");
      else {
        log($t("queue.pixelDecoding"), "dim");
        try {
          dec = await decodePixelHead(pix, cfg, H, W);
        } catch (e) {
          console.error(e);
          log($t("queue.pixelFailed", { error: e.message }), "err");
        }
      }
      pix.fc = pix.fu = pix.x = null; // 특징(1024²에서 갈래당 34MB)을 붙잡고 있지 않게
    }
    const pixelDecoded = !!dec;
    if (!dec) {
      // 저VRAM 모드는 VAE가 남기는 GPU 버퍼 때문에 있는 것이라, 픽셀 헤드로 디코드한 장에서는 세션을 내리지 않는다
      if (lowVramReady()) {
        log($t("queue.lowVramDecoding"), "dim");
        await lowVramBeforeVae(job.modelKey);
      } else log($t("queue.vaeDecoding"), "dim");
      dec = await decodeLatent(xf, H, W);
    }
    const img = dec.img; // fp32 (1,3,H,W) [-1,1]

    const cv = $("canvas");
    cv.width = pxW;
    cv.height = pxH;
    const cx = cv.getContext("2d");
    const im = cx.createImageData(pxW, pxH);
    const plane = pxW * pxH;
    for (let p = 0; p < plane; p++) {
      im.data[p * 4] = Math.min(255, Math.max(0, (img[p] + 1) * 127.5));
      im.data[p * 4 + 1] = Math.min(
        255,
        Math.max(0, (img[plane + p] + 1) * 127.5),
      );
      im.data[p * 4 + 2] = Math.min(
        255,
        Math.max(0, (img[2 * plane + p] + 1) * 127.5),
      );
      im.data[p * 4 + 3] = 255;
    }
    cx.putImageData(im, 0, 0);
    // 픽셀 판독 완료 → 이 job에서 생성된 텐서 전부 반환.
    // (img는 VAE 출력 버퍼 참조일 수 있으므로 반드시 판독 후에 놓는다)
    dec.release();
    disposeCross();
    sr.dispose();
    lll.dispose();
    disposeTensor(ctxPos.ctx);
    disposeTensor(ctxPos.ctxV);
    if (ctxNeg) {
      disposeTensor(ctxNeg.ctx);
      disposeTensor(ctxNeg.ctxV);
    }
    log(
      $t("queue.done", { sec: ((performance.now() - t0) / 1000).toFixed(1), seed }),
      "ok",
    );
    const metaTxt =
      $t("queue.resultMeta", { seed, pxW, pxH, steps, cfg, x: precision !== "standard" ? ` · ${PRECISION_LABEL[precision]}` : "", x2: weights === "int8" ? " int8" : "", x3: ec ? " · EasyCache" : "", x4: sp ? " · Spectrum" : "", x5: pixelDecoded ? $t("queue.metaPixelHead") : "", x6: sr.used ? $t("queue.metaReference", { snaprefLabel: snaprefLabel(job.snapref) }) : "", x7: lll.used.length ? $t("queue.metaControl", { llliteLabel: llliteLabel(lll.used, steps) }) : "" });
    $("genStat").textContent = metaTxt;
    if (folderMode.active) {
      // 폴더 자동저장: 디스크에 쓰고 objectURL 썸네일. dataURL 미보관.
      try {
        const blob = await canvasToBlob(cv);
        const name = await saveBlobToFolder(blob);
        pushToGalleryFromBlob(blob, pxW, pxH, `${metaTxt} · ${name}`, name, job.expanded);
        log($t("queue.saved", { name }), "ok");
      } catch (e) {
        // 쓰기 실패(권한 회수/용량 등): 세션 메모리로 폴백해 결과 유실 방지
        log($t("queue.folderSaveFailed", { error: e.message }), "err");
        pushToGallery(cv, metaTxt, job.expanded);
      }
      // 폴더 모드에선 수동 저장 버튼은 계속 비활성(자동저장 안내 유지)
    } else {
      $("btnSave").disabled = false;
      pushToGallery(cv, metaTxt, job.expanded); // 스택에 썸네일 추가 (최신이 앞)
    }
  }
}
// 생성 버튼 = 배치. 클릭 시점(사용자 의도 지점)에서 장수를 읽어 enqueueGenerate를
// 그만큼 반복 호출한다. enqueueGenerate는 '1장 확정' 단일 책임만 지므로, 시드(-1
// 랜덤)·와일드카드 전개 등 '생성마다 달라지는' 로직이 매 호출마다 독립 적용된다.
// 와일드카드 묶음은 누를 때 한 번만 받는다. 문법이 없으면 기다리지 않고 바로 큐에 넣는다.
let preparing = false;
const runBatch = async () => {
  const raw = parseInt($("batch").value, 10);
  const n = Math.min(100, Math.max(1, isNaN(raw) ? 1 : raw));
  const texts = [$("prompt").value, $("negative").value];
  let expandFor = null;
  if (texts.some(hasSyntax)) {
    if (preparing) return; // 받는 중에 또 누름
    preparing = true;
    const notes = new Set();
    try {
      expandFor = await prepareWildcards(texts, getUser(), notes);
    } catch (e) {
      log(e.message, "err");
      return;
    } finally {
      preparing = false;
      for (const m of notes) log(m, "dim");
    }
    if ($("btnGen").disabled) return log($t("queue.modelChangedWhileFetching"), "err");
  }
  // 검증 실패(해상도/SPEED)면 첫 호출에서 false → 즉시 중단(로그 N번 반복 방지)
  for (let i = 0; i < n; i++) {
    if (!enqueueGenerate(expandFor)) break;
  }
};

export { cancelCurrent, runBatch };

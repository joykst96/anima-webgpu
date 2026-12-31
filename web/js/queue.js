// 생성 큐: 설정을 스냅샷해 넣고, 한 장씩 만들어(engine.js → generate.js) 캔버스 · 갤러리 · 폴더에 남긴다
import { $t } from "./i18n.js";
import { setBefore } from "./compare.js";
import { $, log } from "./dom.js";
import { cancelGenerate, finishJob, generate, loadState } from "./engine.js";
import { drawImage } from "./engine-view.js";
import { canvasToBlob, folderMode, pushToGallery, pushToGalleryFromBlob, refreshPickDirBtn, saveBlobToFolder } from "./gallery.js";
import { applyInpaint, inpaintBefore, inpaintQueued } from "./inpaint-link.js";
import { inpaintSize, snapshotLllite } from "./lllite-state.js";
import { lora } from "./lora.js";
import { prepKey } from "./prep-gate.js";
import { genQueue, jobState } from "./queue-state.js";
import { settings } from "./settings.js";
import { snapshotSnapref } from "./snapref-state.js";
import { getUser, hasSyntax, prepareWildcards } from "./wildcard.js";

// ───────── 생성 큐 + 러너 ─────────
let jobSeq = 0;

// '생성' = 현재 설정을 스냅샷해 큐에 추가. 비어있으면 러너가 즉시 시작.
// 성공하면 true, 검증 실패로 큐에 넣지 못하면 false (배치 루프가 조기중단에 사용).
// expandFor: 와일드카드를 쓸 때만 — 이 장의 시드로 [긍정, 부정]을 전개하는 함수 (wildcard.js prepareWildcards)
function enqueueGenerate(expandFor = null) {
  const edit = inpaintSize(), // 인페인트는 고칠 그림의 크기 그대로 만든다
    pxW = edit?.width ?? +$("width").value,
    pxH = edit?.height ?? +$("height").value;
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
  const speedOn = $("speedChk").checked && !edit; // 인페인트는 원본 크기의 잠재에서 시작하므로 도중에 크기를 바꾸는 SPEED와 함께 쓸 수 없다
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
    pixelDetile: settings.pixelDetile,
    snapref: snapshotSnapref(), // 참조 이미지(SnapRef): { refs: [{ image, mode }, …] } 또는 null
    before: edit ? inpaintBefore() : null, // 인페인트 · 스케치: 결과와 견줄 원본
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
  let made = null; // 마지막으로 만든 장의 준비 구성
  $("btnCancel").style.display = "";
  // 큐가 도는 동안 DiT 세션을 내리는 동작 잠금 (loadAll/applyLora도 queueBusy()로 거부)
  $("btnLoad").disabled = true;
  $("btnLoraApply").disabled = true;
  while (genQueue.length) {
    jobState.cur = genQueue.shift();
    made = prepKey(jobState.cur);
    renderQueue();
    try {
      await runJob(jobState.cur);
    } catch (e) {
      log($t("queue.generationFailed", { error: e.message }), "err");
      if (/external Instance|[Dd]evice.*lost|mapAsync/.test(e.message))
        log($t("queue.gpuContextLost"), "err");
      console.error(e);
    }
    await finishJob();
    jobState.cur = null;
    renderQueue();
  }
  pumping = false;
  $("btnCancel").style.display = "none";
  $("btnLoad").disabled = loadState.loading;
  $("btnLoraApply").disabled = !lora.dirty || loadState.loading;
  document.dispatchEvent(new CustomEvent("anima:queue-idle", { detail: { key: made } }));
}

function cancelCurrent() {
  if (jobState.cur) {
    cancelGenerate();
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

async function runJob(job) {
  const made = await generate(job);
  if (!made) return;
  const { image, meta } = made,
    { pxW, pxH, expanded, before } = job;
  drawImage(image);
  setBefore(before).catch(console.error);
  const cv = $("canvas");
  $("genStat").textContent = meta;
  if (!folderMode.active) {
    $("btnSave").disabled = false;
    pushToGallery(cv, meta, expanded, before); // 스택에 썸네일 추가 (최신이 앞)
    return;
  }
  // 폴더 자동저장: 디스크에 쓰고 objectURL 썸네일. dataURL 미보관. 수동 저장 버튼은 계속 비활성(자동저장 안내 유지)
  try {
    const blob = await canvasToBlob(cv);
    const name = await saveBlobToFolder(blob);
    pushToGalleryFromBlob(blob, pxW, pxH, `${meta} · ${name}`, name, expanded, before);
    log($t("queue.saved", { name }), "ok");
  } catch (e) {
    // 쓰기 실패(권한 회수/용량 등): 세션 메모리로 폴백해 결과 유실 방지
    log($t("queue.folderSaveFailed", { error: e.message }), "err");
    pushToGallery(cv, meta, expanded, before);
  }
}
// 생성 버튼 = 배치. 클릭 시점(사용자 의도 지점)에서 장수를 읽어 enqueueGenerate를
// 그만큼 반복 호출한다. enqueueGenerate는 '1장 확정' 단일 책임만 지므로, 시드(-1
// 랜덤)·와일드카드 전개 등 '생성마다 달라지는' 로직이 매 호출마다 독립 적용된다.
// 와일드카드 묶음은 누를 때 한 번만 받는다. 문법이 없으면 기다리지 않고 바로 큐에 넣는다.
let preparing = false;
const runBatch = async () => {
  if (preparing) return; // 준비하는 중 · 와일드카드를 받는 중에 또 누름
  preparing = true;
  try {
    await enqueueBatch();
  } finally {
    preparing = false;
    inpaintQueued();
  }
};
async function enqueueBatch() {
  const raw = parseInt($("batch").value, 10);
  const n = Math.min(100, Math.max(1, isNaN(raw) ? 1 : raw));
  try {
    if (!(await applyInpaint())) return; // 편집 중이면 그 그림을 고친다(inpaint-link.js)
  } catch (e) {
    return log($t("inpaint.failed", { error: e.message }), "err");
  }
  // 모델을 다시 올리는 중이면(편집을 열면 저절로 시작된다) 끝난 뒤에 넣는다 — 올라온 모델이 없으면 엔진이 그 장을 건너뛴다
  while (loadState.loading) await new Promise((r) => setTimeout(r, 200));
  const texts = [$("prompt").value, $("negative").value];
  let expandFor = null;
  if (texts.some(hasSyntax)) {
    const notes = new Set();
    try {
      expandFor = await prepareWildcards(texts, getUser(), notes);
    } catch (e) {
      log(e.message, "err");
      return;
    } finally {
      for (const m of notes) log(m, "dim");
    }
    if ($("btnGen").disabled) return log($t("queue.modelChangedWhileFetching"), "err");
  }
  // 검증 실패(해상도/SPEED)면 첫 호출에서 false → 즉시 중단(로그 N번 반복 방지)
  for (let i = 0; i < n; i++) {
    if (!enqueueGenerate(expandFor)) break;
  }
}

export { cancelCurrent, runBatch };

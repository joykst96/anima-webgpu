// 엔진의 알림(engine.js가 document의 이벤트로 바꿔 준다)을 생성 페이지에 그린다: 로그 · 진행 바 · 상태 문구 · 버튼 잠금 · 미리보기.
// main.js가 다른 화면 모듈보다 먼저 불러온다 — 같은 알림을 듣는 화면(page-ui.js · snapref-ui.js 등)이 여기서 바뀐 버튼 상태를 보게.
import { $t } from "./i18n.js";
import { $ } from "./dom.js";
import { MODELS } from "./config.js";
import { lora } from "./lora.js";
import { markLoraDirty } from "./lora-ui.js";
import { showExpanded } from "./wildcard-ui.js";

const on = (type, fn) => document.addEventListener(type, (e) => fn(e.detail));
const width = (id, frac) => ($(id).style.width = frac * 100 + "%");

// ── 모델 로드 (loader.js) ──
let loraSeen = 0; // 로드 · 반영을 시작할 때의 lora.changes
on("anima:load-busy", ({ busy }) => {
  $("btnLoad").disabled = busy;
  if (busy) loraSeen = lora.changes;
});
on("anima:load-progress", ({ name, index, count, fraction }) => {
  width("loadBar", (index + fraction) / count);
  $("loadStat").textContent = `${name} ${(fraction * 100) | 0}%`;
});
// replaces: 이 문구가 아직 떠 있을 때만 바꾼다 (그사이 다른 문구로 바뀌었으면 그대로 둔다)
on("anima:load-status", ({ text, replaces }) => {
  if (replaces === undefined || $("loadStat").textContent === replaces) $("loadStat").textContent = text;
});
on("anima:load-done", ({ label }) => {
  $("btnGen").disabled = false;
  $("loadStat").textContent = $t("loader.modelReady", { label });
});
on("anima:lora-dirty", markLoraDirty);
on("anima:lora-applied", ({ text }) => {
  if (lora.changes !== loraSeen) return markLoraDirty(); // 반영하는 사이에 또 바꿨다 — 그것은 아직 안 들어갔다
  lora.dirty = false;
  $("btnLoraApply").disabled = true;
  $("btnLoraApply").textContent = $t("loader.loraApply");
  $("loraStat").textContent = text;
});
// 내린 동안 다른 동작(LoRA 반영 시도 등)이 생성 버튼 상태를 바꿨을 수 있다 — 선택한 모델 기준으로 다시 맞춘다(model-ui onModelChange와 같은 기준)
on("anima:model-restored", ({ loaded }) => {
  const key = $("modelSel").value,
    ready = loaded.includes(key);
  $("btnGen").disabled = !ready;
  const { label } = MODELS[key]; // 내린 사이에 다른 모델을 골랐다가 돌아왔으면 "가중치 필요"가 남아 있다
  if (ready && $("loadStat").textContent === $t("modelUi.needsWeights", { label })) $("loadStat").textContent = $t("modelUi.ready", { label });
});

// ── 생성 (generate.js) ──
on("anima:gen-status", ({ text, fraction }) => {
  if (text !== undefined) $("genStat").textContent = text;
  if (fraction !== undefined) width("genBar", fraction);
});
on("anima:gen-start", ({ expanded }) => {
  $("btnSave").disabled = true;
  showExpanded(expanded);
});
on("anima:gen-step", ({ step, steps, text }) => {
  width("genBar", step / steps);
  $("genStat").textContent = text;
});
on("anima:gen-preview", ({ image }) => drawImage(image));

// ImageData를 결과 캔버스에
function drawImage(image) {
  const cv = $("canvas");
  cv.width = image.width;
  cv.height = image.height;
  cv.getContext("2d").putImageData(image, 0, 0);
}

export { drawImage };

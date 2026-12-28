// 멀티 LoRA 입력 UI + 반영
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { lora, LORA_DIRTY_MSG } from "./lora.js";
import { ditSessions, reloadDit } from "./loader.js";
import { BUSY_MSG, queueBusy } from "./queue-state.js";

let loraSeq = 0;
const reads = new Set(); // 읽는 중인 LoRA 파일 (실패도 끝난 것으로 친다 — 각자 로그를 남긴다)
const loraReadsDone = () => Promise.all([...reads]);
// ── 멀티 LoRA UI ──
function markLoraDirty() {
  lora.dirty = true;
  const btn = $("btnLoraApply");
  btn.disabled = queueBusy(); // 생성 중엔 반영 불가 — 큐가 끝나면 queue.js가 다시 켠다
  btn.textContent = $t("loraUi.applyPending");
  $("loraStat").textContent = LORA_DIRTY_MSG;
}

function createLoraRow(item) {
  const row = document.createElement("div");
  row.dataset.loraId = item.id;
  row.className = "lora-row";
  row.dataset.label = $t("loraUi.strength"); // 슬라이더 앞 글자 (app.css .lora-row::before)
  const file = document.createElement("input");
  file.type = "file";
  file.accept = ".safetensors";
  const onPick = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      log(
        $t("loraUi.reading", { name: f.name, mb: (f.size / 2 ** 20).toFixed(0) }),
        "dim",
      );
      // 파싱은 Worker가 수행 — 메인은 ArrayBuffer만 보관 (메인 스레드 비차단)
      const buffer = await f.arrayBuffer();
      item.src = { buffer };
      item.fileName = f.name;
      markLoraDirty(); // 즉시 컴파일 안 함 — 대기
    } catch (err) {
      log($t("loraUi.loadFailed", { error: err.message }), "err");
      item.src = null;
    }
  };
  file.onchange = (e) => {
    const p = onPick(e).finally(() => reads.delete(p));
    reads.add(p);
  };
  const wlabel = document.createElement("span");
  wlabel.className = "lora-weight";
  wlabel.textContent = item.weight.toFixed(2);
  const w = document.createElement("input");
  w.type = "range";
  w.min = "0";
  w.max = "2";
  w.step = "0.05";
  w.value = item.weight;
  w.oninput = () => {
    item.weight = +w.value;
    wlabel.textContent = item.weight.toFixed(2);
  };
  w.onchange = () => {
    if (!item.src) return;
    // 단일 LoRA면 강도가 그래프 lora_scale로 가므로 재컴파일 불필요 — 다음 생성에 즉시 반영.
    // 멀티면 SVD 병합에 강도가 들어가므로 재반영 필요.
    if (lora.items.filter((i) => i.src).length >= 2) markLoraDirty();
  };
  const del = document.createElement("button");
  del.textContent = "×";
  del.className = "lora-del";
  del.onclick = () => {
    const had = !!item.src;
    lora.items = lora.items.filter((x) => x.id !== item.id);
    row.remove(); // 이 행만 제거 — 나머지 행은 그대로
    if (had) markLoraDirty();
  };
  row.append(file, w, wlabel, del);
  return row;
}

async function applyLora() {
  if (queueBusy()) {
    log(BUSY_MSG, "err");
    return;
  }
  const btn = $("btnLoraApply");
  btn.disabled = true;
  btn.textContent = $t("loraUi.applying");
  // 병합·컴파일 중 생성 차단 (오류 방지)
  $("btnGen").disabled = true;
  $("loadBar").style.width = "0%";
  const n = lora.items.filter((i) => i.src).length;
  $("loraStat").textContent = n
    ? $t("loraUi.merging", { n })
    : $t("loraUi.removing");
  try {
    const r = await reloadDit(); // 한 번만 컴파일 (병합은 Worker)
    // 실제로 다시 올렸을 때만 '반영됨'. 건너뛴 경우 dirty를 남겨야 나중에 다시 반영할 수 있다
    // (예전엔 항상 dirty=false → 상주 모델엔 LoRA가 안 들어갔는데 반영 버튼까지 잠겼다).
    if (r === "ok") lora.dirty = false; // 상태 문구는 loadAll이 채운다
    else if (r === "not-loaded")
      $("loraStat").textContent = $t("loraUi.modelNotLoaded");
    else if (r === "failed") $("loraStat").textContent = $t("loraUi.applyFailedSeeLog");
  } catch (e) {
    log($t("loraUi.applyFailedError", { error: e.message }), "err");
    $("loraStat").textContent = $t("loraUi.applyFailed");
  } finally {
    btn.textContent = lora.dirty ? $t("loraUi.applyPending") : $t("loraUi.apply");
    btn.disabled = !lora.dirty;
    // 생성 가능 = 드롭다운의 모델이 상주 중 (onModelChange와 같은 기준). 다른 모델이 상주해도 켜지 않는다.
    const ready = !!ditSessions[$("modelSel").value];
    $("btnGen").disabled = !ready;
    $("loadBar").style.width = "0%";
  }
}

function addLoraRow() {
  const item = { id: ++loraSeq, src: null, fileName: "", weight: 1.0 };
  lora.items.push(item);
  $("loraList").appendChild(createLoraRow(item)); // 새 행만 추가
}
export { loraReadsDone };
export function initLoraUI() {
  $("btnLoraAdd").addEventListener("click", addLoraRow);
  $("btnLoraApply").addEventListener("click", applyLora);
  addLoraRow(); // 기본 1줄
}


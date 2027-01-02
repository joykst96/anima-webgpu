// 멀티 LoRA 입력 UI + 반영
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { lora, LORA_DIRTY_MSG } from "./lora.js";
import { ditSessions, readLora, reloadDit } from "./engine.js";
import { BUSY_MSG, queueBusy } from "./queue-state.js";

let loraSeq = 0;
const reads = new Set(); // 읽는 중인 LoRA 파일 (실패도 끝난 것으로 친다 — 각자 로그를 남긴다)
const loraReadsDone = () => Promise.all([...reads]);
// ── 멀티 LoRA UI ──
function markLoraDirty() {
  lora.dirty = true;
  lora.changes++;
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
      // 읽기 · 파싱 · 병합은 엔진 쪽에서 한다 — 화면은 번호만 갖는다
      item.src = await readLora(f);
      item.fileName = f.name;
      markLoraDirty(); // 즉시 컴파일 안 함 — 대기
    } catch (err) {
      log($t("loraUi.loadFailed", { error: err.message }), "err");
      if (item.src) markLoraDirty(); // 바꾸려던 파일을 못 읽었다 — 올라온 모델에는 앞의 것이 남아 있다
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
    // 강도는 다음 생성에 바로 반영된다: 하나면 그래프 입력(lora_scale)으로, 가중치에 합친 모델이면 그 장을 시작할 때 다시 합쳐서(loader.js syncLoraStrength).
    // 여러 개를 슬롯에 넣은 모델(WebNN)만 강도가 슬롯 가중치에 들어가 있어 다시 반영해야 한다.
    if (lora.items.filter((i) => i.src).length >= 2 && !ditSessions[$("modelSel").value]?.loraBaked) markLoraDirty();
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
    // 반영됐으면("ok") 상태 문구와 dirty는 엔진의 알림이 이미 고쳤다(engine-view.js anima:lora-applied).
    // 건너뛴 경우 dirty를 남겨야 나중에 다시 반영할 수 있다
    if (r === "not-loaded")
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
export { loraReadsDone, markLoraDirty };
export function initLoraUI() {
  $("btnLoraAdd").addEventListener("click", addLoraRow);
  $("btnLoraApply").addEventListener("click", applyLora);
  addLoraRow(); // 기본 1줄
}


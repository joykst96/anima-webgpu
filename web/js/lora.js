// LoRA 상태 + 변환 워커 클라이언트

// ───────── LoRA (런타임 슬롯 주입) ─────────
import { $t, workerUrl } from "./i18n.js";
import { loraRank } from "./lora-plan.js";
import { parseSafetensors } from "./safetensors.js";

const lora = { items: [], lastReport: "", dirty: false, changes: 0 }; // items: [{ id, fileName, weight, src }] — src = { seq, rank }: 파일 바이트(files)의 번호와 최대 랭크, 아직 안 골랐으면 null. changes: 화면에서 목록 · 강도를 바꾼 횟수(반영하는 사이에 또 바꿨는지 본다)
const LORA_DIRTY_MSG = $t("lora.dirty");
// 슬롯 그래프의 lora_scale 입력에 줄 값. LoRA가 하나면 그 강도(슬라이더가 재컴파일 없이 바로 반영된다),
// 여러 개면 강도가 슬롯 가중치에 이미 들어가 있으므로 1(lora-worker.js). 가중치에 합친 모델(lora-bake.js)에는 이 입력이 없다.
function loraGraphScale() {
  const active = lora.items.filter((i) => i.src);
  return active.length === 1 ? Math.max(0, active[0].weight) : 1;
}
// 고른 LoRA 파일의 바이트. 엔진 쪽에만 둔다(화면은 번호만 갖는다)
const files = new Map();
let fileSeq = 0;
async function addLoraFile(file) {
  const bytes = await file.arrayBuffer(),
    rank = loraRank(parseSafetensors(bytes).tensors);
  files.set(++fileSeq, bytes);
  return { seq: fileSeq, rank };
}
// 지금 목록의 LoRA들 — 가중치에 합칠 때 쓴다(lora-bake.js)
const activeLoras = () => lora.items.filter((i) => i.src).map((i) => ({ seq: i.src.seq, weight: Math.max(0, i.weight), buffer: files.get(i.src.seq) }));
const dropLoraFile = (seq) => files.delete(seq);
// 워커 소스: web/workers/lora-worker.js

// ───────── LoRA 변환 Worker (svd-js, 메인 비차단) ─────────
let _loraWorker = null;
function getLoraWorker() {
  if (_loraWorker) return _loraWorker;
  _loraWorker = new Worker(workerUrl("lora-worker.js"), {
    type: "module",
  });
  return _loraWorker;
}
// sized: 슬롯을 실제 랭크에 맞춘 배치(layout)로 만든다 — 그래프도 그 배치로 고쳐야 한다(onnx-lora.js)
function buildLoraBinAsync(manifest, active, sized, onProg) {
  return new Promise((resolve, reject) => {
    const wk = getLoraWorker();
    const handle = (ev) => {
      const m = ev.data;
      if (m.type === "progress") onProg && onProg(m.value);
      else if (m.type === "done") {
        wk.removeEventListener("message", handle);
        resolve({ bytes: m.bytes, layout: m.layout, report: m.report });
      } else if (m.type === "error") {
        wk.removeEventListener("message", handle);
        reject(new Error(m.message));
      }
    };
    wk.addEventListener("message", handle);
    const loras = active.map((i) => ({
      fileName: i.fileName,
      weight: i.weight,
      buffer: files.get(i.src.seq),
    }));
    wk.postMessage({ manifest, loras, sized });
  });
}

export { activeLoras, addLoraFile, buildLoraBinAsync, dropLoraFile, lora, loraGraphScale, LORA_DIRTY_MSG };

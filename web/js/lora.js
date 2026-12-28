// LoRA 상태 + 변환 워커 클라이언트

// ───────── LoRA (런타임 슬롯 주입) ─────────
import { $t, workerUrl } from "./i18n.js";

const lora = { items: [], lastReport: "", dirty: false }; // items: [{file, fileName, src, weight, id}]
const LORA_DIRTY_MSG = $t("lora.dirty");
// 슬롯 그래프의 lora_scale 입력에 줄 값. LoRA가 하나면 그 강도(슬라이더가 재컴파일 없이 바로 반영된다),
// 여러 개면 강도가 병합 단계(SVD)에 이미 들어가 있으므로 1.
function loraGraphScale() {
  const active = lora.items.filter((i) => i.src);
  return active.length === 1 ? Math.max(0, active[0].weight) : 1;
}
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
function buildLoraBinAsync(manifest, active, onProg) {
  return new Promise((resolve, reject) => {
    const wk = getLoraWorker();
    const handle = (ev) => {
      const m = ev.data;
      if (m.type === "progress") onProg && onProg(m.value);
      else if (m.type === "done") {
        wk.removeEventListener("message", handle);
        resolve({ bytes: m.bytes, report: m.report });
      } else if (m.type === "error") {
        wk.removeEventListener("message", handle);
        reject(new Error(m.message));
      }
    };
    wk.addEventListener("message", handle);
    const loras = active.map((i) => ({
      fileName: i.fileName,
      weight: i.weight,
      buffer: i.src.buffer,
    }));
    wk.postMessage({ manifest, loras });
  });
}

export { buildLoraBinAsync, lora, loraGraphScale, LORA_DIRTY_MSG };

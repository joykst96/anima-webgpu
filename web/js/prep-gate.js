// 미리 준비(prepare.js)를 도중에 그만두게 하는 문. 준비는 세션을 만들고 내리는 긴 일이라 아무 데서나 끊을 수 없다 —
// 단계 사이(checkPrep)에서만 보고, 그사이 화면이 다른 구성을 원하게 됐으면 Superseded를 던져 뒷정리(finally)를 거쳐 끝낸다.
// 생성 중에도 같은 단계들을 지나지만 그때는 도는 준비가 없어 아무 일도 하지 않는다.
import { lora } from "./lora.js";

let running = null, // 지금 도는 준비의 구성(prepKey). 없으면 null
  wanted = null; // 지금 원하는 구성. 모델을 다시 올리려는 중이면 null

// 장의 설정 가운데 준비(세션 · 참조 K/V · 조건 벡터)를 가르는 것만. 화면(preload.js)과 엔진이 같은 것으로 견준다
const prepKey = (job) =>
  JSON.stringify([
    job.modelKey,
    job.pxW,
    job.pxH,
    !!job.speed,
    job.snapref && [job.cfg > 1, ...lora.items.map((i) => i.src && i.weight), ...job.snapref.refs.map((r) => [r.image.seq, r.mode, r.trim])], // CFG > 1이면 WebNN은 참조를 가리는 그래프를 쓴다. LoRA 강도는 레퍼런스 패스에도 들어간다
    job.lllite && job.lllite.map((s) => [s.id, s.model, s.kind, s.source.image ?? s.source.seq]), // 인페인트는 그림으로 가른다 — 칠한 곳만 바뀌면 하던 준비(인코딩)를 그대로 쓴다
  ]);

class Superseded extends Error {}
const wantPrep = (key) => void (wanted = key);
const isWanted = (key) => wanted === key;
const setRunning = (key) => void (running = key);
// 준비가 낡았으면 던진다. 오류(e)를 잡은 곳에서는 먼저 이것을 부른다 — 화면이 뺀 그림은 엔진에서도 지워지므로, 낡은 준비의 오류는 실패가 아니다.
// 그만두는 사이에 같은 구성을 다시 원하게 됐어도 이미 그만둔 것은 끝까지 그만둔다
function throwIfStale(e) {
  if (e instanceof Superseded) throw e;
  if (running !== null && running !== wanted) throw new Superseded();
}
async function checkPrep() {
  if (running === null) return;
  await new Promise((r) => setTimeout(r)); // 화면이 보낸 메시지를 먼저 받는다
  throwIfStale();
}

export { Superseded, checkPrep, isWanted, prepKey, setRunning, throwIfStale, wantPrep };

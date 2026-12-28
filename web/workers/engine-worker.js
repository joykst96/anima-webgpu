// 엔진 워커: 모델 로드 · 텍스트 인코딩 · 디노이즈 · 디코드 · 참조 이미지 · 구도 제어를 화면과 다른 스레드에서 돌린다. 부르는 쪽은 js/engine.js.
//   화면 → 여기  { state } 화면에서 고른 값들 · { id, op, args } 할 일(engine-ops.js)
//   여기 → 화면  { ready } · { id, result | error } · { id, progress } · { log } · { event, detail } · { remember }. 바뀐 엔진 상태(state)는 어느 것에든 함께 싣는다
// ort.js에 최상위 await가 있어 다 불러오기 전에 온 메시지는 놓친다 — 화면은 ready를 받은 뒤에 보낸다.
import { applyScreenState, describe, ops, progress } from "../js/engine-ops.js";
import { connectHost } from "../js/host.js";

let last = "", // 화면에 마지막으로 알린 상태
  screen = null,
  store = {};
function post(msg, transfer = []) {
  const state = describe(),
    text = JSON.stringify(state);
  if (text !== last) (last = text), (msg.state = state);
  postMessage(msg, transfer);
}
// 그림(ImageData)은 복사하지 않고 넘긴다
const pixels = (v) => (v?.image instanceof ImageData ? [v.image.data.buffer] : []);

connectHost({
  log: (msg, cls) => post({ log: msg, cls }),
  emit: (type, detail) => post({ event: type, detail }, pixels(detail)),
  screen: () => screen,
  recall: (key) => store[key] ?? null,
  remember: (key, text) => post({ remember: key, text: (store[key] = text) }),
});

onmessage = async ({ data }) => {
  if (data.state) {
    applyScreenState(data.state);
    screen = data.state.screen;
    store = data.store ?? store;
    return;
  }
  const { id, op, args } = data;
  try {
    const more = progress.has(op) ? [(v) => post({ id, progress: v })] : [];
    const result = await ops[op](...args, ...more);
    post({ id, result }, pixels(result));
  } catch (e) {
    post({ id, error: { message: e?.message ?? String(e), stack: e?.stack } });
  }
};
postMessage({ ready: { gpu: !!navigator.gpu, ml: "ml" in navigator } });

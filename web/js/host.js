// 엔진(모델 로드 · 세션 · 생성)이 화면과 만나는 유일한 곳. 엔진 모듈은 document나 dom.js를 직접 쓰지 않고 여기로만 알리고 묻는다 —
// 엔진은 워커에서 돌기 때문이다(engine.js). 붙이는 쪽: 화면은 engine.js, 워커는 workers/engine-worker.js.
//   log(문구, 종류)      로그 한 줄
//   emit(이름, detail)  진행 · 상태 알림 — 화면에서는 document의 CustomEvent가 된다
//   screen()            지금 화면에서 고른 값 { modelKey, width, height, preview }
//   recall(열쇠) · remember(열쇠, 글)   다음 방문까지 기억할 것 (localStorage — 워커에는 없다). 열쇠는 STORE_KEYS에 적는다
const STORE_KEYS = ["anima.mirrorSizes"];
let host = null;
const connectHost = (h) => (host = h);

const log = (msg, cls = "") => host.log(msg, cls);
const screen = () => host.screen();
const recall = (key) => host.recall(key);
const remember = (key, text) => host.remember(key, text);

// 엔진 안에서 듣는 쪽(on)이 화면보다 먼저 받는다
const inner = new Map();
const on = (type, fn) => inner.set(type, [...(inner.get(type) ?? []), fn]);
const emit = (type, detail) => {
  for (const fn of inner.get(type) ?? []) fn(detail);
  host.emit(type, detail);
};

// 화면이 한 번 그려지게 한다. 바로 뒤에 이 스레드를 몇 초씩 막는 일(세션 만들기)이 오므로, 메인 스레드에서 돌면 그 전에 문구가 나와야 한다.
// 탭이 가려져 있으면 프레임이 오지 않는다 → 50ms만 기다린다. 워커에서 돌면 화면을 막지 않으므로 기다릴 것이 없다.
const nextPaint = () =>
  typeof document === "undefined"
    ? Promise.resolve()
    : new Promise((r) => {
        const t = setTimeout(r, 50);
        requestAnimationFrame(() => requestAnimationFrame(() => (clearTimeout(t), r())));
      });

export { STORE_KEYS, connectHost, emit, log, nextPaint, on, recall, remember, screen };

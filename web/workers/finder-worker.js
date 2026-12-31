// 물건 선택을 CPU에서 도는 워커(sam2.js). 띄우는 쪽은 finder/index.html, 부르는 쪽은 js/finder-cpu.js.
//   화면 → 여기  { image, rev, x, y }     여기 → 화면  { result } · { error } · { progress } · { log, cls }
// ort.js에 최상위 await가 있어 다 불러오기 전에 온 메시지는 놓친다 — ready를 알린 뒤에 통로(port)를 받는다.
import { connectHost } from "../js/host.js";
import { ort } from "../js/ort.js";
import { createFinder } from "../js/sam2.js";

let port = null;
connectHost({ log: (msg, cls) => port?.postMessage({ log: msg, cls }), emit() {}, screen: () => null, recall: () => null, remember() {} });
// 격리된 곳에서만 CPU 여러 개를 쓴다. 절반만 써서 그림을 만드는 쪽과 화면에 남겨 둔다
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, Math.ceil(navigator.hardwareConcurrency / 2)) : 1;
const finder = createFinder("wasm");

onmessage = ({ data }) => {
  port = data.port;
  port.onmessage = async ({ data: req }) => {
    try {
      const result = await finder.find(req, (progress) => port.postMessage({ progress }));
      port.postMessage({ result }, result.masks.map((m) => m.buffer));
    } catch (e) {
      console.error(e);
      port.postMessage({ error: e?.message ?? String(e) });
    }
  };
};
postMessage({ ready: true });

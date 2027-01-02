// 브라우저의 WebNN이 DirectML로 도는지 검사한다. WebNN은 속도 때문에 쓰는 것이라 WebGPU 실행기로 돌면 모델을 올리지 않는다(loader.js loadAll).
// 최근 Chrome·Edge(159에서 확인)는 Windows에서 WebNN을 DirectML 대신 ORT의 WebGPU 실행기로 돌린다(실행기 정렬이 "WebGPU > DirectML"로 고정이고,
// 페이지가 고를 방법이 없다). 그 실행기는 이 모델에서 3배 느리고, fp16 MatMul의 합을 fp16으로 누적해 그림까지 달라진다.
// 브라우저를 DIRECTML_SWITCHES로 켜면 DirectML로 돈다 → 그 옵션이 든 바탕 화면 바로 가기를 만들게 안내한다.
//   --webnn-ort-ignore-ihv-eps: WebGPU 실행기를 후보에서 뺀다.
//   --disable-features=WebNNCompilerProcess: Chrome 160부터 그래프를 격리된 프로세스에서 컴파일하는데, 거기서는 DirectML을 쓸 수 없어
//     앞 옵션만으로는 LiteRT로 넘어간다(160 · 162에서 확인). 159에서는 있으나 없으나 같다.
// 바로 가기는 프로필 폴더를 따로 쓴다: 이미 켜져 있는 브라우저에는 옵션이 먹지 않는데, 폴더가 다르면 따로 켜지기 때문이다(대신 모델을 한 번 새로 받는다).
// WebNN 플래그도 함께 켜므로 chrome://flags 설정은 필요 없다.
import { $t } from "./i18n.js";

const DIRECTML_SWITCHES = "--webnn-ort-ignore-ihv-eps --disable-features=WebNNCompilerProcess";
const BROWSERS = {
  chrome: { brand: "Google Chrome", exe: "%ProgramFiles%\\Google\\Chrome\\Application\\chrome.exe" },
  edge: { brand: "Microsoft Edge", exe: "%ProgramFiles(x86)%\\Microsoft\\Edge\\Application\\msedge.exe" },
  // 웨일 5(Chrome 156 기반)는 옵션이 없어도 DirectML이지만 WebNN 플래그는 필요하다. 기반 버전이 오르면 옵션도 필요해진다
  whale: { brand: "Whale", exe: "%ProgramFiles%\\Naver\\Naver Whale\\Application\\whale.exe" },
};
// 지금 브라우저. 셋이 아니면 Edge로 안내한다 — Windows에 늘 있고, 다른 브라우저는 확인하지 않았다
const shortcutBrowser = () => {
  const brands = (navigator.userAgentData?.brands ?? []).map((b) => b.brand);
  return Object.keys(BROWSERS).find((k) => brands.includes(BROWSERS[k].brand)) ?? "edge";
};
// Windows '새로 만들기 › 바로 가기'의 위치 칸에 넣는 한 줄. %…%는 Windows가 펼친다.
// 그 칸은 259자까지고 넘으면 말없이 잘린다(펼치기 전 길이로 센다). 페이지 주소를 뺀 길이가 Edge용이 가장 길어 227자다 → 주소는 32자까지.
// 프로필 폴더 이름은 바꾸지 말 것: 바로 가기를 다시 만든 사람이 받아 둔 모델과 설정을 그대로 쓴다
const shortcutLine = (browser) =>
  `"${BROWSERS[browser].exe}" --user-data-dir="%LOCALAPPDATA%\\Anima-${browser}" --enable-features=WebMachineLearningNeuralNetwork ${DIRECTML_SWITCHES} --app=${new URL("../", import.meta.url).href}`;

// 실행기 이름은 알려 주지 않으므로 계산 결과로 가린다. 둘 다 맞아야 DirectML로 본다.
//   cast: 3e9(fp32) → int32. WGSL은 fp32로 나타낼 수 있는 가장 큰 int32인 2147483520으로, D3D는 2147483647로 자른다.
//         셰이더 언어의 규칙이라 아래의 계산 오류가 고쳐져도 남는 차이다.
//   sum:  1을 4096번 더한다(fp16 MatMul). fp16은 2048부터 간격이 2라서, fp16으로 하나씩 누적하면 2048에서 멈춘다.
const N = 4096;
async function probe() {
  const ctx = await navigator.ml.createContext({ deviceType: "gpu", powerPreference: "high-performance" });
  try {
    const b = new MLGraphBuilder(ctx);
    const desc = {
      a: { dataType: "float16", shape: [1, N] },
      w: { dataType: "float16", shape: [N, 4] },
      f: { dataType: "float32", shape: [4] },
    };
    const outs = { sum: { dataType: "float16", shape: [1, 4] }, cast: { dataType: "int32", shape: [4] } };
    const graph = await b.build({ sum: b.matmul(b.input("a", desc.a), b.input("w", desc.w)), cast: b.cast(b.input("f", desc.f), "int32") });
    const data = { a: new Uint16Array(N).fill(0x3c00), w: new Uint16Array(N * 4).fill(0x3c00), f: new Float32Array(4).fill(3e9) }; // 0x3c00 = fp16의 1
    const ins = {},
      res = {};
    for (const k in desc) ctx.writeTensor((ins[k] = await ctx.createTensor({ ...desc[k], writable: true })), data[k]);
    for (const k in outs) res[k] = await ctx.createTensor({ ...outs[k], readable: true });
    ctx.dispatch(graph, ins, res);
    const [sum, cast] = await Promise.all([ctx.readTensor(res.sum), ctx.readTensor(res.cast)]);
    return new Uint16Array(sum).every((v) => v === 0x6c00 /* fp16의 4096 */) && new Int32Array(cast).every((v) => v === 2147483647);
  } finally {
    ctx.destroy?.();
  }
}

let result = null; // 실행기는 브라우저를 다시 켜야 바뀐다 — 한 번만 잰다
// true = DirectML, false = 아니다(WebNN을 쓰지 않는다), null = 검사 자체가 실패했다(WebNN이 이 정도도 못 돌리면 모델을 올릴 때 이유가 나온다)
const webnnIsDirectml = () => (result ??= probe().catch((e) => (console.warn($t("webnnProvider.probeFailed"), e), null)));

export { shortcutBrowser, shortcutLine, webnnIsDirectml };

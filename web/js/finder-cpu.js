// 인페인트의 물건 선택을 CPU에서(기본). GPU 메모리를 쓰지 않고, 엔진과 다른 워커라서 그림을 만드는 중에도 찾는다.
// CPU 여러 개를 함께 쓰려면 교차 출처 격리가 필요한데 이 페이지는 격리되어 있지 않다 → 격리한 숨은 프레임(finder/index.html)을 두고 그 안의 워커에서 돌린다.
//   프레임에는 서버가 Document-Isolation-Policy 헤더를 붙인다(deploy/nginx.conf). 헤더가 없거나 모르는 브라우저면 CPU 하나로 돈다(약 5배 느리다)
import { $t, locale } from "./i18n.js";
import { log } from "./dom.js";

const START_MS = 60000;
let open = null; // { frame, port: Promise, fail } — 처음 찾을 때 띄우고, 편집을 닫거나 취소하면 없앤다

function start() {
  const frame = document.createElement("iframe");
  frame.hidden = true;
  frame.src = new URL(`../finder/index.html?lang=${locale}`, import.meta.url).href;
  const mine = { frame, fail: null };
  mine.port = new Promise((ok, no) => {
    const timer = setTimeout(() => no(new Error($t("inpaintEditor.finderNoStart"))), START_MS),
      hear = ({ source, data, ports }) => {
        if (source !== frame.contentWindow) return;
        clearTimeout(timer);
        removeEventListener("message", hear);
        ports[0] ? ok(ports[0]) : no(new Error(data.error));
      };
    addEventListener("message", hear);
    mine.stop = () => (clearTimeout(timer), removeEventListener("message", hear), no(new DOMException("closed", "AbortError")));
  });
  mine.port.catch(() => {});
  document.body.append(frame);
  return mine;
}
// 프레임을 없애면 워커도 함께 끝나 하던 계산이 멈추고 메모리가 돌아온다
function closeCpuFinder() {
  const was = open;
  open = null;
  if (!was) return;
  was.stop();
  was.fail?.(new DOMException("closed", "AbortError"));
  was.frame.remove();
}
// sam2.js find와 같다. 한 번에 하나만 부른다(inpaint-editor.js). signal을 끊으면 하던 계산도 그만둔다
async function findOnCpu({ signal, ...req }, onProgress) {
  signal.throwIfAborted();
  signal.addEventListener("abort", closeCpuFinder, { once: true });
  const mine = (open ??= start());
  try {
    const port = await mine.port;
    return await new Promise((ok, no) => {
      mine.fail = no;
      port.onmessage = ({ data: m }) => {
        if (m.log !== undefined) log(m.log, m.cls);
        else if (m.progress) onProgress(m.progress);
        else if (m.error) no(new Error(m.error));
        else ok(m.result);
      };
      port.postMessage(req);
    });
  } catch (e) {
    if (open === mine) closeCpuFinder(); // 띄우지 못한 것을 붙들고 있지 않게 — 다시 시도하면 새로 띄운다
    throw e;
  } finally {
    mine.fail = null;
    signal.removeEventListener("abort", closeCpuFinder);
  }
}

export { closeCpuFinder, findOnCpu };

// 인페인트의 물건 선택을 GPU에서(고급 옵션 — 기본은 CPU, finder-cpu.js). 생성과 GPU를 나눠 쓰므로 엔진 안에서 차례를 받아 돈다.
// 생성 · 모델 로드가 시작될 때 인코더를 내린다(releaseFinder). 읽은 결과는 남으므로 같은 그림이면 생성한 뒤에도 바로 찾는다.
import { runGpuWork } from "./lllite-state.js";
import { queueBusy } from "./queue-state.js";
import { createFinder } from "./sam2.js";
import { loadState } from "./sessions.js";

const finder = createFinder("webgpu");
// sam2.js find와 같다. 생성 · 로드 중이면 null — 끝난 뒤에 다시 부른다(inpaint-link.js)
const findObject = (req, onProgress) =>
  runGpuWork(() => loadState.warmup).then(() => runGpuWork(() => (queueBusy() || loadState.loading ? null : finder.find(req, onProgress))));
// GPU를 비운다. 생성과 로드는 GPU 차례가 빈 뒤에(llliteGpuIdle), 화면은 편집을 닫을 때 runGpuWork로 부른다
const releaseFinder = () => finder.release();

export { findObject, releaseFinder };

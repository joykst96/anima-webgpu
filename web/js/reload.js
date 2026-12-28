// 올라온 DiT를 지금 설정으로 다시 올려야 하는가. 로더(loader.js)와 '반영 필요' 표시를 하는 화면이 같이 쓴다 —
// dit은 엔진에서는 세션, 화면에서는 그 설명(engine-ops.js describe)이다. 여기서 새 항목을 읽으면 describe에도 더한다.
import { llliteMissing } from "./lllite-state.js";
import { settings } from "./settings.js";
import { snaprefTargetKind } from "./snapref-state.js";

// 상주 DiT를 지금 설정으로 다시 올려야 하는 까닭들: 정밀도 모드, 또는 WebNN이면 가중치(fp16/int8)가 만들 때와 다르면
// (requested·requestedWeights = 요청했던 값. int8 그래프가 없어 fp16으로 폴백한 경우에도 반복 재로드하지 않도록 실제 값이 아니라 요청값과 비교)
// 픽셀 헤드 옵션은 세션의 그래프를 바꾸므로(특징 출력) 켜고 끌 때도 다시 올린다 — WebGPU 세션과 WebNN 동적 그래프 세션.
// WebNN 정적 그래프(이전 빌드)에는 붙이지 않으니 무관하다.
function reloadReasons(dit) {
  const webnn = dit.precision === "webnn";
  return {
    precision: dit.requested !== settings.precision || (settings.precision === "webnn" && dit.requestedWeights !== settings.webnnWeights),
    pixelHead: (!dit.staticLat || !!dit.wnnDyn) && !!dit.requestedPixel !== settings.pixelHead,
    // 참조 이미지를 켜고 끌 때: 타깃용 그래프 ↔ 원래 그래프('두 캐릭터'를 켜고 끌 때: _srT ↔ _srTd). WebNN 세션은 장마다 맞춰 다시 만들므로 해당 없다
    snapref: !webnn && (dit.requestedSnapref || "") !== snaprefTargetKind(),
    // 구도 제어(LLLite): 켠 칸의 모듈이 세션에 없을 때만. 끌 때는 강도 0으로 두면 원래 그래프와 같은 값이라 다시 올리지 않는다.
    // WebNN은 장을 시작할 때 세션을 맞춰 만든다(snapref.js webnnSessionForJob)
    lllite: !webnn && llliteMissing(dit),
  };
}
const ditNeedsReload = (dit) => Object.values(reloadReasons(dit)).some(Boolean);

export { ditNeedsReload, reloadReasons };

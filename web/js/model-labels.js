// 모델 이름(배포 구성의 label — 글 하나이거나 { ko, en })을 화면 언어의 문자열로 바꿔 둔다. 다른 모듈은 MODELS[key].label을 그대로 쓴다.
// 화면(site.js)과 엔진(engine-ops.js)이 각각 불러온다 — 워커의 MODELS는 화면의 것과 다른 사본이다.
import { MODELS } from "./config.js";
import { $t, localText } from "./i18n.js";

for (const m of Object.values(MODELS)) m.label = localText(m.label);
MODELS.custom.label = $t("site.customModel");

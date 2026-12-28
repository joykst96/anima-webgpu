// 배포 구성(config.js)을 화면에 반영: 모델 드롭다운, 프롬프트 기본값, 출처 링크, 태그 도우미 링크.
// 예전엔 gen_models.py가 이 내용을 index.html에 직접 써 넣었다 — 이제 HTML은 배포와 무관하다.
import { $ } from "./dom.js";
import { $t, locale, localText } from "./i18n.js";
import { CONVERT_URL, MODELS, MODEL_SOURCES, MODEL_SOURCES_TITLE, PROMPT_DEFAULTS, SELECTED_MODEL, TAG_HELPER_URL } from "./config.js";

// 모델의 권장 프롬프트 (배포 목록의 모델별 prompt). 없는 쪽은 사이트 기본값(prompt_defaults).
export function promptDefaultsFor(key) {
  const m = MODELS[key] || {};
  return {
    positive: m.positive ?? PROMPT_DEFAULTS.positive,
    negative: m.negative ?? PROMPT_DEFAULTS.negative,
  };
}

// 모델을 바꿀 때 프롬프트 앞부분의 권장 태그를 새 모델 것으로 바꾼다.
// 칸이 이전 모델의 권장 프롬프트로 시작할 때만 그 부분을 갈아 끼우고(뒤에 붙인 내용은 그대로), 사용자가 앞부분을 고쳤으면 건드리지 않는다.
export function swapPromptDefaults(prevKey, key) {
  const a = promptDefaultsFor(prevKey),
    b = promptDefaultsFor(key);
  for (const [id, k] of [["prompt", "positive"], ["negative", "negative"]]) {
    const el = $(id),
      from = a[k],
      to = b[k];
    if (from === undefined || to === undefined || from === to) continue;
    if (el.value.startsWith(from)) el.value = to + el.value.slice(from.length);
  }
}

// 다른 모듈이 modelSel.value를 읽기 전에 호출해야 한다 (main.js 맨 앞).
export function renderSiteDefaults() {
  // 모델 이름을 화면 언어의 문자열로 바꿔 둔다 — 다른 모듈은 MODELS[key].label을 그대로 쓴다
  for (const m of Object.values(MODELS)) m.label = localText(m.label);
  MODELS.custom.label = $t("site.customModel");

  // 드롭다운: MODELS 순서대로, HTML에 남아 있는 '사용자 설정'(custom) 옵션 앞에 삽입
  const sel = $("modelSel");
  const customOpt = sel.querySelector('option[value="custom"]');
  for (const [key, m] of Object.entries(MODELS)) {
    if (key === "custom") continue;
    const opt = new Option(m.label, key, key === SELECTED_MODEL, key === SELECTED_MODEL);
    sel.insertBefore(opt, customOpt);
  }
  if (SELECTED_MODEL in MODELS) sel.value = SELECTED_MODEL;

  // 프롬프트 기본값 = 처음 고른 모델의 권장 프롬프트 (textContent = 초기값; 사용자가 고친 value와 별개인 defaultValue)
  const pd = promptDefaultsFor(sel.value);
  if (pd.positive !== undefined) $("prompt").textContent = pd.positive;
  if (pd.negative !== undefined) $("negative").textContent = pd.negative;

  // 파인튜닝 모델 출처 링크 (출처가 하나도 없는 배포면 제목째 숨김)
  $("modelSourcesBlock").hidden = !MODEL_SOURCES.length;
  $("modelSourcesTitle").textContent = localText(MODEL_SOURCES_TITLE);
  const box = $("modelSources");
  for (const { label, url } of MODEL_SOURCES) {
    const a = document.createElement("a");
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = localText(label);
    box.appendChild(a);
  }

  // 변환 페이지 링크 ('사용자 설정' 안내문). 별도 서브도메인이면 배포 목록의 convert_url, 없으면 HTML 기본값(convert/)
  // 다른 서브도메인은 고른 언어를 모르므로 주소에 붙인다 (locale.js가 읽는다)
  if (CONVERT_URL) {
    const u = new URL(CONVERT_URL, location.href);
    if (u.origin !== location.origin) u.searchParams.set("lang", locale);
    $("convertLink").href = u;
  }

  // 태그 도우미 배지 (긍정 프롬프트 라벨 옆). 배포 목록에 tag_helper_url이 있을 때만 보인다
  if (TAG_HELPER_URL) {
    $("tagHelper").href = TAG_HELPER_URL;
    $("tagHelper").hidden = false;
  }
}

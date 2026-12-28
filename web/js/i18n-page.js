// HTML에 적힌 문구를 화면 언어로 바꾸고, 언어 버튼([data-lang-toggle])을 잇는다.
// HTML에는 한국어가 그대로 있고(한국어면 여기서 아무것도 바꾸지 않는다), 다른 언어의 글은 locales/<언어>.<페이지>.js에 있다.
// 페이지 이름은 <html data-i18n-page="…">.
//   data-i18n="키"        그 요소의 글. 안에 다른 요소(입력 칸 등)가 있으면 바로 아래의 글 부분만 바꾼다
//   data-i18n-html="키"   글 사이에 링크·굵은 글씨 등이 섞인 문단 — 마크업까지 통째로 바꾼다
//   data-i18n-title · -aria-label · -placeholder · -alt … ="키"   그 속성(ATTRS)
// 페이지의 다른 스크립트보다 먼저 끝나야 한다(통째로 바꾸는 문단 안의 요소를 그 스크립트가 잡는다) — 진입점이 이 모듈을 import한다.
import { $t, locale } from "./i18n.js";

const ATTRS = ["title", "aria-label", "placeholder", "alt", "data-empty", "data-blocked"]; // 뒤의 둘은 app.css가 content로 그린다
const root = document.documentElement;

function apply(table) {
  const each = (attr, set) => {
    for (const el of document.querySelectorAll(`[${attr}]`)) {
      const text = table[el.getAttribute(attr)];
      if (text === undefined) console.error(`i18n: 없는 키 ${el.getAttribute(attr)}`);
      else set(el, text);
    }
  };
  each("data-i18n-html", (el, text) => (el.innerHTML = text));
  each("data-i18n", (el, text) => {
    if (!el.childElementCount) return void (el.textContent = text);
    const node = [...el.childNodes].find((n) => n.nodeType === Node.TEXT_NODE && n.data.trim());
    // 앞뒤 공백은 옆 요소와의 간격이라 남긴다
    if (node) node.data = node.data.replace(/^(\s*)[\s\S]*?(\s*)$/, (_, a, b) => a + text + b);
  });
  for (const a of ATTRS) each(`data-i18n-${a}`, (el, text) => el.setAttribute(a, text));
}

if (locale !== "ko") {
  try {
    apply((await import(`./locales/${locale}.${root.dataset.i18nPage}.js`)).default);
  } catch (e) {
    console.error("i18n: 페이지 문구를 불러오지 못함", e); // 한국어로 보인다
  }
}

// 테마 버튼의 문구는 theme.js가 이 속성을 읽어 맞춘다(누른 뒤). 지금 문구는 여기서 맞춘다
for (const el of document.querySelectorAll("[data-theme-toggle]")) {
  el.dataset.labelToLight = $t("theme.toLight");
  el.dataset.labelToDark = $t("theme.toDark");
  const label = window.colorTheme?.get() === "light" ? el.dataset.labelToDark : el.dataset.labelToLight;
  el.setAttribute("aria-label", label);
  el.title = label;
}

for (const el of document.querySelectorAll("[data-lang-toggle]")) {
  const next = locale === "ko" ? "en" : "ko";
  el.lang = next; // 버튼 문구는 바뀔 언어로 적는다 — 지금 언어를 못 읽는 사람이 누르는 버튼이다
  el.textContent = { ko: "한국어", en: "EN" }[next];
  el.title = { ko: "한국어로 보기 (페이지를 새로 엽니다)", en: "View in English (reloads the page)" }[next];
  el.setAttribute("aria-label", el.title);
  el.addEventListener("click", () => {
    // 새로 열면 큐가 사라진다 (nx-busy: page-ui.js가 생성 중에 붙인다)
    if (document.body.classList.contains("nx-busy") && !confirm($t("lang.busy"))) return;
    window.siteLocale.set(next);
  });
}
root.removeAttribute("data-i18n-wait");

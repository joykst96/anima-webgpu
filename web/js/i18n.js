// 스크립트가 만드는 문구(로그·상태·오류·버튼)를 언어별 표에서 꺼낸다. 표는 locales/ko.js · locales/en.js.
//   $t("loader.ready", { label })  →  "{label} 준비됨"의 {label}을 채운 글
// - 화면 언어는 js/locale.js가 <html lang>에 적어 둔 값, 워커는 주소의 ?lang(workerUrl), Node 도구는 한국어.
// - 그 언어에 없는 키는 한국어로 보인다. 키·자리표가 맞는지는 `node tools/i18n-check.mjs`가 본다.
// - 단수·복수가 갈리는 언어는 값을 { by: "n", one: "{n} image", other: "{n} images" }로 적는다.
// 표 둘을 늘 함께 불러온다: 필요한 것만 동적으로 받으려면 최상위 await가 있어야 하는데, 워커에서는 그 사이에 온 메시지를 놓친다.
import en from "./locales/en.js";
import ko from "./locales/ko.js";

const TABLES = { ko, en };
const asked = typeof document !== "undefined" ? document.documentElement.lang : new URLSearchParams(globalThis.location?.search ?? "").get("lang");
export const locale = Object.hasOwn(TABLES, asked) ? asked : "ko";
const plural = new Intl.PluralRules(locale);

export function fill(message, params) {
  let m = message;
  if (typeof m === "object") m = m[plural.select(Number(params?.[m.by]))] ?? m.other;
  return params ? m.replace(/\{(\w+)\}/g, (whole, name) => (Object.hasOwn(params, name) ? params[name] : whole)) : m;
}

export function $t(key, params) {
  const m = TABLES[locale][key] ?? ko[key];
  if (m === undefined) {
    console.error(`i18n: 없는 키 ${key}`);
    return key;
  }
  return fill(m, params);
}

// 배포 구성(config.js)의 글: 문자열이면 그대로, { ko, en }이면 지금 언어 것
export const localText = (v) => (v && typeof v === "object" ? (v[locale] ?? v.ko ?? Object.values(v)[0]) : v);

// 워커 주소에 화면 언어를 붙인다 (워커에는 <html lang>이 없다)
export function workerUrl(name) {
  const u = new URL(`../workers/${name}`, import.meta.url);
  u.searchParams.set("lang", locale);
  return u;
}

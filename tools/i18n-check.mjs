// 화면 문구 검사 (의존성 없음): node tools/i18n-check.mjs
//   - ko.js와 다른 언어 표의 키 · {자리표} · 앞뒤 공백이 같은가
//   - 코드가 부르는 $t("키")가 표에 있고, 표의 키가 쓰이는가 · 넘기는 값의 이름이 자리표와 맞는가
//   - HTML의 data-i18n* 키와 locales/<언어>.<페이지>.js가 맞는가
//   - 키로 옮기지 않은 한국어가 코드 · HTML에 남아 있는가 · CSS content에 글이 있는가 (주석은 뺀다)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../web");
const HANGUL = /[\uAC00-\uD7A3]/;
const LANGS = ["en"]; // 한국어 말고 지원하는 언어
const PAGES = { page: "index.html", convert: "convert/index.html", guide: "webnn-guide/index.html" };
const ATTRS = ["title", "aria-label", "placeholder", "alt", "data-empty", "data-blocked"]; // js/i18n-page.js와 같게
const NOT_UI = new Set(['"키워드:"', "'키워드:'"]); // 화면 문구가 아니라 데이터의 표지
const read = (f) => fs.readFileSync(path.join(WEB, f), "utf8");
const table = async (name) => (await import(pathToFileURL(path.join(WEB, "js/locales", name)).href)).default;
const forms = (m) => (typeof m === "object" ? Object.entries(m).filter(([k]) => k !== "by").map(([, v]) => v) : [m]);
const slots = (s) => [...s.matchAll(/\{(\w+)\}/g)].map((x) => x[1]);
const sameSet = (a, b) => a.size === b.size && [...a].every((x) => b.has(x));
const bad = [];

// 코드를 문자열 · 템플릿 · 주석 · 나머지로 훑는다. 템플릿의 ${} 안은 다시 코드로 본다.
function scan(src, file) {
  const strings = []; // { text, at }
  let i = 0;
  const code = (end) => {
    let prev = ""; // 직전 뜻 있는 글자 — /가 나눗셈인지 정규식인지 가린다
    for (let depth = 0; i < src.length; ) {
      const c = src[i], two = src.slice(i, i + 2);
      if (two === "//") i = (src.indexOf("\n", i) + 1 || src.length + 1) - 1;
      else if (two === "/*") i = src.indexOf("*/", i) + 2;
      else if (c === '"' || c === "'") {
        const at = i++;
        while (src[i] !== c) i += src[i] === "\\" ? 2 : 1;
        strings.push({ text: src.slice(at, ++i), at });
        prev = c;
      } else if (c === "`") {
        const at = i++;
        let text = "";
        while (src[i] !== "`") {
          if (src[i] === "\\") (text += src.slice(i, i + 2)), (i += 2);
          else if (src.startsWith("${", i)) (i += 2), code("}"), i++;
          else text += src[i++];
        }
        i++;
        strings.push({ text, at });
        prev = c;
      } else if (c === "/" && (/[(,=:[!&|?{};+\-*%~^<>]/.test(prev) || !prev || /\b(return|typeof|case)\s*$/.test(src.slice(Math.max(0, i - 10), i)))) {
        const at = i++;
        for (let cls = false; src[i] !== "/" || cls; i++) {
          if (src[i] === "\\") i++;
          else if (src[i] === "[") cls = true;
          else if (src[i] === "]") cls = false;
          else if (src[i] === "\n") throw new Error(`${file}: 정규식을 읽지 못함 (${src.slice(at, at + 40)})`);
        }
        strings.push({ text: src.slice(at, ++i), at });
        prev = "/";
      } else {
        if (end && c === end && !depth) return;
        if (c === "{") depth++;
        else if (c === "}") depth--;
        if (/\S/.test(c)) prev = c;
        i++;
      }
    }
  };
  code(null);
  return strings;
}
const lineOf = (src, at) => src.slice(0, at).split("\n").length;

// ── 표끼리 ──
const ko = await table("ko.js");
for (const lang of LANGS) {
  const t = await table(`${lang}.js`);
  for (const k of Object.keys(ko)) if (!(k in t)) bad.push(`${lang}.js: 없는 키 ${k}`);
  for (const [k, m] of Object.entries(t)) {
    if (!(k in ko)) { bad.push(`${lang}.js: ko.js에 없는 키 ${k}`); continue; }
    for (const s of forms(m)) {
      if (!sameSet(new Set(slots(ko[k])), new Set(slots(s)))) bad.push(`${lang}.js: 자리표가 다름 ${k}`);
      if ((/^\s/.test(ko[k]) && !/^\s/.test(s)) || (/\s$/.test(ko[k]) && !/\s$/.test(s))) bad.push(`${lang}.js: 앞뒤 공백이 없음 ${k}`);
      if (HANGUL.test(s)) bad.push(`${lang}.js: 한국어가 남음 ${k}`);
    }
    if (typeof m === "object" && !(m.by && slots(ko[k]).includes(m.by) && m.other)) bad.push(`${lang}.js: 복수형의 by · other가 틀림 ${k}`);
  }
}

// ── 코드 ──
const used = new Set();
const sources = ["js", "workers", "convert"].flatMap((d) => fs.readdirSync(path.join(WEB, d)).filter((f) => f.endsWith(".js")).map((f) => `${d}/${f}`));
const NO_TEXT_CHECK = new Set(["js/config.js", "js/theme.js", "js/locale.js", "js/i18n-page.js", "js/i18n.js"]); // 배포 구성 · 언어를 정하기 전에 도는 것 · 개발자용 오류
const inline = Object.values(PAGES).map((f) => [f, [...read(f).matchAll(/<script(?![^>]*src=)[^>]*>([\s\S]*?)<\/script>/g)].map((m) => m[1]).join("\n")]);
for (const [f, src] of [...sources.map((f) => [f, read(f)]), ...inline]) {
  if (f !== "js/i18n.js")
    for (const m of src.matchAll(/\$t\(\s*(?:"([^"]+)"|([^)]{0,40}))/g)) {
      if (!m[1]) { bad.push(`${f}:${lineOf(src, m.index)} 키를 글자 그대로 적지 않음: ${m[0]}`); continue; }
      used.add(m[1]);
      if (!(m[1] in ko)) { bad.push(`${f}:${lineOf(src, m.index)} 없는 키 ${m[1]}`); continue; }
      const rest = src.slice(m.index + m[0].length); // 자리표가 있으면 값을, 없으면 닫는 괄호를
      if (slots(ko[m[1]]).length && !/^\s*,\s*\{/.test(rest)) bad.push(`${f}:${lineOf(src, m.index)} 값을 넘기지 않음 ${m[1]}`);
      for (const s of new Set(slots(ko[m[1]]))) if (!new RegExp(`\\b${s}\\b`).test(rest.slice(0, 1500))) bad.push(`${f}:${lineOf(src, m.index)} 값 ${s}이(가) 없음 ${m[1]}`);
    }
  if (!NO_TEXT_CHECK.has(f)) for (const s of scan(src, f)) if (HANGUL.test(s.text) && !NOT_UI.has(s.text)) bad.push(`${f}:${lineOf(src, s.at)} 키로 옮기지 않은 문구: ${s.text.slice(0, 60)}`);
}
for (const k of Object.keys(ko)) if (!used.has(k)) bad.push(`ko.js: 쓰이지 않는 키 ${k}`);

// ── CSS: content의 글은 언어를 따르지 못한다 — attr()로 HTML · 스크립트의 속성을 그린다 ──
for (const f of ["css/app.css", ...Object.values(PAGES)]) {
  const src = read(f).replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, " "));
  for (const m of src.matchAll(/\bcontent:\s*("[^"]*"|'[^']*')/g)) if (HANGUL.test(m[1])) bad.push(`${f}:${lineOf(src, m.index)} CSS content의 문구: ${m[1]}`);
}

// ── HTML ──
const VOID = new Set("area base br col embed hr img input link meta source track wbr path circle rect line polyline polygon".split(" "));
for (const [page, f] of Object.entries(PAGES)) {
  const src = read(f);
  const keys = new Set([...src.matchAll(/\sdata-i18n(?:-[a-z-]+)?="([^"]+)"/g)].map((m) => m[1]).filter((k) => k !== page));
  for (const lang of LANGS) {
    const t = await table(`${lang}.${page}.js`);
    for (const k of keys) if (!(k in t)) bad.push(`${lang}.${page}.js: 없는 키 ${k}`);
    for (const [k, v] of Object.entries(t)) {
      if (!keys.has(k)) bad.push(`${lang}.${page}.js: 쓰이지 않는 키 ${k}`);
      if (HANGUL.test(v)) bad.push(`${lang}.${page}.js: 한국어가 남음 ${k}`);
    }
  }
  // 표시 없는 한국어: 글이 든 요소(또는 통째로 바꾸는 조상)에 data-i18n*가 있어야 한다
  const clean = src.replace(/<!--[\s\S]*?-->|<(script|style)\b[\s\S]*?<\/\1>/g, (m) => m.replace(/[^\n]/g, " "));
  const stack = [];
  for (const m of clean.matchAll(/<(\/?)([a-zA-Z][\w-]*)((?:"[^"]*"|'[^']*'|[^>"'])*)>|([^<]+)/g)) {
    const [, close, tag, attrs, text] = m;
    if (text !== undefined) {
      if (HANGUL.test(text) && !stack.at(-1)?.own && !stack.some((e) => e.whole)) bad.push(`${f}:${lineOf(clean, m.index)} data-i18n이 없는 글: ${text.trim().slice(0, 50)}`);
    } else if (close) {
      while (stack.length && stack.pop().tag !== tag);
    } else {
      const whole = /\sdata-i18n-html=/.test(attrs);
      if (!whole && !stack.some((e) => e.whole))
        for (const a of ATTRS) if (HANGUL.test(new RegExp(`\\s${a}="([^"]*)"`).exec(attrs)?.[1] ?? "") && !attrs.includes(`data-i18n-${a}=`)) bad.push(`${f}:${lineOf(clean, m.index)} data-i18n-${a}가 없는 속성`);
      if (!VOID.has(tag) && !/\/\s*$/.test(attrs)) stack.push({ tag, whole, own: /\sdata-i18n=/.test(attrs) });
    }
  }
}

for (const b of bad) console.log("✗", b);
console.log(bad.length ? `문제 ${bad.length}개` : `문제 없음 — 스크립트 문구 ${Object.keys(ko).length}개`);
process.exit(bad.length ? 1 : 0);

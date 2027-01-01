// 태그 자동완성 (Danbooru + 한글 alias · 영어 설명, 전부 로컬)
import { $t, locale, workerUrl } from "./i18n.js";
import { $, log } from "./dom.js";
import { LIST_MESSAGES, extractId, fetchMeta, getUser, searchList, userList } from "./wildcard.js";
import { handleWeightKey } from "./prompt-weight.js";
import { escapeText, isComment, openRefBefore, tokenize } from "./vendor/wakaaka-text.js";

// ═════════ 태그 자동완성 (Danbooru + 한글 alias · 영어 설명, 전부 로컬) ═════════
// 데이터: 화면 언어에 맞는 파일 하나만 받는다. 둘 다 18.6만 행, mengod-hf/danbooru-tags-kr 2026-12-25판.
//   한국어 out/danbooru_tags_kr_<판 날짜>.csv — tools/convert-tags-kr.py로 변환
//   영어   out/danbooru_tags_en_<판 날짜>.csv — 설명을 영어로 번역한 CSV를 tools/convert-tags-en.py로 변환. 한글로는 찾을 수 없다
// 프롬프트는 서버로 안 나감 — 검색은 전부 브라우저 메모리에서 수행(이 페이지의 프롬프트 미전송 원칙 유지).
// 파싱/인덱스 빌드는 Worker에서 1회 → IndexedDB 직렬화 → 재방문 시 즉시 로드.
//   CSV 컬럼: [0]tag [1]카테고리 번호(무시) [2]post_count [3]"[분류] 설명… 키워드: 한글alias, …" (영어 파일은 "[분류] 설명")
//   영어: prefix 매칭. 한글: 2글자↑ bigram 역인덱스 → desc substring. pc 내림차순.
// CSV 내용을 바꿀 때는 새 이름으로 올린다 — 서버가 CSV에 캐시 지정을 하지 않아 브라우저·Cloudflare가 옛 파일을 들고 있을 수 있고,
// 그 사이 AC_DB_VER를 올린 페이지가 옛 데이터를 새 버전 캐시에 넣으면 계속 남는다. 그래서 이름에 판 날짜를 붙인다.
const AC_CSV_URL = { ko: "out/danbooru_tags_kr_20261225.csv", en: "out/danbooru_tags_en_20261225.csv" }[locale];
const AC_DB_NAME = "anima-tagac";
const AC_DB_VER = 6; // 스키마·CSV 변경 시 올려서 캐시 무효화 (v3: type2 제거, tagNorm 추가, 신규 CSV / v4: mengod-hf/danbooru-tags-kr로 교체 / v5: 워커가 CSV 따옴표를 풂, CSV는 그대로 / v6: 2026-12-25판)
const AC_STORE = "index";
// 언어마다 따로 저장한다. 한국어는 언어를 나누기 전부터 쓰던 이름 그대로라 이미 만든 캐시를 계속 쓴다(그래서 AC_DB_VER도 그대로 6)
const AC_DB_KEY = { ko: "data", en: "data-en" }[locale];

// ── Worker: CSV 파싱 + 인덱스 빌드 (메인 비차단) ──
// 워커 소스: web/workers/tag-worker.js

// ── IndexedDB: 빌드 결과 저장/로드 (재방문 시 파싱 스킵) ──
function acIdbOpen() {
  return new Promise((resolve, reject) => {
    const rq = indexedDB.open(AC_DB_NAME, AC_DB_VER);
    rq.onupgradeneeded = () => {
      const db = rq.result;
      // 버전 업 = 스키마 변경. 기존 store가 있으면 비우고 새로 만든다(옛 데이터 무효화).
      if (db.objectStoreNames.contains(AC_STORE))
        db.deleteObjectStore(AC_STORE);
      db.createObjectStore(AC_STORE);
    };
    rq.onsuccess = () => resolve(rq.result);
    rq.onerror = () => reject(rq.error);
  });
}
async function acIdbGet(key) {
  try {
    const db = await acIdbOpen();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(AC_STORE, "readonly");
      const rq = tx.objectStore(AC_STORE).get(key);
      rq.onsuccess = () => resolve(rq.result || null);
      rq.onerror = () => reject(rq.error);
    });
  } catch {
    return null;
  }
}
async function acIdbSet(key, val) {
  try {
    const db = await acIdbOpen();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(AC_STORE, "readwrite");
      tx.objectStore(AC_STORE).put(val, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (e) {
    console.warn($t("autocomplete.cacheSaveFailed"), e);
  }
}

// ── 자동완성 데이터 상태 ──
const ac = {
  ready: false,
  loading: false,
  tags: null, // [{tag, pc, desc, alias}]  (pc 내림차순)
  bigram: null, // Map("가슴" -> [rowIdx...])
};

async function acEnsureLoaded() {
  if (ac.ready || ac.loading) return;
  ac.loading = true;
  try {
    // 1) IndexedDB 캐시 우선
    const cached = await acIdbGet(AC_DB_KEY);
    if (cached && cached.tags && cached.bigramKeys) {
      ac.tags = cached.tags;
      ac.bigram = new Map();
      for (let i = 0; i < cached.bigramKeys.length; i++)
        ac.bigram.set(cached.bigramKeys[i], cached.bigramVals[i]);
      ac.ready = true;
      ac.loading = false;
      log($t("autocomplete.readyCached", { n: ac.tags.length }), "ok");
      return;
    }
    // 2) Worker로 CSV 파싱 + 인덱스 빌드
    log($t("autocomplete.building"), "dim");
    const wk = new Worker(workerUrl("tag-worker.js"), {
      type: "module",
    });
    const result = await new Promise((resolve, reject) => {
      wk.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === "done") resolve(m);
        else if (m.type === "error") reject(new Error(m.message));
      };
      wk.onerror = (e) => reject(new Error(e.message || $t("autocomplete.workerError")));
      // Worker는 blob: URL에서 실행돼 상대경로 base가 없으므로 절대 URL로 변환해 전달
      wk.postMessage({ url: new URL(AC_CSV_URL, location.href).href });
    });
    wk.terminate();
    ac.tags = result.tags;
    ac.bigram = new Map();
    for (let i = 0; i < result.bigramKeys.length; i++)
      ac.bigram.set(result.bigramKeys[i], result.bigramVals[i]);
    ac.ready = true;
    log($t("autocomplete.ready", { n: ac.tags.length }), "ok");
    // 3) IndexedDB에 직렬화 저장 (다음 방문 즉시)
    acIdbSet(AC_DB_KEY, {
      tags: result.tags,
      bigramKeys: result.bigramKeys,
      bigramVals: result.bigramVals,
    });
  } catch (e) {
    log($t("autocomplete.loadFailed", { error: e.message }), "err");
  } finally {
    ac.loading = false;
  }
}

// ── 검색 ──
const AC_LIMIT = 50; // 후보 최대(드롭다운은 스크롤). 너무 많으면 렌더 부담.
const HANGUL_RE = /[\uac00-\ud7a3]/; // 완성형 한글 음절
function acSearch(qRaw) {
  if (!ac.ready) return [];
  const q = qRaw.trim();
  if (!q) return [];
  const out = [];
  const isHangul = HANGUL_RE.test(q);
  if (isHangul) {
    if (q.length < 2) return []; // 한글 1글자 스킵(노이즈+느림)
    // 인덱스는 공백이 낀 bigram을 만들지 않으므로("긴 머리"의 "긴 ") 공백 없는 첫 bigram을 키로 쓴다.
    // q가 포함된 desc는 q의 모든 bigram을 포함하므로 어느 bigram으로 좁혀도 결과(순서 포함)는 같다.
    let key = null;
    for (let p = 0; p + 1 < q.length; p++)
      if (q[p] !== " " && q[p + 1] !== " ") { key = q.slice(p, p + 2); break; }
    if (!key) return [];
    const cand = ac.bigram.get(key);
    if (!cand) return [];
    for (let i = 0; i < cand.length; i++) {
      const r = ac.tags[cand[i]];
      if (r.desc.includes(q)) {
        out.push(r);
        if (out.length >= AC_LIMIT) break;
      }
    }
  } else {
    // 영어 prefix. 데이터 태그는 언더스코어(long_hair), 사용자는 _ 또는 공백
    // 둘 중 무엇으로 쳐도 매칭되게 양쪽 공백 정규화한 tagNorm으로 비교.
    const ql = q.toLowerCase().replace(/_/g, " ");
    for (let i = 0; i < ac.tags.length; i++) {
      if (ac.tags[i].tagNorm.startsWith(ql)) {
        out.push(ac.tags[i]);
        if (out.length >= AC_LIMIT) break;
      }
    }
  }
  return out;
}

// post_count 약식 표기: 6577634 → 6.6M, 1739697 → 1.7M, 12345 → 12.3k
function acFmtCount(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(n);
}
function acEscape(s) {
  return s.replace(
    /[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c],
  );
}
// 매칭 부분 강조(<mark>). q는 이미 검증된 검색어.
function acHighlight(text, q) {
  const esc = acEscape(text);
  if (!q) return esc;
  const idx = text.toLowerCase().indexOf(q.toLowerCase());
  if (idx < 0) return esc;
  // 원문 인덱스 기준으로 자르되 출력은 이스케이프
  return (
    acEscape(text.slice(0, idx)) +
    "<mark>" +
    acEscape(text.slice(idx, idx + q.length)) +
    "</mark>" +
    acEscape(text.slice(idx + q.length))
  );
}

// ── 토큰 추출: 콤마 구분 + 가중치 (tag:1.2) 안의 태그부만 ──
// 커서 위치 기준 현재 토큰의 [시작, 끝, 검색어] 반환.
function acCurrentToken(text, caret) {
  // 콤마로 토큰 경계. 커서가 속한 구간을 찾음.
  let start = text.lastIndexOf(",", caret - 1) + 1;
  let end = text.indexOf(",", caret);
  if (end < 0) end = text.length;
  // 와일드카드 문법도 경계다: {a|b}의 { | }와 보기 가중치, ${참조}. 문법이 없으면 콤마만 본다.
  let inChoice = false,
    blocked = false; // 커서가 참조나 보기 가중치 안
  if (/[{}]/.test(text)) {
    let depth = 0;
    const masked = text.replace(/^#.*$/gm, (m) => " ".repeat(m.length)); // 주석 줄은 문법으로 읽지 않는다
    for (const t of tokenize(masked)) {
      if (t.type === "foreign" || t.type === "escape" || t.type === "comment") continue;
      if (t.to <= caret) {
        start = Math.max(start, t.to);
        if (t.type === "brace") depth = text[t.from] === "{" ? depth + 1 : Math.max(0, depth - 1);
      } else if (t.from >= caret) end = Math.min(end, t.from);
      else blocked = true;
    }
    inChoice = depth > 0;
  }
  let seg = text.slice(start, end);
  // 가중치/괄호 문법 제거하여 검색어만: 앞쪽 '(' 들, 뒤쪽 ':1.2)' 들
  // 토큰 내부에서 실제 단어 부분의 오프셋을 추적.
  let inner = seg;
  let lead = 0;
  // 선행 공백/여는 괄호 제거
  const mLead = inner.match(/^[\s(]*/);
  if (mLead) {
    lead = mLead[0].length;
    inner = inner.slice(lead);
  }
  // 후행 ':숫자' 가중치, 닫는 괄호, 공백 제거
  const mTail = inner.match(/(:[+-]?\d*\.?\d*)?[\s)]*$/);
  let tail = 0;
  if (mTail && mTail[0]) {
    tail = mTail[0].length;
    inner = inner.slice(0, inner.length - tail);
  }
  const wordStart = start + lead;
  const wordEnd = wordStart + inner.length;
  return {
    tokenStart: start,
    tokenEnd: end,
    wordStart,
    wordEnd,
    query: blocked ? "" : inner,
    inChoice,
  };
}

// ── 드롭다운 UI (긍정/부정 각각 인스턴스) ──
function makeAutocomplete(taId, popId) {
  const ta = $(taId);
  const pop = $(popId);
  let items = []; // 현재 후보 [{tag,pc,desc,alias}]
  let active = -1; // 키보드 선택 인덱스
  let token = null; // 현재 토큰 위치
  let debounce = 0;
  let seq = 0; // 와일드카드 목록은 받아 오느라 늦을 수 있다 — 그 사이 닫혔거나 더 쳤으면 버린다

  function close() {
    seq++;
    pop.innerHTML = "";
    items = [];
    active = -1;
    token = null;
  }
  function render() {
    if (!items.length) {
      pop.innerHTML = "";
      return;
    }
    const q = token ? token.query : "";
    const html = items
      .map((r, i) => {
        if (r.ref)
          return (
            `<div class="ac-item${i === active ? " active" : ""}" data-i="${i}">` +
            `<div class="ac-row1"><span class="ac-tag">${acHighlight(r.name, r.byId ? "" : q.trim())}</span></div>` +
            `<div class="ac-row2"><span class="ac-badge ac-badge-cat">${$t("autocomplete.wildcardBadge")}</span>` +
            `<span class="ac-alias">${acEscape(r.byId ? r.owner : r.description)}</span></div>` +
            `</div>`
          );
        const aliasHtml = r.alias
          ? `<span class="ac-alias">${acHighlight(r.alias, q)}</span>`
          : "";
        const catHtml = r.cat
          ? `<span class="ac-badge ac-badge-cat">${acEscape(r.cat)}</span>`
          : "";
        return (
          `<div class="ac-item${i === active ? " active" : ""}" data-i="${i}">` +
          `<div class="ac-row1">` +
          `<span class="ac-tag">${acHighlight(r.tag.replace(/_/g, " "), q)}</span>` +
          `<span class="ac-count">${acFmtCount(r.pc)}</span>` +
          `</div>` +
          `<div class="ac-row2">` +
          catHtml +
          aliasHtml +
          `</div>` +
          `</div>`
        );
      })
      .join("");
    pop.innerHTML = html;
    // 클릭 선택
    [...pop.children].forEach((el) => {
      el.onmousedown = (e) => {
        e.preventDefault(); // textarea 포커스 유지
        choose(+el.dataset.i);
      };
    });
    scrollActiveIntoView();
  }
  function scrollActiveIntoView() {
    if (active < 0) return;
    const el = pop.children[active];
    if (el) el.scrollIntoView({ block: "nearest" });
  }
  // 선택 → 영어 태그를 현재 토큰 단어부에 치환. 콤마/공백 정리.
  function choose(i) {
    const r = items[i];
    if (!r || !token) return close();
    if (r.ref) {
      const head = ta.value.slice(0, token.from) + (r.byId ? `\${w:${r.id}}` : `\${${r.name}}`);
      ta.value = head + ta.value.slice(token.to).replace(/^[^{}$|\,\n]*\}/, ""); // 닫는 괄호를 먼저 쳐 두었거나 있던 참조를 고치는 경우
      ta.setSelectionRange(head.length, head.length);
      ta.focus();
      return close();
    }
    const before = ta.value.slice(0, token.wordStart);
    const after = ta.value.slice(token.wordEnd);
    // 삽입 태그: 언더스코어→공백 (Anima/IllustriousXL 표기 규약). 와일드카드 문법으로 읽힐 글자는 이스케이프
    const atLineStart = token.wordStart === 0 || ta.value[token.wordStart - 1] === "\n";
    const tagOut = escapeText(r.tag.replace(/_/g, " "), token.inChoice, atLineStart);
    // 삽입 태그 뒤에 ", " 자동(이미 콤마가 뒤따르면 중복 안 함)
    const trimmedAfter = after.replace(/^\s*/, "");
    const needsComma = !token.inChoice && !trimmedAfter.startsWith(","); // {a|b} 안에서는 붙이지 않는다
    const insert = tagOut + (needsComma ? ", " : "");
    const newCaret = before.length + insert.length;
    ta.value = before + insert + after;
    ta.setSelectionRange(newCaret, newCaret);
    ta.focus();
    close();
  }
  // ${ 뒤: 유저의 와일드카드 목록. 붙여 넣은 ID나 주소면 그 와일드카드를 찾아 맨 위에 보인다
  async function updateRef(ref) {
    close();
    const my = seq,
      value = ta.value,
      at = { from: ref.from, to: ta.selectionStart, query: ref.query };
    const id = extractId(ref.query);
    const [list, meta] = await Promise.all([userList(getUser()), id ? fetchMeta(id).catch(() => null) : null]);
    if (my !== seq || ta.value !== value || ta.selectionStart !== at.to || document.activeElement !== ta) return;
    const found = searchList(list.items, ref.query).map((w) => ({ ...w, ref: true }));
    if (meta) found.unshift({ ...meta, ref: true, byId: true });
    if (!found.length) {
      const msg = id ? $t("autocomplete.wildcardIdNotFound") : (LIST_MESSAGES[list.state] ?? $t("autocomplete.noMatchingWildcard"));
      pop.innerHTML = `<div class="ac-status">${acEscape(msg)}</div>`;
      return;
    }
    token = at;
    items = found;
    active = 0;
    render();
  }
  function update() {
    const caret = ta.selectionStart;
    const lineStart = ta.value.lastIndexOf("\n", caret - 1) + 1;
    if (isComment(ta.value.slice(lineStart))) return close(); // 주석 줄
    const ref = openRefBefore(ta.value.slice(lineStart, caret));
    if (ref) return void updateRef({ from: lineStart + ref.from, query: ref.query });
    if (!ac.ready) {
      close();
      acEnsureLoaded();
      return;
    }
    token = acCurrentToken(ta.value, caret);
    const q = token.query;
    if (!q || q.length < 1) {
      close();
      return;
    }
    items = acSearch(q);
    active = items.length ? 0 : -1;
    render();
  }

  ta.addEventListener("input", () => {
    clearTimeout(debounce);
    debounce = setTimeout(update, 150); // 타이핑 멈춘 뒤 검색
  });
  ta.addEventListener("keydown", (e) => {
    // Ctrl+↑/↓ = 가중치. 목록의 위아래보다 먼저 보고, 이 편집으로는 목록을 띄우지 않는다
    if (handleWeightKey(ta, e)) {
      clearTimeout(debounce);
      close();
      return;
    }
    if (!items.length) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      active = (active + 1) % items.length;
      render();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      active = (active - 1 + items.length) % items.length;
      render();
    } else if (e.key === "Enter" || e.key === "Tab") {
      if (active >= 0) {
        e.preventDefault();
        choose(active);
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    }
  });
  // 포커스 잃으면 닫기 (mousedown으로 선택은 이미 처리됨)
  ta.addEventListener("blur", () => setTimeout(close, 120));
  // 커서만 이동(클릭 등)해도 토큰 갱신
  ta.addEventListener("click", () => {
    clearTimeout(debounce);
    debounce = setTimeout(update, 150);
  });
}
export function initAutocomplete() {
  makeAutocomplete("prompt", "acPopPrompt");
  makeAutocomplete("negative", "acPopNegative");
  // 첫 포커스 시 데이터 로드 시작(페이지 로드를 막지 않음 — 지연 로드)
  $("prompt").addEventListener("focus", acEnsureLoaded, { once: true });
  $("negative").addEventListener("focus", acEnsureLoaded, { once: true });
}

export { acEscape };

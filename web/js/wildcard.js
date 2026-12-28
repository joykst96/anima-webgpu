// 프롬프트 와일드카드: 와카아카(https://github.com/joykst96/wakaaka)의 인라인 문법을 이 브라우저에서 전개한다.
//   ${이름}·${w:ID} = 와카아카의 와일드카드, {a|b}·{3*a|b} = 즉석 선택지, 첫 글자가 #인 줄 = 주석, \{ \} \$ = 글자 그대로.
// 규칙은 ComfyUI 노드 Wakaaka Text와 같다(wakaaka_node/text.py) — 같은 텍스트·시드·와일드카드 버전이면 결과가 글자까지 같다.
// 프롬프트는 어디로도 보내지 않는다. 와카아카로 나가는 것은 유저 아이디(이름 → ID 목록)와 와일드카드 ID(묶음)뿐이다.
// DOM을 쓰지 않는다(화면은 wildcard-ui.js, 자동완성은 autocomplete.js, 생성 연결은 queue.js).
import { $t } from "./i18n.js";
import * as config from "./config.js"; // 이름으로 가져오면 WAKAAKA_URL이 없는 예전 배포 구성에서 페이지가 멈춘다
import { stripCommentLines } from "./vendor/wakaaka-text.js";

const API = config.WAKAAKA_URL || ""; // 비어 있으면 ${} 참조를 쓰지 않는 배포
const ID12 = /^[0-9A-Za-z]{12}$/;
const URL_ID = /\/w\/([0-9A-Za-z]{12})(?![0-9A-Za-z])/;
const USERNAME = /^[A-Za-z0-9_-]{3,32}$/;
const ITEM_ID = "t"; // 난수 경로(item:t)에 들어가므로 바꾸면 결과가 달라진다
const LIMITS = { maxDepth: 17 }; // 임시 루트 문서가 깊이를 1 더한다
const LIST_TTL = 60_000;
const TIMEOUT = 10_000;

class WildcardError extends Error {}

const SYNTAX_MESSAGES = {
  E_UNCLOSED_CHOICE: $t("wildcard.unclosedChoice"),
  E_UNMATCHED_CLOSE: $t("wildcard.unmatchedClose"),
  E_UNCLOSED_REF: $t("wildcard.unclosedRef"),
  E_REF_EMPTY: $t("wildcard.emptyRef"),
  E_REF_INVALID: $t("wildcard.invalidRefChar"),
  E_REF_RESERVED: $t("wildcard.reservedSyntax"),
  E_NESTING: $t("wildcard.tooDeeplyNested"),
  E_CHOICE_WEIGHT: $t("wildcard.badChoiceWeight"),
};
const EXPAND_MESSAGES = {
  E_BUDGET: $t("wildcard.budgetExceeded"),
  E_DEPTH: $t("wildcard.depthExceeded"),
  E_UNRESOLVED: $t("wildcard.unresolved"),
};

// 와일드카드 문법이나 주석이 있는지. 없으면 엔진을 거치지 않고 친 그대로 쓴다 — 거치면 끝 쉼표 같은 것이 정리돼
// 와일드카드를 안 쓰는 프롬프트까지 같은 시드의 그림이 달라진다.
const hasSyntax = (text) => /[{}]|^\\?#/m.test(text);

let coreLoading = null;
function loadCore() {
  coreLoading ??= import("./vendor/wakaaka-core.js").catch((e) => {
    coreLoading = null; // 다음에 다시 받는다
    throw new WildcardError($t("wildcard.engineLoadFailed", { error: e.message }));
  });
  return coreLoading;
}

// ───────── 와카아카 API (공개 읽기, 로그인·쿠키 없음) ─────────
class ApiError extends Error {
  constructor(status) {
    super(`HTTP ${status}`);
    this.status = status;
  }
}
async function getJson(path) {
  const r = await fetch(API + path, { credentials: "omit", referrerPolicy: "no-referrer", signal: AbortSignal.timeout(TIMEOUT) });
  if (!r.ok) throw new ApiError(r.status);
  return r.json();
}

// 유저의 와일드카드 목록. 60초 동안 다시 받지 않고, 받지 못하면 마지막 목록을 쓴다.
// 상태: ok · stale(마지막 목록) · no_api · no_user · bad_user · not_found · unavailable
const lists = new Map(); // 소문자 아이디 → { at, items, state }
async function userList(user) {
  if (!API) return { items: [], state: "no_api" };
  if (!user) return { items: [], state: "no_user" };
  if (!USERNAME.test(user)) return { items: [], state: "bad_user" };
  const key = user.toLowerCase();
  const old = lists.get(key);
  if (old && Date.now() - old.at < LIST_TTL) return old;
  let next;
  try {
    const b = await getJson(`/api/users/${user}/wildcards`);
    const items = b.wildcards
      .filter((w) => typeof w?.name === "string" && ID12.test(w?.id))
      .map((w) => ({ id: w.id, name: w.name, description: typeof w.description === "string" ? w.description : "" }));
    next = { at: Date.now(), items, state: "ok" };
  } catch (e) {
    if (e.status !== 404) return old?.state === "ok" ? { ...old, state: "stale" } : { items: [], state: "unavailable" };
    next = { at: Date.now(), items: [], state: "not_found" };
  }
  lists.set(key, next);
  return next;
}
const LIST_MESSAGES = {
  no_api: $t("wildcard.noApi"),
  no_user: $t("wildcard.noUser"),
  bad_user: $t("wildcard.badUser"),
  not_found: $t("wildcard.userNotFound"),
  unavailable: $t("wildcard.listUnavailable"),
};

// 목록에서 찾기: 대소문자 무시 부분 일치. 완전 일치 → 접두 → 그 밖, 같은 단계는 이름 순 (노드와 같다)
function searchList(items, query, limit = 30) {
  const q = query.trim().toLowerCase();
  const rank = (n) => (n === q ? 0 : n.startsWith(q) ? 1 : 2);
  return items
    .map((w) => ({ w, n: w.name.toLowerCase() }))
    .filter((x) => x.n.includes(q))
    .sort((a, b) => rank(a.n) - rank(b.n) || a.n.localeCompare(b.n))
    .slice(0, limit)
    .map((x) => x.w);
}

// 붙여 넣은 ID나 웹 주소(…/w/<ID>) → ID
function extractId(s) {
  s = s.trim();
  return ID12.test(s) ? s : (URL_ID.exec(s)?.[1] ?? null);
}
// ID의 이름·소유자. 없는 ID면 null
async function fetchMeta(id) {
  if (!API) return null;
  try {
    const m = await getJson(`/api/w/${id}/meta`);
    return { id, name: String(m.name), owner: String(m.owner) };
  } catch (e) {
    if (e.status === 404) return null;
    throw e;
  }
}

// 최신 묶음. 서버에 닿지 않으면 이 페이지에서 마지막으로 받은 것을 쓴다.
const bundles = new Map(); // ID → 묶음
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
async function fetchBundle(id, notes) {
  let b;
  try {
    b = await getJson(`/api/w/${id}/bundle`);
  } catch (e) {
    if (e.status === 404) throw new WildcardError($t("wildcard.notFound", { id }));
    if (!bundles.has(id)) throw new WildcardError($t("wildcard.fetchFailed", { id, error: e.message }));
    notes.add($t("wildcard.usedStale"));
    return bundles.get(id);
  }
  if (!isObj(b) || !isObj(b.lock) || !isObj(b.docs)) throw new WildcardError($t("wildcard.badResponse", { id }));
  if (b.format !== 1) throw new WildcardError($t("wildcard.formatChanged"));
  bundles.set(id, b);
  return b;
}
function mergeBundles(list) {
  const lock = Object.create(null),
    docs = Object.create(null);
  for (const b of list) {
    for (const [k, v] of Object.entries(b.lock)) {
      if (k in lock && lock[k] !== v) return { clash: k };
      lock[k] = v;
    }
    for (const [k, v] of Object.entries(b.docs)) docs[k] = v;
  }
  return { lock, docs };
}

// ───────── 전개 ─────────
function collectRefs(nodes, out = []) {
  for (const n of nodes) {
    if (n.type === "ref") out.push(n);
    else if (n.type === "choice") for (const alt of n.alts) collectRefs(alt, out);
  }
  return out;
}

// 결과 다듬기 (노드의 tidy): 줄마다 앞뒤 공백을 지우고, 이어진 공백은 한 칸, 쉼표 앞은 붙이고 뒤는 한 칸
function tidy(s) {
  return s
    .split("\n")
    .map((line) =>
      line
        .replace(/^[ \t]+/, "")
        .replace(/[ \t\r]+$/, "")
        .replace(/[ \t]+/g, " ")
        .replace(/ ,/g, ",")
        .replace(/,(?![ ,]|$)/g, ", "),
    )
    .join("\n");
}

// 텍스트들을 전개할 준비를 한다(이름 → ID, 묶음 받기). 돌려준 함수는 동기라 배치의 장마다 시드만 바꿔 부르면 된다.
//   expand(seed) → 텍스트마다의 결과 배열. 문법이 없는 텍스트는 그대로.
// notes: 로그로 알릴 것을 담는 Set
async function prepareWildcards(texts, user, notes = new Set()) {
  if (!texts.some(hasSyntax)) return () => texts;
  const { parse, expand } = await loadCore();

  const plans = texts.map((text) => {
    if (!hasSyntax(text)) return { text };
    const src = stripCommentLines(text);
    const p = parse(src, "edit");
    if (!p.ok) {
      const near = src.slice(p.error.start, p.error.start + 20).split("\n")[0];
      throw new WildcardError(
        $t("wildcard.syntaxError", { x: SYNTAX_MESSAGES[p.error.code] ?? p.error.code, near }),
      );
    }
    return { src, refs: collectRefs(p.nodes), expands: p.nodes.some((n) => n.type !== "text") };
  });

  const refs = plans.flatMap((p) => p.refs ?? []);
  if (refs.length && !API) throw new WildcardError($t("wildcard.cannotUseRefs", { no_api: LIST_MESSAGES.no_api }));
  const names = [...new Set(refs.filter((r) => r.kind === "name").map((r) => r.name))];
  const idOf = new Map();
  if (names.length) {
    const { items, state } = await userList(user);
    const byName = new Map(items.map((w) => [w.name.toLowerCase(), w.id]));
    const missing = names.filter((n) => !byName.has(n.toLowerCase()));
    if (missing.length)
      throw new WildcardError(
        $t("wildcard.namesNotFound", { v: missing.map((n) => `\${${n}}`).join(", "), x: LIST_MESSAGES[state] ?? $t("wildcard.notInUserList", { user }) }),
      );
    for (const n of names) idOf.set(n, byName.get(n.toLowerCase()));
    if (state === "stale") notes.add($t("wildcard.usedStaleNames"));
  }
  const refId = (r) => (r.kind === "w" ? r.id : idOf.get(r.name));

  // 텍스트끼리·와일드카드끼리 하위 버전이 엇갈리면(받는 사이에 누가 저장함) 한 번 다시 받는다
  const ids = [...new Set(refs.map(refId))];
  const fetchAll = async () => mergeBundles(await Promise.all(ids.map((id) => fetchBundle(id, notes))));
  let merged = await fetchAll();
  if (merged.clash) merged = await fetchAll();
  if (merged.clash) throw new WildcardError($t("wildcard.changedWhileFetching"));

  for (const p of plans) {
    if (p.src === undefined) continue;
    let out = "",
      at = 0;
    for (const r of p.refs) {
      out += p.src.slice(at, r.start) + "${w:" + refId(r) + "}";
      at = r.end;
    }
    const docs = Object.assign(Object.create(null), merged.docs);
    docs.root = { schema: 1, items: [{ id: ITEM_ID, text: out + p.src.slice(at) }] }; // 루트의 키는 결과에 들어가지 않는다
    p.bundle = { format: 1, root: "root", lock: merged.lock, docs: { ...docs } };
  }
  return (seed) =>
    plans.map((p) => {
      if (p.src === undefined) return p.text;
      const r = expand(p.bundle, String(BigInt(Math.trunc(seed))), { limits: LIMITS });
      if (!r.ok) throw new WildcardError($t("wildcard.expandFailed", { x: EXPAND_MESSAGES[r.error.code] ?? r.error.code }));
      return p.expands ? tidy(r.text) : r.text;
    });
}

// ───────── 유저 아이디 (이 브라우저에 저장) ─────────
const USER_KEY = "anima.wakaaka.user";
function getUser() {
  try {
    return localStorage.getItem(USER_KEY) ?? "";
  } catch {
    return memUser;
  }
}
let memUser = "";
function setUser(v) {
  memUser = v;
  try {
    localStorage.setItem(USER_KEY, v);
  } catch {
    /* 저장 불가 — 이번 세션에서만 유지 */
  }
}

export { API as WAKAAKA_API, LIST_MESSAGES, extractId, fetchMeta, getUser, hasSyntax, prepareWildcards, searchList, setUser, userList };

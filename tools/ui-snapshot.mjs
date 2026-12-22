// 화면 스냅샷 — 스타일·마크업을 정리한 전후로 화면이 같은지 판정한다 (브라우저 콘솔에서 로드).
//   const u = await import("/__tools/ui-snapshot.mjs?v=1");
//   await u.fixtures();          // 생성 페이지: 동적 요소(큐·썸네일·자동완성·LoRA 행·대화상자…)를 채운다
//   u.save("before");            // 요소별 계산 스타일 전부 + 위치를 window.name에 저장 (같은 탭이면 새로고침·페이지 이동 뒤에도 남는다)
//   … CSS/HTML 수정, 새로고침, fixtures() 다시 …
//   u.diff("before")             // { same, changed: [{ key, props: { 속성: [전, 후] } }], added, removed }
// 요소는 "가장 가까운 id 조상 + 그 아래 자식 순번"으로 짝짓는다 → id 없는 요소가 중간에 빠져도 나머지는 어긋나지 않는다.
// 도구가 차이를 잡는지는 쓰기 전에 한 번 확인한다: save → 아무 요소에 style 한 줄 → diff가 그 요소를 짚어야 한다.

const $ = (id) => document.getElementById(id);
const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms));

function keyOf(el) {
  const parts = [];
  for (let e = el; e && e !== document.documentElement; e = e.parentElement) {
    if (e.id) {
      parts.unshift("#" + e.id);
      break;
    }
    const sibs = e.parentElement ? [...e.parentElement.children].filter((c) => c.tagName === e.tagName) : [e];
    parts.unshift(`${e.tagName.toLowerCase()}[${sibs.indexOf(e)}]`);
  }
  return parts.join(">");
}

function styleOf(el, pseudo) {
  const cs = getComputedStyle(el, pseudo);
  const out = {};
  for (const p of cs) out[p] = cs.getPropertyValue(p);
  return out;
}

export function capture() {
  const snap = {};
  for (const el of [document.body, ...document.body.querySelectorAll("*")]) {
    if (el.tagName === "SCRIPT") continue;
    const r = el.getBoundingClientRect();
    const k = keyOf(el);
    snap[k] = { ...styleOf(el), "@rect": [r.x, r.y, r.width, r.height].map((v) => Math.round(v * 100) / 100).join(",") };
    for (const pseudo of ["::before", "::after"]) {
      const c = getComputedStyle(el, pseudo).content;
      if (c && c !== "none" && c !== "normal") snap[k + pseudo] = styleOf(el, pseudo);
    }
  }
  return snap;
}

const store = () => {
  try {
    return JSON.parse(window.name || "{}");
  } catch {
    return {};
  }
};
export function save(name) {
  const s = store();
  s[name] = capture();
  window.name = JSON.stringify(s);
  return { name, elements: Object.keys(s[name]).length, bytes: window.name.length };
}
export const saved = () => Object.fromEntries(Object.entries(store()).map(([k, v]) => [k, Object.keys(v).length]));
export function drop(name) {
  const s = store();
  delete s[name];
  window.name = JSON.stringify(s);
}

// ignore: 차이에서 뺄 요소 key(정규식) — 일부러 바꾼 곳을 가려 나머지가 그대로인지 볼 때
export function diff(name, { ignore = null, max = 40 } = {}) {
  const a = store()[name];
  if (!a) throw new Error(`저장된 스냅샷 없음: ${name}`);
  const b = capture();
  const skip = (k) => ignore && ignore.test(k);
  const changed = [];
  for (const k of Object.keys(a)) {
    if (!(k in b) || skip(k)) continue;
    const props = {};
    for (const p of new Set([...Object.keys(a[k]), ...Object.keys(b[k])])) if (a[k][p] !== b[k][p]) props[p] = [a[k][p], b[k][p]];
    if (Object.keys(props).length) changed.push({ key: k, props });
  }
  const removed = Object.keys(a).filter((k) => !(k in b) && !skip(k));
  const added = Object.keys(b).filter((k) => !(k in a) && !skip(k));
  return {
    same: !changed.length && !removed.length && !added.length,
    elements: [Object.keys(a).length, Object.keys(b).length],
    changedCount: changed.length,
    changed: changed.slice(0, max),
    removed: removed.slice(0, max),
    added: added.slice(0, max),
  };
}

// ── 생성 페이지 픽스처: 평소엔 비어 있거나 숨은 요소를 채워 그 규칙들도 스냅샷에 들어가게 한다 ──
// 값은 고정(시각·난수 없음). GPU·모델 없이 돈다. 페이지를 새로 연 직후에 한 번만 부른다.
export async function fixtures() {
  const px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
  const has = (id) => !!$(id);
  // 접는 묶음·아코디언은 모두 편다
  for (const d of document.querySelectorAll("details")) d.open = true;
  // LoRA 행 2개
  if (has("btnLoraAdd")) $("btnLoraAdd").click();
  // SPEED 패널 + 잠긴 칩
  if (has("speedChk") && !$("speedChk").checked) $("speedChk").click();
  // 사용자 설정 패널
  if (has("customPanel")) {
    $("customPanel").style.display = "";
    const cs = $("customModelSel");
    cs.innerHTML = "<option>fixture-model (Turbo)</option>";
    cs.style.display = "";
    $("customDirName").textContent = "fixture/ — 모델 1개";
    const re = $("btnCustomReopen");
    re.textContent = "다시 열기: fixture/";
    re.style.display = "";
    if (has("btnCustomConvert")) $("btnCustomConvert").style.display = "";
  }
  // 폴더 자동저장 상태 (gallery.js updateSaveModeUI가 만드는 모양)
  if (has("saveModeInd")) {
    $("saveModeInd").classList.add("folder");
    $("saveModeInd").querySelector(".sm-txt").innerHTML = '폴더 자동저장 · <span class="sm-name">fixture-folder</span>';
    $("savePrefixWrap").classList.add("on");
  }
  // 큐: 실행 중 1 + 대기 1 (queue.js renderQueue가 만드는 모양)
  if (has("queueList"))
    $("queueList").innerHTML =
      '<div class="qitem running"><span class="qmeta">▶ 1024×1024 · 8스텝 · CFG 1 · seed 1</span></div>' +
      '<div class="qitem removable"><span class="qmeta">1024×1024 · 8스텝 · CFG 1 · seed 2</span><button type="button" class="qhint">✕ 제거</button></div>';
  // 갤러리 썸네일 3장 (gallery.js renderThumb)
  if (has("gallery"))
    $("gallery").innerHTML = [0, 1, 2]
      .map((i) => `<div class="thumb${i ? "" : " active"}" data-gid="${i}"><button type="button" class="thumb-open"><img src="${px}" alt="" /></button><button type="button" class="del">×</button></div>`)
      .join("");
  // 자동완성 목록 (autocomplete.js render)
  if (has("acPopPrompt"))
    $("acPopPrompt").innerHTML = [0, 1, 2]
      .map(
        (i) =>
          `<div class="ac-item${i ? "" : " active"}"><div class="ac-row1"><span class="ac-tag">fix<mark>ture</mark> ${i}</span><span class="ac-count">12k</span></div>` +
          `<div class="ac-row2"><span class="ac-badge ac-badge-cat">일반</span><span class="ac-alias">별칭 <mark>${i}</mark></span></div></div>`,
      )
      .join("");
  // 로그 세 종류
  if (has("log")) $("log").innerHTML = '<span class="ok">ok 줄</span>\n<span class="err">err 줄</span>\n<span class="dim">dim 줄</span>\n<span>보통 줄</span>\n';
  // 상태 문구들
  for (const [id, text] of [["loadStat", "fixture 준비됨"], ["genStat", "seed 1 · 1024x1024 · 8스텝 · CFG 1"], ["loraStat", "변경됨"], ["advStatus", "fixture 상태"]])
    if (has(id)) $(id).textContent = text;
  if (has("loadBar")) $("loadBar").style.width = "40%";
  if (has("genBar")) $("genBar").style.width = "60%";
  // 중단 버튼(생성 중 표시)
  for (const id of ["btnCancel", "btnCancelTop"]) if (has(id)) $(id).style.display = "";
  // 대화상자·라이트박스는 열어 둔다 (위에 겹쳐도 아래 요소의 계산 스타일·위치는 그대로다)
  if (has("btnAdvApply")) $("btnAdvApply").hidden = false;
  if (has("advDialog") && !$("advDialog").open) $("advDialog").showModal();
  if (has("lightbox")) {
    $("lbImg").src = px;
    $("lbMeta").textContent = "fixture · 1 / 3";
    if (!$("lightbox").open) $("lightbox").showModal();
  }
  if (document.activeElement) document.activeElement.blur();
  // WebGPU 확인 문구(main.js가 비동기로 채운다)가 들어올 때까지
  for (let i = 0; i < 30 && has("gpuInfo") && /확인 중/.test($("gpuInfo").textContent); i++) await tick(100);
  await tick(600); // 전환·MutationObserver가 가라앉을 때까지
  return saved();
}

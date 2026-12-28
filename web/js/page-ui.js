// 화면 틀의 동작: 모델 고르기(계열 + 베이스/Turbo), 접힌 묶음의 요약, 시드 버튼, 로그·진행·남은 시간 표시,
// 받은 모델 자동 로드, 기기 정보, 자동완성 목록 자리, LoRA·참조 이미지 끌어다 놓기, 단축키.
// 생성·로드·LoRA·갤러리 자체는 다른 모듈이 하고, 여기서는 화면 요소의 값·이벤트만 읽고 쓴다
// (엔진과는 host.js가 알리는 anima:load-progress / anima:load-reason / anima:gen-step / anima:snapref-prep 이벤트로 이어진다 — 바 · 상태 문구 자체는 engine-view.js).
// main.js가 다른 초기화를 모두 끝낸 뒤 initPageUI()를 부른다 — 모델 목록·기본값이 채워진 뒤여야 한다.
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { MODELS } from "./config.js";
import { ditSessions, isDitCached } from "./engine.js";
import { preloadSettled } from "./preload.js";
import { settings } from "./settings.js";
import { loraReadsDone } from "./lora-ui.js";
import { isRefImage, pickSnaprefFile } from "./snapref-ui.js";
import { pickLlliteFile } from "./lllite-ui.js";

const fire = (el, type) => el.dispatchEvent(new Event(type, { bubbles: true }));

// ── 1. 모델 고르기: 계열 드롭다운 + 베이스/Turbo 전환 ──
// 원래 드롭다운(#modelSel)은 값 저장소로 남고, 여기서 고르면 그 값을 바꾼 뒤 change를 보낸다(onModelChange가 받는다).
function initModelPicker() {
  const sel = $("modelSel"),
    fam = $("nxFamily"),
    seg = $("nxVariant");
  const families = new Map(); // 계열 이름 → [{ key, turbo, steps }]
  const familyOf = new Map(); // 모델 key → 계열 이름
  for (const [key, m] of Object.entries(MODELS)) {
    if (key === "custom") continue;
    const name = m.label.replace(/\s*\([^)]*\)\s*$/, ""); // "WAI-ANIMA+Turbo (8스텝 · CFG 1)" → "WAI-ANIMA+Turbo"
    const turbo = /_turbo$/i.test(key) || /\+\s*Turbo/i.test(name);
    const family = name.replace(/\s*\+\s*Turbo.*$/i, "");
    if (!families.has(family)) families.set(family, []);
    families.get(family).push({ key, turbo, steps: m.steps });
    familyOf.set(key, family);
  }
  if (!families.size) return; // 모델 목록이 없는 배포: 원래 드롭다운을 그대로 둔다

  for (const name of families.keys()) fam.appendChild(new Option(name, name));
  if (sel.querySelector('option[value="custom"]')) fam.appendChild(new Option($t("pageUi.customModel"), "custom"));

  let wantTurbo = false; // 계열을 바꿔도 베이스/Turbo 선택은 유지한다
  const pick = (key) => {
    if (sel.value === key) return;
    sel.value = key;
    fire(sel, "change");
  };
  const sync = () => {
    const key = sel.value;
    const family = familyOf.get(key) ?? "custom";
    fam.value = family;
    seg.textContent = "";
    const variants = families.get(family) ?? [];
    seg.hidden = !variants.length;
    if (!variants.length) return;
    // 버튼은 늘 베이스 · Turbo 두 개. 배포 목록에 없는 쪽(예: Turbo만 있는 모델)은 보이되 누를 수 없다.
    for (const turbo of [false, true]) {
      const v = variants.find((x) => x.turbo === turbo);
      if (v && v.key === key && variants.length > 1) wantTurbo = v.turbo; // 하나뿐인 계열은 고른 것이 아니다
      const b = document.createElement("button");
      b.type = "button";
      b.append(turbo ? "Turbo" : $t("pageUi.base"));
      if (v) {
        const s = document.createElement("small");
        s.textContent = $t("pageUi.stepsCount", { steps: v.steps });
        b.append(s);
        b.setAttribute("aria-pressed", String(v.key === key));
        b.title = turbo ? $t("pageUi.turboTitle") : $t("pageUi.baseTitle");
        b.onclick = () => pick(v.key);
      } else {
        b.disabled = true;
        b.setAttribute("aria-pressed", "false");
        b.title = turbo ? $t("pageUi.noTurbo") : $t("pageUi.noBase");
      }
      seg.append(b);
    }
  };
  fam.onchange = () => {
    if (fam.value === "custom") return pick("custom");
    const variants = families.get(fam.value);
    pick((variants.find((v) => v.turbo === wantTurbo) ?? variants[0]).key);
  };
  sel.addEventListener("change", sync);
  sync();
  $("nxPicker").hidden = false;
}

// ── 2. 접힌 묶음의 제목 줄에 지금 값 보여 주기 + 시드 버튼 상태 ──
let shownSeed = null; // 지금 보이는 그림의 시드 (genStat 문구에서 읽는다)
function refresh() {
  $("nxSamplingSum").textContent = $t("pageUi.samplingSummary", { value: $("steps").value, value2: $("cfg").value, value3: $("sampler").value, value4: $("scheduler").value });

  const files = [...$("loraList").querySelectorAll('input[type="file"]')].filter((f) => f.files.length).length;
  const dirty = $("btnLoraApply").textContent.includes("●"); // lora-ui.js: 반영 안 된 변경이 있으면 "LoRA 반영 ●"
  $("nxLoraSum").textContent = [files ? $t("pageUi.loraCount", { files }) : dirty ? "" : $t("pageUi.none"), dirty ? $t("pageUi.notApplied") : ""].filter(Boolean).join(" · ");
  $("nxLora").classList.toggle("nx-warn", dirty);

  $("nxSeedRandom").setAttribute("aria-pressed", String(+$("seed").value < 0));
  const m = $("genStat").textContent.match(/seed (\d+)/);
  shownSeed = m ? m[1] : null;
  $("nxSeedReuse").disabled = shownSeed === null;
}
let queued = false;
const refreshSoon = () => {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    refresh();
  });
};
function initSummaries() {
  // 값이 코드로 바뀌는 경우(모델 전환·사용자 설정 기본값)는 이벤트가 없으므로, 그때 함께 바뀌는 곳들도 지켜본다
  document.addEventListener("input", refreshSoon, true);
  document.addEventListener("change", refreshSoon, true);
  const mo = new MutationObserver(refreshSoon);
  for (const id of ["btnLoraApply", "loraList", "genStat", "loadStat"])
    mo.observe($(id), { childList: true, characterData: true, subtree: true });
  refresh();
}

// ── 3. 시드: 랜덤 / 지금 보이는 그림의 시드 ──
function initSeed() {
  const seed = $("seed");
  $("nxSeedRandom").onclick = () => {
    seed.value = -1;
    fire(seed, "input");
  };
  $("nxSeedReuse").onclick = () => {
    if (shownSeed === null) return;
    seed.value = shownSeed;
    fire(seed, "input");
  };
}

// ── 4. 로그: 접혀 있어도 마지막 줄이 보이고, 오류가 나면 펼친다 ──
function initLog() {
  const box = $("log"),
    fold = $("nxLog"),
    sum = $("nxLogSum");
  new MutationObserver((recs) => {
    let err = false;
    for (const r of recs) for (const n of r.addedNodes) if (n.nodeType === 1 && n.classList.contains("err")) err = true;
    const last = box.lastElementChild;
    if (last) sum.textContent = last.textContent;
    if (err) {
      fold.classList.add("nx-alert");
      fold.open = true;
      fold.scrollIntoView({ block: "nearest" });
    } else if (last && !last.classList.contains("err")) fold.classList.remove("nx-alert");
    refreshSoon();
  }).observe(box, { childList: true });
}

// ── 5. 생성 중 표시: 버튼 글자("큐에 추가"), 첫 안내 숨기기, 좁은 화면에서는 그림으로 이동 ──
function initBusy() {
  const cancel = $("btnCancel");
  let was = false;
  const sync = () => {
    const busy = cancel.style.display !== "none"; // queue.js가 큐가 도는 동안만 보이게 한다
    document.body.classList.toggle("nx-busy", busy);
    if (busy !== was) $("nxGenText").textContent = busy ? $t("pageUi.preparing") : ""; // 스텝이 돌기 시작하면 initEta가 덮어쓴다
    if (busy && !was) {
      document.body.classList.add("nx-used");
      if (matchMedia("(max-width: 900px)").matches)
        $("canvas").scrollIntoView({
          block: "center",
          behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
        });
    }
    was = busy;
  };
  new MutationObserver(sync).observe(cancel, { attributes: true, attributeFilter: ["style"] });
  sync();
}

// ── 6. 단축키: Ctrl+Enter(⌘+Enter) = 생성 ──
function initShortcut() {
  document.addEventListener(
    "keydown",
    (e) => {
      if (e.key !== "Enter" || !(e.ctrlKey || e.metaKey)) return;
      if (document.querySelector("dialog[open]")) return; // 모달(고급 옵션 · 크게 보기 · 확인 창 …)이 떠 있으면 뒤에서 생성하지 않는다
      e.preventDefault();
      e.stopPropagation(); // 자동완성의 Enter(태그 고르기)로 가지 않게
      if (!$("btnGen").disabled) $("btnGen").click();
    },
    true,
  );
}

// ── 7. 지난 그림 띠: 세로 휠로 가로 이동 ──
function initStrip() {
  const g = $("gallery");
  g.addEventListener(
    "wheel",
    (e) => {
      if (g.scrollWidth <= g.clientWidth || Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      g.scrollLeft += e.deltaY;
      e.preventDefault();
    },
    { passive: false },
  );
}

// ── 8. 접는 묶음: 제목을 누르면 보이는 데까지 스크롤, 펼침 상태 기억 ──
function initFolds() {
  const scroller = document.querySelector(".nx-scroll");
  // 눌렀을 때만 스크롤한다(키보드 Enter · Space도 click으로 온다) — 펼침 상태를 되살릴 때나 파일을 끌고 와 펼칠 때는 화면이 움직이면 안 된다
  for (const d of document.querySelectorAll(".nx-fold"))
    d.querySelector("summary").addEventListener("click", (e) => {
      if (getComputedStyle(scroller).display === "contents") return; // 좁은 화면은 페이지가 스크롤한다 — 원래 방식 그대로
      e.preventDefault(); // 접고 스크롤하기까지를 한 번에 그린다
      d.open = !d.open;
      // 펼치면 넘친 내용이 보이는 데까지. 접을 때는 위에 붙어 있던 제목이 내용과 함께 화면 위로 사라지지 않게
      const smooth = d.open && !matchMedia("(prefers-reduced-motion: reduce)").matches;
      d.scrollIntoView({ block: "nearest", behavior: smooth ? "smooth" : "auto" });
    });

  const KEY = "anima.ui.folds";
  const ids = ["nxSampling", "nxLora"]; // 로그는 기억하지 않는다 (오류 때 알아서 펼쳐진다)
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(KEY) || "{}");
  } catch {}
  for (const id of ids) {
    const d = $(id);
    if (saved[id]) d.open = true;
    d.addEventListener("toggle", () => {
      saved[id] = d.open;
      try {
        localStorage.setItem(KEY, JSON.stringify(saved));
      } catch {}
    });
  }
}

// 상단 상태 칸의 진행률 링(index.html .nx-dot). 원천 둘: 모델 로드("load") · 참조 이미지 준비("prep", 겹치면 이쪽을 보인다).
// frac = 0~1, null이면 그 일이 끝남 → 둘 다 끝나면 상태 점으로 돌아간다. spin = 비율을 알 수 없는 일을 하는 중
const rings = { load: null, prep: null };
function setRing(src, frac, spin = false) {
  rings[src] = frac === null ? null : { frac, spin };
  const dot = document.querySelector(".nx-dot"),
    r = rings.prep ?? rings.load;
  dot.classList.toggle("nx-ring", !!r);
  dot.classList.toggle("nx-spin", !!r?.spin);
  dot.style.setProperty("--nx-ring", r ? (Math.min(1, Math.max(0, r.frac)) * 100).toFixed(1) : 0);
}

// ── 9. 로드 진행 문구: 무엇을, 몇 번째, 얼마나 받았는지 (loader.js의 anima:load-progress) ──
const fmtBytes = (n) => (n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)}GB` : `${Math.round(n / 2 ** 20)}MB`);
function initLoadText() {
  const out = $("nxLoadText");
  const NAMES = { te: $t("pageUi.textEncoder"), adapter: $t("pageUi.adapter"), vae: $t("pageUi.vae") };
  let samples = []; // [시각, 받은 바이트] — 최근 3초로 속도를 잰다
  let reason = ""; // 다시 올리는 까닭 ("참조 이미지 적용 중") — 진행 문구 앞에 붙는다
  const bar = document.querySelector(".nx-loadbar");
  document.addEventListener("anima:load-reason", (e) => {
    reason = e.detail.text + " · ";
    out.textContent = $t("pageUi.unloadingModel", { reason });
    setRing("load", 0, true);
  });
  document.addEventListener("anima:load-progress", (e) => {
    const d = e.detail,
      now = performance.now();
    const label = d.name.startsWith("dit:") ? $t("pageUi.mainModel") : (NAMES[d.name] ?? d.name);
    setRing("load", (d.index + d.fraction) / d.count, !!d.stage); // 아래 변의 바(#loadBar)와 같은 값
    bar.classList.toggle("nx-flow", !!d.stage); // 비율을 알 수 없는 일(셰이더 준비 등) — 바 위로 빛이 흐른다
    if (d.stage) {
      out.textContent = `${reason}${label} · ${d.stage} (${d.index + 1}/${d.count})`;
      return;
    }
    samples.push([now, d.downloaded]);
    while (samples.length > 2 && now - samples[0][0] > 3000) samples.shift();
    let tail = $t("pageUi.readingCache");
    if (d.downloaded > 0) {
      const [t0, b0] = samples[0];
      const speed = now > t0 ? (d.downloaded - b0) / ((now - t0) / 1000) : 0;
      tail = $t("pageUi.received", { fmtBytes: fmtBytes(d.downloaded), x: speed > 2 ** 20 ? $t("pageUi.perSecond", { fmtBytes: fmtBytes(speed) }) : "" });
    }
    out.textContent = `${reason}${label} ${Math.floor(d.fraction * 100)}% (${d.index + 1}/${d.count})${tail}`;
  });
  // 로드가 끝나면(버튼이 다시 켜지면) 원래 문구("… 준비됨")에 자리를 돌려준다
  new MutationObserver(() => {
    if ($("btnLoad").disabled) {
      // 로드를 막 시작함(토크나이저 등, 아직 진행률이 없다). 생성 중 · 실행 불가로 잠긴 것은 로드가 아니다
      if (!rings.load && $("btnGen").disabled && !document.querySelector("#gpuInfo .text-danger")) setRing("load", 0, true);
      return;
    }
    setRing("load", null);
    out.textContent = reason = "";
    bar.classList.remove("nx-flow");
    samples = [];
  }).observe($("btnLoad"), { attributes: true, attributeFilter: ["disabled"] });
}

// ── 10. 남은 시간: 스텝 사이 시간의 중앙값 × 남은 스텝 + 마무리(지난 그림에서 잰 값) (generate.js의 anima:gen-step) ──
function initEta() {
  const out = $("nxGenText");
  const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
  let prev = null,
    gaps = [],
    lastGap = null, // 지난 그림의 스텝 시간 — 새 그림의 첫 스텝에서 쓴다
    tail = 1000, // 마지막 스텝 → 그림이 나올 때까지
    lastStepAt = 0;
  const waiting = () => {
    const n = document.querySelectorAll("#queueList .qitem:not(.running)").length;
    return n ? $t("pageUi.queuedCount", { n }) : "";
  };
  document.addEventListener("anima:gen-step", (e) => {
    const { step, steps, elapsed } = e.detail;
    if (prev && step === prev.step + 1) gaps.push(elapsed - prev.elapsed);
    else gaps = []; // 새 그림
    prev = { step, elapsed };
    if (gaps.length) lastGap = median(gaps.slice(-4));
    if (step >= steps) {
      lastStepAt = performance.now();
      out.textContent = $t("pageUi.decodingImage", { steps, waiting: waiting() });
      return;
    }
    const left = ((steps - step) * (lastGap ?? elapsed) + tail) / 1000;
    out.textContent = $t("pageUi.stepsLeft", { step, steps, sec: Math.max(1, Math.round(left)), waiting: waiting() });
  });
  // 참조 이미지를 준비하는 동안(수십 초, 아직 스텝이 없다): 그림 아래 바·문구에 단계를 보이고 상단에는 짧게 (snapref-prep.js)
  // 퍼센트·초는 자주 바뀌어 화면 낭독기가 읽지 않는 칸(nxPrepTail)에 따로 쓴다.
  const tailOut = $("nxPrepTail"),
    genBar = document.querySelector(".nx-genbar");
  const busy = () => document.body.classList.contains("nx-busy");
  let prep = null,
    timer = 0;
  const drawTail = () => {
    const sec = Math.floor((performance.timeOrigin + performance.now() - prep.startedAt) / 1000),
      doing = prep.note || (prep.sub > 0 && prep.sub < 1 ? `${Math.floor(prep.sub * 100)}%` : "");
    tailOut.textContent = [doing, $t("pageUi.elapsed", { sec }), prep.kind === "ref" && $t("pageUi.mayFreezeRef")].filter(Boolean).map((s) => ` · ${s}`).join("");
  };
  document.addEventListener("anima:snapref-prep", (e) => {
    const was = prep;
    prep = e.detail;
    document.body.classList.toggle("nx-prep", !!prep);
    genBar.classList.toggle("nx-flow", !!prep);
    setRing("prep", prep ? prep.frac : null, !!prep?.note);
    if (!prep) {
      clearInterval(timer);
      tailOut.textContent = "";
      $("nxLoadText").textContent = "";
      $("genBar").style.width = "0%";
      out.textContent = busy() ? $t("pageUi.preparingQueued", { waiting: waiting() }) : ""; // 첫 스텝이 나올 때까지. 생성 전에 미리 한 준비면 그림 정보로 돌아간다
      return;
    }
    if (!was) timer = setInterval(drawTail, 500);
    const text = `${busy() ? "" : $t("pageUi.ahead")}${prep.title}${prep.count > 1 ? ` ${prep.index + 1}/${prep.count}` : ""} · ${prep.label}`,
      top = prep.kind === "ref" ? $t("pageUi.preparingReference") : $t("pageUi.preparingModel");
    if (out.textContent !== text) out.textContent = text;
    if ($("nxLoadText").textContent !== top) $("nxLoadText").textContent = top;
    $("genBar").style.width = prep.frac * 100 + "%";
    drawTail();
  });
  // 그림이 나오면 genStat이 그림 정보("seed …")로 바뀐다 → 마무리에 걸린 시간을 기억하고, 대기가 있으면 다음 그림을 알린다
  new MutationObserver(() => {
    if (!lastStepAt || !/^seed /.test($("genStat").textContent)) return;
    tail = performance.now() - lastStepAt;
    lastStepAt = 0;
    prev = null;
    if (document.body.classList.contains("nx-busy")) out.textContent = $t("pageUi.preparingNext", { waiting: waiting() });
  }).observe($("genStat"), { childList: true, characterData: true, subtree: true });
}

// ── 11. 모델을 바꾸면 바로 로드 — 이미 내려받은 모델만 (고급 옵션 › 모델 파일에서 끌 수 있다) ──
// 조건: 이 페이지에서 이미 모델을 하나 올려 둔 상태(첫 로드는 사용자가 누른다), 사용자 설정·WebNN이 아님,
// 그 모델의 가중치가 전부 브라우저 캐시에 있음(weights.js isDitCached). 로드·생성 중이면 끝난 뒤에 다시 본다.
function initAutoLoad() {
  const KEY = "anima.ui.autoload";
  const chk = $("nxAutoLoad"),
    btn = $("btnLoad"),
    sel = $("modelSel");
  try {
    chk.checked = localStorage.getItem(KEY) !== "0";
  } catch {
    chk.checked = true;
  }
  chk.addEventListener("change", () => {
    try {
      localStorage.setItem(KEY, chk.checked ? "1" : "0");
    } catch {}
  });
  let timer = 0,
    seq = 0,
    pending = false;
  const tryLoad = async () => {
    const key = sel.value,
      my = ++seq;
    pending = false;
    await preloadSettled(); // 미리 준비하는 동안에는 모델이 잠시 내려가 있다
    if (my !== seq) return;
    if (!chk.checked || key === "custom" || settings.precision === "webnn") return;
    if (ditSessions[key] || !Object.keys(ditSessions).length) return;
    if (btn.disabled) return void (pending = true);
    if (!(await isDitCached(key))) return;
    if (my !== seq || sel.value !== key || ditSessions[key]) return; // 확인하는 사이에 다시 바꿨다
    if (btn.disabled) return void (pending = true);
    log($t("pageUi.autoLoadCached", { label: MODELS[key].label }), "dim");
    btn.click();
  };
  sel.addEventListener("change", () => {
    clearTimeout(timer);
    timer = setTimeout(tryLoad, 600); // 목록을 방향키로 훑을 때마다 로드하지 않게
  });
  new MutationObserver(() => {
    if (!btn.disabled && pending) tryLoad();
  }).observe(btn, { attributes: true, attributeFilter: ["disabled"] });
}

// ── 12. 기기 정보: 상태 줄을 누르면 GPU 정보가 뜬다 (첫 그림 뒤에는 안내와 함께 사라지므로) ──
function initSys() {
  const pop = $("nxSys"),
    info = $("gpuInfo");
  pop.addEventListener("beforetoggle", (e) => {
    if (e.newState !== "open") return void $("nxGpuSlot").append(info); // 닫히면 첫 안내의 제자리로
    const r = $("nxState").getBoundingClientRect();
    pop.style.setProperty("--nx-sys-top", `${Math.round(r.bottom + 6)}px`);
    pop.style.setProperty("--nx-sys-left", `${Math.round(Math.max(8, Math.min(r.left, innerWidth - 428)))}px`);
    $("nxSysBody").append(info);
  });
}

// ── 13. 자동완성 목록이 왼쪽 열의 스크롤 영역에 잘리지 않게 화면 기준으로 띄운다 ──
function initAcPopup() {
  const scroller = document.querySelector(".nx-scroll");
  const pops = [...document.querySelectorAll(".ac-pop")];
  const place = (pop) => {
    const inner = getComputedStyle(scroller).display !== "contents"; // 좁은 화면은 페이지가 스크롤한다 — 원래 방식 그대로
    if (!pop.childElementCount || !inner) {
      pop.classList.remove("nx-fixed");
      for (const k of ["left", "top", "bottom", "width"]) pop.style.removeProperty(k);
      return;
    }
    const r = pop.parentElement.getBoundingClientRect();
    const below = innerHeight - r.bottom - 8,
      above = r.top - 8;
    const up = below < 200 && above > below; // 아래가 좁으면 위로 편다
    pop.classList.add("nx-fixed");
    pop.style.left = `${r.left}px`;
    pop.style.width = `${r.width}px`;
    pop.style.top = up ? "auto" : `${r.bottom + 2}px`;
    pop.style.bottom = up ? `${innerHeight - r.top + 2}px` : "auto";
    // 목록은 최대 10행(app.css의 --nx-ac-room 기본값 28.75rem), 화면이 모자라면 남는 만큼만
    const cap = 28.75 * parseFloat(getComputedStyle(document.documentElement).fontSize);
    pop.style.setProperty("--nx-ac-room", `${Math.min(cap, Math.max(80, up ? above : below))}px`);
  };
  for (const pop of pops) new MutationObserver(() => place(pop)).observe(pop, { childList: true });
  const all = () => pops.forEach(place);
  scroller.addEventListener("scroll", all, { passive: true });
  addEventListener("resize", all);
}

// ── 14. 파일을 왼쪽 열에 끌어다 놓기 ──
// 그림은 놓은 칸으로만 들어간다: 구도 제어 칸(.lll-slot) · 참조 이미지 칸(.snapref-row). 칸이 아닌 곳에는 놓을 수 없다.
// .safetensors는 갈 곳이 LoRA뿐이라 왼쪽 열 어디에 놓아도 LoRA로 간다(여러 개 가능). 그림과 함께 놓으면 둘 다 넣는다.
// 끄는 동안 묶음을 저절로 펼치지 않는다 — 아래 칸이 밀려 겨눈 자리를 벗어난다. 접힌 묶음은 제목 위에 잠시 머물면 펼친다.
function initFileDrop() {
  const side = document.querySelector(".nx-side");
  const OPEN_AFTER = 500; // ms
  const hasFiles = (e) => [...(e.dataTransfer?.types ?? [])].includes("Files");
  // 끄는 동안에는 파일 이름을 볼 수 없고 종류(MIME)만 보인다 — 이미지가 아닌 파일은 LoRA일 수 있는 것으로 본다
  const kinds = (e) => {
    const items = [...(e.dataTransfer?.items ?? [])].filter((i) => i.kind === "file"),
      image = (i) => i.type.startsWith("image/");
    if (!items.length) return { img: true, lora: true }; // 종류도 알려 주지 않는 브라우저 — 놓은 뒤에 가린다
    return { img: items.some(image), lora: !items.every(image) };
  };
  const slotAt = (e) => e.target.closest?.(".lll-slot, .snapref-row") ?? null;
  let here = null, // 지금 놓으면 들어갈 칸
    waiting = null, // 펼치려고 기다리는 접힌 묶음
    timer = 0;
  const mark = (el) => {
    if (el === here) return;
    here?.classList.remove("nx-drop-here");
    el?.classList.add("nx-drop-here");
    here = el;
  };
  const openSoon = (fold) => {
    if (fold === waiting) return;
    clearTimeout(timer);
    waiting = fold;
    if (fold) timer = setTimeout(() => (fold.open = true), OPEN_AFTER);
  };
  const leave = () => {
    mark(null);
    openSoon(null);
    document.body.classList.remove("nx-drop", "nx-drop-img");
  };
  side.addEventListener("dragover", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    const { img, lora } = kinds(e),
      slot = img ? slotAt(e) : null,
      fold = e.target.closest?.("details.nx-fold:not([open])") ?? null;
    document.body.classList.toggle("nx-drop-img", img);
    document.body.classList.toggle("nx-drop", lora);
    mark(slot ?? (lora ? $("nxLora") : null));
    openSoon(fold && (fold.id === "nxLora" ? lora : img && (fold.id === "nxLllite" || fold.id === "nxSnapref")) ? fold : null);
    if (!slot && !lora) e.dataTransfer.dropEffect = "none"; // 놓을 수 없다는 커서
  });
  side.addEventListener("dragleave", (e) => {
    if (!side.contains(e.relatedTarget)) leave(); // 왼쪽 열을 벗어남 · 취소(relatedTarget 없음)
  });
  // 끄는 동안에는 포인터 이벤트가 오지 않는다 — 왔다면 끌기가 끝난 것이다(dragleave 없이 취소된 때의 안전장치)
  addEventListener("pointermove", () => /nx-drop/.test(document.body.className) && leave(), { passive: true });
  side.addEventListener("drop", async (e) => {
    leave();
    if (!hasFiles(e)) return;
    e.preventDefault(); // LoRA 파일 칸 위라도 브라우저에 맡기지 않는다 — 종류를 가리지 않고 넣는다
    const dropped = [...e.dataTransfer.files], // 이벤트가 끝나면 dataTransfer가 비므로 미리 꺼낸다
      slot = slotAt(e),
      images = dropped.filter(isRefImage),
      loras = dropped.filter((f) => /\.safetensors$/i.test(f.name));
    if (!loras.length && !(slot && images.length))
      return log(images.length ? $t("pageUi.dropImageOnSlot") : $t("pageUi.dropUnsupported"), "err");
    if (loras.length) $("nxLora").open = true;
    const inputs = () => [...$("loraList").querySelectorAll('input[type="file"]')];
    let input = inputs().find((i) => i === e.target); // LoRA 파일 칸 위에 놓았으면 그 칸부터(차 있으면 바꾼다), 아니면 빈 칸부터
    for (const f of loras) {
      input ??= inputs().find((i) => !i.files.length);
      if (!input) {
        $("btnLoraAdd").click();
        input = inputs().at(-1);
      }
      const dt = new DataTransfer();
      dt.items.add(f);
      input.files = dt.files;
      fire(input, "change");
      input = null;
    }
    if (!slot || !images.length) return;
    // 그림을 넣으면 모델을 바로 다시 올릴 수 있다 — LoRA를 다 읽은 뒤에 넣어 그 한 번에 같이 들어가게 한다
    // (읽는 도중에 올리면 LoRA가 빠진 채 '반영됨'이 될 수 있다)
    if (loras.length) await loraReadsDone();
    if (slot.matches(".lll-slot")) pickLlliteFile(images, slot.dataset.slot);
    else pickSnaprefFile(images, Number(slot.dataset.slot)); // 여러 장이면 그 칸부터 채운다
  });
  // 왼쪽 열 밖에 놓으면 브라우저가 그 파일을 연다(Chrome은 새 탭) — 막는다.
  // 왼쪽 열과 파일 칸(고급 옵션 등)은 각자 받으므로 건드리지 않는다
  const block = (e) => {
    if (e.defaultPrevented || !hasFiles(e)) return;
    if (e.target instanceof HTMLInputElement && e.target.type === "file" && !e.target.disabled) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "none"; // 놓을 수 없다는 커서
  };
  addEventListener("dragover", block);
  addEventListener("drop", block);
}

// 조각마다 따로 감싼다 — 하나가 실패해도 나머지는 돈다 (모델 고르기가 실패하면 원래 드롭다운이 그대로 보인다)
export function initPageUI() {
  for (const init of [
    initModelPicker, initSummaries, initSeed, initLog, initBusy, initShortcut, initStrip, initFolds,
    initLoadText, initEta, initAutoLoad, initSys, initAcPopup, initFileDrop,
  ]) {
    try {
      init();
    } catch (e) {
      console.error($t("pageUi.initFailed", { name: init.name }), e);
    }
  }
}

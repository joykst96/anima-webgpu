// Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
// 참조 이미지(SnapRef) 묶음의 화면 동작: 칸 셋 — 파일 고르기(선택 · 끌어다 놓기 · 붙여넣기) · 칸마다 모드 · 지우기 · 모델에 반영
// 참조를 켜고 끄면(칸이 하나라도 차 있는가) DiT 그래프가 달라진다(타깃용 ↔ 원래 그래프) — LoRA처럼 모델을 다시 올려야 적용된다.
// 한가할 때는 바로 다시 올리고, 생성 중이면 "모델에 반영" 버튼을 남겨 둔다. 장을 더하거나 모드를 바꾸는 것은 다시 올리지 않는다(다음 생성 때 레퍼런스 패스만 돈다).
// WebNN으로 올린 모델은 다시 올릴 것이 없다 — 참조를 쓰는 장을 시작할 때 세션을 맞춰 만든다(snapref.js webnnSessionForJob).
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { clearSnaprefCache, ditSessions, loadAll, readReference, syncEngine } from "./engine.js";
import { planPreload, preloadSettled } from "./preload.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload } from "./reload.js";
import { saveSettings, settings } from "./settings.js";
import { DUO_MAX, SNAPREF_SLOTS, adapterInfo, duoCount, referenceTokens, setReference, snap, snaprefAvailable } from "./snapref-state.js";

const SLOTS = Array.from({ length: SNAPREF_SLOTS }, (_, i) => i);
// 모드의 화면 이름. style은 가지가 있는 어댑터(v2s · v3)에만 있다 — 어댑터 정보를 읽은 뒤 선택지에 더한다.
// duo는 칸의 선택지가 아니라 '두 캐릭터' 체크로 고른다(v3) — 켜면 캐릭터 칸의 모드가 두 캐릭터 모드로 바뀐다(snapref-state.js snapshotSnapref).
const MODE_LABEL = { cs: $t("snaprefUi.modeCharStyle"), char: $t("snaprefUi.modeChar"), style: $t("snaprefUi.modeStyle") };
const NOT_A_CHOICE = new Set(["duo"]);
const thumbUrls = SLOTS.map(() => null);
const files = SLOTS.map(() => null); // 칸에 넣은 원본 파일 — 참조 크기를 바꾸면 다시 줄인다

// 지금 올라간 모델이 참조 설정과 맞지 않는가 (올라간 모델이 없으면 다음 로드 때 알아서 맞는다)
const needsReload = () => {
  const d = ditSessions[$("modelSel").value];
  return !!d && ditNeedsReload(d);
};

function refresh() {
  syncEngine(); // 바뀐 칸을 엔진에 알린다
  planPreload();
  const used = snap.slots.filter((s) => s.image),
    pending = needsReload();
  for (const i of SLOTS) $(`btnSnaprefClear${i}`).hidden = !snap.slots[i].image;
  $("btnSnaprefApply").disabled = !pending;
  const name = used.length === 1 ? used[0].image.name || $t("snaprefUi.oneImage") : used.length ? $t("snaprefUi.imageCount", { n: used.length }) : $t("snaprefUi.none");
  $("nxSnaprefSum").textContent = [name, pending ? $t("snaprefUi.notApplied") : ""].filter(Boolean).join(" · ");
  $("nxSnapref").classList.toggle("nx-warn", pending);
  const notes = [];
  if (used.length) {
    const all = used.reduce((n, s) => n + referenceTokens(s.image, false), 0),
      tokens = used.reduce((n, s) => n + referenceTokens(s.image), 0); // 단색 배경을 빼면 읽는 토큰이 준다
    notes.push($t("snaprefUi.readAs", { v: used.map((s) => `${s.image.width}×${s.image.height}`).join(" + "), tokens, x: tokens < all ? $t("snaprefUi.backgroundDropped", { v: all - tokens }) : "" }));
    if (new Set(used.map((s) => s.mode)).size > 1) notes.push($t("snaprefUi.mixedModes"));
    if (snap.duo) {
      const chars = duoCount();
      if (chars > DUO_MAX) notes.push($t("snaprefUi.duoTooMany", { duoMax: DUO_MAX }));
      else notes.push(chars > 1 ? $t("snaprefUi.duoEach") : $t("snaprefUi.duoOther"));
      if (used.some((s) => s.mode === "char")) notes.push($t("snaprefUi.duoCharOnly"));
    }
    if (pending) notes.push($t("snaprefUi.reloadToApply"));
  }
  $("snaprefStat").textContent = notes.join(" · ");
}

// 모델이 올라와 있고 한가하면 바로 다시 올린다. 생성 중이면 버튼으로 남긴다(모델을 내린 사이였으면 돌아온 뒤에 버튼이 켜진다 — anima:model-restored).
async function applyIfIdle() {
  refresh();
  await preloadSettled();
  if (!needsReload() || queueBusy()) return refresh();
  await loadAll();
  refresh();
}

// i번 칸에 파일을 넣는다(전처리 + 미리보기). 모델 반영은 부르는 쪽이 한다. 못 읽으면 false.
async function setSlotFile(i, f) {
  try {
    const img = await readReference(f, snap.megapixels);
    setReference(i, img);
    files[i] = f;
    clearSnaprefCache(); // 바뀌기 전 그림의 잠재·K/V를 놓는다
    if (thumbUrls[i]) URL.revokeObjectURL(thumbUrls[i]);
    thumbUrls[i] = URL.createObjectURL(f);
    $(`snaprefThumb${i}`).src = thumbUrls[i];
    $(`snaprefThumb${i}`).hidden = false;
    log($t("snaprefUi.imageInfo", { v: i + 1, name: f.name, srcWidth: img.srcWidth, srcHeight: img.srcHeight, width: img.width, height: img.height }), "dim");
    return true;
  } catch (err) {
    console.error(err);
    log($t("snaprefUi.readFailed", { v: i + 1, error: err.message }), "err");
    return false;
  }
}

async function onFile(i, e) {
  const f = e.target.files[0];
  if (!f) return;
  if (!(await setSlotFile(i, f))) e.target.value = "";
  await applyIfIdle();
}

// 끌어다 놓거나 붙여넣은 것 중 이미지를 칸에 넣는다(세 장까지) — 빈 칸부터, 다 차 있으면 앞 칸부터 바꾼다. first = 먼저 채울 칸(붙여넣기를 받은 칸).
// 이미지가 없으면 false. 넣기와 모델 반영은 뒤에서 이어진다(한 번에 반영하려고 차례로 넣은 뒤 한 번만 다시 올린다).
const isRefImage = (f) => ["image/png", "image/jpeg", "image/webp"].includes(f.type);
function pickSnaprefFile(files, first = null) {
  const imgs = [...files].filter(isRefImage).slice(0, SNAPREF_SLOTS);
  if (!imgs.length) return false;
  const order = [...SLOTS.filter((i) => !snap.slots[i].image), ...SLOTS.filter((i) => snap.slots[i].image)];
  if (first !== null) order.unshift(...order.splice(order.indexOf(first), 1));
  (async () => {
    for (const [n, f] of imgs.entries()) {
      const i = order[n],
        dt = new DataTransfer();
      dt.items.add(f);
      $(`snaprefFile${i}`).files = dt.files; // 파일 칸에 이름이 보이게 (change는 보내지 않는다 — 여기서 직접 넣는다)
      if (!(await setSlotFile(i, f))) $(`snaprefFile${i}`).value = "";
    }
    await applyIfIdle();
  })();
  return true;
}

// 묶음 안 어디든(상자 · 파일 칸 · 선택) 포커스가 있으면 붙여넣기를 받는다 — 포커스가 있는 칸에 넣는다. 프롬프트 칸의 붙여넣기는 여기로 오지 않는다.
function onPaste(e) {
  e.preventDefault();
  const row = e.target.closest?.(".snapref-row");
  if (!pickSnaprefFile(e.clipboardData?.files ?? [], row ? Number(row.dataset.slot) : null)) log($t("snaprefUi.noClipboardImage"), "err");
}

async function onClear(i) {
  setReference(i, null);
  files[i] = null;
  clearSnaprefCache();
  $(`snaprefFile${i}`).value = "";
  $(`snaprefThumb${i}`).hidden = true;
  $(`snaprefThumb${i}`).removeAttribute("src");
  if (thumbUrls[i]) URL.revokeObjectURL(thumbUrls[i]);
  thumbUrls[i] = null;
  await applyIfIdle();
}

// 참조 크기 · 단색 배경 빼기(비용 줄이기 — snapref.js). 설정으로 저장한다. 크기를 바꾸면 넣어 둔 참조를 그 크기로 다시 줄인다(다음 생성 때 레퍼런스 패스를 다시 돈다).
function initCostOptions() {
  snap.megapixels = Number(settings.snaprefMp) || 1;
  snap.trimBg = !!settings.snaprefTrimBg;
  $("snaprefMp").value = String(snap.megapixels);
  $("snaprefTrim").checked = snap.trimBg;
  $("snaprefMp").addEventListener("change", async (e) => {
    snap.megapixels = settings.snaprefMp = Number(e.target.value) || 1;
    saveSettings();
    for (const i of SLOTS) if (files[i]) await setSlotFile(i, files[i]);
    refresh();
  });
  $("snaprefTrim").addEventListener("change", (e) => {
    snap.trimBg = settings.snaprefTrimBg = e.target.checked;
    saveSettings();
    refresh();
  });
}

// 어댑터에 있는 모드로 선택지를 맞춘다(HTML에는 어느 어댑터에나 있는 cs · char만 있다)
async function fillModes() {
  try {
    const info = await adapterInfo();
    for (const i of SLOTS) {
      const sel = $(`snaprefMode${i}`);
      for (const m of info.modes) if (!NOT_A_CHOICE.has(m) && ![...sel.options].some((o) => o.value === m)) sel.add(new Option(MODE_LABEL[m] ?? m, m));
    }
    $("snaprefDuoRow").hidden = !(info.modes.includes("duo") && Object.values(info.branches ?? {}).some((b) => b.modes.includes("duo")));
  } catch (e) {
    console.warn(e);
  }
}

function initSnaprefUI() {
  if (!snaprefAvailable()) return; // 이 배포에는 SnapRef 파일이 없다 — 묶음을 숨긴 채로 둔다
  $("nxSnapref").hidden = false;
  for (const i of SLOTS) {
    $(`snaprefFile${i}`).addEventListener("change", (e) => onFile(i, e));
    $(`snaprefMode${i}`).addEventListener("change", (e) => {
      snap.slots[i].mode = e.target.value;
      refresh();
    });
    $(`btnSnaprefClear${i}`).addEventListener("click", () => onClear(i));
  }
  $("nxSnapref").addEventListener("paste", onPaste);
  // 두 캐릭터를 켜고 끄면 표준 커널은 타깃용 그래프가 바뀐다(_srT ↔ _srTd) — 참조처럼 한가하면 바로 다시 올린다
  $("snaprefDuo").addEventListener("change", async (e) => {
    snap.duo = e.target.checked;
    await applyIfIdle();
  });
  $("btnSnaprefApply").addEventListener("click", async () => {
    await loadAll(); // 생성 중이면 loadAll이 안내하고 그만둔다
    refresh();
  });
  // 모델을 올리거나 바꾸면, 고급 옵션을 바꾸면 '반영 필요' 표시를 다시 맞춘다
  document.addEventListener("anima:load-done", refresh);
  document.addEventListener("anima:model-restored", refresh); // 저VRAM 모드 · 참조 준비로 내린 모델이 돌아왔다 — 내린 동안 칸을 바꿨으면 여기서 드러난다
  $("modelSel").addEventListener("change", refresh);
  $("advDialog")?.addEventListener("close", refresh);
  initCostOptions();
  fillModes();
  refresh();
}

export { initSnaprefUI, isRefImage, pickSnaprefFile };

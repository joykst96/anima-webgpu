// 참조 이미지(SnapRef) 묶음의 화면 동작: 파일 고르기(선택 · 끌어다 놓기 · 붙여넣기) · 모드 · 지우기 · 모델에 반영
// 참조를 켜고 끄면 DiT 그래프가 달라진다(타깃용 ↔ 원래 그래프) — LoRA처럼 모델을 다시 올려야 적용된다.
// 한가할 때는 바로 다시 올리고, 생성 중이면 "모델에 반영" 버튼을 남겨 둔다.
// WebNN으로 올린 모델은 다시 올릴 것이 없다 — 참조를 쓰는 장을 시작할 때 세션을 맞춰 만든다(snapref.js webnnSessionForJob).
import { $, log } from "./dom.js";
import { ditNeedsReload, ditSessions, loadAll } from "./loader.js";
import { queueBusy } from "./queue-state.js";
import { clearSnaprefCache, setSnaprefImage } from "./snapref.js";
import { snap, snaprefAvailable } from "./snapref-state.js";

let thumbUrl = null;

// 지금 올라간 모델이 참조 설정과 맞지 않는가 (올라간 모델이 없으면 다음 로드 때 알아서 맞는다)
const needsReload = () => {
  const d = ditSessions[$("modelSel").value];
  return !!d && ditNeedsReload(d);
};

function refresh() {
  const img = snap.image,
    pending = needsReload();
  $("btnSnaprefClear").disabled = !img;
  $("btnSnaprefApply").disabled = !pending;
  $("nxSnaprefSum").textContent = [img ? img.name || "1장" : "없음", pending ? "반영 필요" : ""].filter(Boolean).join(" · ");
  $("nxSnapref").classList.toggle("nx-warn", pending);
  let stat = "";
  if (img) {
    stat = `${img.width}×${img.height}로 씀 (토큰 ${(img.width / 16) * (img.height / 16)})`;
    if (pending) stat += " · 모델을 다시 올려야 적용됩니다";
  }
  $("snaprefStat").textContent = stat;
}

// 모델이 올라와 있고 한가하면 바로 다시 올린다. 생성 중이면 버튼으로 남긴다.
async function applyIfIdle() {
  refresh();
  if (!needsReload() || queueBusy()) return;
  await loadAll();
  refresh();
}

async function onFile(e) {
  const f = e.target.files[0];
  if (!f) return;
  try {
    const img = await setSnaprefImage(f);
    snap.enabled = true;
    if (thumbUrl) URL.revokeObjectURL(thumbUrl);
    thumbUrl = URL.createObjectURL(f);
    $("snaprefThumb").src = thumbUrl;
    $("snaprefThumb").hidden = false;
    log(`참조 이미지: ${f.name} (${img.srcWidth}×${img.srcHeight} → ${img.width}×${img.height})`, "dim");
  } catch (err) {
    console.error(err);
    log("참조 이미지를 읽지 못함: " + err.message, "err");
    e.target.value = "";
    return;
  }
  await applyIfIdle();
}

// 끌어다 놓거나 붙여넣은 것 중 첫 이미지를 파일 칸에 넣는다 — 그다음은 직접 고른 것과 같다(change → onFile). 이미지가 없으면 false.
const isRefImage = (f) => ["image/png", "image/jpeg", "image/webp"].includes(f.type);
function pickSnaprefFile(files) {
  const f = [...files].find(isRefImage);
  if (!f) return false;
  const dt = new DataTransfer();
  dt.items.add(f);
  $("snaprefFile").files = dt.files;
  $("snaprefFile").dispatchEvent(new Event("change", { bubbles: true }));
  return true;
}

// 묶음 안 어디든(상자 · 파일 칸 · 선택) 포커스가 있으면 붙여넣기를 받는다. 프롬프트 칸의 붙여넣기는 여기로 오지 않는다.
function onPaste(e) {
  e.preventDefault();
  if (!pickSnaprefFile(e.clipboardData?.files ?? [])) log("참조 이미지: 클립보드에 PNG · JPEG · WebP 이미지가 없습니다", "err");
}

async function onClear() {
  await setSnaprefImage(null);
  snap.enabled = false;
  clearSnaprefCache();
  $("snaprefFile").value = "";
  $("snaprefThumb").hidden = true;
  $("snaprefThumb").removeAttribute("src");
  if (thumbUrl) URL.revokeObjectURL(thumbUrl);
  thumbUrl = null;
  await applyIfIdle();
}

function initSnaprefUI() {
  if (!snaprefAvailable()) return; // 이 배포에는 SnapRef 파일이 없다 — 묶음을 숨긴 채로 둔다
  $("nxSnapref").hidden = false;
  $("snaprefFile").addEventListener("change", onFile);
  $("nxSnapref").addEventListener("paste", onPaste);
  $("snaprefMode").addEventListener("change", (e) => {
    snap.mode = e.target.value;
    refresh();
  });
  $("btnSnaprefClear").addEventListener("click", onClear);
  $("btnSnaprefApply").addEventListener("click", async () => {
    await loadAll(); // 생성 중이면 loadAll이 안내하고 그만둔다
    refresh();
  });
  // 모델을 올리거나 바꾸면, 고급 옵션을 바꾸면 '반영 필요' 표시를 다시 맞춘다
  document.addEventListener("anima:load-done", refresh);
  $("modelSel").addEventListener("change", refresh);
  $("advDialog")?.addEventListener("close", refresh);
  refresh();
}

export { initSnaprefUI, isRefImage, pickSnaprefFile };

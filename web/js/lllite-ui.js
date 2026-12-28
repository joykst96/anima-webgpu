// 구도 제어(LLLite) 묶음의 화면 동작: 칸 셋(그림 · 깊이 · 포즈) — 파일 고르기 · 전처리 · 세기 · 적용할 스텝 · 조건 그림 미리보기, 포즈 편집 창.
// 칸을 처음 켜면 모델을 다시 올려야 한다(그래프에 모듈을 끼운다 — graph-parts.js withLllite). 한가하면 바로, 생성 중이면 끝난 뒤에 올린다(실패하면 "모델에 반영" 버튼으로 다시).
// 전처리 · 세기 · 그림을 바꾸거나 칸을 끄는 것은 다시 올리지 않는다. WebNN은 장을 시작할 때 세션을 맞춰 만든다(snapref.js webnnSessionForJob).
import { $t } from "./i18n.js";
import { $, log } from "./dom.js";
import { conditionMap, ditSessions, imageSource, loadAll, loadState, sceneSource, syncEngine } from "./engine.js";
import { LLLITE_SLOTS, SLOT_LABEL, isActive, ll, llliteAvailable, stepRange } from "./lllite-state.js";
import { DEFAULT_CAMERA, defaultScene } from "./pose3d.js";
import { Pose2DEditor } from "./pose2d-editor.js";
import { Pose3DEditor } from "./pose3d-editor.js";
import { liftPeople, openposeFile } from "./pose3d-source.js";
import { planPreload, preloadSettled } from "./preload.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload } from "./reload.js";

const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];
const isImage = (f) => IMAGE_TYPES.includes(f.type);
const SCENE_KEY = "anima.pose3d"; // 마지막에 쓴 3D 포즈 장면
const el = (id, name) => $(`lll${name}_${id}`);
const steps = () => Math.max(1, Math.round(Number($("steps").value)) || 1);
const size = () => ({ W: Number($("width").value) || 1024, H: Number($("height").value) || 1024 });

const needsReload = () => {
  const d = ditSessions[$("modelSel").value];
  return !!d && ditNeedsReload(d);
};

function refresh() {
  syncEngine(); // 바뀐 칸을 엔진에 알린다
  planPreload();
  const on = LLLITE_SLOTS.filter(isActive),
    pending = on.length > 0 && needsReload();
  for (const id of LLLITE_SLOTS) {
    const s = ll[id],
      has = !!s.source;
    $(`lllSlot_${id}`).classList.toggle("is-off", has && !s.on);
    el(id, "On").disabled = !has;
    el(id, "On").checked = has && s.on;
    el(id, "Body").hidden = !has;
    el(id, "Clear").hidden = !has;
    el(id, "StrengthOut").textContent = Number(s.strength).toFixed(2);
    // 비율로 들고 있으므로 스텝 수를 바꾸면(Turbo ↔ 베이스) 칸의 스텝 번호도 따라 바뀐다
    const n = steps(),
      { to } = stepRange(s, n);
    el(id, "End").max = n;
    el(id, "End").value = to;
    el(id, "EndOut").textContent = to >= n ? $t("llliteUi.allSteps", { n }) : $t("llliteUi.firstOfSteps", { to, n });
  }
  $("btnLllApply").disabled = !pending;
  $("nxLlliteSum").textContent = [on.map((id) => SLOT_LABEL[id]).join(" · ") || $t("llliteUi.none"), pending ? $t("llliteUi.notApplied") : ""].filter(Boolean).join(" · ");
  $("nxLllite").classList.toggle("nx-warn", pending);
  $("lllStat").textContent = [pending ? queueBusy() ? $t("llliteUi.appliesAfterGeneration") : $t("llliteUi.reloadToApply") : "", on.length > 1 ? $t("llliteUi.multiSlotWarning") : ""].filter(Boolean).join(" · ");
}
let retry = 0;
async function applyIfIdle() {
  clearTimeout(retry);
  refresh();
  if (!LLLITE_SLOTS.some(isActive)) return;
  // 생성이 끝나면 반영한다. needsReload()보다 먼저 본다 — 저VRAM 모드나 참조 준비로 모델을 내린 동안에는 비교할 세션이 없어 거짓이 나온다
  await preloadSettled();
  clearTimeout(retry);
  if (queueBusy() || loadState.loading) return void (retry = setTimeout(applyIfIdle, 1000));
  if (!needsReload()) return refresh();
  await loadAll();
  refresh();
}

// 조건 그림을 캔버스에 (미리보기)
function drawRgb(canvas, rgb, W, H) {
  canvas.width = W;
  canvas.height = H;
  const cx = canvas.getContext("2d"),
    im = cx.createImageData(W, H);
  for (let i = 0; i < W * H; i++) {
    im.data[i * 4] = rgb[i * 3];
    im.data[i * 4 + 1] = rgb[i * 3 + 1];
    im.data[i * 4 + 2] = rgb[i * 3 + 2];
    im.data[i * 4 + 3] = 255;
  }
  cx.putImageData(im, 0, 0);
}

// ── 조건 그림 미리보기 ── 깊이 추정은 GPU를 쓰므로 생성 · 로드 중에는 기다린다
const timers = {};
function preview(id, delay = 0) {
  clearTimeout(timers[id]);
  return new Promise((done) => {
    timers[id] = setTimeout(async () => {
      const s = ll[id],
        src = s.source,
        note = el(id, "Note");
      if (!src) return done();
      const gpu = s.kind === "depth";
      if (gpu && (queueBusy() || loadState.loading)) {
        note.textContent = $t("llliteUi.depthWaiting");
        done();
        return preview(id, 1000);
      }
      const { W, H } = size();
      if (gpu) note.textContent = $t("llliteUi.depthMaking");
      try {
        const rgb = await conditionMap(src, s.kind, W, H, (f) => gpu && (note.textContent = $t("llliteUi.depthDownloading", { v: (f * 100) | 0 })));
        if (s.source === src) {
          drawRgb(el(id, "Canvas"), rgb, W, H);
          note.textContent = id === "depth" ? $t("llliteUi.poseTagTip") : "";
        }
      } catch (e) {
        console.error(e);
        note.textContent = $t("llliteUi.conditionFailed");
        log($t("llliteUi.slotConditionFailed", { v: SLOT_LABEL[id], error: e.message }), "err");
      }
      done();
    }, delay);
  });
}

async function setSource(id, source) {
  ll[id].source = source;
  ll[id].on = true;
  el(id, "Name").textContent = source.name;
  $("nxLllite").open = true;
  refresh();
  await preview(id);
  if (ll[id].source === source) await applyIfIdle();
}
function clearSlot(id) {
  ll[id].source = null;
  clearTimeout(timers[id]);
  if ($(`lllFile_${id}`)) $(`lllFile_${id}`).value = "";
  el(id, "Name").textContent = "";
  refresh();
}
// 칸에 그림 파일을 넣는다. 포즈 칸은 OpenPose 그림을 읽어 3D 몸으로 세운다
async function setFile(id, f) {
  try {
    if (id !== "pose") return await setSource(id, await imageSource(f));
    const { people, W, H } = await openposeFile(f);
    await usePose(await liftPeople(people, W, H, "female"), f.name);
  } catch (e) {
    console.error(e);
    log($t("llliteUi.slotReadFailed", { v: SLOT_LABEL[id], name: f.name, error: e.message }), "err");
  }
}
// 끌어다 놓거나 붙여넣은 것 중 첫 그림을 칸에 넣는다. 그림이 없으면 false
function pickLlliteFile(files, id) {
  const f = [...files].find(isImage);
  if (!f) return false;
  setFile(id, f);
  return true;
}

// ── 포즈 편집 창 ──
let ed3 = null,
  ed2 = null,
  lifted = ""; // 마지막으로 3D로 바꾼(또는 창을 열 때의) 2D 관절 — 그 뒤 고친 것이 있는지 본다
async function usePose(scene, name = $t("llliteUi.pose3dName")) {
  try {
    localStorage.setItem(SCENE_KEY, JSON.stringify(scene));
  } catch {} // 저장하지 못해도 이번에는 쓸 수 있다
  await setSource("pose", await sceneSource(scene, name));
}
function savedScene() {
  try {
    const s = JSON.parse(localStorage.getItem(SCENE_KEY));
    if (Array.isArray(s?.people) && s.camera) return s;
  } catch {}
  return null;
}
function showTab(tab) {
  for (const t of ["3d", "2d"]) {
    $(`poseTab${t}`).setAttribute("aria-pressed", String(t === tab));
    $(`posePane${t}`).hidden = t !== tab;
  }
  if (tab === "3d") ed3?.layout();
  else ed2?.draw();
}
const parts = (prefix, names) => Object.fromEntries(names.map((n) => [n, $(`${prefix}_${n}`)]));
async function openPose() {
  const { W, H } = size(),
    msg = $("poseMsg");
  ed3 ??= new Pose3DEditor(parts("p3", ["stage", "undo", "mode", "reset", "mirror", "view", "body", "add", "del", "fov", "info"]));
  ed2 ??= new Pose2DEditor(parts("p2", ["stage", "body", "add", "del", "bigger", "smaller", "undo", "redo", "reset", "bg", "bgFile", "bgClear", "bgOpacity", "info"]));
  msg.textContent = "";
  $("poseDialog").showModal();
  showTab("3d");
  ed2.setSize(W, H);
  lifted = ed2.snapshot();
  $("btnPoseOk").disabled = true;
  try {
    if (!ed3.renderer) msg.textContent = $t("llliteUi.preparing3d");
    await ed3.init();
    ed3.setScene(ll.pose.source?.scene ?? savedScene() ?? defaultScene(W, H));
    ed3.setSize(W, H);
    msg.textContent = "";
    $("btnPoseOk").disabled = false;
  } catch (e) {
    console.error(e);
    msg.textContent = $t("llliteUi.editorOpenFailed", { error: e.message });
  }
}
// 2D 관절을 3D 몸으로 세운다. 못 하면 까닭을 보이고 false
async function liftToEditor() {
  const msg = $("poseMsg");
  try {
    const scene = await liftPeople(ed2.getPeople(), ed2.W, ed2.H, $("p2_body").value);
    ed3.setScene(scene, { undo: true });
    lifted = ed2.snapshot();
    msg.textContent = "";
    showTab("3d");
    return true;
  } catch (e) {
    msg.textContent = $t("llliteUi.liftFailed", { error: e.message });
    return false;
  }
}
function initPose() {
  $("btnPoseEdit").addEventListener("click", openPose);
  $("poseTab3d").onclick = () => showTab("3d");
  $("poseTab2d").onclick = () => showTab("2d");
  $("btnPoseLift").onclick = liftToEditor;
  $("btnPoseCancel").onclick = () => $("poseDialog").close();
  $("btnPoseOk").onclick = async () => {
    // 2D 화면에서 관절을 고치고 바로 누르면 그 관절을 쓴다. 고친 것이 없으면 3D 자세 그대로
    if (!$("posePane2d").hidden && ed2.snapshot() !== lifted && !(await liftToEditor())) return;
    const scene = ed3.getScene();
    if (!scene.people.length) return void ($("poseMsg").textContent = $t("llliteUi.noPeople"));
    $("poseDialog").close();
    $("lllFile_pose").value = "";
    usePose({ ...scene, home_camera: scene.home_camera ?? structuredClone(DEFAULT_CAMERA) });
  };
  $("p2_open").onclick = () => $("p2_openFile").click();
  $("p2_openFile").onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (!f) return;
    try {
      const { people, W, H } = await openposeFile(f);
      ed2.setPeople(people, W, H);
      $("poseMsg").textContent = "";
    } catch (err) {
      $("poseMsg").textContent = err.message;
    }
  };
}

function initSlot(id) {
  const s = ll[id];
  el(id, "On").addEventListener("change", (e) => {
    s.on = e.target.checked;
    applyIfIdle();
  });
  el(id, "Clear").addEventListener("click", () => clearSlot(id));
  $(`lllFile_${id}`).addEventListener("change", (e) => e.target.files[0] && setFile(id, e.target.files[0]));
  el(id, "Strength").addEventListener("input", (e) => {
    s.strength = Number(e.target.value);
    refresh();
  });
  el(id, "End").addEventListener("input", (e) => {
    s.end = Number(e.target.value) / steps();
    refresh();
  });
  el(id, "Kind")?.addEventListener("change", (e) => {
    s.kind = e.target.value;
    preview(id);
  });
  $(`lllSlot_${id}`).addEventListener("paste", (e) => {
    e.preventDefault();
    if (!pickLlliteFile(e.clipboardData?.files ?? [], id)) log($t("llliteUi.noClipboardImage"), "err");
  });
}

function initLlliteUI() {
  if (!llliteAvailable()) return; // 이 배포에는 LLLite 파일이 없다 — 묶음을 숨긴 채로 둔다
  $("nxLllite").hidden = false;
  LLLITE_SLOTS.forEach(initSlot);
  initPose();
  $("btnLllApply").addEventListener("click", async () => {
    await loadAll(); // 생성 중이면 loadAll이 안내하고 그만둔다
    refresh();
  });
  // 생성 크기를 바꾸면 조건 그림도 그 크기로 다시 만든다
  let last = "";
  const resized = () => {
    const { W, H } = size();
    if (last === (last = `${W}x${H}`)) return;
    for (const id of LLLITE_SLOTS) if (ll[id].source) preview(id, 400);
  };
  resized();
  for (const id of ["width", "height"]) for (const ev of ["input", "change"]) $(id).addEventListener(ev, resized);
  // 스텝 수가 바뀌면 적용 슬라이더의 범위도 바꾼다. 모델을 바꾸면 스텝이 이벤트 없이 바뀌므로(model-ui.js · custom-ui.js) 그 처리가 끝난 뒤에 읽는다
  const soon = () => setTimeout(refresh);
  for (const id of ["steps", "cfg"]) for (const ev of ["input", "change"]) $(id).addEventListener(ev, soon);
  document.addEventListener("anima:load-done", refresh);
  $("modelSel").addEventListener("change", soon);
  $("advDialog")?.addEventListener("close", refresh);
  refresh();
}

export { initLlliteUI, pickLlliteFile };

// 인페인트 편집 화면: 그림 자리(.nx-stage)에서 바로 다시 그릴 곳을 칠하고(영역) 색을 그린다(펜). 빈 캔버스에 대충 그려 전체를 맡기는 스케치도 여기서 한다.
// 엔진은 부르지 않는다. 생성할 때 inpaintValue()가 { image, mask, denoise, grow }를 돌려주는 데까지만 한다. 물건을 찾는 모델도 setObjectPicker()로 받은 함수만 부른다.
//   image  PNG Blob — 펜 그림까지 합친 그림. 크기는 16의 배수, 짧은 변 384 이상, 긴 변 2048 이하. 다시 그릴 곳 밖은 원본과 화소까지 같다
//   mask   PNG Blob — 같은 크기. 흰색 = 다시 그릴 곳(영역 + 펜으로 그린 곳), 검정 = 그대로 둘 곳. 스케치는 전부 흰색
//   denoise 0보다 크고 1 이하
//   grow   0~64 정수 — 엔진이 마스크를 이만큼(화소) 넓힌다. mask는 넓히지 않은 그대로다. 스케치는 0
//   before PNG Blob — 결과와 견줄 원본(compare.js). 펜으로 그리기 전 그림이고, 스케치는 그린 것 자체다
// 바뀔 때마다 anima:inpaint-change { active, image: 그림의 번호(영역만 바뀌면 그대로), drawn: 펜으로 그렸는가 }를 알린다 — inpaint-link.js가 그림을 미리 준비한다(inpaintDraft)
// 상태 둘: 편집 중인가(body.ip-on — 생성이 인페인트가 된다) · 편집 화면이 보이는가(.nx-stage.ip-editing — 아니면 결과 그림이 보인다)
import { $t } from "./i18n.js";
import { $, askDialog, log } from "./dom.js";
import { queueBusy } from "./queue-state.js";

const SIDE_MIN = 384,
  SIDE_MAX = 2048,
  FILE_AREA = 1280 * 1280; // 외부 그림은 이 넓이까지 줄인다 — 크기 프리셋에서 가장 큰 것
const DENOISE = { region: 1, pen: 0.6, sketch: 0.8 }; // 출발값. 슬라이더를 직접 움직이면 그 값을 지킨다
const REGION_COLOR = "#ff2fa0", // 그림 위에 얹는 영역 표시(화면에만 보인다)
  REGION_ALPHA = 0.45;
const EDGE_ALPHA = 0.2; // 넓힌 띠. 바깥 테두리는 REGION_ALPHA보다 조금 진하게
const SAME_SPOT = 8; // 화면에서 이만큼(px) 안을 다시 클릭하면 같은 자리로 본다
const PEN_MIN = 8; // 펜의 알파(0~255)가 이보다 옅으면 지워진 것으로 본다 — 지우개 가장자리의 찌꺼기
const UNDO_LIMIT = 60,
  UNDO_PIXELS = 48e6; // 되돌리기에 쥐고 있을 화소 수(약 190MB)
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];
const RECENT = 3;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
function layer(W, H) {
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  return c;
}
const ctx = (c) => c.getContext("2d", { willReadFrequently: true });
const pixels = (c) => ctx(c).getImageData(0, 0, c.width, c.height);

const ed = {
  on: false, // 편집 중
  sketch: false, // 빈 캔버스에서 시작했다 → 전체를 다시 그린다
  W: 0,
  H: 0,
  src: null, // 원본
  region: null, // 영역 (REGION_COLOR로 칠한 투명 바탕)
  pen: null, // 펜 그림 (투명 바탕)
  hasRegion: false,
  hasPen: false,
  undo: [], // 한 번에 바뀐 조각들 [{ name, x, y, canvas }]
  redo: [],
  tool: "region", // region · object · pen · erase
  target: "region", // 지우개가 지울 것: region · pen
  size: { region: 90, pen: 24, erase: 70 },
  color: "#3259be",
  recent: ["#cd1e2d", "#fae6d2", "#23202a"],
  picking: false, // 스포이트 버튼을 눌렀다
  denoise: DENOISE.region,
  denoiseTouched: false,
  grow: 16,
  rev: 0, // 무엇이든 바뀔 때마다 는다
  imageRev: 0, // 그림(원본 + 펜)이 바뀔 때만 는다 — 영역만 바뀌면 물건 찾는 쪽이 그림을 다시 읽지 않아도 된다
};
const view = { scale: 1, x: 0, y: 0, fitted: true, cursor: null, alt: false, space: false };
let act = null, // 끌고 있는 것: { pan } 또는 { last, before, box }
  previewing = false, // 결과 캔버스에 생성 중 미리보기가 떠 있다
  hasResult = false, // 결과 캔버스에 완성된 그림이 있다
  waitQueue = false; // 생성을 눌렀다 — 큐에 들어가면 결과를 보여 준다

const isEditing = () => $("ipBox").parentElement.classList.contains("ip-editing");
const isPainted = () => ed.on && (ed.hasPen || (!ed.sketch && ed.hasRegion));

// ───────── 편집 시작 · 끝 ─────────
// 그림을 쓸 수 있는 크기로 맞춘다. 이미 맞으면 화소를 그대로 옮긴다
function fitSize(w, h, maxArea) {
  const ok = (v) => v % 16 === 0 && v >= SIDE_MIN && v <= SIDE_MAX;
  if (ok(w) && ok(h) && w * h <= maxArea) return [w, h];
  const k = Math.max(Math.min(1, Math.sqrt(maxArea / (w * h)), SIDE_MAX / Math.max(w, h)), SIDE_MIN / Math.min(w, h)),
    side = (v) => clamp(Math.floor((v * k) / 16 + 1e-6) * 16, SIDE_MIN, SIDE_MAX);
  return [side(w), side(h)];
}
function open(source, w, h, { maxArea = Infinity, sketch = false } = {}) {
  const [W, H] = fitSize(w, h, maxArea),
    src = layer(W, H),
    x = ctx(src);
  x.fillStyle = "#fff"; // 투명한 곳 · 빈 캔버스의 바탕
  x.fillRect(0, 0, W, H);
  if (source) {
    // 16의 배수로 맞추느라 남는 가장자리는 양쪽에서 똑같이 자른다
    const s = Math.max(W / w, H / h);
    x.imageSmoothingQuality = "high";
    if (s === 1 && W === w && H === h) x.drawImage(source, 0, 0);
    else x.drawImage(source, (W - w * s) / 2, (H - h * s) / 2, w * s, h * s);
  }
  Object.assign(ed, { on: true, sketch, W, H, src, region: layer(W, H), pen: layer(W, H), undo: [], redo: [], picking: false, denoiseTouched: false });
  ed.tool = sketch ? "pen" : "region";
  ed.target = ed.tool;
  view.fitted = true;
  act = null;
  changed(true);
  show(true);
}
function close() {
  Object.assign(ed, { on: false, src: null, region: null, pen: null, undo: [], redo: [], hasRegion: false, hasPen: false });
  ed.rev++;
  ed.imageRev++;
  made = edge = null;
  dropJob();
  show(false);
  document.dispatchEvent(new CustomEvent("anima:inpaint-change", { detail: { active: false } }));
}
// 칠한 것이 있으면 새 그림을 열기 전에 묻는다
const mayReplace = async () => !isPainted() || (await askDialog($("ipDialog"), $("btnIpOk"), $("btnIpCancel")));

async function openFile(file) {
  if (!IMAGE_TYPES.includes(file?.type)) return void log($t("inpaintEditor.notImage"), "err");
  let bm;
  try {
    bm = await createImageBitmap(file);
  } catch (e) {
    console.error(e);
    return void log($t("inpaintEditor.readFailed", { name: file.name, error: e.message }), "err");
  }
  if (await mayReplace()) {
    open(bm, bm.width, bm.height, { maxArea: FILE_AREA });
    if (ed.W !== bm.width || ed.H !== bm.height) log($t("inpaintEditor.resized", { w: bm.width, h: bm.height, W: ed.W, H: ed.H }), "dim");
  }
  bm.close();
}
async function openSketch() {
  if (!(await mayReplace())) return;
  open(null, Number($("width").value) || 1024, Number($("height").value) || 1024, { sketch: true });
}
// 지금 보이는 결과 그림을 고친다. 보이는 그림이 없으면 파일을 고른다
function openShown() {
  const cv = $("canvas");
  if (hasResult && !previewing) open(cv, cv.width, cv.height);
  else $("ipFile").click();
}

// ───────── 칠하기 ─────────
const targetLayer = () => (ed.tool === "erase" ? ed.target : ed.tool);
function strokeLine(from, to) {
  const x = ctx(ed[targetLayer()]),
    r = ed.size[ed.tool] / 2 + 2,
    b = act.box;
  x.save();
  x.globalCompositeOperation = ed.tool === "erase" ? "destination-out" : "source-over";
  x.strokeStyle = ed.tool === "pen" ? ed.color : REGION_COLOR;
  x.lineCap = x.lineJoin = "round";
  x.lineWidth = ed.size[ed.tool];
  x.beginPath();
  x.moveTo(...from);
  x.lineTo(to[0] + (from[0] === to[0] && from[1] === to[1] ? 0.01 : 0), to[1]); // 길이가 0이면 점이 찍히지 않는다
  x.stroke();
  x.restore();
  for (const [px, py] of [from, to]) {
    b[0] = Math.min(b[0], px - r);
    b[1] = Math.min(b[1], py - r);
    b[2] = Math.max(b[2], px + r);
    b[3] = Math.max(b[3], py + r);
  }
}
function copyOf(c, x = 0, y = 0, w = c.width, h = c.height) {
  const out = layer(w, h);
  ctx(out).drawImage(c, x, y, w, h, 0, 0, w, h);
  return out;
}
function remember(patches) {
  ed.undo.push(patches);
  ed.redo = [];
  const cost = (p) => p.reduce((n, { canvas }) => n + canvas.width * canvas.height, 0);
  let total = ed.undo.reduce((n, p) => n + cost(p), 0);
  while (ed.undo.length > UNDO_LIMIT || (total > UNDO_PIXELS && ed.undo.length > 1)) total -= cost(ed.undo.shift());
}
function endStroke() {
  const { before, box, name } = act;
  act = null;
  const x = Math.floor(clamp(box[0], 0, ed.W)),
    y = Math.floor(clamp(box[1], 0, ed.H)),
    w = Math.ceil(clamp(box[2], 0, ed.W)) - x,
    h = Math.ceil(clamp(box[3], 0, ed.H)) - y;
  if (w <= 0 || h <= 0) return; // 그림 밖에만 그었다
  remember([{ name, x, y, canvas: copyOf(before, x, y, w, h) }]);
  changed(name === "pen");
}
function step(from, to) {
  if (act || !from.length) return;
  const patches = from.pop();
  to.push(
    patches.map(({ name, x, y, canvas }) => {
      const now = copyOf(ed[name], x, y, canvas.width, canvas.height),
        c = ctx(ed[name]);
      c.clearRect(x, y, canvas.width, canvas.height);
      c.drawImage(canvas, x, y);
      return { name, x, y, canvas: now };
    }),
  );
  changed(patches.some((p) => p.name === "pen"));
}
const undo = () => step(ed.undo, ed.redo);
const redo = () => step(ed.redo, ed.undo);
function clearAll() {
  if (act || !(ed.hasPen || ed.hasRegion)) return;
  remember(["region", "pen"].map((name) => ({ name, x: 0, y: 0, canvas: copyOf(ed[name]) })));
  for (const name of ["region", "pen"]) ctx(ed[name]).clearRect(0, 0, ed.W, ed.H);
  changed(ed.hasPen);
}
// 알파가 min 이상인 화소가 있는가
function hasInk(c, min) {
  const { data } = pixels(c);
  for (let i = 3; i < data.length; i += 4) if (data[i] >= min) return true;
  return false;
}
function changed(imageToo) {
  ed.rev++;
  note = "";
  if (imageToo) {
    ed.imageRev++;
    dropJob(); // 바뀌기 전 그림에서 찾은 것은 버린다
  }
  ed.hasRegion = hasInk(ed.region, 128);
  ed.hasPen = hasInk(ed.pen, PEN_MIN);
  if (!ed.denoiseTouched) ed.denoise = ed.sketch ? DENOISE.sketch : ed.hasPen ? DENOISE.pen : DENOISE.region;
  sync();
  drawThumb();
  document.dispatchEvent(new CustomEvent("anima:inpaint-change", { detail: { active: true, image: ed.imageRev, drawn: ed.hasPen } }));
}

function setTool(tool) {
  if (tool === "object" ? !canPick() : ed.sketch && tool === "region") return;
  note = "";
  if (job?.error) dropJob();
  // 지우개로 바꾸면 방금 쓰던 도구가 칠한 것을 지운다. 지우개인 채로 다시 고르면 지울 것이 바뀐다
  if (tool === "erase") ed.target = ed.sketch ? "pen" : ed.tool === "object" ? "region" : ed.tool !== "erase" ? ed.tool : ed.target === "region" ? "pen" : "region";
  ed.tool = tool;
  ed.picking = false;
  sync();
}
function setColor(color) {
  if (color !== ed.color) ed.recent = [ed.color, ...ed.recent.filter((c) => c !== ed.color && c !== color)].slice(0, RECENT);
  ed.color = color;
  ed.tool = "pen";
  ed.picking = false;
  sync();
}
function pickColor([px, py]) {
  const x = Math.floor(px),
    y = Math.floor(py);
  if (x < 0 || y < 0 || x >= ed.W || y >= ed.H) return;
  const one = ctx(layer(1, 1));
  one.drawImage(ed.src, -x, -y);
  one.drawImage(ed.pen, -x, -y);
  setColor("#" + [...one.getImageData(0, 0, 1, 1).data.slice(0, 3)].map((v) => v.toString(16).padStart(2, "0")).join(""));
}
function setDenoise(v) {
  ed.denoise = clamp(Number(v), 0.05, 1);
  ed.denoiseTouched = true;
  sync();
}

// ───────── 물건 선택: 클릭한 자리의 물건을 영역에 더한다 ─────────
// 한 점으로는 눈인지 얼굴인지 사람 전체인지 알 수 없어 후보가 여럿 온다 → 같은 자리를 다시 클릭하면 다음 크기로 바꾼다
let picker = null, // setObjectPicker로 받은 함수
  calling = Promise.resolve(), // 앞 호출이 끝나는 때 — 함수는 한 번에 하나만 부른다
  progress = null, // 지금 도는 호출이 알려 온 { stage, fraction }
  job = null, // 기다리는 클릭 { x, y, stop, error }
  found = null, // 방금 잡은 것 { x, y, masks, at, base, rev }
  pickedOnce = false, // 모델을 이미 받았다 — 내려받는다는 안내를 그만한다
  note = ""; // 안내 자리에 잠깐 보일 말
const canPick = () => !!picker && !ed.sketch;
// fn({ image, rev, x, y, signal }, onProgress) → { masks, best }. 넣기 전에는 도구가 보이지 않는다
function setObjectPicker(fn) {
  picker = fn ?? null;
  if (!picker) {
    dropJob();
    if (ed.tool === "object") ed.tool = "region";
  }
  sync();
}
// 늦게 온 결과를 버린다. stop: 받던 것도 그만 받는다(취소 버튼)
function dropJob(stop) {
  const was = job;
  job = null;
  if (stop) was?.stop.abort();
  showJob();
  if (was) drawSoon();
}
async function pickObject([px, py]) {
  const x = Math.floor(px),
    y = Math.floor(py);
  if (x < 0 || y < 0 || x >= ed.W || y >= ed.H || !canPick() || (job && !job.error)) return;
  note = "";
  if (found?.rev === ed.rev && Math.hypot(px - found.x, py - found.y) * view.scale <= SAME_SPOT) {
    if (!putObject(found.at + 1)) note = $t("inpaintEditor.objectAlready");
    return sync();
  }
  const mine = (job = { x, y, stop: new AbortController(), error: null }),
    fn = picker,
    before = calling;
  let done;
  calling = new Promise((ok) => (done = ok));
  found = null;
  showJob();
  sync();
  try {
    await before; // 버린 호출이 아직 돌고 있으면 그것이 끝난 뒤에
    if (job !== mine) return;
    progress = null;
    const { W, H, imageRev: rev } = ed,
      report = (p) => ((progress = p), showJob()),
      { masks, best } = await fn({ image: pixels(flatten()), rev, x, y, signal: mine.stop.signal }, report);
    pickedOnce = true;
    if (masks.some((m) => m.length !== W * H)) throw new Error(`mask ${masks.map((m) => m.length)} ≠ ${W}×${H}`);
    while (job === mine && act && !act.pan) await new Promise((ok) => setTimeout(ok, 30)); // 칠하던 획이 끝난 뒤에 더한다
    if (job !== mine) return;
    dropJob();
    const area = new Map(masks.map((m) => [m, m.reduce((n, v) => n + (v >= 128), 0)])),
      sorted = masks.filter((m) => area.get(m)).sort((a, b) => area.get(a) - area.get(b));
    found = { x: px, y: py, masks: sorted, base: copyOf(ed.region) };
    if (!sorted.length) note = $t("inpaintEditor.objectNone");
    else if (!putObject(Math.max(0, sorted.indexOf(masks[best])))) note = $t("inpaintEditor.objectAlready");
  } catch (e) {
    if (job !== mine) return;
    console.error(e);
    mine.error = e;
    log($t("inpaintEditor.objectFailed", { error: e.message }), "err");
  } finally {
    progress = null;
    done();
    showJob();
    sync();
  }
}
// at번째 후보로 바꾼다. 영역이 달라지지 않는 후보는 건너뛴다. 모두 그렇다면 false
function putObject(at) {
  const { base, masks } = found,
    { W, H } = ed,
    was = pixels(base).data,
    now = pixels(ed.region).data;
  for (let k = 0; k < masks.length; k++) {
    const i = (at + k) % masks.length,
      m = masks[i];
    let [x0, y0, x1, y1] = [W, H, -1, -1];
    for (let y = 0, n = 0; y < H; y++)
      for (let x = 0; x < W; x++, n++)
        if ((m[n] >= 128 || was[n * 4 + 3] >= 128) !== now[n * 4 + 3] >= 128) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          y1 = y;
        }
    if (y1 < 0) continue;
    const [w, h] = [x1 - x0 + 1, y1 - y0 + 1],
      add = layer(W, H),
      c = ctx(ed.region);
    remember([{ name: "region", x: x0, y: y0, canvas: copyOf(ed.region, x0, y0, w, h) }]);
    ctx(add).putImageData(tint(W, H, (n) => (m[n] >= 128 ? 255 : 0)), 0, 0);
    c.clearRect(x0, y0, w, h);
    c.drawImage(base, x0, y0, w, h, x0, y0, w, h);
    c.drawImage(add, x0, y0, w, h, x0, y0, w, h);
    found.at = i;
    found.rev = ed.rev + 1; // changed()가 올릴 값 — 그 뒤 다른 것이 바뀌면 같은 자리라도 새로 찾는다
    changed();
    return true;
  }
  return false;
}
// 그림 위의 알림: 받는 중 · 찾는 중 · 실패
function showJob() {
  const box = $("ipFind"),
    error = job?.error,
    fraction = progress?.fraction ?? null;
  box.hidden = !job;
  $("ipStage").classList.toggle("ip-waiting", !!job && !error);
  if (!job) return;
  box.classList.toggle("ip-failed", !!error);
  $("ipFindText").textContent = error
    ? $t("inpaintEditor.objectFailed", { error: error.message })
    : progress?.stage === "wait"
      ? $t("inpaintEditor.objectWait")
      : progress?.stage === "download"
        ? $t("inpaintEditor.objectDownload")
        : progress?.stage === "prepare"
          ? $t("inpaintEditor.objectPrepare")
          : $t("inpaintEditor.objectFinding");
  $("ipFindPercent").textContent = error || fraction === null ? "" : `${Math.round(fraction * 100)}%`;
  $("ipFindBar").parentElement.hidden = $("ipFindCancel").hidden = !!error;
  $("ipFindBar").parentElement.classList.toggle("nx-flow", fraction === null);
  $("ipFindBar").style.width = `${(fraction ?? 0) * 100}%`;
  $("ipFindRetry").hidden = $("ipFindClose").hidden = !error;
}

// ───────── 결과 ─────────
// 원본에 펜 그림을 합친 것
function flatten() {
  const flat = copyOf(ed.src);
  ctx(flat).drawImage(ed.pen, 0, 0);
  return flat;
}
function compose() {
  const { W, H, sketch } = ed,
    image = pixels(flatten()),
    mask = new ImageData(W, H),
    out = new Uint32Array(image.data.buffer),
    src = new Uint32Array(pixels(ed.src).data.buffer),
    m = new Uint32Array(mask.data.buffer),
    pen = pixels(ed.pen).data,
    region = pixels(ed.region).data;
  for (let i = 0; i < out.length; i++) {
    const drawn = pen[i * 4 + 3] >= PEN_MIN;
    if (!drawn) out[i] = src[i];
    m[i] = sketch || drawn || region[i * 4 + 3] >= 128 ? 0xffffffff : 0xff000000;
  }
  return [image, mask];
}
const toPng = (data) =>
  new Promise((ok, no) => {
    const c = layer(data.width, data.height);
    ctx(c).putImageData(data, 0, 0);
    c.toBlob((b) => (b ? ok(b) : no(new Error($t("gallery.toBlobFailed")))), "image/png");
  });
const beforePng = new WeakMap(); // 원본 캔버스 → PNG Blob의 Promise. 펜으로 그린 것을 고쳐 가며 여러 번 만들어도 원본은 하나다
function originalPng(src) {
  if (!beforePng.has(src)) beforePng.set(src, toPng(pixels(src)));
  return beforePng.get(src);
}
let made = null; // { rev, blobs } — 그림이 그대로면 같은 Blob을 다시 준다(엔진이 인코딩을 다시 하지 않게)
// 지금 편집한 것 { image, mask, denoise, grow, before }. 편집 중이 아니거나 칠한 것이 없으면 null. 부른 순간의 그림을 쓴다
async function inpaintValue() {
  if (!isPainted()) return null;
  const { denoise, rev } = ed,
    grow = ed.sketch ? 0 : ed.grow;
  if (made?.rev !== rev) made = { rev, blobs: Promise.all([...compose().map(toPng), !ed.sketch && ed.hasPen ? originalPng(ed.src) : null]) };
  const mine = made;
  try {
    const [image, mask, before] = await mine.blobs;
    return { image, mask, denoise, grow, before: before ?? image };
  } catch (e) {
    if (made === mine) made = null;
    throw e;
  }
}
// 생성을 누르기 전에 미리 준비할 그림 { image, sketch } — 영역은 아직 칠하지 않았어도 된다. 준비할 것이 없으면(빈 스케치 · 획을 긋는 중) null
async function inpaintDraft() {
  if (!ed.on || (act && !act.pan) || (ed.sketch && !ed.hasPen)) return null;
  const { sketch } = ed;
  return { image: await (ed.hasPen ? toPng(compose()[0]) : originalPng(ed.src)), sketch };
}

// ───────── 화면 ─────────
let frame = 0;
const drawSoon = () => (frame ||= requestAnimationFrame(() => ((frame = 0), draw())));
function fitView() {
  const c = $("ipCanvas"),
    w = c.clientWidth,
    h = c.clientHeight;
  if (!w || !h || !ed.on) return;
  const scale = Math.min(w / ed.W, h / ed.H);
  Object.assign(view, { scale, x: (w - ed.W * scale) / 2, y: (h - ed.H * scale) / 2, fitted: true });
  drawSoon();
}
function zoom(f, px = $("ipCanvas").clientWidth / 2, py = $("ipCanvas").clientHeight / 2) {
  const scale = clamp(view.scale * f, 0.1, 16);
  view.x = px - ((px - view.x) * scale) / view.scale;
  view.y = py - ((py - view.y) * scale) / view.scale;
  view.scale = scale;
  view.fitted = false;
  drawSoon();
}
// 영역 색에 알파만 다른 그림
function tint(W, H, alpha) {
  const out = new ImageData(W, H),
    v = parseInt(REGION_COLOR.slice(1), 16),
    rgb = (v >> 16) | (v & 0xff00) | ((v & 0xff) << 16), // 리틀 엔디언의 RGBA
    px = new Uint32Array(out.data.buffer);
  for (let i = 0; i < px.length; i++) px[i] = ((alpha(i) << 24) | rgb) >>> 0;
  return out;
}
// 실제로 다시 그려질 범위: 칠한 곳을 grow만큼 넓힌 띠와 그 테두리.
// 엔진(inpaint.js의 dilate)과 같이 정사각형으로 넓힌다 → 칠한 곳까지의 가로 · 세로 거리 중 큰 쪽을 잰다
let edge = null; // { rev, far, grow, canvas }
function growEdge() {
  const { W, H, rev, grow } = ed;
  if (ed.sketch || !grow || !isPainted()) return null;
  if (edge?.rev !== rev) {
    const far = new Uint8Array(W * H).fill(255),
      region = pixels(ed.region).data,
      pen = pixels(ed.pen).data;
    for (let i = 0; i < far.length; i++) if (region[i * 4 + 3] >= 128 || pen[i * 4 + 3] >= PEN_MIN) far[i] = 0;
    // 왼쪽 위에서 한 번, 오른쪽 아래에서 한 번 훑으면 이웃 여덟 칸의 거리가 모두 퍼진다
    for (const d of [1, -1])
      for (let n = 0, i = d > 0 ? 0 : far.length - 1; n < far.length; n++, i += d) {
        if (!far[i]) continue;
        const x = i % W,
          prev = d > 0 ? x > 0 : x < W - 1,
          next = d > 0 ? x < W - 1 : x > 0,
          up = i - d * W;
        let v = far[i] - 1;
        if (prev && far[i - d] < v) v = far[i - d];
        if (up >= 0 && up < far.length) {
          if (far[up] < v) v = far[up];
          if (prev && far[up - d] < v) v = far[up - d];
          if (next && far[up + d] < v) v = far[up + d];
        }
        far[i] = v + 1;
      }
    edge = { rev, far, grow: 0, canvas: layer(W, H) };
  }
  if (edge.grow !== grow) {
    const { far } = edge,
      line = grow - Math.max(2, Math.round(Math.max(W, H) / 600)), // 줄여 보여도 끊기지 않을 굵기
      band = Math.round(EDGE_ALPHA * 255);
    edge.grow = grow;
    ctx(edge.canvas).putImageData(tint(W, H, (i) => (!far[i] || far[i] > grow ? 0 : far[i] > line ? 200 : band)), 0, 0);
  }
  return edge.canvas;
}
function draw() {
  const c = $("ipCanvas"),
    w = c.clientWidth,
    h = c.clientHeight,
    dpr = devicePixelRatio || 1;
  if (!w || !h || !ed.on) return;
  const cw = Math.round(w * dpr),
    ch = Math.round(h * dpr);
  if (c.width !== cw || c.height !== ch) [c.width, c.height] = [cw, ch];
  const x = c.getContext("2d"),
    s = view.scale * dpr,
    erasing = ed.tool === "erase" ? ed.target : null; // 지우는 쪽이 잘 보이게 다른 쪽은 흐리게
  x.setTransform(1, 0, 0, 1, 0, 0);
  x.clearRect(0, 0, cw, ch);
  x.setTransform(s, 0, 0, s, view.x * dpr, view.y * dpr);
  x.imageSmoothingEnabled = s < 3; // 크게 확대하면 화소가 보이게
  x.drawImage(ed.src, 0, 0);
  const grown = growEdge();
  if (grown) x.drawImage(grown, 0, 0);
  x.globalAlpha = erasing === "pen" ? REGION_ALPHA * 0.4 : REGION_ALPHA;
  x.drawImage(ed.region, 0, 0);
  x.globalAlpha = erasing === "region" ? 0.4 : 1;
  x.drawImage(ed.pen, 0, 0);
  x.globalAlpha = 1;
  x.setTransform(dpr, 0, 0, dpr, 0, 0);
  // 어떤 그림 위에서도 보이게 검은 테 안에 흰 선
  const ring = (px, py, r) => {
    for (const [width, color] of [[3, "rgba(0,0,0,.7)"], [1.25, "#fff"]]) {
      x.beginPath();
      x.arc(px, py, r, 0, 2 * Math.PI);
      x.lineWidth = width;
      x.strokeStyle = color;
      x.stroke();
    }
  };
  if (job) ring(view.x + (job.x + 0.5) * view.scale, view.y + (job.y + 0.5) * view.scale, 5); // 찾고 있는 자리
  if (!view.cursor || view.space || view.alt || ed.picking || act?.pan || ed.tool === "object") return;
  ring(...view.cursor, Math.max(2, (ed.size[ed.tool] / 2) * view.scale)); // 붓 크기
}
// 실행 줄 위의 작은 그림
function drawThumb() {
  const c = $("ipThumb"),
    k = 128 / Math.max(ed.W, ed.H);
  c.width = Math.max(1, Math.round(ed.W * k));
  c.height = Math.max(1, Math.round(ed.H * k));
  const x = c.getContext("2d");
  x.imageSmoothingQuality = "high";
  x.drawImage(ed.src, 0, 0, c.width, c.height);
  x.globalAlpha = REGION_ALPHA;
  x.drawImage(ed.region, 0, 0, c.width, c.height);
  x.globalAlpha = 1;
  x.drawImage(ed.pen, 0, 0, c.width, c.height);
}
function hint() {
  if (ed.tool === "object") {
    if (note) return note;
    const n = found?.rev === ed.rev ? found.masks.length : 0;
    if (n > 1) return $t("inpaintEditor.hintObjectNext", { i: found.at + 1, n });
    return pickedOnce ? $t("inpaintEditor.hintObject") : $t("inpaintEditor.hintObjectFirst");
  }
  if (ed.tool === "region") return $t("inpaintEditor.hintRegion");
  if (ed.tool === "pen") return ed.sketch ? $t("inpaintEditor.hintSketch") : $t("inpaintEditor.hintPen");
  if (ed.sketch) return $t("inpaintEditor.hintEraseSketch");
  return ed.target === "region" ? $t("inpaintEditor.hintEraseRegion") : $t("inpaintEditor.hintErasePen");
}
function sync() {
  const editing = isEditing(),
    painted = isPainted(),
    pressed = (el, on) => el.setAttribute("aria-pressed", String(on));
  document.body.classList.toggle("ip-on", ed.on);
  // 도구
  for (const b of $("ipTools").children) pressed(b, b.dataset.tool === ed.tool);
  $("ipTools").querySelector('[data-tool="region"]').disabled = ed.sketch; // 스케치는 전체를 다시 그리므로 고를 영역이 없다
  $("ipTools").querySelector('[data-tool="object"]').hidden = !canPick();
  const size = ed.size[ed.tool]; // 물건 선택에는 굵기가 없다
  $("ipSize").disabled = !size;
  $("ipSize").value = size ?? ed.size.region;
  $("ipSizeOut").textContent = size ?? "–";
  $("ipGrow").value = $("ipGrowOut").textContent = ed.grow;
  $("ipGrow").parentElement.hidden = ed.sketch;
  $("ipColors").hidden = ed.tool === "erase";
  $("ipTarget").hidden = ed.tool !== "erase";
  for (const b of $("ipTarget").querySelectorAll("button")) {
    pressed(b, b.dataset.target === ed.target);
    b.disabled = ed.sketch && b.dataset.target === "region";
  }
  $("ipColor").value = ed.color;
  [...$("ipRecent").children].forEach((b, i) => {
    b.style.setProperty("--ip-swatch", ed.recent[i]);
    b.title = ed.recent[i];
    b.setAttribute("aria-label", $t("inpaintEditor.recentColor", { color: ed.recent[i] }));
  });
  pressed($("ipPick"), ed.picking);
  $("ipHint").textContent = hint();
  $("ipUndo").disabled = !ed.undo.length;
  $("ipRedo").disabled = !ed.redo.length;
  $("ipClear").disabled = !(ed.hasPen || ed.hasRegion);
  $("ipStage").classList.toggle("ip-picking", ed.picking || view.alt);
  $("ipStage").classList.toggle("ip-panning", view.space);
  $("ipStage").classList.toggle("ip-object", ed.tool === "object");
  // 디노이즈: 편집 화면과 실행 줄 위, 두 곳에 같은 값
  for (const id of ["ipDenoise", "ipDenoise2"]) {
    $(id).value = ed.denoise;
    $(`${id}Out`).textContent = ed.denoise.toFixed(2);
  }
  for (const b of $("ipMarks").children) pressed(b, Number(b.dataset.denoise) === ed.denoise);
  // 결과 줄 · 실행 줄
  $("btnInpaint").textContent = ed.on && hasResult && !previewing ? $t("inpaintEditor.continue") : $t("inpaintEditor.name");
  $("btnInpaint").disabled = previewing && queueBusy();
  if (!ed.on) return;
  const { W, H, sketch } = ed;
  $("ipSizeNote").textContent = $t("inpaintEditor.sizeFollows", { W, H });
  $("ipState").classList.toggle("ip-none", !painted);
  if (painted) $("ipStateTitle").textContent = sketch ? $t("inpaintEditor.stateSketch", { W, H }) : $t("inpaintEditor.stateInpaint", { W, H });
  else $("ipStateTitle").textContent = sketch ? $t("inpaintEditor.nothingDrawn") : $t("inpaintEditor.nothingPainted");
  $("ipGenLabel").textContent = sketch ? $t("inpaintEditor.generateSketch") : $t("inpaintEditor.generate");
  $("ipStateDenoise").hidden = $("ipEdit").hidden = editing;
  $("btnGen").setAttribute("aria-disabled", String(!painted));
  drawSoon();
}
// 편집 화면 ↔ 결과 그림
function show(editing) {
  $("ipBox").parentElement.classList.toggle("ip-editing", editing);
  if (!ed.on) $("btnGen").removeAttribute("aria-disabled");
  if (!editing) dropJob(); // 보이지 않는 사이에 영역이 바뀌지 않게
  sync();
  if (!editing) return;
  if (view.fitted) fitView();
  $("ipCanvas").focus({ preventScroll: true }); // 단축키가 바로 듣게
}

// ───────── 입력 ─────────
function toImage(e) {
  const r = $("ipCanvas").getBoundingClientRect();
  return [(e.clientX - r.left - view.x) / view.scale, (e.clientY - r.top - view.y) / view.scale];
}
function initCanvas() {
  const c = $("ipCanvas");
  c.addEventListener("mousedown", (e) => e.preventDefault()); // 가운데 버튼의 자동 스크롤을 막는다
  c.addEventListener("contextmenu", (e) => e.preventDefault());
  c.addEventListener("pointerdown", (e) => {
    if (act || !ed.on) return;
    c.focus({ preventScroll: true }); // 프롬프트 칸에 초점이 남아 있으면 Ctrl+Z가 글을 되돌린다
    c.setPointerCapture(e.pointerId);
    if (e.button || view.space) return void (act = { pan: [e.clientX - view.x, e.clientY - view.y] });
    const p = toImage(e);
    if (ed.picking || e.altKey) return pickColor(p);
    if (ed.tool === "object") return void pickObject(p);
    const name = targetLayer();
    act = { name, last: p, before: copyOf(ed[name]), box: [Infinity, Infinity, -Infinity, -Infinity] };
    strokeLine(p, p);
    drawSoon();
  });
  c.addEventListener("pointermove", (e) => {
    const r = c.getBoundingClientRect();
    view.cursor = [e.clientX - r.left, e.clientY - r.top];
    if (view.alt !== e.altKey) setAlt(e.altKey);
    if (act?.pan) {
      view.x = e.clientX - act.pan[0];
      view.y = e.clientY - act.pan[1];
      view.fitted = false;
    } else if (act) {
      const moves = e.getCoalescedEvents?.() ?? [];
      for (const m of moves.length ? moves : [e]) {
        const p = toImage(m);
        strokeLine(act.last, p);
        act.last = p;
      }
    }
    drawSoon();
  });
  const end = () => {
    if (act?.pan) act = null;
    else if (act) endStroke();
    drawSoon();
  };
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) c.addEventListener(type, end);
  c.addEventListener("pointerleave", () => {
    view.cursor = null;
    drawSoon();
  });
  c.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (!e.deltaY) return;
      const r = c.getBoundingClientRect();
      zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
    },
    { passive: false },
  );
  new ResizeObserver(() => (view.fitted ? fitView() : drawSoon())).observe($("ipStage"));
}
function setAlt(on) {
  view.alt = on;
  $("ipStage").classList.toggle("ip-picking", ed.picking || on);
  drawSoon();
}
function setSpace(on) {
  view.space = on;
  $("ipStage").classList.toggle("ip-panning", on);
  drawSoon();
}
const typesText = (el) => el instanceof HTMLElement && (el.isContentEditable || el.matches('textarea, select, input:not([type="range"], [type="checkbox"], [type="color"], [type="file"])'));
function initKeys() {
  const TOOLS = { KeyB: "region", KeyO: "object", KeyP: "pen", KeyE: "erase" }; // 한글 입력 상태에서도 듣게 글자가 아니라 자리로 본다
  document.addEventListener("keydown", (e) => {
    if (!ed.on || !isEditing() || document.querySelector("dialog[open]") || typesText(e.target)) return;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.code === "KeyZ") e.shiftKey ? redo() : undo();
    else if (mod && e.code === "KeyY") redo();
    else if (mod) return;
    else if (e.key === "Alt" && view.cursor) setAlt(true); // 막지 않으면 Alt를 뗄 때 초점이 브라우저 메뉴로 간다
    else if (e.altKey) return;
    else if (TOOLS[e.code] && !e.repeat) act || setTool(TOOLS[e.code]);
    else if (e.code === "BracketLeft" || e.code === "BracketRight") {
      if (!ed.size[ed.tool]) return;
      const { min, max } = $("ipSize");
      const now = ed.size[ed.tool],
        next = e.code === "BracketRight" ? Math.max(now + 1, now * 1.2) : Math.min(now - 1, now / 1.2);
      ed.size[ed.tool] = Math.round(clamp(next, Number(min), Number(max)));
      sync();
    } else if (e.code === "Space" && view.cursor) setSpace(true); // 그림 위에 있을 때만 — 버튼을 Space로 누르는 것은 그대로
    else return;
    e.preventDefault();
  });
  document.addEventListener("keyup", (e) => {
    if (e.key === "Alt" && view.alt) (e.preventDefault(), setAlt(false));
    if (e.code === "Space" && view.space) setSpace(false);
  });
  addEventListener("blur", () => {
    setAlt(false);
    setSpace(false);
  });
}
// 외부 그림: 그림 자리에 끌어다 놓기 · 붙여넣기. 왼쪽 열(구도 제어 · 참조 이미지 칸)에 놓는 것은 page-ui.js가 받는다
function initDrop() {
  const main = document.querySelector(".nx-main"),
    mark = (on) => document.body.classList.toggle("ip-drag", on);
  let own = false; // 이 페이지의 그림(지난 그림 띠 등)을 끄는 중
  addEventListener("dragstart", () => (own = true));
  addEventListener("dragend", () => (own = false));
  const takes = (e) => !own && [...(e.dataTransfer?.items ?? [])].some((i) => i.kind === "file" && i.type.startsWith("image/"));
  main.addEventListener("dragover", (e) => {
    if (!takes(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    mark(true);
  });
  main.addEventListener("dragleave", (e) => main.contains(e.relatedTarget) || mark(false));
  addEventListener("pointermove", () => document.body.classList.contains("ip-drag") && mark(false), { passive: true }); // 끄는 동안에는 오지 않는다 — 왔으면 취소된 것
  main.addEventListener("drop", (e) => {
    mark(false);
    if (!takes(e)) return;
    e.preventDefault();
    openFile([...e.dataTransfer.files].find((f) => f.type.startsWith("image/")));
  });
  document.addEventListener("paste", (e) => {
    if (e.defaultPrevented || document.querySelector("dialog[open]")) return; // 구도 제어 · 참조 이미지 칸이 받았다
    const data = e.clipboardData,
      file = [...(data?.files ?? [])].find((f) => f.type.startsWith("image/"));
    if (!file || (typesText(e.target) && data.types.includes("text/plain"))) return; // 글과 함께 복사된 그림은 글을 붙여넣으려는 것
    e.preventDefault();
    openFile(file);
  });
}
// 생성을 누르면 결과로 넘어간다. 완성된 그림이 있는지는 결과 캔버스를 그리는 쪽의 알림으로 안다
function initResults() {
  document.addEventListener(
    "click",
    (e) => {
      if (!ed.on || !e.target.closest?.("#btnGen")) return;
      if (isPainted()) return void (waitQueue = true);
      e.preventDefault();
      e.stopImmediatePropagation(); // 칠한 것이 없으면 다시 그릴 것도 없다. 까닭은 실행 줄 위에 보인다
      show(true);
    },
    true,
  );
  new MutationObserver(() => {
    if (waitQueue && queueBusy()) {
      waitQueue = false;
      if (isEditing()) show(false);
    }
    sync();
  }).observe($("queueList"), { childList: true });
  document.addEventListener("anima:gen-preview", () => {
    if (previewing) return;
    previewing = true;
    sync();
  });
  const finished = () => {
    previewing = false;
    hasResult = true;
    sync();
  };
  new MutationObserver((recs) => recs.some((r) => r.addedNodes.length) && finished()).observe($("gallery"), { childList: true });
  $("gallery").addEventListener("click", (e) => {
    if (!e.target.closest(".thumb-open")) return;
    finished();
    if (isEditing()) show(false);
  });
}

function initInpaintEditor() {
  $("btnInpaint").onclick = openShown;
  $("btnSketch").onclick = $("ipSketch").onclick = $("ipFirstSketch").onclick = openSketch;
  $("ipOpen").onclick = $("ipFirstOpen").onclick = () => $("ipFile").click();
  $("ipFile").onchange = (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f) openFile(f);
  };
  $("ipEdit").onclick = () => show(true);
  $("ipQuit").onclick = $("ipStateQuit").onclick = close;
  for (const b of $("ipTools").children) b.onclick = () => b.dataset.tool !== ed.tool && setTool(b.dataset.tool);
  for (const b of $("ipTarget").querySelectorAll("button"))
    b.onclick = () => {
      ed.target = b.dataset.target;
      sync();
    };
  $("ipSize").oninput = (e) => {
    ed.size[ed.tool] = Number(e.target.value);
    sync();
  };
  for (let i = 0; i < RECENT; i++) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ip-swatch";
    b.onclick = () => setColor(ed.recent[i]);
    $("ipRecent").append(b);
  }
  $("ipGrow").oninput = (e) => {
    ed.grow = Number(e.target.value);
    sync();
  };
  $("ipFindCancel").onclick = () => dropJob(true);
  $("ipFindClose").onclick = () => dropJob();
  $("ipFindRetry").onclick = () => job && pickObject([job.x, job.y]);
  $("ipColor").onchange = (e) => setColor(e.target.value);
  $("ipPick").onclick = () => {
    ed.picking = !ed.picking;
    sync();
  };
  $("ipUndo").onclick = undo;
  $("ipRedo").onclick = redo;
  $("ipClear").onclick = clearAll;
  $("ipDenoise").oninput = $("ipDenoise2").oninput = (e) => setDenoise(e.target.value);
  for (const b of $("ipMarks").children) b.onclick = () => setDenoise(b.dataset.denoise);
  $("ipZoomOut").onclick = () => zoom(0.8);
  $("ipZoomIn").onclick = () => zoom(1.25);
  $("ipZoomFit").onclick = fitView;
  initCanvas();
  initKeys();
  initDrop();
  initResults();
  sync();
}

// 편집 중인가 — 그렇다면 생성은 inpaintValue()로 해야 한다
const inpaintActive = () => ed.on;

export { initInpaintEditor, inpaintActive, inpaintDraft, inpaintValue, setObjectPicker };

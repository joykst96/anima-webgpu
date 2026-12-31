// 원본과 비교: 인페인트 · 스케치로 만든 그림 위에 원본을 겹쳐, 마우스를 따라 움직이는 경계선의 왼쪽은 원본 · 오른쪽은 결과로 보여 준다.
// 원본은 따로 둔 캔버스(#cmpBefore)에만 그린다. 결과 캔버스(#canvas)는 그대로라 저장 · 다시 고치기에 섞이지 않는다.
import { $ } from "./dom.js";

let before = null, // 지금 보이는 결과의 원본(PNG Blob). 없으면 버튼도 보이지 않는다
  on = false, // 경계선으로 비교하는 중. 다른 결과로 바꿔도 이어진다
  whole = false; // '원본 보기'를 누르고 있다

function sync() {
  $("cmpTools").hidden = !before;
  $("cmpBox").hidden = !before || !(on || whole);
  $("cmpBox").classList.toggle("cmp-whole", whole);
  $("btnCompare").setAttribute("aria-pressed", String(on));
}
// 결과 캔버스에 그림을 그린 쪽이 부른다: 그 그림의 원본, 없으면 null
async function setBefore(blob) {
  before = null;
  sync();
  const mine = (setBefore.last = {});
  if (!blob) return;
  const bm = await createImageBitmap(blob);
  if (setBefore.last === mine) {
    const c = $("cmpBefore");
    c.width = bm.width;
    c.height = bm.height;
    c.getContext("2d").drawImage(bm, 0, 0);
    $("cmpBox").style.setProperty("--cmp-ratio", bm.width / bm.height);
    before = blob;
    sync();
  }
  bm.close();
}
// 경계선의 자리: 그림 왼쪽 끝 0 ~ 오른쪽 끝 1
function moveTo(at) {
  at = Math.min(1, Math.max(0, at));
  $("cmpBox").style.setProperty("--cmp-at", at);
  $("cmpLine").setAttribute("aria-valuenow", Math.round(at * 100));
}

function initCompare() {
  const box = $("cmpBox"),
    line = $("cmpLine"),
    hold = $("btnBefore");
  $("btnCompare").onclick = () => {
    on = !on;
    if (on) moveTo(0.5);
    sync();
  };
  const follow = (e) => {
    const r = box.getBoundingClientRect(),
      c = $("cmpBefore"),
      w = Math.min(r.width, (r.height * c.width) / c.height); // 그림은 틀 가운데에 비율대로 들어간다
    moveTo((e.clientX - r.left - (r.width - w) / 2) / w);
  };
  box.addEventListener("pointermove", follow);
  box.addEventListener("pointerdown", follow);
  line.addEventListener("keydown", (e) => {
    const now = line.getAttribute("aria-valuenow") / 100,
      to = { ArrowLeft: now - 0.02, ArrowRight: now + 0.02, Home: 0, End: 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    moveTo(to);
  });
  // '원본 보기'는 누르고 있는 동안만. 버튼 밖에서 떼거나 창을 벗어나도 풀린다
  const press = (down) => {
    if (whole !== down) (whole = down), sync();
  };
  hold.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    hold.setPointerCapture(e.pointerId);
    press(true);
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) hold.addEventListener(type, () => press(false));
  hold.addEventListener("keydown", (e) => (e.key === " " || e.key === "Enter") && (e.preventDefault(), press(true)));
  hold.addEventListener("keyup", () => press(false));
  document.addEventListener("anima:gen-preview", () => before && setBefore(null)); // 결과 자리에 만드는 중인 그림이 온다
}

export { initCompare, setBefore };

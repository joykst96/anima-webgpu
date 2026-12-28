// 2D 포즈 편집기: OpenPose 관절 18개를 끌어 자세를 만든다. '3D로 바꾸기'를 누르면 pose3d.js가 깊이를 추정해 3D 몸으로 세운다.
// comfyui-kludge의 web/pose_editor.js(MIT)를 옮긴 것 — ComfyUI 노드와 이어지는 부분을 빼고 화면을 이 페이지에 맞췄다.
import { $t } from "./i18n.js";
import { COLORS, LIMBS } from "./pose3d.js";

// 체형별 기본 자세: x는 몸의 중심선에서, y는 머리 꼭대기에서 — 단위는 키 (kludge pose_editor.py BODIES)
const BODIES = {
  female: [[0, 0.079], [0, 0.165], [-0.093, 0.179], [-0.139, 0.32], [-0.161, 0.475], [0.093, 0.179], [0.139, 0.32], [0.161, 0.475], [-0.047, 0.475], [-0.077, 0.716], [-0.106, 0.958], [0.047, 0.475], [0.077, 0.716], [0.106, 0.958], [-0.018, 0.06], [0.018, 0.06], [-0.045, 0.075], [0.045, 0.075]],
  male: [[0, 0.079], [0, 0.159], [-0.125, 0.173], [-0.168, 0.322], [-0.187, 0.478], [0.125, 0.173], [0.168, 0.322], [0.187, 0.478], [-0.046, 0.471], [-0.075, 0.715], [-0.105, 0.958], [0.046, 0.471], [0.075, 0.715], [0.105, 0.958], [-0.017, 0.061], [0.017, 0.061], [-0.041, 0.075], [0.041, 0.075]],
  child: [[0, 0.13], [0, 0.215], [-0.08, 0.227], [-0.116, 0.352], [-0.133, 0.471], [0.08, 0.227], [0.116, 0.352], [0.133, 0.471], [-0.044, 0.502], [-0.07, 0.715], [-0.096, 0.936], [0.044, 0.502], [0.07, 0.715], [0.096, 0.936], [-0.028, 0.11], [0.028, 0.11], [-0.065, 0.125], [0.065, 0.125]],
};
const JOINTS = [$t("pose2dEditor.nose"), $t("pose2dEditor.neck"), $t("pose2dEditor.rightShoulder"), $t("pose2dEditor.rightElbow"), $t("pose2dEditor.rightWrist"), $t("pose2dEditor.leftShoulder"), $t("pose2dEditor.leftElbow"), $t("pose2dEditor.leftWrist"), $t("pose2dEditor.rightHip"), $t("pose2dEditor.rightKnee"), $t("pose2dEditor.rightAnkle"), $t("pose2dEditor.leftHip"), $t("pose2dEditor.leftKnee"), $t("pose2dEditor.leftAnkle"), $t("pose2dEditor.rightEye"), $t("pose2dEditor.leftEye"), $t("pose2dEditor.rightEar"), $t("pose2dEditor.leftEar")];
const UNDO_LIMIT = 100,
  PAD = 6, // 관절 원이 그림 밖으로 나가지 않을 여백
  MIN_H = 160; // 새 사람을 줄이는 한계(px)
const r1 = (v) => Math.round(v * 10) / 10;
const rgba = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function templatePerson(W, H, body) {
  const h = Math.min(0.85 * H, 2.2 * W),
    top = (H - h) / 2;
  return (BODIES[body] ?? BODIES.female).map(([x, y]) => [r1(W / 2 + x * h), r1(top + y * h), 1]);
}
function boxOf(p) {
  const q = p.filter(Boolean);
  return q.length ? [Math.min(...q.map((v) => v[0])), Math.min(...q.map((v) => v[1])), Math.max(...q.map((v) => v[0])), Math.max(...q.map((v) => v[1]))] : null;
}
const gapOf = (a, b) => Math.hypot(Math.max(0, a[0] - b[2], b[0] - a[2]), Math.max(0, a[1] - b[3], b[1] - a[3]));
const overlap = (a, b) => Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
// 새 사람을 놓을 자리: 원래 크기로 들어갈 빈 곳을 찾고, 없으면 조금씩 줄여 본다. 있는 사람은 옮기지 않는다. overlaps = 끝내 겹침
function placePerson(people, W, H, body) {
  const tpl = BODIES[body] ?? BODIES.female,
    tb = boxOf(tpl),
    h0 = Math.min(0.85 * H, 2.2 * W),
    floor = (H + h0) / 2,
    gap = Math.max(12, 0.03 * Math.min(W, H)),
    others = people.map(boxOf).filter(Boolean),
    minH = Math.min(h0, Math.max(MIN_H, 0.25 * h0));
  const make = (h, x0, y0) => tpl.map(([x, y]) => [r1(x0 + (x - tb[0]) * h), r1(y0 + (y - tb[1]) * h), 1]);
  let fallback = null;
  for (let h = h0; ; h = Math.max(minH, h * 0.9)) {
    const bw = (tb[2] - tb[0]) * h,
      bh = (tb[3] - tb[1]) * h,
      xMax = W - PAD - bw,
      yMax = H - PAD - bh;
    if (xMax >= PAD && yMax >= PAD) {
      const ys = [clamp(floor - h + tb[1] * h, PAD, yMax)], // 발이 바닥선에 닿는 높이부터
        ny = Math.max(1, Math.ceil((yMax - PAD) / Math.max(4, bh / 8))),
        nx = Math.max(1, Math.ceil((xMax - PAD) / Math.max(2, W / 256)));
      for (let i = 0; i <= ny; i++) ys.push(PAD + ((yMax - PAD) * i) / ny);
      let best = null;
      for (const [yi, y0] of ys.entries()) {
        for (let i = 0; i <= nx; i++) {
          const x0 = PAD + ((xMax - PAD) * i) / nx,
            box = [x0, y0, x0 + bw, y0 + bh],
            clear = others.length ? Math.min(...others.map((o) => gapOf(box, o))) : Infinity;
          if (clear >= gap) {
            const score = [Math.min(clear, W + H), -Math.abs(x0 + bw / 2 - W / 2) - Math.abs(y0 + bh / 2 - H / 2)];
            if (!best || score[0] > best.score[0] || (score[0] === best.score[0] && score[1] > best.score[1])) best = { score, x0, y0 };
          } else if (h === minH) {
            const ov = others.reduce((s, o) => s + overlap(box, [o[0] - gap, o[1] - gap, o[2] + gap, o[3] + gap]), 0);
            if (!fallback || ov < fallback.ov) fallback = { ov, x0, y0 };
          }
        }
        if (best && yi === 0) break; // 바닥선에 자리가 있으면 그곳으로
      }
      if (best) return { person: make(h, best.x0, best.y0), overlaps: false };
      if (h === minH && fallback) return { person: make(h, fallback.x0, fallback.y0), overlaps: true };
    }
    if (h === minH) return { person: templatePerson(W, H, body), overlaps: true };
  }
}

// ui: { stage, body, add, del, bigger, smaller, undo, redo, reset, bg, bgFile, bgClear, bgOpacity, info }
class Pose2DEditor {
  constructor(ui) {
    this.ui = ui;
    this.W = 832;
    this.H = 1216;
    this.people = [templatePerson(this.W, this.H, "female")]; // 관절 [x, y, 보임] 또는 null
    this.undoStack = [];
    this.redoStack = [];
    this.selected = 0;
    this.multi = []; // 상자로 고른 관절 [[사람, 관절], …]
    this.drag = null;
    this.hover = null;
    this.bg = null; // 따라 그릴 배경(이 화면에만 보인다)
    this.notice = "";
    this.view = { scale: 1, offX: 0, offY: 0 };
    const c = (this.canvas = document.createElement("canvas"));
    c.setAttribute("aria-label", $t("pose2dEditor.canvasLabel"));
    ui.stage.append(c);
    ui.add.onclick = () => this.addPerson();
    ui.del.onclick = () => this.removePerson();
    ui.bigger.onclick = () => this.scalePerson(1.1);
    ui.smaller.onclick = () => this.scalePerson(1 / 1.1);
    ui.undo.onclick = () => this.step(this.undoStack, this.redoStack);
    ui.redo.onclick = () => this.step(this.redoStack, this.undoStack);
    ui.reset.onclick = () => {
      this.pushUndo();
      this.people = [templatePerson(this.W, this.H, ui.body.value)];
      this.pick(0);
    };
    ui.bg.onclick = () => ui.bgFile.click();
    ui.bgFile.onchange = async () => {
      const f = ui.bgFile.files[0];
      ui.bgFile.value = "";
      if (f) this.setBackground(await createImageBitmap(f).catch(() => null));
    };
    ui.bgClear.onclick = () => this.setBackground(null);
    ui.bgOpacity.oninput = () => this.draw();
    c.addEventListener("pointerdown", (e) => this.onDown(e));
    c.addEventListener("pointermove", (e) => this.onMove(e));
    c.addEventListener("pointerup", (e) => this.onUp(e));
    c.addEventListener("pointercancel", (e) => this.onUp(e));
    c.addEventListener("dblclick", (e) => this.onDouble(e));
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    new ResizeObserver(() => this.draw()).observe(ui.stage);
  }
  // ── 값 ──
  setSize(W, H) {
    if (W === this.W && H === this.H) return this.draw();
    this.people = this.fit(this.people, this.W, this.H, W, H);
    Object.assign(this, { W, H, undoStack: [], redoStack: [] });
    this.draw();
  }
  fit(people, W0, H0, W, H) {
    const s = Math.min(W / W0, H / H0);
    return people.map((p) => p.map((q) => q && [r1((q[0] - W0 / 2) * s + W / 2), r1((q[1] - H0 / 2) * s + H / 2), q[2] ?? 1]));
  }
  // OpenPose 그림에서 읽은 사람들(W0×H0 기준)
  setPeople(people, W0, H0) {
    this.pushUndo();
    this.people = this.fit(people, W0, H0, this.W, this.H);
    this.pick(this.people.length ? 0 : -1);
  }
  // 보이는 관절만 [x, y], 숨긴 관절은 null
  getPeople() {
    return this.people.map((p) => p.map((q) => (q && q[2] ? [q[0], q[1]] : null)));
  }
  setBackground(bitmap) {
    this.bg?.close();
    this.bg = bitmap;
    this.draw();
  }
  snapshot() {
    return JSON.stringify(this.people);
  }
  pushUndo(snap = this.snapshot()) {
    this.notice = "";
    this.undoStack.push(snap);
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift();
    this.redoStack = [];
  }
  step(from, to) {
    if (!from.length) return;
    to.push(this.snapshot());
    this.people = JSON.parse(from.pop());
    this.pick(Math.min(this.selected, this.people.length - 1));
  }
  pick(i) {
    this.selected = i;
    this.multi = [];
    this.draw();
  }
  // ── 편집 ──
  addPerson() {
    this.pushUndo();
    const { person, overlaps } = placePerson(this.people, this.W, this.H, this.ui.body.value);
    this.people.push(person);
    if (overlaps) this.notice = $t("pose2dEditor.overlapped");
    this.pick(this.people.length - 1);
  }
  removePerson() {
    if (!this.people.length) return;
    this.pushUndo();
    const i = this.selected >= 0 ? this.selected : this.people.length - 1;
    this.people.splice(i, 1);
    this.pick(Math.min(i, this.people.length - 1));
  }
  scalePerson(f) {
    const p = this.people[this.selected],
      c = p?.[1] ?? p?.find(Boolean);
    if (!c) return;
    this.pushUndo();
    this.people[this.selected] = p.map((q) => q && [r1(c[0] + (q[0] - c[0]) * f), r1(c[1] + (q[1] - c[1]) * f), q[2]]);
    this.draw();
  }
  // ── 좌표 ──
  at(e) {
    const r = this.canvas.getBoundingClientRect(),
      { scale, offX, offY } = this.view;
    return [(e.clientX - r.left - offX) / scale, (e.clientY - r.top - offY) / scale];
  }
  order() {
    const o = [...this.people.keys()].reverse(); // 나중에 그린 사람부터, 고른 사람이 맨 앞
    return this.selected >= 0 ? o.sort((a, b) => (b === this.selected) - (a === this.selected)) : o;
  }
  hitJoint(pt) {
    const reach = 10 / this.view.scale;
    for (const i of this.order()) {
      let best = null;
      this.people[i].forEach((q, k) => {
        const d = q ? Math.hypot(q[0] - pt[0], q[1] - pt[1]) : Infinity;
        if (d <= reach && (!best || d < best.d)) best = { d, person: i, joint: k };
      });
      if (best) return best;
    }
    return null;
  }
  hitBone(pt) {
    const reach = 6 / this.view.scale;
    for (const i of this.order())
      for (const [a, b] of LIMBS) {
        const p = this.people[i][a],
          q = this.people[i][b];
        if (!p || !q) continue;
        const vx = q[0] - p[0],
          vy = q[1] - p[1],
          t = clamp(((pt[0] - p[0]) * vx + (pt[1] - p[1]) * vy) / (vx * vx + vy * vy || 1), 0, 1);
        if (Math.hypot(p[0] + t * vx - pt[0], p[1] + t * vy - pt[1]) <= reach) return { person: i, joint: -1 };
      }
    return null;
  }
  isPicked(i, k) {
    return this.multi.some(([a, b]) => a === i && b === k);
  }
  // ── 포인터 ──
  onDown(e) {
    if (e.button !== 0) return;
    e.preventDefault();
    const pt = this.at(e),
      h = this.hitJoint(pt) ?? this.hitBone(pt);
    this.canvas.setPointerCapture(e.pointerId);
    if (!h) this.drag = { kind: "box", start: pt, end: pt, add: e.shiftKey };
    else if (h.joint >= 0 && !e.shiftKey && this.multi.length > 1 && this.isPicked(h.person, h.joint))
      this.drag = { kind: "joints", start: pt, picks: this.multi.map(([i, k]) => [i, k, this.people[i][k].slice()]), before: this.snapshot() };
    else {
      this.multi = [];
      this.selected = h.person;
      const p = this.people[h.person],
        whole = e.shiftKey || h.joint < 0;
      this.drag = { kind: whole ? "person" : "joints", start: pt, picks: whole ? p.flatMap((q, k) => (q ? [[h.person, k, q.slice()]] : [])) : [[h.person, h.joint, p[h.joint].slice()]], before: this.snapshot() };
    }
    this.draw();
  }
  onMove(e) {
    const pt = this.at(e),
      d = this.drag;
    if (!d) {
      const h = this.hitJoint(pt);
      this.canvas.style.cursor = h ? "grab" : this.hitBone(pt) ? "move" : "crosshair";
      if (h?.person !== this.hover?.person || h?.joint !== this.hover?.joint) {
        this.hover = h;
        this.draw();
      }
      return;
    }
    let dx = pt[0] - d.start[0],
      dy = pt[1] - d.start[1];
    if (!d.moved && Math.hypot(dx, dy) * this.view.scale < 2) return;
    d.moved = true;
    if (d.kind === "box") d.end = pt;
    else {
      if (d.kind === "joints") {
        // 고른 관절이 그림 밖으로 나가지 않게
        const xs = d.picks.map((p) => p[2][0]),
          ys = d.picks.map((p) => p[2][1]);
        dx = clamp(dx, -Math.min(...xs), this.W - Math.max(...xs));
        dy = clamp(dy, -Math.min(...ys), this.H - Math.max(...ys));
      }
      for (const [i, k, o] of d.picks) this.people[i][k] = [r1(o[0] + dx), r1(o[1] + dy), o[2]];
      this.canvas.style.cursor = "grabbing";
    }
    this.draw();
  }
  onUp() {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    if (d.kind === "box") {
      const [x0, x1] = [d.start[0], d.end[0]].sort((a, b) => a - b),
        [y0, y1] = [d.start[1], d.end[1]].sort((a, b) => a - b),
        got = d.moved ? this.people.flatMap((p, i) => p.flatMap((q, k) => (q && q[0] >= x0 && q[0] <= x1 && q[1] >= y0 && q[1] <= y1 ? [[i, k]] : []))) : [];
      this.multi = d.add ? [...this.multi, ...got.filter(([i, k]) => !this.isPicked(i, k))] : got;
      const owners = new Set(this.multi.map(([i]) => i));
      this.selected = owners.size === 1 ? [...owners][0] : -1;
    } else if (d.moved) this.pushUndo(d.before);
    this.draw();
  }
  // 관절을 두 번 누르면 숨기거나 다시 보인다
  onDouble(e) {
    const h = this.hitJoint(this.at(e));
    if (!h) return;
    this.pushUndo();
    const q = this.people[h.person][h.joint];
    this.people[h.person][h.joint] = [q[0], q[1], q[2] ? 0 : 1];
    this.draw();
  }
  // ── 그리기 ──
  draw() {
    const c = this.canvas,
      { stage } = this.ui,
      cw = stage.clientWidth,
      ch = stage.clientHeight;
    if (!cw || !ch) return;
    const dpr = devicePixelRatio || 1,
      { W, H } = this;
    c.style.width = cw + "px";
    c.style.height = ch + "px";
    if (c.width !== Math.round(cw * dpr) || c.height !== Math.round(ch * dpr)) [c.width, c.height] = [Math.round(cw * dpr), Math.round(ch * dpr)];
    const x = c.getContext("2d"),
      scale = Math.min(cw / W, ch / H),
      offX = (cw - W * scale) / 2,
      offY = (ch - H * scale) / 2,
      X = (v) => offX + v * scale,
      Y = (v) => offY + v * scale;
    this.view = { scale, offX, offY };
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.clearRect(0, 0, cw, ch);
    x.fillStyle = "#000";
    x.fillRect(offX, offY, W * scale, H * scale);
    if (this.bg) {
      const s = Math.min(W / this.bg.width, H / this.bg.height) * scale,
        bw = this.bg.width * s,
        bh = this.bg.height * s;
      x.globalAlpha = Number(this.ui.bgOpacity.value);
      x.drawImage(this.bg, offX + (W * scale - bw) / 2, offY + (H * scale - bh) / 2, bw, bh);
      x.globalAlpha = 1;
    }
    const stick = Math.max(2, 8 * scale),
      rad = Math.max(3.5, 4 * scale),
      dim = (i) => (this.selected >= 0 && i !== this.selected ? 0.55 : 1);
    x.lineCap = "round";
    this.people.forEach((p, i) => {
      LIMBS.forEach(([a, b], li) => {
        if (!p[a] || !p[b]) return;
        const hidden = !p[a][2] || !p[b][2];
        x.strokeStyle = hidden ? "rgba(128,128,128,0.35)" : rgba(COLORS[li].map((v) => v * 0.6), dim(i));
        x.lineWidth = hidden ? 1 : stick;
        x.setLineDash(hidden ? [3, 3] : []);
        x.beginPath();
        x.moveTo(X(p[a][0]), Y(p[a][1]));
        x.lineTo(X(p[b][0]), Y(p[b][1]));
        x.stroke();
      });
    });
    x.setLineDash([]);
    const ring = (q, r, style, w) => {
      x.beginPath();
      x.arc(X(q[0]), Y(q[1]), r, 0, Math.PI * 2);
      x.strokeStyle = style;
      x.lineWidth = w;
      x.stroke();
    };
    this.people.forEach((p, i) =>
      p.forEach((q, k) => {
        if (!q) return;
        const r = this.hover?.person === i && this.hover.joint === k ? rad * 1.5 : rad;
        if (this.isPicked(i, k)) ring(q, r + 3, "#fff", 2);
        if (!q[2]) return ring(q, r, "rgba(160,160,160,0.8)", 1.5);
        x.beginPath();
        x.arc(X(q[0]), Y(q[1]), r, 0, Math.PI * 2);
        x.fillStyle = rgba(COLORS[k], dim(i));
        x.fill();
        if (i === this.selected) ring(q, r, "rgba(255,255,255,0.9)", 1);
      }),
    );
    if (this.drag?.kind === "box" && this.drag.moved) {
      const [a, b] = [this.drag.start, this.drag.end];
      x.setLineDash([4, 3]);
      x.strokeStyle = "rgba(255,255,255,0.85)";
      x.lineWidth = 1;
      x.strokeRect(X(Math.min(a[0], b[0])), Y(Math.min(a[1], b[1])), Math.abs(b[0] - a[0]) * scale, Math.abs(b[1] - a[1]) * scale);
      x.setLineDash([]);
    }
    const { ui } = this;
    ui.undo.disabled = !this.undoStack.length;
    ui.redo.disabled = !this.redoStack.length;
    ui.del.disabled = !this.people.length;
    ui.bigger.disabled = ui.smaller.disabled = this.selected < 0;
    ui.bgClear.hidden = ui.bgOpacity.hidden = !this.bg;
    ui.info.textContent =
      this.notice ||
      $t("pose2dEditor.help", { x: this.hover ? JOINTS[this.hover.joint] + " · " : "", x2: this.multi.length ? $t("pose2dEditor.jointsSelected", { n: this.multi.length }) : "" });
  }
}

export { Pose2DEditor };

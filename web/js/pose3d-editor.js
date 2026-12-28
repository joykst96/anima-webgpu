// 3D 포즈 편집기: 몸의 관절을 돌리고 카메라를 옮겨 포즈 LLLite의 조건 그림이 될 장면을 만든다.
// comfyui-kludge의 web/pose3d_editor.js(MIT)를 옮긴 것 — ComfyUI 노드와 이어지는 부분을 빼고 화면을 이 페이지에 맞췄다.
// 브라우저 3D 포즈 편집기라는 착상은 ZhUyU1997/open-pose-editor(MIT)에서 왔고 코드·자산은 쓰지 않았다. three.js(MIT)는 편집기를 처음 열 때 받는다.
// 장면은 렌더러(pose3d.js)와 같은 뼈대 · 회전이라, 편집기에 보이는 몸이 그대로 조건 그림이 된다.
import { $t } from "./i18n.js";
import { BODY_COLORS, BODY_LABEL, DEFAULT_CAMERA, defaultScene, matQuat } from "./pose3d.js";
import { loadRigs } from "./pose3d-source.js";

const UNDO_LIMIT = 100;
// 잡을 수 있는 관절. root(골반)는 몸 전체를 돌리고, '옮기기'에서는 몸을 옮긴다
const CONTROLS = {
  root: $t("pose3dEditor.pelvis"), c_spine1: $t("pose3dEditor.waist"), c_spine3: $t("pose3dEditor.chest"), c_neck: $t("pose3dEditor.neck"), c_head: $t("pose3dEditor.head"), l_clavicle: $t("pose3dEditor.leftCollarbone"), r_clavicle: $t("pose3dEditor.rightCollarbone"),
  l_uparm: $t("pose3dEditor.leftShoulder"), r_uparm: $t("pose3dEditor.rightShoulder"), l_lowarm: $t("pose3dEditor.leftElbow"), r_lowarm: $t("pose3dEditor.rightElbow"), l_wrist: $t("pose3dEditor.leftWrist"), r_wrist: $t("pose3dEditor.rightWrist"),
  l_upleg: $t("pose3dEditor.leftHip"), r_upleg: $t("pose3dEditor.rightHip"), l_lowleg: $t("pose3dEditor.leftKnee"), r_lowleg: $t("pose3dEditor.rightKnee"), l_foot: $t("pose3dEditor.leftAnkle"), r_foot: $t("pose3dEditor.rightAnkle"),
};
// 손목을 돌린 것은 놓을 때 나눈다: 팔뚝 축의 비틀림은 *_wrist_twist(팔뚝의 비틀림 뼈가 따라가는 뼈)로, 나머지는 *_wrist에
const WRIST_TWIST = { l_wrist: "l_wrist_twist", r_wrist: "r_wrist_twist" };
const r5 = (v) => Math.round(v * 1e5) / 1e5;

let three = null;
const loadThree = () => (three ??= import("./vendor/three.js").catch((e) => ((three = null), Promise.reject(e))));

// ── 몸 하나 ──
class Person {
  constructor(T, rig, color) {
    Object.assign(this, { T, rig, body: rig.body, names: rig.names, idx: rig.idx });
    this.bindQ = rig.localR.map((m) => new T.Quaternion(...matQuat(m)));
    this.pose = rig.names.map(() => new T.Quaternion());
    this.procedural = true; // false = OpenPose에서 온 사람: 비틀림 뼈를 주어진 그대로 둔다(렌더러와 같게)
    this.group = new T.Group();
    this.bones = rig.names.map((name, i) => {
      const b = new T.Bone();
      b.name = name;
      b.position.fromArray(rig.localT[i]);
      b.quaternion.copy(this.bindQ[i]);
      b.scale.setScalar(rig.localS[i]);
      return b;
    });
    rig.parents.forEach((p, i) => {
      if (p >= 0) this.bones[p].add(this.bones[i]);
    });
    const geo = new T.BufferGeometry(),
      si = new Uint16Array(rig.nv * 4),
      sw = new Float32Array(rig.nv * 4);
    for (let v = 0; v < rig.nv; v++)
      for (let j = 0; j < Math.min(rig.k, 4); j++) {
        si[v * 4 + j] = rig.skinIdx[v * rig.k + j];
        sw[v * 4 + j] = rig.skinW[v * rig.k + j];
      }
    geo.setAttribute("position", new T.Float32BufferAttribute(rig.verts, 3));
    geo.setIndex([...rig.faces]);
    geo.setAttribute("skinIndex", new T.Uint16BufferAttribute(si, 4));
    geo.setAttribute("skinWeight", new T.Float32BufferAttribute(sw, 4));
    geo.computeVertexNormals();
    this.material = new T.MeshStandardMaterial({ color, roughness: 0.38, metalness: 0 });
    this.mesh = new T.SkinnedMesh(geo, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.add(this.bones[0]);
    this.group.add(this.mesh);
    this.group.updateMatrixWorld(true);
    this.mesh.bind(new T.Skeleton(this.bones));
    this.mesh.userData.person = this;
    const ball = new T.SphereGeometry(0.022, 12, 8);
    this.handles = Object.keys(CONTROLS)
      .filter((n) => n in this.idx)
      .map((bone) => {
        const m = new T.Mesh(ball, new T.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true, opacity: 0.85 }));
        m.renderOrder = 10;
        m.userData = { person: this, bone };
        return m;
      });
  }
  applyBone(i) {
    this.bones[i].quaternion.copy(this.bindQ[i]).multiply(this.pose[i]); // pose3d.js globals의 localR · pose
  }
  readBone(i) {
    this.pose[i].copy(this.bindQ[i]).invert().multiply(this.bones[i].quaternion);
  }
  twistAngle(q, axis) {
    let a = 2 * Math.atan2([q.x, q.y, q.z][axis], q.w);
    if (a > Math.PI) a -= 2 * Math.PI;
    if (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }
  // 비틀림 뼈가 따라갈 회전: 손목 비틀림 뼈는 손목과 합쳐서 센다
  sourcePose(i) {
    const name = this.names[i];
    if (name.endsWith("_wrist_twist")) {
      const w = this.idx[name.replace("_wrist_twist", "_wrist")];
      if (w !== undefined) return this.pose[i].clone().multiply(this.pose[w]);
    }
    return this.pose[i];
  }
  // 비틀림 뼈는 원래 뼈의 비틀림을 일부만 따라간다(MHR의 proceduralRotations)
  updateProcedural() {
    if (!this.procedural) return;
    const { T } = this,
      axes = [new T.Vector3(1, 0, 0), new T.Vector3(0, 1, 0), new T.Vector3(0, 0, 1)];
    for (const pr of this.rig.proc) {
      const q = new T.Quaternion();
      pr.axes.forEach((terms, a) => {
        const ang = terms.reduce((s, [src, sa, w]) => s + w * this.twistAngle(this.sourcePose(src), sa), 0);
        if (ang) q.multiply(new T.Quaternion().setFromAxisAngle(axes[a], ang));
      });
      this.pose[pr.bone].copy(q);
      this.applyBone(pr.bone);
    }
  }
  rebalanceWrist(name) {
    const tw = WRIST_TWIST[name];
    if (!tw || !(tw in this.idx)) return;
    const w = this.idx[name],
      t = this.idx[tw],
      total = this.pose[t].clone().multiply(this.pose[w]);
    this.pose[t].setFromAxisAngle(new this.T.Vector3(1, 0, 0), this.twistAngle(total, 0));
    this.pose[w].copy(this.pose[t]).invert().multiply(total);
    this.applyBone(t);
    this.applyBone(w);
  }
  setState(p) {
    this.procedural = p.procedural !== false;
    this.pose.forEach((q) => q.identity());
    for (const [name, q] of Object.entries(p.rotations ?? {})) if (name in this.idx && q?.length === 4) this.pose[this.idx[name]].set(...q).normalize();
    this.pose.forEach((_, i) => this.applyBone(i));
    this.updateProcedural();
    this.group.position.fromArray(p.root_t ?? [0, 0, 0]);
  }
  getState() {
    const rotations = {};
    this.pose.forEach((q, i) => {
      if (Math.abs(q.w) < 0.999999) rotations[this.names[i]] = [q.x, q.y, q.z, q.w].map(r5);
    });
    return { body: this.body, rotations, root_t: this.group.position.toArray().map(r5), ...(this.procedural ? {} : { procedural: false }) };
  }
  updateHandles() {
    this.group.updateMatrixWorld(true);
    for (const h of this.handles) this.bones[this.idx[h.userData.bone]].getWorldPosition(h.position);
  }
  dispose() {
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.handles[0]?.geometry.dispose();
    this.handles.forEach((h) => h.material.dispose());
  }
}

// ── 편집기 ──  ui: { stage(캔버스를 담을 상자), undo, mode, reset, mirror, view, body, add, del, fov, info }
class Pose3DEditor {
  constructor(ui) {
    this.ui = ui;
    this.scene = defaultScene(832, 1216);
    this.people = [];
    this.selected = null; // { person, bone }
    this.mode = "rotate";
    this.undoStack = [];
    ui.undo.onclick = () => this.undo();
    ui.mode.onclick = () => this.toggleMode();
    ui.reset.onclick = () => this.resetPose();
    ui.mirror.onclick = () => this.mirror();
    ui.view.onclick = () => this.resetView();
    ui.add.onclick = () => this.addPerson();
    ui.del.onclick = () => this.deletePerson();
    ui.body.onchange = () => this.setBody(ui.body.value);
    ui.fov.onchange = () => {
      this.pushUndo();
      this.scene.camera.fov = Math.min(90, Math.max(10, Number(ui.fov.value) || 36));
      this.applyCamera();
    };
    new ResizeObserver(() => this.layout()).observe(ui.stage);
  }
  // 처음 열 때 한 번: three.js와 몸을 받고 화면을 만든다
  init() {
    return (this.ready ??= this.build().catch((e) => {
      this.ready = null;
      throw e;
    }));
  }
  async build() {
    const [T, rigFor] = await Promise.all([loadThree(), loadRigs()]);
    Object.assign(this, { T, rigFor });
    this.ui.body.replaceChildren(...rigFor.bodies.map((b) => new Option(BODY_LABEL[b] ?? b, b)));
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-label", $t("pose3dEditor.canvasLabel"));
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true });
    this.canvas = canvas;
    this.ui.stage.append(canvas);
    this.renderer.setPixelRatio(devicePixelRatio || 1);
    this.renderer.toneMapping = T.ACESFilmicToneMapping;
    this.renderer.outputColorSpace = T.SRGBColorSpace;
    this.world = new T.Scene();
    this.world.background = new T.Color(0x000000);
    // 렌더러(pose3d.js)와 같은 조명
    this.world.add(new T.HemisphereLight(0xc9dcff, 0x253044, 1.7));
    const key = new T.DirectionalLight(0xffffff, 3.2);
    key.position.set(-2, 3.05, 3);
    this.world.add(key);
    this.grid = new T.GridHelper(4, 8, 0x444444, 0x2a2a2a);
    this.world.add(this.grid);
    this.camera = new T.PerspectiveCamera(36, 1, 0.05, 100);
    this.orbit = new T.OrbitControls(this.camera, canvas);
    this.orbit.addEventListener("change", () => this.requestDraw());
    this.orbit.addEventListener("end", () => this.saveCamera());
    this.tc = new T.TransformControls(this.camera, canvas);
    this.tc.setSize(0.7);
    this.world.add(this.tc.getHelper());
    this.tc.addEventListener("change", () => this.requestDraw());
    this.tc.addEventListener("dragging-changed", (e) => {
      this.orbit.enabled = !e.value;
      if (e.value) this.pushUndo();
      else this.endDrag();
    });
    this.tc.addEventListener("objectChange", () => {
      const s = this.selected;
      if (s && this.mode === "rotate") {
        s.person.readBone(s.person.idx[s.bone]);
        s.person.updateProcedural();
      }
      this.requestDraw();
    });
    this.raycaster = new T.Raycaster();
    let down = null;
    canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
    canvas.addEventListener("pointerup", (e) => {
      if (!down || e.button !== 0) return;
      const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
      down = null;
      if (moved < 4 && !this.tc.dragging) this.pick(e);
    });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  // ── 값 ──
  setScene(scene, { undo = false } = {}) {
    if (undo) this.pushUndo();
    else this.undoStack = [];
    this.scene = structuredClone(scene);
    this.scene.camera = { ...DEFAULT_CAMERA, ...this.scene.camera };
    this.rebuild();
  }
  setSize(W, H) {
    this.scene.width = W;
    this.scene.height = H;
    this.layout();
  }
  getScene() {
    if (this.built) this.scene.people = this.people.map((p) => p.getState());
    return structuredClone(this.scene);
  }
  pushUndo() {
    this.undoStack.push(this.getScene());
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift();
    this.ui.undo.disabled = false;
  }
  undo() {
    const s = this.undoStack.pop();
    if (!s) return;
    const sel = this.selected && { i: this.people.indexOf(this.selected.person), bone: this.selected.bone };
    this.scene = { ...s, width: this.scene.width, height: this.scene.height };
    this.rebuild(sel);
  }

  // ── 장면 ──
  rebuild(sel = null) {
    const { T } = this;
    this.tc.detach();
    for (const p of this.people) {
      this.world.remove(p.group, ...p.handles);
      p.dispose();
    }
    this.people = this.scene.people.map((p, i) => {
      const person = new Person(T, this.rigFor(p.body), BODY_COLORS[i % BODY_COLORS.length]);
      person.setState(p);
      this.world.add(person.group, ...person.handles);
      return person;
    });
    this.built = true;
    this.selected = null;
    this.ui.undo.disabled = !this.undoStack.length;
    if (sel && this.people[sel.i]) this.select(this.people[sel.i], sel.bone);
    this.applyCamera();
    this.layout();
    this.updateInfo();
  }
  applyCamera() {
    const c = this.scene.camera;
    this.camera.position.fromArray(c.pos);
    this.orbit.target.fromArray(c.target);
    this.camera.fov = c.fov;
    this.camera.updateProjectionMatrix();
    this.orbit.update();
    this.cameraKey = JSON.stringify(this.readCamera());
    this.ui.fov.value = String(c.fov);
    this.grid.position.y = Number(this.scene.floor_y) || 0;
    this.requestDraw();
  }
  readCamera() {
    return { pos: this.camera.position.toArray().map(r5), target: this.orbit.target.toArray().map(r5), fov: this.camera.fov };
  }
  saveCamera() {
    const c = this.readCamera(),
      key = JSON.stringify(c);
    if (key === this.cameraKey) return; // 누르기만 했다
    this.pushUndo();
    this.cameraKey = key;
    this.scene.camera = c;
  }
  resetView() {
    this.pushUndo();
    this.scene.camera = structuredClone(this.scene.home_camera ?? DEFAULT_CAMERA);
    this.applyCamera();
  }
  // 캔버스는 생성할 그림의 비율 그대로다
  layout() {
    if (!this.renderer) return;
    const { width: aw, height: ah } = this.scene,
      bw = this.ui.stage.clientWidth,
      bh = this.ui.stage.clientHeight;
    if (bw < 2 || bh < 2) return;
    const s = Math.min(bw / aw, bh / ah);
    this.renderer.setSize(Math.max(1, Math.floor(aw * s)), Math.max(1, Math.floor(ah * s)), true);
    this.camera.aspect = aw / ah;
    this.camera.updateProjectionMatrix();
    this.requestDraw();
  }
  requestDraw() {
    if (this.drawPending || !this.renderer) return;
    this.drawPending = true;
    requestAnimationFrame(() => {
      this.drawPending = false;
      const sel = this.selected;
      for (const p of this.people) {
        p.updateHandles();
        for (const h of p.handles) {
          const on = sel?.person === p && sel.bone === h.userData.bone;
          h.material.color.set(on ? 0xffee00 : sel?.person === p ? 0xffffff : 0xaaaaaa);
          h.scale.setScalar(on ? 1.3 : 1);
        }
      }
      this.renderer.render(this.world, this.camera);
    });
  }

  // ── 편집 ──
  pick(e) {
    const { T } = this,
      r = this.canvas.getBoundingClientRect(),
      ndc = new T.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1),
      v = new T.Vector3();
    let best = null,
      bestD = 14;
    for (const p of this.people)
      for (const h of p.handles) {
        v.copy(h.position).project(this.camera);
        const d = Math.hypot(((v.x - ndc.x) * r.width) / 2, ((v.y - ndc.y) * r.height) / 2);
        if (v.z < 1 && d < bestD) [bestD, best] = [d, h];
      }
    if (best) return this.select(best.userData.person, best.userData.bone);
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = this.raycaster.intersectObjects(this.people.map((p) => p.mesh), false)[0];
    this.select(hit?.object.userData.person ?? null, "root");
  }
  select(person, bone) {
    this.selected = person ? { person, bone } : null;
    if (person) this.ui.body.value = person.body;
    this.attach();
  }
  attach() {
    const s = this.selected;
    if (!s) this.tc.detach();
    else {
      const move = this.mode === "move";
      this.tc.setMode(move ? "translate" : "rotate");
      this.tc.setSpace(move ? "world" : "local");
      this.tc.attach(move ? s.person.group : s.person.bones[s.person.idx[s.bone]]);
    }
    this.updateInfo();
    this.requestDraw();
  }
  toggleMode() {
    this.mode = this.mode === "rotate" ? "move" : "rotate";
    this.ui.mode.setAttribute("aria-pressed", String(this.mode === "move"));
    if (this.mode === "move" && !this.selected && this.people[0]) this.select(this.people[0], "root");
    else this.attach();
  }
  endDrag() {
    const s = this.selected;
    if (s && this.mode === "rotate") {
      s.person.rebalanceWrist(s.bone);
      s.person.updateProcedural();
    }
    this.requestDraw();
  }
  target() {
    return this.selected?.person ?? this.people[0];
  }
  resetPose() {
    const p = this.target();
    if (!p) return;
    this.pushUndo();
    p.setState({ root_t: p.group.position.toArray() });
    this.requestDraw();
  }
  // 왼쪽 · 오른쪽 뼈의 회전을 맞바꾸고 몸의 YZ면에 비춘다(뼈대가 X로 대칭이다)
  mirror() {
    const p = this.target();
    if (!p) return;
    this.pushUndo();
    const { T } = this,
      old = p.pose.map((q) => q.clone()),
      rest = [];
    p.names.forEach((_, i) => {
      const par = p.rig.parents[i];
      rest[i] = (par >= 0 ? rest[par].clone() : new T.Quaternion()).multiply(p.bindQ[i]);
    });
    p.names.forEach((n, i) => {
      const j = p.idx[n.startsWith("l_") ? "r_" + n.slice(2) : n.startsWith("r_") ? "l_" + n.slice(2) : n];
      if (j === undefined) return;
      const D = rest[j].clone().multiply(old[j]).multiply(rest[j].clone().invert());
      p.pose[i].copy(rest[i]).invert().multiply(new T.Quaternion(D.x, -D.y, -D.z, D.w)).multiply(rest[i]);
    });
    p.pose.forEach((_, i) => p.applyBone(i));
    p.updateProcedural();
    p.group.position.x *= -1;
    this.requestDraw();
  }
  setBody(body) {
    const p = this.selected?.person ?? (this.people.length === 1 ? this.people[0] : null);
    if (!p || p.body === body) return;
    this.pushUndo();
    const i = this.people.indexOf(p),
      bone = this.selected?.bone;
    this.scene = this.getScene();
    this.scene.people[i].body = body;
    this.rebuild(bone ? { i, bone } : null);
  }
  addPerson() {
    this.pushUndo();
    this.scene = this.getScene();
    const n = this.scene.people.length,
      c = this.scene.camera,
      off = n === 0 ? 0 : (n % 2 ? 1 : -1) * 0.75 * Math.ceil(n / 2);
    // 카메라가 보는 자리의 바닥에 세운다. 앞을 보는 기본 장면이면 원점이다
    this.scene.people.push({ body: this.ui.body.value || "female", rotations: {}, root_t: [c.target[0] + off, Number(this.scene.floor_y) || 0, c.target[2]] });
    this.rebuild({ i: n, bone: "root" });
  }
  deletePerson() {
    const p = this.selected?.person;
    if (!p) return;
    this.pushUndo();
    this.scene = this.getScene();
    this.scene.people.splice(this.people.indexOf(p), 1);
    this.rebuild();
  }
  updateInfo() {
    const s = this.selected;
    this.ui.del.disabled = !s;
    this.ui.info.textContent =
      $t("pose3dEditor.help", { x: s ? $t("pose3dEditor.personStatus", { v: this.people.indexOf(s.person) + 1, x: this.mode === "move" ? $t("pose3dEditor.dragArrow") : $t("pose3dEditor.dragRing", { v: CONTROLS[s.bone] }) }) : this.people.length ? $t("pose3dEditor.clickJoint") : $t("pose3dEditor.addPerson") });
  }
}

export { Pose3DEditor };

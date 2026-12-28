// 3D 몸(MHR — Meta, Apache-2.0): 뼈대·스킨, OpenPose 관절 → 3D 자세 추정, 포즈 LLLite용 렌더링(검은 바탕, 음영 있는 몸, 보색 외곽선 4px).
// comfyui-kludge의 pose3d.py · pose_editor.py(MIT)를 옮긴 것 — 식과 상수를 바꾸지 않는다. 대조 시험은 tools/lllite/check_pose.py(파이썬과 같은 입력으로 비교).
// 자산은 export/lllite/export_rigs.py가 만든다(PATHS.lllite의 mhr_bodies.json · .bin). DOM · ort에 의존하지 않는다 — Node에서도 돈다.
//
// 장면(state) — kludge 3D Pose Editor의 값과 같은 형식이라 서로 옮겨 쓸 수 있다:
//   { version: 1, width, height, camera: { pos, target, fov(세로, 도) }, home_camera?, floor_y?,
//     people: [{ body, rotations: { 뼈: [x, y, z, w] }, root_t: [x, y, z], procedural? }] }
// 좌표는 미터, Y가 위, +X가 몸의 왼쪽, +Z가 몸의 앞. 3×3 행렬은 행 우선 9개 배열.

import { $t } from "./i18n.js";

const KP = ["nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri", "r_hip", "r_knee", "r_ank", "l_hip", "l_knee", "l_ank", "r_eye", "l_eye", "r_ear", "l_ear"];
const KP_BONE = { neck: "c_neck", r_sho: "r_uparm", r_elb: "r_lowarm", r_wri: "r_wrist", l_sho: "l_uparm", l_elb: "l_lowarm", l_wri: "l_wrist", r_hip: "r_upleg", r_knee: "r_lowleg", r_ank: "r_foot", l_hip: "l_upleg", l_knee: "l_lowleg", l_ank: "l_foot" };
const KP_FACE = { nose: "nose", r_eye: "right_eye", l_eye: "left_eye", r_ear: "right_ear", l_ear: "left_ear" };
const BODY_LABEL = { female: $t("pose3d.female"), male: $t("pose3d.male"), child: $t("pose3d.child"), mhr: $t("pose3d.defaultBody") };
const BODY_COLORS = ["#d6a85f", "#4fd0e0", "#d050d0", "#70d060"]; // 사람마다의 몸 색(포즈 LLLite가 학습한 색 순서)
const DEFAULT_CAMERA = { pos: [0, 0.95, 3.4], target: [0, 0.88, 0], fov: 36 };

// ── 벡터 · 행렬 ──
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => mul(a, 1 / norm(a));
const mid = (a, b) => mul(add(a, b), 0.5);
const mm = (a, b) => {
  const o = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return o;
};
const mv = (m, v) => [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
const tr = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
const inv = (m) => {
  const c0 = m[4] * m[8] - m[5] * m[7],
    c1 = m[5] * m[6] - m[3] * m[8],
    c2 = m[3] * m[7] - m[4] * m[6],
    d = 1 / (m[0] * c0 + m[1] * c1 + m[2] * c2);
  return [c0 * d, (m[2] * m[7] - m[1] * m[8]) * d, (m[1] * m[5] - m[2] * m[4]) * d, c1 * d, (m[0] * m[8] - m[2] * m[6]) * d, (m[2] * m[3] - m[0] * m[5]) * d, c2 * d, (m[1] * m[6] - m[0] * m[7]) * d, (m[0] * m[4] - m[1] * m[3]) * d];
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function quatMat([x, y, z, w]) {
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}
function matQuat(m) {
  const t = m[0] + m[4] + m[8];
  let q;
  if (t > 0) {
    const s = Math.sqrt(t + 1) * 2;
    q = [(m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s, 0.25 * s];
  } else {
    const i = m[0] >= m[4] && m[0] >= m[8] ? 0 : m[4] >= m[8] ? 1 : 2,
      j = (i + 1) % 3,
      k = (i + 2) % 3,
      at = (r, c) => m[r * 3 + c];
    const s = Math.sqrt(1 + at(i, i) - at(j, j) - at(k, k)) * 2;
    q = [0, 0, 0, (at(k, j) - at(j, k)) / s];
    q[i] = 0.25 * s;
    q[j] = (at(j, i) + at(i, j)) / s;
    q[k] = (at(k, i) + at(i, k)) / s;
  }
  const n = Math.hypot(...q);
  return q.map((v) => v / n);
}
const quatPose = (q) => {
  const n = Math.hypot(...q);
  return quatMat(q.map((v) => v / n));
};
function axisAngle(axis, ang) {
  const [x, y, z] = unit(axis),
    k = [0, -z, y, z, 0, -x, -y, x, 0],
    k2 = mm(k, k),
    s = Math.sin(ang),
    c = 1 - Math.cos(ang);
  return I3.map((v, i) => v + s * k[i] + c * k2[i]);
}
// a를 b로 보내는 가장 작은 회전
function rotBetween(a, b) {
  a = unit(a);
  b = unit(b);
  const v = cross(a, b),
    c = clamp(dot(a, b), -1, 1);
  if (c < -1 + 1e-9) {
    const m = a.map(Math.abs),
      e = [0, 0, 0];
    e[m.indexOf(Math.min(...m))] = 1;
    const x = unit(cross(a, e));
    return I3.map((d, i) => 2 * x[(i / 3) | 0] * x[i % 3] - d);
  }
  const k = [0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0],
    k2 = mm(k, k);
  return I3.map((d, i) => d + k[i] + k2[i] / (1 + c));
}
// r^t (회전의 일부)
function fracRot(r, t) {
  const ang = Math.acos(clamp((r[0] + r[4] + r[8] - 1) / 2, -1, 1));
  if (ang < 1e-9) return I3.slice();
  let axis = [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
  if (norm(axis) < 1e-9) {
    // 180도: (r + I) / 2 = 축·축ᵀ
    const m = r.map((v, i) => (v + I3[i]) / 2),
      c = [0, 1, 2].reduce((a, b) => (m[b * 4] > m[a * 4] ? b : a));
    axis = [m[c], m[3 + c], m[6 + c]];
  }
  return axisAngle(axis, ang * t);
}
// tr(Rᵀ M)이 가장 큰 회전 R — M의 극분해, 점 맞추기(Kabsch)의 답. 4×4 대칭 행렬의 가장 큰 고유벡터(사원수)로 구한다(Horn, Jacobi 회전).
function nearestRot(M) {
  const [a, b, c, d, e, f, g, h, i] = M;
  const N = [
    [a + e + i, h - f, c - g, d - b],
    [h - f, a - e - i, b + d, c + g],
    [c - g, b + d, e - a - i, f + h],
    [d - b, c + g, f + h, i - a - e],
  ];
  const V = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((s) => +(r === s)));
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0,
      all = 0;
    for (let p = 0; p < 4; p++) for (let q = 0; q < 4; q++) p === q ? (all += N[p][q] ** 2) : (off += N[p][q] ** 2);
    if (off <= 1e-32 * all) break;
    for (let p = 0; p < 3; p++)
      for (let q = p + 1; q < 4; q++) {
        if (!N[p][q]) continue;
        const th = (N[q][q] - N[p][p]) / (2 * N[p][q]),
          t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)),
          cs = 1 / Math.sqrt(t * t + 1),
          sn = t * cs;
        for (let k = 0; k < 4; k++) [N[k][p], N[k][q]] = [cs * N[k][p] - sn * N[k][q], sn * N[k][p] + cs * N[k][q]];
        for (let k = 0; k < 4; k++) [N[p][k], N[q][k]] = [cs * N[p][k] - sn * N[q][k], sn * N[p][k] + cs * N[q][k]];
        for (let k = 0; k < 4; k++) [V[k][p], V[k][q]] = [cs * V[k][p] - sn * V[k][q], sn * V[k][p] + cs * V[k][q]];
      }
  }
  const m = [0, 1, 2, 3].reduce((x, y) => (N[y][y] > N[x][x] ? y : x));
  return quatPose([V[1][m], V[2][m], V[3][m], V[0][m]]);
}
// x축은 그대로, y는 가깝게 맞춘 직교 틀(열 = x, y, z)
function basis(x, y) {
  x = unit(x);
  const z = unit(cross(x, y));
  y = cross(z, x);
  return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
}

// ── 몸 ──
class Rig {
  constructor(meta, bin, body) {
    const b = meta.bodies[body],
      nv = meta.vertices,
      at = (name, T, n) => new T(bin.buffer, bin.byteOffset + meta.layout[name], n);
    Object.assign(this, { body, names: meta.names, parents: meta.parents, n: meta.names.length, nv, k: meta.influences, proc: meta.proceduralRotations });
    this.idx = Object.fromEntries(meta.names.map((v, i) => [v, i]));
    this.localR = meta.localR;
    this.localS = meta.localS;
    this.localT = meta.names.map((_, i) => b.localT.slice(i * 3, i * 3 + 3));
    this.faces = at("faces", Uint16Array, meta.faces * 3);
    this.skinIdx = at("skinIdx", Uint8Array, nv * this.k);
    this.skinW = at("skinW", Float32Array, nv * this.k);
    this.verts = at("verts_" + body, Float32Array, nv * 3);
    this.landmarks = meta.landmarks;
    this.bind = this.globals(this.restPose());
    this.bindInv = this.bind.map(({ m, t }) => {
      const mi = inv(m);
      return { m: mi, t: mul(mv(mi, t), -1) };
    });
  }
  restPose() {
    return this.names.map(() => I3);
  }
  // pose: 뼈마다의 회전(결합 자세의 회전 다음에 적용) → 뼈마다의 { m, t }(세계 좌표)
  globals(pose, root = [0, 0, 0]) {
    const g = [];
    for (let i = 0; i < this.n; i++) {
      const s = this.localS[i],
        m = mm(this.localR[i], pose[i]).map((v) => v * s),
        p = this.parents[i];
      g[i] = p < 0 ? { m, t: this.localT[i] } : { m: mm(g[p].m, m), t: add(mv(g[p].m, this.localT[i]), g[p].t) };
    }
    return g.map(({ m, t }) => ({ m, t: add(t, root) }));
  }
  skin(g) {
    const { nv, k, skinIdx, skinW, verts } = this,
      out = new Float64Array(nv * 3),
      M = new Float64Array(this.n * 12);
    g.forEach(({ m, t }, i) => {
      const a = mm(m, this.bindInv[i].m),
        b = add(mv(m, this.bindInv[i].t), t);
      for (let r = 0; r < 3; r++) M.set([a[r * 3], a[r * 3 + 1], a[r * 3 + 2], b[r]], i * 12 + r * 4);
    });
    for (let v = 0; v < nv; v++) {
      const x = verts[v * 3],
        y = verts[v * 3 + 1],
        z = verts[v * 3 + 2];
      for (let j = v * k; j < (v + 1) * k; j++) {
        const w = skinW[j],
          o = skinIdx[j] * 12;
        if (!w) continue;
        for (let r = 0; r < 3; r++) out[v * 3 + r] += w * (M[o + r * 4] * x + M[o + r * 4 + 1] * y + M[o + r * 4 + 2] * z + M[o + r * 4 + 3]);
      }
    }
    return out;
  }
  keypoints(g, verts) {
    const out = KP.map((k) => (KP_BONE[k] ? g[this.idx[KP_BONE[k]]].t : null));
    for (const [k, name] of Object.entries(KP_FACE)) {
      const lm = this.landmarks[name];
      if (!lm) continue;
      const p = [0, 0, 0];
      lm.v.forEach((v, i) => {
        for (let c = 0; c < 3; c++) p[c] += verts[v * 3 + c] * lm.w[i];
      });
      out[KP.indexOf(k)] = p;
    }
    return out;
  }
  get rest() {
    return (this._rest ??= this.keypoints(this.bind, this.verts));
  }
}
// 자산 { meta, bin } → 체형 이름으로 Rig를 주는 함수
function makeRigs(meta, bin) {
  const made = {};
  const rigFor = (body) => {
    const b = meta.bodies[body] ? body : "female";
    return (made[b] ??= new Rig(meta, bin, b));
  };
  rigFor.bodies = Object.keys(meta.bodies);
  return rigFor;
}

// ── 3D 관절 위치 → 뼈 회전 ──
class Poser {
  constructor(rig) {
    this.rig = rig;
    this.pose = rig.restPose();
    this.root = [0, 0, 0];
    this.hinge = {};
    for (const [up, lo, bend] of [["l_uparm", "l_lowarm", 1], ["r_uparm", "r_lowarm", 1], ["l_upleg", "l_lowleg", -1], ["r_upleg", "r_lowleg", -1]]) {
      const u = sub(rig.bind[rig.idx[lo]].t, rig.bind[rig.idx[up]].t);
      this.hinge[up] = mv(tr(rig.bind[rig.idx[up]].m), unit(cross(u, [0, 0, bend])));
    }
  }
  g() {
    return this.rig.globals(this.pose, this.root);
  }
  rotateWorld(bone, w, g = this.g()) {
    const b = this.rig.idx[bone],
      p = this.rig.parents[b],
      m = mm(p >= 0 ? g[p].m : I3, this.rig.localR[b]);
    this.pose[b] = nearestRot(mm(mm(mm(inv(m), w), m), this.pose[b]));
  }
  aim(bone, child, dir) {
    const g = this.g(),
      i = this.rig.idx;
    this.rotateWorld(bone, rotBetween(sub(g[i[child]].t, g[i[bone]].t), dir), g);
  }
  // T: { 관절 이름: 3D 위치 }. 없는 관절은 기본 자세
  fit(T) {
    const i = this.rig.idx,
      has = (...k) => k.every((x) => x in T),
      at = (g, n) => g[i[n]].t;
    if (has("l_hip", "r_hip", "neck")) {
      const g = this.g();
      const cur = basis(sub(at(g, "l_upleg"), at(g, "r_upleg")), sub(at(g, "c_neck"), mid(at(g, "l_upleg"), at(g, "r_upleg"))));
      const want = basis(sub(T.l_hip, T.r_hip), sub(T.neck, mid(T.l_hip, T.r_hip)));
      this.rotateWorld("root", mm(want, tr(cur)), g);
    }
    const spine = ["c_spine0", "c_spine1", "c_spine2", "c_spine3"];
    if (has("l_sho", "r_sho", "neck", "l_hip", "r_hip"))
      spine.forEach((bone, k) => {
        const g = this.g();
        const cur = basis(sub(at(g, "l_uparm"), at(g, "r_uparm")), sub(at(g, "c_neck"), at(g, "c_spine1")));
        const want = basis(sub(T.l_sho, T.r_sho), sub(T.neck, add(mul(mid(T.l_hip, T.r_hip), 0.75), mul(T.neck, 0.25))));
        this.rotateWorld(bone, fracRot(mm(want, tr(cur)), 1 / (4 - k)), g);
      });
    if (has("l_hip", "r_hip")) {
      const g = this.g();
      this.root = add(this.root, sub(mid(T.l_hip, T.r_hip), mid(at(g, "l_upleg"), at(g, "r_upleg"))));
    }
    // 목과 어깨가 목표에 닿도록 척추를 조금씩 돌린다
    if (has("l_sho", "r_sho", "neck", "l_hip", "r_hip"))
      for (let it = 0; it < 12; it++)
        for (const bone of spine) {
          const g = this.g(),
            pivot = at(g, bone),
            M = new Array(9).fill(0);
          for (const [b, k] of [["c_neck", "neck"], ["l_uparm", "l_sho"], ["r_uparm", "r_sho"]]) {
            const p = sub(at(g, b), pivot),
              q = sub(T[k], pivot);
            for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[r * 3 + c] += q[r] * p[c];
          }
          this.rotateWorld(bone, fracRot(nearestRot(M), 0.5), g);
        }
    // 머리: 좌우는 귀(없으면 눈), 앞은 코
    const lat = [["l_ear", "r_ear"], ["l_eye", "r_eye"]].find((p) => has(...p));
    if (lat && has("nose", "neck")) {
      const [ka, kb] = lat.map((k) => KP.indexOf(k));
      const wantX = sub(T[lat[0]], T[lat[1]]),
        want = basis(wantX, cross(sub(T.nose, mid(T[lat[0]], T[lat[1]])), wantX));
      const turn = () => {
        const g = this.g(),
          kp = this.rig.keypoints(g, this.rig.skin(g)),
          x = sub(kp[ka], kp[kb]);
        return mm(want, tr(basis(x, cross(sub(kp[0], mid(kp[ka], kp[kb])), x))));
      };
      this.rotateWorld("c_neck", fracRot(turn(), 0.5));
      this.rotateWorld("c_head", turn());
    }
    for (const s of ["l_", "r_"])
      for (const [up, lo, end, ka, kb, kc] of [["uparm", "lowarm", "wrist", "sho", "elb", "wri"], ["upleg", "lowleg", "foot", "hip", "knee", "ank"]]) {
        const [a, b, c, U, L, E] = [ka, kb, kc, up, lo, end].map((x) => s + x);
        if (!has(a, b)) continue;
        const u = sub(T[b], T[a]);
        this.aim(U, L, u);
        if (!has(c)) continue;
        const f = sub(T[c], T[b]),
          hw = cross(u, f);
        if (norm(hw) > 1e-3 * norm(u) * norm(f) * 50) {
          const g = this.g(),
            h = mv(g[i[U]].m, this.hinge[U]),
            un = unit(u),
            ch = sub(h, mul(un, dot(h, un))),
            wh = sub(hw, mul(un, dot(hw, un)));
          if (norm(ch) > 1e-6 && norm(wh) > 1e-6) this.rotateWorld(U, axisAngle(un, Math.atan2(dot(cross(ch, wh), un), dot(ch, wh))), g);
        }
        this.aim(L, E, f);
      }
    return this.g();
  }
  rotations() {
    const out = {};
    this.pose.forEach((m, i) => {
      if (m !== I3) out[this.rig.names[i]] = matQuat(m);
    });
    return out;
  }
}

// ── 2D 관절 → 3D 목표 (카메라 기준: x 오른쪽, y 위, z 카메라 쪽) ──
const PAIRS = { sho: [[1, 5], [1, 2]], uarm: [[5, 6], [2, 3]], farm: [[6, 7], [3, 4]], torso: [[1, 11], [1, 8]], thigh: [[11, 12], [8, 9]], shin: [[12, 13], [9, 10]] };
// kp0: 관절 18개의 [x, y] 화소 좌표 또는 null
function lift(kp0, rig, tolerance = 0.8) {
  const kp = kp0.map((p) => (p ? [p[0], p[1]] : null)),
    rest = rig.rest;
  const ok = (...k) => k.every((i) => kp[i]),
    L = (a, b) => norm(sub(rest[a], rest[b])),
    d2 = (a, b) => Math.hypot(kp[a][0] - kp[b][0], kp[a][1] - kp[b][1]);
  if (!ok(1)) throw new Error($t("pose3d.noNeck"));
  const synthHips = !ok(8) && !ok(11),
    ratios = {};
  for (const [t, pairs] of Object.entries(PAIRS)) {
    const r = pairs.filter(([a, b]) => ok(a, b)).map(([a, b]) => d2(a, b) / L(a, b));
    if (r.length) ratios[t] = Math.max(...r);
  }
  const rs = Object.values(ratios).sort((a, b) => a - b);
  if (!rs.length) throw new Error($t("pose3d.noLimbs"));
  // 그린 비율이 몸과 다를 때가 많아 가운데값을 배율로 쓴다
  const sg = (rs[(rs.length - 1) >> 1] + rs[rs.length >> 1]) / 2;
  if (synthHips) {
    // 상반신 그림: 골반을 목 아래에 놓는다
    let down = [0, 1],
      lat = [1, 0];
    if (ok(2, 5)) {
      const v = [kp[5][0] - kp[2][0], kp[5][1] - kp[2][1]],
        n = Math.hypot(...v);
      lat = [v[0] / n, v[1] / n];
      down = [-lat[1], lat[0]];
      if (down[1] < 0) down = [-down[0], -down[1]];
    }
    const m = L(1, 11) * sg * 0.98;
    for (const [k, s] of [[11, 1], [8, -1]]) kp[k] = [0, 1].map((c) => kp[1][c] + down[c] * m + s * lat[c] * Math.abs(rest[k][0]) * sg);
  }
  const eff = (t) => (t in ratios ? Math.max(ratios[t], tolerance * sg) : sg);
  const dz = (a, b, t) => Math.sqrt(Math.max(0, (eff(t) * L(a, b)) ** 2 - d2(a, b) ** 2)) / eff(t);
  let P = new Array(18).fill(null);
  const X = (k) => [kp[k][0] / sg, -kp[k][1] / sg, 0];
  P[1] = X(1);
  // 몸의 왼쪽 어깨가 그림 오른쪽이면 카메라를 본다
  let facing = 1;
  if (ok(2, 5)) facing = kp[5][0] > kp[2][0] ? 1 : -1;
  else if (ok(8, 11)) facing = kp[11][0] > kp[8][0] ? 1 : -1;
  let yaw = 0;
  for (const [a, b] of [[17, 16], [15, 14]])
    if (ok(0, a, b)) {
      yaw = Math.sign(kp[0][0] - (kp[a][0] + kp[b][0]) / 2);
      break;
    }
  if (!yaw && ok(0) && ok(16) !== ok(17)) yaw = ok(16) ? 1 : -1;
  const latZ = -(yaw || 1) * facing;
  for (const b of [5, 2])
    if (ok(1, b)) {
      P[b] = X(b);
      P[b][2] = (b === 5 ? 1 : -1) * latZ * dz(1, b, "sho");
    }
  for (const k of [11, 8]) if (ok(k)) P[k] = X(k);
  // 골반 깊이: 목이 골반보다 앞에 오는 쪽
  let best = null;
  for (const sgn of [1, -1]) {
    const Q = P.map((p) => p && p.slice());
    for (const k of [11, 8]) if (ok(k)) Q[k][2] = P[1][2] + sgn * dz(1, k, "torso");
    if (ok(8, 11)) {
      const mz = (Q[8][2] + Q[11][2]) / 2,
        hz = (0.5 * Math.sqrt(Math.max(0, (eff("torso") * 2 * Math.abs(rest[11][0])) ** 2 - d2(8, 11) ** 2))) / sg;
      Q[11][2] = mz + latZ * hz;
      Q[8][2] = mz - latZ * hz;
    }
    const mh = ok(8, 11) ? mid(Q[8], Q[11]) : Q[ok(11) ? 11 : 8],
      up = sub(Q[1], mh),
      f = cross(ok(2, 5) ? sub(Q[5], Q[2]) : sub(Q[11] ?? mh, Q[8] ?? mh), up),
      lean = dot(up, mul(f, 1 / (norm(f) + 1e-12)));
    if (!best || lean > best.lean + 1e-9) best = { lean, Q };
  }
  P = best.Q;
  const mh = ok(8, 11) ? mid(P[8], P[11]) : P[ok(11) ? 11 : 8],
    up = unit(sub(P[1], mh));
  let latv = ok(2, 5) ? sub(P[5], P[2]) : ok(8, 11) ? sub(P[11], P[8]) : [facing, 0, 0];
  latv = unit(sub(latv, mul(up, dot(latv, up))));
  const fwd = cross(latv, up);
  // 팔다리: 깊이의 앞뒤 네 가지 중 가장 그럴듯한 것
  for (const [a, b, c, tu, tl, arm] of [[5, 6, 7, "uarm", "farm", true], [2, 3, 4, "uarm", "farm", true], [11, 12, 13, "thigh", "shin", false], [8, 9, 10, "thigh", "shin", false]]) {
    if (!ok(a, b)) continue;
    let pick = null;
    for (const s1 of [1, -1])
      for (const s2 of ok(c) ? [1, -1] : [1]) {
        const pb = X(b);
        pb[2] = P[a][2] + s1 * dz(a, b, tu);
        const u = sub(pb, P[a]);
        if (norm(u) < 1e-9) continue;
        const un = unit(u);
        let pen = 0,
          pc = null;
        if (ok(c)) {
          pc = X(c);
          pc[2] = pb[2] + s2 * dz(b, c, tl);
          const f = sub(pc, pb),
            h = cross(un, mul(f, 1 / (norm(f) + 1e-12))),
            nat = cross(un, arm ? fwd : mul(fwd, -1));
          if (norm(h) > 0.15 && norm(nat) > 0.15) pen += Math.max(0, -0.2 - dot(unit(h), unit(nat))) * 2;
        }
        pen += Math.max(0, (arm ? -0.5 : -0.4) - dot(un, fwd)) * 3 - 0.05 * dot(un, fwd);
        if (!pick || pen < pick.pen) pick = { pen, pb, pc };
      }
    if (!pick) continue;
    P[b] = pick.pb;
    if (pick.pc) P[c] = pick.pc;
  }
  // 머리: 좌우 돌림은 코와 귀(눈) 가운데의 차이, 끄덕임은 코 높이, 기울임은 귀(눈) 선
  for (const [ri, li] of [[16, 17], [14, 15]]) {
    if (!ok(0, ri, li)) continue;
    const half = Math.abs(rest[li][0] - rest[ri][0]) / 2,
      nose = sub(rest[0], mid(rest[ri], rest[li])),
      w = d2(li, ri) / 2,
      [p, q] = facing > 0 ? [li, ri] : [ri, li],
      roll = Math.atan2(-(kp[p][1] - kp[q][1]), kp[p][0] - kp[q][0]),
      cr = Math.cos(-roll),
      sr = Math.sin(-roll),
      ox = kp[0][0] - (kp[li][0] + kp[ri][0]) / 2,
      oy = kp[0][1] - (kp[li][1] + kp[ri][1]) / 2;
    const yw = Math.atan((((cr * ox + sr * oy) / Math.max(w, 1e-6)) * half) / nose[2]),
      scale = w / (half * Math.max(Math.cos(yw), 0.2)),
      cv = -(-sr * ox + cr * oy) / scale,
      B = nose[2] * Math.cos(yw),
      phi = Math.atan2(B, nose[1]),
      ac = Math.acos(clamp(cv / Math.hypot(nose[1], B), -1, 1));
    const pitch = Math.abs(ac - phi) < Math.abs(-ac - phi) ? ac - phi : -ac - phi;
    const R = mm(mm(axisAngle([0, 0, 1], roll), axisAngle([0, 1, 0], yw)), axisAngle([1, 0, 0], pitch));
    const base = mv(R, sub(rest[0], rest[1]))[2];
    for (const k of [0, 14, 15, 16, 17]) {
      const v = mv(R, sub(rest[k], rest[0]));
      P[k] = add(X(0), v);
      P[k][2] = P[1][2] + base + v[2];
    }
    break;
  }
  const T = {};
  P.forEach((p, k) => {
    if (p) T[KP[k]] = p;
  });
  return { T, scale: sg };
}

// 2D 관절(사람마다 18개) → 장면. 카메라는 원점에서 -z를 본다 — 그린 자리에 그대로 겹치게
function sceneFromKeypoints(people, W, H, rigFor, { body = "female", fov = 36, tolerance = 0.8 } = {}) {
  const f = H / 2 / Math.tan((fov * Math.PI) / 360),
    rig = rigFor(body),
    out = [],
    errors = [];
  let depth = 0,
    floor = Infinity;
  for (const kp of people) {
    let l;
    try {
      l = lift(kp, rig, tolerance);
    } catch (e) {
      errors.push(e.message);
      continue;
    }
    const s = l.scale,
      D = f / s,
      T = {};
    for (const [k, p] of Object.entries(l.T)) T[k] = [((p[0] - W / 2 / s) * (D - p[2])) / D, ((p[1] + H / 2 / s) * (D - p[2])) / D, -D + p[2]];
    const poser = new Poser(rig),
      g = poser.fit(T);
    out.push({ body: rig.body, rotations: poser.rotations(), root_t: poser.root, procedural: false });
    depth += -g[rig.idx.root].t[2];
    floor = Math.min(floor, Math.min(g[rig.idx.l_foot].t[1], g[rig.idx.r_foot].t[1]) - rig.bind[rig.idx.l_foot].t[1]);
  }
  if (!out.length) throw new Error(errors[0] ?? $t("pose3d.noPerson"));
  const camera = { pos: [0, 0, 0], target: [0, 0, -Math.max(0.5, depth / out.length)], fov };
  return { version: 1, width: W, height: H, camera, home_camera: structuredClone(camera), floor_y: floor, people: out };
}

// ── OpenPose 그림 ──
const COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]];
const COLORS_ALEKPET = [[0, 0, 255], [255, 0, 0], [255, 170, 0], [255, 255, 0], [255, 85, 0], ...COLORS.slice(4, 12), ...COLORS.slice(13)];
const LIMBS = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13], [1, 0], [0, 14], [14, 16], [0, 15], [15, 17]];
const PARENT = { 2: 1, 5: 1, 8: 1, 11: 1, 0: 1, 3: 2, 6: 5, 9: 8, 12: 11, 14: 0, 15: 0, 4: 3, 7: 6, 10: 9, 13: 12, 16: 14, 17: 15 };
const ORDER = [2, 5, 8, 11, 0, 3, 6, 9, 12, 14, 15, 4, 7, 10, 13, 16, 17];

// 같은 색(허용 오차 안)으로 이어진 덩어리들의 [크기, x, y]
function blobs(rgb, W, H, [r, g, b], tol, minPx) {
  const m = new Uint8Array(W * H);
  let any = false;
  for (let i = 0; i < m.length; i++)
    if (Math.abs(rgb[i * 3] - r) <= tol && Math.abs(rgb[i * 3 + 1] - g) <= tol && Math.abs(rgb[i * 3 + 2] - b) <= tol) any = m[i] = 1;
  const out = [];
  if (!any) return out;
  for (let i = 0; i < m.length; i++) {
    if (!m[i]) continue;
    const st = [i];
    let n = 0,
      sx = 0,
      sy = 0;
    m[i] = 0;
    while (st.length) {
      const p = st.pop(),
        x = p % W,
        y = (p / W) | 0;
      n++;
      sx += x;
      sy += y;
      if (x > 0 && m[p - 1]) (m[p - 1] = 0), st.push(p - 1);
      if (x < W - 1 && m[p + 1]) (m[p + 1] = 0), st.push(p + 1);
      if (y > 0 && m[p - W]) (m[p - W] = 0), st.push(p - W);
      if (y < H - 1 && m[p + W]) (m[p + W] = 0), st.push(p + W);
    }
    if (n >= minPx) out.push([n, sx / n + 0.5, sy / n + 0.5]);
  }
  return out;
}
// 덩어리 → 사람: 목 하나에 한 사람, 나머지 관절은 가장 가까운 부모 관절에
function groupPeople(comps) {
  const people = comps[1]
    .slice()
    .sort((a, b) => b[0] - a[0] || b[1] - a[1] || b[2] - a[2])
    .map(([, x, y]) => {
      const p = new Array(18).fill(null);
      p[1] = [x, y];
      return p;
    });
  for (const k of ORDER) {
    const pairs = [];
    people.forEach((p, j) => {
      const par = p[PARENT[k]];
      if (par) comps[k].forEach(([, x, y], c) => pairs.push([Math.hypot(x - par[0], y - par[1]), j, c]));
    });
    pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const up = new Set(),
      uc = new Set();
    for (const [, j, c] of pairs) {
      if (up.has(j) || uc.has(c)) continue;
      people[j][k] = [comps[k][c][1], comps[k][c][2]];
      up.add(j);
      uc.add(c);
    }
  }
  return people.sort((a, b) => a[1][0] - b[1][0]);
}
// OpenPose 색 그림(검은 바탕) → 사람마다의 관절 18개. 표준 색 순서와 AlekPet 노드의 순서 가운데 맞는 쪽
function decodeOpenpose(rgb, W, H, tol = 12, minPx = 4) {
  let best = null;
  for (const pal of [COLORS, COLORS_ALEKPET]) {
    const comps = pal.map((c) => blobs(rgb, W, H, c, tol, minPx)),
      people = groupPeople(comps);
    let score = comps.filter((c) => c.length).length;
    const p = people[0];
    if (p && p[2] && p[5]) {
      const off = Math.hypot(p[1][0] - (p[2][0] + p[5][0]) / 2, p[1][1] - (p[2][1] + p[5][1]) / 2);
      score += off < 0.5 * Math.hypot(p[2][0] - p[5][0], p[2][1] - p[5][1]) + 1 ? 2 : -2;
    }
    if (!best || score > best.score) best = { score, people };
  }
  return best.people;
}
// 사람마다의 관절([x, y] 또는 null) → OpenPose 그림(RGB 바이트). 계단 없이 매끈하게 하지 않는다 — 관절 색을 그대로 읽을 수 있게
function drawOpenpose(people, W, H, stick = 4, radius = 4) {
  const out = new Uint8Array(W * H * 3);
  const paint = (x0, x1, y0, y1, inside, col) => {
    x0 = Math.max(Math.floor(x0), 0);
    y0 = Math.max(Math.floor(y0), 0);
    x1 = Math.min(Math.ceil(x1) + 1, W);
    y1 = Math.min(Math.ceil(y1) + 1, H);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (inside(x + 0.5, y + 0.5)) out.set(col, (y * W + x) * 3);
  };
  for (const kp of people)
    LIMBS.forEach(([a, b], li) => {
      if (!kp[a] || !kp[b]) return;
      const [xa, ya] = kp[a],
        [xb, yb] = kp[b],
        mx = (xa + xb) / 2,
        my = (ya + yb) / 2,
        half = Math.max(Math.hypot(xb - xa, yb - ya) / 2, 1e-6),
        c = (xb - xa) / (2 * half),
        s = (yb - ya) / (2 * half),
        r = half + stick;
      const inside = (x, y) => (((x - mx) * c + (y - my) * s) / half) ** 2 + ((-(x - mx) * s + (y - my) * c) / stick) ** 2 <= 1;
      paint(mx - r, mx + r, my - r, my + r, inside, COLORS[li].map((v) => Math.trunc(v * 0.6)));
    });
  for (const kp of people)
    kp.forEach((p, k) => {
      if (p) paint(p[0] - radius, p[0] + radius, p[1] - radius, p[1] + radius, (x, y) => (x - p[0]) ** 2 + (y - p[1]) ** 2 <= radius * radius, COLORS[k]);
    });
  return out;
}

// ── 렌더링 ──
const hexRgb = (s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16) / 255);
const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = (c) => (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.max(c, 1e-12) ** (1 / 2.4) - 0.055);
// 외곽선 색 = 몸 색의 보색(색상 반대, 명도 0.5, 채도 1)
function outlineColor(rgb) {
  const mx = Math.max(...rgb),
    mn = Math.min(...rgb),
    l = (mx + mn) / 2,
    d = mx - mn;
  if (!d || (l <= 0.5 ? d / (mx + mn) : d / (2 - mx - mn)) < 0.08) return l > 0.5 ? [1, 0, 0.8] : [0, 1, 1];
  const [r, g, b] = rgb;
  const h = (r === mx ? (g - b) / d : g === mx ? 2 + (b - r) / d : 4 + (r - g) / d) / 6 + 0.5;
  return [1 / 3, 0, -1 / 3].map((o) => {
    const t = (((h + o) % 1) + 1) % 1;
    return t < 1 / 6 ? 6 * t : t < 1 / 2 ? 1 : t < 2 / 3 ? (2 / 3 - t) * 6 : 0;
  });
}
const Z_SCALE = 2 ** 36,
  Z_MAX = 2 ** 40 - 1;

// bodies: [{ verts: Float64Array(3n), faces, color: "#rrggbb" }] → RGB 바이트
function renderBodies(bodies, cam, W, H, outline = 4) {
  const out = new Uint8Array(W * H * 3),
    zbuf = new Float64Array(W * H).fill(-1),
    who = new Int32Array(W * H).fill(-1), // 몸 번호 × 2 + (외곽선 1)
    face = new Int32Array(W * H);
  const fwd = unit(sub(cam.target, cam.pos)),
    right = unit(cross(fwd, [0, 1, 0])),
    up = cross(right, fwd),
    f = H / 2 / Math.tan((cam.fov * Math.PI) / 360);
  const raster = (xy, z, faces, use, id) => {
    for (let t = 0; t < faces.length / 3; t++) {
      if (use && !use[t]) continue;
      const a = faces[t * 3],
        b = faces[t * 3 + 1],
        c = faces[t * 3 + 2];
      if (!(z[a] > 0 && z[b] > 0 && z[c] > 0)) continue;
      const ax = xy[a * 2], ay = xy[a * 2 + 1], bx = xy[b * 2], by = xy[b * 2 + 1], cx = xy[c * 2], cy = xy[c * 2 + 1];
      const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      if (!(Math.abs(area) > 1e-12)) continue;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))),
        x1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx))),
        y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))),
        y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
      const ia = 1 / z[a], ib = 1 / z[b], ic = 1 / z[c];
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const px = x + 0.5,
            py = y + 0.5,
            w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area,
            w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area,
            w2 = 1 - w0 - w1;
          if (w0 < 0 || w1 < 0 || w2 < 0) continue;
          const key = clamp(Math.floor((w0 * ia + w1 * ib + w2 * ic) * Z_SCALE), 0, Z_MAX),
            i = y * W + x;
          if (key < zbuf[i]) continue;
          zbuf[i] = key;
          who[i] = id;
          face[i] = t;
        }
    }
  };
  const made = bodies.map(({ verts, faces, color }) => {
    const n = verts.length / 3,
      xy = new Float64Array(n * 2),
      z = new Float64Array(n),
      vn = new Float64Array(n * 3);
    for (let v = 0; v < n; v++) {
      const rx = verts[v * 3] - cam.pos[0], ry = verts[v * 3 + 1] - cam.pos[1], rz = verts[v * 3 + 2] - cam.pos[2];
      z[v] = rx * fwd[0] + ry * fwd[1] + rz * fwd[2];
      xy[v * 2] = W / 2 + (f * (rx * right[0] + ry * right[1] + rz * right[2])) / z[v];
      xy[v * 2 + 1] = H / 2 - (f * (rx * up[0] + ry * up[1] + rz * up[2])) / z[v];
    }
    const nf = faces.length / 3;
    let front = 0;
    for (let t = 0; t < nf; t++) {
      const a = faces[t * 3], b = faces[t * 3 + 1], c = faces[t * 3 + 2];
      const ux = verts[b * 3] - verts[a * 3], uy = verts[b * 3 + 1] - verts[a * 3 + 1], uz = verts[b * 3 + 2] - verts[a * 3 + 2];
      const wx = verts[c * 3] - verts[a * 3], wy = verts[c * 3 + 1] - verts[a * 3 + 1], wz = verts[c * 3 + 2] - verts[a * 3 + 2];
      const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
      for (const v of [a, b, c]) {
        vn[v * 3] += nx;
        vn[v * 3 + 1] += ny;
        vn[v * 3 + 2] += nz;
      }
      if (nx * fwd[0] + ny * fwd[1] + nz * fwd[2] < 0) front += (xy[b * 2] - xy[a * 2]) * (xy[c * 2 + 1] - xy[a * 2 + 1]) - (xy[b * 2 + 1] - xy[a * 2 + 1]) * (xy[c * 2] - xy[a * 2]);
    }
    const hxy = new Float64Array(n * 2);
    for (let v = 0; v < n; v++) {
      const l = Math.max(Math.hypot(vn[v * 3], vn[v * 3 + 1], vn[v * 3 + 2]), 1e-12);
      const x = (vn[v * 3] /= l), y = (vn[v * 3 + 1] /= l), w = (vn[v * 3 + 2] /= l);
      const px = x * right[0] + y * right[1] + w * right[2],
        py = -(x * up[0] + y * up[1] + w * up[2]),
        pl = Math.max(Math.hypot(px, py), 1e-9);
      hxy[v * 2] = xy[v * 2] + (px / pl) * outline;
      hxy[v * 2 + 1] = xy[v * 2 + 1] + (py / pl) * outline;
    }
    return { verts, faces, xy, z, vn, hxy, front, albedo: hexRgb(color).map(toLinear), line: outlineColor(hexRgb(color)).map((v) => Math.round(v * 255)) };
  });
  const frontSign = Math.sign(made.reduce((s, b) => s + b.front, 0));
  made.forEach((b, i) => raster(b.xy, b.z, b.faces, null, i * 2));
  // 외곽선: 법선 쪽으로 outline화소 밀어낸 몸의 뒷면만 그린다
  if (outline > 0)
    made.forEach((b, i) => {
      const back = new Uint8Array(b.faces.length / 3);
      for (let t = 0; t < back.length; t++) {
        const p = b.faces[t * 3] * 2, q = b.faces[t * 3 + 1] * 2, r = b.faces[t * 3 + 2] * 2, h = b.hxy;
        back[t] = +(Math.sign((h[q] - h[p]) * (h[r + 1] - h[p + 1]) - (h[q + 1] - h[p + 1]) * (h[r] - h[p])) !== frontSign);
      }
      raster(b.hxy, b.z, b.faces, back, i * 2 + 1);
    });
  // 음영: 반구광 + 주광, GGX 반사(거칠기 0.38), ACES 톤매핑 — three.js의 MeshStandardMaterial에 가깝게
  const L = unit([-2, 3.05, 3]),
    sky = hexRgb("#c9dcff").map(toLinear),
    ground = hexRgb("#253044").map(toLinear),
    a2 = 0.38 ** 4,
    k = 0.38 ** 2 / 2;
  for (let i = 0; i < who.length; i++) {
    if (who[i] < 0) continue;
    const b = made[who[i] >> 1];
    if (who[i] & 1) {
      out.set(b.line, i * 3);
      continue;
    }
    const v = [0, 1, 2].map((j) => b.faces[face[i] * 3 + j]),
      [p, q, r] = v.map((j) => [b.xy[j * 2], b.xy[j * 2 + 1]]),
      px = (i % W) + 0.5,
      py = ((i / W) | 0) + 0.5,
      area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    const w0 = ((q[0] - px) * (r[1] - py) - (q[1] - py) * (r[0] - px)) / area,
      w1 = ((r[0] - px) * (p[1] - py) - (r[1] - py) * (p[0] - px)) / area,
      w = [w0, w1, 1 - w0 - w1].map((x, j) => x / b.z[v[j]]),
      ws = w[0] + w[1] + w[2];
    const n3 = [0, 0, 0],
      pt = [0, 0, 0];
    for (let j = 0; j < 3; j++)
      for (let c = 0; c < 3; c++) {
        n3[c] += (b.vn[v[j] * 3 + c] * w[j]) / ws;
        pt[c] += (b.verts[v[j] * 3 + c] * w[j]) / ws;
      }
    let n = unit(n3);
    const view = unit(sub(cam.pos, pt));
    if (dot(n, view) < 0) n = mul(n, -1);
    const ndl = Math.max(dot(n, L), 0),
      ndh = Math.max(dot(n, unit(add(L, view))), 0),
      ndv = Math.max(dot(n, view), 1e-4);
    const D = a2 / (Math.PI * (ndh * ndh * (a2 - 1) + 1) ** 2),
      G = (ndl / (ndl * (1 - k) + k)) * (ndv / (ndv * (1 - k) + k)),
      spec = ((D * G * 0.04) / (4 * Math.max(ndl, 1e-4) * ndv)) * 3.2 * ndl;
    const c = b.albedo.map((al, j) => ((al / Math.PI) * (1.7 * (ground[j] + (sky[j] - ground[j]) * (0.5 * n[1] + 0.5)) + 3.2 * ndl) + spec) / 0.6);
    const m = [0.59719 * c[0] + 0.35458 * c[1] + 0.04823 * c[2], 0.076 * c[0] + 0.90834 * c[1] + 0.01566 * c[2], 0.0284 * c[0] + 0.13383 * c[1] + 0.83777 * c[2]].map((x) => (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.432951) + 0.238081));
    const t = [1.60475 * m[0] - 0.53108 * m[1] - 0.07367 * m[2], -0.10208 * m[0] + 1.10813 * m[1] - 0.00605 * m[2], -0.00327 * m[0] - 0.07276 * m[1] + 1.07602 * m[2]];
    for (let j = 0; j < 3; j++) out[i * 3 + j] = Math.round(toSrgb(clamp(t[j], 0, 1)) * 255);
  }
  return out;
}
// 장면 → 조건 그림(RGB 바이트). 세로 화각이 기준이라 W·H의 비율이 장면과 달라도 세로 구도는 같다
function renderScene(state, W, H, rigFor, outline = 4) {
  const bodies = state.people.map((p, i) => {
    const rig = rigFor(p.body),
      pose = rig.restPose();
    for (const [name, q] of Object.entries(p.rotations ?? {})) if (name in rig.idx && q.length === 4 && Math.hypot(...q) > 1e-9) pose[rig.idx[name]] = quatPose(q);
    return { verts: rig.skin(rig.globals(pose, p.root_t ?? [0, 0, 0])), faces: rig.faces, color: BODY_COLORS[i % BODY_COLORS.length] };
  });
  return renderBodies(bodies, { ...DEFAULT_CAMERA, ...state.camera }, W, H, outline);
}
const defaultScene = (W, H) => ({ version: 1, width: W, height: H, camera: structuredClone(DEFAULT_CAMERA), people: [{ body: "female", rotations: {}, root_t: [0, 0, 0] }] });

export { BODY_COLORS, BODY_LABEL, COLORS, DEFAULT_CAMERA, KP, LIMBS, decodeOpenpose, defaultScene, drawOpenpose, lift, makeRigs, matQuat, renderScene, sceneFromKeypoints };

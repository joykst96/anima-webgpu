// LoRA 변환 워커: safetensors 파싱 + 슬롯 배치. 랭크의 합이 슬롯보다 클 때만 ΔW를 SVD로 줄인다.
const MAX_RANK = 128; // 슬롯 하나의 최대 랭크(그래프의 슬롯을 실제 랭크에 맞출 때)
let svdDecompose = null;
const svdReady = import('https://cdn.jsdelivr.net/npm/svd-js@1.1.1/build-es/svd.js').then(m => { svdDecompose = m.default; });

// safetensors 읽기 · fp16 → fp32 · LoRA 키 분류는 변환기와 같은 모듈(js/safetensors.js)을 쓴다 — 여기에 따로 두지 않는다.
import { $t } from "../js/i18n.js";
import { classifyLoraKey, parseSafetensors, tensorF32 } from '../js/safetensors.js';

// srcFile = parseSafetensors의 결과({ tensors, buffer }), t = 그 tensors의 항목
const readTensorF32 = (srcFile, t) => tensorF32(new Uint8Array(srcFile.buffer, t.off, t.len), t.dtype);

// 열들을 직교화한다(수정 그람-슈미트, 제자리). cols = Q·R — R은 행 우선 rt×rt 위삼각. 다른 열로 만들 수 있는 열은 0으로 둔다
function qr(cols) {
  const n = cols.length, R = new Float64Array(n * n);
  const dot = (x, y) => { let s = 0; for (let k = 0; k < x.length; k++) s += x[k] * y[k]; return s; };
  for (let j = 0; j < n; j++) {
    const c = cols[j], before = Math.sqrt(dot(c, c));
    for (let i = 0; i < j; i++) {
      const q = cols[i], r = R[i * n + j] = dot(q, c);
      if (r) for (let k = 0; k < c.length; k++) c[k] -= r * q[k];
    }
    const norm = Math.sqrt(dot(c, c));
    if (norm <= 1e-10 * before) { c.fill(0); continue; }
    R[j * n + j] = norm;
    for (let k = 0; k < c.length; k++) c[k] /= norm;
  }
  return R;
}
// 랭크의 합이 슬롯보다 큰 층을 줄인다: ΔW = Σᵢ sᵢ·upᵢ·downᵢ 의 가장 큰 성분 R개만 남긴다(ΔW에 가장 가까운 랭크 R).
// ΔW = U·Dᵀ (U = [upᵢ·sᵢ], D = [downᵢᵀ]) = Qu·(Ru·Rdᵀ)·Qdᵀ — 작은 rt×rt 행렬만 SVD하면 된다.
// 결과는 슬롯 규약 y += B(Ax)에 맞춘 A (K×R) · B (R×N).
function mergeModule(contribs, K, N, R) {
  const U = [], D = [];
  for (const c of contribs)
    for (let j = 0; j < c.r; j++) {
      U.push(Float64Array.from({ length: N }, (_, n) => c.up[n * c.r + j] * c.scale));
      D.push(Float64Array.from(c.down.subarray(j * K, (j + 1) * K)));
    }
  const rt = U.length, Ru = qr(U), Rd = qr(D);
  const S = Array.from({ length: rt }, (_, i) => Array.from({ length: rt }, (_, j) => {
    let s = 0;
    for (let k = Math.max(i, j); k < rt; k++) s += Ru[i * rt + k] * Rd[j * rt + k];
    return s;
  }));
  const { u, v, q } = svdDecompose(S, true, true);
  const idx = [...q.keys()].sort((a, b) => q[b] - q[a]); // svd-js의 q는 정렬돼 있지 않다
  const energy = (ii) => ii.reduce((s, i) => s + q[i] ** 2, 0), all = energy(idx), lost = energy(idx.splice(R));
  const A = new Float32Array(K * R), B = new Float32Array(R * N), a = new Float64Array(K), b = new Float64Array(N);
  for (const [jj, c] of idx.entries()) {
    a.fill(0);
    b.fill(0);
    for (let r = 0; r < rt; r++) {
      const x = v[r][c], y = u[r][c] * q[c], d = D[r], w = U[r];
      for (let k = 0; k < K; k++) a[k] += d[k] * x;
      for (let n = 0; n < N; n++) b[n] += w[n] * y;
    }
    for (let k = 0; k < K; k++) A[k * R + jj] = a[k];
    B.set(b, jj * N);
  }
  return { A, B, lost, all }; // lost · all = 버린 성분 · 전체 성분의 크기(제곱합)
}

// LoRA들을 슬롯에 넣는다. 층마다 랭크의 합이 슬롯보다 작거나 같으면 줄이지 않고 나란히 놓고(A = [downᵢᵀ], B = [upᵢ·sᵢ]ᵀ — ΔW와 정확히 같다),
// 넘을 때만 위의 SVD로 줄인다. 강도(weight)는 여러 개일 때만 여기서 곱한다 — 하나면 그래프 입력 lora_scale이 곱해서 슬라이더가 바로 반영된다.
// sized: 그래프의 슬롯을 실제 랭크에 맞출 수 있다(js/onnx-lora.js) — layout { key: { r, a, b } }(랭크와 A · B의 바이트 위치)를 정해 돌려준다.
//        아니면 manifest의 고정 배치(랭크 48, 남는 칸은 0)를 쓴다.
function convertLora(items, manifest, sized) {
  const multi = items.length > 1;
  const perLora = items.map((it) => {
    const mods = new Map(), skip = { te: 0, unknown: 0 };
    for (const [k, t] of it.src.tensors) {
      const c = classifyLoraKey(k);
      if (c.skip) { skip[c.skip === 'te' ? 'te' : 'unknown']++; continue; }
      if (!mods.has(c.mod)) mods.set(c.mod, {});
      mods.get(c.mod)[c.role] = t;
    }
    return { it, mods, skip, seen: new Set() };
  });
  // (1) 층마다 들어갈 LoRA와 자리
  let missing = 0, mismatch = 0, size = 0;
  const plan = [], layout = {};
  for (const e of manifest.entries) {
    const km = e.key.match(/^b(\d+)_(.+)$/), srcMod = `blocks_${km[1]}_${km[2]}`;
    const parts = [];
    for (const pl of perLora) {
      const ent = pl.mods.get(srcMod);
      if (!ent || !ent.down || !ent.up) continue;
      const [r, K] = ent.down.shape, N = ent.up.shape[0];
      if (K !== e.K || N !== e.N || ent.up.shape[1] !== r) { mismatch++; continue; }
      pl.seen.add(srcMod);
      if (multi && !pl.it.weight) continue; // 강도 0
      parts.push({ src: pl.it.src, ent, r, weight: multi ? pl.it.weight : 1 });
    }
    if (!parts.length) { missing++; continue; }
    let at = { r: manifest.rank, a: e.A.offset, b: e.B.offset };
    if (sized) {
      const r = Math.min(parts.reduce((s, p) => s + p.r, 0), MAX_RANK);
      at = { r, a: size, b: size + e.K * r * 4 };
      size = at.b + r * e.N * 4;
    }
    layout[e.key] = at;
    plan.push({ e, parts, at });
  }
  if (!sized) size = manifest.entries.reduce((m, e) => Math.max(m, e.B.offset + manifest.rank * e.N * 4), 0);
  // (2) 채우기
  const out = new Float32Array(size / 4);
  let cut = 0, lost = 0, all = 0;
  for (const [i, { e, parts, at }] of plan.entries()) {
    if ((i & 31) === 31) self.postMessage({ type: 'progress', value: 0.1 + 0.85 * i / plan.length });
    const { K, N } = e, { r: R } = at, A = at.a / 4, B = at.b / 4;
    const contribs = parts.map(({ src, ent, r, weight }) => ({
      r, down: readTensorF32(src, ent.down), up: readTensorF32(src, ent.up), // (r, K) · (N, r)
      scale: (ent.alpha ? readTensorF32(src, ent.alpha)[0] : r) / r * weight,
    }));
    if (contribs.reduce((s, c) => s + c.r, 0) > R) {
      const m = mergeModule(contribs, K, N, R);
      out.set(m.A, A);
      out.set(m.B, B);
      if (m.lost > 1e-6 * m.all) cut++;
      lost += m.lost;
      all += m.all;
      continue;
    }
    let at0 = 0;
    for (const { r, down, up, scale } of contribs) {
      for (let j = 0; j < r; j++) for (let k = 0; k < K; k++) out[A + k * R + at0 + j] = down[j * K + k];
      for (let n = 0; n < N; n++) for (let j = 0; j < r; j++) out[B + (at0 + j) * N + n] = up[n * r + j] * scale;
      at0 += r;
    }
  }
  const sum = (f) => perLora.reduce((s, pl) => s + f(pl), 0);
  const extra = sum((pl) => [...pl.mods.keys()].filter((m) => !pl.seen.has(m)).length), skipTe = sum((pl) => pl.skip.te), skipUnknown = sum((pl) => pl.skip.unknown);
  const notes = [];
  if (missing) notes.push($t("loraWorker.emptySlots", { missing }));
  if (extra) notes.push($t("loraWorker.outsideModules", { extra }));
  if (skipTe) notes.push($t("loraWorker.teKeysIgnored", { skipTe }));
  if (skipUnknown) notes.push($t("loraWorker.unsupportedKeys", { skipUnknown }));
  if (cut) notes.push($t("loraWorker.rankTruncated", { rank: sized ? MAX_RANK : manifest.rank, trunc: cut, pct: Math.max(0.1, 100 * Math.sqrt(lost / all)).toFixed(1) }));
  if (mismatch) notes.push($t("loraWorker.dimMismatch", { mismatch }));
  return { bytes: new Uint8Array(out.buffer), layout: sized ? layout : null,
           report: { applied: plan.length, total: manifest.entries.length, notes: notes.join(' · ') } };
}

self.onmessage = async (ev) => {
  const { manifest, loras, sized } = ev.data;
  try {
    const items = loras.map(l => ({ src: parseSafetensors(l.buffer), weight: l.weight, fileName: l.fileName }));
    self.postMessage({ type:'progress', value: 0.05 });
    await svdReady;
    const { bytes, layout, report } = convertLora(items, manifest, sized);
    self.postMessage({ type:'done', bytes, layout, report }, [bytes.buffer]);
  } catch (e) { self.postMessage({ type:'error', message: e.message }); }
};

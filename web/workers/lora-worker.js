// LoRA 변환 워커: safetensors 파싱 + 슬롯 레이아웃 배치(단일) / ΔW SVD 병합(다중)
let svdDecompose = null;
const svdReady = import('https://cdn.jsdelivr.net/npm/svd-js@1.1.1/build-es/svd.js').then(m => { svdDecompose = m.default; });

// safetensors 읽기 · fp16 → fp32 · LoRA 키 분류는 변환기와 같은 모듈(js/safetensors.js)을 쓴다 — 여기에 따로 두지 않는다.
import { $t } from "../js/i18n.js";
import { classifyLoraKey, parseSafetensors, tensorF32 } from '../js/safetensors.js';

// srcFile = parseSafetensors의 결과({ tensors, buffer }), t = 그 tensors의 항목
const readTensorF32 = (srcFile, t) => tensorF32(new Uint8Array(srcFile.buffer, t.off, t.len), t.dtype);

// 멀티 LoRA를 manifest 슬롯 레이아웃의 fp32 버퍼로 병합 변환.
// 모듈별로 ΔW = Σ_i s_i·up_i·down_i 를 rank R로 정확 분해 (ΔW 미실체화,
// 스택 [up...]·[down...] 의 2단 그람 고유분해 thin SVD). A(K,R)=V·√Σ 형태가 아니라
// 슬롯 규약(y += B(Ax))에 맞춰 A=Vᵀ스케일, B=UΣ 로 재구성.

// 한 모듈의 LoRA 기여 목록 → (A: K×R, B: R×N) Float32. svd-js 2단 thin-SVD.
// ΔW = M(N×rt)·P(rt×K) 를 rank R로 정확 절단 분해. ΔW 미실체화.
function mergeModule(contribs, K, N, R) {
  const rt = contribs.reduce((s, c) => s + c.r, 0);
  if (rt === 0) return null;
  // M (N×rt) = [up_i·s_i],  P (rt×K) = [down_i]
  const M = Array.from({ length: N }, () => new Array(rt).fill(0));
  const P = Array.from({ length: rt }, () => new Float64Array(K));
  let col = 0;
  for (const c of contribs) {
    for (let n = 0; n < N; n++) for (let j = 0; j < c.r; j++) M[n][col + j] = c.up[n * c.r + j] * c.scale;
    for (let j = 0; j < c.r; j++) for (let k = 0; k < K; k++) P[col + j][k] = c.down[j * K + k];
    col += c.r;
  }
  // (1) M = Um(N×rt) Σm Wmᵀ.  svd-js는 m≥n 요구 — N≥rt는 일반 성립.
  const { u: Um, v: Wm, q: Sm } = svdDecompose(M, true, true);
  // (2) Y = Σm·Wmᵀ·P  (rt×K)
  const Y = [];
  for (let i = 0; i < rt; i++) {
    const row = new Array(K).fill(0);
    for (let k = 0; k < K; k++) { let s = 0; for (let j = 0; j < rt; j++) s += Wm[j][i] * P[j][k]; row[k] = Sm[i] * s; }
    Y.push(row);
  }
  // Yᵀ(K×rt) SVD → u=Vk(K×rt: ΔW의 우특이), v=Wy(rt×rt), q=Sy
  const Yt = [];
  for (let k = 0; k < K; k++) { const r = new Array(rt); for (let i = 0; i < rt; i++) r[i] = Y[i][k]; Yt.push(r); }
  const { u: Vk, v: Wy, q: Sy } = svdDecompose(Yt, true, true);
  // 상위 R개 (svd-js q 미정렬)
  const idx = [...Sy.keys()].sort((a, b) => Sy[b] - Sy[a]).slice(0, R);
  const A = new Float32Array(K * R), B = new Float32Array(R * N);
  // ΔW = (Um·Wy)·Σy·Vkᵀ → B = (Um·Wy·Σy)ᵀ, A = Vk
  for (let jj = 0; jj < idx.length; jj++) {
    const c = idx[jj], sv = Sy[c];
    if (sv < 1e-12) continue;
    for (let k = 0; k < K; k++) A[k * R + jj] = Vk[k][c];
    for (let n = 0; n < N; n++) { let s = 0; for (let r = 0; r < rt; r++) s += Um[n][r] * Wy[r][c]; B[jj * N + n] = s * sv; }
  }
  return { A, B };
}

// 단일 LoRA: SVD 불필요. down/up을 슬롯 레이아웃에 직접 배치 (scale 미적용 —
// 강도는 그래프 입력 lora_scale이 런타임에 곱하므로 재컴파일 없이 슬라이더 즉시 반영).
// alpha/r0 정규화만 B에 흡수. r0>R이면 상위 R랭크만 (절단, 드묾).
function convertLoraSingle(item, manifest) {
  const R = manifest.rank;
  const total = manifest.entries.reduce((m, e) => Math.max(m, e.B.offset + R * e.N * 4), 0);
  const out = new Float32Array(total / 4);
  const mods = new Map(); let skipTe = 0, skipUnknown = 0;
  for (const [k, t] of item.src.tensors) {
    const c = classifyLoraKey(k);
    if (c.skip) { c.skip === 'te' ? skipTe++ : skipUnknown++; continue; }
    if (!mods.has(c.mod)) mods.set(c.mod, {});
    mods.get(c.mod)[c.role] = t;
  }
  let applied = 0, missing = 0, mismatch = 0, trunc = 0; const seen = new Set();
  let _done = 0; const _tot = manifest.entries.length;
  for (const e of manifest.entries) {
    if ((++_done & 63) === 0) self.postMessage({ type:'progress', value: 0.1 + 0.85*_done/_tot });
    const km = e.key.match(/^b(\d+)_(.+)$/);
    const srcMod = `blocks_${km[1]}_${km[2]}`;
    const ent = mods.get(srcMod);
    if (!ent || !ent.down || !ent.up) { missing++; continue; }
    const r0 = ent.down.shape[0], K = ent.down.shape[1], N = ent.up.shape[0];
    if (K !== e.K || N !== e.N || ent.up.shape[1] !== r0) { mismatch++; continue; }
    seen.add(srcMod);
    const down = readTensorF32(item.src, ent.down);   // (r0, K)
    const up = readTensorF32(item.src, ent.up);       // (N, r0)
    const alpha = ent.alpha ? readTensorF32(item.src, ent.alpha)[0] : r0;
    const scale = alpha / r0;                          // 강도(weight)는 lora_scale이 처리 — 여기선 제외
    const rUse = Math.min(r0, R);
    if (r0 > R) trunc++;
    const aBase = e.A.offset / 4, bBase = e.B.offset / 4;
    // A(K,R) = downᵀ 제로패딩,  B(R,N) = upᵀ·scale 제로패딩
    for (let j = 0; j < rUse; j++) { const dRow = j * K; for (let k = 0; k < K; k++) out[aBase + k * R + j] = down[dRow + k]; }
    for (let n = 0; n < N; n++) { const uRow = n * r0; for (let j = 0; j < rUse; j++) out[bBase + j * N + n] = up[uRow + j] * scale; }
    applied++;
  }
  const notes = [];
  if (missing) notes.push($t("loraWorker.emptySlots", { missing }));
  const extra = [...mods.keys()].filter(x => !seen.has(x)).length;
  if (extra) notes.push($t("loraWorker.outsideModules", { extra }));
  if (skipTe) notes.push($t("loraWorker.teKeysIgnored", { skipTe }));
  if (skipUnknown) notes.push($t("loraWorker.unsupportedKeys", { skipUnknown }));
  if (trunc) notes.push($t("loraWorker.rankTruncated", { trunc }));
  if (mismatch) notes.push($t("loraWorker.dimMismatch", { mismatch }));
  return { bytes: new Uint8Array(out.buffer),
           report: { applied, total: manifest.entries.length, notes: notes.join(' · ') } };
}

function convertLoraMulti(items, manifest) {
  const R = manifest.rank;
  const total = manifest.entries.reduce((m, e) => Math.max(m, e.B.offset + R * e.N * 4), 0);
  const out = new Float32Array(total / 4);
  // 각 LoRA를 모듈맵으로 미리 분해
  const perLora = items.map(it => {
    const mods = new Map(); let skipTe = 0, skipUnknown = 0;
    for (const [k, t] of it.src.tensors) {
      const c = classifyLoraKey(k);
      if (c.skip) { c.skip === 'te' ? skipTe++ : skipUnknown++; continue; }
      if (!mods.has(c.mod)) mods.set(c.mod, {});
      mods.get(c.mod)[c.role] = t;
    }
    return { it, mods, skipTe, skipUnknown, seen: new Set() };
  });
  let appliedSlots = 0, missingAll = 0, mismatch = 0, trunc = 0;
  let _done = 0; const _tot = manifest.entries.length;
  for (const e of manifest.entries) {
    if ((++_done & 31) === 0) self.postMessage({ type:'progress', value: 0.1 + 0.85*_done/_tot });
    const km = e.key.match(/^b(\d+)_(.+)$/);
    const srcMod = `blocks_${km[1]}_${km[2]}`;
    const contribs = [];
    for (const pl of perLora) {
      const ent = pl.mods.get(srcMod);
      if (!ent || !ent.down || !ent.up) continue;
      const r0 = ent.down.shape[0], K = ent.down.shape[1], N = ent.up.shape[0];
      if (K !== e.K || N !== e.N || ent.up.shape[1] !== r0) { mismatch++; continue; }
      pl.seen.add(srcMod);
      const alpha = ent.alpha ? readTensorF32(pl.it.src, ent.alpha)[0] : r0;
      contribs.push({ r: r0, down: readTensorF32(pl.it.src, ent.down),
                      up: readTensorF32(pl.it.src, ent.up),
                      scale: (alpha / r0) * pl.it.weight });
      if (r0 > R) trunc++;
    }
    if (contribs.length === 0) { missingAll++; continue; }
    const merged = mergeModule(contribs, e.K, e.N, R);
    if (!merged) { missingAll++; continue; }
    const aBase = e.A.offset / 4, bBase = e.B.offset / 4;
    out.set(merged.A, aBase);
    out.set(merged.B, bBase);
    appliedSlots++;
  }
  const notes = [];
  if (missingAll) notes.push($t("loraWorker.emptySlotsAll", { missingAll }));
  let teTot = 0, unkTot = 0, extraTot = 0;
  for (const pl of perLora) {
    teTot += pl.skipTe; unkTot += pl.skipUnknown;
    extraTot += [...pl.mods.keys()].filter(m => !pl.seen.has(m)).length;
  }
  if (extraTot) notes.push($t("loraWorker.outsideModulesAll", { extraTot }));
  if (teTot) notes.push($t("loraWorker.teKeysIgnoredAll", { teTot }));
  if (unkTot) notes.push($t("loraWorker.unsupportedKeysAll", { unkTot }));
  if (trunc) notes.push($t("loraWorker.rankTruncated", { trunc }));
  if (mismatch) notes.push($t("loraWorker.dimMismatch", { mismatch }));
  return { bytes: new Uint8Array(out.buffer),
           report: { applied: appliedSlots, total: manifest.entries.length, notes: notes.join(' · ') } };
}

self.onmessage = async (ev) => {
  const { manifest, loras } = ev.data;
  try {
    await svdReady;
    const items = loras.map(l => ({ src: parseSafetensors(l.buffer), weight: l.weight, fileName: l.fileName }));
    self.postMessage({ type:'progress', value: 0.05 });
    // 단일 LoRA는 SVD 없이 직접 배치 (강도는 그래프 lora_scale) → 즉시 + 정확
    const { bytes, report } = (items.length === 1)
      ? convertLoraSingle(items[0], manifest)
      : convertLoraMulti(items, manifest);
    self.postMessage({ type:'done', bytes, report }, [bytes.buffer]);
  } catch (e) { self.postMessage({ type:'error', message: e.message }); }
};

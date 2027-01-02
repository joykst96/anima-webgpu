// safetensors 체크포인트 → 페이지용 DiT 샤드·그래프 (ComfyUI 없이). Worker와 Node(tools/convert-check.mjs)가 같이 쓴다.
//
// 그래프 구조는 기존 빌드(animav10_*)를 템플릿으로 그대로 쓰고, 체크포인트에서 가중치 바이트만 다시 만들어
// 매핑표(web/convert/anima2b.map.json, export/make_convert_map.py 산출)가 가리키는 자리에 쓴다.
// 결과가 ComfyUI 파이프라인(export_dit → quantize_dit → … → shard)과 바이트 단위로 같도록 각 단계를 그대로 재현한다:
//   - bf16 → fp32: 정확 (상위 16비트)
//   - int8: ORT MatMulNBitsQuantizer(8bit 대칭, block 32) = MLAS MlasQuantizeBlockwise<float,8>
//   - WebNN int8 ConvRot: export/webnn/webnn_q8.py --rot (회전은 float64로 정확히 → float32 한 번 반올림, 블록 32 대칭 RTN)
//   - Turbo LoRA 병합: ComfyUI ModelPatcher가 이 GPU에서 쓰는 lora_compute_dtype=fp16 경로
//     (w16 = fp16(w), d = fp32 순차합 B·A, w' = fp16(w16 + fp16(d)) → fp32 저장)

import { $t } from "./i18n.js";
import { classifyLoraKey, f16bits, f16toF32, readSafetensorsHeader, tensorF32 } from "./safetensors.js";
// fp16 변환 · safetensors 읽기 · LoRA 키 대응은 생성 페이지와 같은 모듈(safetensors.js)을 쓴다 — 여기에 따로 두지 않는다.
export { f16bits, f16toF32, readSafetensorsHeader };

// ───────── 입력 ─────────
// File/Blob 또는 {url, size, name} — URL은 HTTP Range로 텐서 단위로 읽는다(수 GB 파일을 통째로 받지 않음).
// 돌려주는 읽기 함수에 파일 크기(size)를 달아 둔다 — 헤더를 읽을 때 덜 받은 파일을 가려낸다(safetensors.js)
export function sourceReader(src) {
  return Object.assign(typeof Blob !== "undefined" && src instanceof Blob ? blobReader(src) : urlReader(src), { size: src.size });
}
const blobReader = (src) => async (off, len) => new Uint8Array(await src.slice(off, off + len).arrayBuffer());
function urlReader(src) {
  return async (off, len) => {
    const r = await fetch(src.url, { headers: { range: `bytes=${off}-${off + len - 1}` } });
    if (r.status !== 206) {
      r.body?.cancel();
      throw new Error($t("convertCore.rangeUnsupported", { name: src.name, status: r.status }));
    }
    const b = new Uint8Array(await r.arrayBuffer());
    if (b.length !== len) throw new Error($t("convertCore.rangeShortRead", { name: src.name, off, len, n: b.length }));
    return b;
  };
}

export async function urlSource(url) {
  const r = await fetch(url, { headers: { range: "bytes=0-0" } });
  r.body?.cancel();
  const size = +(r.headers.get("content-range") || "").split("/")[1];
  if (r.status !== 206 || !size) throw new Error($t("convertCore.urlRangeUnsupported", { url, status: r.status }));
  return { url, size, name: decodeURIComponent(new URL(url).pathname.split("/").pop()) };
}

// read(offset, length) → Promise<Uint8Array> 로 텐서 하나를 fp32로 읽는다
export async function readTensorF32(read, t) {
  return tensorF32(await read(t.off, t.len), t.dtype);
}

// ───────── 키 대응 ─────────
// 매핑표 키는 'net.<모듈>'(anima-base 원본 형식). 체크포인트마다 앞부분이 다를 수 있다
// (ComfyUI 저장본 'model.diffusion_model.', 접두어 없음 등) → 't_embedding_norm.weight'로 앞부분을 찾는다.
export function ckptPrefix(tensors) {
  const hits = [...tensors.keys()].filter((k) => k.endsWith("t_embedding_norm.weight") && !k.includes("llm_adapter"));
  if (hits.length !== 1) throw new Error($t("convertCore.notAnimaDit"));
  return hits[0].slice(0, -"t_embedding_norm.weight".length);
}

export function checkCkpt(map, tensors, prefix) {
  const bad = [];
  for (const [k, shape] of Object.entries(map.keys)) {
    const t = tensors.get(prefix + k.slice(4));
    if (!t) bad.push($t("convertCore.tensorMissing", { k }));
    else if (t.shape.join(",") !== shape.join(",")) bad.push($t("convertCore.tensorShape", { k, shape: t.shape, shape2: shape }));
    else if (!["BF16", "F16", "F32"].includes(t.dtype)) bad.push(`${k} dtype ${t.dtype}`);
  }
  if (bad.length) throw new Error($t("convertCore.structureMismatch", { v: bad.slice(0, 5).join(", "), x: bad.length > 5 ? $t("convertCore.structureMore", { v: bad.length - 5 }) : "" }));
}

// LoRA 키 → 매핑표 키 ('blocks_0_self_attn_q_proj' → 'net.blocks.0.self_attn.q_proj.weight'). 키 분류는 safetensors.js classifyLoraKey.
export function loraModules(map, loraTensors) {
  const byUnderscore = new Map();
  for (const k of Object.keys(map.keys)) if (k.endsWith(".weight")) byUnderscore.set(k.slice(4, -7).replace(/\./g, "_"), k);
  const mods = new Map();
  let skipped = 0;
  for (const [k, t] of loraTensors) {
    const c = classifyLoraKey(k);
    const key = c.skip ? null : byUnderscore.get(c.mod);
    if (!key) {
      skipped++; // 텍스트 인코더 · lokr 등 모르는 키 · llm_adapter 등 DiT 그래프 밖 모듈
      continue;
    }
    const role = c.role;
    const m = mods.get(key) || {};
    m[role] = t;
    mods.set(key, m);
  }
  for (const [k, m] of mods) if (!m.up || !m.down) throw new Error($t("convertCore.loraUnpaired", { k }));
  return { mods, skipped };
}

// ComfyUI LoRA 병합 (weight_adapter/lora.py calculate_weight + ModelPatcher.patch_weight_to_device, lora_compute_dtype=fp16).
// w: [N,K] fp32 (제자리), up: [N,r], down: [r,K]. scale = strength · alpha/r (파이썬 double → 커널에서 fp32).
export function mergeLoraFp16(w, N, K, up, down, r, scale) {
  const acc = new Float32Array(K);
  const s32 = Math.fround(scale);
  for (let n = 0; n < N; n++) {
    acc.fill(0);
    // 원소마다 k = 0..r-1 순서로 fp32 누적 (Float32Array 저장이 매번 fp32 반올림). bf16×bf16 곱은 fp32에서 정확 → FMA와 같다.
    for (let k = 0; k < r; k++) {
      const b = up[n * r + k],
        o = k * K;
      for (let j = 0; j < K; j++) acc[j] += b * down[o + j];
    }
    const row = n * K;
    for (let j = 0; j < K; j++) {
      const d = s32 === 1 ? acc[j] : Math.fround(s32 * acc[j]);
      const w16 = f16toF32(f16bits(w[row + j])),
        d16 = f16toF32(f16bits(d));
      w[row + j] = f16toF32(f16bits(w16 + d16)); // fp16 + fp16 은 double에서 정확 → 한 번 반올림
    }
  }
}

// ───────── MLAS 8bit 대칭 블록 양자화 ─────────
// w: Linear weight [N,K] (= MatMul B[K,N]의 전치 — MLAS 열 방향 블록이 곧 w의 행 방향).
// → B uint8 [N, nb*32] (패딩 칸 0), scales fp32 [N, nb]
export function quant8(w, N, K, block = 32) {
  const nb = Math.ceil(K / block),
    Kp = nb * block;
  const q = new Uint8Array(N * Kp),
    s = new Float32Array(N * nb);
  for (let n = 0; n < N; n++) {
    const row = n * K;
    for (let b = 0; b < nb; b++) {
      const k0 = b * block,
        k1 = Math.min(k0 + block, K);
      let mn = 3.4028234663852886e38,
        mx = -3.4028234663852886e38;
      for (let k = k0; k < k1; k++) {
        const v = w[row + k];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      const v = Math.abs(mx) > Math.abs(mn) ? mx : mn;
      const scale = Math.fround(-v / 128);
      s[n * nb + b] = scale;
      const recip = scale ? Math.fround(1 / scale) : 0;
      const qo = n * Kp;
      for (let k = k0; k < k1; k++) {
        const x = Math.fround(Math.fround(w[row + k] * recip) + 128);
        let r = x >= 0 ? Math.floor(x + 0.5) : -Math.floor(-x + 0.5); // roundf: 0에서 먼 쪽
        q[qo + k] = r < 0 ? 0 : r > 255 ? 255 : r;
      }
    }
  }
  return { q, s };
}

// ───────── WebNN int8 ConvRot (export/webnn/webnn_q8.py --rot G와 같은 바이트) ─────────
// w: Linear weight [N,K] fp32. 그래프의 가중치는 MatMul B = fp16(w)ᵀ [K,N]이고, K를 G개씩 묶어 정규 Hadamard H(h4의 크로네커 곱, 1/√G)로
// 돌린 H·B를 블록 32(K 방향)로 양자화한다(scale = max|v|/127, 0이면 1, q = rint(v/scale) 짝수 쪽 반올림, ±127로 자름).
// 회전 합은 float64에서 오차가 없다(fp16 값 64개의 ±합 — 필요한 유효 비트 46 < 53) → 계산 순서와 무관하게 파이썬(np.matmul float64)과 같은 값.
// → q int8 [K/32, 32, N] (바이트), scale fp32 [K/32, 1, N]
const H4 = [1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1];
function rintEven(x) {
  const f = Math.floor(x),
    d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
}
export function quant8rot(w, N, K, G, block = 32) {
  const nb = K / block;
  const q = new Uint8Array(K * N),
    s = new Float32Array(nb * N);
  const row = new Float64Array(K),
    tmp = new Float64Array(4);
  let L = 0;
  for (let g = G; g > 1; g /= 4) L++;
  const inv = G ? 2 ** -L : 1; // 1/√G (G = 4^L)
  const rot = G && K % G === 0;
  const v32 = new Float32Array(K);
  for (let n = 0; n < N; n++) {
    const o = n * K;
    for (let k = 0; k < K; k++) row[k] = f16toF32(f16bits(w[o + k]));
    if (rot) {
      // kron(h4, …, h4) 적용: 자릿수(4진)마다 h4를 곱한다. 자릿수 l의 보폭 = 4^(L-1-l)
      for (let k0 = 0; k0 < K; k0 += G)
        for (let stride = G / 4; stride >= 1; stride /= 4)
          for (let base = 0; base < G; base += stride * 4)
            for (let r = 0; r < stride; r++) {
              const i0 = k0 + base + r;
              for (let a = 0; a < 4; a++) tmp[a] = row[i0 + a * stride];
              for (let a = 0; a < 4; a++) row[i0 + a * stride] = H4[a * 4] * tmp[0] + H4[a * 4 + 1] * tmp[1] + H4[a * 4 + 2] * tmp[2] + H4[a * 4 + 3] * tmp[3];
            }
      for (let k = 0; k < K; k++) v32[k] = row[k] * inv; // 2의 거듭제곱 곱은 정확, Float32Array 저장이 한 번 반올림
    } else for (let k = 0; k < K; k++) v32[k] = row[k];
    for (let b = 0; b < nb; b++) {
      let m = 0;
      for (let k = b * block; k < (b + 1) * block; k++) m = Math.max(m, Math.abs(v32[k]));
      const sc = m ? Math.fround(m / 127) : 1;
      s[b * N + n] = sc;
      for (let k = b * block; k < (b + 1) * block; k++) {
        let r = rintEven(Math.fround(v32[k] / sc));
        r = r < -127 ? -127 : r > 127 ? 127 : r;
        q[k * N + n] = r & 0xff;
      }
    }
  }
  return { q, s };
}

export function transpose(w, rows, cols) {
  const out = new Float32Array(rows * cols);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) out[j * rows + i] = w[i * cols + j];
  return out;
}

function toF16Bytes(w) {
  const o = new Uint16Array(w.length);
  for (let i = 0; i < w.length; i++) o[i] = f16bits(w[i]);
  return new Uint8Array(o.buffer);
}

function roundF16(w) {
  const o = new Float32Array(w.length);
  for (let i = 0; i < w.length; i++) o[i] = f16toF32(f16bits(w[i]));
  return o;
}

// kind(매핑표) → 그래프에 들어가는 바이트
export function tensorBytes(w, shape, kind) {
  switch (kind) {
    case "f32":
      return new Uint8Array(w.buffer, w.byteOffset, w.byteLength);
    case "f16":
      return toF16Bytes(w);
    case "f32T":
      return new Uint8Array(transpose(w, shape[0], shape[1]).buffer);
    case "f16T":
      return toF16Bytes(transpose(w, shape[0], shape[1]));
    // WebNN 그래프: fp16으로 읽은 값을 fp32로 저장한 텐서 (fp16 반올림을 거친 fp32)
    case "f32r16":
      return new Uint8Array(roundF16(w).buffer);
    case "f32r16T":
      return new Uint8Array(roundF16(transpose(w, shape[0], shape[1])).buffer);
  }
  throw new Error($t("convertCore.unknownKind", { kind }));
}

function b64(s) {
  const bin = atob(s),
    u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u;
}

// shard_onnx_data.py의 json.dump(manifest)와 같은 바이트
export function shardManifest(names) {
  return `{"shards": [${names.map((n) => JSON.stringify(n)).join(", ")}]}`;
}

// 변환 작업 계획: 텐서 하나 = 작업 하나 (체크포인트 파일 순서 — 디스크 순차 읽기).
//   job = { key, shape, t(체크포인트 위치), es(샤드 항목들), inline(그래프 인라인 패치에 필요), lora({up,down,alpha,r}|null) }
//   graphs: 만들 그래프들(mapGraphs) — 그 그래프의 인라인 패치에 필요한 텐서만 값을 들고 있는다
export async function planConvert(map, read, loraRead, graphs = map.graphs) {
  const tensors = await readSafetensorsHeader(read);
  const prefix = ckptPrefix(tensors);
  checkCkpt(map, tensors, prefix);
  const ck = (k) => tensors.get(prefix + k.slice(4));
  let mods = null;
  if (loraRead) {
    mods = loraModules(map, await readSafetensorsHeader(loraRead)).mods;
    if (!mods.size) throw new Error($t("convertCore.loraNoDit"));
    for (const [key, m] of mods) {
      const [N, K] = map.keys[key] || [];
      const r = m.down.shape[0];
      if (map.keys[key].length !== 2 || m.up.shape.join() !== `${N},${r}` || m.down.shape.join() !== `${r},${K}`)
        throw new Error($t("convertCore.loraShape", { key }));
    }
  }
  const inlineKeys = new Set();
  for (const g of Object.values(graphs)) for (const p of g.patches) inlineKeys.add(p.key);
  // 같은 텐서가 다른 형식으로 여러 자리에 있을 수 있다(WebNN int8: 블록은 int8, 머리 .data는 fp16) → 키마다 항목 목록
  const entry = new Map();
  for (const e of map.tensors) entry.set(e.key, [...(entry.get(e.key) || []), e]);
  const jobs = [...new Set([...entry.keys(), ...inlineKeys])].map((key) => {
    const m = mods?.get(key);
    return {
      key,
      shape: map.keys[key],
      t: ck(key),
      es: entry.get(key) || [],
      inline: inlineKeys.has(key),
      lora: m ? { up: m.up, down: m.down, alpha: m.alpha || null, r: m.down.shape[0] } : null,
    };
  });
  jobs.sort((a, b) => a.t.off - b.t.off);
  return { jobs, loraModules: mods ? mods.size : 0 };
}

// 작업 하나 계산 (Worker 풀에서 병렬로 돈다 — 입력은 직렬화 가능한 값만).
//   variants: ["base"] | ["base","turbo"] | ["turbo"],  strength: Turbo LoRA 세기
//   반환 { writes: {variant: [[shard, offset, bytes], ...]}, inline: {variant: Float32Array} }
export async function computeJob(job, { read, loraRead, variants, strength = 1.0, block = 32 }) {
  const w = await readTensorF32(read, job.t);
  const vals = { base: w, turbo: w };
  if (variants.includes("turbo") && job.lora) {
    const { up, down, alpha, r } = job.lora;
    const [N, K] = job.shape;
    const a = alpha ? (await readTensorF32(loraRead, alpha))[0] / r : 1.0;
    vals.turbo = w.slice();
    mergeLoraFp16(vals.turbo, N, K, await readTensorF32(loraRead, up), await readTensorF32(loraRead, down), r, strength * a);
  }
  const writes = {},
    inline = {},
    qcache = new Map();
  for (const v of variants) {
    const wv = vals[v];
    if (job.inline) inline[v] = wv;
    writes[v] = [];
    for (const e of job.es) {
      if (e.kind === "q8" || e.kind === "q8r") {
        // LoRA가 안 건드린 층은 베이스 결과를 그대로 쓴다
        const ck = qcache.get(wv) || new Map();
        qcache.set(wv, ck);
        let r = ck.get(e.kind);
        if (!r) ck.set(e.kind, (r = e.kind === "q8" ? quant8(wv, e.N, e.K, block) : quant8rot(wv, e.N, e.K, e.G, block)));
        writes[v].push([e.shard, e.offset, r.q], [e.sshard, e.soffset, new Uint8Array(r.s.buffer)]);
      } else {
        const bytes = tensorBytes(wv, e.shape, e.kind);
        // also: 같은 바이트가 들어가는 다른 자리 (WebNN 매핑표 — 머리의 가중치는 샤드와 머리 .data 양쪽에 있다)
        writes[v].push([e.shard, e.offset, bytes], ...(e.also || []).map((d) => [d.shard, d.offset, bytes]));
      }
    }
  }
  return { writes, inline };
}

// 변환 본체.
//   map: 매핑표, read: 체크포인트 읽기, lora: {read, strength} | null (Turbo)
//   outs: { base?: Writer, turbo?: Writer }  Writer = { write(shardIdx, offset, bytes) }
//   compute: (job) → computeJob 결과 (기본: 이 스레드에서 계산. 브라우저는 Worker 풀), concurrency: 동시 작업 수
//   graphs: 만들 그래프들(기본 map.graphs. 참조 이미지용까지면 mapGraphs(map, { snapref: true }))
//   반환: { patches: {graphKey: [{offset,length,bytes}]}, loraModules } — 인라인 패치는 템플릿을 받는 쪽이 적용
export async function convertDit({ map, read, lora, outs, onProgress = () => {}, compute, concurrency = 1, graphs = map.graphs }) {
  const variants = Object.keys(outs);
  if (variants.includes("turbo") && !lora) throw new Error($t("convertCore.turboNeedsLora"));
  const plan = await planConvert(map, read, variants.includes("turbo") ? lora.read : null, graphs);
  compute ??= (job) => computeJob(job, { read, loraRead: lora?.read, variants, strength: lora?.strength, block: map.block });

  // 구조 상수 (LayerNorm 1.0, RoPE 표 등)
  for (const c of map.consts) {
    const bytes = b64(c.data);
    for (const v of variants) await outs[v].write(c.shard, c.offset, bytes);
  }

  const inlineVals = { base: new Map(), turbo: new Map() };
  const totalBytes = plan.jobs.reduce((a, j) => a + j.t.len, 0);
  let done = 0,
    next = 0;
  const runner = async () => {
    for (let i; (i = next++) < plan.jobs.length; ) {
      const job = plan.jobs[i];
      const r = await compute(job);
      for (const v of variants) {
        for (const [shard, off, bytes] of r.writes[v] || []) await outs[v].write(shard, off, bytes);
        if (r.inline[v]) inlineVals[v].set(job.key, r.inline[v]);
      }
      done += job.t.len;
      onProgress(done / totalBytes, job.key);
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, concurrency) }, runner));

  // 그래프별 인라인 패치 바이트
  const patches = {};
  for (const [gk, g] of Object.entries(graphs)) {
    const v = graphVariant(gk);
    if (!outs[v]) continue;
    patches[gk] = g.patches.map((p) => ({
      offset: p.offset,
      length: p.length,
      bytes: tensorBytes(inlineVals[v].get(p.key), map.keys[p.key], p.kind),
    }));
  }
  return { patches, loraModules: plan.loraModules };
}

// 템플릿 그래프에 인라인 패치 적용 (길이 고정 — protobuf 구조는 그대로)
export function patchGraph(template, patches) {
  const out = template.slice();
  for (const p of patches) {
    if (p.bytes.length !== p.length) throw new Error($t("convertCore.patchLength"));
    out.set(p.bytes, p.offset);
  }
  return out;
}

// ───────── 출력 구성 — 브라우저 변환 Worker와 Node 도구(tools/convert-folder.mjs · convert-check.mjs)가 같이 쓴다 ─────────
// 매핑표의 그래프 키는 '<변형><접미사>' (base_q8a4fns · turbo_q8a4fnLs_wnnd …)
export const graphVariant = (gk) => (gk.startsWith("turbo") ? "turbo" : "base");

// 만들 그래프들: 기본 그래프 + (snapref) 참조 이미지(SnapRef)용 그래프(매핑표의 snapref 절 — make_convert_map.py --add-snapref).
// 참조 이미지용 그래프는 같은 샤드를 쓰므로 가중치를 더 만들지 않는다 — 템플릿을 받아 인라인 패치만 한다.
export function mapGraphs(map, { snapref = false } = {}) {
  return snapref && map.snapref ? { ...map.graphs, ...map.snapref.graphs } : map.graphs;
}

// 변형 하나(v)의 폴더에 들어갈 파일 구성.
//   shards: [{ name, size }]                    변환기가 가중치를 써 넣는 파일
//   graphs: [{ key, file, sha1, optional }]     템플릿을 받아 인라인 패치해 쓰는 그래프. optional = 템플릿이 없으면 건너뛴다
//   manifests: [{ file, text }]                 샤드 목록(shard_onnx_data.py와 같은 바이트)
//   copies: [{ file, optional }]                템플릿 폴더에서 그대로 복사하는 곁파일(LoRA 슬롯 목록 · 참조 이미지용 그래프의 곁파일)
export function outputFiles(map, v, { snapref = false } = {}) {
  const stem = map.stems[v],
    named = (s) => s.replace("{stem}", stem);
  // 매핑표에 manifests · copies가 있으면(WebNN) 그것을, 없으면 운영 그래프의 규칙(두 슬롯의 manifest + 슬롯 그래프의 lora_manifest)
  const manis = map.manifests ?? ["_q8a4fns", "_q8a4fnLs"].map((slot) => ({ file: `{stem}${slot}.onnx.manifest.json`, shards: map.shards.map((_, i) => i) }));
  const copies = (map.copies ?? ["{stem}_q8a4fnLs.onnx.lora_manifest.json"]).map((c) => ({ file: named(c), optional: false }));
  if (snapref && map.snapref) for (const c of map.snapref.copies) copies.push({ file: named(c.file), optional: !!c.optional });
  return {
    shards: map.shards.map((s) => ({ name: named(s.name), size: s.size })),
    graphs: Object.entries(mapGraphs(map, { snapref }))
      .filter(([gk]) => graphVariant(gk) === v)
      .map(([gk, g]) => ({ key: gk, file: g.file, sha1: g.sha1, optional: !!g.optional })),
    manifests: manis.map((m) => ({ file: named(m.file), text: shardManifest(m.shards.map((i) => named(map.shards[i].name))) })),
    copies,
  };
}

// 꼭 있어야 하는 템플릿 가운데 템플릿 폴더에 없는 파일 이름들. 매핑표가 여럿이면(WebNN 파일도 만들 때) 변환을 시작하기 전에 전부 본다 —
// 뒤쪽 매핑표의 템플릿이 없다는 것을 앞쪽 변환(수 분)이 끝난 뒤에야 알게 되지 않도록.  io.exists(name) → Promise<boolean>
export async function missingTemplates({ map, variants, io, snapref = false }) {
  const miss = [];
  for (const v of variants) {
    const plan = outputFiles(map, v, { snapref });
    for (const f of [...plan.graphs, ...plan.copies]) if (!f.optional && !(await io.exists(f.file))) miss.push(f.file);
  }
  return miss;
}

// 매핑표 하나만큼 변환해 변형별 폴더에 쓴다: 템플릿 확인 → 샤드 쓰기 → 그래프 패치 → 샤드 목록 · 곁파일.
// 운영(WebGPU) 그래프용 매핑표와 WebNN 그래프용 매핑표가 같은 절차를 탄다.
//   io — 파일을 다루는 쪽이 준다(브라우저: FileSystemDirectoryHandle / Node: fs):
//     template(name) → Promise<Uint8Array | null>     템플릿 폴더의 파일(없으면 null)
//     exists(name) → Promise<boolean>                  템플릿 폴더에 그 파일이 있는가 (missingTemplates용)
//     sha1(bytes) → Promise<hex 문자열>
//     open(variant, name, size) → Promise<{ write(offset, bytes), close(), abort() }>   크기를 잡아 둔 파일에 위치 지정 쓰기(나머지는 0)
//     writeFile(variant, name, bytes) → Promise
//   compute · concurrency: convertDit과 같다(브라우저는 Worker 풀)
//   반환 { loraModules, skipped: [템플릿이 없어 건너뛴 파일 이름…] }
export async function convertMap({ map, variants, read, lora, io, snapref = false, compute, concurrency = 1, onProgress = () => {} }) {
  const plans = Object.fromEntries(variants.map((v) => [v, outputFiles(map, v, { snapref })]));
  const all = mapGraphs(map, { snapref });
  const graphs = {}, // 만들 그래프(템플릿이 있는 것)
    templates = {},
    copies = {},
    skipped = [];
  // 1) 템플릿 — 쓰기 전에 전부 받아 확인한다(다르면 아무것도 쓰지 않고 멈춘다)
  for (const v of variants) {
    for (const g of plans[v].graphs) {
      const b = await io.template(g.file);
      if (!b) {
        if (!g.optional) throw new Error($t("convertCore.templateGraphMissing", { file: g.file }));
        skipped.push(g.file);
        continue;
      }
      if ((await io.sha1(b)) !== g.sha1) throw new Error($t("convertCore.templateGraphDiffers", { file: g.file }));
      templates[g.key] = b;
      graphs[g.key] = all[g.key];
    }
    copies[v] = [];
    for (const c of plans[v].copies) {
      // 건너뛴 그래프의 곁파일은 쓰지 않는다
      if (skipped.some((f) => c.file.startsWith(f + "."))) continue;
      const b = await io.template(c.file);
      if (!b) {
        if (!c.optional) throw new Error($t("convertCore.templateFileMissing", { file: c.file }));
        skipped.push(c.file);
        continue;
      }
      copies[v].push([c.file, b]);
    }
  }
  // 2) 샤드
  const files = {},
    outs = {};
  let res;
  try {
    for (const v of variants) {
      const fv = (files[v] = []);
      for (const s of plans[v].shards) fv.push(await io.open(v, s.name, s.size));
      outs[v] = { write: (i, off, bytes) => fv[i].write(off, bytes) };
    }
    res = await convertDit({ map, read, lora, outs, compute, concurrency, onProgress, graphs });
    for (const v of variants) for (const f of files[v].splice(0)) await f.close();
  } catch (e) {
    for (const fv of Object.values(files)) for (const f of fv) await f.abort();
    throw e;
  }
  // 3) 그래프 · 샤드 목록 · 곁파일
  const enc = new TextEncoder();
  for (const [gk, tpl] of Object.entries(templates)) await io.writeFile(graphVariant(gk), all[gk].file, patchGraph(tpl, res.patches[gk]));
  for (const v of variants) {
    for (const m of plans[v].manifests) await io.writeFile(v, m.file, enc.encode(m.text));
    for (const [name, bytes] of copies[v]) await io.writeFile(v, name, bytes);
  }
  return { loraModules: res.loraModules, skipped };
}

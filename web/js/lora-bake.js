// LoRA를 떠 있는 WebGPU 세션의 가중치에 직접 합친다 — ComfyUI가 int8 가중치에 하는 것과 같다(원본을 펴서 ΔW를 더하고 다시 int8로).
// LoRA의 수와 랭크에 제한이 없고, 생성할 때 드는 시간과 GPU 메모리가 LoRA 없는 모델과 같다. 강도를 바꾸면 원본에서 다시 합친다 — 세션은 그대로다.
//
// ORT에는 올라간 가중치를 바꾸는 함수가 없다. 세션을 만드는 동안 생긴 GPU 버퍼를 적어 두었다가, 앞 64바이트를 샤드와 맞춰 층마다 제 버퍼를 찾아 직접 쓴다.
// 하나라도 못 찾거나 둘 이상이면 오류다 — 부른 쪽(loader.js)이 슬롯 방식(onnx-lora.js)으로 다시 올린다. ORT 버전을 바꾸면 여기가 그대로 되는지 확인한다.
//
// 반올림은 확률적이다(내림 + 난수). 보통 반올림이면 int8 한 눈금보다 작은 변화가 사라진다 — Turbo LoRA는 효과가 29%만 남았다(2027-01-02 실측).
// 난수는 층과 자리로 정해져 있어, 같은 LoRA와 강도면 늘 같은 가중치가 된다.
import { $t } from "./i18n.js";
import { slotWeights } from "./onnx-lora.js";
import { planLora } from "./lora-plan.js";
import { parseSafetensors, tensorF32 } from "./safetensors.js";

// ── GPU 버퍼 적어 두기 ──
// 약한 참조로 둔다: 세션을 내린 뒤에 여기서 버퍼를 붙잡으면 GPU 메모리가 돌아오지 않는다
let tracking = null;
if (typeof GPUDevice !== "undefined") {
  const { createBuffer } = GPUDevice.prototype;
  GPUDevice.prototype.createBuffer = function (desc) {
    const b = createBuffer.call(this, desc);
    tracking?.push({ ref: new WeakRef(b), device: this });
    return b;
  };
}

// ── 셰이더 ── 호출 하나가 블록(가중치 32개 = scale 하나)을 맡는다
const HEAD = `struct P { N : u32, K : u32, r : u32, seed : u32, scale : f32 };
@group(0) @binding(0) var<uniform> p : P;`;
const MAIN = `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  let b = id.x; let nb = p.K / 32u; if (b >= p.N * nb) { return; }`;
// int8 → fp32
const OPEN = `${HEAD}
@group(0) @binding(1) var<storage, read> q : array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> s : array<f32>;
@group(0) @binding(3) var<storage, read_write> w : array<vec4<f32>>;
${MAIN}
  for (var c = 0u; c < 8u; c++) { w[b * 8u + c] = (vec4<f32>(unpack4xU8(q[b * 2u + c / 4u][c % 4u])) - 128.0) * s[b]; }
}`;
// w += scale · up · down. up [N, r] · down [r, K]는 파일의 자료형 그대로 읽는다
const READ = {
  F32: { up: "bitcast<f32>(up[i])", down: "bitcast<vec4<f32>>(down[o / 4u + c])" },
  F16: { up: "unpack2x16float(up[i / 2u])[i % 2u]", half: "vec4<f32>(unpack2x16float(h.x), unpack2x16float(h.y))" },
  BF16: { up: "bitcast<f32>(select(up[i / 2u] << 16u, up[i / 2u] & 0xffff0000u, i % 2u == 1u))", half: "bitcast<vec4<f32>>(vec4<u32>(h.x << 16u, h.x & 0xffff0000u, h.y << 16u, h.y & 0xffff0000u))" },
};
const add = (up, down) => `${HEAD}
@group(0) @binding(1) var<storage, read> up : array<u32>;
@group(0) @binding(2) var<storage, read> down : array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> w : array<vec4<f32>>;
fn upAt(i : u32) -> f32 { return ${READ[up].up}; }
fn downAt(o : u32, c : u32) -> vec4<f32> {
  ${READ[down].down ? `return ${READ[down].down};` : `let v = down[o / 8u + c / 2u]; let h = select(v.xy, v.zw, c % 2u == 1u); return ${READ[down].half};`}
}
${MAIN}
  let n = b / nb; let k = (b % nb) * 32u;
  var a : array<vec4<f32>, 8>;
  for (var j = 0u; j < p.r; j++) {
    let u = upAt(n * p.r + j); let o = j * p.K + k;
    for (var c = 0u; c < 8u; c++) { a[c] += u * downAt(o, c); }
  }
  for (var c = 0u; c < 8u; c++) { w[b * 8u + c] += p.scale * a[c]; }
}`;
// fp32 → int8. scale은 convert-core.js quant8과 같다: 절댓값이 가장 큰 값이 −128이 되게
const CLOSE = `${HEAD}
@group(0) @binding(1) var<storage, read> w : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> q : array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> s : array<f32>;
fn pcg(v : u32) -> u32 { let x = v * 747796405u + 2891336453u; let y = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (y >> 22u) ^ y; }
${MAIN}
  var hi = vec4<f32>(-3e38); var lo = vec4<f32>(3e38);
  for (var c = 0u; c < 8u; c++) { let v = w[b * 8u + c]; hi = max(hi, v); lo = min(lo, v); }
  let mx = max(max(hi.x, hi.y), max(hi.z, hi.w)); let mn = min(min(lo.x, lo.y), min(lo.z, lo.w));
  let scale = select(mn, mx, abs(mx) > abs(mn)) / -128.0;
  let inv = select(0.0, 1.0 / scale, scale != 0.0);
  s[b] = scale;
  for (var h = 0u; h < 2u; h++) {
    var out : vec4<u32>;
    for (var c = 0u; c < 4u; c++) {
      let i = h * 4u + c; let r1 = pcg(b * 16u + i + p.seed); let r2 = pcg(r1);
      let rnd = vec4<f32>(vec4<u32>(r1 & 0xffffu, r1 >> 16u, r2 & 0xffffu, r2 >> 16u)) / 65536.0;
      out[c] = pack4xU8(vec4<u32>(clamp(floor(w[b * 8u + i] * inv + 128.0 + rnd), vec4<f32>(0.0), vec4<f32>(255.0))));
    }
    q[b * 2u + h] = out;
  }
}`;
const pipelines = new WeakMap(); // 장치 → Map(코드 → 파이프라인)
async function pipeline(device, code) {
  if (!pipelines.has(device)) pipelines.set(device, new Map());
  const m = pipelines.get(device);
  if (!m.has(code)) m.set(code, await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } }));
  return m.get(code);
}

const HEAD_BYTES = 64;
const keyOf = (bytes, off) => String(bytes.subarray(off, off + HEAD_BYTES));

// 세션 하나의 가중치를 맡는다. 세션을 내렸다 다시 만들어도(sessions.js recreateSession) 같은 것을 쓴다.
//   slots() → { graph, lman }: 슬롯 그래프의 바이트와 슬롯 목록. 층의 이름과 샤드 안의 자리를 여기서 안다(처음 합칠 때 읽는다)
//   sources: 샤드 이름 → { get, open } — 통째로 읽기 · 조각으로 읽기(weights.js openCached, 없을 수 있다)
function createBaker(slots, sources) {
  let layers = null, // [{ e, q, s }] — q · s = { path, offset, length }
    tracked = [],
    heads = null, // 앞 64바이트 → 그것으로 시작하는 버퍼들(약한 참조)
    targets = new Map(), // 층 번호 → { q, s } 버퍼(약한 참조)
    touched = new Set(), // 원본이 아닌 층
    stale = false; // 합치다가 그만둔 채다
  const baker = {
    applied: [], // 지금 합쳐져 있는 LoRA들 [{ seq, weight, buffer }]
    // 세션을 만드는 동안 생긴 버퍼를 적는다
    async track(make) {
      tracking = tracked = [];
      heads = null;
      targets = new Map();
      touched = new Set();
      try {
        return await make();
      } finally {
        tracking = null;
      }
    },
    isCurrent: (loras) => !stale && loras.length === baker.applied.length && loras.every((l, i) => l.seq === baker.applied[i].seq && l.weight === baker.applied[i].weight),
    // 원본 + loras로 만든다(빈 목록이면 원본으로 되돌린다). data: 이미 읽어 둔 샤드(이름 → 바이트)
    async apply(loras, { data = new Map(), onProgress = () => {} } = {}) {
      stale = true;
      const report = await bake(loras, data, onProgress);
      baker.applied = loras;
      stale = false;
      return report;
    },
    // 세션을 다시 만든 뒤: 합쳐져 있던 것을 다시 합친다
    restore: async (data) => void (baker.applied.length && (await baker.apply(baker.applied, { data }))),
  };

  async function readHeads(device) {
    const bufs = tracked.map((t) => t.ref.deref()).filter((b) => b && b.mapState === "unmapped" && b.size >= HEAD_BYTES && b.usage & GPUBufferUsage.STORAGE && b.usage & GPUBufferUsage.COPY_SRC);
    const back = device.createBuffer({ size: bufs.length * HEAD_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
      enc = device.createCommandEncoder();
    bufs.forEach((b, i) => enc.copyBufferToBuffer(b, 0, back, i * HEAD_BYTES, HEAD_BYTES));
    device.queue.submit([enc.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const all = new Uint8Array(back.getMappedRange());
    heads = new Map();
    bufs.forEach((b, i) => {
      const k = keyOf(all, i * HEAD_BYTES);
      heads.has(k) ? heads.get(k).push(new WeakRef(b)) : heads.set(k, [new WeakRef(b)]);
    });
    back.destroy();
  }
  // 이 바이트들로 시작하는, 크기가 맞는 버퍼 하나
  function find(bytes) {
    const hit = (heads.get(keyOf(bytes, 0)) ?? []).filter((r) => {
      const size = r.deref()?.size ?? 0;
      return size >= bytes.length && size < bytes.length + 65536;
    });
    if (hit.length !== 1) throw new Error(`LoRA bake: ${hit.length} buffers match`);
    return hit[0];
  }

  async function bake(loras, data, onProgress) {
    if (!layers) {
      const { graph, lman } = await slots();
      layers = lman && slotWeights(graph, lman);
      if (!layers) throw new Error("LoRA bake: unknown graph");
    }
    const parsed = loras.map((l) => ({ src: parseSafetensors(l.buffer), weight: l.weight }));
    const { plan, notes } = planLora(parsed, layers.map((l) => l.e));
    const index = new Map(layers.map((l, i) => [l.e, i])),
      todo = new Map([...touched].map((i) => [i, []]));
    for (const { e, parts } of plan) todo.set(index.get(e), parts);
    const report = { applied: plan.length, total: layers.length, notes: notes() };
    if (!todo.size) return report;

    const device = tracked[0]?.device;
    if (!device) throw new Error("LoRA bake: no device");
    if (!heads) await readHeads(device);
    const { queue } = device,
      most = (f) => Math.max(16, ...[...todo].map(([i, parts]) => f(layers[i].e, parts))),
      buf = (size, usage) => device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST }),
      S = GPUBufferUsage.STORAGE;
    const size = most((e) => e.N * e.K);
    const own = {
      q: buf(size, S),
      s: buf(size / 8, S),
      w: buf(size * 4, S),
      up: buf(most((e, parts) => Math.max(0, ...parts.map((x) => x.ent.up.len))), S),
      down: buf(most((e, parts) => Math.max(0, ...parts.map((x) => x.ent.down.len))), S),
      p: buf(32, GPUBufferUsage.UNIFORM),
    };
    const open = await pipeline(device, OPEN),
      close = await pipeline(device, CLOSE);
    const run = (pipe, blocks, binds) => {
      const enc = device.createCommandEncoder(),
        pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [[own.p, 32], ...binds].map(([buffer, n], binding) => ({ binding, resource: { buffer, size: n } })) }));
      pass.dispatchWorkgroups(Math.ceil(blocks / 64));
      pass.end();
      queue.submit([enc.finish()]);
    };
    const params = (e, r, seed, scale) => {
      const u = new Uint32Array([e.N, e.K, r, seed, 0, 0, 0, 0]);
      new Float32Array(u.buffer)[4] = scale;
      queue.writeBuffer(own.p, 0, u);
    };
    const layer = async (i, q, s) => {
      const { e } = layers[i],
        parts = todo.get(i),
        n = e.N * e.K;
      if (!targets.has(i)) targets.set(i, { q: find(q), s: find(s) });
      const t = targets.get(i),
        [tq, ts] = [t.q.deref(), t.s.deref()];
      if (!tq || !ts) throw new Error("LoRA bake: buffer gone");
      touched.add(i);
      if (!parts.length) {
        queue.writeBuffer(tq, 0, q);
        queue.writeBuffer(ts, 0, s);
        touched.delete(i);
        return;
      }
      queue.writeBuffer(own.q, 0, q);
      queue.writeBuffer(own.s, 0, s);
      params(e, 0, 0, 0);
      run(open, n / 32, [[own.q, n], [own.s, n / 8], [own.w, n * 4]]);
      for (const { src, ent, r, weight } of parts) {
        const bytes = (x) => new Uint8Array(src.buffer, x.off, x.len),
          alpha = ent.alpha ? tensorF32(bytes(ent.alpha), ent.alpha.dtype)[0] : r;
        for (const x of [ent.up, ent.down]) if (!READ[x.dtype]) throw new Error($t("safetensors.unsupportedDtype", { dtype: x.dtype }));
        queue.writeBuffer(own.up, 0, bytes(ent.up));
        queue.writeBuffer(own.down, 0, bytes(ent.down));
        params(e, r, 0, (alpha / r) * weight);
        run(await pipeline(device, add(ent.up.dtype, ent.down.dtype)), n / 32, [[own.up, ent.up.len], [own.down, ent.down.len], [own.w, n * 4]]);
      }
      params(e, 0, i * 7919 + 1, 0);
      run(close, n / 32, [[own.w, n * 4], [tq, n], [ts, n / 8]]);
    };

    // 원본은 층마다 필요한 조각만 캐시에서 읽는다. 그렇게 열 수 없는 샤드(사용자 모델의 파일 · 워커 밖)는 통째로, 셋씩 미리 읽는다
    const order = [...todo.keys()].sort((a, b) => (layers[a].q.path < layers[b].q.path ? -1 : layers[a].q.path > layers[b].q.path ? 1 : layers[a].q.offset - layers[b].q.offset)),
      paths = [...new Set(order.flatMap((i) => [layers[i].q.path, layers[i].s.path]))].sort(),
      opened = new Map(),
      whole = new Map(), // 통째로 읽은 것(또는 읽는 중)
      scratch = { q: new Uint8Array(size), s: new Uint8Array(size / 8) };
    const readWhole = (path) => {
      if (!whole.has(path)) {
        const r = sources.get(path).get();
        r.catch(() => {}); // 기다리기 전에 그만두면 아무도 받지 않는 오류가 된다
        whole.set(path, r);
      }
      return whole.get(path);
    };
    const original = async (i, x) => {
      const { path, offset, length } = layers[i][x];
      if (opened.has(path)) return opened.get(path).read(offset, scratch[x].subarray(0, length));
      const part = (data.get(path) ?? (await readWhole(path))).subarray(offset, offset + length);
      if (part.length !== length) throw new Error(`LoRA bake: ${path} is short`);
      return part;
    };
    device.pushErrorScope("validation");
    device.pushErrorScope("out-of-memory");
    let failed = null;
    try {
      for (const p of paths) {
        if (data.has(p)) continue;
        if (!sources.has(p)) throw new Error(`LoRA bake: ${p}`);
        const h = await sources.get(p).open?.();
        if (h) opened.set(p, h);
      }
      let path = null;
      for (const [n, i] of order.entries()) {
        if (layers[i].q.path !== path) {
          await queue.onSubmittedWorkDone(); // 올리는 중인 사본이 쌓이지 않게
          path = layers[i].q.path;
          const at = paths.indexOf(path);
          for (const p of [...whole.keys()]) if (paths.indexOf(p) < at) whole.delete(p);
          for (const p of paths.slice(at, at + 3)) if (!data.has(p) && !opened.has(p)) readWhole(p);
        }
        await layer(i, await original(i, "q"), await original(i, "s"));
        onProgress((n + 1) / order.length);
      }
      await queue.onSubmittedWorkDone();
    } catch (e) {
      failed = e;
    }
    for (const h of opened.values()) h.close();
    for (const b of Object.values(own)) b.destroy();
    const errors = [await device.popErrorScope(), await device.popErrorScope()].filter(Boolean);
    if (failed) throw failed;
    if (errors.length) throw new Error(errors[0].message);
    return report;
  }
  return baker;
}

export { createBaker };

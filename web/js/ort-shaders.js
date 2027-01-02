// ORT Web 1.26의 WebGPU 셰이더 두 개(어텐션 FlashAttention · int8 선형층 DP4AMatMulNBits)를 같은 계산을 하는 빠른 판으로 바꿔 끼운다.
// ort.js가 ORT를 불러오기 전에 불러온다. 내보내는 것은 없다 — 불러오면 GPUDevice의 두 함수를 감싼다.
//
// 까닭: 원래 어텐션 셰이더는 함수 안 배열을 반복문 변수로 색인한다. NVIDIA · Windows(D3D12)에서는 그 배열이 레지스터에 못 올라가 느리다.
//   반복문을 모두 펼치면 풀린다. RTX 5070 Ti에서 1024² Turbo 8스텝이 표준 12.9 → 8.4초, '빠르게' 11.8 → 7.4초(2027-01-02 실측).
// 바인딩 · uniform · 디스패치 수는 ORT가 정한 그대로라 본체(WGSL)만 바꾼다. 선형층은 비트까지 같은 값이고, 어텐션은 마지막 자리 반올림이 다르다.
//
// 바꾸는 조건(하나라도 아니면 원래 셰이더 그대로):
//   - NVIDIA + Windows. 다른 곳에서는 재지 않았다 — 펼친 코드가 오히려 느릴 수 있다.
//   - ORT가 넘긴 셰이더 원문이 아는 것과 같다(KNOWN). 1.26은 그래프 구성이나 장치에 따라 다른 변형을 만들 수 있고, ORT 버전을 바꾸면 원문도 바뀐다.
//     버전을 올리면 저절로 꺼지므로, 그때 새 ORT의 속도와 견줘 다시 만들거나 이 파일을 지운다.
//   - 주소에 ?shaders=0이 없다(바꾸기 전후를 견줄 때 쓴다).
// 바꾼 셰이더로 파이프라인을 만들지 못하면 그 자리에서 원래 셰이더로 만든다 — ORT는 차이를 모른다.

// 원문 지문: FNV-1a 32비트 + 길이
function fingerprint(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(16) + ":" + text.length;
}
const lines = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("\n");
const before = (code, mark) => code.slice(0, code.indexOf(mark));

// ── 어텐션 ──
// 머리 크기 128(= vec4 32개), 마스크 없음. 호출 하나가 질의 한 행을 맡아 키를 K행씩 읽으며 softmax를 이어서 계산한다.
//   T: q · k · v의 자료형. wg: 워크그룹 크기(= 한 타일의 질의 행 수).
//   defer: 나눗셈을 끝에 한 번만 한다 — fp16에서는 누적값이 넘쳐 NaN이 되므로 fp32에서만 쓴다.
//   pmax · pden: 지금까지 읽은 키의 최대 점수와 그 기준의 softmax 분모. 키를 읽는 곳의 if를 select로 바꾸면 마지막 타일에서 버퍼 밖을 읽는다.
// ORT는 질의 64행마다 워크그룹 하나를 내보낸다. 여기서는 한 워크그룹이 더 많은 행을 맡으므로 남는 워크그룹은 바로 끝난다.
function attention(code, { T, wg, defer }) {
  const V = 32,
    K = 8,
    MIN = "-3.4028234663852886e+38f";
  const head = before(code, "const max_k_step").replace("workgroup_size_x: u32 = 64", `workgroup_size_x: u32 = ${wg}`);
  return `${head}
const V = ${V}u;
const K = ${K}u;
var<workgroup> kt : array<array<vec4<${T}>, ${V}>, ${K}>;
var<workgroup> vt : array<array<vec4<${T}>, ${V}>, ${K}>;
@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) li : u32) {
  let tiles = (uniforms.new_sequence_length + workgroup_size_x - 1u) / workgroup_size_x;
  if (wid.x >= uniforms.batch_size * num_heads * tiles) { return; }
  let bh = wid.x / tiles;
  let qi = (wid.x % tiles) * workgroup_size_x + li;
  let qok = qi < uniforms.new_sequence_length;
  let total = uniforms.total_sequence_length;
  let qo = ((bh / num_heads * uniforms.new_sequence_length + select(0u, qi, qok)) * num_heads + bh % num_heads) * V;
  let base = bh / uniforms.n_reps * uniforms.present_sequence_length * V;
  let alpha = ${T}(uniforms.alpha);
${lines(V, (i) => `  let q${i} = q[qo + ${i}u] * alpha; var o${i} = vec4<${T}>(0);`)}
  var pmax = ${MIN};
  var pden = 0f;
  for (var ks = 0u; ks < total; ks += K) {
    workgroupBarrier();
    for (var idx = li; idx < V * K; idx += workgroup_size_x) {
      let r = idx / V;
      let c = idx % V;
      if (ks + r < total) {
        kt[r][c] = present_key[base + ks * V + idx];
        vt[r][c] = present_value[base + ks * V + idx];
      } else {
        kt[r][c] = vec4<${T}>(0);
        vt[r][c] = vec4<${T}>(0);
      }
    }
    workgroupBarrier();
${lines(K, (k) => `    var s${k} = ${T}(0);`)}
${lines(V, (i) => lines(K, (k) => `    s${k} += dot(q${i}, kt[${k}][${i}]);`))}
${lines(K, (k) => `    let f${k}_ = select(${MIN}, f32(s${k}), ks + ${k}u < total);`)}
    var m = pmax;
${lines(K, (k) => `    m = max(m, f${k}_);`)}
${lines(K, (k) => `    let e${k} = select(0f, exp(f${k}_ - m), ks + ${k}u < total);`)}
    let keep = select(exp(pmax - m), 0f, pden == 0f);
    let den = pden * keep + (${Array.from({ length: K }, (_, k) => `e${k}`).join(" + ")});
${defer ? "    let inv = 1f;\n    let ratio = keep;" : "    let inv = 1f / max(den, 1e-30f);\n    let ratio = pden * keep * inv;"}
    pmax = m;
    pden = den;
${lines(K, (k) => `    let w${k} = ${T}(e${k} * inv);`)}
${lines(V, (i) => `    {\n      var a = vec4<${T}>(0);\n${lines(K, (k) => `      a = fma(vt[${k}][${i}], vec4<${T}>(w${k}), a);`)}\n      o${i} = fma(o${i}, vec4<${T}>(${T}(ratio)), a);\n    }`)}
  }
  if (qok) {
${defer ? "    let fin = 1f / max(pden, 1e-30f);\n" : ""}${lines(V, (i) => `    output[qo + ${i}u] = o${i}${defer ? " * fin" : ""};`)}
  }
}
`;
}

// ── int8 선형층 ──
// 타일을 A 64행 × B 64열에서 64 × 128로 키운다. B 타일은 ORT가 64열마다 하나씩 내보내므로 홀수 번째는 바로 끝난다.
// 호출 하나가 A 한 행 × B 32열을 맡고, 안쪽 차원은 32칸(vec4<u32> 2개)씩 읽는다. 한 서브그룹의 호출들이 같은 B 주소를 읽어야 빠르다 — 행과 열을 나누는 방식을 바꾸면 2~3.5배 느려진다.
function linear(code) {
  const ROWS = 64,
    COLS = 128,
    C = 32;
  const load = (tile, scale, src, scales, at, div, xor) => `{ ${tile}[half][row] = ${src}[${at} * K16 + kv + half]${xor}; if (half == 0u) { ${scale}[row] = ${scales}[${at} * (uniforms.K / ${div}u) + kv / ${div / 16}u]; } }`;
  return `${before(code, "alias output_type").trimEnd()}
fn dot32(a0 : vec4<u32>, b0 : vec4<u32>, a1 : vec4<u32>, b1 : vec4<u32>, scale : f32) -> f32 {
  var s = dot4I8Packed(a0[0], b0[0]);
${[1, 2, 3].map((i) => `  s += dot4I8Packed(a0[${i}], b0[${i}]);`).join("\n")}
${[0, 1, 2, 3].map((i) => `  s += dot4I8Packed(a1[${i}], b1[${i}]);`).join("\n")}
  return f32(s) * scale;
}
var<workgroup> ta : array<array<vec4<u32>, ${ROWS}>, 2>;
var<workgroup> tb : array<array<vec4<u32>, ${COLS}>, 2>;
var<workgroup> sa : array<f32, ${ROWS}>;
var<workgroup> sb : array<f32, ${COLS}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_index) li : u32) {
  let batch = wid.x / (uniforms.num_M_tile * uniforms.num_N_tile);
  if (batch >= uniforms.batch_count) { return; }
  let nt = wid.x % uniforms.num_N_tile;
  if ((nt & 1u) == 1u) { return; }
  let ab = (wid.x / uniforms.num_N_tile) % uniforms.num_M_tile * 64u;
  let bb = nt * 64u;
  let ao = batch * uniforms.M;
  let K16 = uniforms.K16;
  let lr = li % ${ROWS}u;
  let lc = li / ${ROWS}u * ${C}u;
  let half = li & 1u;
  let row = li >> 1u;
${lines(C / 4, (i) => `  var o${i} = vec4<f32>(0);`)}
  for (var kv = 0u; kv < K16; kv += 2u) {
    if (bb + row < uniforms.N) ${load("tb", "sb", "input_b", "scales_b", "(bb + row)", 32, " ^ vec4<u32>(0x80808080u)")}
    if (row < ${ROWS}u && ab + row < uniforms.M) ${load("ta", "sa", "input_a", "scales_a", "(ao + ab + row)", 128, "")}
    workgroupBarrier();
    let a0 = ta[0][lr];
    let a1 = ta[1][lr];
    let scale = sa[lr];
${lines(C, (c) => `    o${c >> 2}[${c & 3}] += dot32(a0, tb[0][lc + ${c}u], a1, tb[1][lc + ${c}u], scale * sb[lc + ${c}u]);`)}
    workgroupBarrier();
  }
  if (ab + lr < uniforms.M) {
    let at = (ao + ab + lr) * uniforms.N;
    let col = bb + lc;
${lines(C / 4, (i) => `    if (col + ${i * 4}u < uniforms.N) { output[(at + col) / 4u + ${i}u] = vec4<output_element_t>(o${i}); }`)}
  }
}
`;
}

// ── 바꿔 끼우기 ──
// 셰이더 모듈의 label은 ORT의 커널 이름이다. 지문은 ORT 1.26.0이 만든 원문의 것
const KNOWN = {
  FlashAttention: {
    "4fdc4a0e:11056": (code) => attention(code, { T: "f32", wg: 256, defer: true }), // 표준
    "50244a96:11052": (code) => attention(code, { T: "f16", wg: 128, defer: false }), // 빠르게
  },
  DP4AMatMulNBits: { "b08a7016:10962": linear },
};
const faster = ({ label, code }) => KNOWN[label]?.[fingerprint(code)]?.(code);

const fits = ({ limits: l }) => l.maxComputeInvocationsPerWorkgroup >= 256 && l.maxComputeWorkgroupSizeX >= 256 && l.maxComputeWorkgroupStorageSize >= 16384;
const onWindows = () => (navigator.userAgentData?.platform ?? navigator.platform ?? "").startsWith("Win");
const wanted = (device) => device.adapterInfo?.vendor === "nvidia" && onWindows() && fits(device);

function install(P) {
  const { createShaderModule, createComputePipeline, createComputePipelineAsync } = P,
    originals = new WeakMap(); // 바꾼 모듈 → 원래 모듈을 만드는 함수
  let failed = false; // 한 번 실패하면 이 페이지에서는 더 바꾸지 않는다
  const giveUp = (e) => {
    if (!failed) console.warn("ORT shader replacement failed, using the original shaders:", e);
    failed = true;
  };
  P.createShaderModule = function (desc) {
    const code = !failed && KNOWN[desc.label] && wanted(this) ? faster(desc) : null;
    if (!code) return createShaderModule.call(this, desc);
    // 여기서 난 오류가 ORT의 오류 검사에 걸리지 않게 따로 받는다 — 복구는 파이프라인을 만들 때 한다
    this.pushErrorScope("validation");
    const m = createShaderModule.call(this, { ...desc, code });
    this.popErrorScope().then((e) => e && giveUp(e.message), () => {});
    originals.set(m, () => createShaderModule.call(this, desc));
    return m;
  };
  const withOriginal = (desc) => ({ ...desc, compute: { ...desc.compute, module: originals.get(desc.compute.module)() } });
  P.createComputePipelineAsync = function (desc) {
    const p = createComputePipelineAsync.call(this, desc);
    if (!originals.has(desc.compute.module)) return p;
    return p.catch((e) => {
      giveUp(e);
      return createComputePipelineAsync.call(this, withOriginal(desc));
    });
  };
  // 동기 함수는 실패를 바로 알 수 없어 원래 셰이더로 만든다(ORT 1.26은 비동기 함수를 쓴다)
  P.createComputePipeline = function (desc) {
    return createComputePipeline.call(this, originals.has(desc.compute.module) ? withOriginal(desc) : desc);
  };
}

if (typeof GPUDevice !== "undefined" && new URLSearchParams(location.search).get("shaders") !== "0") install(GPUDevice.prototype);

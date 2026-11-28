// DiT 그래프(ONNX protobuf 바이트)에 픽셀 헤드용 특징 출력 `pixel_feat`를 덧붙인다 — 세션을 만들기 직전에, 브라우저 안에서.
//
// 픽셀 헤드(pixel-head.js)는 DiT `final_layer.linear`의 입력(마지막 블록 출력 → LayerNorm → adaLN 변조, 토큰당 2048)을 읽는다.
// 그 텐서는 v_pred에서 되돌릴 수 없어(2048 → 64 선형) 그래프 출력으로 꺼내야 한다. 서버 그래프를 변형마다 새로 만들어 올리는 대신
// 받은 바이트를 고친다: 서버·변환 페이지·사용자 모델의 어떤 그래프에도 그대로 듣고, 옵션을 끄면 원래 그래프 그대로다.
//
// 하는 일: 첫 출력(v_pred)에서 입력 0번을 따라 거슬러 올라가 처음 만나는 선형층(MatMul 계열)의 입력 X를 찾고,
//   node   Cast(X, to=FLOAT) → pixel_feat      (X가 이미 fp32면 값은 그대로다)
//   output pixel_feat: float32 [1, 1, feat_h, feat_w, 2048]
// 를 GraphProto 끝에 붙인다. 원래 필드는 건드리지 않으므로 다른 출력의 값은 바뀌지 않는다
// (2026-11-27 실측: 표준 그래프에서 출력을 붙여도 생성 이미지 해시 동일).
//
// WebNN 그래프(export/webnn/)는 두 가지가 달라 opts.featHW = [feat_h, feat_w](= latent 크기의 절반)를 주면 그에 맞춘다 (2026-11-28 실측: 붙여도 해시 동일):
//   · X가 [1, 토큰, 2048] 3차원이다 → Cast 뒤에 Reshape([1, 1, feat_h, feat_w, 2048])를 더 붙인다(형상은 상수 초기값. WebNN 세션은 해상도마다
//     다시 만들므로 그때의 크기를 준다). 5차원으로 선언만 하면 세션 생성이 형상 추론 오류로 실패한다.
//   · int8 ConvRot 그래프는 그 선형층의 입력이 회전된 값이다(X → Reshape → MatMul(회전) → Reshape). 회전 전 X를 집는다 — 회전된 값을 주면 헤드 그림이 깨진다.
// protobuf는 필요한 필드만 읽는다 — ModelProto.graph(7), GraphProto.node(1)/output(12), NodeProto.input(1)/output(2)/op_type(4), ValueInfoProto.name(1).
// 쓰는 것은 NodeProto, ValueInfoProto, (WebNN) GraphProto.initializer(5)의 TensorProto { dims(1), data_type(2), int64_data(7), name(8) }.

const PIXEL_FEAT = "pixel_feat";
const LINEAR_OPS = new Set(["MatMul", "MatMulNBits", "Gemm", "MatMulInteger"]);
const FEAT_DIM = 2048;
const dec = new TextDecoder(),
  enc = new TextEncoder();

function readVarint(b, p) {
  let v = 0,
    mul = 1;
  for (;;) {
    const x = b[p++];
    v += (x & 0x7f) * mul;
    if (x < 0x80) return [v, p];
    mul *= 128;
  }
}
// 메시지 [p, end)의 필드를 차례로 돌려준다: { field, wire, start(태그 위치), p0·p1(길이 구분 필드의 내용 범위), value(varint) }
function* fields(b, p, end) {
  while (p < end) {
    const start = p;
    let tag;
    [tag, p] = readVarint(b, p);
    const field = Math.floor(tag / 8),
      wire = tag & 7;
    if (wire === 0) {
      let value;
      [value, p] = readVarint(b, p);
      yield { field, wire, start, value };
    } else if (wire === 2) {
      let len;
      [len, p] = readVarint(b, p);
      yield { field, wire, start, p0: p, p1: p + len };
      p += len;
    } else if (wire === 1) p += 8;
    else if (wire === 5) p += 4;
    else throw new Error(`protobuf wire type ${wire}`);
  }
}
const str = (b, f) => dec.decode(b.subarray(f.p0, f.p1));

function varint(v) {
  const out = [];
  while (v >= 0x80) {
    out.push((v % 128) | 0x80);
    v = Math.floor(v / 128);
  }
  out.push(v);
  return out;
}
const concat = (parts) => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
};
// 길이 구분 필드 하나 (문자열이면 UTF-8로)
const lenField = (field, body) => {
  const bytes = typeof body === "string" ? enc.encode(body) : body;
  return concat([varint(field * 8 + 2), varint(bytes.length), bytes]);
};
const intField = (field, v) => Uint8Array.from([...varint(field * 8), ...varint(v)]);

// 그래프 바이트 → pixel_feat 출력을 붙인 새 바이트. 이미 있으면 그대로, 구조를 못 찾으면 null.
// featHW: WebNN 그래프일 때 [feat_h, feat_w] (위 설명). 없으면 표준 그래프로 보고 X를 그대로 낸다.
function addPixelTap(bytes, { featHW = null } = {}) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let graph = null;
  for (const f of fields(b, 0, b.length)) if (f.field === 7 && f.wire === 2) graph = f;
  if (!graph) return null;

  const producer = new Map(); // 출력 이름 → { op, in0 }
  const outputs = [];
  for (const f of fields(b, graph.p0, graph.p1)) {
    if (f.wire !== 2) continue;
    if (f.field === 1) {
      let in0 = null,
        op = "";
      const outs = [];
      for (const g of fields(b, f.p0, f.p1)) {
        if (g.wire !== 2) continue;
        if (g.field === 1 && in0 === null) in0 = str(b, g);
        else if (g.field === 2) outs.push(str(b, g));
        else if (g.field === 4) op = str(b, g);
      }
      for (const o of outs) producer.set(o, { op, in0 });
    } else if (f.field === 12) {
      for (const g of fields(b, f.p0, f.p1)) if (g.field === 1 && g.wire === 2) outputs.push(str(b, g));
    }
  }
  if (outputs.includes(PIXEL_FEAT)) return b;
  let cur = outputs[0],
    feat = null;
  for (let hop = 0; hop < 64 && producer.has(cur); hop++) {
    const n = producer.get(cur);
    if (LINEAR_OPS.has(n.op)) {
      feat = n.in0;
      break;
    }
    cur = n.in0;
  }
  if (!feat) return null;
  if (featHW) {
    // 회전(ConvRot): feat ← Reshape ← MatMul ← Reshape ← X 이면 X로 (선형층 바로 앞에 다른 MatMul이 올 일은 없다 — 그 앞은 adaLN의 Add)
    const r1 = producer.get(feat),
      mm = r1 && r1.op === "Reshape" ? producer.get(r1.in0) : null,
      r0 = mm && mm.op === "MatMul" ? producer.get(mm.in0) : null;
    if (r0 && r0.op === "Reshape" && r0.in0) feat = r0.in0;
  }

  // NodeProto { input: [feat], output: [out], name, op_type: "Cast", attribute: [{ name: "to", i: 1(FLOAT), type: INT(2) }] }
  const attr = concat([lenField(1, "to"), intField(3, 1), intField(20, 2)]);
  const cast = (out) => concat([lenField(1, feat), lenField(2, out), lenField(3, "pixel_feat_out"), lenField(4, "Cast"), lenField(5, attr)]);
  // ValueInfoProto { name, type: TypeProto { tensor_type { elem_type: FLOAT, shape: [1, 1, feat_h, feat_w, 2048] } } }
  const dim = (d) => lenField(1, typeof d === "number" ? intField(1, d) : lenField(2, d));
  const vinfo = (dims) => concat([lenField(1, PIXEL_FEAT), lenField(2, lenField(1, concat([intField(1, 1), lenField(2, concat(dims.map(dim)))])))]);

  let added;
  if (!featHW) added = [lenField(1, cast(PIXEL_FEAT)), lenField(12, vinfo([1, 1, "feat_h", "feat_w", FEAT_DIM]))];
  else {
    const dims = [1, 1, featHW[0], featHW[1], FEAT_DIM];
    const flat = PIXEL_FEAT + "_flat",
      shapeName = PIXEL_FEAT + "_shape";
    // TensorProto { dims: [5], data_type: INT64(7), int64_data(packed), name }
    const init = concat([intField(1, dims.length), intField(2, 7), lenField(7, Uint8Array.from(dims.flatMap(varint))), lenField(8, shapeName)]);
    const reshape = concat([lenField(1, flat), lenField(1, shapeName), lenField(2, PIXEL_FEAT), lenField(3, "pixel_feat_reshape"), lenField(4, "Reshape")]);
    added = [lenField(1, cast(flat)), lenField(1, reshape), lenField(5, init), lenField(12, vinfo(dims))];
  }
  const newGraph = concat([b.subarray(graph.p0, graph.p1), ...added]);
  return concat([b.subarray(0, graph.start), lenField(7, newGraph), b.subarray(graph.p1)]);
}

export { PIXEL_FEAT, addPixelTap };

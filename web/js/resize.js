// 그림 크기 바꾸기 (참조 이미지 snapref.js · 구도 제어 전처리 control-map.js)
// PIL(Pillow)의 LANCZOS 리사이즈를 그대로 옮긴 것 — 원본 노드가 comfy.utils.common_upscale(…, "lanczos")로 PIL을 부른다.
// 가로 → 세로 두 번, 8비트 고정소수점(22비트) 계수, 중간 결과도 8비트로 반올림한다(Pillow src/libImaging/Resample.c).
const PRECISION_BITS = 22;
function lanczosCoeffs(inSize, outSize) {
  const scale = inSize / outSize,
    fscale = Math.max(scale, 1),
    support = 3 * fscale,
    ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2),
    kk = new Float64Array(outSize * ksize);
  const sinc = (x) => (x === 0 ? 1 : Math.sin(x * Math.PI) / (x * Math.PI));
  const lanczos = (x) => (x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale,
      ss = 1 / fscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const w = lanczos((x + xmin - center + 0.5) * ss);
      kk[xx * ksize + x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) {
      const k = ww !== 0 ? kk[xx * ksize + x] / ww : kk[xx * ksize + x];
      kk[xx * ksize + x] = Math.trunc(k < 0 ? -0.5 + k * (1 << PRECISION_BITS) : 0.5 + k * (1 << PRECISION_BITS));
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}
const clip8 = (v) => {
  const x = Math.floor(v / (1 << PRECISION_BITS));
  return x < 0 ? 0 : x > 255 ? 255 : x;
};
// src: Uint8 RGB 묶음(채널 3), w×h → dw×dh
function resizeLanczos(src, w, h, dw, dh) {
  let cur = src,
    cw = w;
  if (dw !== w) {
    const { bounds, kk, ksize } = lanczosCoeffs(w, dw),
      out = new Uint8Array(dw * h * 3);
    for (let y = 0; y < h; y++)
      for (let xx = 0; xx < dw; xx++) {
        const xmin = bounds[xx * 2],
          n = bounds[xx * 2 + 1];
        let s0 = 1 << (PRECISION_BITS - 1),
          s1 = s0,
          s2 = s0;
        for (let x = 0; x < n; x++) {
          const k = kk[xx * ksize + x],
            p = (y * w + xmin + x) * 3;
          s0 += cur[p] * k;
          s1 += cur[p + 1] * k;
          s2 += cur[p + 2] * k;
        }
        const q = (y * dw + xx) * 3;
        out[q] = clip8(s0);
        out[q + 1] = clip8(s1);
        out[q + 2] = clip8(s2);
      }
    cur = out;
    cw = dw;
  }
  if (dh !== h) {
    const { bounds, kk, ksize } = lanczosCoeffs(h, dh),
      out = new Uint8Array(cw * dh * 3);
    for (let yy = 0; yy < dh; yy++) {
      const ymin = bounds[yy * 2],
        n = bounds[yy * 2 + 1];
      for (let x = 0; x < cw; x++) {
        let s0 = 1 << (PRECISION_BITS - 1),
          s1 = s0,
          s2 = s0;
        for (let y = 0; y < n; y++) {
          const k = kk[yy * ksize + y],
            p = ((ymin + y) * cw + x) * 3;
          s0 += cur[p] * k;
          s1 += cur[p + 1] * k;
          s2 += cur[p + 2] * k;
        }
        const q = (yy * cw + x) * 3;
        out[q] = clip8(s0);
        out[q + 1] = clip8(s1);
        out[q + 2] = clip8(s2);
      }
    }
    cur = out;
  }
  return cur;
}
export { resizeLanczos };

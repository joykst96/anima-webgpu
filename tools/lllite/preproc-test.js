// 전처리기 시험(DiT 없이): 그림마다 조건 그림을 만들고, 인코더를 WebGPU와 WASM에서 돌려 비교한다. run-page-test.mjs와 같은 방식의 결과(runs[].png)
(async () => {
  const CFG = Object.assign({ files: [], w: 832, h: 1216 }, /*CFG*/{});
  const out = { runs: [], errors: [] };
  try {
    const cm = await import("/js/control-map.js"), { ort } = await import("/js/ort.js"), { cachedFetch } = await import("/js/weights.js"); // 엔진 모듈을 이 페이지에 바로 불러온다(모델은 올리지 않는다)
    const cv = document.createElement("canvas");
    let last;
    for (const f of CFG.files) {
      const { seq } = await cm.addImage(new File([await (await fetch("/out/lllite-test/" + f)).blob()], f));
      for (const kind of ["gray", "line", "depth"]) {
        const t0 = performance.now(), rgb = await cm.conditionMap(seq, kind, CFG.w, CFG.h);
        const s = +((performance.now() - t0) / 1000).toFixed(2);
        cv.width = CFG.w; cv.height = CFG.h;
        const im = new ImageData(CFG.w, CFG.h);
        for (let i = 0; i < CFG.w * CFG.h; i++) im.data.set([rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], 255], i * 4);
        cv.getContext("2d").putImageData(im, 0, 0);
        last = rgb;
        out.runs.push({ label: f.replace(/\..*/, "") + "_" + kind, s, reload: null, stat: "", log: [], png: cv.toDataURL("image/png") });
      }
    }
    const n = CFG.w * CFG.h, chw = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) chw[c * n + i] = last[i * 3 + c] / 127.5 - 1;
    for (const m of ["any", "pose"]) {
      const g = await cachedFetch(`out/lllite/${m}.enc.onnx`, () => {}), r = {};
      for (const ep of ["webgpu", "wasm"]) {
        const s = await ort.InferenceSession.create(g, { executionProviders: [ep] }), t0 = performance.now();
        r[ep] = Float32Array.from((await s.run({ image: new ort.Tensor("float32", chw, [1, 3, CFG.h, CFG.w]) })).cond.data);
        r[ep + "s"] = +((performance.now() - t0) / 1000).toFixed(2);
        await s.release();
      }
      let a = 0, b = 0;
      for (let i = 0; i < r.wasm.length; i++) { a += (r.webgpu[i] - r.wasm[i]) ** 2; b += r.wasm[i] ** 2; }
      out.errors.push(`${m} 인코더 WebGPU vs WASM ${(100 * Math.sqrt(a / b)).toFixed(4)}% (WebGPU ${r.webgpus}s · WASM ${r.wasms}s)`);
    }
  } catch (e) { out.errors.push(String((e && e.stack) || e).slice(0, 900)); }
  return out;
})()

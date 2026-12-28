// 구도 제어(LLLite) 페이지 생성 시험 — tools/lllite/run-page-test.mjs가 CFG를 채워 별도 Chrome에서 돌린다.
// CFG: model · precision · weights · lowVram · custom · lora(out/loras의 파일) · snapref(참조 그림 파일)
// seq 칸: { label, ui: { 칸: 그림 | null } (화면 조작으로) 또는 slots: { ref|depth|pose: { img | 없으면 끔, kind, model, strength, start, end } }, prompt, seed, cfg, steps, w, h }
(async () => {
  const CFG = Object.assign({ precision: "fast", weights: "fp16", model: "anima_turbo", spectrum: false, pixelHead: false, w: 832, h: 1216, seq: [] }, /*CFG*/{});
  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const out = { runs: [], errors: [], marks: [] };
  window.__diag = out;
  const logText = () => $("log").textContent;
  const waitFor = async (fn, ms, what) => { const t0 = Date.now(); for (;;) { const v = fn(); if (v) return v; if (Date.now() - t0 > ms) throw new Error("시간 초과: " + what); await sleep(100); } };
  const setVal = (id, v) => { const e = $(id); e.value = v; e.dispatchEvent(new Event("input", { bubbles: true })); e.dispatchEvent(new Event("change", { bubbles: true })); };
  const count = (re) => (logText().match(re) || []).length;
  const sha = async (buf) => [...new Uint8Array(await crypto.subtle.digest("SHA-256", buf))].slice(0, 8).map((b) => b.toString(16).padStart(2, "0")).join("");
  try {
    if (document.documentElement.lang !== "ko") throw new Error("시험 도구는 한국어 화면에서만 돕니다 — 주소에 ?lang=ko를 붙이세요"); // 로그 문구로 상태를 읽는다
    await waitFor(() => $("btnLoad") && !$("btnLoad").disabled, 60000, "페이지 준비");
    const loader = await import("/js/loader.js"), { settings } = await import("/js/settings.js");
    const st = await import("/js/lllite-state.js").catch(() => null); // 기능이 없는 이전 판과도 비교할 수 있게
    const cm = await import("/js/control-map.js").catch(() => null);
    Object.assign(settings, { precision: CFG.precision, webnnWeights: CFG.weights, spectrum: CFG.spectrum, pixelHead: CFG.pixelHead, lowVram: !!CFG.lowVram });
    if ($("modelSel").value !== CFG.model) setVal("modelSel", CFG.model);
    const inFile = (id, f) => { const dt = new DataTransfer(); dt.items.add(f); id.files = dt.files; id.dispatchEvent(new Event("change", { bubbles: true })); };
    const getFile = async (url) => new File([await (await fetch(url)).blob()], url.split("/").pop(), { type: "image/png" });
    if (CFG.custom) { // 서버 모델의 파일을 '사용자 설정' 폴더의 파일처럼 넣는다 — custom = 그래프 이름의 앞부분(<...>_q8a4fns 앞)
      const base = CFG.custom + "_q8a4fns.onnx", dir = "/out/dit/", list = [];
      const add = async (n, need) => { const q = await fetch(dir + n); if (q.ok) list.push(new File([await q.blob()], n)); else if (need) throw new Error(n + " 없음"); };
      for (const n of [base, base.replace(".onnx", "_f16.onnx"), base.replace(".onnx", "_k.onnx"), base.replace(".onnx", "_k_f16.onnx")]) await add(n);
      await add(base + ".manifest.json", true);
      for (const n of (await (await fetch(dir + base + ".manifest.json")).json()).shards) await add(n.split("/").pop(), true);
      loader.setCustomFiles(list);
    }
    if (CFG.lora) { // LoRA 한 줄 — 첫 로드 때 함께 병합된다
      inFile(document.querySelector(".lora-row input[type=file]"), await getFile("/out/loras/" + CFG.lora));
      await (await import("/js/lora-ui.js")).loraReadsDone?.();
      await waitFor(() => !$("btnLoraApply").disabled, 20000, "LoRA 읽기");
    }
    if (CFG.snapref) { inFile($("snaprefFile0"), await getFile("/out/lllite-test/" + CFG.snapref)); await sleep(3000); }
    const srcs = {};
    let seq = 1000;
    const plain = async (url) => { // control-map.js가 없을 때: 크기만 맞춘다
      const bm = await createImageBitmap(await (await fetch(url)).blob());
      return { seq: ++seq, name: url, map: async (kind, W, H) => { const c = new OffscreenCanvas(W, H), x = c.getContext("2d"); x.drawImage(bm, 0, 0, W, H); const d = x.getImageData(0, 0, W, H).data, o = new Uint8Array(W * H * 3); for (let i = 0; i < W * H; i++) o.set(d.subarray(i * 4, i * 4 + 3), i * 3); return o; } };
    };
    const source = async (img) => (srcs[img] ??= cm ? await cm.imageSource(new File([await (await fetch("/out/lllite-test/" + img)).blob()], img)) : await plain("/out/lllite-test/" + img));
    const load = async () => {
      const n = count(/로드 완료/g), t0 = performance.now();
      await loader.loadAll();
      if (count(/로드 완료/g) <= n) throw new Error("로드 실패");
      await loader.loadState.warmup;
      return +((performance.now() - t0) / 1000).toFixed(1);
    };
    for (const c of CFG.seq) {
      if (c.ui) { // 화면으로: { 칸: 그림 | null(끔) } — 파일 칸에 넣거나 체크를 끄고, 미리보기와 자동 반영이 끝나기를 기다린다
        for (const [id, img] of Object.entries(c.ui)) {
          if (img) inFile($("lllFile_" + id), await getFile("/out/lllite-test/" + img));
          else $("lllOn_" + id).click();
        }
        if (c.queue) { setVal("prompt", c.prompt); $("btnGen").click(); } // 미리보기를 만드는 도중에 생성을 누른다
        const { queueBusy } = await import("/js/queue-state.js");
        await sleep(500);
        await waitFor(() => !queueBusy() && !loader.loadState.loading && Object.entries(c.ui).every(([id, img]) => !img || ($("lllCanvas_" + id).width > 1 && !loader.ditNeedsReload(loader.sess.dit))), 120000, "화면 반영 " + c.label);
        await loader.loadState.warmup;
      } else if (st) for (const id of st.LLLITE_SLOTS) {
        const s = c.slots?.[id];
        if (s?.scene) Object.assign(st.ll[id], { on: true, source: (await import("/js/pose3d-source.js")).sceneSource(s.scene), kind: "body", model: "pose", strength: s.strength ?? 1, start: s.start ?? 0, end: s.end ?? 1 });
        else if (s) Object.assign(st.ll[id], { on: true, source: await source(s.img), kind: s.kind ?? "as", model: s.model ?? (id === "pose" ? "pose" : "any"), strength: s.strength ?? 1, start: s.start ?? 0, end: s.end ?? 1 });
        else st.ll[id].source = null;
      }
      const vals = { width: c.w ?? CFG.w, height: c.h ?? CFG.h, seed: c.seed ?? 11, batch: 1 };
      const { queueBusy } = await import("/js/queue-state.js"); // 저VRAM 모드는 장이 끝난 뒤 큐가 잠긴 채로 세션을 다시 올린다
      await waitFor(() => !queueBusy() && !loader.loadState.loading, 120000, "앞 장 정리");
      let reload = null;
      if (!loader.sess.dit || loader.ditNeedsReload(loader.sess.dit)) reload = await load();
      if (c.steps) Object.assign(vals, { steps: c.steps });
      if (c.cfg) Object.assign(vals, { cfg: c.cfg });
      if (c.sampler) Object.assign(vals, { sampler: c.sampler });
      for (const [k, v] of Object.entries(vals)) setVal(k, v);
      if (!!c.speed !== $("speedChk").checked) $("speedChk").click();
      setVal("prompt", c.prompt);
      if (c.neg !== undefined) setVal("negative", c.neg);
      const n = count(/완료 — |생성 실패|생성 중단됨|건너뜀 — /g), l0 = logText().length, t0 = performance.now();
      out.marks.push({ t: Date.now(), label: c.label });
      $("btnGen").click();
      await waitFor(() => count(/완료 — |생성 실패|생성 중단됨|건너뜀 — /g) > n, 400000, "생성 " + c.label);
      const s = +((performance.now() - t0) / 1000).toFixed(1);
      await sleep(400);
      const cv = $("canvas"), d = cv.getContext("2d").getImageData(0, 0, cv.width, cv.height).data;
      out.runs.push({ label: c.label, s, reload, mods: (loader.sess.dit?.lllite ?? []).map((m) => m.id + ":" + m.model).join(","), precision: loader.sess.dit?.precision, hash: await sha(d.buffer), stat: $("genStat").textContent, png: cv.toDataURL("image/png"),
        log: logText().slice(l0).split("\n").filter((l) => /구도|실패|오류|건너뜀|WebNN|못/.test(l)).slice(0, 8) });
    }
  } catch (e) { out.errors.push(String((e && e.stack) || e).slice(0, 900)); }
  out.log = logText().split("\n").filter((l) => /구도|실패|오류|건너뜀|로드 완료|WebNN|못|워밍업/.test(l)).slice(-30);
  return out;
})()

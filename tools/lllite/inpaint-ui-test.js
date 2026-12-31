// 인페인트를 화면 조작으로 시험한다(편집 화면 → 생성 버튼 → 결과). 별도 Chrome에서:
//   node tools/webnn/webnn-bench-run.mjs http://localhost:5179/ tools/lllite/inpaint-ui-test.js
// DRY = true면 모델을 올리지 않고 편집한 것이 작업까지 가는지만 본다
(async () => {
  const DRY = /*DRY*/false, OBJECT = /*OBJECT*/false, FINDER = /*FINDER*/"cpu", BUSY = /*BUSY*/false, PRECISION = /*PRECISION*/"fast"; // BUSY: 다른 그림을 만드는 중에 인페인트 생성을 두 장 누른다 · OBJECT: 물건 선택
  const $ = (id) => document.getElementById(id), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const out = { steps: [], errors: [], marks: [], pngs: {} };
  window.__diag = out;
  const waitFor = async (fn, ms, what) => { const t0 = Date.now(); for (;;) { const v = await fn(); if (v) return v; if (Date.now() - t0 > ms) throw new Error("시간 초과: " + what); await sleep(100); } };
  const setVal = (id, v) => { const e = $(id); e.value = v; for (const t of ["input", "change"]) e.dispatchEvent(new Event(t, { bubbles: true })); };
  const logText = () => $("log").textContent, count = (re) => (logText().match(re) || []).length;
  const getFile = async (n) => new File([await (await fetch("/out/lllite-test/inp/" + n)).blob()], n, { type: "image/png" });
  const pixels = async (blob) => { const b = await createImageBitmap(blob, { colorSpaceConversion: "none" }), c = new OffscreenCanvas(b.width, b.height).getContext("2d"); c.drawImage(b, 0, 0); return c.getImageData(0, 0, b.width, b.height).data; };
  const step = (name, v) => out.steps.push({ name, ...v });
  try {
    await waitFor(() => $("btnLoad") && !$("btnLoad").disabled, 60000, "페이지 준비");
    const ed = await import("/js/inpaint-editor.js"), st = await import("/js/lllite-state.js"), q = await import("/js/queue-state.js"), eng = await import("/js/engine.js"), { runBatch } = await import("/js/queue.js"), { settings } = await import("/js/settings.js"), { ditNeedsReload } = await import("/js/reload.js");
    Object.assign(settings, { precision: PRECISION, spectrum: false, pixelHead: false, finder: FINDER });
    setVal("modelSel", "animaTurbo12b_turbo");
    for (const [k, v] of Object.entries({ width: 832, height: 1216, seed: 11, batch: 1 })) setVal(k, v);
    const open = async (n) => { const dt = new DataTransfer(); dt.items.add(await getFile(n)); $("ipFile").files = dt.files; $("ipFile").dispatchEvent(new Event("change", { bubbles: true })); await sleep(1200); if ($("ipDialog").open) $("btnIpOk").click(); await sleep(800); };
    // 그림 좌표로 한 획: 화면 배율은 캔버스에 맞춘 상태(fit)로 계산한다
    const stroke = async (pts, W, H) => {
      const c = $("ipCanvas"), r = c.getBoundingClientRect(), k = Math.min(r.width / W, r.height / H), ox = r.left + (r.width - W * k) / 2, oy = r.top + (r.height - H * k) / 2;
      pts.forEach(([x, y], i) => c.dispatchEvent(new PointerEvent(i ? "pointermove" : "pointerdown", { clientX: ox + x * k, clientY: oy + y * k, button: i ? -1 : 0, buttons: 1, pointerId: 1, isPrimary: true, bubbles: true, cancelable: true })));
      const [x, y] = pts.at(-1);
      c.dispatchEvent(new PointerEvent("pointerup", { clientX: ox + x * k, clientY: oy + y * k, button: 0, buttons: 0, pointerId: 1, isPrimary: true, bubbles: true }));
      await sleep(300);
    };
    const painted = async () => { const v = await ed.inpaintValue(); if (!v) return null; const m = await pixels(v.mask), g = v.grow ?? 16; let n = 0; for (let i = 0; i < m.length; i += 4) n += m[i] > 127; return { v, m, g, share: +(n / (m.length / 4)).toFixed(3) }; };
    const gen = async (name, prompt) => {
      setVal("prompt", prompt);
      const p = await painted(), before = logText().length, n = count(/완료 — |생성 실패|생성 중단됨|건너뜀 — |시작하지 못함/g), t0 = performance.now();
      let job = null;
      const spy = setInterval(() => (job ??= q.jobState.cur ?? q.genQueue[0] ?? null), 5);
      out.marks.push({ t: Date.now(), label: name });
      if (DRY) await runBatch(); else $("btnGen").click();
      await waitFor(() => count(/완료 — |생성 실패|생성 중단됨|건너뜀 — |시작하지 못함/g) > n, 200000, name);
      const s = +((performance.now() - t0) / 1000).toFixed(1);
      await waitFor(() => !q.queueBusy() && !eng.loadState.loading, 60000, "정리");
      clearInterval(spy);
      const r = { s, stat: $("genStat").textContent, size: job && [job.pxW, job.pxH], slots: job?.lllite?.map((x) => [x.id, x.model, x.denoise, x.source.seq, x.source.full]) ?? null, painted: p?.share ?? null, editing: ed.inpaintActive(), log: logText().slice(before).split("\n").filter((l) => /인페인트|실패|건너뜀|로드 완료|다시/.test(l)).map((l) => l.slice(0, 160)) };
      if (!DRY) {
        const c = $("canvas"), d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
        r.hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", d.buffer))].slice(0, 8).map((b) => b.toString(16).padStart(2, "0")).join("");
        if (p && p.share < 1) { // 넓힌 범위 밖은 원본 그대로여야 한다
          const o = await pixels(p.v.image), W = c.width, H = c.height, near = new Uint8Array(W * H);
          for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (p.m[(y * W + x) * 4] > 127 && !(x && y && x < W - 1 && y < H - 1 && p.m[(y * W + x - 1) * 4] > 127 && p.m[(y * W + x + 1) * 4] > 127 && p.m[((y - 1) * W + x) * 4] > 127 && p.m[((y + 1) * W + x) * 4] > 127)) for (let j = Math.max(0, y - p.g); j <= Math.min(H - 1, y + p.g); j++) near.fill(1, j * W + Math.max(0, x - p.g), j * W + Math.min(W, x + p.g + 1)); else if (p.m[(y * W + x) * 4] > 127) near[y * W + x] = 1;
          let inside = 0, outside = 0;
          for (let i = 0; i < W * H; i++) if (d[i * 4] !== o[i * 4] || d[i * 4 + 1] !== o[i * 4 + 1] || d[i * 4 + 2] !== o[i * 4 + 2]) near[i] ? inside++ : outside++;
          Object.assign(r, { changedInside: inside, changedOutside: outside });
        }
        out.pngs[name] = c.toDataURL("image/jpeg", 0.9);
      }
      step(name, r);
    };
    const TEXT = "1girl, solo, black hair, short hair, school uniform, indoors", CUP = "1girl, brown hair, green eyes, sweater, cafe, table, sitting, upper body";
    if (!DRY) { await eng.loadAll(); await waitFor(() => count(/셰이더 워밍업 (끝|건너뜀)/g), 120000, "워밍업"); step("load", { reload: ditNeedsReload(eng.ditSessions.animaTurbo12b_turbo) }); }
    if (OBJECT) {
      const at = async ([x, y]) => { // 클릭하고 끝날 때까지. 돌려주는 값: 걸린 시간 · 칠한 비율 · 도중에 보인 말들
        const t0 = performance.now(), said = new Set();
        await stroke([[x, y]], 832, 1216);
        await waitFor(() => (said.add($("ipFind").hidden ? "" : $("ipFindText").textContent), $("ipFind").hidden || !$("ipFindRetry").hidden), 120000, "물건 찾기");
        return { s: +((performance.now() - t0) / 1000 - 0.3).toFixed(1), share: (await painted())?.share ?? 0, said: [...said].filter(Boolean), hint: $("ipHint").textContent };
      };
      const mark = (label) => out.marks.push({ t: Date.now(), label });
      const mask = async (name) => { const v = await ed.inpaintValue(), b = await createImageBitmap(v.image), c = new OffscreenCanvas(b.width, b.height), g = c.getContext("2d"), m = await pixels(v.mask); g.drawImage(b, 0, 0); const d = g.getImageData(0, 0, b.width, b.height); for (let i = 0; i < m.length; i += 4) if (m[i] > 127) { d.data[i] = 255; d.data[i + 1] >>= 1; } g.putImageData(d, 0, 0); const u = await new Promise(async (ok) => { const r = new FileReader(); r.onload = () => ok(r.result); r.readAsDataURL(await c.convertToBlob({ type: "image/jpeg", quality: 0.85 })); }); out.pngs[name] = u; };
      mark("loaded"); await open("rm_hard2.png");
      const tool = document.querySelector('#ipTools [data-tool="object"]');
      step("tool", { hidden: tool.hidden || !tool.offsetParent });
      tool.click(); await sleep(200);
      mark("first"); step("cup", await at([410, 1080])); await mask("cup");
      step("cup_again", await at([410, 1080])); await mask("cup_big");
      step("hair", await at([400, 90])); await mask("cup_hair");
      $("ipUndo").click(); $("ipUndo").click(); await sleep(300);
      setVal("ipGrow", 24);
      step("after_undo", { share: (await painted())?.share, grow: (await ed.inpaintValue())?.grow });
      setVal("ipDenoise", 1); setVal("prompt", CUP); await sleep(1500); mark("generate");
      const n = count(/완료 — |생성 실패/g);
      $("btnGen").click();
      await waitFor(() => q.queueBusy(), 60000, "큐에 들어감"); await sleep(1500);
      $("ipEdit").click(); await sleep(300);
      step("lamp_while_generating", await at([705, 45])); await mask("lamp");
      if (FINDER === "cpu") { // 만드는 중에 새 그림을 읽는다 → 취소도 해 본다
        document.querySelector('#ipTools [data-tool="pen"]').click(); await stroke([[100, 1100], [130, 1100]], 832, 1216); tool.click();
        const g = at([600, 30]); await sleep(1200); $("ipFindCancel").click(); await g;
        step("cancelled", { frames: document.querySelectorAll("iframe").length, busy: q.queueBusy() });
        step("read_while_generating", { ...(await at([600, 30])), busyAfter: q.queueBusy() });
      }
      await waitFor(() => count(/완료 — |생성 실패/g) > n && !q.queueBusy(), 100000, "생성");
      out.pngs.result = $("canvas").toDataURL("image/jpeg", 0.9);
      mark("pen"); document.querySelector('#ipTools [data-tool="pen"]').click(); await stroke([[100, 1150], [160, 1150]], 832, 1216); tool.click();
      step("lamp2_after_pen", await at([600, 30]));
      mark("close"); $("ipQuit").click(); await sleep(2500); mark("end"); step("closed_frames", { frames: document.querySelectorAll("iframe").length });
      step("log", { log: logText().split("\n").filter((l) => /인페인트|물건|실패|로드 완료|완료 — /.test(l)).map((l) => l.slice(0, 140)) });
      return out;
    }
    if (BUSY) {
      setVal("prompt", TEXT);
      $("btnGen").click();
      await waitFor(() => q.queueBusy(), 5000, "큐");
      await open("rm_hard2.png");
      setVal("ipSize", 200);
      await stroke([[410, 960], [410, 1190]], 832, 1216);
      setVal("ipDenoise", 1); setVal("batch", 2); setVal("prompt", CUP);
      const busy = q.queueBusy(), n = count(/완료 — /g);
      $("btnGen").click(); $("btnGen").click(); // 두 번째는 무시돼야 한다
      await waitFor(() => count(/완료 — |생성 실패|건너뜀 — |시작하지 못함/g) >= n + 3, 200000, "세 장");
      await waitFor(() => !q.queueBusy(), 60000, "정리"); await sleep(1500);
      out.pngs.busy = $("canvas").toDataURL("image/jpeg", 0.9);
      step("busy", { busyAtClick: busy, made: count(/완료 — /g), thumbs: $("gallery").children.length, editing: ed.inpaintActive(), log: logText().split("\n").filter((l) => /인페인트|실패|건너뜀|로드 완료|완료 — /.test(l)).map((l) => l.slice(0, 140)) });
      return out;
    }
    await gen("text_before", TEXT);
    await open("rm_hard2.png");
    setVal("ipSize", 200);
    await stroke([[410, 960], [410, 1190]], 832, 1216); await stroke([[540, 1010], [540, 1150]], 832, 1216);
    setVal("ipDenoise", 1);
    await gen("inpaint_cup", CUP);
    await gen("inpaint_same", CUP); // 그대로 다시: 재료 번호와 그림이 같아야 한다
    if (!ed.inpaintActive()) throw new Error("편집이 닫혔음");
    $("ipEdit").click(); await sleep(400);
    await stroke([[300, 1100], [300, 1180]], 832, 1216); // 칠한 곳만 바꾼다: 인코딩을 다시 하지 않아야 한다
    await gen("inpaint_mask_changed", CUP);
    $("ipStateQuit").click(); await sleep(600);
    step("closed", { active: ed.inpaintActive(), source: st.ll.inpaint.source });
    await gen("text_after", TEXT); // 처음과 같은 그림이어야 한다
    $("btnSketch").click(); await sleep(1000);
    setVal("ipColor", "#d03030"); setVal("ipSize", 220);
    await stroke([[416, 420], [416, 800]], 832, 1216); await stroke([[300, 500], [540, 500]], 832, 1216);
    await gen("sketch", "no humans, red apple on a table, still life, simple background");
  } catch (e) { out.errors.push(String(e?.stack ?? e).slice(0, 900)); out.tail = logText().slice(-900); }
  return out;
})()

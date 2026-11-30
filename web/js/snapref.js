// SnapRef(참조 이미지): 전처리 → VAE 인코딩 → 레퍼런스 패스 → K/V 보관 → 생성 호출의 입력. 상태·그래프 설명은 snapref-state.js.
//
// 한 장을 만들 때의 흐름 (queue.js runJob이 snaprefForJob을 부른다):
//   1) 참조 이미지를 원본 노드와 같은 규칙으로 줄인다(1MP 이하, 각 변 16의 배수, lanczos) — 고를 때 한 번 (setSnaprefImage)
//   2) VAE 인코더로 잠재를 만든다 — 이미지마다 한 번
//   3) 레퍼런스 패스: 그 잠재를 σ = 0, 위치 오프셋·모드 벡터·ref 전용 LoRA와 함께 레퍼런스용 그래프에 한 번 통과시켜
//      블록마다 self-attention K/V를 받는다 — (이미지, 모드, 출력 해상도, 모델·LoRA)가 바뀔 때만
//   4) K/V를 GPU 버퍼로 올려 두고, 조건 호출의 ref_k_i·ref_v_i에 준다. 무조건 호출은 참조 길이 0(tgt 전용 LoRA는 양쪽 다 켠다).
// 출력 해상도가 조건인 이유: 참조 토큰의 위치(RoPE)를 타깃 가운데에 맞춰 옮기는데, 그 오프셋이 타깃 크기에 달렸다.
// WebNN으로 올린 모델은 3)·4)가 다르다 — 이 파일의 "WebNN 경로" 절.
import { $, log } from "./dom.js";
import { PATHS } from "./config.js";
import { CTX_LEN, LAT_C } from "./constants.js";
import { HAS_F16, disposeRun, disposeTensor, f32ToF16, loadOrtWebnn, ort } from "./ort.js";
import { cachedFetch, createSession, createWebnnRefSession, loadSnaprefRefSession, loadState, lowVramRestore, parkForSnapref, parkWebgpuShared, releaseWebnnGen, resizeWebnnDit, restoreWebgpuShared, sess, webnnSnaprefAvailable } from "./loader.js";
import { loraGraphScale } from "./lora.js";
import { encodePrompt } from "./prompt.js";
import { hasSnaprefInputs, idleSnaprefFeed, snap } from "./snapref-state.js";

const REF_MEGAPIXELS = 1.0; // 원본 노드의 기본값 (참조를 이 넓이 이하로 줄인다 — 키우지는 않는다)
const ENC_HALO = 16; // 인코더 앞부분을 띠로 나눌 때의 겹침(latent 줄). 수용영역이 위 11 / 아래 10줄이라 11 이상이면 한 번에 돌린 것과 같다
const ENC_ROWS = 32; // 띠 하나의 코어 높이(latent 줄)
const ENC_FEAT = 384; // 인코더 앞부분 출력의 채널 수
const HIDDEN = 2048;

// ───────── 1) 전처리 ─────────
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
// 원본 노드 _encode_image의 크기 규칙: 넓이를 megapixels 이하로(키우지 않음), 각 변을 16의 배수로 내림
function refSize(w, h, megapixels = REF_MEGAPIXELS) {
  const s = Math.min(1, Math.sqrt((megapixels * 1024 * 1024) / (w * h)));
  return [Math.max(16, Math.floor(Math.trunc(w * s) / 16) * 16), Math.max(16, Math.floor(Math.trunc(h * s) / 16) * 16)];
}
// ComfyUI는 이미지를 float32(값/255)로 들고 있다가 리사이즈 직전에 255를 곱해 uint8로 '버림'한다 — 몇몇 값은 1 내려간다. 그대로 따른다.
const U8_ROUNDTRIP = Uint8Array.from({ length: 256 }, (_, v) => Math.trunc(Math.fround(255 * Math.fround(v / 255))));

// 이미지 파일(또는 Blob) → 참조 { seq, name, width, height, data: Float32Array CHW [-1, 1] }. 알파는 흰 배경에 합성한다.
let imageSeq = 0;
async function prepareReference(file) {
  const bmp = await createImageBitmap(file, { colorSpaceConversion: "none" });
  const w = bmp.width,
    h = bmp.height;
  const cv = new OffscreenCanvas(w, h),
    cx = cv.getContext("2d", { willReadFrequently: true });
  cx.fillStyle = "#fff";
  cx.fillRect(0, 0, w, h);
  cx.drawImage(bmp, 0, 0);
  bmp.close();
  const rgba = cx.getImageData(0, 0, w, h).data,
    rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = U8_ROUNDTRIP[rgba[i]];
    rgb[j + 1] = U8_ROUNDTRIP[rgba[i + 1]];
    rgb[j + 2] = U8_ROUNDTRIP[rgba[i + 2]];
  }
  const [dw, dh] = refSize(w, h);
  const out = resizeLanczos(rgb, w, h, dw, dh),
    n = dw * dh,
    data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) data[c * n + i] = Math.fround(out[i * 3 + c] / 255) * 2 - 1;
  return { seq: ++imageSeq, name: file.name ?? "", srcWidth: w, srcHeight: h, width: dw, height: dh, data };
}
// 참조 이미지를 바꾼다(null이면 지움). 받아 둔 잠재·K/V는 다음 생성 때 새로 만든다.
async function setSnaprefImage(file) {
  snap.image = file ? await prepareReference(file) : null;
  return snap.image;
}

// ───────── 2) VAE 인코딩 ─────────
// 인코더는 앞부분(conv·정규화만 — 가로 띠로 나눠 돌린다)과 뒷부분(어텐션 + 뒤쪽 conv, latent 해상도)으로 나뉘어 있다.
// 한 번에 돌리면 실행 순간 GPU가 약 9GB까지 오르고, 띠로 나누면 약 5GB다. 결과는 같다(겹침이 수용영역보다 넓다).
// 출력은 Wan21 정규화까지 끝난 잠재(fp16) — DiT의 latent 입력에 그대로 넣는다.
async function encodeReference(img) {
  const base = PATHS.snapref.encoder,
    dataUrl = base + ".onnx.data",
    opts = { executionProviders: ["webgpu"] };
  const data = await cachedFetch(dataUrl, () => {});
  const ext = () => [{ path: dataUrl.split("/").pop(), data, get: () => cachedFetch(dataUrl, () => {}, true) }];
  const front = await createSession(await cachedFetch(base + "_front.onnx", () => {}), opts, ext());
  let back = null;
  try {
    back = await createSession(await cachedFetch(base + "_back.onnx", () => {}), opts, ext());
    const IH = img.height,
      IW = img.width,
      H = IH / 8,
      W = IW / 8,
      fOut = front.outputNames[0],
      bIn = back.inputNames.find((n) => n !== "image");
    const feat = new Float32Array(ENC_FEAT * H * W);
    for (let s0 = 0; s0 < H; s0 += ENC_ROWS) {
      const s1 = Math.min(H, s0 + ENC_ROWS),
        i0 = Math.max(0, s0 - ENC_HALO),
        i1 = Math.min(H, s1 + ENC_HALO),
        ph = (i1 - i0) * 8,
        fh = i1 - i0;
      const strip = new Float32Array(3 * ph * IW);
      for (let c = 0; c < 3; c++) strip.set(img.data.subarray(c * IH * IW + i0 * 8 * IW, c * IH * IW + i1 * 8 * IW), c * ph * IW);
      const st = new ort.Tensor("float32", strip, [1, 3, ph, IW]);
      const o = await front.run({ image: st });
      const f = o[fOut].data; // (1, 384, 1, fh, W)
      for (let c = 0; c < ENC_FEAT; c++) feat.set(f.subarray(c * fh * W + (s0 - i0) * W, c * fh * W + (s1 - i0) * W), c * H * W + s0 * W);
      disposeTensor(st);
      disposeRun(o);
    }
    // 뒷부분은 image를 모양으로만 쓴다(값은 읽지 않는다) — 같은 크기의 0 텐서를 넘긴다
    const ft = new ort.Tensor("float32", feat, [1, ENC_FEAT, 1, H, W]),
      zt = new ort.Tensor("float32", new Float32Array(3 * IH * IW), [1, 3, IH, IW]);
    const o = await back.run({ [bIn]: ft, image: zt });
    const lat = o.latent.data.slice(); // fp16 (Float16Array 또는 비트 패턴 Uint16Array)
    disposeTensor(ft);
    disposeTensor(zt);
    disposeRun(o);
    return { seq: img.seq, data: lat, h: H, w: W };
  } finally {
    await front.release().catch(() => {});
    if (back) await back.release().catch(() => {});
  }
}

// ───────── 3) 레퍼런스 패스 ─────────
// 파이썬 round와 같은 짝수 반올림 (원본이 위치 오프셋을 round()로 구한다 — Math.round는 0.5 경계에서 한 칸 어긋난다)
const roundHalfEven = (x) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));
// 참조 토큰의 위치 오프셋 (t, h, w): 시간축은 어댑터의 ref_t, 공간은 타깃 가운데에 맞춘다. latH·latW = 타깃 latent, refH·refW = 참조 latent
function refOffsets(info, latH, latW, refH, refW) {
  const hp = Math.floor(refH / 2),
    wp = Math.floor(refW / 2);
  return [info.ref_t, roundHalfEven(Math.floor(latH / 2) / 2 - hp / 2), roundHalfEven(Math.floor(latW / 2) / 2 - wp / 2)];
}
async function adapterInfo() {
  if (!snap.info) {
    const res = await fetch(PATHS.snapref.adapter + ".json");
    if (!res.ok) throw new Error(`어댑터 정보(${PATHS.snapref.adapter}.json)를 받지 못함: ${res.status}`);
    snap.info = await res.json();
  }
  return snap.info;
}
const f16 = (f32) => (HAS_F16 ? new Float16Array(f32) : f32ToF16(f32));

// (이미지, 모드, 타깃 latent 크기, 지금 올라간 가중치)에 대한 K/V를 만든다 → { key, tokens, cpu: { ref_k_i / ref_v_i: { data(fp16 배열), dims } }, gpu: null }
async function runReferencePass(job, latH, latW, key) {
  const info = await adapterInfo(),
    img = job.snapref.image,
    mode = job.snapref.mode,
    mi = info.modes.indexOf(mode);
  if (mi < 0) throw new Error(`이 어댑터에는 '${mode}' 모드가 없음 (있는 모드: ${info.modes.join(", ")})`);
  const say = (m) => {
    $("genStat").textContent = m;
    log(m, "dim");
  };
  const t0 = performance.now();
  // 참조 쪽 문맥은 빈 캡션(원본 노드의 기본값). 텍스트 인코더가 올라와 있는 지금 만들어 둔다
  const ctx = await encodePrompt("", false);
  // 생성용 세션을 전부 내리고(GPU를 비우고) 인코딩과 레퍼런스 패스를 돈 뒤 다시 올린다. 못 내리면 겹쳐서 돈다(GPU를 더 쓴다).
  const parked = await parkForSnapref(job.modelKey);
  if (!parked) log("참조 이미지 — 생성용 모델을 올려 둔 채로 준비합니다(모델 캐시를 쓸 수 없어 내렸다 올리지 못함 — GPU 메모리를 더 씁니다)", "dim");
  try {
    return await referencePassBody(job, latH, latW, key, info, img, mode, mi, ctx, say, t0, () => loadSnaprefRefSession(job.modelKey));
  } finally {
    if (parked) {
      say("참조 이미지 — 생성용 모델 다시 올리는 중...");
      await lowVramRestore();
    }
  }
}
// openRef(lat) = 레퍼런스 패스용 세션을 만든다(표준: _srR 그래프의 WebGPU 세션 / WebNN: 참조 크기로 고정한 WebNN 세션). 없으면 null.
// K/V는 그래프가 낸 레이아웃 그대로 받아 둔다: 표준 (1, 토큰, 2048) / WebNN K (1,16,128,토큰) · V (1,16,토큰,128).
async function referencePassBody(job, latH, latW, key, info, img, mode, mi, ctx, say, t0, openRef) {
  let lat = snap.latent;
  try {
    if (!lat || lat.seq !== img.seq) {
      say(`참조 이미지 인코딩 (${img.width}×${img.height})...`);
      lat = snap.latent = await encodeReference(img);
    }
  } catch (e) {
    disposeTensor(ctx.ctx);
    throw e;
  }
  const tEnc = performance.now();
  say("참조 이미지 — 레퍼런스 패스용 모델 올리는 중...");
  const ref = await openRef(lat).catch((e) => {
    disposeTensor(ctx.ctx);
    throw e;
  });
  if (!ref) {
    disposeTensor(ctx.ctx);
    throw new Error("이 모델에는 SnapRef 레퍼런스 패스용 그래프가 없음");
  }
  const own = [ctx.ctx];
  const t = (type, data, dims) => {
    const x = new ort.Tensor(type, data, dims);
    own.push(x);
    return x;
  };
  let out = null;
  try {
    const feed = {
      latent: t("float16", lat.data, [1, LAT_C, 1, lat.h, lat.w]),
      timesteps: t("float32", new Float32Array(1), [1]), // σ = 0
      context: ctx.ctx,
      pos_off: t("float32", Float32Array.from(refOffsets(info, latH, latW, lat.h, lat.w)), [3]),
      mode_vec: t("float32", Float32Array.from(info.mode_embed[mi]), [1, 1, HIDDEN]),
      lora_scale3: t("float32", Float32Array.of(1, 0, mode === "style" ? 1 : 0), [3]), // (ref, tgt, style)
    };
    if (ref.inputNames.includes("negpip_mask")) feed.negpip_mask = t("float16", f16(new Float32Array(CTX_LEN).fill(1)), [1, CTX_LEN, 1]);
    if (ref.inputNames.includes("lora_scale")) feed.lora_scale = t("float32", Float32Array.of(loraGraphScale()), [1]); // 사용자 LoRA는 레퍼런스 패스에도 같은 강도로
    const names = ref.outputNames.filter((n) => n.startsWith("kv_"));
    say("참조 이미지 — 레퍼런스 패스...");
    out = await ref.run(feed, names);
    const cpu = {};
    for (const n of names) cpu[n.replace("kv_", "ref_")] = { data: out[n].data.slice(), dims: out[n].dims.slice() };
    const vd = out[names.find((n) => n.startsWith("kv_v_"))].dims; // V: 표준 (1, 토큰, 2048) / WebNN (1, 16, 토큰, 128)
    const tokens = vd[vd.length - 2];
    log(
      `참조 준비 끝 — ${img.width}×${img.height}, 토큰 ${tokens}, 모드 ${mode} ` +
        `(인코딩 ${((tEnc - t0) / 1000).toFixed(1)}s + 레퍼런스 패스 ${((performance.now() - tEnc) / 1000).toFixed(1)}s)`,
      "ok",
    );
    return { key, tokens, cpu, gpu: null };
  } finally {
    disposeRun(out);
    own.forEach(disposeTensor);
    await ref.release().catch(() => {});
  }
}

// ───────── 4) K/V를 GPU에 올려 두기 ─────────
// 세션이 전부 내려가면 ORT가 WebGPU 디바이스를 새로 만든다(모델 교체·저VRAM 모드) — 그때는 CPU 사본에서 다시 올린다.
function dropGpu(kv) {
  if (!kv || !kv.gpu) return;
  for (const b of [...(kv.gpu.bufs ?? []), ...(kv.gpu.mls ?? [])]) {
    try {
      b.destroy();
    } catch {}
  }
  kv.gpu = null;
}
async function uploadKv(kv) {
  const device = await ort.env.webgpu.device;
  if (kv.gpu && kv.gpu.device === device) return kv.gpu.feed;
  dropGpu(kv);
  const bufs = [],
    feed = {};
  for (const [name, { data, dims }] of Object.entries(kv.cpu)) {
    const buf = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, data);
    bufs.push(buf);
    feed[name] = ort.Tensor.fromGpuBuffer(buf, { dataType: "float16", dims });
  }
  kv.gpu = { device, bufs, feed };
  return feed;
}

// 받아 둔 잠재·K/V를 버린다 (참조를 지울 때)
function clearSnaprefCache() {
  dropGpu(snap.kv);
  snap.kv = null;
  snap.latent = null;
}

// ───────── 생성 한 장의 입력 ─────────
// 큐에 넣을 때의 참조 상태 (queue.js enqueueGenerate). 참조를 쓰지 않으면 null.
const snapshotSnapref = () => (snap.enabled && snap.image ? { image: snap.image, mode: snap.mode } : null);

// 이 장의 DiT 호출에 더할 입력 { pos, neg, used, dispose }. pos = 조건 호출, neg = 무조건 호출(참조 길이 0).
// 타깃용 그래프가 아니면 빈 입력, 참조를 쓰지 않는 장이면 전부 0(원래 그래프와 같은 값).
async function snaprefForJob(job, latH, latW) {
  const none = { pos: {}, neg: {}, used: false, dispose() {} };
  if (sess.dit.precision === "webnn") return snaprefFeedWebnn(job, none); // 세션은 webnnSessionForJob이 이미 맞춰 놓았다
  if (!hasSnaprefInputs(sess.dit)) {
    // 참조를 켠 채 올렸는데도 타깃용 그래프가 아니면(requestedSnapref) 이 모델에 SnapRef용 그래프가 없는 것이다 — 다시 로드해도 달라지지 않는다.
    // 참조를 켜기 전에 올린 모델이면 다시 로드하면 적용된다(생성 중이라 자동으로 다시 올리지 못한 경우).
    if (job.snapref)
      log(
        sess.dit.requestedSnapref
          ? "참조 이미지 — 이 모델에는 SnapRef용 그래프가 없음. 참조 없이 생성"
          : "참조 이미지 — 지금 로드된 모델에는 적용되지 않음(모델을 다시 로드하면 적용). 참조 없이 생성",
        "dim",
      );
    return none;
  }
  const idle = idleSnaprefFeed(sess.dit);
  const off = { pos: idle.feed, neg: idle.feed, used: false, dispose: () => idle.own.forEach(disposeTensor) };
  if (!job.snapref) return off;
  if (job.speed) {
    log("참조 이미지 — SPEED(도중에 해상도가 바뀜)에서는 쓰지 않음. 참조 없이 생성", "dim");
    return off;
  }
  try {
    const key = [job.snapref.image.seq, job.snapref.mode, latH, latW, job.modelKey, loadState.ditGen].join("|");
    if (!snap.kv || snap.kv.key !== key) {
      dropGpu(snap.kv);
      snap.kv = null;
      snap.kv = await runReferencePass(job, latH, latW, key);
    }
    const refFeed = await uploadKv(snap.kv);
    idle.own.forEach(disposeTensor);
    const on = idleSnaprefFeed(sess.dit, [0, 1, 0]); // tgt 전용 LoRA는 참조를 쓰는 장의 모든 호출에 켠다
    return { pos: { ...on.feed, ...refFeed }, neg: on.feed, used: true, dispose: () => on.own.forEach(disposeTensor) };
  } catch (e) {
    console.error(e);
    log(`참조 이미지를 쓰지 못함 — ${e.message}. 참조 없이 생성`, "err");
    return off;
  }
}

// ───────── WebNN 경로 ─────────
// WebNN은 형상이 고정이라 참조 길이 0을 받지 못하고, 세션끼리 가중치를 나누지 않는다(세션 하나가 가중치 한 벌). 그래서 세션을 장에 맞춰 바꾼다:
//   참조를 쓰는 장   생성용 세션 내림 → 인코딩(WebGPU) → 레퍼런스 패스용 세션(<그래프>_srR, 참조 크기) → K/V를 CPU로 → 내림
//                    → 타깃용 세션(<그래프>_srT, 타깃 크기 + 참조 토큰 수 고정) → K/V를 GPU 텐서(MLTensor)로 올림
//   참조를 안 쓰는 장 원래 그래프의 세션(해상도만 맞춘다)
// K/V는 그래프의 MatMul 피연산자 레이아웃 그대로다: ref_k_i (1,16,128,토큰) · ref_v_i (1,16,토큰,128), fp16.
// 타깃용 그래프에는 pos_off·mode_vec·tgt 전용 LoRA 스케일이 상수로 굳혀 있어 입력은 참조 K/V뿐이다.
// 무조건 호출(CFG > 1)은 참조를 읽지 않아야 하는데 참조 길이를 0으로 줄 수 없다 → 가림 변형(<그래프>_srTb)을 쓴다:
//   q·k 내적에 P칸(16)이 덧붙어 있다(q 쪽 1, 타깃 key 쪽 0). 참조 key 입력은 128 + P행이고, 덧붙인 행에 b/P를 넣으면 그 key의 점수에 b가 더해진다.
//   조건 호출 = 레퍼런스 패스의 K에 0행을 붙인 것(b = 0), 무조건 호출 = 덧붙인 행이 −30000/P인 텐서 하나를 블록 28개에 같이 준다(내용은 0, V는 조건 쪽 그대로).
//   스텝 시간은 같고 GPU를 약 2.4GB 더 쓴다(2026-11-29 실측) — 그래서 CFG 1인 장은 가림 없는 그래프를 쓴다.
// queue.js runJob이 장을 시작할 때 부른다(동적 WebNN 세션일 때): 이 장의 해상도·참조에 맞는 세션으로 만들어 둔다.
async function webnnSessionForJob(job) {
  const key = job.modelKey,
    H = job.pxH / 8,
    W = job.pxW / 8;
  const mask = job.cfg > 1; // 무조건 호출이 있는 장
  const fits = (refN) => !sess.dit.released && (sess.dit.refN || 0) === refN && (!refN || !!sess.dit.refPad === mask) && sess.dit.staticLat.h === H && sess.dit.staticLat.w === W;
  const plain = async () => {
    if (!fits(0)) await resizeWebnnDit(key, H, W);
  };
  if (!job.snapref) return plain();
  if (!(await webnnSnaprefAvailable(key, mask))) {
    log(`참조 이미지 — 이 모델의 WebNN 그래프에는 SnapRef용 그래프가 없음${mask ? "(CFG > 1용)" : ""}. 참조 없이 생성`, "dim");
    return plain();
  }
  try {
    // K/V는 가림 여부와 무관하다(레퍼런스 패스는 같다). 올려 둔 텐서의 모양만 다르다 → 가림 여부가 바뀌면 다시 만든다(CPU 사본을 놓았으므로)
    const kvKey = ["webnn", mask ? "mask" : "", job.snapref.image.seq, job.snapref.mode, H, W, key, loadState.ditGen].join("|");
    if (!snap.kv || snap.kv.key !== kvKey) {
      dropGpu(snap.kv);
      snap.kv = null;
      snap.kv = await runReferencePassWebnn(job, H, W, kvKey);
    }
    if (!fits(snap.kv.tokens) && !(await resizeWebnnDit(key, H, W, snap.kv.tokens, mask))) throw new Error("타깃용 세션을 만들지 못함");
  } catch (e) {
    console.error(e);
    log(`참조 이미지를 쓰지 못함 — ${e.message}. 참조 없이 생성`, "err");
    await plain();
  }
}
async function runReferencePassWebnn(job, latH, latW, key) {
  const info = await adapterInfo(),
    img = job.snapref.image,
    mode = job.snapref.mode,
    mi = info.modes.indexOf(mode);
  if (mi < 0) throw new Error(`이 어댑터에는 '${mode}' 모드가 없음 (있는 모드: ${info.modes.join(", ")})`);
  const say = (m) => {
    $("genStat").textContent = m;
    log(m, "dim");
  };
  const t0 = performance.now();
  const ctx = await encodePrompt("", false); // 참조 쪽 문맥은 빈 캡션
  // 생성용 WebNN 세션을 먼저 내려 GPU를 비운다(인코딩은 WebGPU에서 돈다). 다시 올리는 것은 webnnSessionForJob의 몫이다.
  try {
    await releaseWebnnGen(job.modelKey);
    // 인코딩은 WebGPU에서 돈다 — 남아 있는 WebGPU 세션(TE·어댑터·VAE·픽셀 헤드)을 내렸다가 인코딩 뒤 다시 올려야 인코더의 실행 버퍼가 GPU에 남지 않는다
    if (!snap.latent || snap.latent.seq !== img.seq) {
      const parked = await parkWebgpuShared();
      try {
        say(`참조 이미지 인코딩 (${img.width}×${img.height})...`);
        snap.latent = await encodeReference(img);
      } finally {
        if (parked) await restoreWebgpuShared(parked);
      }
    }
  } catch (e) {
    disposeTensor(ctx.ctx);
    throw e;
  }
  const kv = await referencePassBody(job, latH, latW, key, info, img, mode, mi, ctx, say, t0, (lat) => createWebnnRefSession(job.modelKey, lat.h, lat.w));
  return { ...kv, layout: "webnn" };
}
// K/V를 MLTensor로 올려 둔다(세션과 같은 MLContext). 올린 뒤에는 CPU 사본을 놓는다 — 컨텍스트는 모델을 다시 로드할 때만 바뀌고, 그때는 K/V도 새로 만든다.
// 컨텍스트를 못 만든 브라우저에서는 CPU 텐서를 그대로 넘긴다(스텝마다 올라가 느리다).
// 가림 변형 세션(s.refPad = P)이면 K를 128 + P행으로 올리고(덧붙인 행 0), 무조건 호출용 입력(feedNeg)도 만든다.
const MASK_BIAS = -30000; // 참조 key의 점수에 더할 값 (fp16 범위 안에서 softmax 가중치가 0이 된다)
const F16 = HAS_F16 ? Float16Array : null;
async function uploadKvWebnn(kv, s) {
  const mlctx = s.wnnDyn.ctx,
    ortW = await loadOrtWebnn(),
    P = s.refPad || 0;
  if (kv.gpu && kv.gpu.ctx === mlctx && kv.gpu.pad === P) return kv.gpu;
  if (!kv.cpu) throw new Error("참조 K/V가 다른 세션 구성에 올라가 있음 — 다음 장에서 다시 만듭니다");
  if (P && !F16) throw new Error("이 브라우저에는 Float16Array가 없어 무조건 호출용 가림 입력을 만들 수 없음");
  dropGpu(kv);
  const mls = [];
  const put = async (data, dims) => {
    if (!mlctx) return new ortW.Tensor("float16", data, dims);
    const ml = await mlctx.createTensor({ dataType: "float16", shape: dims, writable: true });
    mlctx.writeTensor(ml, data);
    mls.push(ml);
    return ortW.Tensor.fromMLTensor(ml, { dataType: "float16", dims });
  };
  const feed = {},
    R = kv.tokens,
    rows = 128 + P;
  for (const [name, { data, dims }] of Object.entries(kv.cpu)) {
    if (P && name.startsWith("ref_k_")) {
      const k = new F16(16 * rows * R); // (1,16,128,R) → (1,16,128 + P,R): 헤드마다 0행 P개를 덧붙인다
      for (let h = 0; h < 16; h++) k.set(data.subarray(h * 128 * R, (h + 1) * 128 * R), h * rows * R);
      feed[name] = await put(k, [1, 16, rows, R]);
    } else feed[name] = await put(data, dims);
  }
  let feedNeg = feed;
  if (P) {
    const m = new F16(16 * rows * R);
    for (let h = 0; h < 16; h++) m.fill(MASK_BIAS / P, (h * rows + 128) * R, (h + 1) * rows * R);
    const mt = await put(m, [1, 16, rows, R]);
    feedNeg = { ...feed };
    for (const name of Object.keys(feed)) if (name.startsWith("ref_k_")) feedNeg[name] = mt;
  }
  kv.gpu = { ctx: mlctx, mls, feed, feedNeg, pad: P };
  if (mlctx) kv.cpu = null;
  return kv.gpu;
}
async function snaprefFeedWebnn(job, none) {
  const s = sess.dit;
  if (!job.snapref) return none;
  if (!s.wnnDyn) log("참조 이미지 — 이 모델의 WebNN 그래프(정적)에서는 쓰지 않음. 참조 없이 생성", "dim");
  else if (job.speed) log("참조 이미지 — SPEED(도중에 해상도가 바뀜)에서는 쓰지 않음. 참조 없이 생성", "dim");
  if (!s.refN || !snap.kv || snap.kv.layout !== "webnn" || snap.kv.tokens !== s.refN) return none; // 참조 없이 만드는 까닭은 webnnSessionForJob이 이미 알렸다
  try {
    const g = await uploadKvWebnn(snap.kv, s);
    return { pos: g.feed, neg: g.feedNeg, used: true, dispose() {} };
  } catch (e) {
    // 타깃용 세션은 참조 입력 없이 돌 수 없다 — 이 장은 실패로 끝나고(큐가 알린다), 받아 둔 K/V를 버려 다음 장에서 다시 만든다
    dropGpu(snap.kv);
    snap.kv = null;
    throw e;
  }
}
// 모델을 다시 로드하면(다른 모델·LoRA 반영·옵션 변경) WebNN 컨텍스트가 바뀐다 — 옛 컨텍스트에 올려 둔 K/V를 놓는다(GPU 약 1GB)
if (typeof document !== "undefined")
  document.addEventListener("anima:load-done", () => {
    const g = snap.kv && snap.kv.gpu;
    if (g && "mls" in g && !(sess.dit && sess.dit.wnnDyn && sess.dit.wnnDyn.ctx === g.ctx)) {
      dropGpu(snap.kv);
      snap.kv = null;
    }
  });

export { clearSnaprefCache, prepareReference, refOffsets, refSize, resizeLanczos, setSnaprefImage, snaprefForJob, snapshotSnapref, webnnSessionForJob };

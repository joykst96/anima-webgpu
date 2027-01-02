// 체크포인트 변환 실행 (화면 없음): 변환 Worker(workers/convert-worker.js)를 띄워 dir 아래에 '<folder>_base'(Turbo LoRA를 주면 '<folder>_turbo'도)를 만든다.
// 변환 페이지(convert/convert-page.js)와 생성 페이지 '사용자 설정'의 '체크포인트 변환해 넣기'(custom-convert.js)가 같이 쓴다 —
// 매핑표 주소 · Worker에 보내는 메시지 · 폴더 이름 규칙을 한 곳에 둔다. 무엇을 어떤 순서로 쓰는지는 convert-core.js convertMap이 정한다.
import { $t, workerUrl } from "./i18n.js";

const MAP_URL = new URL("../convert/anima2b.map.json", import.meta.url).href;
// WebNN용 동적 그래프의 매핑표 (export/make_convert_map.py --webnn / --webnn-int8). 해당 체크박스를 켰을 때만 쓴다.
//   fp16: 템플릿 <stem>_q8a4fn{s,Ls}_wnnd{,n}{,_sp}.onnx 8개 + Spectrum 머리 <stem>_q8a4fns_wnnd_head{,k}.onnx + 슬롯 그래프의 lora_manifest 2개 (n = NegPip 입력)
//   int8 ConvRot: <stem>_q8a4fn{s,Ls}_wnndr{,n}{,_sp}.onnx 8개 + 같은 fp16 머리 + lora_manifest 2개. 가중치는 이 브라우저에서 회전·양자화한다.
const WEBNN_MAPS = { fp16: new URL("../convert/anima2b.wnn.map.json", import.meta.url).href, int8: new URL("../convert/anima2b.wnnr.map.json", import.meta.url).href };

// 결과 폴더 이름의 앞부분: 사용자가 적은 이름, 비우면 체크포인트 파일 이름. 폴더 이름에 못 쓰는 글자는 _로.
const convertFolderName = (name, ckptName) => (name.trim() || ckptName.replace(/\.safetensors$/i, "")).replace(/[\\/:*?"<>|]+/g, "_");

// 참조 이미지(SnapRef)용 그래프를 만들 수 있는 배포인가: 매핑표에 그 절이 있고 템플릿 폴더에 그래프가 있을 때만(SnapRef를 올리지 않은 배포에서는 못 만든다).
async function snaprefConvertible(templateDir) {
  try {
    const map = await (await fetch(MAP_URL)).json();
    const first = map.snapref && Object.values(map.snapref.graphs).find((g) => !g.optional);
    return !!first && (await fetch(templateDir + first.file, { method: "HEAD" })).ok;
  } catch {
    return false;
  }
}

// ── 공식 Turbo LoRA: Hugging Face에서 받아 브라우저 저장소(OPFS)에 둔다 ──
// 사용자가 LoRA 파일을 따로 구해 고르지 않아도 Turbo 변형을 만들 수 있게 한다. 이 사이트는 파일을 재배포하지 않는다 — 사용자의 브라우저가 Hugging Face에서 직접 받는다.
// 주소는 저장소의 커밋으로 고정하고, 받은 파일은 SHA-256을 확인한다(관리자의 Turbo 빌드가 쓰는 파일과 같다 → 변환 결과가 파이프라인 산출물과 같은 바이트).
// 새 Turbo LoRA로 바꾸려면 url(커밋) · size · sha256 · name을 함께 바꾼다.
// 보관 위치는 OPFS의 TURBO_LORA_DIR — 페이지 캐시(anima-cache/)에 두면 옛 캐시 정리(weights.js pruneOldCache)가 지운다. 생성 페이지의 '캐시 비우기'가 이 폴더도 지운다(main.js).
const TURBO_LORA = {
  label: "Anima Turbo LoRA v0.2",
  name: "anima-turbo-lora-v0.2.safetensors",
  url: "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/218b5466a07e8a79328dd8b73ff810706d73cb86/anima-turbo-lora-v0.2.safetensors",
  size: 148902616,
  sha256: "1b55e40bdb1d0e5a78cb498f245fccfdaae97823265db957d2aabdcf4cd3caf1",
};
const TURBO_LORA_DIR = "anima-turbo-lora";
const OFFICIAL_LORA = "official"; // startConvert의 lora에 파일 대신 넘기면 위 파일을 받아 쓴다

async function sha256Hex(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...d].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// 받아 둔 것이 있으면 그것을, 없으면 받아서 보관한 뒤 File로 돌려준다. onProgress(frac, cached) — cached: 받아 둔 것을 쓰는 중.
// 보관에 실패해도(OPFS를 못 쓰는 브라우저 등) 받은 것으로 진행한다. 크기 · 해시가 다르면 실패(받아 둔 것이 다르면 지우고 다시 받는다).
async function officialTurboLora({ signal, onProgress = () => {} } = {}) {
  const L = TURBO_LORA;
  let dir = null;
  try {
    dir = await (await navigator.storage.getDirectory()).getDirectoryHandle(TURBO_LORA_DIR, { create: true });
  } catch {
    /* 보관 없이 진행 */
  }
  if (dir)
    try {
      const f = await (await dir.getFileHandle(L.name)).getFile();
      onProgress(1, true);
      if (f.size === L.size && (await sha256Hex(await f.arrayBuffer())) === L.sha256) return f;
      await dir.removeEntry(L.name).catch(() => {});
    } catch {
      /* 받아 둔 것이 없다 */
    }
  signal?.throwIfAborted();
  onProgress(0, false);
  const r = await fetch(L.url, { signal });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const buf = new Uint8Array(L.size),
    reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > L.size) throw new Error($t("convertRun.sizeMismatch"));
    buf.set(value, got);
    got += value.length;
    onProgress(got / L.size, false);
  }
  if (got !== L.size) throw new Error($t("convertRun.sizeMismatch"));
  if ((await sha256Hex(buf)) !== L.sha256) throw new Error($t("convertRun.hashMismatch"));
  if (dir) {
    let w = null;
    try {
      w = await (await dir.getFileHandle(L.name, { create: true })).createWritable();
      await w.write(buf);
      await w.close();
      return await (await dir.getFileHandle(L.name)).getFile();
    } catch {
      await w?.abort().catch(() => {});
    }
  }
  return new File([buf], L.name);
}

// 받아 둔 공식 Turbo LoRA를 지운다. 지운 것이 있으면 true.
async function clearOfficialTurboLora() {
  try {
    const root = await navigator.storage.getDirectory();
    await root.getDirectoryHandle(TURBO_LORA_DIR); // 없으면 여기서 던진다
    await root.removeEntry(TURBO_LORA_DIR, { recursive: true });
    return true;
  } catch {
    return false;
  }
}

// 그 이름을 이미 쓰고 있는가. 같은 이름의 '파일'이 있어도 그렇다(TypeMismatchError) — 없다고 보면 취소할 때 그 파일을 지우게 된다
async function nameTaken(dir, name) {
  try {
    await dir.getDirectoryHandle(name);
    return true;
  } catch (e) {
    if (e.name === "NotFoundError") return false;
    if (e.name === "TypeMismatchError") return true;
    throw e;
  }
}

// 변환을 시작한다.
//   dir: 쓸 수 있는 FileSystemDirectoryHandle(사용자가 고른 폴더 또는 OPFS), folder: 결과 폴더 이름 앞부분(convertFolderName)
//   ckpt · lora: File 또는 convert-core urlSource의 {url, size, name}. lora를 주면 Turbo 변형도 만든다.
//     lora가 OFFICIAL_LORA면 공식 Turbo LoRA를 받아(받아 둔 것이 있으면 그것을) 쓴다 — 받는 동안의 진행도 onProgress로 나간다.
//   webnn · webnn8: WebNN fp16 · int8 ConvRot 파일도, snapref: 참조 이미지용 그래프도, templateDir: 템플릿 그래프 폴더 주소(끝에 /)
//   onProgress({ frac, stage, seconds })
// → { folders: { base, turbo? } (dir 아래에 만들 폴더 이름), done: Promise<{ meta, folders, skipped }>, cancel() }
//   cancel(): 받던 것 · Worker를 끊고 이 변환이 만든 폴더만 지운다(만든 폴더가 있었으면 true). done은 name이 "AbortError"인 오류로 끝난다.
function startConvert({ dir, folder, ckpt, lora = null, webnn = false, webnn8 = false, snapref = false, templateDir, onProgress = () => {} }) {
  const variants = lora ? ["base", "turbo"] : ["base"];
  const folders = Object.fromEntries(variants.map((v) => [v, `${folder}_${v}`])); // Worker가 만드는 이름과 같다
  const t0 = performance.now();
  let wk = null,
    abort = null,
    state = "check"; // check(폴더 확인 · 공식 Turbo LoRA 받는 중) → run(Worker가 쓰는 중) → end
  const made = new Set(); // Worker가 만든 폴더 이름(만들기 직전에 알려 온다)
  const fetching = new AbortController(); // 공식 Turbo LoRA를 받는 동안의 취소
  const aborted = () => Object.assign(new Error($t("convertRun.aborted")), { name: "AbortError" });

  const done = (async () => {
    // 이미 있는 이름이면 시작하지 않는다. Worker도 만들기 직전에 같은 검사를 한다 — LoRA를 받는 동안 생겼을 수 있다.
    for (const name of Object.values(folders)) if (await nameTaken(dir, name)) throw new Error($t("convertRun.folderExists", { name }));
    if (state === "end") throw aborted();
    if (lora === OFFICIAL_LORA) {
      const mb = (TURBO_LORA.size / 2 ** 20).toFixed(0);
      try {
        lora = await officialTurboLora({
          signal: fetching.signal,
          onProgress: (frac, cached) =>
            onProgress({ frac, stage: cached ? $t("convertRun.checkingCached", { label: TURBO_LORA.label }) : $t("convertRun.downloadingLora", { label: TURBO_LORA.label, mb }), seconds: (performance.now() - t0) / 1000 }),
        });
      } catch (e) {
        if (state === "end" || e.name === "AbortError") throw aborted();
        throw new Error($t("convertRun.loraDownloadFailed", { label: TURBO_LORA.label, error: e.message }));
      }
      if (state === "end") throw aborted();
    }
    state = "run";
    wk = new Worker(workerUrl("convert-worker.js"), { type: "module" });
    try {
      return await new Promise((resolve, reject) => {
        abort = reject;
        wk.onmessage = ({ data }) => {
          if (data.type === "progress") onProgress({ frac: data.frac, stage: data.stage, seconds: (performance.now() - t0) / 1000 });
          else if (data.type === "making") made.add(data.name);
          else if (data.type === "done") resolve(data);
          else if (data.type === "error") reject(new Error(data.message));
        };
        wk.onerror = (e) => reject(new Error(e.message || $t("convertRun.workerError")));
        wk.postMessage({
          type: "start", dir, folder, ckpt, lora, strength: 1.0, variants, mapUrl: MAP_URL,
          webnnMapUrls: [...(webnn ? [WEBNN_MAPS.fp16] : []), ...(webnn8 ? [WEBNN_MAPS.int8] : [])],
          snapref, templateDir,
        });
      });
    } finally {
      wk.terminate();
    }
  })();
  // 끝났으면(성공이든 실패든) 취소가 폴더를 건드리지 않는다 — 실패한 변환의 폴더는 Worker가 이미 지웠다
  const settled = done.then(
    () => void (state = "end"),
    () => void (state = "end"),
  );

  async function cancel() {
    if (state === "end") return false;
    state = "end";
    fetching.abort();
    wk?.terminate();
    abort?.(aborted());
    await settled;
    if (!made.size) return false; // 폴더를 만들기 전이다
    // Worker를 끊으면 Worker의 뒷정리(실패하면 만든 폴더 지우기)가 돌지 않는다 → 여기서 지운다. 쓰던 파일의 잠금이 풀릴 때까지 몇 번 다시 해 본다.
    for (const name of made)
      for (let i = 0; i < 5; i++) {
        try {
          await dir.removeEntry(name, { recursive: true });
          break;
        } catch (e) {
          if (e.name === "NotFoundError") break;
          await new Promise((r) => setTimeout(r, 300));
        }
      }
    return true;
  }
  return { folders, done, cancel };
}

export { clearOfficialTurboLora, convertFolderName, nameTaken, OFFICIAL_LORA, snaprefConvertible, startConvert, TURBO_LORA };

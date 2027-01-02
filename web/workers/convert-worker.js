// 체크포인트 변환 Worker: safetensors → 지정한 폴더(FileSystemDirectoryHandle)에 변형별 하위 폴더로 페이지용 DiT 그래프·샤드·manifest.
// 폴더는 사용자가 고른 실제 폴더(showDirectoryPicker) 또는 OPFS(다운로드용 임시) — 둘 다 createWritable로 같은 경로를 탄다.
// 계산은 convert-compute.js 풀에 텐서 단위로 나누고, 이 Worker는 파일을 다루는 쪽(io)만 맡는다 — 무엇을 어떤 순서로 쓰는지는
// convert-core.js convertMap이 정한다(Node 도구 tools/convert-folder.mjs와 같은 함수).
// 메시지: {type:"start", dir, folder, ckpt, lora, strength, variants, mapUrl, webnnMapUrls(선택 — WebNN용 파일도 만든다: fp16·int8 ConvRot 매핑표),
//         snapref(선택 — 참조 이미지용 그래프도 만든다), templateDir}
//   ckpt/lora: File 또는 {url, size, name} (convert-core sourceReader), folder: 하위 폴더 이름 앞부분
//   → {type:"making", name}(폴더를 만들기 직전 — 취소할 때 이것만 지운다) · {type:"progress", frac, stage} … {type:"done", meta, folders, skipped} | {type:"error", message}
import { $t, workerUrl } from "../js/i18n.js";
import { convertMap, missingTemplates, sourceReader } from "../js/convert-core.js";
import { nameTaken } from "../js/convert-run.js";

const post = (m) => self.postMessage(m);

async function sha1Hex(bytes) {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-1", bytes));
  return [...d].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// 템플릿 폴더의 파일. 없으면(404) null — 없어도 되는 파일인지는 convertMap이 가린다
async function fetchTemplate(url) {
  const r = await fetch(url);
  if (r.status === 404 || r.status === 410) return null;
  if (!r.ok) throw new Error(`${url} → HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

function makePool(n, init) {
  const workers = Array.from({ length: n }, () => {
    const w = new Worker(workerUrl("convert-compute.js"), { type: "module" });
    w.postMessage({ type: "init", ...init });
    return w;
  });
  const idle = [...workers],
    waiting = [],
    pending = new Map();
  let seq = 0;
  for (const w of workers)
    w.onmessage = ({ data }) => {
      const p = pending.get(data.id);
      pending.delete(data.id);
      idle.push(w);
      if (waiting.length) waiting.shift()();
      data.error ? p.reject(new Error(data.error)) : p.resolve(data.r);
    };
  return {
    async run(job) {
      while (!idle.length) await new Promise((r) => waiting.push(r));
      const w = idle.pop(),
        id = seq++;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        w.postMessage({ id, job });
      });
    },
    close: () => workers.forEach((w) => w.terminate()),
  };
}

// 위치 지정 쓰기. 같은 스트림에 write를 겹쳐 부르면 잠금 오류라 파일마다 순서대로 잇는다.
// createWritable은 임시 파일에 쓰고 close 때 바꿔치기한다(명세) → 중간에 실패하면 abort로 버린다.
async function openOut(dir, name, size) {
  const w = await (await dir.getFileHandle(name, { create: true })).createWritable();
  await w.truncate(size); // 정렬 패딩 = 0
  let tail = Promise.resolve();
  return {
    write: (off, bytes) => (tail = tail.then(() => w.write({ type: "write", position: off, data: bytes }))),
    close: async () => (await tail, await w.close()),
    abort: () => w.abort().catch(() => {}),
  };
}

async function writeFile(dir, name, bytes) {
  const w = await (await dir.getFileHandle(name, { create: true })).createWritable();
  await w.write(bytes);
  await w.close();
}

// 매핑표 하나만큼 변환한다 (절차는 convert-core.js convertMap — 여기서는 Worker 풀과 폴더 쓰기를 붙인다).
async function runMap(map, { subs, ckpt, lora, strength, variants, templateDir, snapref, progress }) {
  const n = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
  const pool = makePool(n, { ckpt, lora, variants, strength, block: map.block });
  progress(0, $t("convertWorker.fetchingGraphs"));
  let last = 0;
  try {
    return await convertMap({
      map,
      variants,
      read: sourceReader(ckpt),
      lora: lora ? { read: sourceReader(lora), strength } : null,
      snapref,
      io: {
        template: (name) => fetchTemplate(templateDir + name),
        sha1: sha1Hex,
        open: (v, name, size) => openOut(subs[v], name, size),
        writeFile: (v, name, bytes) => writeFile(subs[v], name, bytes),
      },
      compute: (job) => pool.run(job),
      concurrency: n,
      onProgress: (f) => {
        const now = performance.now();
        if (now - last > 250 || f === 1) {
          last = now;
          progress(f, f === 1 ? $t("convertWorker.finishingFiles") : $t("convertWorker.converting", { n }));
        }
      },
    });
  } finally {
    pool.close();
  }
}

async function start(msg) {
  const t0 = performance.now();
  const { dir, folder, ckpt, lora, strength, variants, mapUrl, webnnMapUrls = [], snapref = false, templateDir } = msg;
  post({ type: "progress", frac: 0, stage: $t("convertWorker.fetchingMaps") });
  // 매핑표: 운영(WebGPU) 그래프용은 항상, WebNN 그래프용(fp16·int8 ConvRot)은 요청한 것만 (같은 폴더에 파일이 더해진다)
  const maps = [await (await fetch(mapUrl)).json()];
  for (const u of webnnMapUrls) maps.push(await (await fetch(u)).json());
  // 꼭 있어야 하는 템플릿이 서버에 다 있는지 먼저 본다(폴더를 만들기 전에 — 뒤쪽 매핑표에서 멈추면 앞쪽 변환이 버려진다)
  const exists = async (name) => (await fetch(templateDir + name, { method: "HEAD" })).ok;
  for (const map of maps) {
    const miss = await missingTemplates({ map, variants, io: { exists }, snapref });
    if (miss.length) throw new Error($t("convertWorker.templatesMissing", { v: miss.slice(0, 3).join(", "), x: miss.length > 3 ? $t("convertWorker.templatesMore", { v: miss.length - 3 }) : "" }));
  }

  // 변형마다 하위 폴더 하나 = 생성 페이지 '사용자 설정'에서 한 번에 고를 파일 묶음. 이미 있으면 덮어쓰지 않는다.
  const folders = Object.fromEntries(variants.map((v) => [v, `${folder}_${v}`]));
  for (const name of Object.values(folders)) if (await nameTaken(dir, name)) throw new Error($t("convertWorker.folderExists", { name }));
  const subs = {};

  try {
    for (const v of variants) {
      post({ type: "making", name: folders[v] });
      subs[v] = await dir.getDirectoryHandle(folders[v], { create: true });
    }
    let res = null;
    const skipped = [];
    for (let k = 0; k < maps.length; k++) {
      const kind = k === 0 ? $t("convertWorker.kindBase") : maps[k].format.endsWith("-int8") ? "WebNN int8" : "WebNN fp16";
      const label = maps.length > 1 ? `[${k + 1}/${maps.length} ${kind}] ` : "";
      const r = await runMap(maps[k], {
        subs, ckpt, lora, strength, variants, templateDir, snapref,
        progress: (f, stage) => post({ type: "progress", frac: (k + f) / maps.length, stage: label + stage }),
      });
      res ??= r;
      skipped.push(...r.skipped);
    }
    const enc = new TextEncoder();
    const meta = {
      format: maps[0].format,
      mapVersion: maps[0].version,
      webnn: maps.length > 1 ? maps.slice(1).map((m) => ({ format: m.format, mapVersion: m.version })) : null,
      snapref: snapref ? { skipped } : null, // 참조 이미지용 그래프를 만들었는가 (skipped = 템플릿이 없어 빠진 파일)
      source: { name: ckpt.name, size: ckpt.size, lastModified: ckpt.lastModified ?? null, url: ckpt.url ?? null },
      lora: lora ? { name: lora.name, size: lora.size, strength, modules: res.loraModules } : null,
      created: new Date().toISOString(),
      seconds: +((performance.now() - t0) / 1000).toFixed(1),
    };
    for (const v of variants) await writeFile(subs[v], "convert-meta.json", enc.encode(JSON.stringify({ ...meta, variant: v }, null, 1)));
    post({ type: "done", meta, folders, skipped });
  } catch (e) {
    for (const v of Object.keys(subs))
      await dir.removeEntry(folders[v], { recursive: true }).catch(() => {}); // 이 변환이 만든 폴더만 — 반쯤 쓴 결과는 남기지 않는다
    throw e;
  }
}

self.onmessage = ({ data }) => {
  if (data.type === "start") start(data).catch((e) => post({ type: "error", message: e.message }));
};

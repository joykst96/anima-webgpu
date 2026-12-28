// 압축본(<파일>.pack.bin, export/pack_weights.py)을 받으면서 풀어 원본 바이트를 돌려준다. 형식 설명은 pack_weights.py 머리말.
// 풀기와 바이트 되돌리기로 메인 스레드가 끊기지 않게 워커에서 한다. 파일 하나에 워커 하나.
//   받는 메시지: { url, expected }  expected = 원본 크기(모르면 -1)
//   보내는 메시지: { bytes, total } 받은 압축 바이트 · { buf } 결과(ArrayBuffer) · { error }
import { $t } from "../js/i18n.js";

const HEAD = 24;

function unshuffle(block, len, stride, out, off) {
  const n = Math.floor(len / stride);
  if (stride === 2) {
    const o = new Uint16Array(out.buffer, off, n);
    for (let i = 0; i < n; i++) o[i] = block[i] | (block[n + i] << 8);
  } else {
    const o = new Uint32Array(out.buffer, off, n);
    for (let i = 0; i < n; i++) o[i] = block[i] | (block[n + i] << 8) | (block[2 * n + i] << 16) | (block[3 * n + i] << 24);
  }
  out.set(block.subarray(n * stride, len), off + n * stride);
}

async function unpack(url, expected) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const total = +res.headers.get("Content-Length") || 0;
  const count = new TransformStream({
    transform(chunk, c) {
      postMessage({ bytes: chunk.length, total });
      c.enqueue(chunk);
    },
  });
  // 끝의 CRC32·길이가 어긋나거나 중간에 끊기면 DecompressionStream이 오류를 낸다
  const reader = res.body.pipeThrough(count).pipeThrough(new DecompressionStream("gzip")).getReader();

  const head = new Uint8Array(HEAD);
  let headGot = 0,
    stride = 0,
    block = null,
    fill = 0,
    out = null,
    off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    let p = 0;
    if (headGot < HEAD) {
      p = Math.min(HEAD - headGot, value.length);
      head.set(value.subarray(0, p), headGot);
      headGot += p;
      if (headGot < HEAD) continue;
      const v = new DataView(head.buffer);
      if (v.getUint32(0, true) !== 0x314b5041) throw new Error($t("unpackWorker.notPacked")); // "APK1"
      stride = v.getUint32(4, true);
      const size = v.getFloat64(16, true);
      if (stride !== 2 && stride !== 4) throw new Error($t("unpackWorker.unknownStride", { stride }));
      if (expected > 0 && size !== expected) throw new Error($t("unpackWorker.sizeMismatch", { size, expected }));
      block = new Uint8Array(v.getUint32(8, true));
      out = new Uint8Array(size);
    }
    while (p < value.length) {
      const want = Math.min(block.length, out.length - off); // 마지막 블록은 짧다
      if (!want) throw new Error($t("unpackWorker.tooLong"));
      const n = Math.min(want - fill, value.length - p);
      block.set(value.subarray(p, p + n), fill);
      fill += n;
      p += n;
      if (fill === want) {
        unshuffle(block, want, stride, out, off);
        off += want;
        fill = 0;
      }
    }
  }
  if (!out || off !== out.length) throw new Error($t("unpackWorker.tooShort"));
  return out.buffer;
}

onmessage = async ({ data }) => {
  try {
    const buf = await unpack(data.url, data.expected);
    postMessage({ buf }, [buf]);
  } catch (e) {
    postMessage({ error: e.message });
  }
};

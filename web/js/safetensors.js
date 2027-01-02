// safetensors 읽기 · fp16 ↔ fp32 · LoRA 키 대응 — 생성 페이지(ort.js · workers/lora-worker.js)와 변환기(convert-core.js → 변환 페이지 · Node 도구)가 같이 쓴다.
// DOM · ORT에 기대지 않는다(Worker와 Node에서 그대로 import). 같은 일을 하는 함수를 두 벌 두지 않는다 — 고칠 곳은 여기 하나다.

import { $t } from "./i18n.js";

const f32b = new Float32Array(1);
const u32b = new Uint32Array(f32b.buffer);

// ───────── fp16 ↔ fp32 ─────────
// fp32 값 → fp16 비트 (최근접 짝수 반올림, 서브노멀 포함) — numpy astype(float16) · CUDA __float2half_rn · Float16Array와 같은 값
export function f16bits(x) {
  f32b[0] = x;
  const b = u32b[0];
  const sign = (b >>> 16) & 0x8000;
  let e = (b >>> 23) & 0xff;
  let m = b & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  e = e - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m |= 0x800000;
    const shift = 14 - e;
    let h = m >>> shift;
    const rem = m & ((1 << shift) - 1),
      mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && h & 1)) h++;
    return sign | h;
  }
  let h = (e << 10) | (m >>> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && h & 1)) h++; // 올림이 지수로 넘어가도 비트 배치상 맞다
  return sign | h;
}

// fp16 비트 → fp32 비트 (정확 — fp16 값은 전부 fp32로 옮겨진다)
function f16toF32bits(h) {
  const s = (h & 0x8000) << 16,
    e = (h >>> 10) & 0x1f,
    m = h & 0x3ff;
  if (e === 0) {
    if (m === 0) return s;
    let mm = m,
      ee = -1;
    do {
      mm <<= 1;
      ee++;
    } while (!(mm & 0x400));
    return s | ((127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13); // 서브노멀
  }
  if (e === 31) return s | 0x7f800000 | (m << 13);
  return s | ((e - 15 + 127) << 23) | (m << 13);
}

// fp16 비트 → 값
export function f16toF32(h) {
  u32b[0] = f16toF32bits(h);
  return f32b[0];
}

// Uint16Array(fp16 비트) → Float32Array. 결과 배열의 32비트 뷰에 비트를 직접 쓴다(원소마다 임시 배열을 만들면 큰 LoRA에서 수십 초가 걸린다).
export function f16ArrayToF32(u16) {
  const out = new Float32Array(u16.length),
    bits = new Uint32Array(out.buffer);
  for (let i = 0; i < u16.length; i++) bits[i] = f16toF32bits(u16[i]);
  return out;
}

// Float32Array → Uint16Array(fp16 비트) — Float16Array가 없는 브라우저용. 값은 new Float16Array(f32)와 같다
export function f32ArrayToF16(f32) {
  const out = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) out[i] = f16bits(f32[i]);
  return out;
}

// ───────── safetensors: [u64 헤더 길이][JSON 헤더][텐서 데이터] ─────────
const HEADER_MAX = 100 * 2 ** 20;
const truncated = (size, need) => new Error($t("safetensors.truncated", { size, need }));
// 헤더(JSON) → Map(이름 → { dtype, shape, off(파일 안 위치), len })
// size = 파일 크기. 마지막 텐서가 그 뒤까지 가면 덜 받은 파일이다 — 그대로 읽으면 모자란 값이 오류 없이 0이 된다
function tensorIndex(hdr, base, size) {
  const tensors = new Map();
  let end = base;
  for (const [k, v] of Object.entries(hdr)) {
    if (k === "__metadata__") continue;
    tensors.set(k, { dtype: v.dtype, shape: v.shape, off: base + v.data_offsets[0], len: v.data_offsets[1] - v.data_offsets[0] });
    end = Math.max(end, base + v.data_offsets[1]);
  }
  if (end > size) throw truncated(size, end);
  return tensors;
}

// read(offset, length) → Promise<Uint8Array> 로 헤더만 읽는다(수 GB 체크포인트를 통째로 읽지 않는다). read.size = 파일 크기
export async function readSafetensorsHeader(read) {
  const { size } = read;
  if (!(size >= 0)) throw new Error("readSafetensorsHeader: read.size"); // 부르는 코드의 실수 — 크기를 모르면 잘린 파일을 가려낼 수 없다
  if (size < 8) throw new Error($t("safetensors.badHeader"));
  const head = await read(0, 8);
  const n = Number(new DataView(head.buffer, head.byteOffset, 8).getBigUint64(0, true));
  if (n <= 0 || n > HEADER_MAX) throw new Error($t("safetensors.badHeader"));
  if (8 + n > size) throw truncated(size, 8 + n);
  return tensorIndex(JSON.parse(new TextDecoder().decode(await read(8, n))), 8 + n, size);
}

// 통째로 읽은 파일(ArrayBuffer) → { tensors, buffer }
export function parseSafetensors(arrayBuffer) {
  const size = arrayBuffer.byteLength;
  if (size < 8) throw new Error($t("safetensors.badHeader"));
  const n = Number(new DataView(arrayBuffer).getBigUint64(0, true));
  if (n <= 0 || n > HEADER_MAX) throw new Error($t("safetensors.badHeader"));
  if (8 + n > size) throw truncated(size, 8 + n);
  return { tensors: tensorIndex(JSON.parse(new TextDecoder().decode(new Uint8Array(arrayBuffer, 8, n))), 8 + n, size), buffer: arrayBuffer };
}

// 텐서 하나의 바이트 → fp32 값 (F32 그대로 · BF16은 상위 16비트라 정확 · F16도 정확). 항상 새 배열을 돌려준다.
export function tensorF32(bytes, dtype) {
  // safetensors 오프셋은 정렬 보장이 없다 → 정렬된 복사본으로
  const buf = bytes.byteOffset % 4 ? bytes.slice() : bytes;
  if (dtype === "F32") return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4).slice();
  const u16 = new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  if (dtype === "BF16") {
    const out = new Float32Array(u16.length),
      o32 = new Uint32Array(out.buffer);
    for (let i = 0; i < u16.length; i++) o32[i] = u16[i] << 16;
    return out;
  }
  if (dtype === "F16") return f16ArrayToF32(u16);
  throw new Error($t("safetensors.unsupportedDtype", { dtype }));
}

// ───────── LoRA 키 ─────────
// kohya('lora_unet_blocks_0_…lora_down.weight') · diffusers/peft('diffusion_model.blocks.0.….lora_A.weight') 등
// → { mod: 'blocks_0_self_attn_q_proj', role: 'down' | 'up' | 'alpha' } | { skip: 'te' | 'unknown' }
export const LORA_SUFFIXES = [
  [".lora_down.weight", "down"], [".lora_up.weight", "up"], [".lora_A.weight", "down"], [".lora_B.weight", "up"],
  [".lora_down", "down"], [".lora_up", "up"], [".lora_A", "down"], [".lora_B", "up"], [".alpha", "alpha"],
];
export const LORA_PREFIXES = ["lora_unet_", "diffusion_model.", "model.diffusion_model.", "transformer.", "lora_transformer_", "base_model.model.", "unet."];

export function classifyLoraKey(k) {
  if (k.startsWith("lora_te")) return { skip: "te" };
  let role = null,
    base = k;
  for (const [suf, r] of LORA_SUFFIXES)
    if (k.endsWith(suf)) {
      base = k.slice(0, -suf.length);
      role = r;
      break;
    }
  if (!role) return { skip: "unknown" }; // lokr_* 등
  for (const p of LORA_PREFIXES)
    if (base.startsWith(p)) {
      base = base.slice(p.length);
      break;
    }
  return { mod: base.replace(/\./g, "_"), role };
}

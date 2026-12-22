"""가중치 파일을 다운로드용 압축본(<파일>.pack.bin)으로 만든다 — fp16/fp32 가중치용. int8은 줄지 않는다.

  uv run --no-project --with numpy python export/pack_weights.py <파일> [<파일> ...] [--force]

값의 바이트를 자리별로 모은 뒤(상위 바이트끼리는 값이 몰려 있어 잘 줄어든다) gzip으로 묶는다. 푸는 쪽은 web/workers/unpack-worker.js.
내용(gzip을 푼 것): 머리 24바이트 [b"APK1", u32 자리 수(2|4), u32 블록 크기, u32 0, f64 원본 크기] + 블록마다 자리별로 모은 바이트.
마지막 블록에서 자리 수로 나누어떨어지지 않는 끝 바이트는 그대로 둔다. gzip은 멤버 하나 — DecompressionStream은 여러 멤버를 받지 않는다.
서버에 올려 둔 바로 그 파일로 만든다(크기가 같은 다른 빌드는 페이지가 가려내지 못한다). 원본은 서버에 그대로 둔다: 페이지가 캐시 검증에 원본의 크기를 쓰고, 압축본을 못 쓰면 원본을 받는다.
"""
import argparse
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BLOCK = 1 << 20
JOB = 8 * BLOCK  # 이 크기씩 나눠 동시에 압축한다(zlib은 GIL을 놓는다)
SUFFIX = ".pack.bin"


def shuffle(block, stride):
    n = len(block) // stride * stride
    a = np.frombuffer(block, np.uint8)
    return a[:n].reshape(-1, stride).T.tobytes() + a[n:].tobytes()


def unshuffle(block, stride):
    n = len(block) // stride * stride
    a = np.frombuffer(block, np.uint8)
    return a[:n].reshape(stride, -1).T.tobytes() + a[n:].tobytes()


def deflate(data, last):
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return c.compress(data) + c.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)


def pick_stride(path, size):
    """표본 16MB로 2·4 가운데 더 줄어드는 쪽."""
    with open(path, "rb") as f:
        parts = []
        for i in range(16):
            f.seek(max(0, size - BLOCK) * i // 15 // 4096 * 4096)
            parts.append(f.read(BLOCK))
    return min((2, 4), key=lambda s: sum(len(zlib.compress(shuffle(p, s), 1)) for p in parts))


def pack(path, pool):
    size = os.path.getsize(path)
    stride = pick_stride(path, size)
    head = struct.pack("<4sIIId", b"APK1", stride, BLOCK, 0, float(size))

    def job(off):
        with open(path, "rb") as f:
            f.seek(off)
            raw = f.read(JOB)
        data = b"".join(shuffle(raw[i : i + BLOCK], stride) for i in range(0, len(raw), BLOCK))
        if off == 0:
            data = head + data
        return data, deflate(data, off + JOB >= size)

    out, tmp = path + SUFFIX, path + SUFFIX + ".tmp"
    crc = total = 0
    with open(tmp, "wb") as f:
        f.write(b"\x1f\x8b\x08\0\0\0\0\0\0\xff")
        for data, z in pool.map(job, range(0, size, JOB)):
            crc = zlib.crc32(data, crc)
            total += len(data)
            f.write(z)
        f.write(struct.pack("<II", crc, total & 0xFFFFFFFF))
    verify(path, tmp)
    os.replace(tmp, out)
    return stride, size, os.path.getsize(out)


def verify(path, packed):
    """압축본을 처음부터 풀어 원본과 바이트 단위로 대조한다."""
    d = zlib.decompressobj(31)
    with open(packed, "rb") as z, open(path, "rb") as f:
        buf = bytearray()
        stride = None
        while True:
            c = z.read(1 << 22)
            buf += d.decompress(c) if c else d.flush()
            if stride is None and len(buf) >= 24:
                stride = struct.unpack_from("<I", buf, 4)[0]
                del buf[:24]
            while len(buf) >= BLOCK or (not c and buf):
                b = bytes(buf[:BLOCK])
                del buf[: len(b)]
                if unshuffle(b, stride) != f.read(len(b)):
                    raise SystemExit(f"검증 실패: {path}")
            if not c:
                break
        if f.read(1) or not d.eof or d.unused_data:
            raise SystemExit(f"검증 실패(길이): {path}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--force", action="store_true", help="이미 있는 압축본을 다시 만든다")
    a = ap.parse_args()

    todo = [p for p in a.files if a.force or not os.path.exists(p + SUFFIX)]
    for p in a.files:
        if p not in todo:
            print(f"{os.path.basename(p)}: 이미 있음")
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 4)) as pool, ThreadPoolExecutor(4) as files:
        t = time.time()

        def one(p):
            stride, raw, packed = pack(p, pool)
            print(f"{os.path.basename(p)}: {raw / 1e6:.0f} → {packed / 1e6:.0f}MB ({packed / raw:.1%}, 자리 {stride}) 검증 OK", flush=True)
            return raw, packed

        r = list(files.map(one, todo))
        if r:
            raw, packed = map(sum, zip(*r))
            print(f"합계 {raw / 1e6:.0f} → {packed / 1e6:.0f}MB ({packed / raw:.1%}), {time.time() - t:.0f}초")


if __name__ == "__main__":
    main()

"""
MHR 몸 메시(Meta, Apache-2.0) → 페이지의 3D 포즈 편집기·렌더러(web/js/pose3d.js)가 읽는 자산. 체형 네 가지(female · mhr · male · child)를 한 벌로 담는다.

  mhr_bodies.json  뼈 이름·부모·결합 자세, 체형마다의 뼈 위치, 비틀림 뼈 규칙, 얼굴 기준점, bin 안의 위치
  mhr_bodies.bin   faces u16 · 스킨 뼈 번호 u8 · 스킨 가중치 f32 · 체형마다의 꼭짓점 f32
  mhr.LICENSE.txt · mhr.NOTICE.txt

체형을 만드는 계산(신체 계수 · 뼈 길이)은 comfyui-kludge의 pose3d.get_body를 그대로 쓴다(MIT, 같은 사람의 코드).
실행: python export_rigs.py --kludge <comfyui-kludge> --mhr <models/mhr> --out out/lllite
"""
import argparse
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np


def load_kludge(root, mhr):
    pkg = types.ModuleType("kludge")
    pkg.__path__ = [str(root)]
    sys.modules["kludge"] = pkg
    from kludge import pose3d

    pose3d.ASSET_CANDIDATES[:] = [Path(mhr) / pose3d.ASSET_FILE]
    from kludge import pose3d_editor, pose_editor

    return pose3d, pose3d_editor, pose_editor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kludge", required=True)
    p.add_argument("--mhr", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pose3d, editor, _ = load_kludge(a.kludge, a.mhr)
    base = pose3d.get_rig()
    assert len(base.verts) < 65536 and len(base.names) < 256
    parts, layout, at = [], {}, 0

    def put(name, arr):
        nonlocal at
        b = np.ascontiguousarray(arr).tobytes()
        b += b"\0" * (-len(b) % 4)
        layout[name] = at
        parts.append(b)
        at += len(b)

    put("faces", base.faces.astype("<u2"))
    put("skinIdx", base.skin_idx.astype("u1"))
    put("skinW", base.skin_w.astype("<f4"))
    bodies = {}
    for name in pose3d.BODY_TYPES:
        rig = pose3d.get_body(name)
        assert (rig.faces == base.faces).all() and (rig.skin_idx == base.skin_idx).all()
        put("verts_" + name, rig.verts.astype("<f4"))
        bodies[name] = {"localT": rig.local_t.ravel().tolist()}
    meta = {
        "version": 1, "vertices": len(base.verts), "faces": len(base.faces), "influences": base.skin_idx.shape[1], "bytes": at, "layout": layout,
        "names": list(base.names), "parents": [int(v) for v in base.parents], "localR": base.local_r.reshape(-1, 9).tolist(), "localS": base.local_s.tolist(),
        "proceduralRotations": editor.procedural_rotations(base), "bodies": bodies,
        "landmarks": {k: {"v": vi.tolist(), "w": vw.tolist()} for k, (vi, vw) in base.landmarks.items()},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mhr_bodies.bin").write_bytes(b"".join(parts))
    (out / "mhr_bodies.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    for n in ("LICENSE", "NOTICE"):
        shutil.copyfile(Path(a.mhr) / f"{n}.txt", out / f"mhr.{n}.txt")
    print(f"뼈 {len(base.names)} · 꼭짓점 {len(base.verts)} · 면 {len(base.faces)} · bin {at / 2**20:.2f}MB · json {(out / 'mhr_bodies.json').stat().st_size / 1024:.0f}KB · 기준점 {list(base.landmarks)}")


if __name__ == "__main__":
    main()

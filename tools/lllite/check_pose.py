"""web/js/pose3d.js ↔ comfyui-kludge pose3d.py 대조: OpenPose 그리기 · 읽기, 3D 자세 추정, 렌더링.

실행: python tools/lllite/check_pose.py --kludge <comfyui-kludge> --mhr <models/mhr> --assets out-local/lllite --work <작업 폴더>
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "export" / "lllite"))
from export_rigs import load_kludge  # noqa: E402

p = argparse.ArgumentParser()
for k in ("kludge", "mhr", "assets", "work"):
    p.add_argument("--" + k, required=True)
a = p.parse_args()
pose3d, editor, pose2d = load_kludge(a.kludge, a.mhr)
work = Path(a.work)
work.mkdir(parents=True, exist_ok=True)


def person(rng, W, H, body, cx, top, size, sway, drop=()):
    """기본 서 있는 사람의 팔다리를 무작위로 돌리고 줄인다(줄인 만큼 깊이가 생긴다)."""
    k = np.array([[cx + x * size, top + y * size] for x, y in pose2d.BODIES[body]])
    for (r, m, e) in ((2, 3, 4), (5, 6, 7), (8, 9, 10), (11, 12, 13)):
        arm = r < 8
        for piv, moved in ((r, [m, e]), (m, [e])):
            t = rng.uniform(-1, 1) * sway * (1.6 if arm else 0.7)
            s = rng.uniform(0.55, 1.0)
            R = s * np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            for j in moved:
                k[j] = k[piv] + (k[j] - k[piv]) @ R.T
    k[0] += rng.uniform(-0.012, 0.012, 2) * size  # 머리 돌림
    return [None if i in drop else [float(x), float(y)] for i, (x, y) in enumerate(k)]


rng = np.random.default_rng(5)
cases = []
for i, (W, H, body, n, drop) in enumerate([(832, 1216, "female", 1, ()), (832, 1216, "female", 2, ()), (416, 608, "male", 1, ()), (416, 608, "child", 1, ()),
                                           (416, 608, "mhr", 1, ()), (608, 416, "female", 1, (8, 9, 10, 11, 12, 13)), (608, 416, "female", 3, (16,)), (416, 608, "female", 1, (4, 14, 15))]):
    kps = [person(rng, W, H, body if body in pose2d.BODIES else "female", W * (j + 1) / (n + 1), H * 0.08, H * 0.84 * (0.8 if n == 3 else 1), 0.9, drop) for j in range(n)]
    img = pose2d.draw_pose([np.array([[np.nan] * 2 if q is None else q for q in kp]) for kp in kps], W, H)
    cases.append({"name": f"p{i}", "W": W, "H": H, "body": body, "kps": kps})
    (work / f"p{i}.op.rgb").write_bytes(img.tobytes())
(work / "cases.json").write_text(json.dumps(cases))
node = subprocess.Popen(["node", str(HERE / "check-pose.mjs"), a.assets, str(work)])
refs = []
for c in cases:
    img = np.frombuffer((work / f"{c['name']}.op.rgb").read_bytes(), np.uint8).reshape(c["H"], c["W"], 3)
    out, _, _, state = pose3d.openpose_to_body(img, body=c["body"], return_state=True)
    refs.append((pose3d.decode_openpose(img)[0], np.round(out.numpy() * 255), state))
assert node.wait() == 0
bad = 0
for c, (kp, img, st) in zip(cases, refs):
    j = json.loads((work / f"{c['name']}.js.json").read_text())
    js = np.frombuffer((work / f"{c['name']}.js.rgb").read_bytes(), np.uint8).reshape(c["H"], c["W"], 3).astype(float)
    J = np.array([[[np.nan] * 2 if q is None else q for q in q18] for q18 in j["people"]])
    dkp = np.nanmax(np.abs(J - np.array(kp))) if J.shape == np.array(kp).shape and (np.isnan(J) == np.isnan(np.array(kp))).all() else math.inf
    dang = 0.0
    for a_, b_ in zip(st["people"], j["state"]["people"]):
        for name in set(a_["rotations"]) | set(b_["rotations"]):
            q, r = (np.array(s["rotations"].get(name, [0, 0, 0, 1.0])) for s in (a_, b_))
            dang = max(dang, math.degrees(2 * math.acos(min(1.0, abs(q @ r)))))
    diff = np.abs(js - img).max(2)
    ok = j["op"] and dkp < 1e-6 and dang < 0.01 and (diff > 2).mean() < 1e-4
    bad += not ok
    print(f"{c['name']} {c['W']}x{c['H']} {c['body']:6} {len(kp)}명 | 그리기 같음 {j['op']} · 관절 차 {dkp:.1e}px · 회전 차 {dang:.1e}° · 다른 화소 {100 * (diff > 2).mean():.4f}% (최대 {diff.max():.0f}) · 몸 {100 * (img.max(2) > 0).mean():.0f}% | JS ms {j['ms']} | {'통과' if ok else '실패'}")
    Image.fromarray(np.concatenate([np.frombuffer((work / f"{c['name']}.op.rgb").read_bytes(), np.uint8).reshape(c["H"], c["W"], 3), img.astype(np.uint8), js.astype(np.uint8)], 1)).save(work / f"{c['name']}.png")
sys.exit(bool(bad))

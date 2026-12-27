"""
Depth Anything V2 Small(Apache-2.0) → 페이지의 깊이 전처리기.

  depth_anything_v2_small.onnx     입력 image [1, 3, H, W](ImageNet 정규화, H·W는 14의 배수), pos [1, 1 + H/14·W/14, 384] → depth [1, H, W](클수록 가깝다)
                                   가중치는 fp16으로 담고 Cast로 편다(계산은 fp32).
  depth_anything_v2_small.pos.bin  위치 임베딩 원본 fp16 [1 + 37·37, 384]. 크기에 맞춘 보간은 페이지(web/js/control-map.js)가 한다 —
                                   DINOv2의 보간은 배율에 0.1칸을 더하는 특수한 식이라 ONNX Resize로 적으면 실행 환경마다 값이 갈린다.
실행: python export_depth.py --aux <comfyui_controlnet_aux 폴더> --ckpt depth_anything_v2_vits.pth --out out/lllite [--image 그림 --ref 기준_깊이.png]
(aux 폴더의 모델 정의 depth_anything_v2/{dpt,dinov2}.py를 읽어 쓴다. 코드를 옮겨 오지는 않는다.)
"""
import argparse
import os
import sys
import types

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto as TP, helper as H, numpy_helper as NH

p = argparse.ArgumentParser()
p.add_argument("--aux", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--image")
p.add_argument("--ref")
a = p.parse_args()
# 패키지의 __init__(cv2 · einops · 내려받기 도구)을 거치지 않고 모델 정의만 읽는다
base = os.path.join(a.aux, "src", "custom_controlnet_aux")
for name, sub in (("custom_controlnet_aux", ""), ("custom_controlnet_aux.depth_anything_v2", "depth_anything_v2")):
    pkg = types.ModuleType(name)
    pkg.__path__ = [os.path.join(base, sub)]
    sys.modules[name] = pkg
sys.modules.setdefault("cv2", types.SimpleNamespace(INTER_AREA=3))  # 전처리에만 쓴다
from custom_controlnet_aux.depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
model.eval()
vit = model.pretrained
original_pos = vit.interpolate_pos_encoding
for m in model.modules():  # xformers를 쓰는 주의집중이면 일반 식으로 (내보낼 수 없다)
    if type(m).__name__ == "MemEffAttention":
        m.__class__ = type(m).__mro__[1]


# 마지막 확대의 크기는 int(…)로 적혀 있어 트레이스에 상수로 굳는다 — 입력 크기에서 읽게 바꾼다
import custom_controlnet_aux.depth_anything_v2.dpt as dpt  # noqa: E402

image_size = [None]
plain = dpt.F.interpolate
dpt.F = types.SimpleNamespace(interpolate=lambda x, size, **k: plain(x, image_size[0], **k))


class Wrap(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, image, pos):
        image_size[0] = image.shape[-2:]
        vit.interpolate_pos_encoding = lambda x, w, h: pos
        ph, pw = image.shape[-2] // 14, image.shape[-1] // 14
        feats = vit.get_intermediate_layers(image, model.intermediate_layer_idx["vits"], return_class_token=True)
        return model.depth_head(feats, ph, pw).squeeze(1)


def pos_for(h, w):
    n = (h // 14) * (w // 14)
    return original_pos(torch.zeros(1, n + 1, 384), h, w).detach()  # DINOv2는 (w, h) 이름으로 (행, 열)을 받는다


w = Wrap()
x = torch.randn(1, 3, 14 * 26, 14 * 20)
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, "depth_anything_v2_small.onnx")
with torch.no_grad():
    torch.onnx.export(w, (x, pos_for(*x.shape[2:])), path, input_names=["image", "pos"], output_names=["depth"], opset_version=18, dynamo=False,
                      dynamic_axes={"image": {2: "h", 3: "w"}, "pos": {1: "n"}, "depth": {1: "h", 2: "w"}})
g = onnx.load(path)
keep, casts = [], []
for t in g.graph.initializer:
    if t.data_type == TP.FLOAT and int(np.prod(t.dims)) > 1000:
        keep.append(NH.from_array(NH.to_array(t).astype(np.float16), t.name + "_h"))
        casts.append(H.make_node("Cast", [t.name + "_h"], [t.name], to=TP.FLOAT))
    else:
        keep.append(t)
nodes = list(g.graph.node)
del g.graph.initializer[:], g.graph.node[:]
g.graph.initializer.extend(keep)
g.graph.node.extend(casts + nodes)
onnx.save(g, path)
vit.pos_embed.detach().numpy()[0].astype(np.float16).tofile(os.path.join(a.out, "depth_anything_v2_small.pos.bin"))
print(f"{os.path.getsize(path) / 2**20:.1f}MB, 연산:", sorted({n.op_type for n in g.graph.node}))
s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
for hh, ww in ((364, 280), (518, 756), (756, 518)):
    x = torch.nn.functional.interpolate(torch.randn(1, 3, 9, 9), size=(hh, ww), mode="bicubic")
    vit.interpolate_pos_encoding, image_size[0] = original_pos, (hh, ww)
    with torch.no_grad():
        r = model(x, 1.0).numpy()
    o = s.run(None, {"image": x.numpy(), "pos": pos_for(hh, ww).numpy()})[0]
    print(hh, ww, f"상대 오차 {100 * np.sqrt(((o - r.reshape(o.shape)) ** 2).sum() / (r ** 2).sum()):.4f}%")

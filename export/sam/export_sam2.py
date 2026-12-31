"""
SAM 2.1 (Apache-2.0, https://huggingface.co/facebook/sam2.1-hiera-base-plus) → 인페인트 편집 화면의 물건 선택.

  sam2.enc.onnx   입력 image [1, 3, 1024, 1024](ImageNet 정규화) → embed [1, 256, 64, 64], high1 [1, 64, 128, 128], high0 [1, 32, 256, 256]. 그림마다 한 번. 계산도 fp16 — GPU용
  sam2.enc.cpu.onnx  같은 인코더, 계산은 fp32(가중치만 fp16) — CPU용
  sam2.dec.onnx   입력 point [1, 1, 1, 2](1024 기준 x · y) + 위의 셋 → masks [1, 3, 256, 256](로짓, 0보다 크면 안쪽), iou [1, 3]. 클릭마다 한 번. 계산은 fp32(가중치만 fp16)
크기와 클릭 수를 고정해 모양 계산을 상수로 접는다. 입출력은 모두 fp32다.
실행: python export_sam2.py --model <safetensors · config가 든 폴더> --out out/sam   (torch · transformers · onnx · onnxruntime)
"""
import argparse
import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
from onnxruntime.transformers.float16 import convert_float_to_float16
from transformers import Sam2Model

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
model = Sam2Model.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").eval()


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, image):
        f = self.m.get_image_features(image, return_dict=True).fpn_hidden_states
        f = [*f[:-1], f[-1] + self.m.no_memory_embedding]
        high0, high1, embed = (x.permute(1, 2, 0).reshape(1, -1, *s) for x, s in zip(f, self.m.backbone_feature_sizes))
        return embed, high1, high0


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, point, embed, high1, high0):
        o = self.m(input_points=point, input_labels=torch.ones(1, 1, 1, dtype=torch.int32), image_embeddings=[high0, high1, embed], multimask_output=True)
        return o.pred_masks[:, 0], o.iou_scores[:, 0]


def fold(path, out):  # 모양 계산을 상수로 접는다(표준 연산만 남는 단계까지)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = out
    ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def halve_weights(g):  # 가중치만 fp16으로 담고 Cast로 편다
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
    return g


FEATS = ["embed", "high1", "high0"]
image = torch.nn.functional.interpolate(torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(0)), size=(1024, 1024), mode="bicubic")
point = torch.tensor([[[[500.0, 600.0]]]])
with torch.no_grad(), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    feats = Encoder()(image)
    want = Decoder()(point, *feats)
    for name, net, args, inputs, outputs in (("enc", Encoder(), (image,), ["image"], FEATS), ("dec", Decoder(), (point, *feats), ["point", *FEATS], ["masks", "iou"])):
        raw, flat, path = os.path.join(tmp, name + "0.onnx"), os.path.join(tmp, name + "1.onnx"), os.path.join(a.out, f"sam2.{name}.onnx")
        torch.onnx.export(net, args, raw, input_names=inputs, output_names=outputs, opset_version=18, dynamo=False)
        fold(raw, flat)
        todo = [(path, halve_weights)]
        if name == "enc":
            todo = [(path, lambda g: convert_float_to_float16(g, keep_io_types=True)), (path.replace(".onnx", ".cpu.onnx"), halve_weights)]
        for path, convert in todo:
            g = convert(onnx.load(flat))
            onnx.save(g, path)
            print(f"{path} {os.path.getsize(path) / 1e6:.1f}MB, 연산 {len(g.graph.node)}개, 도메인 {sorted({n.domain for n in g.graph.node})}")
run = lambda f: ort.InferenceSession(os.path.join(a.out, f), providers=["CPUExecutionProvider"]).run(None, {"image": image.numpy()})
got = run("sam2.enc.onnx")
for n, o, r in zip(FEATS, run("sam2.enc.cpu.onnx"), feats):
    print("cpu", n, f"상대 오차 {100 * np.sqrt(((o - r.numpy()) ** 2).sum() / (r.numpy() ** 2).sum()):.3f}%")
dec = ort.InferenceSession(os.path.join(a.out, "sam2.dec.onnx"), providers=["CPUExecutionProvider"]).run(None, {"point": point.numpy(), **dict(zip(FEATS, got))})
for n, o, r in zip(FEATS + ["masks", "iou"], [*got, *dec], [*feats, *want]):
    r = r.numpy()
    print(n, o.shape, f"상대 오차 {100 * np.sqrt(((o - r) ** 2).sum() / (r**2).sum()):.3f}%")

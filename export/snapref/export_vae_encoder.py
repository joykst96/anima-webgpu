# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef — Qwen-Image VAE(= Wan 2.1 VAE) **인코더** → ONNX. export/export_vae_decoder.py의 거울.

Wan21 latent 정규화(process_in: (mu - mean) / std)를 그래프 안에 굽는다 → 출력을 DiT의 latent 입력에 그대로 넣는다.
  입력 image  (1, 3, H, W) fp32, 값 범위 [-1, 1] (= 픽셀 * 2 - 1), H·W는 8의 배수(참조는 16의 배수로 만든다)
  출력 latent (1, 16, 1, H/8, W/8) fp16
디코더와 같이 CausalConv3d를 T=1 전용 2D conv로 바꾸고(export_vae_decoder.patch_causal_conv_t1_to_2d), 연산은 fp32.

ComfyUI portable(내보내기 환경) 루트에서:
  python_embeded/python.exe -u <이 파일> --comfyui ComfyUI --vae ComfyUI/models/vae/qwen_image_vae.safetensors --out <out.onnx> \
      [--images <이미지1>,<이미지2>] [--dump <폴더>]
대조(이미지마다, 원본 노드의 _encode_image와 같은 전처리 — 1MP 이하로 줄이고 각 변 16의 배수, lanczos):
  V0 래퍼(3D conv, fp32)  vs ComfyUI의 vae.encode + Wan21.process_in (ComfyUI가 고른 dtype)
  V1 2D conv로 바꾼 래퍼   vs 3D 래퍼
  V2 ONNX(ORT CPU)         vs 2D 래퍼(fp32)        — 트레이스한 해상도와 다른 크기·비율
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import base_argparser, setup_comfyui  # noqa: E402
from export_vae_decoder import WAN21_MEAN, WAN21_STD, patch_causal_conv_t1_to_2d  # noqa: E402

p = base_argparser("Qwen-Image VAE encoder → ONNX")
p.add_argument("--vae", required=True)
p.add_argument("--size", type=int, default=512, help="트레이스 해상도")
p.add_argument("--images", default="", help="대조에 쓸 실제 이미지(쉼표로 여러 개)")
p.add_argument("--megapixels", type=float, default=1.0)
p.add_argument("--dump", default=None, help="브라우저 대조용: 이미지([-1,1] fp32)와 기준 latent를 raw로 쓴다")
a = p.parse_args()
setup_comfyui(a.comfyui)
import comfy.latent_formats  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


class VAEEncoderWrapper(torch.nn.Module):
    def __init__(self, vae_model):
        super().__init__()
        self.vae = vae_model
        self.register_buffer("mean", torch.tensor(WAN21_MEAN).view(1, 16, 1, 1, 1))
        self.register_buffer("std", torch.tensor(WAN21_STD).view(1, 16, 1, 1, 1))

    def forward(self, image):
        mu = self.vae.encode(image.unsqueeze(2))            # (1, 16, 1, H/8, W/8) — 평균만(로그분산은 버린다)
        return ((mu.float() - self.mean) / self.std).half()


def rel(y, r):
    y, r = torch.as_tensor(np.asarray(y)).double(), torch.as_tensor(np.asarray(r)).double()
    return float(100 * ((y - r).pow(2).sum() / r.pow(2).sum()).sqrt())


def load_pixels(path):
    """원본 노드 _encode_image와 같은 전처리 -> [1, H, W, 3] 0..1"""
    from PIL import Image
    im = Image.open(path)
    if im.mode == "RGBA":                       # Simple 노드처럼 흰 배경에 합성
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    px = torch.from_numpy(np.asarray(im.convert("RGB"), np.float32) / 255.0)[None].movedim(-1, 1)
    h, w = px.shape[-2:]
    s = min(1.0, (a.megapixels * 1024 * 1024 / (w * h)) ** 0.5)
    width, height = max(16, int(w * s) // 16 * 16), max(16, int(h * s) // 16 * 16)
    return comfy.utils.common_upscale(px, width, height, "lanczos", "disabled").movedim(1, -1), (w, h)


vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(a.vae))
print(f"[vae] ComfyUI가 고른 dtype {vae.vae_dtype}, device {vae.device}")
lf = comfy.latent_formats.Wan21()
images = []
for path in [x for x in a.images.split(",") if x]:
    px, orig = load_pixels(path)
    with torch.inference_mode():
        ref = lf.process_in(vae.encode(px[..., :3])).float().cpu()     # ComfyUI 경로 그대로
    if ref.ndim == 4:
        ref = ref.unsqueeze(2)
    images.append(dict(name=os.path.splitext(os.path.basename(path))[0], px=px, comfy=ref, orig=orig))
    print(f"[image] {os.path.basename(path)} {orig[0]}x{orig[1]} -> {px.shape[2]}x{px.shape[1]} (latent {tuple(ref.shape)})")

model = vae.first_stage_model.eval().to(a.device).float()
wrapper = VAEEncoderWrapper(model).eval().to(a.device)
to_in = lambda px: (px.movedim(-1, 1) * 2.0 - 1.0).float().to(a.device)
with torch.inference_mode():
    for im in images:
        im["y3d"] = wrapper(to_in(im["px"])).float().cpu()
        print(f"V0 [{im['name']}] 래퍼(3D, fp32) vs ComfyUI vae.encode + process_in: {rel(im['y3d'], im['comfy']):.4f}%   "
              f"latent 범위 [{im['y3d'].min():.2f}, {im['y3d'].max():.2f}], nan={bool(torch.isnan(im['y3d']).any())}")
    patch_causal_conv_t1_to_2d(model)
    for im in images:
        im["y2d"] = wrapper(to_in(im["px"])).float().cpu()
        print(f"V1 [{im['name']}] 2D conv vs 3D conv: {rel(im['y2d'], im['y3d']):.5f}%")
    x = torch.rand(1, 3, a.size, a.size, device=a.device) * 2 - 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.onnx.export(wrapper, (x,), a.out, input_names=["image"], output_names=["latent"],
                      dynamic_axes={"image": {2: "img_h", 3: "img_w"}, "latent": {3: "lat_h", 4: "lat_w"}}, opset_version=18)
size = sum(os.path.getsize(os.path.join(os.path.dirname(os.path.abspath(a.out)), f)) for f in os.listdir(os.path.dirname(os.path.abspath(a.out))) if f.startswith(os.path.basename(a.out)))
print(f"[export] {a.out}  ({size / 2**20:.1f} MiB)")

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
m = onnx.load(a.out, load_external_data=False)
ops = {}
for n in m.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print("[graph] 노드", len(m.graph.node), {k: v for k, v in sorted(ops.items(), key=lambda t: -t[1])[:14]})
so = ort.SessionOptions()
so.log_severity_level = 3
sess = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
for i in sess.get_inputs() + sess.get_outputs():
    print(f"      {i.name:8s} {i.type:16s} {i.shape}")
meta = dict(images=[])
for im in images:
    xin = to_in(im["px"]).cpu().numpy()
    y = sess.run(None, {"image": xin})[0].astype(np.float32)
    print(f"V2 [{im['name']}] ONNX(CPU) vs 2D 래퍼: {rel(y, im['y2d']):.5f}%   (vs ComfyUI 경로 {rel(y, im['comfy']):.4f}%)  입력 {xin.shape[3]}x{xin.shape[2]}")
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        xin.astype(np.float32).tofile(os.path.join(a.dump, f"{im['name']}.image.bin"))
        im["y2d"].numpy().astype(np.float32).tofile(os.path.join(a.dump, f"{im['name']}.latent.bin"))
        im["comfy"].numpy().astype(np.float32).tofile(os.path.join(a.dump, f"{im['name']}.latent_comfy.bin"))
        meta["images"].append(dict(name=im["name"], image_dims=list(xin.shape), latent_dims=list(im["y2d"].shape)))
if a.dump:
    json.dump(meta, open(os.path.join(a.dump, "meta.json"), "w"), indent=1)
    print(f"[dump] {a.dump}")

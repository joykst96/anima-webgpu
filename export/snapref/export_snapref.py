# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef — 래퍼(snapref_wrapper.SnapRefDit)를 export_dit.py와 같은 경로(fp32 활성, 입출력 fp16, H/W 동적)로 내보낸다.
ComfyUI portable(내보내기 환경) 루트에서:
  python_embeded/python.exe -u <이 파일> --comfyui ComfyUI --ckpt ComfyUI/models/diffusion_models/anima-base-v1.0.safetensors \
      --adapter <snapref_v2a.safetensors> --out <out.onnx> [--blocks 2] [--no-lora] [--no-concat] [--no-kv-out]

그래프 입력 (배치 1):
  latent (1,16,1,h,w) fp16 · timesteps (1,) fp32 · context (1,512,1024) fp16     — 지금 그래프와 같다
  pos_off (3,) fp32 · mode_vec (1,1,2048) fp32                                    — 항상
  lora_scale3 (3,) fp32                                                           — 전용 LoRA를 트레이스에 넣을 때(--no-lora가 아니면)
  ref_k_i / ref_v_i (1, ref_n, 2048) fp32, i = 0..N-1                             — 참조를 트레이스에서 이을 때(--no-concat이 아니면)
출력: v_pred fp16, kv_k_i / kv_v_i (1, S, 2048) fp32                              — --no-kv-out이면 v_pred만
입력 순서·이름은 이 파일 끝의 io.json에 적는다(대조 스크립트가 읽는다).
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from common import base_argparser, patch_comfy_for_export, save_onnx_external, setup_comfyui  # noqa: E402

p = base_argparser("Anima DiT + snapref → ONNX")
p.add_argument("--ckpt", required=True)
p.add_argument("--adapter", required=True)
p.add_argument("--lora", default=None, help="내보내기 전에 병합할 LoRA(Turbo)")
p.add_argument("--blocks", type=int, default=0)
p.add_argument("--size", type=int, default=512, help="트레이스 해상도(픽셀)")
p.add_argument("--ref-n", type=int, default=48, dest="ref_n", help="트레이스할 때의 참조 토큰 수")
p.add_argument("--no-lora", action="store_true")
p.add_argument("--no-concat", action="store_true")
p.add_argument("--no-kv-out", action="store_true")
p.add_argument("--f16", action="store_true", help="WebNN용: export_dit.py의 fp16 경로처럼 fp16으로 로드하고 입출력 캐스트 없이 내보낸다(build_webnn.bat 1단계와 같은 조건)")
a = p.parse_args()
setup_comfyui(a.comfyui)
patch_comfy_for_export()
import comfy.sd  # noqa: E402
from snapref_wrapper import SnapRefDit, load_adapter  # noqa: E402

patcher = comfy.sd.load_diffusion_model(a.ckpt, model_options={"dtype": torch.float16 if a.f16 else torch.float32})
dit = patcher.model.diffusion_model
dit.eval().to(a.device)
if a.lora:      # export_dit.py와 같은 병합
    import comfy.model_management as mm
    import comfy.utils
    patcher, _ = comfy.sd.load_lora_for_models(patcher, None, comfy.utils.load_torch_file(a.lora, safe_load=True), 1.0, 0)
    try:
        mm.load_models_gpu([patcher], force_full_load=True)
    except TypeError:
        mm.load_models_gpu([patcher])
    dit = patcher.model.diffusion_model
    dit.eval().to(a.device)
    print(f"[lora] 병합: {a.lora}")
if a.blocks:
    dit.blocks = dit.blocks[:a.blocks]
N = len(dit.blocks)
bake, concat, kv_out = not a.no_lora, not a.no_concat, not a.no_kv_out
core = SnapRefDit(dit, load_adapter(a.adapter), bake_lora=bake, concat=concat).eval()


class Export(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core = core

    def run(self, latent, timesteps, context, pos_off, mode_vec, *rest):
        rest = list(rest)
        lora_scale = rest.pop(0) if bake else None
        rk, rv = (rest[:N], rest[N:]) if concat else (None, None)
        if a.f16:       # fp16 로드: 모델이 스스로 블록은 fp32·서브모듈은 fp16으로 돈다(export_dit.py DitWrapper의 fp32_act=False와 같다)
            v, kk, vv = self.core(latent, timesteps, context, pos_off, mode_vec, lora_scale, rk, rv)
            return (v, *kk, *vv) if kv_out else v
        v, kk, vv = self.core(latent.float(), timesteps, context.float(), pos_off, mode_vec, lora_scale, rk, rv)
        return (v.half(), *kk, *vv) if kv_out else v.half()


def bind_forward(names):
    """입력마다 이름 있는 인자를 가진 forward를 만든다 — 새 내보내기 경로(torch.export)는 *args로는 dynamic_axes를 이름에 못 맞춘다."""
    ns = {}
    exec(f"def forward(self, {', '.join(names)}):\n    return self.run({', '.join(names)})\n", ns)
    Export.forward = ns["forward"]


dev, h = a.device, a.size // 8
names = ["latent", "timesteps", "context", "pos_off", "mode_vec"]
args = [torch.randn(1, 16, 1, h, h, dtype=torch.float16, device=dev), torch.tensor([0.6], device=dev),
        torch.randn(1, 512, 1024, dtype=torch.float16, device=dev) * 0.1,
        torch.tensor([10.0, -4.0, 8.0], device=dev), torch.randn(1, 1, 2048, device=dev) * 0.02]
dyn = {"latent": {3: "lat_h", 4: "lat_w"}, "v_pred": {3: "lat_h", 4: "lat_w"}}
if bake:
    names.append("lora_scale3")
    args.append(torch.tensor([1.0, 0.5, 0.25], device=dev))
if concat:
    for kind in ("k", "v"):
        for i in range(N):
            names.append(f"ref_{kind}_{i}")
            args.append(torch.randn(1, a.ref_n, 2048, device=dev))
            dyn[names[-1]] = {1: "ref_n"}
outs = ["v_pred"]
if kv_out:
    for kind in ("k", "v"):
        for i in range(N):
            outs.append(f"kv_{kind}_{i}")
            dyn[outs[-1]] = {1: "seq"}

bind_forward(names)
w = Export().eval()
with torch.inference_mode():
    y = w(*args)
    y0 = y[0] if kv_out else y
    print(f"[sanity] v_pred {tuple(y0.shape)} {y0.dtype} nan={bool(torch.isnan(y0).any())}  blocks {N}  inputs {len(names)}  outputs {len(outs)}")
    # export_dit.py는 dynamic_axes를 넘기고 torch가 그것을 dynamic_shapes로 바꾼다. 입력이 많으면 그 뒤의 축 이름 붙이기에서
    # 입력 순서가 어긋나 죽으므로(IndexError) 여기서는 dynamic_shapes를 직접 준다 — 같은 내보내기 경로(torch.export)다.
    from torch.export import Dim
    dims = {n: Dim(n) for n in ("lat_h", "lat_w", "ref_n")}
    shapes = tuple({ax: dims[nm] for ax, nm in dyn[n].items()} if n in dyn else None for n in names)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ep = torch.onnx.export(w, tuple(args), dynamo=True, input_names=names, output_names=outs, dynamic_shapes=shapes, opset_version=18)
    ep.save(a.out, external_data=True)
with open(a.out + ".io.json", "w") as f:
    json.dump(dict(inputs=names, outputs=outs, blocks=N, bake_lora=bake, concat=concat, kv_out=kv_out, ckpt=a.ckpt, lora=a.lora, adapter=a.adapter), f, indent=1)
print("[done]", a.out)

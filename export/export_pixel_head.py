"""Anima 픽셀 헤드 → ONNX (VAE 디코더 대신 쓰는 선택 디코더).

픽셀 헤드는 DiT의 마지막 층 특징에서 RGB를 바로 읽는 작은 ConvNeXt 헤드다 (FastFrames 방식).
가중치: Hugging Face `sorryhyun/anima-pixel-decoder`의 `anima_pixel_head.safetensors` (×1 헤드).
  **가중치 라이선스는 CircleStone Labs Non-Commercial (Anima 파생물)** — 배포 전에 확인할 것.
구조는 `sorryhyun/anima_lora`의 `library/anima/pixel_head.py`(MIT)를 ×1 헤드(up 1, skip 0)에 한해 옮긴 것이다.

    python export/export_pixel_head.py --weights <anima_pixel_head.safetensors> --out out/pixel_head/anima_pixel_head.onnx
    (--ref <pixel_head.py가 있는 폴더> 를 주면 원본 모듈과 출력을 대조한다 — ComfyUI-Anima-PixelDecoder의 _vendor 폴더 등)

입력  feat   fp32 [1, 1, gh, gw, 2048]  DiT final_layer.linear의 입력(마지막 블록 출력 → LayerNorm → adaLN 변조).
                                         마지막 샘플링 스텝의 것. CFG면 f_u + g·(f_c − f_u)로 합쳐서 넣는다.
                                         페이지는 DiT 그래프에 이 텐서를 출력 `pixel_feat`로 붙여 받는다 (web/js/onnx-tap.js).
      latent fp16 [1, 16, 1, 2gh, 2gw]   그 스텝에 DiT가 받은 x_t (DiT의 latent 입력과 같은 텐서)
출력  image  fp32 [1, 3, 16gh, 16gw]     [-1, 1]로 자른 RGB (VAE 디코더 출력과 같은 범위)

헤드가 학습한 마지막 스텝 σ는 파일 메타데이터 `sigma`에 있다(베이스 0.0577–0.1364, turbo 0.5). 공식 Turbo v0.2 8스텝(σ 0.30)은
범위 밖이지만 VAE 대비 PSNR이 베이스와 같은 수준이었다(2026-11-27 실측, 컬러 28–35dB). 가는 무늬는 VAE보다 뭉개진다.
가중치는 fp32 그대로 둔다(원본 주석: 출력층은 낮은 정밀도에서 화질을 잃는다).
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 16          # DiT 토큰 한 변의 픽셀 수 (VAE /8 × DiT 패치 2)
LAT_C = 16
LAT_PATCH_DIM = 64  # latent 16채널 × 2 × 2


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):  # (1, C, H, W)
        h = self.dw(x).permute(0, 2, 3, 1)
        h = self.fc2(F.gelu(self.fc1(self.norm(h))))
        return x + (self.gamma * h).permute(0, 3, 1, 2)


class PixelHead(nn.Module):
    """×1 헤드: depth − 1개 블록(폭 width, 1/16 격자) → 2× pixel shuffle → 블록 1개(폭 width/2, 1/8 격자) → 8×8 RGB 조각."""

    def __init__(self, d_feat, width, depth):
        super().__init__()
        self.proj = nn.Linear(d_feat, width)
        self.lat_embed = nn.Linear(LAT_PATCH_DIM, width)
        self.blocks = nn.ModuleList(ConvNeXtBlock(width) for _ in range(depth - 1))
        self.up_norm = nn.LayerNorm(width, eps=1e-6)
        self.up_proj = nn.Linear(width, 2 * width)          # 4 × (width / 2)
        self.up_blocks = nn.ModuleList([ConvNeXtBlock(width // 2)])
        self.norm_out = nn.LayerNorm(width // 2, eps=1e-6)
        self.out = nn.Linear(width // 2, (PATCH // 2) ** 2 * 3)

    def forward(self, feat, latent):
        f = feat[0, 0]                                       # (gh, gw, D)
        gh, gw = f.shape[0], f.shape[1]
        lat = latent[0, :, 0].float()                        # (16, 2gh, 2gw)
        lp = lat.reshape(LAT_C, gh, 2, gw, 2).permute(1, 3, 0, 2, 4).reshape(gh, gw, LAT_PATCH_DIM)
        h = (self.proj(f) + self.lat_embed(lp)).permute(2, 0, 1)[None]
        for b in self.blocks:
            h = b(h)
        u = self.up_proj(self.up_norm(h.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        h = F.pixel_shuffle(u, 2)                            # (1, width/2, 2gh, 2gw)
        for b in self.up_blocks:
            h = b(h)
        tok = self.out(self.norm_out(h[0].permute(1, 2, 0)))  # (2gh, 2gw, 8·8·3)
        n, m, p = tok.shape[0], tok.shape[1], PATCH // 2
        img = tok.reshape(n, m, p, p, 3).permute(4, 0, 2, 1, 3).reshape(3, n * p, m * p)
        return img.clamp(-1, 1)[None]


def load_head(path):
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, "pt") as fh:
        meta = fh.metadata() or {}
        d_feat = fh.get_slice("proj.weight").get_shape()[1]
    if "x2_depth" in meta or meta.get("up", "0") != "1" or meta.get("skip", "1") != "0":
        sys.exit(f"×1 헤드(up 1, skip 0) 전용 — 이 파일의 메타데이터: {meta}")
    head = PixelHead(d_feat, int(meta.get("width", "1024")), int(meta.get("depth", "3")))
    sd = load_file(path)
    unused = [k for k in sd if k.startswith("linear.")]      # skip 0이라 쓰지 않는 층
    head.load_state_dict({k: v for k, v in sd.items() if k not in unused}, strict=True)
    return head.eval(), meta, d_feat


def sample_inputs(gh, gw, d_feat, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 1, gh, gw, d_feat, generator=g), torch.randn(1, LAT_C, 1, 2 * gh, 2 * gw, generator=g).half()


def main():
    p = argparse.ArgumentParser(description="Anima 픽셀 헤드(×1) → ONNX")
    p.add_argument("--weights", required=True, help="anima_pixel_head.safetensors (sorryhyun/anima-pixel-decoder)")
    p.add_argument("--out", required=True, help="예: out/pixel_head/anima_pixel_head.onnx")
    p.add_argument("--ref", default=None, help="원본 pixel_head.py가 있는 폴더 — 주면 원본 모듈과 출력을 대조한다")
    p.add_argument("--opset", type=int, default=18)
    args = p.parse_args()

    head, meta, d_feat = load_head(args.weights)
    n_param = sum(x.numel() for x in head.parameters())
    print(f"[load] {args.weights}: d_feat {d_feat}, {n_param / 1e6:.2f}M params, sigma {meta.get('sigma')}, meta {meta}")

    if args.ref:
        sys.path.insert(0, args.ref)
        import pixel_head as ph  # noqa: E402

        ref = ph.load_pixel_head(args.weights)
        for gh, gw, seed in [(8, 12, 0), (16, 16, 1)]:
            f, lat = sample_inputs(gh, gw, d_feat, seed)
            with torch.no_grad():
                a = head(f, lat)[0]
                b = ref(f[0, 0], ph.lat_patches(lat[0, :, 0].float())).clamp(-1, 1)
            print(f"[ref] {gh}x{gw}: 원본 모듈 대비 max|diff| {(a - b).abs().max().item():.2e}")
            assert torch.equal(a, b), "원본 모듈과 출력이 다름"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    f, lat = sample_inputs(8, 12, d_feat, 0)
    with torch.no_grad():
        torch.onnx.export(
            head, (f, lat), args.out, input_names=["feat", "latent"], output_names=["image"], opset_version=args.opset, dynamo=False,
            dynamic_axes={"feat": {2: "gh", 3: "gw"}, "latent": {3: "h", 4: "w"}, "image": {2: "H", 3: "W"}},
        )

    import onnx
    import onnxruntime as ort

    m = onnx.load(args.out)
    for k, v in {"source": "sorryhyun/anima-pixel-decoder anima_pixel_head.safetensors", "sigma": meta.get("sigma", ""),
                 "license": "weights: CircleStone Labs Non-Commercial (Anima derivative)"}.items():
        e = m.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(m, args.out)
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    print(f"[onnx] {args.out}: {os.path.getsize(args.out) / 2**20:.1f} MiB, ops {dict(sorted(ops.items()))}")

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    for gh, gw, seed in [(8, 12, 0), (64, 64, 1), (52, 76, 2)]:
        f, lat = sample_inputs(gh, gw, d_feat, seed)
        with torch.no_grad():
            want = head(f, lat).numpy()
        got = sess.run(None, {"feat": f.numpy(), "latent": lat.numpy()})[0]
        d = np.abs(got - want)
        print(f"[verify] {gh}x{gw} 토큰 → {got.shape}: PyTorch 대비 max|diff| {d.max():.2e}, mean {d.mean():.2e}")
        assert d.max() < 1e-4, "ONNX 출력이 PyTorch와 다름"
    print("[done]")


if __name__ == "__main__":
    main()

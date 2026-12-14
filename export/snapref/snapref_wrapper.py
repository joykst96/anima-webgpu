# Follows the SnapRef node (https://github.com/ArcAnima/SnapRef, Apache-2.0); modified and rewritten for this project. See LICENSE-snapref.
"""
SnapRef — 내보낼 그래프의 모양을 PyTorch로 적은 것(내보내기·대조의 기준).

원본 노드(ArcAnima/SnapRef, Apache-2.0)는 ComfyUI 모델을 런타임에 패치한다(훅 + self_attn.forward 교체 + 전역 상태).
여기서는 같은 계산을 **입력 텐서만으로 정해지는 forward 하나**로 적는다 — ONNX 그래프의 입출력 규약 후보:

  forward(latent, timesteps, context, pos_off, mode_vec, lora_scale, ref_k[28], ref_v[28]) -> v_pred, kv_k[28], kv_v[28]

  pos_off    (3,)          RoPE 위치 오프셋 (t0, h0, w0). 타깃 = (0, 0, 0), 레퍼런스 패스 = (ref_t, h0, w0)
  mode_vec   (1, 1, 2048)  t_embedding_norm 뒤에 더하는 벡터. 타깃 = 0, 레퍼런스 패스 = mode_embed[mode]
  lora_scale (3,)          전용 LoRA 스케일 (ref, tgt, style). 레퍼런스 패스 = (1, 0, style이면 1), 타깃 = (0, 1, 0)
  ref_k/v    (1, R, 2048)  블록별 참조 K/V (heads를 합친 레이아웃 = 표준 그래프의 MHA 입력과 같다). R = 0이면 참조 없음
  kv_k/v     (1, S, 2048)  이 호출의 self-attention K/V(k_norm·RoPE 뒤) — 레퍼런스 패스에서만 받는다

모델 객체는 고치지 않는다: 호출하는 동안만 self_attn.forward와 Linear 훅을 걸고 끝나면 되돌린다.
"""
import json

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


def load_adapter(path):
    """anima_ref_kv/1 파일을 읽는다(원본 _Adapter와 따로 쓴 파서 — 나중에 브라우저 워커가 같은 일을 한다).
    -> dict(meta, ref_t, modes, mode_embed [M, 2048], lora {module: {stream: (down [r, in], up [out, r], scale)}},
            branches {가지: dict(stream="ref"|"tgt", modes=[…])})
    stream = "ref" | "tgt" | 가지 이름(anima_ref_kv.branch.<가지> — v2s의 style, v3의 style · duo_ref · duo_tgt).
    가지는 자기 stream(ref = 레퍼런스 패스, tgt = 타깃 호출) 쪽 LoRA 바로 뒤에 더해진다(원본 _Adapter._read_branches · install)."""
    t = load_file(path)
    with safe_open(path, "pt") as h:
        md = h.metadata() or {}
    meta = json.loads(md.get("snapref") or md.get("anima_ref_kv") or "{}")
    assert meta.get("format") == "anima_ref_kv/1", meta.get("format")
    specs = meta.get("branches") or {}
    lora = {}
    for key in t:
        if key.endswith(".lora_down"):            # anima_ref_kv.<ref|tgt>.<module>.lora_down
            root = key[: -len("lora_down")]
            _, stream, name = root[:-1].split(".", 2)
            down, up = t[root + "lora_down"].float(), t[root + "lora_up"].float()
        elif key.startswith("anima_ref_kv.branch.") and key.endswith(".down"):   # anima_ref_kv.branch.<branch>.<module>.down
            root = key[: -len("down")]
            stream, name = root[len("anima_ref_kv.branch."):-1].split(".", 1)
            spec = specs.get(stream) or {}
            assert spec.get("stream") in ("ref", "tgt") and spec.get("combine", "add") == "add", (stream, spec)
            down, up = t[root + "down"].float(), t[root + "up"].float()
        else:
            continue
        assert not any(k.endswith("_scale") for k in (root + "lora_down_scale", root + "down_scale") if k in t), "FP8 파일은 지원 안 함"
        lora.setdefault(name, {})[stream] = (down, up, float(t[root + "alpha"]) / down.shape[0])
    found = {s for v in lora.values() for s in v}
    branches = {b: dict(stream=s["stream"], modes=list(s.get("modes") or [])) for b, s in specs.items() if b in found}
    return dict(meta=meta, ref_t=int(meta.get("ref_t", 10)), modes=list(meta.get("modes", ["cs"])),
                mode_embed=t["anima_ref_kv.mode_embed"].float(), lora=lora, branches=branches)


def branches_for(adapter, mode):
    """그 모드에서 도는 가지(메타데이터 순서) — 원본 _Adapter.branches_for. char_duo는 duo의 가지를 쓴다."""
    mode = "duo" if mode == "char_duo" else mode
    return tuple(b for b, s in adapter["branches"].items() if mode in s["modes"])


def row_mode(mode):
    """레퍼런스 패스가 더하는 mode_embed 행 — 원본 _Adapter.row_mode. char_duo는 char 행."""
    return "char" if mode == "char_duo" else mode


def ref_offsets(adapter, target_lat_hw, ref_lat_hw):
    """레퍼런스 패스의 위치 오프셋 (t0, h0, w0) — 원본 _encode_reference와 같은 식.
    파이썬 round는 짝수 반올림이다(0.5 -> 0, 1.5 -> 2, -3.5 -> -4). JS Math.round와 다르므로 옮길 때 그대로 구현할 것."""
    hp, wp = ref_lat_hw[0] // 2, ref_lat_hw[1] // 2
    return (adapter["ref_t"], round((target_lat_hw[0] // 2) / 2 - hp / 2), round((target_lat_hw[1] // 2) / 2 - wp / 2))


STREAMS = ("ref", "tgt", "style")   # lora_scale3의 세 칸. 셋째 칸("style")은 이름만 남은 것 — 지금 모드의 가지 칸이다(style · duo_ref · duo_tgt)


class SnapRefDit(torch.nn.Module):
    def __init__(self, dit, adapter, bake_lora=True, concat=True, branches=None):
        """bake_lora=False: 전용 LoRA 가지를 넣지 않는다(lora_scale 무시). concat=False: 참조 K/V를 잇지 않는다(ref_k/v 무시).
        둘 다 '트레이스에 넣을 것 / 그래프 수술로 붙일 것'을 가르는 스위치다(내보낼 때는 둘 다 끈다 — export_snapref.py).
        branches: lora_scale[2](가지 칸)로 켜는 가지 이름들(branches_for(adapter, mode)). 기본은 style(있으면) — 예전 동작.
        가지는 자기 stream의 LoRA 바로 뒤에 lora_scale[2] · lora_scale[자기 stream 칸]으로 더한다 — 레퍼런스 패스 (1, 0, 1)에서는 ref 쪽 가지만,
        타깃 호출 (0, 1, 1)에서는 tgt 쪽 가지만 걸린다(원본: 가지는 자기 stream이 도는 호출에서만). 그래프는 한쪽 가지만 품으므로 lora_scale[2]만 곱한다 — stream 칸이 1일 때 같은 값."""
        super().__init__()
        self.dit = dit
        if branches is None:
            branches = tuple(b for b in ("style",) if b in adapter.get("branches", {"style": dict(stream="ref")}))
        bmeta = adapter.get("branches") or {"style": dict(stream="ref")}
        self.branches = [(b, STREAMS.index(bmeta[b]["stream"])) for b in branches]
        self.n_blocks = len(dit.blocks)   # 28. 축소본(앞 N블록만)도 받는다 — 40블록(2.9B) 매핑은 넣지 않았다
        self.bake_lora, self.concat = bake_lora, concat
        self.lora = {}          # module name -> {stream: (down, up, scale)} (모델과 같은 device·dtype으로 옮겨 둔다)
        p = next(dit.parameters())
        for name, streams in adapter["lora"].items():
            if int(name.split(".")[1]) >= self.n_blocks:
                continue
            self.lora[name] = {s: (d.to(p.device, p.dtype), u.to(p.device, p.dtype), sc) for s, (d, u, sc) in streams.items()}

    # ── 위치 인코딩: 위치를 직접 주는 RoPE (VideoRopePosition3DEmb와 같은 식, 오프셋만 더한다) ──
    def rope(self, T, H, W, pos_off, device):
        pe = self.dit.pos_embedder
        t = torch.arange(T, device=device, dtype=torch.float32) + pos_off[0]
        h = torch.arange(H, device=device, dtype=torch.float32) + pos_off[1]
        w = torch.arange(W, device=device, dtype=torch.float32) + pos_off[2]
        tt, hh, ww = torch.meshgrid(t, h, w, indexing="ij")

        def rot(pos, freqs):
            a = torch.outer(pos.flatten(), freqs.to(device).float())
            return torch.stack([a.cos(), -a.sin(), a.sin(), a.cos()], dim=-1)
        emb = torch.cat([rot(tt, 1.0 / ((10000.0 * pe.t_ntk_factor) ** pe.dim_temporal_range)),
                         rot(hh, 1.0 / ((10000.0 * pe.h_ntk_factor) ** pe.dim_spatial_range)),
                         rot(ww, 1.0 / ((10000.0 * pe.w_ntk_factor) ** pe.dim_spatial_range))], dim=-2)
        return emb.reshape(*emb.shape[:-1], 2, 2)   # [L, 64, 2, 2]

    def forward(self, latent, timesteps, context, pos_off, mode_vec, lora_scale, ref_k, ref_v):
        dm = self.dit
        x, _, extra = dm.prepare_embedded_sequence(latent, fps=None, padding_mask=None)
        B, T, H, W, D = x.shape
        rope = self.rope(T, H, W, pos_off, latent.device)
        if timesteps.ndim == 1:
            timesteps = timesteps.unsqueeze(1)
        t_emb, adaln = dm.t_embedder[1](dm.t_embedder[0](timesteps).to(x.dtype))
        t_emb = dm.t_embedding_norm(t_emb) + mode_vec.to(t_emb.dtype)
        if x.dtype == torch.float16:
            x = x.float()

        kv_k, kv_v, undo = [], [], []

        def make_attn_forward(attn, i):
            def fwd(x_, context_=None, rope_emb=None, transformer_options={}):
                q, k, v = attn.compute_qkv(x_, context_, rope_emb=rope_emb, transformer_options=transformer_options)   # [B, S, 16, 128]
                nh, hd = attn.n_heads, attn.head_dim                    # 배치 1 전용 (형상을 상수로 적어 그래프를 단순하게)
                kv_k.append(k.reshape(1, -1, nh * hd))
                kv_v.append(v.reshape(1, -1, nh * hd))
                if self.concat:
                    k = torch.cat([ref_k[i].reshape(1, -1, nh, hd).to(k.dtype), k], dim=1)
                    v = torch.cat([ref_v[i].reshape(1, -1, nh, hd).to(v.dtype), v], dim=1)
                return attn.compute_attention(q, k, v, transformer_options=transformer_options)
            return fwd

        def make_hook(streams):
            def hook(mod, args, out):
                x_ = args[0]
                for si, s in enumerate(STREAMS[:2]):
                    if s in streams:
                        down, up, sc = streams[s]
                        out = out + F.linear(F.linear(x_, down), up) * (sc * lora_scale[si])
                for b, si in self.branches:       # 가지: 메타데이터 순서, 자기 stream 칸이 켜진 호출에서만
                    if b in streams:
                        down, up, sc = streams[b]
                        out = out + F.linear(F.linear(x_, down), up) * (sc * lora_scale[2] * lora_scale[si])
                return out
            return hook

        try:
            for i, block in enumerate(dm.blocks):
                attn = block.self_attn
                undo.append((attn, attn.__dict__.get("forward")))
                attn.forward = make_attn_forward(attn, i)
            handles = [dm.get_submodule(name).register_forward_hook(make_hook(streams)) for name, streams in self.lora.items()] if self.bake_lora else []
            kw = dict(rope_emb_L_1_1_D=rope.unsqueeze(1).unsqueeze(0), adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=extra, transformer_options={})
            for block in dm.blocks:
                x = block(x, t_emb, context, **kw)
        finally:
            for attn, old in undo:
                if old is None:
                    attn.__dict__.pop("forward", None)
                else:
                    attn.forward = old
            for h_ in locals().get("handles", []):
                h_.remove()
        out = dm.final_layer(x.to(context.dtype), t_emb, adaln_lora_B_T_3D=adaln)
        v_pred = dm.unpatchify(out)[:, :, :latent.shape[-3], :latent.shape[-2], :latent.shape[-1]]
        return v_pred, kv_k, kv_v

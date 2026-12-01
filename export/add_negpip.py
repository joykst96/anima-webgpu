"""
양자화된 Anima DiT ONNX에 NegPip용 입력을 넣는 그래프 수술.

NegPip — CFG=1(터보)에서도 듣는 부정 프롬프트와 (tag:-1) 같은 음수 가중치.
  아이디어는 hako-mikan의 NegPiP. 구현은 comfyui-kludge의 Anima NegPip(negpip.py, MIT —
  https://github.com/joykst96/comfyui-kludge)을 따른다. 그 모델 쪽 규칙:
    음수 가중치가 있는 프롬프트는 context를 둘로 만든다 — [adapter·|w|, adapter·w].
    cross-attention의 key는 앞의 것(그 태그를 평소대로 본다), value는 뒤의 것(반대로 민다)을 읽는다.
  kludge는 두 context를 한 텐서에 쌓아 attn2_patch가 k_proj · v_proj에 나눠 준다. 이 그래프는 입력을 둘로 받는다:
    context    (1, CTX_LEN, D)  key용   = adapter·|w|   — 원래 입력 그대로. k_proj가 읽는다
    context_v  (1, CTX_LEN, D)  value용 = adapter·w     — 새 입력. v_proj(와 그 LoRA 슬롯 가지)가 읽는다
  음수 가중치가 없으면 페이지가 두 입력에 같은 텐서를 준다 → 원래 그래프와 완전히 같은 값.
  부정 프롬프트를 긍정 뒤에 붙이는 조건 쪽 규칙(kludge의 _join)은 페이지에 있다(web/js/prompt.js negpipTokens).

그래프 변경 (입력 1개 + 표준 그래프는 Cast 1개):
  1. 새 입력 context_v: context와 같은 형 · 모양.
  2. v_proj가 읽던 활성 텐서(context 또는 context를 Cast한 것)를 context_v에서 같은 방식으로 만든 것으로 바꾼다
     (context → Cast(fp32) → v_proj 이면 context_v → Cast(fp32) → v_proj). k_proj 쪽은 건드리지 않는다.

식별 (익명 그래프 — 인수인계 검증 사실 5):
  앵커: context 입력에서 전방 도달 가능한 가중치-matmul 중 K=context_dim.
        Anima에선 cross k/v만 K=1024 (self/q/mlp는 2048/8192) → 유일.
  k vs v 구분 (전방 도달 분석):
    후보 출력에서 elementwise/shape 노드를 투과해 처음 만나는 attention matmul:
      k_proj → MatMul(QK^T) → … → Softmax        (반대편 입력에 Softmax 없음,
                                                    matmul 출력이 Softmax로 흐름)
      v_proj → MatMul(P·V)   (반대편 입력이 Softmax 출력에서 옴)

파이프라인 위치: quantize_dit.py 다음, shard_onnx_data.py 이전.
  export → quantize(--accuracy-level 4) → fuse → add_negpip → shard
  WebNN 그래프(export/webnn/build_webnn.bat)는 샤딩이 끝난 그래프에 --graph-only로 건다:
  가중치를 읽지 않고 그래프만 고쳐 저장한다(같은 샤드를 그대로 참조, 샤드 manifest는 새 이름으로 복사).
  LoRA 슬롯은 그 다음에 붙인다 — v_proj 슬롯 브랜치도 value용 context를 받아야 하므로(표준 빌드와 같은 순서).

사용 예 (한 줄):
  python export/add_negpip.py --src out/dit/anima_dit_dyn32_q8a4f.onnx --out out/dit/anima_dit_dyn32_q8a4fn.onnx

옛 형태에서 옮기기 (--from-mask):
  2026-12-01 이전의 그래프는 부호 입력 negpip_mask (1, CTX_LEN, 1)를 받아 v_proj 쪽 context에 곱했다(negpip_mul 노드).
  그 그래프를 체크포인트 없이 새 형태로 바꾼다 — 곱셈 노드와 negpip_mask 입력을 없애고, 곱한 것을 읽던 노드들이 context_v를 읽게 한다.
  LoRA 슬롯 · fp16 구역 · SnapRef · Spectrum 등 뒤 단계를 거친 그래프에도 그대로 건다(삽입부의 모양이 같다). 곁파일(.manifest.json 등)은 복사한다.
    python export/add_negpip.py --from-mask --out-dir <새 폴더> <옛 그래프.onnx> [<옛 그래프.onnx> …]
  같은 입력(context = a·|w|, 옛 negpip_mask = sign(w), 새 context_v = a·w)에서 옛 그래프와 비트까지 같은 값을 낸다.
"""
import argparse
import os
import shutil

import onnx
from onnx import TensorProto, helper

SCRIPT_VERSION = "v4 (value context 입력 — comfyui-kludge 형태)"

# 식별 시 "투과"하는 노드 (값을 변형해도 attention 구조를 바꾸지 않는 것들)
WEIGHT_MATMULS = {"MatMulNBits", "MatMul", "Gemm"}


def build_maps(graph):
    producer = {}          # tensor name -> node
    consumers = {}         # tensor name -> [node]
    for n in graph.node:
        for o in n.output:
            producer[o] = n
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    return producer, consumers


def is_weight_matmul(node, init_names):
    """가중치(initializer/Constant)를 B 입력으로 갖는 matmul = 프로젝션 레이어."""
    if node.op_type == "MatMulNBits":
        return True
    if node.op_type in ("MatMul", "Gemm") and len(node.input) >= 2:
        return node.input[1] in init_names
    return False


def get_kn(node, init_shapes):
    """프로젝션 matmul의 (K, N) 추출."""
    if node.op_type == "MatMulNBits":
        a = {x.name: x for x in node.attribute}
        return a["K"].i, a["N"].i
    shp = init_shapes.get(node.input[1])
    if shp and len(shp) == 2:
        return shp[0], shp[1]
    return None, None


def forward_first_matmuls(start_node, consumers, init_names, limit=4000):
    """start_node 출력에서 전방 탐색, 처음 만나는 '비-프로젝션' MatMul들을 수집.

    프로젝션(가중치 matmul)을 만나면 그 가지는 중단 (다음 레이어로 넘어간 것).
    activation×activation MatMul = attention matmul 후보.
    반환: [(matmul_node, 도달한 입력 인덱스)]
    """
    hits, seen, frontier = [], set(), list(start_node.output)
    steps = 0
    while frontier and steps < limit:
        t = frontier.pop()
        for c in consumers.get(t, []):
            steps += 1
            key = (id(c), t)
            if key in seen:
                continue
            seen.add(key)
            if c.op_type in ("MatMul", "Gemm") and not is_weight_matmul(c, init_names):
                idx = [i for i, x in enumerate(c.input) if x == t]
                for i in idx:
                    hits.append((c, i))
                continue                       # attention matmul에서 가지 중단
            if c.op_type == "MatMulNBits" or is_weight_matmul(c, init_names):
                continue                       # 다음 프로젝션 — 가지 중단
            if c.op_type == "Softmax":
                continue                       # k가 softmax에 직접 닿는 경우는 없음
            frontier.extend(c.output)          # 투과
    return hits


def reaches_softmax_forward(node, consumers, init_names, limit=4000):
    """노드 출력이 (프로젝션을 넘지 않고) Softmax에 도달하는가."""
    seen, frontier = set(), list(node.output)
    steps = 0
    while frontier and steps < limit:
        t = frontier.pop()
        for c in consumers.get(t, []):
            steps += 1
            if id(c) in seen:
                continue
            seen.add(id(c))
            if c.op_type == "Softmax":
                return True
            if c.op_type == "MatMulNBits" or is_weight_matmul(c, init_names):
                continue
            frontier.extend(c.output)
    return False


def comes_from_softmax(tensor, producer, init_names, limit=4000):
    """텐서가 (프로젝션을 넘지 않고) Softmax 출력에서 유래하는가 (후방 탐색)."""
    seen, frontier = set(), [tensor]
    steps = 0
    while frontier and steps < limit:
        t = frontier.pop()
        p = producer.get(t)
        if p is None or id(p) in seen:
            continue
        seen.add(id(p))
        steps += 1
        if p.op_type == "Softmax":
            return True
        if p.op_type == "MatMulNBits" or is_weight_matmul(p, init_names):
            continue
        frontier.extend(p.input)
    return False


def identify_via_meta(graph, meta_path, init_names, init_shapes):
    """fuse_meta.json 기반 cross v/k_proj 식별 (fuse된 그래프용).

    fuse 후엔 Softmax가 MHA로 흡수돼 기존 앵커가 죽으므로, fuse_attention.py가
    남긴 메타에서 cross attention의 v_proj/k_proj 노드명을 직접 읽는다.
    반환: (v_nodes, k_nodes) — 둘 다 그래프 노드 객체 리스트. 없으면 (None, None).
    """
    import json
    import os
    if not os.path.exists(meta_path):
        return None, None
    try:
        meta = json.load(open(meta_path))
    except Exception as e:
        print(f"[meta] 로드 실패 ({e}) — Softmax 앵커 폴백")
        return None, None

    byname = {n.name: n for n in graph.node}
    cross = [a for a in meta.get("attentions", []) if a.get("kind") == "cross"]
    if not cross:
        print("[meta] cross attention 항목 없음 — 폴백")
        return None, None

    v_nodes, k_nodes, missing = [], [], []
    for a in cross:
        vn, kn = a.get("v_proj"), a.get("k_proj")
        if vn in byname and kn in byname:
            v_nodes.append(byname[vn])
            k_nodes.append(byname[kn])
        else:
            missing.append((vn, kn))
    if missing:
        print(f"[meta] proj 노드 {len(missing)}개가 그래프에 없음 — 메타/그래프 불일치, 폴백")
        return None, None

    # 검증: v_proj가 K=ctx_dim 프로젝션인지(있으면). 메타 신뢰가 우선이라 경고만.
    bad = 0
    for n in v_nodes:
        K, _ = get_kn(n, init_shapes)
        if K is not None and K not in (1024,):   # Anima cross k/v는 K=1024
            bad += 1
    if bad:
        print(f"[meta] (경고) v_proj 중 K≠1024 {bad}개 — 메타 확인 권장 (계속 진행)")
    print(f"[meta] fuse_meta 기반 식별: cross v_proj {len(v_nodes)} / k_proj {len(k_nodes)}")
    return v_nodes, k_nodes


def identify_via_softmax(graph, init_names, init_shapes, ctx_input, ctx_dim):
    """기존 Softmax 앵커 식별 (비-fuse 모델 폴백). 원본 로직 그대로.
    반환: (v_nodes, k_nodes)."""
    producer, consumers = build_maps(graph)

    ctx_reach, frontier = set(), [ctx_input]
    while frontier:
        t = frontier.pop()
        if t in ctx_reach:
            continue
        ctx_reach.add(t)
        for c in consumers.get(t, []):
            if c.op_type == "MatMulNBits" or is_weight_matmul(c, init_names):
                continue
            frontier.extend(c.output)

    cands = []
    for n in graph.node:
        if not is_weight_matmul(n, init_names):
            continue
        if n.input[0] not in ctx_reach:
            continue
        K, N = get_kn(n, init_shapes)
        if K == ctx_dim:
            cands.append(n)
    print(f"[anchor] context 소비 K={ctx_dim} 프로젝션: {len(cands)}개")
    assert cands and len(cands) % 2 == 0, \
        "cross k/v 후보 수가 짝수가 아님 — 그래프 구조 확인 필요"

    k_nodes, v_nodes, unknown = [], [], []
    for n in cands:
        hits = forward_first_matmuls(n, consumers, init_names)
        is_v = any(comes_from_softmax(mm.input[1 - idx], producer, init_names)
                   for mm, idx in hits)
        is_k = (not is_v) and any(reaches_softmax_forward(mm, consumers, init_names)
                                  for mm, _ in hits)
        (v_nodes if is_v else k_nodes if is_k else unknown).append(n)

    print(f"[classify] v_proj {len(v_nodes)} / k_proj {len(k_nodes)} / 불명 {len(unknown)}")
    assert not unknown, f"분류 불가 노드 {len(unknown)}개 — 수동 확인 필요"
    assert len(v_nodes) == len(k_nodes), "k/v 개수 불일치 — 분류 오류 의심"
    return v_nodes, k_nodes


VALUE_INPUT = "context_v"
SIDE_FILES = (".manifest.json", ".lora_manifest.json", ".snapref_manifest.json")


def value_tensor(graph, producer, ctx_name, tname, new_nodes, cache):
    """key 쪽 활성 텐서 tname(= context, 또는 context에서 Cast만 거친 것)에 대응하는 value 쪽 텐서의 이름.
    context에서 tname까지의 Cast들을 context_v 쪽에 똑같이 만든다(new_nodes에 추가)."""
    if tname in cache:
        return cache[tname]
    if tname == ctx_name:
        cache[tname] = VALUE_INPUT
        return VALUE_INPUT
    p = producer.get(tname)
    assert p is not None and p.op_type == "Cast" and len(p.input) == 1, \
        f"v_proj 입력 {tname}이 context에서 Cast만 거친 텐서가 아님 ({p.op_type if p is not None else '생산자 없음'})"
    src = value_tensor(graph, producer, ctx_name, p.input[0], new_nodes, cache)
    out = f"{tname}_v"
    new_nodes.append(helper.make_node("Cast", [src], [out], name=f"negpip_v_cast_{len(new_nodes)}",
                                      to=next(a.i for a in p.attribute if a.name == "to")))
    cache[tname] = out
    return out


def add_value_input(graph, ctx_in):
    assert not any(i.name == VALUE_INPUT for i in graph.input), f"이미 {VALUE_INPUT} 입력이 있음"
    tt = ctx_in.type.tensor_type
    dims = [d.dim_param or d.dim_value for d in tt.shape.dim]
    graph.input.append(helper.make_tensor_value_info(VALUE_INPUT, tt.elem_type, dims))


def insert_before(graph, index, new_nodes):
    for j, nn in enumerate(new_nodes):
        graph.node.insert(index + j, nn)


def convert_from_mask(graph, ctx_name, mask_name):
    """옛 형태(부호 입력 negpip_mask · negpip_mul) → 새 형태(context_v). 반환 (없앤 노드 수, 다시 이은 소비자 수)."""
    producer, consumers = build_maps(graph)
    ctx_in = next((i for i in graph.input if i.name == ctx_name), None)
    assert ctx_in is not None, f"입력 '{ctx_name}' 없음"
    assert any(i.name == mask_name for i in graph.input), f"입력 '{mask_name}' 없음 — 옛 형태의 NegPip 그래프가 아님"
    muls = [n for n in graph.node if n.op_type == "Mul" and n.name.startswith("negpip_mul")]
    assert muls, "negpip_mul 노드가 없음"
    new_nodes, cache, drop, rewired = [], {}, set(), 0
    for mu in muls:
        tname, mname = mu.input
        # 부호 쪽은 negpip_mask 그대로이거나 그 Cast 하나여야 한다
        mp = producer.get(mname)
        assert mname == mask_name or (mp is not None and mp.op_type == "Cast" and mp.input[0] == mask_name), f"{mu.name}: 부호 입력이 예상과 다름"
        if mp is not None:
            drop.add(mp.name)
        vt = value_tensor(graph, producer, ctx_name, tname, new_nodes, cache)
        for c in consumers.get(mu.output[0], []):
            for k, t in enumerate(c.input):
                if t == mu.output[0]:
                    c.input[k] = vt
                    rewired += 1
        assert not any(o.name == mu.output[0] for o in graph.output)
        drop.add(mu.name)
    first = min(i for i, n in enumerate(graph.node) if n.name in drop)
    insert_before(graph, first, new_nodes)
    kept = [n for n in graph.node if n.name not in drop]
    assert not any(mask_name in n.input for n in kept), "negpip_mask를 읽는 노드가 남음"
    del graph.node[:]
    graph.node.extend(kept)
    ins = [i for i in graph.input if i.name != mask_name]
    del graph.input[:]
    graph.input.extend(ins)
    add_value_input(graph, ctx_in)
    return len(drop), rewired


def copy_side_files(src, out):
    for e in SIDE_FILES:
        if os.path.exists(src + e) and os.path.abspath(src + e) != os.path.abspath(out + e):
            shutil.copy(src + e, out + e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", help="양자화된 DiT .onnx (NegPip 입력이 없는 그래프)")
    p.add_argument("--out", help="출력 .onnx (새 파일명 — immutable 캐시)")
    p.add_argument("--context-input", default="context")
    p.add_argument("--fuse-meta", default=None, dest="fuse_meta",
                   help="fuse_attention.py가 남긴 .fuse_meta.json 경로. "
                        "기본: <src>.fuse_meta.json. 있으면 메타 기반 식별, "
                        "없으면 Softmax 앵커 폴백(비-fuse 모델).")
    p.add_argument("--graph-only", action="store_true", dest="graph_only",
                   help="샤딩이 끝난 그래프용: 외부 가중치를 읽지 않고 그래프만 고쳐 저장한다 "
                        "(가중치 참조는 그대로, <src>.manifest.json은 <out>.manifest.json으로 복사).")
    p.add_argument("--from-mask", action="store_true", dest="from_mask",
                   help="옛 형태(부호 입력 negpip_mask)의 그래프들을 새 형태(context_v)로 바꾼다 — 그래프만. --out-dir와 그래프 목록을 준다.")
    p.add_argument("--out-dir", dest="out_dir", help="--from-mask: 바꾼 그래프(같은 파일 이름)와 곁파일을 둘 폴더")
    p.add_argument("--mask-name", default="negpip_mask", help="--from-mask: 옛 부호 입력의 이름")
    p.add_argument("graphs", nargs="*", help="--from-mask: 옛 형태의 그래프들")
    args = p.parse_args()

    print(f"[add_negpip {SCRIPT_VERSION}]{' graph-only' if args.graph_only else ''}{' from-mask' if args.from_mask else ''}")

    if args.from_mask:
        assert args.out_dir and args.graphs, "--from-mask에는 --out-dir와 그래프 목록이 필요"
        os.makedirs(args.out_dir, exist_ok=True)
        for src in args.graphs:
            model = onnx.load(src, load_external_data=False)
            dropped, rewired = convert_from_mask(model.graph, args.context_input, args.mask_name)
            out = os.path.join(args.out_dir, os.path.basename(src))
            assert os.path.abspath(out) != os.path.abspath(src), "같은 파일에 덮어쓰지 않는다"
            onnx.save_model(model, out)
            copy_side_files(src, out)
            print(f"[convert] {os.path.basename(src)}: 노드 {dropped}개 제거, 소비자 {rewired}곳을 {VALUE_INPUT} 쪽으로")
        return

    assert args.src and args.out, "--src, --out 필요"
    print(f"[load] {args.src}")
    model = onnx.load(args.src, load_external_data=not args.graph_only)
    graph = model.graph
    init_names = {i.name for i in graph.initializer}
    init_names |= {n.output[0] for n in graph.node if n.op_type == "Constant"}
    init_shapes = {i.name: tuple(i.dims) for i in graph.initializer}
    producer, consumers = build_maps(graph)

    # context 입력 확인 + 시퀀스 길이/차원
    ctx_in = next((i for i in graph.input if i.name == args.context_input), None)
    assert ctx_in is not None, f"입력 '{args.context_input}' 없음"
    dims = [d.dim_value for d in ctx_in.type.tensor_type.shape.dim]
    ctx_len, ctx_dim = dims[1], dims[2]
    ctx_dtype = ctx_in.type.tensor_type.elem_type
    print(f"[ctx] {args.context_input}: len={ctx_len}, dim={ctx_dim}, "
          f"dtype={TensorProto.DataType.Name(ctx_dtype)}")

    # ── 식별: 메타 우선, 실패 시 Softmax 앵커 폴백 ──
    meta_path = args.fuse_meta or (args.src + ".fuse_meta.json")
    v_nodes, k_nodes = identify_via_meta(graph, meta_path, init_names, init_shapes)
    if v_nodes is None:
        print("[identify] 메타 없음/불일치 → Softmax 앵커 폴백 (비-fuse 모델 경로)")
        v_nodes, k_nodes = identify_via_softmax(
            graph, init_names, init_shapes, args.context_input, ctx_dim)
    else:
        print("[identify] 메타 기반 식별 사용 (fuse된 모델)")
    assert len(v_nodes) == len(k_nodes), "k/v 개수 불일치"

    # ── 삽입: v_proj가 읽는 활성 텐서를 context_v에서 만든 것으로 ──
    v_inputs = sorted({n.input[0] for n in v_nodes})
    print(f"[rewire] v_proj 활성 텐서 종류: {len(v_inputs)}")
    new_nodes, cache = [], {}
    for tname in v_inputs:
        vt = value_tensor(graph, producer, args.context_input, tname, new_nodes, cache)
        for n in v_nodes:
            if n.input[0] == tname:
                n.input[0] = vt
    add_value_input(graph, ctx_in)
    # 위상 순서 유지: 새 노드들을 첫 v_proj 노드 앞에 삽입
    first_v_idx = min(i for i, n in enumerate(graph.node) if n in v_nodes)
    insert_before(graph, first_v_idx, new_nodes)
    print(f"[insert] 입력 {VALUE_INPUT} + 노드 {len(new_nodes)}개 추가, v_proj {len(v_nodes)}개 재배선")

    if args.graph_only:
        # 외부 가중치는 메모리에 없다(참조만) → 그래프만 저장. 같은 샤드를 쓰므로 샤드 목록도 새 이름으로 복사
        onnx.save_model(model, args.out)
        print(f"[save] 그래프만 저장: {args.out}")
        src_man = args.src + ".manifest.json"
        if os.path.exists(src_man):
            shutil.copy(src_man, args.out + ".manifest.json")
            print(f"[copy] 샤드 manifest → {os.path.basename(args.out)}.manifest.json")
        return

    # ── 저장 (quantize_dit와 동일한 크기 기준) ──
    approx = sum(len(i.raw_data) for i in graph.initializer if i.HasField("raw_data"))
    print(f"[save] 예상 크기 {approx / 2**30:.2f} GiB")
    if approx < 1.8 * 2**30:
        onnx.save_model(model, args.out)
        print(f"[save] 단일 파일 저장: {args.out}")
    else:
        data_name = os.path.basename(args.out) + ".data"
        onnx.save_model(model, args.out, save_as_external_data=True,
                        all_tensors_to_one_file=True, location=data_name,
                        size_threshold=1024)
        print(f"[save] external data 저장: {args.out} + {data_name}")
    print("[done] 다음 단계: shard_onnx_data.py로 샤딩 (새 파일명 필수)")


if __name__ == "__main__":
    main()

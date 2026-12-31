#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_models.py — model-list.yml → web/js/config.js 정적 주입기.

대상 파일의 마커 사이를 yml 내용으로 교체한다. 결과는 정적 파일
(런타임 fetch 없음). 마커 밖 코드(custom 항목 등)는 건드리지 않는다.

사용법:
  python gen_models.py model-list.yml web/js/config.js
  python gen_models.py model-list.yml web/js/config.js --check   # 변경 미적용, 보고만
  python gen_models.py my-list.yml web/js/config.js --out my-config.js
      # web/js/config.js는 틀로만 읽고 결과를 다른 파일에 쓴다 (레포의 config.js를 건드리지 않고 배포용 구성을 만들 때)

config.js 모드 (대상이 .js) — 배포별 차이는 이 파일 하나로 모인다:
  PATH_DEFAULTS:START..END     — PATHS 객체
  MODELS:START..END            — MODELS 맵 항목 (custom은 마커 밖이라 보존)
  SITE_DEFAULTS:START..END     — SELECTED_MODEL, PROMPT_DEFAULTS, MODEL_SOURCES(+_TITLE), CONVERT_URL, TAG_HELPER_URL, WAKAAKA_URL
                                 (드롭다운·프롬프트 기본값·출처 링크·변환 페이지 링크·태그 도우미 링크는 페이지가 이 데이터로 그린다.
                                  convert_url이 없으면 "" → 페이지 기본값 convert/,
                                  tag_helper_url이 없으면 "" → 태그 도우미 배지 숨김,
                                  wakaaka_url이 없으면 "" → 프롬프트의 ${와일드카드} 참조를 쓰지 않음({a|b}만),
                                  sources_title이 없으면 "파인튜닝 모델 출처"(영어 화면은 "Fine-tuned model sources").
                                  label · label_suffix · sources_title은 문자열 또는 { ko: …, en: … })

레거시 html 모드 (대상이 .html, 모듈 분리 이전의 단일 index.html) 교체 대상:
  MODELS:START..END            — MODELS 맵 항목 (custom은 마커 밖이라 보존)
  MODEL_OPTIONS:START..END     — <select> option (custom은 마커 밖이라 보존)
  PATH_DEFAULTS:START..END     — PATHS 객체
  <textarea id="prompt">…</textarea>   — 긍정 프롬프트 초기값
  <textarea id="negative">…</textarea> — 부정 프롬프트 초기값
  FOOTER_SOURCES:START..END    — (있으면) 모델 출처 링크. 없으면 스킵.

파일 경로 규칙 (key + variant):
  base : out/dit/{key}_dit_dyn32_q8a4fns.onnx  / _q8a4fnLs.onnx (슬롯)
  turbo: out/dit/{key}_dit_turbo32_q8a4fns.onnx / _q8a4fnLs.onnx
"""
import argparse
import html
import re
import sys

try:
    import yaml
except ImportError:
    sys.exit("ERROR: PyYAML이 필요합니다.  pip install pyyaml")

DEFAULT_SOURCES_TITLE = {"ko": "파인튜닝 모델 출처", "en": "Fine-tuned model sources"}
VARIANT_INFIX = {"base": "dit_dyn32", "turbo": "dit_turbo32"}


def dit_paths(key, variant):
    """key+variant → (비슬롯 dit, 슬롯 ditLora) 경로."""
    infix = VARIANT_INFIX[variant]
    base = f"out/dit/{key}_{infix}_q8a4f"
    return base + "ns.onnx", base + "nLs.onnx"


def js_str(s):
    """JS 문자열 리터럴로 안전 인코딩 (큰따옴표 이스케이프)."""
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def localized(v):
    """글 → {언어: 글}. yml에는 문자열(모든 언어에 같은 글) 또는 { ko: …, en: … }로 적는다."""
    return dict(v) if isinstance(v, dict) else {"ko": str(v)}


def js_text(v):
    """언어별 글을 JS 값으로: 언어가 하나거나 글이 모두 같으면 문자열, 아니면 { ko: "…", en: "…" } (페이지는 js/i18n.js localText로 읽는다)."""
    texts = localized(v)
    if len(set(texts.values())) == 1:
        return js_str(next(iter(texts.values())))
    return "{ " + ", ".join(f"{lang}: {js_str(s)}" for lang, s in texts.items()) + " }"


def join_text(a, b):
    """언어별로 'a b'를 잇는다. 한쪽에 없는 언어는 그쪽의 한국어(없으면 첫 글)로 채운다."""
    a, b = localized(a), localized(b)
    pick = lambda t, lang: t.get(lang, t.get("ko", next(iter(t.values()))))
    return {lang: f"{pick(a, lang)} {pick(b, lang)}".strip() for lang in dict.fromkeys([*a, *b])}


def build_model_entries(cfg):
    """yml → MODELS 항목 리스트 [(model_key, dict)], option 리스트 [(key,label)]."""
    defaults = cfg.get("defaults", {})
    entries = []  # (model_key, fields_dict)
    options = []  # (model_key, label)

    for m in cfg["models"]:
        key = m["key"]
        base_label = m.get("label", key)
        variants = m.get("variants", ["base", "turbo"])
        # variants가 dict 형태({base: {...}})도, list 형태([base, turbo])도 허용
        if isinstance(variants, dict):
            variant_names = list(variants.keys())
        else:
            variant_names = list(variants)
        overrides = m.get("overrides", {}) or {}

        for variant in variant_names:
            if variant not in VARIANT_INFIX:
                sys.exit(f"ERROR: 알 수 없는 variant '{variant}' (key={key})")
            d = dict(defaults.get(variant, {}))  # variant 기본값 복사
            ov = dict(overrides.get(variant, {}) or {})
            d.update(ov)  # override 적용

            model_key = f"{key}_{variant}"
            suffix = d.get("label_suffix", "")
            # turbo는 모델명에 '+Turbo'를 붙여 base와 구분 (override label이 있으면 존중)
            if "label" in ov:
                label_core = ov["label"]
            elif variant == "turbo":
                label_core = {lang: s + "+Turbo" for lang, s in localized(base_label).items()}
            else:
                label_core = base_label
            label = join_text(label_core, suffix)

            dit, dit_lora = dit_paths(key, variant)
            # 경로 직접 지정(override) 허용
            dit = d.get("dit", dit)
            dit_lora = d.get("ditLora", dit_lora)

            fields = {
                "label": label,
                "dit": dit,
                "ditLora": dit_lora,
                "steps": d.get("steps", 8),
                "cfg": d.get("cfg", 1.0),
                "sampler": d.get("sampler", "euler"),
                "scheduler": d.get("scheduler", "simple"),
            }
            # 모델별 권장 프롬프트(선택): overrides.<variant>.prompt > 모델의 prompt. 빠진 쪽은 페이지가 prompt_defaults로 채운다.
            prompt = ov.get("prompt") or m.get("prompt") or {}
            for k in ("positive", "negative"):
                if k in prompt:
                    fields[k] = prompt[k]
            entries.append((model_key, fields))
            options.append((model_key, label))

    return entries, options


HTML_INDENT = "      "  # index.html <script> 안 최상위 들여쓰기 (레거시 html 모드)


def render_models_js(entries, base=HTML_INDENT):
    lines = []
    for mk, f in entries:
        lines.append(f"{base}  {mk}: {{")
        lines.append(f"{base}    label: {js_text(f['label'])},")
        lines.append(f"{base}    dit: {js_str(f['dit'])},")
        lines.append(f"{base}    ditLora: {js_str(f['ditLora'])},")
        lines.append(f"{base}    steps: {f['steps']},")
        lines.append(f"{base}    cfg: {float(f['cfg'])},")
        lines.append(f"{base}    sampler: {js_str(f['sampler'])},")
        lines.append(f"{base}    scheduler: {js_str(f['scheduler'])},")
        for k in ("positive", "negative"):
            if k in f:
                lines.append(f"{base}    {k}: {js_str(f[k])},")
        lines.append(f"{base}  }},")
    return "\n".join(lines)


def render_options_html(options, selected):
    lines = []
    for mk, label in options:
        sel = " selected" if mk == selected else ""
        lines.append(f'                <option value="{mk}"{sel}>{html.escape(localized(label).get('ko', ''))}</option>')
    return "\n".join(lines)


def render_paths_js(paths, base=HTML_INDENT):
    lines = [f"{base}const PATHS = {{"]
    # pixel_head(선택): 픽셀 헤드 디코드용 헤드 파일(export_pixel_head.py). 없으면 그 옵션은 VAE로 디코드한다.
    # pixel_head_detile(선택): 얼룩을 줄인 헤드(실험). 없으면 고급 옵션에 그 항목이 나오지 않는다.
    for k, js in (("te", "te"), ("adapter", "adapter"), ("vae", "vae"), ("pixel_head", "pixelHead"), ("pixel_head_detile", "pixelHeadDetile")):
        if k in paths:
            lines.append(f"{base}  {js}: {js_str(paths[k])},")
    # packed(선택): 다운로드용 압축본(<파일>.pack.bin, pack_weights.py)을 올려 둔 항목 이름들. 페이지가 먼저 받고, 못 쓰면 원본을 받는다.
    packed = paths.get("packed") or []
    if bad := [k for k in packed if k not in ("te", "adapter", "vae") or k not in paths]:
        sys.exit(f"ERROR: paths.packed에는 paths에 적은 te · adapter · vae만 쓸 수 있습니다: {', '.join(map(str, bad))}")
    if packed:
        lines.append(f"{base}  packed: [{', '.join(js_str(paths[k]) for k in packed)}], // 압축본(<파일>.pack.bin)이 있는 가중치")
    # snapref_adapter · snapref_encoder(선택, 둘 다 있어야 한다): 참조 이미지(SnapRef) — 어댑터 자산의 접두(<접두>.json / .tgt.bin / .ref.bin)와
    # VAE 인코더의 접두(<접두>_front.onnx / _back.onnx / .onnx.data). export/snapref/build_snapref.py가 만든다. 없으면 페이지에 참조 이미지 묶음이 나오지 않는다.
    sa, se = paths.get("snapref_adapter"), paths.get("snapref_encoder")
    if bool(sa) != bool(se):
        sys.exit("ERROR: paths.snapref_adapter와 paths.snapref_encoder는 둘 다 적거나 둘 다 빼야 합니다.")
    if sa:
        lines.append(f"{base}  // SnapRef(참조 이미지): 어댑터 자산(<adapter>.json / .tgt.bin / .ref.bin)과 VAE 인코더(<encoder>_front.onnx / _back.onnx / .onnx.data)")
        lines.append(f"{base}  snapref: {{ adapter: {js_str(sa)}, encoder: {js_str(se)} }},")
    # mirror(선택): 큰 가중치를 두는 다른 곳(Hugging Face 저장소의 resolve 주소). 사이트와 같은 경로여야 하고, 적으면 가중치는 거기서만 받는다.
    if paths.get("mirror"):
        if not paths["mirror"].startswith("https://"):
            sys.exit("ERROR: paths.mirror는 https:// 주소여야 합니다")
        lines.append(f"{base}  mirror: {js_str(paths['mirror'].rstrip('/') + '/')}, // 큰 가중치를 받는 곳 — 이 사이트에서는 받지 않는다")
    # lllite(선택): 구도 제어(LLLite)와 전처리기 자산 폴더 — export/lllite/가 만든다. '/'로 끝낸다. 없으면 페이지에 구도 제어 묶음이 나오지 않는다.
    if paths.get("lllite"):
        lines.append(f"{base}  lllite: {js_str(paths['lllite'].rstrip('/') + '/')},")
    # objects(선택): 인페인트의 물건 선택(SAM 2.1) 자산 폴더 — export/sam/export_sam2.py가 만든다. 없으면 편집 화면에 물건 선택이 나오지 않는다.
    if paths.get("objects"):
        lines.append(f"{base}  objects: {js_str(paths['objects'].rstrip('/') + '/')},")
    lines.append(f"{base}}};")
    return "\n".join(lines)


def render_site_js(cfg, selected):
    """config.js 모드: 드롭다운 기본 선택·프롬프트 기본값·출처 링크를 데이터로 출력.
    (html 모드에선 이 값들이 option/textarea/footer HTML로 직접 들어갔다.)"""
    pd = cfg.get("prompt_defaults", {})
    lines = [f"const SELECTED_MODEL = {js_str(selected or '')};", "const PROMPT_DEFAULTS = {"]
    for k in ("positive", "negative"):
        if k in pd:
            lines.append(f"  {k}: {js_str(pd[k])},")
    lines += ["};", "const MODEL_SOURCES = ["]
    for m in cfg["models"]:
        if m.get("source"):
            lines.append(f"  {{ label: {js_text(m.get('label', m['key']))}, url: {js_str(m['source'])} }},")
    lines.append("];")
    lines.append(f"const MODEL_SOURCES_TITLE = {js_text(cfg.get('sources_title') or DEFAULT_SOURCES_TITLE)};")
    lines.append(f"const CONVERT_URL = {js_str(cfg.get('convert_url') or '')};")
    lines.append(f"const TAG_HELPER_URL = {js_str(cfg.get('tag_helper_url') or '')};")
    lines.append(f"const WAKAAKA_URL = {js_str((cfg.get('wakaaka_url') or '').rstrip('/'))};")
    # 변형별 생성 기본값 — 사용자 설정 모델(변환 결과 묶음)도 같은 값을 쓴다 (js/custom-ui.js)
    lines.append("const VARIANT_DEFAULTS = {")
    for v, d in cfg.get("defaults", {}).items():
        vals = ", ".join(
            f"{k}: {js_str(d[k]) if isinstance(d[k], str) else float(d[k]) if k == 'cfg' else d[k]}"
            for k in ("steps", "cfg", "sampler", "scheduler")
            if k in d
        )
        lines.append(f"  {v}: {{ {vals} }},")
    lines.append("};")
    return "\n".join(lines)


def render_footer_html(cfg):
    """source가 있는 모델만 출처 링크. 하나도 없으면 None(스킵)."""
    links = []
    for m in cfg["models"]:
        src = m.get("source")
        if src:
            label = m.get("label", m["key"])
            links.append(
                f'        <a href="{html.escape(src)}" target="_blank" '
                f'rel="noopener">{html.escape(localized(label).get('ko', ''))}</a>'
            )
    # source가 하나도 없으면 빈 문자열을 반환해 마커 사이를 비운다
    # (None을 반환하면 마커를 안 건드려 이전 링크가 남는 버그가 됨).
    return "\n".join(links)


def replace_marker(text, name, new_inner):
    """<!-- NAME:START ... --> ... <!-- NAME:END --> 사이 또는
    // NAME:START ... // NAME:END 사이를 교체. 둘 다 지원. 멱등."""
    # HTML 주석형: START 주석의 들여쓰기를 재사용해 END 줄 정렬
    pat_html = re.compile(
        r"([ \t]*)(<!--\s*" + re.escape(name) + r":START.*?-->)"
        r".*?"
        r"([ \t]*)(<!--\s*" + re.escape(name) + r":END\s*-->)",
        re.DOTALL,
    )
    # JS 주석형
    pat_js = re.compile(
        r"([ \t]*)(//\s*" + re.escape(name) + r":START.*?\n)"
        r".*?"
        r"([ \t]*)(//\s*" + re.escape(name) + r":END)",
        re.DOTALL,
    )

    def sub_html(mo):
        indent, start_tag, end_indent, end_tag = mo.group(1), mo.group(2), mo.group(3), mo.group(4)
        return f"{indent}{start_tag}\n{new_inner}\n{end_indent}{end_tag}"

    def sub_js(mo):
        indent, start_tag, end_indent, end_tag = mo.group(1), mo.group(2), mo.group(3), mo.group(4)
        return f"{indent}{start_tag}{new_inner}\n{end_indent}{end_tag}"

    if pat_html.search(text):
        return pat_html.sub(sub_html, text), True
    if pat_js.search(text):
        return pat_js.sub(sub_js, text), True
    return text, False


def replace_textarea(text, tid, new_inner):
    pat = re.compile(
        r'(<textarea id="' + re.escape(tid) + r'">)(.*?)(</textarea)',
        re.DOTALL,
    )
    if pat.search(text):
        return pat.sub(lambda mo: mo.group(1) + "\n" + new_inner + mo.group(3), text), True
    return text, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yml")
    ap.add_argument("html")
    ap.add_argument("--check", action="store_true", help="적용하지 않고 변경 여부만 보고")
    ap.add_argument("--out", default=None, help="결과를 이 파일에 쓴다 (대상 파일은 틀로만 읽고 그대로 둔다)")
    args = ap.parse_args()

    with open(args.yml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.html, encoding="utf-8") as f:
        text = f.read()
    orig = text

    selected = cfg.get("selected")
    entries, options = build_model_entries(cfg)

    # selected 유효성
    keys = {mk for mk, _ in entries}
    if selected and selected not in keys:
        sys.exit(f"ERROR: selected '{selected}'가 생성된 모델 key에 없음. 가능: {sorted(keys)}")

    report = []

    if args.html.endswith(".js"):
        # config.js 모드 (모듈 분리 이후): 모든 배포 구성을 JS 데이터로. HTML은 건드리지 않는다.
        text, ok = replace_marker(text, "PATH_DEFAULTS", render_paths_js(cfg.get("paths", {}), base=""))
        report.append(("PATH_DEFAULTS", ok))
        text, ok = replace_marker(text, "MODELS", render_models_js(entries, base=""))
        report.append(("MODELS", ok))
        text, ok = replace_marker(text, "SITE_DEFAULTS", render_site_js(cfg, selected))
        report.append(("SITE_DEFAULTS", ok))
        return finish(args, text, orig, report, entries, selected)

    # ── 레거시 html 모드: 단일 index.html에 직접 주입 ──
    # MODELS
    text, ok = replace_marker(text, "MODELS", render_models_js(entries))
    report.append(("MODELS", ok))
    # options
    text, ok = replace_marker(text, "MODEL_OPTIONS", render_options_html(options, selected))
    report.append(("MODEL_OPTIONS", ok))
    # PATHS
    text, ok = replace_marker(text, "PATH_DEFAULTS", render_paths_js(cfg.get("paths", {})))
    report.append(("PATH_DEFAULTS", ok))
    # textarea
    pd = cfg.get("prompt_defaults", {})
    if "positive" in pd:
        text, ok = replace_textarea(text, "prompt", pd["positive"])
        report.append(("textarea#prompt", ok))
    if "negative" in pd:
        text, ok = replace_textarea(text, "negative", pd["negative"])
        report.append(("textarea#negative", ok))
    # footer (옵션)
    footer = render_footer_html(cfg)
    if footer is not None:
        text, ok = replace_marker(text, "FOOTER_SOURCES", footer)
        report.append(("FOOTER_SOURCES", ok))
    return finish(args, text, orig, report, entries, selected)


def finish(args, text, orig, report, entries, selected):
    print("주입 결과:")
    for name, ok in report:
        print(f"  {'OK ' if ok else 'SKIP(마커없음)'}  {name}")
    print(f"\n생성된 모델 ({len(entries)}): {', '.join(mk for mk, _ in entries)}")
    print(f"기본 선택: {selected}")

    if args.check:
        changed = text != orig
        print(f"\n--check: 변경 {'있음' if changed else '없음'} (파일 미수정)")
        return

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"\n{args.out} 에 씀 ({args.html}는 그대로).")
    elif text != orig:
        # newline="\n": Windows 텍스트 모드의 CRLF 변환 방지
        with open(args.html, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"\n{args.html} 갱신 완료.")
    else:
        print("\n변경 없음.")


if __name__ == "__main__":
    main()

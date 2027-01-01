# /// script
# requires-python = ">=3.10"
# ///
"""영어 화면용 태그 자동완성 데이터 변환: 영어 번역 CSV → out/danbooru_tags_en_<날짜>.csv 형식.

원본: mengod-hf/danbooru-tags-kr(https://huggingface.co/datasets/mengod-hf/danbooru-tags-kr)의 한국어 설명을 영어로 번역한 CSV.
      열 이름으로 읽는다: tag, category, post_count, definition_en (나머지 열은 버린다). 태그는 Danbooru 표기 그대로(blue_hair, saber_(fate)).
라이선스: 원본 데이터셋과 같은 CC BY 4.0. 변환본을 배포할 때는 출처와 바꾼 내용(영어 번역)을 밝히고 원본의 LICENSE를 함께 둔다.

변환 결과:   tag,category,post_count,"[General] One female character appears."
  - 태그는 한국어 파일(convert-tags-kr.py의 결과)과 같게 밑줄을 공백으로 바꾸고 소괄호 앞에 역슬래시를 붙인다 — 어느 언어에서 골라도 같은 글이 들어간다.
  - 설명 앞에 카테고리 번호의 이름을 붙인다. web/workers/tag-worker.js가 맨 앞 [ ]를 분류로, "키워드:"가 없는 설명을 그대로 표시한다.
  - 워커가 줄 단위로 나누므로 설명 안의 줄바꿈은 공백으로 바꾼다.

사용:
  uv run tools/convert-tags-en.py <번역.csv> <출력.csv>
"""
import csv
import re
import sys

CATEGORIES = {"0": "General", "1": "Artist", "3": "Copyright", "4": "Character", "5": "Meta"}


def main(src: str, dst: str) -> None:
    n = no_def = bad = 0
    seen = set()
    with open(src, encoding="utf-8-sig", newline="") as fi, \
         open(dst, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo, lineterminator="\n")
        for row in csv.DictReader(fi):
            tag, pc = row["tag"], row["post_count"].strip()
            if not tag or tag in seen or not pc.isdigit():
                bad += 1
                continue
            seen.add(tag)
            definition = " ".join(row["definition_en"].split())
            if not definition:
                no_def += 1
            desc = f"[{CATEGORIES[row['category']]}] {definition}".rstrip()
            w.writerow([re.sub(r"([()])", r"\\\1", tag.replace("_", " ")), row["category"], pc, desc])
            n += 1
    print(f"written {n} rows -> {dst} (no definition: {no_def}, skipped: {bad})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])

"""교육부 '학교별 교육편제단위의 교육과정_대학' 엑셀 → 통계학과 교과목 CSV

실행:  python extract_moe.py "교육과정_대학(20260928).xlsx"
출처:  공공데이터포털 https://www.data.go.kr/data/15152060/fileData.do
원본 엑셀(약 64MB)은 저장소에 올리지 않는다. 읽는 데 몇 분 걸린다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

OUT = Path(__file__).resolve().parent / "data" / "curriculum" / "moe"

# (학교명, 학부·과명). 학부 통계학과가 있는 7곳. 다른 전공으로 넓히려면 여기를 바꾼다.
TARGETS = [
    ("서울대학교", "통계학과"), ("연세대학교", "응용통계학과"), ("고려대학교", "통계학과"),
    ("성균관대학교", "통계학과"), ("중앙대학교", "응용통계학과"),
    ("한국외국어대학교", "통계학과"), ("서울시립대학교", "통계학과"),
]


def clean_name(name: str) -> str:
    """'데이터마이닝(STA4103)' → '데이터마이닝'. 로마 숫자는 영문 I 로 통일."""
    name = re.sub(r"\s*\([A-Z]{3}\d{4}\)\s*$", "", str(name).strip())
    name = name.removeprefix("비대면-")          # 같은 과목의 비대면 분반
    return name.replace("Ⅱ", "II").replace("Ⅰ", "I")


def read_sheet(path: str) -> pd.DataFrame:
    rows = openpyxl.load_workbook(path, read_only=True).active.iter_rows(values_only=True)
    for header in rows:                       # 앞의 안내문을 건너뛰고 열 이름 행을 찾는다
        if "학교명" in header:
            break
    return pd.DataFrame(rows, columns=[str(c).strip() for c in header])


def main(path: str) -> None:
    data = read_sheet(path)
    OUT.mkdir(parents=True, exist_ok=True)
    for school, dept in TARGETS:
        g = data[(data["학교명"] == school) & (data["학부·과(전공)명"] == dept)]
        if g.empty:
            raise SystemExit(f"{school} {dept} 를 찾지 못했습니다. 학교명 표기를 확인하세요.")
        out = pd.DataFrame({
            "학교명": school, "전공명": dept, "과목명": g["교육과정"].map(clean_name),
            "이수구분": g["이수구분"], "학점": g["학점"], "교과목해설": g["교과목해설"],
            "학년도": g["조사년도"],
        }).drop_duplicates("과목명")
        out.to_csv(OUT / f"{school}.csv", index=False, encoding="utf-8-sig")
        print(f"{school} {dept}: {len(out)}과목, 해설 있음 {out['교과목해설'].notna().sum()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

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

OUT = Path(__file__).resolve().parent / "data_multi" / "curriculum" / "moe"

# 대상: 학부·과명에 '통계'가 있는 대학. 한 대학의 여러 학과·주야는 합친다.
KEYWORD = "통계"
MIN_COURSES = 10      # 교육과정이 거의 입력되지 않은 곳은 뺀다 (분모만 키운다)


def clean_name(name: str) -> str:
    """'데이터마이닝(STA4103)' → '데이터마이닝'. 로마 숫자는 영문 I 로 통일."""
    name = re.sub(r"\s*\([A-Z]{2,5}\d{3,5}\)\s*$", "", str(name).strip())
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
    g = data[(data["학교구분"] == "대학") & data["학부·과(전공)명"].str.contains(KEYWORD)]
    out = pd.DataFrame({
        "학교명": g["학교명"], "전공명": g["학부·과(전공)명"], "과목명": g["교육과정"].map(clean_name),
        "이수구분": g["이수구분"], "학점": g["학점"], "교과목해설": g["교과목해설"], "학년도": g["조사년도"],
    })
    # 같은 대학의 같은 과목은 한 행. 해설이 있는 행을 남긴다
    out = out.sort_values(["학교명", "과목명", "교과목해설"], na_position="last").drop_duplicates(["학교명", "과목명"])
    size = out.groupby("학교명").size()
    small = size[size < MIN_COURSES]
    out = out[~out["학교명"].isin(small.index)]
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "통계학.csv", index=False, encoding="utf-8-sig")
    print(f"대학 {out['학교명'].nunique()}곳, {len(out)}행, 해설 있는 행 {out['교과목해설'].notna().sum()}")
    print(f"과목 {MIN_COURSES}개 미만이라 제외: {small.to_dict()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

"""대학별 교육과정 CSV → 표준 과목별 개설 비율 (통계학 시범)

실행:  python build_curriculum.py           # 기준 0.5, 교육부 자료
       python build_curriculum.py 0.7
       python build_curriculum.py 0.5 raw   # 직접 모은 자료로 (대조용)

입력:  data_multi/curriculum/moe/*.csv        교육부 자료 (extract_moe.py)
       data_multi/curriculum/raw/*.csv        직접 모은 자료
       data_multi/curriculum/subject_map.csv  원과목명 → 표준과목 (사람이 검토·수정한다. 표준과목이 비면 제외)
출력:  data_multi/curriculum/common_stat.csv (raw 는 common_stat_manual.csv)

개설 비율 = 그 표준 과목을 여는 대학 수 / 통계학과 자료가 있는 대학 수.
같은 대학의 '수리통계학 1·2' 는 한 번만 센다.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent / "data_multi" / "curriculum"


def load(source: str = "moe") -> pd.DataFrame:
    courses = pd.concat([pd.read_csv(f) for f in sorted((BASE / source).glob("*.csv"))], ignore_index=True)
    mapping = pd.read_csv(BASE / "subject_map.csv", keep_default_na=False)
    merged = courses.merge(mapping, how="left", left_on="과목명", right_on="원과목명")
    missing = sorted(merged.loc[merged["원과목명"].isna(), "과목명"].unique())
    if missing:
        raise SystemExit(f"subject_map.csv 에 없는 과목 {len(missing)}개: {missing}")
    return merged


def coverage(df: pd.DataFrame, key: str = "표준과목") -> pd.DataFrame:
    total = df["학교명"].nunique()
    rows = []
    for name, g in df[df[key] != ""].groupby(key):
        schools = sorted(g["학교명"].unique())
        rows.append({"표준과목": name, "대학수": len(schools), "비율": round(len(schools) / total, 2),
                     "대학": "|".join(schools), "원과목명": "|".join(sorted(g["과목명"].unique()))})
    return pd.DataFrame(rows).sort_values(["대학수", "표준과목"], ascending=[False, True], ignore_index=True)


def main(threshold: float = 0.5, source: str = "moe") -> None:
    df = load(source)
    total = df["학교명"].nunique()
    table = coverage(df)
    table["공통"] = table["대학수"] >= math.ceil(threshold * total)
    table.to_csv(BASE / ("common_stat.csv" if source == "moe" else "common_stat_manual.csv"), index=False, encoding="utf-8-sig")

    exact = coverage(df, key="과목명")          # 비교용: 이름이 글자까지 같아야 같은 과목으로 볼 때
    print(f"대학 {total}곳, 원본 {len(df)}행, 제외 {(df['표준과목'] == '').sum()}행")
    print("\n기준  필요 대학 수 | 공통 과목: 이름 맞추기 전 → 후")
    for t in (0.3, 0.5, 0.7):
        need = math.ceil(t * total)
        print(f"{t:<5} {need}곳 이상      | {(exact['대학수'] >= need).sum():>3} → {(table['대학수'] >= need).sum()}")
    print(f"\n기준 {threshold} 의 공통 과목")
    for _, r in table[table["공통"]].iterrows():
        print(f"  {r['대학수']}/{total}  {r['표준과목']}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.5, sys.argv[2] if len(sys.argv) > 2 else "moe")

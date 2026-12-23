"""교육부 자료 → 표준 학과별 공통 과목 (10곳 이상의 대학에 있는 학과)

실행:  python build_major_subjects.py "교육과정_대학(20260928).xlsx"
출력:  data_multi/curriculum/major_map.csv        학교들이 적은 학과 이름 → 표준학과와 근거 (없을 때만 만든다. 직접 고쳐도 됨)
       data_multi/curriculum/major_pairs.csv      이름이 비슷한 표준학과끼리 합칠지 판단한 근거
       data_multi/curriculum/common_by_major.csv  표준학과별 공통 과목 → build_majors_multi.py 의 입력

통계학과는 과목 묶음을 따로 검토한 common_stat.csv 를 그대로 쓴다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from extract_moe import clean_name, read_sheet
from map_subjects import normalize

CUR = Path(__file__).resolve().parent / "data_multi" / "curriculum"
MIN_SCHOOLS = 10        # 이 수 이상의 대학에 있는 학과만
MIN_COURSES = 10        # 학교-학과의 교과목이 이보다 적으면 입력이 덜 된 것으로 보고 뺀다
MIN_RATIO, MIN_KEEP, MAX_KEEP = 0.2, 20, 60   # 개설 비율 0.2 이상. 모자라면 상위 20개(2곳 이상), 최대 60개

NOT_MAJOR = r"^(기타모집단위|자유전공|자율전공|교양|교직)"
NOT_SUBJECT = r"인턴|현장실습|연구학점|세미나|캡스톤|capstone|졸업|채플|멘토링|진로(?:설계|탐색|상담과?취업)|전공(?:진로|탐색)|취업|학업설계|미래설계|지도교수"

UNIT = r"^.*(?:(?:학부|스쿨|대학)\s+(?=\S.*(?:전공|과)$)|학부(?=\S+전공$))"   # "○○학부 △△전공" 의 앞부분. 뒤에 전공·학과 이름이 있을 때만

# ── 이름을 표준학과로 묶는 규칙 ─────────────────────────────────────────────
# 표준학과 = 표기를 정리한 이름 그대로 MIN_SCHOOLS 곳 이상의 대학에 있는 학과.
# 겹침 = 표준학과의 대표 과목(많이 여는 순 CORE 개)을 얼마나 여는가. 많이 여는 과목일수록 크게 센다. 0~1.
CORE = 30
MIN_OVERLAP = 0.3       # 가장 가까운 표준학과와도 이보다 덜 겹치면 묶지 않는다
CLOSE = 0.1             # 1위와 이 안쪽이면 과목만으로는 구분하지 못한 것으로 보고 이름을 본다

# 이름만으로 표준학과가 되지만 뜻이 비슷해 확인이 필요한 쌍. 그 이름의 학과끼리 겹치는 만큼 상대와도 겹치면 (SAME 배 이상) 합친다.
PAIRS = {
    "AI융합학": "인공지능학", "건설시스템공학": "토목공학", "건설환경공학": "토목공학", "경찰학": "경찰행정학", "국제경영학": "경영학",
    "글로벌경영학": "경영학", "국제통상학": "무역학", "사회복지상담학": "사회복지학", "산업경영공학": "산업공학", "생활체육학": "체육학",
    "스포츠과학": "체육학", "스포츠지도학": "체육학", "시각영상디자인학": "시각디자인학", "식품생명공학": "식품공학", "영어학": "영어영문학",
    "의예": "의학", "한의예": "한의학", "호텔관광경영학": "관광경영학", "회계세무학": "회계학",
}
SAME, PAIR_MIN = 0.9, 0.2      # PAIR_MIN: 둘 다 겹침이 아주 낮으면 비율이 높아도 근거가 없다
PRE_MED = {"의예": "의학", "한의예": "한의학", "치의예": "치의학", "수의예": "수의학"}    # 예과 → 본과. 과목은 다르지만 이어지는 한 과정


def name_key(names: pd.Series) -> pd.Series:
    """표기 차이를 지운 학과 이름 (노트북 6절과 같은 규칙).

    띄어쓰기를 지우기 전에 앞의 학부 이름을 뗀다. 'AIT스쿨 컴퓨터공학과' 가 'AIT스쿨컴퓨터공학' 이 되면 묶이지 않기 때문.
    """
    s = names.str.replace(r"\(.*?\)|\[.*?\]", "", regex=True).str.strip().str.replace(UNIT, "", regex=True)
    s = s.str.replace(r"[\s·ㆍ・‧.,]", "", regex=True)
    s = s.map(lambda x: re.sub(r"(전공|과|부)$", "", x) or x)
    known = set(s)
    return s.map(lambda x: x + "학" if x + "학" in known else x)


def subject_key(name: str) -> str:
    k = normalize(name)
    return re.sub(r"(?<=..)(개론|입문|원론|총론)$", "", k)


def core(g: pd.DataFrame) -> pd.Series:
    """학과들의 대표 과목 → 비중 (합 1)."""
    c = g.groupby("key")["dep"].nunique().sort_values(ascending=False, kind="stable").head(CORE)
    return c / c.sum()


def overlap(courses: pd.DataFrame, cores: dict[str, pd.Series]) -> pd.DataFrame:
    """이름(행) × 표준학과(열) 겹침. 같은 이름의 학과가 여럿이면 평균."""
    w = pd.concat([c.rename("w").reset_index().assign(std=s) for s, c in cores.items()])
    t = courses.merge(w, on="key").groupby(["dep", "std"])["w"].sum().unstack(fill_value=0)
    deps = courses.drop_duplicates("dep").set_index("dep")["name"]
    return t.reindex(index=deps.index, columns=list(cores), fill_value=0).groupby(deps).mean()


def within(g: pd.DataFrame) -> float:
    """그 이름의 학과끼리의 겹침 — 한 곳씩 빼고 나머지의 대표 과목과 비교한 평균."""
    return float(pd.Series([core(g[g["dep"] != d]).reindex(x["key"]).sum() for d, x in g.groupby("dep")]).mean())


def merge_pairs(courses: pd.DataFrame, schools: pd.Series, over: pd.DataFrame) -> dict[str, str]:
    """PAIRS 를 판단해 major_pairs.csv 에 근거를 남기고 {이름: 대표 이름} 을 돌려준다. 대표는 대학 수가 많은 이름."""
    rows, parent = [], {}
    for a, b in PAIRS.items():
        own, other = within(courses[courses["name"] == a]), over.loc[a, b]
        same = other >= PAIR_MIN and other / own >= SAME
        why = ("예과와 본과로 이어지는 한 과정" if a in PRE_MED else "겹침이 너무 낮아 판단할 근거가 없음" if other < PAIR_MIN
               else "자기들끼리만큼 상대와도 겹침" if same else "자기들끼리보다 덜 겹침")
        if same or a in PRE_MED:
            parent[a] = b
        rows.append((a, schools[a], b, schools[b], round(own, 2), round(other, 2), "합침" if a in parent else "따로", why))
    pd.DataFrame(rows, columns=["이름", "대학수", "상대", "상대 대학수", "자기들끼리 겹침", "상대와 겹침", "결정", "이유"]
                 ).to_csv(CUR / "major_pairs.csv", index=False, encoding="utf-8-sig")
    groups: dict[str, list[str]] = {}
    for a, b in parent.items():
        groups.setdefault(b, [b]).append(a)
    return {x: max(g, key=lambda y: schools[y]) for g in groups.values() for x in g}


def build_map(courses: pd.DataFrame) -> pd.DataFrame:
    """학과 이름 → 표준학과. 판단 근거를 함께 남긴다."""
    schools = courses.groupby("name")["학교명"].nunique()
    alone = schools[schools >= MIN_SCHOOLS].index
    by = dict(tuple(courses.groupby("name")))
    rep = merge_pairs(courses, schools, overlap(courses[courses["name"].isin(alone)], {s: core(by[s]) for s in alone}))
    std_of = {s: rep.get(s, s) for s in alone}
    merged = courses.assign(std=courses["name"].map(std_of)).dropna(subset=["std"])
    over = overlap(courses, {s: core(g) for s, g in merged.groupby("std")}).round(2)
    stem = {s: re.sub(r"(?<=..)(공학|학)$", "", s) for s in over}

    rows = []
    for name, line in over.iterrows():
        edu = name.endswith("교육")                                                # 교육 학과는 교육 학과끼리만 비교
        line = line[[s for s in over if s.endswith("교육") == edu]].sort_values(ascending=False, kind="stable")
        near = line.index[line >= round(line.iloc[0] - CLOSE, 2)]
        named = [s for s in near if stem[s] in name]
        if name in std_of:
            std, why = std_of[name], "표준학과"
        elif name in PRE_MED:
            std, why = std_of.get(PRE_MED[name], PRE_MED[name]), "예과"
        elif name.startswith("초등"):
            std, why = name, "초등은 따로"
        elif line.iloc[0] < MIN_OVERLAP:
            std, why = name, "겹침 부족"
        elif len(near) == 1:
            std, why = near[0], "과목으로 결정"
        elif named:
            std, why = named[0], "비슷해서 이름으로 결정"
        else:
            std, why = name, "비슷한 학과가 여럿"
        rows.append((name, std, schools[name], why, line.index[0], line.iloc[0], line.index[1], line.iloc[1]))
    return pd.DataFrame(rows, columns=["학과이름", "표준학과", "대학수", "근거", "가까운 학과", "겹침", "두 번째", "두 번째 겹침"])


def major_map(courses: pd.DataFrame) -> dict[str, str]:
    path = CUR / "major_map.csv"
    if not path.exists():
        build_map(courses).to_csv(path, index=False, encoding="utf-8-sig")
    return dict(pd.read_csv(path)[["학과이름", "표준학과"]].values)


def select(g: pd.DataFrame) -> pd.DataFrame:
    """한 학과의 (학교, 과목) → 공통 과목."""
    total = g["학교명"].nunique()
    t = g.groupby("key").agg(대학수=("학교명", "nunique"), 과목명=("과목", lambda s: s.mode().iloc[0])).reset_index()
    t = t[t["대학수"] >= 2].sort_values(["대학수", "key"], ascending=[False, True])
    n = max(int((t["대학수"] >= MIN_RATIO * total).sum()), MIN_KEEP)
    return t.head(min(n, MAX_KEEP)).assign(전체대학=total)


def stat_rows() -> pd.DataFrame:
    t = pd.read_csv(CUR / "common_stat.csv")
    t = t[t["공통"]]
    total = int(round((t["대학수"] / t["비율"]).median()))
    return pd.DataFrame({"표준학과": "통계학", "과목명": t["표준과목"], "대학수": t["대학수"], "전체대학": total})


def main(path: str) -> None:
    raw = read_sheet(path)
    raw = raw.dropna(subset=["교육과정"])
    size = raw.groupby(["학교명", "학부·과(전공)명"])["교육과정"].transform("nunique")
    raw = raw[size >= MIN_COURSES]
    raw = raw.assign(name=name_key(raw["학부·과(전공)명"]), 과목=raw["교육과정"].map(clean_name),
                     dep=raw["학교명"] + "|" + raw["학부·과(전공)명"])
    raw = raw[~raw["name"].str.match(NOT_MAJOR) & ~raw["과목"].str.lower().str.contains(NOT_SUBJECT)]
    raw = raw.assign(key=raw["과목"].map({n: subject_key(n) for n in raw["과목"].unique()}))
    mapping = major_map(raw[["학교명", "dep", "name", "key"]].drop_duplicates())
    raw = raw.assign(표준학과=raw["name"].map(mapping).fillna(raw["name"]))

    schools = raw.groupby("표준학과")["학교명"].nunique()
    majors = schools[schools >= MIN_SCHOOLS].index
    out = [select(g).assign(표준학과=major) for major, g in raw[raw["표준학과"].isin(majors)].groupby("표준학과")
           if major != "통계학"]
    out = pd.concat([*out, stat_rows()])[["표준학과", "과목명", "대학수", "전체대학"]]
    out.to_csv(CUR / "common_by_major.csv", index=False, encoding="utf-8-sig")
    per = out.groupby("표준학과").size()
    print(f"표준학과 {len(per)}개, 학과당 과목 수 최소 {per.min()} / 중앙값 {int(per.median())} / 최대 {per.max()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

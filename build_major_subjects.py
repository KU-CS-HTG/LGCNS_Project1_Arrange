"""교육부 자료 → 표준 학과별 공통 과목 (10곳 이상의 대학에 있는 학과)

실행:  python build_major_subjects.py "교육과정_대학(20260928).xlsx"
출력:  data_multi/curriculum/major_map.csv        학교들이 적은 학과 이름 → 표준학과 (없을 때만 만든다. 직접 고쳐도 됨)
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

UNIT = r"^.*(?:학부|스쿨|대학)\s+(?=\S.*(?:전공|과)$)"      # "○○학부 △△전공" 의 앞부분. 뒤에 전공·학과 이름이 있을 때만

# 표준학과 ← 같은 것으로 볼 이름들 (뜻이 분명한 것만)
MERGE = {
    "컴퓨터공학": "컴퓨터학 컴퓨터과학 컴퓨터정보공학 컴퓨터소프트웨어공학", "소프트웨어학": "소프트웨어공학 컴퓨터소프트웨어학 소프트웨어융합학",
    "인공지능학": "AI학 AI융합학 인공지능공학 인공지능융합학 AI소프트웨어학", "데이터사이언스학": "데이터과학 빅데이터 빅데이터융합학 AI빅데이터학 AI빅데이터융합학 빅데이터응용학",
    "통계학": "응용통계학 정보통계학 통계데이터사이언스학", "전기전자공학": "전자전기공학", "정보통신공학": "전자정보통신공학",
    "반도체공학": "반도체학 반도체시스템공학 반도체융합학 시스템반도체학 시스템반도체공학 지능형반도체학 지능형반도체공학",
    "토목공학": "건설환경공학 건설시스템공학 토목환경공학", "건축학": "건축학부건축학", "건축공학": "건축학부건축공학",
    "기계공학": "기계시스템공학 기계설계공학 기계융합공학 기계자동차공학", "산업공학": "산업경영공학 산업시스템공학",
    "화학공학": "화공생명공학 화학생명공학 생명화학공학 에너지화학공학", "신소재공학": "재료공학 고분자공학", "환경공학": "환경시스템공학 환경에너지공학",
    "식품공학": "식품생명공학", "생명과학": "생물학",
    "경영학": "경영학부경영학 글로벌경영학 국제경영학 융합경영학 기업경영학", "회계학": "회계세무학 세무회계학 세무학",
    "무역학": "국제통상학 국제무역학 글로벌무역학", "관광경영학": "호텔관광경영학 호텔경영학 호텔관광학 관광학", "부동산학": "부동산경영학",
    "행정학": "공공행정학", "경찰행정학": "경찰학 경찰법학", "소방방재학": "소방안전학 소방방재안전학",
    "사회복지학": "사회복지상담학 사회복지경영학 복지경영학", "상담심리학": "상담심리치료학 심리상담학",
    "미디어커뮤니케이션학": "신문방송학 언론정보학 미디어학",
    "시각디자인학": "시각영상디자인학 커뮤니케이션디자인학 시각정보디자인", "산업디자인학": "공업디자인학",
    "체육학": "스포츠과학 생활체육학 스포츠지도학 스포츠학 사회체육학",
    "영어영문학": "영어학", "중어중문학": "중어중국학", "일어일문학": "일본어일본학",
    "한국학": "글로벌한국학", "한국어학": "한국어문화학", "한국어교육학": "글로벌한국어학",
    "항공서비스학": "글로벌항공서비스학 항공관광학",
    "의학": "의예", "한의학": "한의예", "치의학": "치의예", "수의학": "수의예",
}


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


def major_map(keys: pd.Series) -> dict[str, str]:
    path = CUR / "major_map.csv"
    if not path.exists():
        alias = {a: std for std, names in MERGE.items() for a in names.split()}
        rows = [(k, "" if re.match(NOT_MAJOR, k) else alias.get(k, k)) for k in sorted(set(keys))]
        pd.DataFrame(rows, columns=["학과이름", "표준학과"]).to_csv(path, index=False, encoding="utf-8-sig")
    return dict(pd.read_csv(path, keep_default_na=False).values)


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
    keys = name_key(raw["학부·과(전공)명"])
    raw = raw.assign(표준학과=keys.map(major_map(keys)).fillna(keys), 과목=raw["교육과정"].map(clean_name))
    raw = raw[(raw["표준학과"] != "") & ~raw["과목"].str.lower().str.contains(NOT_SUBJECT)]
    names = {n: subject_key(n) for n in raw["과목"].unique()}
    raw = raw.assign(key=raw["과목"].map(names))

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

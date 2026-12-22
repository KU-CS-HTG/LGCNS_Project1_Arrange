"""새 과목명을 키워드 규칙으로 표준과목에 묶어 subject_map.csv 에 추가한다.

실행:  python map_subjects.py
처리가 '규칙' 또는 '그대로'인 행은 실행할 때마다 다시 만든다.
★ 손으로 고친 행은 처리를 '확인' 으로 바꿔야 유지된다. '묶음'·'제외' 로 이미 적힌 행도 유지된다.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent / "data_multi" / "curriculum"

# 역량을 가리키지 않는 과목
EXCLUDE = r"인턴|현장실습|연구학점|세미나|캡스톤|capstone|프로젝트|특강|상담|진로|취업|취[·.]?창업|창업|졸업|채플|멘토링|글쓰기|책읽기|컨설팅|논문|교과교육|교재|수학교육|논술|부트캠프|실무중심|종합설계"

# (표준과목, 정규식). 위에서부터 처음 맞는 규칙을 쓰므로 순서가 중요하다.
RULES = [
    ("최적화", r"수학적프로그래밍|선형계획|최적화(?!와통계계산)|경영과학|^o\.?r\.?개론"),
    ("데이터베이스", r"데이터베이스|database"),
    ("수리통계학", r"대표본"),
    ("통계프로그래밍외", r"클라우드|소프트웨어공학|시스템분석"),
    ("보험통계", r"보험통계|보험수리|보험수학|계리|연금수리|재무수리"),
    ("금융통계", r"금융.*(통계|시계열|데이터|데이타|자료|수리|빅데이터|파생|신용|공학)"),
    ("딥러닝", r"딥러닝|신경망"),
    ("머신러닝", r"머신러닝|기계학습|학습론|학습모형|패턴인식|강화학습"),
    ("텍스트분석", r"텍스트|자연어|자연언어"),
    ("영상분석", r"컴퓨터비전|영상|이미지"),
    ("데이터마이닝", r"데이터마이닝|데이타마이닝"),
    ("회귀분석", r"회귀|선형모[형델]|analysisoflinear"),
    ("다변량분석", r"다변량|다변수자료"),
    ("범주형자료분석", r"범주형|이산자료"),
    ("베이즈통계", r"베이즈|베이지안|bayes"),
    ("비모수통계", r"비모수"),
    ("생존분석", r"생존|수명자료|lifetime"),
    ("품질관리", r"품질|6-?시그마|신뢰[성도]"),
    ("시계열분석", r"시계열|예측방법"),
    ("실험계획법", r"실험(계획|설계)"),
    ("표본조사", r"표본|여론조사|조사방법|통계조사|사회조사|조사론|마케팅조사|마케팅리서치"),
    ("공간통계", r"공간"),
    ("네트워크자료분석", r"네트워크.*분석|연결망"),
    ("인과추론", r"인과"),
    ("확률과정", r"확률과정|확률미적분"),
    ("통계계산", r"통계계산|전산통계|시뮬|시뮬리션|모의실험|컴퓨터통계|computational"),
    ("확률론", r"확률"),
    ("수리통계학", r"수리통계|추정|검정|통계적추론|대표본|의?결정론"),
    ("바이오통계", r"바이오|생물통계|생명.*(통계|분석)|의료.*(통계|분석)|의생명통계|임상통계|헬스케어"),
    ("통계수학", r"통계.*수학|통계를위한수학"),
    ("선형대수·행렬", r"선형대수|행렬"),
    ("탐색적자료분석·시각화", r"탐색|탐사|시각화|그래픽"),
    ("통계프로그래밍", r"^r|파이[썬선]|python|sas|spss|sql|엑셀|프로그래밍|프로그램|패키지|소프트웨어|자료처리|데이터처리|컴퓨팅"),
    ("빅데이터분석", r"빅데이터|bigdata"),
    ("데이터사이언스개론", r"데이터(과학|사이언스)"),
    ("수치해석", r"수치(해석|분석)"),
    ("데이터분석", r"자료분석|데이터분석|datahandling|statisticalapplications"),
    ("통계학입문", r"^(기초|일반|응용)?통계학|^기초통계|통계학(의)?(개론|이해|소개)|통계적사고|통계로|데이터와통계학|확률및통계"),
]
NOT_INTRO = r"인구통계|국가통계|경제통계|정보통계학$|통계학사$|통계학토론"


def normalize(name: str) -> str:
    """영문 병기·괄호·학기 번호·실습 표기를 떼어 비교용 이름을 만든다."""
    k = re.sub(r"\([^()]*(\([^()]*\))?[^()]*\)", "", name)          # 괄호 (한 겹 중첩까지)
    k = re.sub(r"\s+", "", k).replace("Ⅲ", "III").replace("Ⅱ", "II").replace("Ⅰ", "I")
    k = re.sub(r"(및)(실습|실험|연습)\d?$", "", k)
    k = re.sub(r"(실습)?(III|II|I|[1-9])$", "", k)
    return re.sub(r"(및)(실습|실험|연습)$", "", k) or name


def classify(name: str) -> tuple[str, str]:
    k = normalize(name)
    low = k.lower()
    if re.search(EXCLUDE, low):
        return "", "제외"
    for standard, pattern in RULES:
        if standard == "통계학입문" and re.search(NOT_INTRO, low):
            continue
        if re.search(pattern, low):
            return (k, "그대로") if standard == "통계프로그래밍외" else (standard, "규칙")
    return k, "그대로"


def main() -> None:
    path = BASE / "subject_map.csv"
    rows = list(csv.reader(path.open(encoding="utf-8-sig")))
    header, rows = rows[0], rows[1:]
    rows = [r for r in rows if r[2] not in ("규칙", "그대로")]      # 자동으로 만든 행은 현재 규칙으로 다시 만든다
    have = {r[0] for r in rows}
    used = set()
    for folder in ("moe", "raw"):
        for f in sorted((BASE / folder).glob("*.csv")):
            used |= set(pd.read_csv(f)["과목명"])
    added = [[n, *classify(n)] for n in sorted(used - have)]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([header, *rows, *added])
    kinds = [r[2] for r in added]
    print(f"유지 {len(rows)}개, 자동 {len(added)}개: 규칙 {kinds.count('규칙')}, 그대로 {kinds.count('그대로')}, 제외 {kinds.count('제외')}")


if __name__ == "__main__":
    main()

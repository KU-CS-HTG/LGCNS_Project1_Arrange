"""대학별 통계학 교육과정 수집 → data_multi/curriculum/raw/{대학}_{수집일}.csv

실행:  python collect_curriculum.py            (5개 대학 전부)
       python collect_curriculum.py 연세대       (지정한 대학만)

페이지 구조가 바뀌면 해당 대학 함수만 고치면 된다. 같은 날 다시 실행하면 파일을 덮어쓴다.
학년도는 페이지에 표시되지 않아 비워 둔다. 캠퍼스는 한국외대만 페이지에서 확인했고 나머지는 '서울'로 적었다.
"""
from __future__ import annotations

import csv
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

OUT = Path(__file__).resolve().parent / "data_multi" / "curriculum" / "raw"
HEADERS = {"User-Agent": "curriculum-research/0.1"}
COLUMNS = ["학교명", "캠퍼스", "전공명", "과목명", "학수번호", "이수구분", "학년도", "수집일", "출처URL"]

SNU = ("https://stat.snu.ac.kr/%EA%B5%90%EA%B3%BC%EA%B3%BC%EC%A0%95/%ED%95%99%EC%82%AC%EA%B3%BC%EC%A0%95/"
       "%EA%B5%90%EA%B3%BC%EB%AA%A9-%EA%B0%9C%EC%9A%94/%EC%A0%84%EA%B3%B5%EA%B3%BC%EB%AA%A9/")
YONSEI = "https://stat.yonsei.ac.kr/stat/education/process.do"
SKKU = "https://stat.skku.edu/stat/under/under_intro.do"
CAU = "https://stat.cau.ac.kr/undergraduate/undergraduate1_2"
HUFS = "https://stat.hufs.ac.kr/stat/2443/subview.do"


def soup(url: str) -> BeautifulSoup:
    """연결이 끊기면 잠시 기다려 최대 3번 시도한다."""
    for attempt in (1, 2, 3):
        try:
            res = requests.get(url, headers=HEADERS, timeout=20)
            break
        except requests.ConnectionError:
            if attempt == 3:
                raise
            time.sleep(3 * attempt)
    res.raise_for_status()
    time.sleep(0.5)
    return BeautifulSoup(res.content, "html.parser")


def clean(s: str) -> str:
    return " ".join(s.replace("\xa0", " ").split())


def table(page: BeautifulSoup) -> list[list[str]]:
    return [[clean(c.get_text(" ")) for c in tr.find_all(["td", "th"])] for tr in page.select("table tr")]


# 각 함수는 (과목명, 학수번호, 이수구분) 목록을 돌려준다
def snu():
    out = []
    for item in soup(SNU).select(".elementor-accordion-item"):
        name = clean(item.select_one(".elementor-accordion-title").get_text())
        info = clean(item.select_one(".elementor-tab-content").get_text(" "))
        m = re.search(r"교과목 구분 : (\S+).*?교과목 번호 : (\S+)", info)
        if m:
            out.append((name, m[2], m[1]))
    return out


def yonsei():
    return [(r[2], r[1], "") for r in table(soup(YONSEI)) if len(r) >= 3 and r[1].startswith("STA")]


def skku():
    """목록이 30건씩 나뉜다. 타 학과 인정 과목과 대학원 전용 과목이 섞여 있어, 학과 코드(STA)의 학부 과목만 남긴다."""
    out, offset = [], 0
    while True:
        rows = [r for r in table(soup(f"{SKKU}?pager.offset={offset}&lang=All")) if len(r) >= 6 and r[0] != "학수번호"]
        out += [(r[1], r[0], r[4]) for r in rows if r[0].startswith("STA") and r[5].startswith("학사")]
        if len(rows) < 30:
            return out
        offset += 30


def cau():
    return [(r[1], r[0], r[4]) for r in table(soup(CAU)) if len(r) == 5 and r[0] != "교과목 코드"]


def hufs():
    """폐지 과목은 빼고, '(신설)' 표시는 지운다."""
    return [(re.sub(r"\s*\(신설\)", "", r[0]), "", r[2]) for r in table(soup(HUFS))
            if len(r) >= 7 and r[0] != "교과목명" and "(폐지)" not in r[0]]


SCHOOLS = {  # 짧은 이름: (학교명, 캠퍼스, 전공명, 함수, URL)
    "서울대": ("서울대학교", "서울", "통계학과", snu, SNU),
    "연세대": ("연세대학교", "서울", "응용통계학과", yonsei, YONSEI),
    "성균관대": ("성균관대학교", "서울", "통계학과", skku, SKKU),
    "중앙대": ("중앙대학교", "서울", "응용통계학과", cau, CAU),
    "한국외대": ("한국외국어대학교", "글로벌", "통계학과", hufs, HUFS),
}


def main(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for short in names:
        school, campus, major, fetch, url = SCHOOLS[short]
        courses = list({c[0]: c for c in fetch()}.values())        # 과목명 기준 중복 제거
        if not courses:
            raise RuntimeError(f"{short}: 과목이 0개. 페이지 구조가 바뀌었는지 확인")
        path = OUT / f"{short}_{today:%Y%m%d}.csv"
        with path.open("w", encoding="utf-8-sig", newline="")   # 엑셀에서 한글이 깨지지 않게 as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows([school, campus, major, name, code, kind, "", today.isoformat(), url]
                        for name, code, kind in courses)
        print(f"{short}: {len(courses)}과목 → {path.name}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SCHOOLS))

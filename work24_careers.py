"""고용24 공채속보 수집기 (공식 오픈API). lg_careers.py 의 대기업 확장판.

준비:  .env 에 WORK24_API_KEY=발급받은키   (키는 커밋하거나 공유하지 않는다)
실행:  python work24_careers.py count      # 기업 구분별 공고 수만 확인
       python work24_careers.py sample     # 대기업 공고 5건만 받아 본문이 충분한지 확인
       python work24_careers.py            # 대기업 공고 전체
       python work24_careers.py 10 40 50   # 기업 구분을 골라 전체 (10 대기업, 40 중견기업, 50 외국계기업)
       python work24_careers.py stats      # 가장 최근에 받은 전체 파일의 분야 분포
출력:  data_multi/work24/{sample|raw}_{YYYYMMDD}.json   API 응답을 그대로 옮긴 원본
명세:  고용24 > OPEN-API > 채용정보 > 3. 공채속보 (목록 210L21, 상세 210D21)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data_multi" / "work24"
API = "https://www.work24.go.kr/cm/openApi/call/wk/callOpenApiSvcInfo"
COMPANY_TYPES = {"10": "대기업", "20": "공기업", "30": "공공기관", "40": "중견기업", "50": "외국계기업"}   # coClcd
PAGE_SIZE = 100
DELAY = 0.5                   # 요청 사이 간격(초)


def call(service: str, **params) -> ET.Element:
    """API 1회 호출. 인증키가 URL 에 들어가므로, 오류 메시지에 URL 을 절대 출력하지 않는다."""
    key = os.getenv("WORK24_API_KEY", "").strip()
    if not key:
        raise SystemExit(".env 에 WORK24_API_KEY 가 없습니다.")
    for attempt in (1, 2, 3):
        try:
            res = requests.get(API + service + ".do", timeout=30,
                               params={"authKey": key, "returnType": "XML", **params})
            break
        except requests.RequestException as e:
            if attempt == 3:
                raise SystemExit(f"고용24 연결 실패: {type(e).__name__}") from None
            time.sleep(2 * attempt)
    time.sleep(DELAY)
    if res.status_code != 200:
        raise SystemExit(f"고용24 응답 오류: HTTP {res.status_code}")
    try:
        root = ET.fromstring(res.content)
    except ET.ParseError:
        raise SystemExit("고용24 응답이 XML 이 아닙니다. 잠시 뒤 다시 시도하세요.") from None
    error = root.findtext(".//error") or root.findtext(".//message")
    if error:
        raise SystemExit(f"고용24 오류: {error.replace(key, '***')}")
    return root


def fields(node: ET.Element) -> dict[str, str]:
    """바로 아래의 값 태그만 dict 로."""
    return {c.tag: (c.text or "").strip() for c in node if len(c) == 0}


def count() -> None:
    for code, name in COMPANY_TYPES.items():
        totals = [int(call("210L21", callTp="L", startPage=1, display=1, coClcd=code, **extra).findtext(".//total") or 0)
                  for extra in ({}, {"empWantedCareerCd": "30"})]
        print(f"{code} {name}: 전체 {totals[0]}건, 신입 {totals[1]}건")


def fetch_list(codes: list[str], limit: int | None = None) -> list[dict]:
    rows, page = [], 1
    while True:
        root = call("210L21", callTp="L", startPage=page, display=min(limit or PAGE_SIZE, PAGE_SIZE), coClcd="|".join(codes))
        batch = [fields(n) for n in root.iter("dhsOpenEmpInfo")]
        rows += batch
        total = int(root.findtext(".//total") or 0)
        if limit or not batch or len(rows) >= total:
            print(f"목록: 전체 {total}건 중 {len(rows)}건 받음")
            break
        page += 1
    return list({r["empSeqno"]: r for r in rows if r.get("empSeqno")}.values())


def fetch_detail(seq: str) -> dict:
    root = call("210D21", callTp="D", empSeqno=seq, empSelfintroOfferYn="N", empSelsOfferYn="N")
    return {**fields(root), "empSeqno": seq,
            "jobs": [fields(n) for n in root.iter("empJobsListInfo")],
            "recruits": [fields(n) for n in root.iter("empRecrListInfo")]}


# LG 공고에 부족했던 분야가 채워지는지 보는 대략적인 키워드
FIELDS = {
    "IT·데이터": r"개발자|소프트웨어|프로그래밍|데이터|서버|클라우드|\bAI\b|인공지능|JAVA|Python", "기계·설비": r"기계|설비|금형|CAD",
    "전기·전자·반도체": r"전기|전자|회로|반도체", "화학·소재": r"화학|소재|고분자|배터리|이차전지",
    "품질": r"품질|\bQA\b|\bQC\b", "안전·환경": r"안전관리|산업안전|환경안전|환경관리|\bEHS\b|소방",
    "건축·토목·공조": r"건축|토목|시공|공조|HVAC", "물류·구매·무역": r"물류|구매|무역|수출|\bSCM\b|공급망",
    "의약·바이오": r"의약|제약|바이오|임상|약사|생명과학", "간호·보건": r"간호|보건", "식품·화장품": r"식품|화장품|영양사|조리",
    "디자인": r"디자인|디자이너", "홍보·콘텐츠": r"홍보|콘텐츠|광고|영상", "법무·특허": r"법무|법률|특허",
    "회계·재무·금융": r"회계|재무|세무|자금|금융|증권", "인사·총무": r"인사|총무|노무", "영업·마케팅": r"영업|마케팅",
}


def stats() -> None:
    files = sorted(OUT.glob("raw_*.json"))
    if not files:
        raise SystemExit("받은 전체 파일이 없습니다. python work24_careers.py 10 40 을 먼저 실행하세요.")
    notices = json.loads(files[-1].read_text(encoding="utf-8"))
    recruits = [(n, r) for n in notices for r in n["recruits"]]
    text = [" ".join([n.get("empWantedTitle", ""), r.get("empRecrNm", ""), r.get("jobCont", ""), r.get("sptCertEtc", "")])
            for n, r in recruits]
    print(f"{files[-1].name}: 공고 {len(notices)}건, 회사 {len({n.get('empBusiNm') for n in notices})}곳, 모집부문 {len(recruits)}개")
    print(f"직무설명 30자 이상 {sum(len(r.get('jobCont', '')) >= 30 for _, r in recruits)}개")
    print("기업 구분:", dict(Counter(n.get("coClcdNm") for n in notices)))
    print("경력 구분:", dict(Counter(r.get("empWantedCareerNm") for _, r in recruits).most_common(8)))
    print("많은 회사:", ", ".join(f"{k}({v})" for k, v in Counter(n.get("empBusiNm") for n, _ in recruits).most_common(10)))
    print("직종명:", ", ".join(f"{k}({v})" for k, v in Counter(
        j.get("jobsCdKorNm") for n in notices for j in n["jobs"]).most_common(30)))
    hit = {f: [bool(re.search(p, t, re.I)) for t in text] for f, p in FIELDS.items()}
    print("분야별 모집부문 수 (겹쳐 셈):")
    for f, v in sorted(hit.items(), key=lambda x: -sum(x[1])):
        print(f"  {f}: {sum(v)}")
    print(f"  어느 분야에도 안 걸림: {sum(not any(col) for col in zip(*hit.values()))}")


def main(codes: list[str], sample: bool = False) -> None:
    listing = fetch_list(codes, limit=5 if sample else None)
    if not listing:
        raise SystemExit("받은 공고가 없습니다.")
    notices = []
    for i, row in enumerate(listing, 1):
        notices.append({**row, **fetch_detail(row["empSeqno"])})
        if i % 20 == 0:
            print(f"  상세 {i}/{len(listing)}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{'sample' if sample else 'raw'}_{date.today():%Y%m%d}.json"
    path.write_text(json.dumps(notices, ensure_ascii=False, indent=2), encoding="utf-8")

    recruits = [r for n in notices for r in n["recruits"]]
    duty = [len(r.get("jobCont", "")) for r in recruits]
    need = [len(r.get("sptCertEtc", "")) for r in recruits]
    print(f"공고 {len(notices)}건, 회사 {len({n.get('empBusiNm') for n in notices})}곳, 모집부문 {len(recruits)}개")
    print(f"직무설명 있음 {sum(x > 0 for x in duty)}개 (30자 이상 {sum(x >= 30 for x in duty)}개), "
          f"지원자격(기타) 있음 {sum(x > 0 for x in need)}개")
    print(f"저장: {path.relative_to(ROOT)}")
    if sample:
        for n in notices:
            print(f"\n■ {n.get('empBusiNm')} | {n.get('empWantedTitle')} | 모집부문 {len(n['recruits'])}개")
            for r in n["recruits"][:2]:
                print(f"  - {r.get('empRecrNm')} ({r.get('empWantedCareerNm')})")
                print(f"    직무: {r.get('jobCont', '')[:150]!r}")
                print(f"    자격: {r.get('sptCertEtc', '')[:150]!r}")


if __name__ == "__main__":
    args = sys.argv[1:]
    load_dotenv(ROOT / ".env")
    if args == ["count"]:
        count()
    elif args == ["stats"]:
        stats()
    elif args == ["sample"]:
        main(["10"], sample=True)
    elif all(a in COMPANY_TYPES for a in args):
        main(args or ["10"])
    else:
        raise SystemExit(__doc__)

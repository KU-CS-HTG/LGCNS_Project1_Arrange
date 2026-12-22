"""고용24 공채속보 수집기 (공식 오픈API). lg_careers.py 의 대기업 확장판.

준비:  .env 에 WORK24_API_KEY=발급받은키   (키는 커밋하거나 공유하지 않는다)
실행:  python work24_careers.py count      # 기업 구분별 공고 수만 확인
       python work24_careers.py sample     # 대기업 공고 5건만 받아 본문이 충분한지 확인
       python work24_careers.py            # 대기업 공고 전체
       python work24_careers.py 10 40 50   # 기업 구분을 골라 전체 (10 대기업, 40 중견기업, 50 외국계기업)
출력:  data_multi/work24/{sample|raw}_{YYYYMMDD}.json   API 응답을 그대로 옮긴 원본
명세:  고용24 > OPEN-API > 채용정보 > 3. 공채속보 (목록 210L21, 상세 210D21)
"""
from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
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
    elif args == ["sample"]:
        main(["10"], sample=True)
    elif all(a in COMPANY_TYPES for a in args):
        main(args or ["10"])
    else:
        raise SystemExit(__doc__)

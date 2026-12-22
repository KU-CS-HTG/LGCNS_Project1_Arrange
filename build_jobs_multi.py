"""고용24 공고 + LG 공고 → 역량 추출 → 어휘(vocab)에 추가할 후보 목록.

앞 단계:  python work24_careers.py 10 40
실행:     python build_jobs_multi.py sample   # 고용24 직무 16개만 추출해 눈으로 확인 (먼저)
          python build_jobs_multi.py          # 고용24 + LG 전체 추출 후 후보 목록 출력
출력:     data_multi/work24/staged_jobs.json, extracted.json, skill_candidates.csv

원본 data/ 는 읽기만 한다. LG 공고도 같은 프롬프트로 다시 뽑는다 — 프롬프트가 다르면
LG 직무와 다른 회사 직무의 역량 개수를 비교할 수 없다. 추출 결과는 캐시되어 이어서 돈다.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import sys
from collections import Counter, defaultdict

from transform_v2 import EXTRACT_SYSTEM, JobExtraction
from vocab import canonicalize_all
from work24_careers import OUT, ROOT

LG_STAGED = ROOT / "data" / "staged_jobs.json"
STAGED = OUT / "staged_jobs.json"
EXTRACTED = OUT / "extracted.json"
CANDIDATES = OUT / "skill_candidates.csv"

# 원본 프롬프트는 IT 도구 이름 위주라 "GMP", "품질관리" 같은 다른 분야의 역량을 놓친다
SYSTEM = EXTRACT_SYSTEM + """

[IT 이외 분야 — 추가 규칙]
- 직무에 필요한 전문 지식·업무 방법·규격·장비도 skills 다. 업무 서술에 적힌 것도 포함한다.
  예: 품질관리, GMP, HACCP, 산업안전, 구매, 물류, 수출입통관, 회계, 세무, 용접, PLC, AutoCAD, HPLC, 임상시험
- 2~4어절 이내의 명사구로 쓴다. "품질관리 업무 전반 수행" → "품질관리"
- skills 는 "사람이 배워서 할 줄 알게 되는 것" 이다. 넣기 전에 "○○을(를) 할 줄 안다 / ○○ 지식이 있다" 가 자연스러운지 확인한다.
- 회사가 파는 제품·서비스·브랜드 이름, 고객, 취급 품목은 skills 가 아니다. 그것으로 하는 일을 쓴다.
  "화장품 원료 수입 업무" → "화장품 원료"(X), "수입 업무"(O) / "자사 쇼핑몰 앱 문의 응대" → 앱 이름(X), "고객 상담"(O)
- 업무 서술의 핵심 활동을 빠뜨리지 않는다. "식품 포장 설비 점검·수리" → "설비 보전"
- 협업·커뮤니케이션·성실성 같은 태도는 soft_skills 에만 넣는다.
- 전공 이름이 자격으로 적혀 있으면("화학공학 전공자") 그 분야 지식으로 보고 skills 에도 넣는다.
- 외국어 능력(영어, 중국어 등)과 자격증·면허는 skills 가 아니라 qualifications 다.
- 필수/우대 구분이 없고 업무 서술에만 있는 역량은 required_skills 에 넣는다."""

GENERIC_ROLE = re.compile(r"신입|경력|인턴|사원|직원|채용|모집|정규직|계약직|종합직|일반직|무관|부문|분야|[\W\d_]")
BULLET = re.compile(r"^(?:[\s\-–—·•∙ㆍ*※▶■□○●◦▪◆◇>✓✔]+|\(?\d{1,2}[.)]\s+|[①-⑳]\s*)+")


def to_lines(text: str | None) -> list[str]:
    text = re.sub(r"<[^>]+>", "\n", html.unescape(text or ""))
    lines = (BULLET.sub("", x).strip() for x in re.split(r"[\r\n]+", text))
    return [x for x in lines if len(x) > 1]


def split_preferred(lines: list[str]) -> tuple[list[str], list[str]]:
    """지원자격(기타)에는 필수와 우대가 섞여 있다. '우대사항' 제목 아래와 '우대'가 든 줄을 우대로 본다."""
    required, preferred, under_heading = [], [], False
    for line in lines:
        bare = re.sub(r"[\W_]", "", line)
        if re.fullmatch(r"(우대)(사항|조건|요건)?", bare):
            under_heading = True
        elif re.fullmatch(r"(필수|자격|지원자격|공통)(사항|조건|요건)?", bare):
            under_heading = False
        else:
            (preferred if under_heading or "우대" in line else required).append(line)
    return required, preferred


def career(raw: str) -> str:
    """app.py 는 '신입' 글자가 들어 있는지로 거른다. 경력무관은 신입도 지원할 수 있으므로 신입/경력으로."""
    return "신입/경력" if raw == "경력무관" else raw.replace("|", "/") or "미표기"


def load_work24() -> list[dict]:
    notices: dict[str, dict] = {}
    for path in sorted(OUT.glob("raw_*.json")):              # 날짜순 → 같은 공고는 나중 것이 남는다
        for n in json.loads(path.read_text(encoding="utf-8")):
            notices[n["empSeqno"]] = n
    if not notices:
        raise SystemExit("고용24 공고가 없습니다. python work24_careers.py 10 40 을 먼저 실행하세요.")
    rows = []
    for seq, n in notices.items():
        company = n.get("empBusiNm", "")
        if re.match(r"(\(주\)|주식회사)?\s*(LG|엘지)", company, re.I):
            continue                                         # LG 는 lg_careers.py 쪽 자료를 쓴다 (중복 방지)
        for i, r in enumerate(n["recruits"], 1):
            role = r.get("empRecrNm", "")
            if not GENERIC_ROLE.sub("", role):               # '경력(종합직)' 처럼 직무를 알 수 없는 이름
                role = n.get("empWantedTitle", "") or role
            required, preferred = split_preferred(to_lines(r.get("sptCertEtc")))
            rows.append({
                "job_id": f"w24-{seq}-{i}", "company": company, "org": company, "role": role,
                "career_type": career(r.get("empWantedCareerNm", "")),
                "duty_lines": to_lines(r.get("jobCont")), "required_lines": required, "preferred_lines": preferred,
                "source_url": n.get("empWantedHomepgDetail", ""), "source": "고용24",
            })
    return rows


def load_lg() -> list[dict]:
    keep = ("job_id", "company", "org", "role", "career_type", "duty_lines", "required_lines", "preferred_lines", "source_url")
    return [{**{k: r[k] for k in keep}, "source": "LG"} for r in json.loads(LG_STAGED.read_text(encoding="utf-8"))]


def payload(row: dict) -> dict:
    def bullets(xs: list[str]) -> str:
        return "\n".join(f"- {x}" for x in xs) or "(없음)"
    return {"role": row["role"], "org": row["org"], "career_type": row["career_type"],
            "duties": bullets(row["duty_lines"]), "required": bullets(row["required_lines"]),
            "preferred": bullets(row["preferred_lines"])}


def cache_key(row: dict) -> str:
    """공고 내용이나 프롬프트가 바뀌면 다시 뽑도록 둘 다 키에 넣는다."""
    body = SYSTEM + json.dumps(payload(row), ensure_ascii=False, sort_keys=True)
    return row["job_id"] + "|" + hashlib.sha1(body.encode()).hexdigest()[:10]


def build_chain():
    from dotenv import load_dotenv
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
    load_dotenv(ROOT / ".env")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system}"),
        ("human", "직무명: {role}\n소속: {org}\n채용구분: {career_type}\n\n"
                  "[업무 서술]\n{duties}\n\n[필수 사항]\n{required}\n\n[우대 사항]\n{preferred}")])
    return prompt.partial(system=SYSTEM) | ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(JobExtraction)


def extract(rows: list[dict]) -> dict[str, dict]:
    cache = json.loads(EXTRACTED.read_text(encoding="utf-8")) if EXTRACTED.exists() else {}
    todo = [r for r in rows if cache_key(r) not in cache]
    print(f"직무 {len(rows)}개 중 새로 추출 {len(todo)}개")
    chain, failed = build_chain() if todo else None, 0
    for i, row in enumerate(todo, 1):
        try:
            cache[cache_key(row)] = chain.invoke(payload(row)).model_dump()
        except Exception as e:                               # 실패는 캐시하지 않는다 → 다시 실행하면 재시도
            failed += 1
            print(f"  ! 실패 {row['job_id']}: {type(e).__name__}")
            if failed >= 5 and failed == i:
                raise SystemExit("처음부터 계속 실패합니다. OPENAI_API_KEY 와 네트워크를 확인하세요.") from None
            continue
        EXTRACTED.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        if i % 20 == 0:
            print(f"  {i}/{len(todo)}")
    if failed:
        print(f"실패 {failed}개 — 같은 명령을 다시 실행하면 실패한 것만 재시도합니다.")
    return {r["job_id"]: cache[cache_key(r)] for r in rows if cache_key(r) in cache}


def report(rows: list[dict], got: dict[str, dict]) -> None:
    """어휘에 없는 표현을 '몇 개 회사에서 나왔는가' 순으로. 한 회사만 쓰는 표현은 어휘에 넣을 근거가 약하다."""
    jobs, companies, spelling = defaultdict(set), defaultdict(set), defaultdict(Counter)
    mapped: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        ext = got.get(row["job_id"])
        if ext is None:
            continue
        known, unknown, dropped = canonicalize_all(ext["required_skills"] + ext["preferred_skills"])
        mapped[row["source"]].append(len(set(known)))
        # vocab 의 문장 거르기 규칙은 '품질관리', '생산관리' 도 버린다. 짧은 것은 후보로 되살려 사람이 판단한다
        for term in unknown + [t for t in dropped if 0 < len(t) <= 15]:
            k = re.sub(r"\s+", "", term).lower()
            jobs[k].add(row["job_id"]); companies[k].add(row["company"]); spelling[k][term.strip()] += 1
    ranked = sorted(jobs, key=lambda k: (-len(companies[k]), -len(jobs[k]), k))
    with CANDIDATES.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["표현", "회사수", "직무수", "회사예시"])
        for k in ranked:
            w.writerow([spelling[k].most_common(1)[0][0], len(companies[k]), len(jobs[k]), " / ".join(sorted(companies[k])[:4])])
    for source, ns in mapped.items():
        print(f"{source}: 직무 {len(ns)}개 중 지금 어휘로 역량 2개 이상 잡히는 직무 {sum(n >= 2 for n in ns)}개, 0개인 직무 {sum(n == 0 for n in ns)}개")
    print(f"어휘에 없는 표현 {len(ranked)}종 (2개 회사 이상 {sum(len(companies[k]) >= 2 for k in ranked)}종) → {CANDIDATES.relative_to(ROOT)}")
    print("상위 표현 (회사수/직무수):")
    print(", ".join(f"{spelling[k].most_common(1)[0][0]}({len(companies[k])}/{len(jobs[k])})" for k in ranked[:120]))


def main(sample: bool) -> None:
    rows = load_work24()
    if sample:
        step = max(2, len(rows) // 8)                        # 앞쪽 회사에 몰리지 않게 띄엄띄엄
        rows = rows[::step][:8] + rows[step // 2::step][:8]  # 앞 8개는 프롬프트를 고칠 때 본 것, 뒤 8개는 처음 보는 것
    else:
        rows += load_lg()
        STAGED.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    got = extract(rows)
    if sample:
        for row in rows:
            if ext := got.get(row["job_id"]):
                print(f"\n■ {row['company']} | {row['role']} | {row['career_type']}")
                print(f"  업무: {' / '.join(row['duty_lines'])[:140]}")
                print(f"  필수: {ext['required_skills']}\n  우대: {ext['preferred_skills']}")
                print(f"  → 지금 어휘로 잡힌 역량: {canonicalize_all(ext['required_skills'] + ext['preferred_skills'])[0]}")
    else:
        report(rows, got)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["sample"]):
        raise SystemExit(__doc__)
    main(sample=sys.argv[1:] == ["sample"])

"""고용24 공고 + LG 공고 → 역량 추출 → 어휘(vocab)에 추가할 후보 목록.

앞 단계:  python work24_careers.py 10 40
실행:     python build_jobs_multi.py sample   # 직무 18개만 추출해 눈으로 확인 (먼저)
          python build_jobs_multi.py compare  # 이전 모델·프롬프트의 답과 비교 (LLM 을 부르지 않는다)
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
from typing import Literal

from pydantic import BaseModel, Field

from llm_config import MODEL, chat
from vocab import canonicalize_all, canonicalize_soft
from vocab_ext import NEW, canonicalize_ext, is_lg
from work24_careers import OUT, ROOT

LG_STAGED = ROOT / "data" / "staged_jobs.json"
STAGED = OUT / "staged_jobs.json"
EXTRACTED = OUT / "extracted.json"
CANDIDATES = OUT / "skill_candidates.csv"

# 원본 transform_v2 의 프롬프트·스키마는 "기술·도구 이름만" 이라 영업·제조·사무직이 비어 버린다 → 따로 만든다.
# "제품 이름은 넣지 마라" 고 시키면 잘 안 지켜진다. 대신 전부 적고 종류를 표시하게 한 뒤, 버릴 종류는 코드가 거른다.
KEEP = ("업무", "지식", "도구")


class Item(BaseModel):
    evidence: str = Field(description="근거가 되는 원문 구절을 그대로 복사 (30자 이내)")
    kind: Literal["업무", "지식", "도구", "제품·서비스·품목", "태도", "어학·자격·경력"] = Field(description="아래 [종류] 기준으로 고른다")
    name: str = Field(description="짧은 명사구 (2~12자, 도구는 원문 표기). '업무' 는 반드시 하는 일로: 설비 보전, 해외 영업")
    preferred: bool = Field(description="[우대 사항] 에만 있으면 true")


class JobSkills(BaseModel):
    items: list[Item] = Field(description="직무명·업무 서술·필수·우대에서 찾은 항목. 최대 25개")


SYSTEM = """채용공고 한 건을 읽고, 이 직무에 필요한 항목을 찾아 종류를 표시한다.

[종류]
- 업무: 이 직무가 하는 일. 어느 회사에서나 통하는 일반적인 이름으로 쓴다. 예: 설비 보전, 품질관리, 해외 영업, 채용, 재고 관리, 고객 상담
- 지식: 배워서 아는 분야·이론·법규·규격. 전공 이름도 여기. 예: 유기화학, 세법, GMP, 열역학
- 도구: 소프트웨어·프로그래밍 언어·장비·분석기기. 예: Python, SAP, AutoCAD, PLC, HPLC
- 제품·서비스·품목: 회사가 만들거나 파는 것, 브랜드·앱·서비스 이름, 취급 품목. 예: 냉장고, 화장품 원료, 자사 쇼핑몰 앱
- 태도: 협업, 커뮤니케이션, 성실성, 리더십
- 어학·자격·경력: 영어, 운전면허, 기사 자격증, 학력, 경력 연수

[방법]
1. 먼저 직무명과 업무 서술에서 '업무' 를 1~6개 찾는다. 기술 이름이 하나도 없는 직무에도 '업무' 는 있다.
   한 공고에 여러 직무가 함께 적혀 있으면 직무마다 1개씩 찾는다.
2. 업무 서술이 물건 이름만 나열해도 직무명을 보고 하는 일을 쓴다.
3. 그 다음 지식·도구를 필수와 우대에서 빠짐없이 찾는다. 묶어서 줄이지 말고 하나씩 따로 쓴다.
   "기계/전기/산업공학 등 공학 지식" → "기계공학", "전기공학", "산업공학" / "AutoCAD, Creo 등 설계 Tool" → "AutoCAD", "Creo"
   나머지 종류(제품·태도·자격)는 합쳐서 5개까지만 쓴다.
4. 원문에 없는 내용은 쓰지 않는다. 같은 뜻은 한 번만 쓴다.

[예시]
직무명: 매장운영 / 업무 서술: 냉장고, 세탁기, 에어컨 / 필수: 성실하신 분
→ 업무 "매장 운영" · 제품·서비스·품목 "냉장고", "세탁기", "에어컨" · 태도 "성실성"
직무명: 원료팀 / 업무 서술: 화장품 원료 수입 및 입고 검사 / 필수: 화학 전공, 엑셀 활용 / 우대: 영어 가능자
→ 업무 "수입 업무", "입고 검사" · 지식 "화학" · 도구 "Excel" · 제품·서비스·품목 "화장품 원료" · 어학·자격·경력 "영어"(우대)"""

# 항목 수를 12개로 막았을 때 공고에 적힌 전공·도구가 많이 빠진 LG 직무 (2026-12-23). sample 에서 먼저 본다
HARD = ("1002127-convergence", "1002076-", "1002080-", "1001202-software-architect", "1002176-비전ai", "1002176-소재개발ai",
        "1002075-제조지능화-디지털트윈", "1002075-공무-생산인프라-에너지", "1002075-설비기술-fa", "1002075-설비기술-pack-제어")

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
    """공고 내용이나 프롬프트, 모델이 바뀌면 다시 뽑도록 모두 키에 넣는다."""
    body = MODEL + SYSTEM + json.dumps(JobSkills.model_json_schema(), ensure_ascii=False) + json.dumps(payload(row), ensure_ascii=False, sort_keys=True)
    return row["job_id"] + "|" + hashlib.sha1(body.encode()).hexdigest()[:10]


def build_chain():
    from dotenv import load_dotenv
    from langchain_core.prompts import ChatPromptTemplate
    load_dotenv(ROOT / ".env")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system}"),
        ("human", "직무명: {role}\n소속: {org}\n채용구분: {career_type}\n\n"
                  "[업무 서술]\n{duties}\n\n[필수 사항]\n{required}\n\n[우대 사항]\n{preferred}")])
    return prompt.partial(system=SYSTEM) | chat().with_structured_output(JobSkills)


def names(ext: dict, preferred: bool | None = None) -> list[str]:
    """역량으로 쓸 이름만. preferred 를 주면 필수/우대 중 한쪽만."""
    return list(dict.fromkeys(n for i in ext["items"] if i["kind"] in KEEP and preferred in (None, i["preferred"])
                              for n in split_name(i["name"])))


def split_name(name: str) -> list[str]:
    """'전기, 전자, 기계 공학' 처럼 쉼표로 묶어 낸 것을 나눈다."""
    return [x.strip() for x in name.split(",") if x.strip()]


def grounded(item: dict, row: dict) -> bool:
    """근거 구절의 단어가 모두 공고에 있는가. 기호·띄어쓰기·줄 합침 차이는 봐준다."""
    text = " ".join(["직무명 업무 서술 필수 우대 사항", row["role"], *row["duty_lines"], *row["required_lines"], *row["preferred_lines"]])
    source = re.sub(r"[\W_]", "", text).lower()
    words = re.findall(r"\w+", item["evidence"].lower())
    return bool(words) and all(w in source for w in words)


def supported(item: dict, row: dict) -> list[str]:
    """이름의 단어가 공고에 있거나 근거 구절이 공고에 있는 것만. LLM 은 가끔 '…지식이 필요할 수 있습니다' 라고 추측한다."""
    ok = grounded(item, row)
    return [n for n in split_name(item["name"]) if ok or grounded({"evidence": n}, row)]


# 공고에 이 이름이 있으면 그 도구를 쓴다는 뜻이 분명한 것. LLM 은 "Auto CAD, Creo, SolidWorks, CATIA 등" 에서 앞의 몇 개만 적기도 한다
TOOLS = re.compile(r"(?<![A-Za-z])(auto ?cad|catia|creo|solid ?works|inventor|matlab|simulink|minitab|pytorch|tensorflow|opencv|python|javascript|typescript|"
                   r"kubernetes|docker|terraform|jenkins|postgresql|mongodb)(?![A-Za-z])", re.I)


def written(row: dict, preferred: bool | None = None) -> list[str]:
    """LLM 없이 공고에서 바로 읽는 역량: 직무명에 적힌 것 (부서 이름인 [ ] 안과 끝의 "직원 채용" 은 뺀다) 과 도구 이름."""
    title = [] if preferred else canonicalize_ext(re.sub(r"\[.*?\]|(직원)? *(채용|모집) *$", " ", row["role"]).strip())
    lines = (row["preferred_lines"] if preferred is not False else []) + (row["duty_lines"] + row["required_lines"] if not preferred else [])
    return list(dict.fromkeys(title + [s for t in TOOLS.findall(" / ".join(lines)) for s in canonicalize_ext(t)]))


def skills_of(ext: dict, row: dict, preferred: bool | None = None) -> list[str]:
    """확장 어휘로 본 이 직무의 역량. LLM 이 찾은 것에 공고에 그대로 적힌 것을 더한다."""
    return list(dict.fromkeys(found_by_llm(ext, row, preferred) + written(row, preferred)))


def found_by_llm(ext: dict, row: dict, preferred: bool | None = None) -> list[str]:
    return list(dict.fromkeys(s for i in ext["items"] if i["kind"] in KEEP and preferred in (None, i["preferred"])
                              for n in supported(i, row) for s in canonicalize_ext(n)))


def graph_jobs() -> list[dict]:
    """추출 결과 → 그래프의 직무 노드. 원본 build_graph_jobs.py 와 같은 모양. 역량 1개짜리도 넣는다 (점수에서 누른다, graph_store._job_score)."""
    if not EXTRACTED.exists():
        raise SystemExit("직무 추출 결과가 없습니다. python build_jobs_multi.py 를 먼저 실행하세요.")
    cache = json.loads(EXTRACTED.read_text(encoding="utf-8"))
    rows, jobs = load_work24() + load_lg(), []
    left = sum(cache_key(r) not in cache for r in rows)
    if left:                                                 # 모델이나 프롬프트를 바꾸고 다시 뽑지 않으면 직무가 조용히 빠진다
        message = f"직무 {len(rows)}개 중 {left}개는 {MODEL} 로 뽑은 결과가 없습니다. python build_jobs_multi.py 를 먼저 실행하세요."
        if left > len(rows) * 0.1:
            raise SystemExit(message)
        print("! " + message)                                 # 몇 개만 계속 실패하면 빼고 진행한다
    for r in rows:
        ext = cache.get(cache_key(r))
        if ext is None:
            continue
        requires = skills_of(ext, r, preferred=False)
        prefers = [s for s in skills_of(ext, r, preferred=True) if s not in requires]
        if not requires and not prefers:
            continue
        soft = [canonicalize_soft(n) for i in ext["items"] if i["kind"] == "태도" for n in split_name(i["name"])]
        jobs.append({"id": r["job_id"], "role": r["role"], "company": r["company"], "career_type": r["career_type"],
                     "url": r["source_url"], "requires": requires, "prefers": prefers,
                     "soft": list(dict.fromkeys(s for s in soft if s)), "source": r["source"]})
    return jobs


def coverage(rows: list[dict], got: dict[str, dict]) -> None:
    """원본 어휘와 확장 어휘로 각각 역량 2개 이상 잡히는 직무 수 (1개짜리도 그래프에는 들어가지만 연결이 약하다)."""
    print("\n역량이 2개 이상 잡히는 직무 (원본 어휘 → 확장 어휘)")
    done = [(r, got[r["job_id"]]) for r in rows if r["job_id"] in got]
    for label, pick in (("LG", lambda r: r["source"] == "LG"), ("고용24", lambda r: r["source"] != "LG"),
                        ("고용24 중 신입 가능", lambda r: r["source"] != "LG" and "신입" in r["career_type"])):
        sel = [(r, e) for r, e in done if pick(r)]
        old = sum(len(canonicalize_all(names(e))[0]) >= 2 for _, e in sel)
        new = sum(len(skills_of(e, r)) >= 2 for r, e in sel)
        print(f"  {label}: {len(sel)}개 중 {old} → {new}개")
    jobs, firms = Counter(), defaultdict(set)
    for r, e in done:
        for s in skills_of(e, r):
            jobs[s] += 1
            firms[s].add("LG" if is_lg(r["company"]) else r["company"])
    items = [(i, r) for r, e in done for i in e["items"] if i["kind"] in KEEP]
    print(f"  공고에서 확인되지 않아 버린 항목: {sum(not supported(i, r) for i, r in items)}/{len(items)}개")
    print("새 역량 (직무 수/회사 수, LG 는 1곳): " + ", ".join(f"{s}({jobs[s]}/{len(firms[s])})" for s, *_ in NEW))
    more = [(r, x) for r, e in done if (x := [s for s in written(r) if s not in found_by_llm(e, r)])]
    print(f"LLM 이 놓쳐서 직무명·도구 이름으로 채운 직무 {len(more)}개: " + " / ".join(f"{r['company']} {r['role'][:20]} → {', '.join(x)}" for r, x in more[:40]))
    few = [(r, e) for r, e in done if r["source"] != "LG" and len(skills_of(e, r)) < 2]
    print(f"고용24에서 아직 2개 미만인 직무 {len(few)}개 중 앞 25개:")
    for r, e in few[:25]:
        print(f"  {r['company']} | {r['role'][:30]} | {', '.join(names(e))[:70]} → {skills_of(e, r)}")


def extract(rows: list[dict]) -> dict[str, dict]:
    cache = json.loads(EXTRACTED.read_text(encoding="utf-8")) if EXTRACTED.exists() else {}
    todo = [r for r in rows if cache_key(r) not in cache]
    print(f"직무 {len(rows)}개 중 새로 추출 {len(todo)}개")
    chain, failed = build_chain() if todo else None, 0
    for start in range(0, len(todo), 20):                    # 20개씩, 한 번에 8개를 동시에 묻는다
        part = todo[start:start + 20]
        for row, res in zip(part, chain.batch([payload(r) for r in part], config={"max_concurrency": 8}, return_exceptions=True)):
            if isinstance(res, Exception):                   # 실패는 캐시하지 않는다 → 다시 실행하면 재시도
                failed += 1
                print(f"  ! 실패 {row['job_id']}: {type(res).__name__}")
            else:
                cache[cache_key(row)] = res.model_dump()
        EXTRACTED.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        if failed == start + len(part):
            raise SystemExit("처음부터 계속 실패합니다. OPENAI_API_KEY 와 네트워크를 확인하세요.")
        print(f"  {start + len(part)}/{len(todo)}")
    if failed:
        print(f"실패 {failed}개 — 같은 명령을 다시 실행하면 실패한 것만 재시도합니다.")
    return {r["job_id"]: cache[cache_key(r)] for r in rows if cache_key(r) in cache}


def report(rows: list[dict], got: dict[str, dict]) -> None:
    """어휘에 없는 표현을 '몇 개 회사에서 나왔는가' 순으로. 한 회사만 쓰는 표현은 어휘에 넣을 근거가 약하다."""
    jobs, companies, spelling = defaultdict(set), defaultdict(set), defaultdict(Counter)
    mapped: dict[str, list[int]] = defaultdict(list)
    kinds, doubt, total, odd = defaultdict(Counter), Counter(), 0, []
    for row in rows:
        ext = got.get(row["job_id"])
        if ext is None:
            continue
        known, unknown, dropped = canonicalize_all(names(ext))
        mapped[row["source"]].append(len(set(known)))
        for item in ext["items"]:
            if item["kind"] in KEEP:
                ok = grounded(item, row)
                total += 1
                if not ok:
                    odd.append(f"{item['name']} ← {item['evidence']!r}")
                for n in split_name(item["name"]):
                    k = re.sub(r"\s+", "", n).lower()
                    kinds[k][item["kind"]] += 1
                    doubt[k] += not ok
        # vocab 의 문장 거르기 규칙은 '품질관리', '생산관리' 도 버린다. 짧은 것은 후보로 되살려 사람이 판단한다
        for term in unknown + [t for t in dropped if 0 < len(t) <= 25]:
            k = re.sub(r"\s+", "", term).lower()
            jobs[k].add(row["job_id"]); companies[k].add(row["company"]); spelling[k][term.strip()] += 1
    ranked = sorted(jobs, key=lambda k: (-len(companies[k]), -len(jobs[k]), k))
    with CANDIDATES.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["표현", "종류", "회사수", "직무수", "근거없음", "회사예시"])
        for k in ranked:
            w.writerow([spelling[k].most_common(1)[0][0], kinds[k].most_common(1)[0][0], len(companies[k]), len(jobs[k]), doubt[k],
                        " / ".join(sorted(companies[k])[:4])])
    for source, ns in mapped.items():
        print(f"{source}: 직무 {len(ns)}개 중 지금 어휘로 역량 2개 이상 잡히는 직무 {sum(n >= 2 for n in ns)}개, 0개인 직무 {sum(n == 0 for n in ns)}개")
    print(f"어휘에 없는 표현 {len(ranked)}종 (2개 회사 이상 {sum(len(companies[k]) >= 2 for k in ranked)}종) → {CANDIDATES.relative_to(ROOT)}")
    print(f"공고에 없는 근거: {len(odd)}/{total}개" + "".join(f"\n  ※ {x}" for x in odd[:12]))
    print("상위 표현 (회사수/직무수):")
    print(", ".join(f"{spelling[k].most_common(1)[0][0]}({len(companies[k])}/{len(jobs[k])})" for k in ranked[:40]))


def previous(cache: dict, row: dict) -> dict | None:
    """같은 공고를 이전 설정(모델·프롬프트)으로 뽑은 답 가운데 가장 최근 것. 캐시는 뽑은 순서대로 쌓인다."""
    old = [v for k, v in cache.items() if k.rsplit("|", 1)[0] == row["job_id"] and k != cache_key(row)]
    return old[-1] if old else None


def compare() -> None:
    """같은 공고를 이전 설정과 지금 설정이 어떻게 뽑았나. 정답이 없으므로 어느 쪽이 맞는지는 공고를 보고 판단해야 한다."""
    cache = json.loads(EXTRACTED.read_text(encoding="utf-8"))
    rows = [(r, old, cache[cache_key(r)]) for r in load_work24() + load_lg() if cache_key(r) in cache and (old := previous(cache, r))]
    print(f"이전 답과 지금 답이 모두 있는 직무 {len(rows)}개")
    if not rows:
        return
    found = []
    for label, k in (("이전", 1), ("지금", 2)):
        items = [(i, x[0]) for x in rows for i in x[k]["items"] if i["kind"] in KEEP]
        found.append([skills_of(x[k], x[0]) for x in rows])
        print(f"  {label}: 뽑은 항목 {len(items)}개 (근거가 공고와 다른 것 {sum(not grounded(i, r) for i, r in items)}개, 버린 것 {sum(not supported(i, r) for i, r in items)}개), "
              f"역량이 있는 직무 {sum(bool(s) for s in found[-1])}개, 2개 이상 {sum(len(s) >= 2 for s in found[-1])}개")
    before, after = (Counter(s for x in f for s in x) for f in found)
    print("직무 수가 많이 바뀐 역량 (이전 → 지금): " + ", ".join(f"{s} {before[s]}→{after[s]}" for s in sorted(before | after, key=lambda s: (-abs(after[s] - before[s]), s))[:20]))
    diff = [(x[0], sorted(set(a) - set(b)), sorted(set(b) - set(a))) for x, a, b in zip(rows, *found) if set(a) != set(b)]
    for title, k, n in (("빠진", 1, 30), ("생긴", 2, 20)):
        sel = sorted((d for d in diff if d[k]), key=lambda d: -len(d[k]))
        print(f"역량이 {title} 직무 {len(sel)}개 중 많은 {min(n, len(sel))}개:")
        for d in sel[:n]:
            print(f"  {d[0]['company']} | {d[0]['role'][:30]} | {', '.join(d[k])}")


def main(sample: bool) -> None:
    rows = load_work24()
    if sample:
        step = max(2, len(rows) // 8)                        # 앞쪽 회사에 몰리지 않게 띄엄띄엄
        rows = [r for r in load_lg() if r["job_id"].startswith(HARD)] + rows[::step][:8]
    else:
        rows += load_lg()
        STAGED.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    got = extract(rows)
    if sample:
        cache = json.loads(EXTRACTED.read_text(encoding="utf-8"))
        for row in rows:
            if ext := got.get(row["job_id"]):
                print(f"\n■ {row['company']} | {row['role']} | {row['career_type']}")
                print(f"  [공고] {' / '.join(row['duty_lines'])[:140]}")
                for kind in KEEP:
                    print(f"  {kind}: " + ", ".join(i["name"] + ("(우대)" if i["preferred"] else "") for i in ext["items"] if i["kind"] == kind))
                print("  버림: " + ", ".join(f"{i['name']}[{i['kind']}]" for i in ext["items"] if i["kind"] not in KEEP))
                if odd := [f"{i['name']} ← {i['evidence']!r}" for i in ext["items"] if not grounded(i, row)]:
                    print("  ※ 공고에 없는 근거: " + ", ".join(odd))
                print(f"  → 원본 어휘: {canonicalize_all(names(ext))[0]} / 확장 어휘: {skills_of(ext, row)}")
                if old := previous(cache, row):
                    a, b = skills_of(old, row), skills_of(ext, row)
                    print(f"  → 이전 답과 비교: 빠짐 {[x for x in a if x not in b]} / 생김 {[x for x in b if x not in a]}")
    else:
        report(rows, got)
        coverage(rows, got)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["sample"], ["compare"]):
        raise SystemExit(__doc__)
    compare() if sys.argv[1:] == ["compare"] else main(sample=sys.argv[1:] == ["sample"])

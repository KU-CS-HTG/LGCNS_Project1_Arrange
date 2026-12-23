"""표준 학과별 공통 과목 → 역량 추출, 고용24·LG 직무와 합쳐 → data_multi/work24/graph_multi_all.json

앞 단계: python build_jobs_multi.py

실행 (.env 에 OPENAI_API_KEY 필요, 과목 12개당 LLM 1회):
    python build_majors_multi.py sample     # 5개 학과만 시범 (먼저 눈으로 확인)
    python build_majors_multi.py            # 전체

추출·검증은 원본 build_graph_majors.py 의 함수를 그대로 쓴다. 다만 과목을 CHUNK 개씩 나눠 묻고 합친다.
  한 번에 다 주면 역량이 빠졌다 (컴퓨터공학 28과목에서 네트워크·머신러닝·프로그래밍·보안 누락, 2026-12-22 시범). 원출력은 모델별 파일(data_multi/majors_raw_모델.json)에
저장해, 다시 실행해도 이미 받은 학과는 부르지 않는다. 모델은 compare_models.py 로 비교해 골랐다 (majors_raw.json 은 이전 모델 gpt-4o-mini 의 답). 확장 어휘(vocab_ext)의 새 역량은 과목명 규칙으로 더한다 (LLM 없음).
고용24 공고가 들어간 그래프라 공개 저장소에 올리지 않는 폴더(data_multi/work24)에 둔다.
결과로 앱을 돌리려면 GRAPH_PATH=data_multi/work24/graph_multi_all.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import build_graph_majors as bgm
import build_jobs_multi as bjm
import graph_store
from vocab_ext import PARENT_EXT, subject_skills, valid_via

ROOT = Path(__file__).resolve().parent
MULTI = ROOT / "data_multi"
SUBJECTS = MULTI / "curriculum" / "common_by_major.csv"
MODEL, OPTIONS = "gpt-6-luna", {"reasoning_effort": "none", "temperature": 0}   # 16개 학과 비교: 찾은 역량 63% → 88%, 틀린 역량 14.3개 → 0개 (2026-12-23)
RAW = MULTI / f"majors_raw_{MODEL}.json"      # 모델별로 나눈다. 한 파일에 담으면 모델을 바꿔도 이전 모델의 답을 쓴다
OUTPUT = bjm.OUT / "graph_multi_all.json"
CHUNK = 12
WEAK = 0.4        # 이보다 낮으면 추천이라고 하기 어렵다. 0.3 이면 과목 1개로 이어진 전공(무용 0.35, 초등교육 0.37)이 빠져나간다
SHOW = ["통계학과", "컴퓨터공학과", "산업경영공학과", "식품공학과", "약학과", "법학과", "간호학과", "소방방재학과", "시각디자인학과", "국어국문학과"]
SAMPLE = ["컴퓨터공학", "통계학", "경영학", "간호학", "국어국문학"]


def report(graph: dict) -> None:
    """새 그래프에서 전공마다 어떤 신입 직무가 나오는지 — 숫자보다 이 목록을 눈으로 봐야 한다."""
    graph_store.GRAPH = OUTPUT
    graph_store._load.cache_clear()
    graph_store._idf.cache_clear()
    used = {s for m in graph["majors"] for s in m["develops"]}
    need = {s for j in graph["jobs"] for s in j["requires"] + j["prefers"]}
    entry = [j for j in graph["jobs"] if "신입" in j["career_type"]]
    print(f"전공 {len(graph['majors'])}개 / 직무 {len(graph['jobs'])}개 (고용24 {sum(j['source'] != 'LG' for j in graph['jobs'])}개, "
          f"신입 가능 {len(entry)}개, 회사 {len({j['company'] for j in graph['jobs']})}곳)")
    print(f"전공과 직무 양쪽에 있는 역량 {len(used & need)}개, 직무에만 있는 역량 {len(need - used)}개")
    linked = {m["name"]: graph_store.find_jobs_by_skills(list(m["develops"]), limit=3, career_type="신입",
                                                         weights=graph_store.major_strengths(m["id"])) for m in graph["majors"]}
    empty = [n for n, js in linked.items() if not js]
    print(f"신입 직무가 하나도 안 이어지는 전공 {len(empty)}개: {', '.join(empty)}\n")
    for name in SHOW:
        develops = next((list(m["develops"]) for m in graph["majors"] if m["name"] == name), [])
        print(f"■ {name} {develops}")
        for j in linked.get(name, []):
            print(f"    {j['score']:.2f} {j['company']} | {j['role'][:35]} | {j['have'] + list(j['family'])}")
    weak = [n for n, js in linked.items() if js and js[0]["score"] < WEAK]
    print(f"\n맞는 신입 공고가 부족한 전공 (1위 점수 {WEAK} 미만) {len(weak)}개: {', '.join(weak)}")
    print("\n전체 전공 — 역량(근거 과목 수) → 신입 직무 1위")
    for m in graph["majors"]:
        skills = ", ".join(f"{s}({len(v)})" for s, v in sorted(m["develops"].items(), key=lambda x: -len(x[1])))
        top = linked[m["name"]][:1]
        print(f"  {m['name']}: {skills} → " + (f"{top[0]['company']} {top[0]['role'][:25]} ({top[0]['score']:.2f})" if top else "없음"))


def main(sample: bool = False) -> None:
    table = pd.read_csv(SUBJECTS)
    if sample:
        table = table[table["표준학과"].isin(SAMPLE)]
    cache = json.loads(RAW.read_text(encoding="utf-8")) if RAW.exists() else {}
    chain, majors, failed = None, [], 0
    for major, g in table.groupby("표준학과"):
        name, subjects = f"{major}과", g["과목명"].tolist()     # 개설 대학이 많은 순
        raw = []
        for i in range(0, len(subjects), CHUNK):
            part = subjects[i:i + CHUNK]
            key = f"{major}|{'/'.join(part)}"                    # 과목 묶음이 바뀌면 다시 묻는다
            if key not in cache:
                chain = chain or bgm.build_chain(MODEL, **OPTIONS)
                try:                                             # 실패만 저장하지 않는다. '역량 없음'(빈 목록)은 저장해야
                    answer = chain.invoke({"major": name, "n": len(part), "subjects": "\n".join(f"- {s}" for s in part)})
                except Exception as e:                           # 다시 묻지 않고, 실행할 때마다 결과가 바뀌지 않는다
                    print(f"  ! 추출 실패 {name}: {type(e).__name__} {str(e)[:150]}")
                    failed += 1
                    continue
                cache[key] = [s.model_dump() for s in answer.skills]
                RAW.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            raw += cache.get(key, [])
        found = {s["skill"]: valid_via(s["skill"], s["via"]) for s in bgm.filter_skills(raw, subjects)}
        skills = {s: via for s, via in found.items() if via}     # 같은 역량의 근거 과목은 여기서 합쳐진다
        for s, via in subject_skills(subjects).items():
            skills[s] = list(dict.fromkeys(skills.get(s, []) + via))
        print(f"  {name} (과목 {len(subjects)}) → {list(skills)}")
        if skills:
            total = int(g["전체대학"].iloc[0])
            majors.append({
                "id": f"공통--{name}", "school": f"{total}개 대학 공통", "name": name,
                "develops": skills,
                "subject_schools": dict(zip(g["과목명"], map(int, g["대학수"]))),
            })
    if failed:
        print(f"\n! {failed}번 실패했습니다. 다시 실행하면 실패한 것만 묻습니다. 아래 결과는 그만큼 빠져 있습니다.")
    if sample:
        print("\n(sample: 확인만 하고 그래프는 쓰지 않습니다)")
        return
    if not majors:
        raise SystemExit("추출된 학과가 없습니다. API 키와 연결을 확인하세요.")
    graph = {"skills": [], "is_a": dict(PARENT_EXT), "majors": majors, "jobs": bjm.graph_jobs(), "weighted_jobs": True,
             "meta": {"job_scope": "대기업·중견기업 직무", "weak_score": WEAK, "sources": [
                 "과목: 교육부 교육과정 자료(2026-09-28) — 10개 이상 대학에 있는 학과의 공통 과목",
                 "공고: LG Careers https://careers.lg.com, 고용24 공채속보 https://www.work24.go.kr"]}}
    used = {s for m in majors for s in m["develops"]}
    jobs = {s for j in graph["jobs"] for s in j["requires"] + j["prefers"]}
    graph["skills"] = sorted(used | jobs | set(PARENT_EXT.values()))
    OUTPUT.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {OUTPUT.relative_to(ROOT)}  (역량이 없는 학과 {table['표준학과'].nunique() - len(majors)}개는 제외)")
    report(graph)


if __name__ == "__main__":
    main(sample=sys.argv[1:] == ["sample"])

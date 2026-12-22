"""표준 학과별 공통 과목 → LLM 역량 추출 → data_multi/graph_multi_all.json

실행 (.env 에 OPENAI_API_KEY 필요, 과목 12개당 LLM 1회):
    python build_majors_multi.py sample     # 5개 학과만 시범 (먼저 눈으로 확인)
    python build_majors_multi.py            # 전체

추출·검증은 원본 build_graph_majors.py 의 함수를 그대로 쓴다. 다만 과목을 CHUNK 개씩 나눠 묻고 합친다.
  한 번에 다 주면 역량이 빠졌다 (컴퓨터공학 28과목에서 네트워크·머신러닝·프로그래밍·보안 누락, 2026-12-22 시범). 원출력은 data_multi/majors_raw.json 에
저장해, 다시 실행해도 이미 받은 학과는 부르지 않는다. 직무와 IS_A 는 원본 data/graph.json 에서 가져온다.
결과로 앱을 돌리려면 GRAPH_PATH=data_multi/graph_multi_all.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import build_graph_majors as bgm
from vocab import PARENT

ROOT = Path(__file__).resolve().parent
MULTI = ROOT / "data_multi"
SUBJECTS = MULTI / "curriculum" / "common_by_major.csv"
RAW = MULTI / "majors_raw.json"
OUTPUT = MULTI / "graph_multi_all.json"
CHUNK = 12
SAMPLE = ["컴퓨터공학", "통계학", "경영학", "간호학", "국어국문학"]


def main(sample: bool = False) -> None:
    table = pd.read_csv(SUBJECTS)
    if sample:
        table = table[table["표준학과"].isin(SAMPLE)]
    cache = json.loads(RAW.read_text(encoding="utf-8")) if RAW.exists() else {}
    chain, majors = None, []
    for major, g in table.groupby("표준학과"):
        name, subjects = f"{major}과", g["과목명"].tolist()     # 개설 대학이 많은 순
        raw = []
        for i in range(0, len(subjects), CHUNK):
            part = subjects[i:i + CHUNK]
            key = f"{major}|{'/'.join(part)}"                    # 과목 묶음이 바뀌면 다시 묻는다
            if key not in cache:
                chain = chain or bgm.build_chain()
                result = bgm.call_llm(name, part, chain)
                if result:                                      # 실패(빈 결과)는 저장하지 않아 다음에 다시 시도
                    cache[key] = result
                    RAW.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            raw += cache.get(key, [])
        skills = bgm.filter_skills(raw, subjects)                # 같은 역량의 근거 과목은 여기서 합쳐진다
        print(f"  {name} (과목 {len(subjects)}) → {[s['skill'] for s in skills]}")
        if skills:
            total = int(g["전체대학"].iloc[0])
            majors.append({
                "id": f"공통--{name}", "school": f"{total}개 대학 공통", "name": name,
                "develops": {s["skill"]: s["via"] for s in skills},
                "subject_schools": dict(zip(g["과목명"], map(int, g["대학수"]))),
            })
    if sample:
        print("\n(sample: 확인만 하고 그래프는 쓰지 않습니다)")
        return
    if not majors:
        raise SystemExit("추출된 학과가 없습니다. API 키와 연결을 확인하세요.")
    graph = json.loads((ROOT / "data" / "graph.json").read_text(encoding="utf-8"))
    graph["majors"], graph["is_a"] = majors, dict(PARENT)
    used = {s for m in majors for s in m["develops"]}
    jobs = {s for j in graph["jobs"] for s in j["requires"] + j["prefers"]}
    graph["skills"] = sorted(used | jobs | set(PARENT.values()))
    OUTPUT.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n전공 {len(majors)}개 → {OUTPUT}  (역량이 없는 학과 {table['표준학과'].nunique() - len(majors)}개는 제외)")


if __name__ == "__main__":
    main(sample=sys.argv[1:] == ["sample"])

"""대학 공통 과목 → graph.json 의 '통계학과' 전공 노드 (LLM 호출 없음)

실행:  python build_curriculum.py && python build_graph_common.py
입력:  data_multi/curriculum/common_stat.csv     표준과목별 개설 대학 (build_curriculum.py)
       data_multi/curriculum/subject_skill.csv   표준과목 → 통제 어휘 역량 (사람이 작성. 비우면 연결하지 않음)
       data/graph.json                        원본 그래프 (읽기만)
출력:  data_multi/graph_multi.json            원본에서 통계학과 노드만 공통 노드로 바꾼 그래프

추천 코드를 새 그래프로 돌리려면 환경변수 GRAPH_PATH=data_multi/graph_multi.json 을 준다.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vocab import CANON, PARENT

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "data" / "graph.json"
MULTI = ROOT / "data_multi"
OUTPUT = MULTI / "graph_multi.json"
MAJOR = "통계학과"


def common_node() -> dict:
    table = pd.read_csv(MULTI / "curriculum" / "common_stat.csv")
    skills = dict(pd.read_csv(MULTI / "curriculum" / "subject_skill.csv", keep_default_na=False).values)
    common = table[table["공통"]].sort_values(["대학수", "표준과목"], ascending=[False, True])
    missing = [s for s in common["표준과목"] if s not in skills]
    if missing:
        raise SystemExit(f"subject_skill.csv 에 없는 공통 과목: {missing}")
    unknown = sorted({k for k in skills.values() if k} - set(CANON.values()))
    if unknown:
        raise SystemExit(f"통제 어휘(vocab.py)에 없는 역량: {unknown}")

    develops: dict[str, list[str]] = {}
    for subject in common["표준과목"]:           # 개설 대학이 많은 과목이 근거 목록 앞에 온다
        if skills[subject]:
            develops.setdefault(skills[subject], []).append(subject)
    schools = sorted(set(pd.read_csv(MULTI / "curriculum" / "moe" / "통계학.csv")["학교명"]))
    return {
        "id": f"공통--{MAJOR}", "school": f"{len(schools)}개 대학 공통", "name": MAJOR,
        "develops": develops, "schools": schools,
        "subject_schools": {r["표준과목"]: int(r["대학수"]) for _, r in common.iterrows()},
    }


def apply(majors: list[dict]) -> list[dict]:
    """대학별 통계학과 노드를 빼고 공통 노드를 넣는다."""
    return [m for m in majors if m["name"] != MAJOR] + [common_node()]


def main() -> None:
    if not ORIGINAL.exists():
        raise SystemExit(f"원본 그래프가 없습니다: {ORIGINAL} (main 브랜치의 data/graph.json)")
    graph = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    graph["majors"] = apply(graph["majors"])
    major_skills = {s for m in graph["majors"] for s in m["develops"]}
    job_skills = {s for j in graph["jobs"] for s in j["requires"] + j["prefers"]}
    graph["skills"] = sorted(major_skills | job_skills | set(PARENT.values()))
    OUTPUT.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    node = graph["majors"][-1]
    print(f"{node['school']} {node['name']} → 전공 {len(graph['majors'])}개")
    for skill, subjects in node["develops"].items():
        print(f"  {skill}: {', '.join(subjects)}")


if __name__ == "__main__":
    main()

"""대학 공통 과목 → graph.json 의 '통계학과' 전공 노드 (LLM 호출 없음)

실행:  python build_curriculum.py && python build_graph_common.py
입력:  data/curriculum/common_stat.csv     표준과목별 개설 대학 (build_curriculum.py)
       data/curriculum/subject_skill.csv   표준과목 → 통제 어휘 역량 (사람이 작성. 비우면 연결하지 않음)
출력:  data/graph.json 의 통계학과 노드를 공통 노드 1개로 교체. 다른 전공과 직무는 그대로.

build_graph_majors.py 도 그래프를 쓸 때 apply() 를 불러, 다시 빌드해도 공통 노드가 유지된다.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vocab import CANON, PARENT

DATA = Path(__file__).resolve().parent / "data"
MAJOR = "통계학과"


def common_node() -> dict:
    table = pd.read_csv(DATA / "curriculum" / "common_stat.csv")
    skills = dict(pd.read_csv(DATA / "curriculum" / "subject_skill.csv", keep_default_na=False).values)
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
    schools = sorted(set(pd.read_csv(DATA / "curriculum" / "moe" / "통계학.csv")["학교명"]))
    return {
        "id": f"공통--{MAJOR}", "school": f"{len(schools)}개 대학 공통", "name": MAJOR,
        "develops": develops, "schools": schools,
        "subject_schools": {r["표준과목"]: int(r["대학수"]) for _, r in common.iterrows()},
    }


def apply(majors: list[dict]) -> list[dict]:
    """대학별 통계학과 노드를 빼고 공통 노드를 넣는다."""
    return [m for m in majors if m["name"] != MAJOR] + [common_node()]


def main() -> None:
    path = DATA / "graph.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    graph["majors"] = apply(graph["majors"])
    major_skills = {s for m in graph["majors"] for s in m["develops"]}
    job_skills = {s for j in graph["jobs"] for s in j["requires"] + j["prefers"]}
    graph["skills"] = sorted(major_skills | job_skills | set(PARENT.values()))
    path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    node = graph["majors"][-1]
    print(f"{node['school']} {node['name']} → 전공 {len(graph['majors'])}개")
    for skill, subjects in node["develops"].items():
        print(f"  {skill}: {', '.join(subjects)}")


if __name__ == "__main__":
    main()

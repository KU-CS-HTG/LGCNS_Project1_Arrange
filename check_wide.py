"""check_wide.py — 다대학·다기업 그래프로 앱의 추천을 확인한다 (원본 그래프는 check.py).

실행:  python check_wide.py      # 학생 13명 × 2번, LLM 약 28회

기대하는 전공(evals/wide_cases.json)은 관심사만 보고 AI(Claude)가 정했다. 3위 안에 하나라도 들고
관심사의 역량(expect_tags)이 모두 잡혀야 통과다.
직무는 정답을 정하지 않았으므로 출력을 보고 판단한다.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GRAPH_PATH", str(ROOT / "data_multi" / "work24" / "graph_multi_all.json"))
if not Path(os.environ["GRAPH_PATH"]).exists():
    raise SystemExit("graph_multi_all.json 이 없습니다. python build_majors_multi.py 를 먼저 실행하세요.")

from questions import STUDENT_WORDS  # noqa: E402
from vocab_ext import canonicalize_ext  # noqa: E402
import app  # noqa: E402  (GRAPH_PATH 를 정한 뒤에 불러야 한다)

if not app.WIDE:
    raise SystemExit("GRAPH_PATH 가 다대학 그래프가 아닙니다. 새 터미널에서 다시 실행하세요.")


def judge(case: dict, r: dict) -> tuple[bool, list[str]]:
    if case.get("expect_followup"):
        return "followup" in r and not r["unmatched"], []
    if "expect_unmatched" in case:
        return all(any(w in u for u in r.get("unmatched", [])) for w in case["expect_unmatched"]), []
    top = [m["name"] for m in r.get("ranking", [])[:3]]
    tags = set(r.get("tags", []))
    read = set(case.get("expect_tags", [])) <= tags and not set(case.get("forbid_tags", [])) & tags     # 관심사를 빠뜨리지 않았나
    told = not any(w in STUDENT_WORDS or canonicalize_ext(w) for w in r.get("unmatched", []))         # 이을 수 있는데 못 이었다고 하지 않았나
    return bool(set(top) & set(case["expect_major_top3"])) and read and told, top


def main() -> None:
    cases = json.loads((ROOT / "evals" / "wide_cases.json").read_text(encoding="utf-8"))
    app.graph_meta()                                             # 동시에 부르기 전에 그래프를 한 번 읽어 둔다
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda c: app.run(c["answers"], {}), cases * 2))
    passed = same = 0
    for c, r, again in zip(cases, results, results[len(cases):]):
        ok, top = judge(c, r)
        stable = set(r.get("tags", [])) == set(again.get("tags", [])) and judge(c, again)[1] == top and ("followup" in r) == ("followup" in again)
        passed, same = passed + ok, same + stable
        print(f"\n{'✓' if ok else '✗'} #{c['id']} {c['note']}\n  답: {' / '.join(c['answers'])}")
        if "followup" in r:
            print(f"  되물음: {r['followup']}")
        else:
            print(f"  역량: {', '.join(r['tags']) or '-'}" + (f" | 못 넣은 관심사: {', '.join(r['unmatched'])}" if r.get("unmatched") else ""))
            if r.get("empty"):
                print("  추천 없음")
            else:
                print("  전공: " + ", ".join(f"{m['name']}({m['score']:.2f})" for m in r["ranking"][:3]))
                for j in r["jobs"]:
                    print(f"  직무: {j['score']:.2f} {j['company']} | {j['role'][:40]} | 맞음 {', '.join(j['have'] + list(j['family'])) or '-'} | 부족 {', '.join(j['gap'][:6]) or '-'}")
                if r["no_jobs"]:
                    print(f"  신입 공고가 없는 관심 역량: {', '.join(r['no_jobs'])}")
        if not ok:
            print(f"  ← 기대: 전공 {c.get('expect_major_top3', '-')}, 역량 {c.get('expect_tags', '-')}, 못 넣은 관심사 {c.get('expect_unmatched', '-')}, 되물음 {c.get('expect_followup', False)}")
        if not stable:
            print(f"  ! 두 번째에는 달랐음: 역량 {again.get('tags')}, 전공 {judge(c, again)[1]}")
    print(f"\n통과 {passed}/{len(cases)}, 두 번 모두 같은 결과 {same}/{len(cases)}")

    print("\n■ 설명 문단 예시")
    for r in [x for x in results[:len(cases)] if x.get("job")][:2]:
        print(f"\n[{r['major']['name']} → {r['job']['role']}]\n" + "".join(app.explain_stream(r)))


if __name__ == "__main__":
    main()

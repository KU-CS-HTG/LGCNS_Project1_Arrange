"""과목 → 역량 추출을 여러 LLM 으로 해 보고 정답표와 비교한다.

실행 (.env 에 OPENAI_API_KEY 필요):
    python compare_models.py            # 물어보고 채점. 받은 답은 저장되어 다시 실행해도 또 부르지 않는다
    python compare_models.py detail     # 틀린 답과 놓친 역량까지 모두 출력

정답표 evals/major_skill_answers.json — 16개 학과. 과목명만 보고 사람 대신 AI(Claude)가 정했다.
    필수: 과목명이 그 역량을 바로 가리킨다. 답하지 않으면 '놓침'
    허용: 보기에 따라 맞을 수 있다. 답해도 안 해도 채점하지 않는다
    그 밖의 답은 모두 '틀림'
프롬프트와 과목 묶음(12개)은 build_majors_multi.py 와 같다. 앱이 쓰는 그래프와 build_majors_multi.py 가 저장한 답은 건드리지 않는다.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import pandas as pd

import build_graph_majors as bgm
from vocab_ext import SUBJECT_EXTRA, subject_skills, valid_via

ROOT = Path(__file__).resolve().parent
ANSWERS = ROOT / "evals" / "major_skill_answers.json"
SAVED = ROOT / "data_multi" / "model_compare.json"
CHUNK, REPEAT, WORKERS = 12, 3, 6
# 이름: (모델, 설정, 입력 가격, 출력 가격) — 가격은 100만 토큰당 달러 (2026-12-23 검색. 바뀔 수 있다)
MODELS = {
    "4o-mini": ("gpt-4o-mini", {"temperature": 0}, 0.15, 0.60),
    "6-luna 추론 없음": ("gpt-6-luna", {"reasoning_effort": "none", "temperature": 0}, 0.10, 0.50),
    "6-luna 추론 medium": ("gpt-6-luna", {"reasoning_effort": "medium"}, 0.10, 0.50),
}
ORIGINAL = {s for s, _ in SUBJECT_EXTRA} | {"Optics"}      # 규칙으로 더하는 역량 중 정답표가 다루는 것 (원본 어휘)


def ask(chain, major: str, part: list[str]) -> dict:
    start = time.time()
    out = chain.invoke({"major": f"{major}과", "n": len(part), "subjects": "\n".join(f"- {s}" for s in part)})
    if out["parsed"] is None:
        raise ValueError(f"형식이 맞지 않는 답: {out['parsing_error']}")
    use = out["raw"].usage_metadata or {}
    return {"skills": [s.model_dump() for s in out["parsed"].skills], "초": round(time.time() - start, 2),
            "입력": use.get("input_tokens", 0), "출력": use.get("output_tokens", 0)}


def collect(answers: dict) -> dict:
    saved = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    saved = {k.replace("4o-mini (지금)|", "4o-mini|", 1): v for k, v in saved.items()}      # 모델을 바꾸기 전에 저장한 이름
    for label, (model, options, *_) in MODELS.items():
        todo = [(f"{label}|{run}|{major}|{'/'.join(a['과목'][i:i + CHUNK])}", major, a["과목"][i:i + CHUNK])
                for run in range(REPEAT) for major, a in answers.items() for i in range(0, len(a["과목"]), CHUNK)]
        todo = [t for t in todo if t[0] not in saved]
        if not todo:
            continue
        print(f"{label}: {len(todo)}번 묻는 중 ...", flush=True)
        chain = bgm.build_chain(model, include_raw=True, **options)
        try:                                                    # 설정이나 권한 문제면 한 번만 부르고 알린다
            saved[todo[0][0]] = ask(chain, *todo[0][1:])
        except Exception as e:
            print(f"  ! 이 모델은 건너뜁니다. {type(e).__name__}: {str(e)[:300]}")
            continue
        failed = 0
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = {pool.submit(ask, chain, major, part): key for key, major, part in todo[1:]}
            for job in as_completed(jobs):
                try:
                    saved[jobs[job]] = job.result()
                except Exception as e:
                    failed += 1
                    print(f"  ! 실패 {jobs[job].split('|')[2]}: {type(e).__name__} {str(e)[:120]}")
        SAVED.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        if failed:
            print(f"  ! {failed}번 실패. 다시 실행하면 실패한 것만 묻습니다")
    return saved


def with_rules(found: dict[str, list[str]], subjects: list[str]) -> dict[str, list[str]]:
    """build_majors_multi.py 처럼 과목명 규칙으로 거르고 더한다. 정답표에 없는 새 역량(Economics 등)은 뺀다."""
    kept = {s: v for s, via in found.items() if (v := valid_via(s, via))}
    for s, via in subject_skills(subjects).items():
        if s in ORIGINAL:
            kept[s] = list(dict.fromkeys(kept.get(s, []) + via))
    return kept


def score(found: dict[str, dict], answers: dict) -> dict:
    """found = {학과: {역량: 근거 과목}}. 역량은 옳은 근거가 하나라도 있으면 맞힌 것으로 본다."""
    must = hit = given = wrong = links = link_hit = 0
    missed, bad = [], []
    for major, a in answers.items():
        ok = {(s, v) for part in ("필수", "허용") for s, via in a[part].items() for v in via}
        for s, via in a["필수"].items():
            got = found[major].get(s, [])
            must, links, link_hit = must + 1, links + len(via), link_hit + len(set(via) & set(got))
            if any((s, v) in ok for v in got):
                hit += 1
            else:
                missed.append(f"{major} {s}")
        for s, via in found[major].items():
            given += 1
            if not any((s, v) in ok for v in via):
                wrong += 1
                bad.append(f"{major} {s} ← {', '.join(via[:3])}")
    return {"찾은 역량": hit / must, "틀린 역량": wrong, "답한 역량": given, "찾은 근거 과목": link_hit / links, "missed": missed, "bad": bad}


def main(detail: bool) -> None:
    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))
    saved = collect(answers)
    asks = sum(-(-len(a["과목"]) // CHUNK) for a in answers.values())
    rows, notes = {"LLM의 답만": [], "규칙까지 적용한 뒤 (실제로 쓰는 결과)": []}, []
    use = []
    for label, (_, _, price_in, price_out) in MODELS.items():
        runs = []
        for run in range(REPEAT):
            keys = [f"{label}|{run}|{m}|{'/'.join(a['과목'][i:i + CHUNK])}" for m, a in answers.items() for i in range(0, len(a["과목"]), CHUNK)]
            calls = [(k, saved[k]) for k in keys if k in saved]
            if len(calls) < asks:
                break                                           # 다 받지 못한 회차는 채점하지 않는다
            got = {m: [] for m in answers}
            for k, v in calls:
                got[k.split("|")[2]] += v["skills"]
            runs.append(({m: {s["skill"]: s["via"] for s in bgm.filter_skills(got[m], a["과목"])} for m, a in answers.items()}, [v for _, v in calls]))
        if not runs:
            print(f"{label}: 받은 답이 모자라 채점하지 않습니다")
            continue
        for title, change in (("LLM의 답만", lambda f, s: f), ("규칙까지 적용한 뒤 (실제로 쓰는 결과)", with_rules)):
            found = [{m: change(f[m], a["과목"]) for m, a in answers.items()} for f, _ in runs]
            each = [score(f, answers) for f in found]
            sets = [{(m, s) for m, d in f.items() for s in d} for f in found]
            same = [len(a & b) / max(len(a | b), 1) for a, b in combinations(sets, 2)]
            mean = lambda k: sum(e[k] for e in each) / len(each)
            rows[title].append({"모델": label, "찾은 역량": f"{mean('찾은 역량'):.0%}", "찾은 근거 과목": f"{mean('찾은 근거 과목'):.0%}",
                                "답한 역량": f"{mean('답한 역량'):.1f}개", "그중 틀린 역량": f"{mean('틀린 역량'):.1f}개",
                                "다시 물었을 때 같은 정도": f"{sum(same) / len(same):.0%}" if same else "-", "회차": len(each)})
            notes.append((title, label, each))
        calls = [v for _, c in runs for v in c]
        cost = sum(v["입력"] * price_in + v["출력"] * price_out for v in calls) / 1e6 / len(calls)
        use.append({"모델": label, "1번에 걸린 시간": f"{sum(v['초'] for v in calls) / len(calls):.1f}초", "평균 입력 토큰": round(sum(v["입력"] for v in calls) / len(calls)),
                    "평균 출력 토큰": round(sum(v["출력"] for v in calls) / len(calls)), "1,000번 비용": f"${cost * 1000:.2f}"})
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.unicode.east_asian_width", True)
    print(f"\n정답표: {len(answers)}개 학과, 과목 {sum(len(a['과목']) for a in answers.values())}개, 필수 역량 {sum(len(a['필수']) for a in answers.values())}개")
    for title, r in rows.items():
        print(f"\n■ {title}")
        print(pd.DataFrame(r).to_string(index=False))
    print("\n■ 시간과 비용 (캐시 할인은 빼고 계산)")
    print(pd.DataFrame(use).to_string(index=False))
    for title, label, each in notes:
        if detail or title == "LLM의 답만":
            count = lambda k: sorted({x: sum(x in e[k] for e in each) for e in each for x in e[k]}.items(), key=lambda t: (-t[1], t[0]))
            for name, key in (("틀림", "bad"), ("놓침", "missed")):
                items = count(key)
                shown = items if detail else items[:15]
                print(f"\n[{label}] {title} — {name} {len(items)}가지 (괄호는 {len(each)}번 중 나온 횟수)")
                for x, n in shown:
                    print(f"  ({n}) {x}")


if __name__ == "__main__":
    main(detail=sys.argv[1:] == ["detail"])

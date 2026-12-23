"""questions.py — 모든 계열용 질문. 다대학·다기업 그래프로 실행할 때만 쓴다 (원본 graph.json 은 app.py 의 기존 질문 그대로).

질문 문구를 바꾸려면 이 파일만 고치면 된다.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from vocab_ext import canonicalize_ext

# 3번 질문의 선택지: (보여줄 말, 여기에 맞는 전공이 기르는 역량)
#   원본의 ①②③ 은 태그 1개로 바뀌었는데, ③ Project Management 는 기르는 전공이 없어 답이 버려졌다 (2026-12-22).
#   그래서 태그로 바꾸지 않고, 이미 관심사와 이어진 전공들 사이의 순위에 반영한다 (lean_rerank).
LEANS: dict[str, tuple[str, set[str]]] = {
    "1": ("숫자나 자료를 분석하기", {"Data Analysis", "Statistics", "Economics", "Accounting", "Finance"}),
    "2": ("기계·프로그램·제품을 만들거나 고치기", {"Mechanical Engineering", "Electrical Engineering", "Programming", "Materials Engineering",
                                   "Chemical Engineering", "Construction", "Manufacturing"}),
    "3": ("사람을 만나고 일을 이끌기", {"Management", "Marketing", "Human Resources", "International Trade", "Law", "Hospitality",
                            "Business Strategy"}),
    "4": ("글·그림·영상으로 표현하기", {"Design", "Graphic Design", "UI/UX Design", "Media Content"}),
    "5": ("건강과 안전을 돌보기", {"Life Science", "Pharmaceutical Science", "Food Science", "Occupational Safety"}),
}
MARKS = "①②③④⑤"

QUESTIONS = [
    "요즘 관심 있거나 더 알아보고 싶은 분야가 있어? 여러 개도 좋아. (예: 식품, 패션, 법, 기계, 생명과학, 데이터)",
    "재미있게 들은 과목이나 직접 해 본 활동이 있어? (예: 화학 실험, 옷 만들기, 영상 편집, 코딩, 동아리 회계)",
    "다음 중 어떤 일이 더 끌려? 번호로 골라줘. 2개까지 괜찮아.\n"
    + "\n".join(f"  {m} {label}" for m, (label, _) in zip(MARKS, LEANS.values())),
]
FOLLOWUP = ("아직 전공과 이을 만한 내용을 못 찾았어. 이 중에 조금이라도 궁금한 게 있어? "
            "(식품·건강 / 법·경제 / 경영·마케팅 / 디자인·콘텐츠 / 기계·전기·건축 / 화학·소재 / 컴퓨터·데이터 / 관광·서비스)")

TAG_SYSTEM = """고등학생의 답변에서 역량 태그를 뽑습니다.
반드시 다음 목록에 있는 태그만 사용하세요: {tag_list}
규칙:
1. 답변에 **직접 근거가 있는 태그만** 고릅니다. '옷 만들기'는 Fashion 의 근거지만 Marketing 의 근거는 아닙니다.
2. 개수를 채우려 하지 마세요. 근거가 1개면 1개만 냅니다. 보통 1~3개, 최대 5개입니다.
3. 목록에 없는 말은 tags 에 만들지 마세요. 억지로 가까운 태그로 바꾸지도 마세요.
4. [관심 분야]에서 학생이 관심 있다고 한 분야를 interests 에 답변에 쓰인 말 그대로, 하나씩 모두 적습니다 (예: 기계, 음악).
   싫다고 한 분야와 '잘 모르겠어' 같은 말은 적지 않습니다.
5. interests 중 맞는 태그가 없는 것은 unmatched 에도 적습니다 (예: 음악). 이미 태그로 바꾼 분야는 unmatched 에 적지 않습니다."""


class WideTags(BaseModel):
    tags: list[str] = Field(description="답변에 직접 근거가 있는 태그만. 근거 없으면 넣지 않는다. 최대 5개", max_length=5)
    interests: list[str] = Field(default_factory=list, description="관심 있다고 한 분야를 하나씩 모두. 답변에 쓰인 말 그대로. 없으면 빈 목록")
    unmatched: list[str] = Field(default_factory=list, description="맞는 태그가 없는 관심 분야. 답변에 쓰인 말 그대로. 없으면 빈 목록")


# 공고에는 잘 안 나오지만 학생이 자주 쓰는 말. 사전(vocab_ext)이 못 잡는 것만, 글자가 똑같을 때만 쓴다
STUDENT_WORDS = {"법": "Law", "법률": "Law", "약": "Pharmaceutical Science", "안전": "Occupational Safety", "주식": "Finance",
                 "유튜브": "Media Content", "데이터": "Data Analysis", "여행": "Hospitality", "관광": "Hospitality"}
DONT_KNOW = re.compile(r"모르|모름|딱히|없(어|음|다|습니다)")


def link_interests(res: WideTags, text: str, known: set[str]) -> tuple[list[str], list[str]]:
    """LLM 의 답 → (태그, 이을 수 없는 관심사). 관심사는 LLM 이 고른 태그에만 맡기지 않고 사전으로 한 번 더 찾는다.

    '인공지능이랑 게임' 에서 LLM 이 Python 만 고르고 인공지능을 빠뜨린 일, '소방' 을 태그로 바꾸고도 못 이었다고 적은 일이
    있었다 (2026-12-23, check_wide.py). 답변에 없는 말은 버린다.
    """
    tags, missed = [t for t in res.tags if t in known], []
    for word in dict.fromkeys(w.strip() for w in res.interests + res.unmatched):
        if not word or word not in text or DONT_KNOW.search(word):
            continue
        found = canonicalize_ext(word) or [STUDENT_WORDS.get(word, "")]
        found = [s for s in found if s in known]
        tags += found
        if not found and word in res.unmatched:
            missed.append(word)
    return list(dict.fromkeys(tags)), missed


def answers_text(answers: list[str]) -> str:
    """답변에 어느 질문의 답인지 붙인다. answers[2] 는 번호 답이라 규칙(lean_keys)으로 따로 읽는다."""
    labels = {0: "[관심 분야] ", 1: "[과목·활동] "}
    return "\n".join(labels.get(i, "[관심 분야] ") + a for i, a in enumerate(answers) if i != 2 and a.strip())


def lean_keys(answer: str) -> list[str]:
    """'3', '③', '1번이랑 3번' → ['3'], ['3'], ['1', '3']. 앞의 2개만 쓴다."""
    found = re.findall(r"[1-5]", (answer or "").translate(str.maketrans(MARKS, "12345")))
    return list(dict.fromkeys(found))[:2]


def lean_skills(keys: list[str]) -> set[str]:
    return set().union(*(LEANS[k][1] for k in keys))


LEAN_SHARE = 0.15   # 관심사 점수를 1 로 볼 때 3번 답의 몫. 비슷한 전공끼리만 순서가 바뀌고, 관심사를 뒤집지는 못한다


def lean_rerank(ranking: list[dict], keys: list[str]) -> list[dict]:
    """관심사로 이어진 전공들 가운데, 고른 쪽의 과목이 3개 이상인 전공을 앞으로.

    1~2개도 쳐 주면 '식품 + 분석' 에서 경제 과목 2개인 가정교육과가 식품공학과를 앞선다 (2026-12-22 시험).
    """
    if not keys:
        return ranking
    from graph_store import EVIDENCE_FULL, _load
    develops = {m["id"]: m["develops"] for m in _load()["majors"]}
    wanted, out = lean_skills(keys), []
    for m in ranking:
        via = {s: subs for s, subs in develops[m["id"]].items() if s in wanted}
        fit = len({x for subs in via.values() for x in subs}) >= EVIDENCE_FULL
        hits = sorted(via, key=lambda s: (-len(via[s]), s))[:2] if fit else []
        out.append({**m, "score": (m["score"] + LEAN_SHARE * fit) / (1 + LEAN_SHARE), "lean_hits": hits})
    return sorted(out, key=lambda m: (-m["score"], -m["evidence_count"]))


def without_jobs(tags: list[str], career_type: str = "신입") -> list[str]:
    """관심 역량 중 이것을 요구하는 신입 공고가 하나도 없는 것. 직무가 관심사와 달라 보이는 이유를 카드에 적는다."""
    from graph_store import _load
    asked = {s for j in _load()["jobs"] if career_type in (j.get("career_type") or "") for s in j["requires"] + j["prefers"]}
    return [t for t in tags if t not in asked]


def related_majors(word: str, limit: int = 3) -> list[str]:
    """역량으로는 못 잇지만 이름에 그 말이 들어간 전공 ('환경' → 환경공학과)."""
    from graph_store import _load
    return [m["name"] for m in _load()["majors"] if len(word) >= 2 and word in m["name"]][:limit]


ORIENTATION_SYSTEM = ("당신은 고등학생의 진로 성향을 판단하는 상담 AI입니다.\n"
                      "아래 [학생 프로필]을 보고, 학생이 가장 끌려 할 일을 하나 고르세요.\n\n"
                      + "\n".join(f"- {k}: {label}" for k, (label, _) in LEANS.items())
                      + "\n\n규칙:\n1. 프로필에 직접적인 근거가 있을 때만 고르세요. 근거가 약하면 choice 를 null 로 반환하세요.\n"
                        "2. 어려워하는 것(약점)은 판단에 쓰지 마세요.\n"
                        "3. evidence 에는 판단 근거가 된 프로필의 문장을 그대로 적으세요.")

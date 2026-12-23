"""이 프로젝트가 쓰는 LLM. 모델을 바꾸려면 여기만 고치면 된다.

gpt-4o-mini 에서 바꿨다 (2026-12-23). 과목 → 역량 추출을 16개 학과로 비교한 결과: 찾은 역량 63% → 88%, 틀린 역량 14.3개 → 0개 (compare_models.py).
공고 추출과 앱의 대화는 비교하지 않고 같은 모델로 맞춘 것이다. 공고는 python build_jobs_multi.py compare 로 전후를 볼 수 있다.
예전에 쓰던 seed 는 뺐다. OpenAI 가 지원 중단을 예고한 설정이고 새 모델에서 되는지 확인되지 않았다.
"""
from __future__ import annotations

MODEL = "gpt-6-luna"
OPTIONS = {"reasoning_effort": "none", "temperature": 0}      # 추론 없음
OLD_MODEL = "gpt-4o-mini"


def chat(**options):
    """설정된 모델. 일부만 다르게 쓸 때는 chat(temperature=0.3) 처럼 준다."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=MODEL, **{**OPTIONS, **options})

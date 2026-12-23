"""확장 어휘 — 원본 vocab.py 는 그대로 두고, LG 밖 공고까지 다룰 때만 쓴다.

원본은 표현이 사전과 정확히 같아야 잡는다. 그런데 공고의 표현은 '품질 관리', '품질 개선 업무', 'QA 오퍼레이션' 처럼
제각각이라 대부분 놓친다. 여기서는 (1) 원본 사전 → (2) 아래 키워드 규칙 순으로 본다. 한 표현이 여러 역량에 걸릴 수 있다.

새 역량을 넣는 기준 (python vocab_ext.py 로 검사)
  - 2개 이상 회사의 공고에 나온다 (LG 계열사는 모두 합쳐 1곳으로 센다)
  - 그 역량을 기르는 과목이 있는 표준학과가 있다
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from vocab import CANON, PARENT, canonicalize

# (역량, 공고 표현 규칙, 과목명 규칙, 상위 역량)
NEW: list[tuple[str, str, str, str | None]] = [
    ("Quality Management", r"(?<!데이터 )(?<!서비스 )(?<!무선망 )품질(?! 지표)|\bQA\b|\bSQM\b|불량|(치수|외관).*검사|^검사 업무|검사 및 성적서", r"품질|신뢰성공학", "Industrial Engineering"),
    ("Production Management", r"생산 ?(및 |현장 ?)?(관리|운영|계획|실적|업무|시스템|성|데이터|관련)|생산$|제조.*운영|제조 및 공정", r"생산(관리|운영|계획|시스템|경영)|제조(관리|시스템)", "Industrial Engineering"),
    ("Industrial Engineering", r"산업공학|\bPI\(|프로세스 개선|5S|이산사건", r"산업공학|작업(관리|측정)|인간공학|경영과학|공정관리", None),
    ("Supply Chain Management", r"구매|물류(?!.*(설비|장비))|재고|조달|공급망|\bSCM\b|입·?출고|입고|(?<!부)자재|(?<!인재 )소싱|협력사", r"물류|공급망|공급사슬|구매|재고|SCM", None),
    ("International Trade", r"통관|무역|관세|수출입|Tariff", r"무역|관세|통관(?!제)|국제(상무|통상|거래)|수출입", None),
    ("Occupational Safety", r"안전 ?(관리|공학|CM)|산업안전|안전 관련|\bEHS\b|방재|소방|산업재해|보건 ?관리|산업보건", r"산업안전|안전공학|(?<!아동)(?<!유아)안전관리|소방|방재(?!정)|방화|산업(보건|위생)|위험물|화재", None),
    ("Facility Maintenance", r"설비.*(관리|유지|운전|운영|보전|메인|보존|점검)|시설.*(관리|운영)|유틸리티|예방보전|정비|장비.*(유지보수|점검)|부품 교체", r"설비|보전(?!생물)|플랜트|유지관리", "Mechanical Engineering"),
    ("HVAC", r"공조|냉동|공기조화|냉각구조|열유동", r"공기조화|공조|냉동|열전달|건축(설비|환경)", "Mechanical Engineering"),
    ("Construction", r"건축(?!.*아키)|시공|(구조|기계|전기|공정)CM|증축", r"건축|(?<!도)시공|토목|건설|철근콘크리트", None),
    ("Law", r"법무|법률|(?<!관련 )법규|법령|컴플라이언스|공정거래|하도급|노동법|특허|법적|계약서|인허가", r"^(?!.*(의료|보건|식품|수산|동물|수의|약사|건축|소방|원자력|관광|장애|이민|항공)).*((민|상|형|헌|노동|행정|소송|세|국제|경제|회사|지식재산|저작권|특허)법|법학|법률|법규|법령)", None),
    ("Pharmaceutical Science", r"약학|의약품|제약|제제|신약|임상|약국", r"약물|약리|약학|제약|(?<!소화)약제|의약|임상약", None),
    ("Life Science", r"생명과학|바이오|생물|실험동물|대사체|비임상", r"(?<!고)생물학|생화학|생명과학|분자생물|세포|미생물|유전", None),
    ("Food Science", r"식품|영양사|조리|식당|식음", r"^(?!.*(동물|어류|스포츠|운동)).*(식품|영양|조리|급식)", None),
    ("Economics", r"경제(?!성)", r"경제(?!성)", None),
    ("Business Strategy", r"(사업|경영|기업).*(전략|기획|발굴|개발|기회|모델|환경 분석)|(?<!이행 )(?<!보안 )전략 수립|경영 ?관리|경영지원|신사업|KPI|경영진단|AX 전략|DT 전략", r"경영전략|전략경영|사업계획|경영정책", "Management"),
    ("Real Estate", r"부동산", r"부동산", None),
    ("Hospitality", r"객실|호텔|예약|카지노|관광|퇴실|레포츠", r"관광|호텔|호스피탈리티|항공(객실|서비스)|외식|카지노|서비스실무", None),
    ("Media Content", r"콘텐츠|홍보|광고|미디어|영상(?! ?(/의료|장비|분석|처리|인식|검출|데이터))|Premiere|스토리텔링", r"콘텐츠|광고|홍보|PR|(?<!멀티)(?<!3D)미디어(?! ?독일|영어)|(?<!공명)(?<!초음파)(?<!조영)(?<!방사선)(?<!보건)영상(?!학|해부|의학|진단|정보|처리)|(?<!기내)방송|스토리텔링", None),
    ("UI/UX Design", r"UI/UX|Figma|디자인 시스템|웹 디자인", r"UX|UI|사용자|인터페이스|인터랙션|웹디자인", "Design"),
    ("Graphic Design", r"그래픽|시각 디자인|일러스트|포토샵|Photoshop|Illustrator|(브랜드|패키지|전집|홍보물) ?디자인", r"(?<!컴퓨터)그래픽|컴퓨터 ?그래픽(?!스)|시각디자인|타이포|편집디자인|일러스트|패키지|브랜드디자인", "Design"),
    # 의류학·패션디자인학의 핵심 역량이라 회사가 1곳(컬리)뿐이어도 남긴다 — 기준의 유일한 예외
    ("Fashion", r"패션|의류", r"패션|의류|의복|텍스타일|복식", None),
]

# 검사에서 떨어져 넣지 않은 것 (2026-12-22): 용접(과목이 있는 전공 없음 → Materials Engineering 으로 묶음),
#   지식재산(LG 에만 있음 → Law 로 묶음), 환경공학·양자컴퓨팅(한 회사에만 있음), Excel 등 문서 도구(기르는 전공이 없음)

# 원본에 이미 있는 역량을 더 넓게 잡는 규칙
EXISTING: list[tuple[str, str]] = [
    ("Cloud", r"클라우드|\bCloud\b|HelmChart|ArgoCD|\bECS\b|\bIaC\b|K8S"), ("AWS", r"\bAWS\b"), ("Kubernetes", r"K8S"), ("CI/CD", r"CI/CD"),
    ("Security", r"보안(?!.*서비스 품질)|정보보호|모의 ?해킹|모의 공격|취약점|접근 ?(권한|제어)|인증[·/ ]*(및 )?(권한|계정|인가)|Identity|\bSSO\b|OAuth"), ("Network", r"네트[워웍]|TCP/IP|\bDNS\b|무선망"),
    ("Machine Learning", r"\bAI\b|딥러닝|인공지능|DL/ML|VLM|Generative"), ("Deep Learning", r"딥러닝|Deep Learning|DL/ML"),
    ("Computer Vision", r"Vision|객체 인식|시각 AI|영상 ?(처리|인식)"), ("LLM", r"\bLLM\b|생성형|GenAI|언어 AI|Agentic|AI Agent"),
    ("Data Analysis", r"데이터.*(분석|해석)|Tableau|Spotfire|Google Analytics|\bBI\b|지표 분석|예측 모[형델]"), ("Database", r"\bDB\b|MS-SQL|DBeaver|데이터 (아키텍처|플랫폼)|Delta Lake"),
    ("Data Modeling", r"데이터.*모델링"), ("Statistics", r"통계|\bSAS\b|\bSPSS\b|실험 설계"),
    ("Programming", r"프로그래밍 언어|\bC/C\b|JSP|ASP\.Net|Objective-C|PRO-C|HTML|\bCSS\b|Powershell|FastAPI"), ("C", r"C언어|C/C\+\+|PRO-C"), ("C++", r"C\+\+"), ("C#", r"C#"), ("Java", r"\bJava\b(?!Script)|JSP"),
    ("Software Engineering", r"(S/W|SW|소프트웨어|애플리케이션|Application|플랫폼|웹|시스템 및 서비스|IT시스템|백엔드|Back-end).*(개발|연구|설계|현대화)|컴퓨터공학|요구사항 (분석|정의)|시스템 분석"),
    ("Operating Systems", r"Linux|운영체제"), ("ERP", r"\bERP\b"), ("SAP", r"\bSAP\b"), ("Project Management", r"프로젝트.*(관리|총괄)|Project Manag|\bPMO?\b"),
    ("Agile", r"Agile"), ("MSA", r"\bMSA\b"), ("Git", r"Gitlab"), ("ROS", r"\bROS\b"),
    ("Robotics", r"로봇|로보틱스"), ("Control Engineering", r"제어(?! 플랫폼)|계측공학"), ("PLC", r"\bPLC\b"), ("Automation", r"자동화(?!.*(인프라|도구|S/W|운영))"), ("Digital Twin", r"Digital Twin|디지털 ?트윈"),
    ("Mechanical Engineering", r"기계(?! 장비)|자동차공학|열역학|구조 해석|금형"), ("Mechanical Design", r"기구 ?설계|기구 부품|도면|3D (설계|CAD|modeling)|(제품|부품|장비|기계|설비) ?설계|치수 공차|UG/NX|기계설계|CATIA"), ("CATIA", r"CATIA"), ("Creo", r"Creo"), ("AutoCAD", r"AutoCAD"),
    ("Electrical Engineering", r"전기(?!화학|차| 화학)|전자(?!기)|회로|\bHW\b|H/W|하드웨어|Embedded|MCU|전장"), ("Power Systems", r"전력"), ("BMS", r"\bBMS\b"), ("Telecommunications", r"3GPP|광통신|전파|Open5GS|SrsLTE|통신 관리|네트워크·통신"),
    ("Semiconductor", r"반도체|PECVD|PEALD|플라즈마|\bIC\b"), ("Display", r"Display|Panel|Touch"), ("Optics", r"광학"),
    ("Electrochemistry", r"전기 ?화학|배터리|전지|전극|양극|\bCell\b|셀 (개발|설계)"), ("Process Engineering", r"공정(?!거래|CM| 물류)"), ("Materials Engineering", r"소재|재료|재질|용접"), ("Metallurgical Engineering", r"금속"),
    ("Chemical Engineering", r"화학(?!.*시뮬)"), ("Manufacturing", r"생산/제조|제조$|생산 ?기술|스마트팩토리|지능형 공장|디지털 제조|제조 (기술|도메인|AI|공정)|설비 (개발|제작|기술)"),
    ("Simulation", r"시뮬레이[션터]|Simulat|가상 검증"), ("MATLAB", r"MATLAB"), ("Simulink", r"Simulink"), ("CFD", r"\bCFD\b"), ("SEM", r"\bSEM\b"), ("Optimization", r"Gurobi|Xpress"),
    ("Accounting", r"회계|세무|결산|원가(?! ?(/|절감|개선|경쟁력|혁신))|감사(?!.*(규제|법))"), ("Finance", r"재무|자금|금융|여신|증권|공시|\bIR\b|주주|투자|Valuation|가치 평가|채권"), ("Human Resources", r"인사(?!이트)|\bHR(D|BP)?\b|노무|노사|노경|채용|노동|취업규칙|단체교섭|복리후생|조직문화"),
    ("Marketing", r"마케팅|시장 ?(및|분석|조사|동향)|브랜딩|브랜드(?! ?디자인)|상품 ?(기획|개발)|신제품 기획|프로모션|캠페인"), ("Digital Marketing", r"퍼포먼스|이커머스|Google (Analytics|Search)|Adobe Analytics|\bSNS\b|디지털·소셜"),
    ("Sales", r"영업|Sales(?!force)|세일즈|거래처|고객 (발굴|관계)|판매채널|수주"), ("Design", r"디자인"),
]

RULES = [(s, re.compile(p, re.I)) for s, p, *_ in NEW] + [(s, re.compile(p, re.I)) for s, p in EXISTING]
PARENT_EXT: dict[str, str] = {**PARENT, **{s: up for s, _, _, up in NEW if up}}
SKILLS_EXT: list[str] = sorted(set(CANON.values()) | {s for s, *_ in NEW})

_unknown = [s for s, _ in EXISTING if s not in set(CANON.values())]
assert not _unknown, f"원본 어휘에 없는 이름: {_unknown}"


def canonicalize_ext(term: str) -> list[str]:
    """표현 하나 → 역량 목록. 상위 역량은 하위가 잡혔으면 뺀다 (그래프의 IS_A 가 이어 준다)."""
    exact = canonicalize(term, strict=True)
    if exact:
        return [exact]
    hits = list(dict.fromkeys(s for s, p in RULES if p.search(term)))
    uppers = {PARENT_EXT.get(s) for s in hits}
    return [s for s in hits if s not in uppers]


# 원본 어휘의 역량인데 LLM 이 과목에서 자주 놓치는 것 (통계학과 '통계프로그래밍' → Programming).
#   과목 묶음이 조금만 바뀌어도 LLM 의 답이 달라진다 (반도체공학과의 '반도체소자' 등 4과목 중 1과목만 인정한 일, 2026-12-23).
#   그래서 과목명에 역량이 그대로 적힌 것은 규칙으로 더한다. 뺀 말은 실제로 잘못 걸린 과목 (교'통계'획, 사'회계'층론, 논리회로)
SUBJECT_EXTRA: list[tuple[str, str]] = [
    ("Programming", r"프로그래밍"), ("Software Engineering", r"소프트웨어 ?공학"), ("Operating Systems", r"운영체제"),
    ("Database", r"데이터 ?베이스"), ("Network", r"네트워크"), ("Algorithm", r"알고리즘"), ("Data Structure", r"자료구조"),
    ("Computer Architecture", r"컴퓨터 ?구조"), ("Security", r"^(?!건강).*(정보보호|보안)"),
    ("Machine Learning", r"기계학습|머신 ?러닝"), ("Deep Learning", r"딥러닝"), ("Computer Vision", r"컴퓨터 ?비전|영상처리"),
    ("Data Analysis", r"데이터 ?(분석|마이닝|시각화)"), ("Statistics", r"(?<!교)통계(?!적|물리)|계량(경제|분석)|자료분석"),
    ("Semiconductor", r"반도체"), ("Electrical Engineering", r"(?<!논리)회로|^전기(기기|공학|응용|설비)|전력(공학|전자|시스템)"),
    ("Signal Processing", r"신호"), ("Control Engineering", r"^(?!대기|항공).*(자동제어|제어공학)"), ("Robotics", r"로봇"),
    ("Telecommunications", r"통신(이론|공학)|(디지털|이동)통신"),
    ("Mechanical Engineering", r"기계(공학|요소|공작|제도|설계)|^(열|동)역학$|^기구학|진동공학|(왕복|가스터빈)엔진|기체(수리|계통)"),
    ("Materials Engineering", r"신소재|세라믹|(금속|전자|반도체|기계)재료|^재료(과학|강도|상변태|물리|열역학)"),
    ("Chemical Engineering", r"화공|^반응공학|분리공정|^화학공학|(?<!식품)(무기|물리|공업)화학"),
    ("Finance", r"재무(?!행정|제표)|금융(?!통계|수학)|투자"), ("Accounting", r"회계(?!층)|세무"), ("Marketing", r"마케팅"),
    ("Optics", r"(?<![관분안])광학"),                                              # 관광학, 분광학, 안광학은 아님
]


# LLM 이 과목명의 겉모습만 보고 잘못 붙이는 역량 → 근거 과목이 이 규칙에 맞을 때만 인정한다.
#   간호관리학·안전관리론 → Management 가 되면, 상위 역량이라 재무·전략 직무까지 끌려온다 (간호학과 1위가 전략기획이었다)
SUBJECT_CHECK: dict[str, str] = {
    "Management": r"^(?!.*(교육|가정|도서관|동물|도장|급식|질병|환경영향)).*(경영|기업|조직행동|비즈니스)",
    # 아래는 전공마다의 근거 과목을 보고 정했다 (2026-12-22). 괄호는 실제로 나온 오류
    "Design": r"^(?!.*사운드).*(디자인|타이포|일러스트|그래픽|캐릭터)",               # 성악 전공실기, 교육과정, 도시계획론
    "Human Resources": r"인적자원|인사(?!이트)|노사|노무|노동|조직행동|인력",          # 사회복지실천론, 시기해부학
    "Security": r"보안|정보보호|암호|해킹",                                        # 범죄학, 민간경비론
    "Digital Marketing": r"(디지털|온라인|인터넷|모바일) ?마케팅|소셜|SNS|이커머스|전자상거래",   # 디지털공학, 정보통신윤리
    "Data Analysis": r"데이터(?!베이스|통신|구조)|(?<!교)통계|다변량|시계열|계량분석|자료분석|정보분석|공간분석|생물정보|의무기록정보",   # 기하학, 해양학, 혈액학
    "Statistics": r"^(?!.*물리).*((?<!교)통계|확률|회귀|계량경제|실험계획|표본|조사(방법|론)|시계열|다변량|비모수|베이즈|범주형|자료분석|연구방법)",   # 천문학, 이산수학
    "Simulation": r"시뮬레이션|유한요소|CAE|전산(유체|해석|모사)",                    # 물리학 연습, 운항실습
    "Programming": r"프로그래밍|코딩|소프트웨어|SW|임베디드|파이썬|자바",               # 무대제작
    "Manufacturing": r"^(?!.*(안경|의약)).*(제조|가공|생산|공작)",                  # 드레이핑
    "Materials Engineering": r"^(?!.*(건축|건설|조경|안경|의복|치과)).*(재료|소재|고분자|금속|세라믹|결정|디스플레이|반도체)",
    "Chemical Engineering": r"^(?!.*소화).*(화학|화공|반응공학|분리공정|공정제어|물질전달|고분자|에너지공학|기기분석|분광|제제)",
    "Process Engineering": r"공정|반응공학|단위조작|화공유체|박막",
    "Accounting": r"회계|세무|세법|원가|재무제표|소득세",                            # 의료보험, 무역결제론
    "Finance": r"재무|금융|투자|재정|외환|증권",
    "Computer Vision": r"비전|영상(처리|인식)|패턴인식",                             # 컴퓨터그래픽스
    "Project Management": r"프로젝트 ?관리",
    "Marketing": r"마케팅|소비자|광고|홍보|\bPR|브랜[드딩]|카피라이팅|머천다이징|유통|판매|시장조사",     # 한국어교육학 (관련 과목이 하나도 없었다)
    "NLP": r"자연어|언어 ?처리|언어 ?모델|텍스트|챗봇|전산언어|말뭉치",                       # 영어통사론 같은 언어학 과목
}


def valid_via(skill: str, via: list[str]) -> list[str]:
    rule = SUBJECT_CHECK.get(skill)
    return [x for x in via if re.search(rule, x)] if rule else via


def subject_skills(subjects: list[str]) -> dict[str, list[str]]:
    """과목명 → {역량: 근거 과목}. 새 역량은 과목명에 그대로 드러나므로 LLM 없이 규칙으로 정한다."""
    rules = [(s, p) for s, _, p, _ in NEW] + SUBJECT_EXTRA
    found = {s: [x for x in subjects if re.search(p, x)] for s, p in rules}
    return {s: via for s, via in found.items() if via}


def is_lg(company: str) -> bool:
    return bool(re.match(r"LG|엘지|D&O|HSAD", company))


def check(candidates: Path) -> None:
    rows = list(csv.DictReader(candidates.open(encoding="utf-8-sig")))
    majors = defaultdict(set)
    path = Path(__file__).resolve().parent / "data_multi" / "curriculum" / "common_by_major.csv"
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        for s, _, subject, _ in NEW:
            if re.search(subject, r["과목명"]):
                majors[s].add(r["표준학과"])
    terms, firms = defaultdict(list), defaultdict(set)
    missed = []
    for r in rows:
        hits = canonicalize_ext(r["표현"])
        if not hits:
            missed.append(r)
        for s in hits:
            terms[s].append(r["표현"])
            firms[s] |= {"LG" if is_lg(c) else c for c in r["회사예시"].split(" / ")}
    print(f"후보 {len(rows)}종 중 {len(rows) - len(missed)}종을 역량으로 묶음, {len(missed)}종은 어휘 밖")
    print("\n새 역량 | 표현 수 | 회사 수 (LG 는 1곳) | 과목이 있는 전공 수")
    for s, *_ in NEW:
        ok = len(firms[s]) >= 2 and majors[s]
        print(f"  {'○' if ok else '×'} {s} | {len(terms[s])} | {len(firms[s])} | {len(majors[s])} {sorted(majors[s])[:5]}")


if __name__ == "__main__":
    import sys
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data_multi" / "work24" / "skill_candidates.csv")

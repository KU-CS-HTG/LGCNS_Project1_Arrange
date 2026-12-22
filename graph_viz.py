"""graph_viz.py — 전공 노드 하나를 '과목 → 역량 → 직무' 그림(SVG)으로 그려 두 그래프를 나란히 비교한다. 노트북 전용.

설치할 것이 없고 글꼴은 보는 컴퓨터의 한글 글꼴을 쓴다.
"""
from __future__ import annotations

from html import escape

INK, SUB, LINE, SURFACE = "#191919", "#666666", "#dddddd", "#ffffff"
SAME, NEW = "#257de0", "#f47230"          # 양쪽에 다 있는 역량 / 바꾼 뒤 새로 생긴 역량
PANEL_W, ROW, TOP = 620, 22, 104


def linked_jobs(graph: dict, skills: set[str]) -> set[str]:
    """이 역량들 중 하나라도 요구하는 직무. Python 을 요구하는 직무는 상위 역량 Programming 으로도 이어진다 (앱과 같은 규칙)."""
    up = graph["is_a"]
    return {j["id"] for j in graph["jobs"] for s in j["requires"] + j["prefers"] if s in skills or up.get(s) in skills}


def summary(graph: dict, major: str) -> dict:
    m = next(m for m in graph["majors"] if m["name"] == major)
    d = m["develops"]
    return {"자료": m["school"], "과목": len({x for v in d.values() for x in v}), "역량": len(d),
            "이어지는 직무": len(linked_jobs(graph, set(d))), "전체 직무": len(graph["jobs"])}


def _panel(graph: dict, major: str, title: str, order: list[str], old: set[str], x0: int, height: int, most: int) -> str:
    m = next(m for m in graph["majors"] if m["name"] == major)
    skills = [s for s in order if s in m["develops"]]
    info = summary(graph, major)
    out = [f'<text x="{x0}" y="28" font-size="17" font-weight="600" fill="{INK}">{escape(title)}</text>',
           f'<text x="{x0}" y="50" font-size="13" fill="{SUB}">과목 {info["과목"]}개 → 역량 {info["역량"]}개 → '
           f'이어지는 직무 {info["이어지는 직무"]}개 (전체 {info["전체 직무"]}개 중)</text>']
    for x, anchor, name in ((x0 + 190, "end", "과목"), (x0 + 318, "start", "역량"), (x0 + 466, "start", "이어지는 직무 수")):
        out.append(f'<text x="{x}" y="{TOP - 22}" font-size="12" text-anchor="{anchor}" fill="{SUB}">{name}</text>')
    rows = sum(len(m["develops"][s]) for s in skills) + len(skills) - 1        # 역량 사이에 한 줄 띄운다
    y = TOP + (height - TOP - 20 - rows * ROW) / 2
    for s in skills:
        color, via = (SAME if s in old else NEW), m["develops"][s]
        cy = y + (len(via) - 1) * ROW / 2 + ROW / 2
        for subject in via:
            sy = y + ROW / 2
            out.append(f'<path d="M{x0 + 200},{sy} C{x0 + 260},{sy} {x0 + 260},{cy} {x0 + 318},{cy}" fill="none" stroke="{color}" stroke-width="1.5" opacity="0.45"/>')
            out.append(f'<circle cx="{x0 + 200}" cy="{sy}" r="4" fill="{color}"/>')
            out.append(f'<text x="{x0 + 190}" y="{sy + 4}" font-size="12" text-anchor="end" fill="{INK}">{escape(subject)}</text>')
            y += ROW
        n = len(linked_jobs(graph, {s}))
        out.append(f'<circle cx="{x0 + 322}" cy="{cy}" r="8" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
        out.append(f'<text x="{x0 + 336}" y="{cy - 1}" font-size="13" font-weight="600" fill="{INK}">{escape(s)}</text>')
        out.append(f'<text x="{x0 + 336}" y="{cy + 15}" font-size="11" fill="{SUB}">과목 {len(via)}개</text>')
        w = 100 * n / most
        out.append(f'<path d="M{x0 + 466},{cy - 6} h{w - 4:.1f} q4,0 4,4 v4 q0,4 -4,4 h-{w - 4:.1f} z" fill="{color}"/>')
        out.append(f'<text x="{x0 + 472 + w:.1f}" y="{cy + 4}" font-size="12" fill="{INK}">{n}</text>')
        y += ROW
    return "".join(out)


def compare(before: dict, after: dict, major: str, titles: tuple[str, str]) -> str:
    """두 그래프의 같은 전공을 나란히 그린 SVG 문자열."""
    dev = [next(m for m in g["majors"] if m["name"] == major)["develops"] for g in (before, after)]
    old = set(dev[0])
    order = sorted(old | set(dev[1]), key=lambda s: (s not in old, -len(dev[0].get(s, [])), s))
    rows = max(sum(map(len, d.values())) + len(d) - 1 for d in dev)
    most = max(len(linked_jobs(g, {s})) for g, d in zip((before, after), dev) for s in d)
    height, width = TOP + rows * ROW + 20, PANEL_W * 2 + 40
    body = "".join(_panel(g, major, t, order, old, 20 + i * (PANEL_W + 20), height, most) for i, (g, t) in enumerate(zip((before, after), titles)))
    mid = PANEL_W + 10
    legend = "".join(f'<circle cx="{26 + i * 170}" cy="{height + 14}" r="5" fill="{c}"/><text x="{37 + i * 170}" y="{height + 18}" font-size="12" fill="{SUB}">{t}</text>'
                     for i, (c, t) in enumerate(((SAME, "양쪽에 다 있는 역량"), (NEW, "바꾼 뒤 새로 생긴 역량"))))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height + 36}" width="{width}" '
            f'font-family="Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif">'
            f'<rect width="100%" height="100%" fill="{SURFACE}"/><path d="M{mid},16 V{height}" stroke="{LINE}"/>{body}{legend}</svg>')

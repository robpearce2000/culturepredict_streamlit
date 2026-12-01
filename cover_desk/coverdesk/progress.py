"""Work out where each class is up to in the scheme of work, then plan the cover lessons."""
from __future__ import annotations

import re

from .models import CoverPlan, Position, Post


def _explicit_position(scheme: dict, posts: list[Post]) -> Position | None:
    """A post that carries a scheme lesson id (a tag field, or e.g. 'enz-3' in the text) wins outright."""
    lessons = scheme["lessons"]
    index = {l["id"]: i for i, l in enumerate(lessons)}
    for p in posts:  # newest first
        lid = p.scheme_lesson if p.scheme_lesson in index else next(
            (i for i in index if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", p.text)), None)
        if lid:
            return Position(index[lid], p.status,
                            f"Latest tagged class post ({p.day}) says '{lessons[index[lid]]['title']}' was {p.status}.")
    return None


def locate_position(scheme: dict, posts: list[Post], locator=None) -> Position:
    """Explicit tags first; otherwise ask the locator (Claude reading the Classroom stream, or keywords)."""
    pos = _explicit_position(scheme, posts)
    if pos:
        return pos
    if locator is not None and posts:
        return locator.locate(scheme, posts)
    return Position(None, "complete", "No class post names a scheme lesson, so this starts at the first lesson of the unit.",
                    confident=False)


def plan_cover_lessons(scheme: dict, position: Position, n_missed: int) -> list[CoverPlan]:
    """One CoverPlan per missed lesson for ONE class on ONE day (period order).
    'complete' -> start at the next lesson; 'partial' -> finish that same lesson first."""
    lessons = scheme["lessons"]
    if position.idx is None:
        start, continuing = 0, False
    elif position.status == "partial":
        start, continuing = position.idx, True
    else:
        start, continuing = position.idx + 1, False

    plans = []
    for k in range(n_missed):
        i = min(start + k, len(lessons) - 1)
        plans.append(CoverPlan(
            scheme_lesson=lessons[i],
            previous_lesson=lessons[i - 1] if i > 0 else None,
            next_lesson=lessons[i + 1] if i + 1 < len(lessons) else None,
            continuing=continuing and k == 0,
            position_note=position.note if k == 0 else "Follows on from the previous cover lesson.",
            confident=position.confident if k == 0 else position.confident,
        ))
    return plans

"""Work out where each class is up to in the scheme of work."""
from __future__ import annotations

from .models import CoverPlan, Post


def plan_cover_lessons(scheme: dict, posts: list[Post], n_missed: int) -> list[CoverPlan]:
    """Return one CoverPlan per missed lesson for ONE class on ONE day (in period order).

    Position = the newest post that names a scheme lesson. 'complete' means start at the
    next lesson; 'partial' means finish that same lesson first.
    """
    lessons = scheme["lessons"]
    index = {l["id"]: i for i, l in enumerate(lessons)}

    last_idx, status, note = None, "complete", ""
    for p in posts:  # newest first
        if p.scheme_lesson in index:
            last_idx, status = index[p.scheme_lesson], p.status
            note = f"Latest class post ({p.day}) says '{lessons[last_idx]['title']}' was {p.status}."
            break

    if last_idx is None:
        start, continuing = 0, False
        note = "No class post names a scheme lesson, so this starts at the first lesson of the unit."
    elif status == "partial":
        start, continuing = last_idx, True
    else:
        start, continuing = last_idx + 1, False

    plans = []
    for k in range(n_missed):
        i = min(start + k, len(lessons) - 1)
        plans.append(CoverPlan(
            scheme_lesson=lessons[i],
            previous_lesson=lessons[i - 1] if i > 0 else None,
            next_lesson=lessons[i + 1] if i + 1 < len(lessons) else None,
            continuing=continuing and k == 0,
            position_note=note if k == 0 else "Follows on from the previous cover lesson.",
        ))
    return plans

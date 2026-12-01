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


def _rank(p: Position):
    return (-1 if p.idx is None else p.idx, p.status == "complete")


def merge_positions(base: Position, extras: list[Position]) -> Position:
    """The furthest-along of: what the stream says, and cover lessons already planned/delivered."""
    return max([base, *extras], key=_rank)


def recent_consolidated(packs: list[dict], class_id: str, before: tuple[str, str], exclude_id: str | None = None,
                        n: int = 3) -> list[str]:
    """Lesson ids already practised by this class's earlier consolidation covers (so we don't repeat them)."""
    rows = [r for r in packs if r["class_id"] == class_id and r.get("mode") == "consolidate" and r["id"] != exclude_id
            and r["status"] in ("generating", "held", "scheduled", "approved", "sent")
            and (r["day"], r["start"]) < before]
    rows.sort(key=lambda r: (r["day"], r["start"]))
    return [r["lesson_id"] for r in rows[-n:]]


def planned_positions(packs: list[dict], scheme: dict, class_id: str, before: tuple[str, str],
                      exclude_id: str | None = None) -> list[Position]:
    """Cover lessons already planned or delivered for this class before `before` (day, start):
    so a second absence continues from the first instead of repeating it."""
    idx = {l["id"]: i for i, l in enumerate(scheme["lessons"])}
    out = []
    for r in packs:
        if (r["class_id"] != class_id or r["id"] == exclude_id or r["lesson_id"] not in idx
                or r.get("mode") == "consolidate"  # revision teaches nothing new: doesn't move the class on
                or r["status"] not in ("generating", "held", "scheduled", "approved", "sent")
                or (r["day"], r["start"]) >= before):
            continue
        outcome = (r.get("feedback") or {}).get("outcome")
        if outcome == "problem":
            continue  # lesson didn't happen properly: don't count it as taught
        status = "partial" if outcome == "part" else "complete"
        out.append(Position(idx[r["lesson_id"]], status,
                            f"Continues after cover lesson '{r['lesson_title']}' on {r['day']}"
                            + (f" (cover teacher reported: {outcome})" if outcome else " (planned, no report yet)") + "."))
    return out


def locate_position(scheme: dict, posts: list[Post], locator=None) -> Position:
    """Explicit tags first; otherwise ask the locator (Claude reading the Classroom stream, or keywords)."""
    pos = _explicit_position(scheme, posts)
    if pos:
        return pos
    if locator is not None and posts:
        return locator.locate(scheme, posts)
    return Position(None, "complete", "No class post names a scheme lesson, so this starts at the first lesson of the unit.",
                    confident=False)


def plan_cover_lessons(scheme: dict, position: Position, n_missed: int, mode: str = "keep_pace",
                       recent_ids: list[str] | tuple = ()) -> list[CoverPlan]:
    """One CoverPlan per missed lesson for ONE class on ONE day (period order).

    keep_pace:   'complete' -> teach the next lesson; 'partial' -> finish that lesson first.
    consolidate: practise what the class has ALREADY been taught. Never introduces new content, so a wrong
                 starting point is harmless. Several covers in a row work back through earlier lessons."""
    lessons = scheme["lessons"]
    if mode == "consolidate" and position.idx is not None:
        return _consolidate(scheme, position, n_missed, list(recent_ids))

    if position.idx is None:
        start, continuing = 0, False
    elif position.status == "partial":
        start, continuing = position.idx, True
    else:
        start, continuing = position.idx + 1, False
    note_extra = (" (No lesson is known to have been taught yet, so this introduces the unit.)"
                  if mode == "consolidate" and position.idx is None else "")

    plans = []
    for k in range(n_missed):
        i = min(start + k, len(lessons) - 1)
        plans.append(CoverPlan(
            scheme_lesson=lessons[i],
            previous_lesson=lessons[i - 1] if i > 0 else None,
            next_lesson=lessons[i + 1] if i + 1 < len(lessons) else None,
            continuing=continuing and k == 0,
            position_note=(position.note if k == 0 else "Follows on from the previous cover lesson.") + note_extra,
            confident=position.confident,
            mode="keep_pace",
            resume_lesson=lessons[min(start + n_missed, len(lessons) - 1)],
        ))
    return plans


def _consolidate(scheme, position, n_missed, recent):
    lessons = scheme["lessons"]
    last = position.idx
    # Only practise what was FULLY taught: if the last lesson was part-finished, start from the one before it.
    top = last - 1 if (position.status == "partial" and last > 0) else last
    resume = lessons[last] if position.status == "partial" else lessons[min(last + 1, len(lessons) - 1)]
    plans, used = [], list(recent)
    for k in range(n_missed):
        target = next((j for j in range(top, -1, -1) if lessons[j]["id"] not in used), None)
        mixed = target is None
        if mixed:
            target = top  # everything recently practised: revisit the topic as a mixed review
        used.append(lessons[target]["id"])
        review = lessons[max(0, target - 2):target]
        what = (f"mixed review ending at '{lessons[target]['title']}'" if mixed else f"'{lessons[target]['title']}'")
        plans.append(CoverPlan(
            scheme_lesson=lessons[target],
            previous_lesson=lessons[target - 1] if target > 0 else None,
            next_lesson=lessons[target + 1] if target + 1 < len(lessons) else None,
            continuing=False,
            position_note=f"{position.note} Cover is REVISION of {what} (already taught): nothing new is introduced.",
            confident=position.confident, mode="consolidate", mixed_review=mixed,
            review_lessons=review, resume_lesson=resume,
        ))
    return plans

"""How much is too much? Hard caps that scale with the lesson length. A 35-minute single must be tiny;
a 70-minute double can hold a bit more. Edit the numbers here to suit your school."""
from __future__ import annotations

SINGLE = {  # up to ~45 min
    "kind": "single", "pupil_pages": "ONE side of A4", "max_activities": 2, "max_questions": 8,
    "max_timeline_blocks": 4, "supervisor_words": 230, "max_start_steps": 4, "max_before": 2,
    "max_behaviour": 3, "max_early_finishers": 2, "max_if_wrong": 2, "max_end": 2,
    "max_reading_words": 60, "settle_minutes": 3, "packaway_minutes": 2,
}
DOUBLE = {  # longer lessons
    "kind": "double", "pupil_pages": "up to TWO sides of A4", "max_activities": 3, "max_questions": 14,
    "max_timeline_blocks": 5, "supervisor_words": 300, "max_start_steps": 5, "max_before": 2,
    "max_behaviour": 3, "max_early_finishers": 3, "max_if_wrong": 3, "max_end": 2,
    "max_reading_words": 90, "settle_minutes": 5, "packaway_minutes": 5,
}
MAX_MARKS = {"supported": 2, "core": 4, "stretch": 6}  # per question
SUPPORTED_QUESTION_CUT = 0.75  # supported classes get fewer questions


def limits_for(minutes: int, tier: str) -> dict:
    lim = dict(SINGLE if minutes <= 45 else DOUBLE)
    if tier == "supported":
        lim["max_questions"] = int(lim["max_questions"] * SUPPORTED_QUESTION_CUT)
    lim["max_marks_per_question"] = MAX_MARKS.get(tier, 4)
    lim["minutes"] = minutes
    return lim

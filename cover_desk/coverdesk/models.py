"""Plain data objects passed between the adapters and the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class CoverTeacher:
    name: str
    email: str = ""
    subject_specialist: bool = False


@dataclass
class Absence:
    teacher: str
    day: date
    periods: list[str]  # periods the teacher will miss
    cover: dict[str, CoverTeacher] = field(default_factory=dict)  # period -> cover teacher
    teacher_email: str = ""
    # NB: the reason for absence is deliberately NOT modelled. Nobody downstream needs it.


@dataclass
class Lesson:
    """One lesson as the class experiences it. A double is two (or more) consecutive timetable periods
    for the same class, merged: period = the first one, periods = all of them, minutes = total length."""
    day: date
    period: str
    start: str  # "HH:MM"
    end: str
    minutes: int
    class_id: str
    room: str = ""
    periods: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.periods:
            self.periods = [self.period]

    @property
    def label(self) -> str:
        return self.period if len(self.periods) == 1 else f"{self.periods[0]}–{self.periods[-1]}"

    @property
    def kind(self) -> str:
        return {1: "single", 2: "double"}.get(len(self.periods), "extended")


@dataclass
class ClassProfile:
    """Anonymous by construction: counts and categories only, never names."""
    class_id: str
    name: str
    year: int
    subject: str
    set_number: int
    size: int
    eal_count: int
    send_count: int
    send_needs: list[str]
    prior_attainment: str
    behaviour_notes: list[str]
    tier: str
    cover_mode: str = ""  # "" = use the default; "consolidate" | "keep_pace"


@dataclass
class Post:
    day: str
    author: str
    text: str
    scheme_lesson: str | None = None  # scheme lesson id this post says was taught
    status: str = "complete"  # "complete" or "partial"


@dataclass
class CoverPlan:
    scheme_lesson: dict
    previous_lesson: dict | None
    next_lesson: dict | None
    continuing: bool  # True if the class only part-finished this lesson
    position_note: str
    confident: bool = True  # False -> the department should check the starting point
    mode: str = "keep_pace"  # "keep_pace" teaches the next lesson; "consolidate" practises what was already taught
    mixed_review: bool = False  # consolidate several taught lessons together
    review_lessons: list = field(default_factory=list)  # earlier taught lessons for a retrieval starter
    resume_lesson: dict | None = None  # what the teacher should teach when they return


@dataclass
class PackContext:
    lesson: Lesson
    profile: ClassProfile
    plan: CoverPlan
    scheme: dict
    posts: list[Post]
    absent_teacher: str
    cover_teacher: CoverTeacher


@dataclass
class Position:
    """Where a class is up to. idx = index (in the scheme) of the last lesson taught, or None."""
    idx: int | None
    status: str  # "complete" | "partial"
    note: str
    confident: bool = True

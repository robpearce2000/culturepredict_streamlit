"""Local stand-ins for iSAMS, reading the fake JSON files in data/."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from .. import config
from ..models import Absence, ClassProfile, CoverTeacher, Lesson, Post
from .base import AbsenceProvider, ClassProvider, TimetableProvider


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class LocalAbsences(AbsenceProvider):
    def __init__(self, data_dir: Path):
        self.path = data_dir / "absences.json"

    def get_absences(self, day: date) -> list[Absence]:
        out = []
        for rec in _load(self.path)["absences"]:
            if config.parse_date(rec["date"]) != day:
                continue
            cover = {p: CoverTeacher(c["name"], c.get("email", ""), c.get("subject_specialist", False))
                     for p, c in rec.get("cover", {}).items()}
            out.append(Absence(rec["teacher"], day, rec["periods"], cover, rec.get("teacher_email", "")))
        return out


class LocalTimetable(TimetableProvider):
    """Timetable entries are per period (as iSAMS gives them). Consecutive periods for the same class that
    run back to back (no break between) are merged into ONE lesson, so a double is 70 min, a single 35."""

    def __init__(self, data_dir: Path):
        self.data = _load(data_dir / "timetable.json")

    def _minutes(self, period: str) -> int:
        p = self.data["periods"][period]
        return int((datetime.strptime(p["end"], "%H:%M") - datetime.strptime(p["start"], "%H:%M")).total_seconds() // 60)

    def get_lessons(self, teacher, day, periods):
        weekday = day.strftime("%a")  # Mon, Tue, ...
        order = list(self.data["periods"])
        entries = sorted((r for r in self.data["lessons"]
                          if r["teacher"] == teacher and weekday in r.get("days", ["Mon", "Tue", "Wed", "Thu", "Fri"])),
                         key=lambda r: order.index(r["period"]))
        lessons: list[Lesson] = []
        for rec in entries:
            p = self.data["periods"][rec["period"]]
            prev = lessons[-1] if lessons else None
            if (prev and prev.class_id == rec["class_id"] and order.index(rec["period"]) == order.index(prev.periods[-1]) + 1
                    and prev.end == p["start"]):
                prev.periods.append(rec["period"])
                prev.end = p["end"]
                prev.minutes += self._minutes(rec["period"])
            else:
                lessons.append(Lesson(day, rec["period"], p["start"], p["end"], self._minutes(rec["period"]),
                                      rec["class_id"], rec.get("room", "")))
        # a lesson is covered if ANY of its periods is in the absence (you don't split a double between two people)
        return [l for l in lessons if periods is None or any(x in periods for x in l.periods)]


class LocalClasses(ClassProvider):
    def __init__(self, data_dir: Path):
        self.classes = {c["class_id"]: c for c in _load(data_dir / "classes.json")["classes"]}
        self.posts = _load(data_dir / "posts.json")["posts"]

    def course_ids(self) -> dict[str, str]:
        return {cid: c["classroom_course_id"] for cid, c in self.classes.items() if c.get("classroom_course_id")}

    def get_profile(self, class_id: str) -> ClassProfile:
        c = self.classes[class_id]
        # Whitelist fields explicitly: anything else in the source record (e.g. a pupil list) is ignored.
        return ClassProfile(
            class_id=c["class_id"], name=c["name"], year=c["year"], subject=c["subject"],
            set_number=c["set"], size=c["size"], eal_count=c["eal_count"], send_count=c["send_count"],
            send_needs=list(c.get("send_needs", [])), prior_attainment=c.get("prior_attainment", ""),
            behaviour_notes=list(c.get("behaviour_notes", [])),
            tier=c.get("tier") or config.tier_for_set(c["set"]),
            cover_mode=c.get("cover_mode", ""),
        )

    def get_posts(self, class_id: str, limit: int = 6) -> list[Post]:
        mine = [p for p in self.posts if p["class_id"] == class_id]
        mine.sort(key=lambda p: p["date"], reverse=True)
        return [Post(p["date"], p.get("author", ""), p["text"], p.get("scheme_lesson"), p.get("status", "complete"))
                for p in mine[:limit]]

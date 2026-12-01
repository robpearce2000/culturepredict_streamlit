"""The whole flow. Swap any adapter for the real one here (or in build_default())."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import config
from .adapters.base import AbsenceProvider, ClassProvider, Mailer, SchemeProvider, TimetableProvider
from .adapters.local_json import LocalAbsences, LocalClasses, LocalTimetable
from .adapters.mail_preview import EmlPreviewMailer
from .adapters.scheme_yaml import YamlScheme
from .docx_writer import build_docx
from .emailer import build_email
from .models import CoverTeacher, PackContext
from .position import ClaudeLocator, KeywordLocator, PositionLocator
from .progress import locate_position, plan_cover_lessons
from .writers import ClaudePackWriter, OfflinePackWriter, PackWriter


@dataclass
class Services:
    absences: AbsenceProvider
    timetable: TimetableProvider
    classes: ClassProvider
    schemes: SchemeProvider
    writer: PackWriter
    mailer: Mailer
    out_dir: Path
    locator: PositionLocator | None = None


def build_default(day: date, offline: bool = False, data_dir: Path | None = None, out_root: Path | None = None,
                  source: str = "local") -> Services:
    """source: 'local' = class posts from data/posts.json; 'classroom' = read Google Classroom."""
    data_dir = data_dir or config.DATA_DIR
    out_dir = (out_root or config.OUTPUT_DIR) / day.isoformat()
    local = LocalClasses(data_dir)
    classes = local
    if source == "classroom":
        from .adapters.google_classroom import GoogleClassroomClasses
        classes = GoogleClassroomClasses(local, local.course_ids(), secrets_dir=data_dir / ".google")
    return Services(
        absences=LocalAbsences(data_dir), timetable=LocalTimetable(data_dir), classes=classes,
        schemes=YamlScheme(data_dir),
        writer=OfflinePackWriter() if offline else ClaudePackWriter(),
        mailer=EmlPreviewMailer(out_dir), out_dir=out_dir,
        locator=KeywordLocator() if offline else ClaudeLocator(),
    )


def run(svc: Services, day: date, teacher: str | None = None, periods: list[str] | None = None) -> list[dict]:
    absences = [a for a in svc.absences.get_absences(day) if teacher is None or a.teacher.lower() == teacher.lower()]
    if not absences and teacher:  # ad-hoc absence typed on the command line, no cover allocated yet
        from .models import Absence
        absences = [Absence(teacher, day, periods or [], {})]
    if not absences:
        raise SystemExit(f"No absences found for {day}.")

    results = []
    for ab in absences:
        wanted = periods or ab.periods
        lessons = svc.timetable.get_lessons(ab.teacher, day, wanted)
        if not lessons:
            print(f"{ab.teacher}: no timetabled lessons in {wanted} on {day:%A}.")
            continue

        # Group by class so a class missed twice in one day gets consecutive scheme lessons.
        by_class = defaultdict(list)
        for l in lessons:
            by_class[l.class_id].append(l)

        for class_id, class_lessons in by_class.items():
            profile = svc.classes.get_profile(class_id)
            scheme = svc.schemes.get_scheme(profile.year, profile.subject)
            try:
                posts = svc.classes.get_posts(class_id)
                position = locate_position(scheme, posts, svc.locator)
            except Exception as e:  # don't guess a starting point if the stream can't be read
                print(f"✗ {profile.name}: could not work out where the class is up to: {e}\n")
                results.append({"period": ",".join(l.period for l in class_lessons), "class": profile.name,
                                "lesson": "(skipped)", "docx": "-", "email": "-", "warnings": [str(e)]})
                continue
            plans = plan_cover_lessons(scheme, position, len(class_lessons))

            for lesson, plan in zip(class_lessons, plans):
                cover = ab.cover.get(lesson.period) or CoverTeacher("Cover supervisor (not yet allocated)")
                ctx = PackContext(lesson, profile, plan, scheme, posts, ab.teacher, cover)
                print(f"▸ {lesson.period} {profile.name} (set {profile.set_number}, {profile.tier}) "
                      f"→ '{plan.scheme_lesson['title']}'  [{lesson.minutes} min, cover: {cover.name}]")
                print(f"    position: {plan.position_note}")
                pack = svc.writer.write(ctx)
                if not plan.confident:
                    pack.setdefault("_warnings", []).insert(0, f"CHECK STARTING POINT: {plan.position_note}")

                stem = f"{day:%Y-%m-%d}_{lesson.period}_{profile.name}_cover_pack"
                docx_path = build_docx(pack, ctx, svc.out_dir / f"{stem}.docx")
                (svc.out_dir / f"{stem}.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
                eml = svc.mailer.send(build_email(pack, ctx, docx_path), stem)
                results.append({"period": lesson.period, "class": profile.name, "lesson": plan.scheme_lesson["title"],
                                "docx": str(docx_path), "email": eml, "warnings": pack.get("_warnings", [])})
    return results

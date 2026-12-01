"""The whole flow, as a reconcile loop: compare what SHOULD exist (absences from iSAMS) with what DOES (the state
store), then generate, gate, send, update or withdraw until they match. Safe to run again and again."""
from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from . import config, gating
from .adapters.base import AbsenceProvider, ClassProvider, Mailer, SchemeProvider, TimetableProvider
from .adapters.local_json import LocalAbsences, LocalClasses, LocalTimetable
from .adapters.mail_preview import EmlPreviewMailer
from .adapters.scheme_yaml import YamlScheme
from .docx_writer import build_docx
from .emailer import (build_alert_email, build_cover_email, build_retraction_email, build_return_note,
                      build_reviewer_email)
from .examiner import ClaudeExaminer, Examiner, NullExaminer
from .models import Absence, CoverTeacher, Lesson, PackContext
from .position import ClaudeLocator, KeywordLocator, PositionLocator
from .progress import locate_position, merge_positions, plan_cover_lessons, planned_positions, recent_consolidated
from .review_page import write_review_page
from .store import StateStore
from .writers import ClaudePackWriter, OfflinePackWriter, PackWriter, ReviewedPackWriter

ACTIVE = ("generating", "held", "scheduled", "approved", "sent")


@dataclass
class Services:
    absences: AbsenceProvider
    timetable: TimetableProvider
    classes: ClassProvider
    schemes: SchemeProvider
    writer: PackWriter
    mailer: Mailer
    out_dir: Path  # output root; packs go in <out_dir>/<date>/, sent emails in <out_dir>/outbox/
    store: StateStore
    locator: PositionLocator | None = None
    approval: str = config.APPROVAL
    mode: str = config.LESSON_MODE  # default cover mode: consolidate | keep_pace
    reviewers: list[str] = field(default_factory=lambda: list(config.REVIEWER_EMAILS))
    workers: int = config.WORKERS
    now: Callable[[], datetime] = datetime.now
    log: Callable[[str], None] = print


def build_default(offline: bool = False, data_dir: Path | None = None, out_root: Path | None = None,
                  source: str = "local", approval: str | None = None, state_path: Path | None = None,
                  mode: str | None = None) -> Services:
    """source: 'local' = class posts from data/posts.json; 'classroom' = read Google Classroom."""
    data_dir = data_dir or config.DATA_DIR
    out_root = out_root or config.OUTPUT_DIR
    local = LocalClasses(data_dir)
    classes = local
    if source == "classroom":
        from .adapters.google_classroom import GoogleClassroomClasses
        classes = GoogleClassroomClasses(local, local.course_ids(), secrets_dir=data_dir / ".google")
    writer = OfflinePackWriter() if offline else ReviewedPackWriter(ClaudePackWriter(), ClaudeExaminer())
    return Services(
        absences=LocalAbsences(data_dir), timetable=LocalTimetable(data_dir), classes=classes,
        schemes=YamlScheme(data_dir), writer=writer, mailer=EmlPreviewMailer(out_root / "outbox"),
        out_dir=out_root, store=StateStore(state_path or (data_dir / ".state" / "state.json")),
        locator=KeywordLocator() if offline else ClaudeLocator(),
        approval=approval or config.APPROVAL, mode=mode or config.LESSON_MODE,
    )


@dataclass
class Desired:
    lesson: Lesson
    absence: Absence
    cover: CoverTeacher
    id: str
    content_fp: str


def pack_id(day: date, period: str, teacher: str) -> str:
    return f"{day:%Y%m%d}-{period}-{re.sub(r'[^a-z0-9]', '', teacher.lower())}"


class Orchestrator:
    def __init__(self, svc: Services):
        self.svc, self.store = svc, svc.store
        self.log = svc.log

    # ===================================================================== main entry
    def sync(self, days: list[date], teacher: str | None = None, periods: list[str] | None = None) -> None:
        """Make reality match iSAMS for these days. Idempotent."""
        now = self.svc.now()
        desired = self._desired(days, teacher, periods, now)
        self._withdraw_missing(days, desired, teacher, periods, now)

        todo = []
        for d in sorted(desired.values(), key=lambda d: (d.lesson.day, d.lesson.start)):
            rec = self.store.get(d.id)
            if rec is None or rec["status"] in ("withdrawn", "failed"):
                todo.append((d, "new"))
            elif rec["status"] == "rejected":
                self.log(f"  {d.id}: previously rejected by a reviewer; leaving it (use 'regenerate {d.id}' to redo).")
            elif rec["content_fp"] != d.content_fp:
                todo.append((d, "regenerate"))
            elif (rec["cover_email"], rec["cover_name"]) != (d.cover.email, d.cover.name):
                self._reassign(rec, d, now)
        if todo:
            self._generate_all(todo, now)
        self.release_due()

    # ===================================================================== what should exist
    def _desired(self, days, teacher, periods, now) -> dict[str, Desired]:
        svc, out = self.svc, {}
        for day in days:
            absences = [a for a in svc.absences.get_absences(day) if not teacher or a.teacher.lower() == teacher.lower()]
            if not absences and teacher and periods:  # typed on the command line, no cover allocated yet
                absences = [Absence(teacher, day, periods, {})]
            for ab in absences:
                for lesson in svc.timetable.get_lessons(ab.teacher, day, periods or ab.periods):
                    if day == now.date() and datetime.fromisoformat(f"{day}T{lesson.end}") <= now:
                        continue  # already over
                    # cover may be allocated against any period of a double
                    cover = next((ab.cover[p] for p in lesson.periods if p in ab.cover),
                                 CoverTeacher("Cover supervisor (not yet allocated)"))
                    fp = hashlib.sha1(f"{lesson.class_id}|{lesson.start}|{lesson.end}|{lesson.room}".encode()).hexdigest()[:12]
                    i = pack_id(day, lesson.period, ab.teacher)
                    out[i] = Desired(lesson, ab, cover, i, fp)
        return out

    def _withdraw_missing(self, days, desired, teacher, periods, now):
        for rec in self.store.packs():
            in_scope = (date.fromisoformat(rec["day"]) in days and rec["status"] in ACTIVE
                        and (not teacher or rec["teacher"].lower() == teacher.lower())
                        and (not periods or any(p in periods for p in rec.get("periods", [rec["period"]]))))
            if in_scope and rec["id"] not in desired:
                self.log(f"  {rec['id']}: no longer in iSAMS (absence cancelled or lesson removed): withdrawing.")
                self._retract(rec, "Cover for this lesson is no longer needed.", now)
                rec["status"] = "withdrawn"
                StateStore.event(rec, "Withdrawn: absence/lesson no longer in iSAMS", now)
                self.store.put(rec)

    # ===================================================================== generation
    def _generate_all(self, todo, now):
        svc = self.svc
        base_cache, jobs = {}, []
        # 1) PLAN sequentially, in time order, so consecutive covers for one class follow on correctly.
        for d, why in todo:
            lesson = d.lesson
            old = self.store.get(d.id)
            try:
                profile = svc.classes.get_profile(lesson.class_id)
                scheme = svc.schemes.get_scheme(profile.year, profile.subject)
                if lesson.class_id not in base_cache:
                    base_cache[lesson.class_id] = locate_position(scheme, svc.classes.get_posts(lesson.class_id), svc.locator)
                extras = planned_positions(self.store.packs(), scheme, lesson.class_id,
                                           (lesson.day.isoformat(), lesson.start), d.id)
                position = merge_positions(base_cache[lesson.class_id], extras)
                mode = profile.cover_mode or svc.mode
                recent = recent_consolidated(self.store.packs(), lesson.class_id, (lesson.day.isoformat(), lesson.start), d.id)
                plan = plan_cover_lessons(scheme, position, 1, mode, recent)[0]
            except Exception as e:
                self._fail(d, f"could not plan: {e}", now, old)
                continue
            rec = self._new_record(d, profile, plan, old, now)
            self.store.put(rec)  # visible to the planning of this class's next lesson
            ctx = PackContext(lesson, profile, plan, scheme, svc.classes.get_posts(lesson.class_id), d.absence.teacher, d.cover)
            self.log(f"▸ {lesson.day:%a} {lesson.label} {profile.name} (set {profile.set_number}, {profile.tier}) → "
                     f"{'REVISION of ' if plan.mode == 'consolidate' else ''}'{plan.scheme_lesson['title']}' "
                     f"[{lesson.kind}, {lesson.minutes} min, cover: {d.cover.name}]"
                     + ("  (REGENERATING)" if why == "regenerate" else ""))
            self.log(f"    position: {plan.position_note}")
            jobs.append((d, rec, ctx))

        # 2) WRITE packs in parallel (a same-morning absence shouldn't wait for lessons one by one).
        def work(job):
            _, _, ctx = job
            try:
                return svc.writer.write(ctx), None
            except (Exception, SystemExit) as e:
                return None, e

        with ThreadPoolExecutor(max_workers=max(1, svc.workers)) as pool:
            results = list(pool.map(work, jobs))

        # 3) FINISH each one: document, review page, gate, notify.
        for (d, rec, ctx), (pack, err) in zip(jobs, results):
            if err is not None:
                self._fail(d, f"pack writing failed: {err}", now, rec)
                continue
            self._finish(d, rec, ctx, pack)

    def _new_record(self, d: Desired, profile, plan, old, now) -> dict:
        L = d.lesson
        rec = {
            "id": d.id, "teacher": d.absence.teacher, "teacher_email": d.absence.teacher_email,
            "day": L.day.isoformat(), "period": L.period, "periods": L.periods, "label": L.label, "kind": L.kind,
            "mode": plan.mode, "resume_title": (plan.resume_lesson or {}).get("title", ""), "start": L.start, "end": L.end, "minutes": L.minutes,
            "room": L.room, "class_id": L.class_id, "class_name": profile.name, "year": profile.year,
            "subject": profile.subject, "set": profile.set_number, "size": profile.size, "tier": profile.tier,
            "lesson_id": plan.scheme_lesson["id"], "lesson_title": plan.scheme_lesson["title"],
            "title": plan.scheme_lesson["title"], "cover_name": d.cover.name, "cover_email": d.cover.email,
            "content_fp": d.content_fp, "status": "generating", "version": (old["version"] + 1) if old else 1,
            "position_note": plan.position_note, "position_confident": plan.confident,
            "hold_reasons": [], "approve_at": None, "check_problems": [], "examiner": None, "offline": False,
            "feedback": None, "events": (old or {}).get("events", []), "reviewer_notified": False,
            "previously_sent_to": old.get("sent_to") if old and old.get("status") == "sent" else None,
        }
        StateStore.event(rec, f"Planned v{rec['version']}: '{rec['lesson_title']}' ({plan.position_note})", self.svc.now())
        return rec

    def _finish(self, d: Desired, rec: dict, ctx: PackContext, pack: dict):
        svc, now = self.svc, self.svc.now()
        rec["title"] = pack["title"]
        rec["check_problems"] = [w for w in pack.get("_warnings", []) if not w.startswith("OFFLINE")]
        rec["examiner"] = pack.get("_examiner") or {"status": "unchecked", "errors": [], "warnings": []}
        rec["offline"] = bool(pack.get("_offline"))
        if not ctx.plan.confident:
            pack.setdefault("_warnings", []).insert(0, f"CHECK STARTING POINT: {ctx.plan.position_note}")

        day_dir = svc.out_dir / rec["day"]
        stem = f"{rec['id']}_v{rec['version']}"
        rec["docx"] = str(build_docx(pack, ctx, day_dir / f"{stem}.docx"))
        import json
        (day_dir / f"{stem}.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")

        mode, minutes = gating.parse_mode(svc.approval)
        rec["status"], rec["approve_at"], rec["hold_reasons"] = gating.decide(rec, mode, minutes, now)
        rec["review_html"] = str(write_review_page(rec, pack, day_dir / f"{stem}_review.html"))
        StateStore.event(rec, f"Pack written. Examiner: {rec['examiner']['status']}. Status: {rec['status']}"
                              + (f" ({'; '.join(rec['hold_reasons'])[:200]})" if rec["hold_reasons"] else ""), now)
        self.store.put(rec)
        self.log(f"    {rec['status'].upper()}: {rec['docx']}")
        for r in rec["hold_reasons"]:
            self.log(f"      ⚠ {r}")
        if rec["status"] == "held":
            self._notify_reviewers(rec, rec["hold_reasons"])

    def _fail(self, d: Desired, why: str, now, old):
        self.log(f"✗ {d.id}: {why}")
        rec = old or {"id": d.id, "teacher": d.absence.teacher, "day": d.lesson.day.isoformat(), "period": d.lesson.period,
                      "start": d.lesson.start, "end": d.lesson.end, "class_id": d.lesson.class_id, "lesson_id": "", "lesson_title": "",
                      "content_fp": d.content_fp, "version": 1, "cover_name": d.cover.name, "cover_email": d.cover.email,
                      "class_name": d.lesson.class_id, "title": ""}
        rec["status"] = "failed"
        StateStore.event(rec, f"FAILED: {why}", now)
        self.store.put(rec)
        for r in self.svc.reviewers[:1]:
            self.svc.mailer.send(build_alert_email(
                f"no pack for {d.lesson.class_id} {d.lesson.period} {d.lesson.day:%a %d %b}",
                f"Cover Desk could not produce a pack: {why}\nThe lesson starts at {d.lesson.start}. "
                f"Cover teacher: {d.cover.name}. Please provide cover work manually.", r, now),
                f"{now:%Y%m%d-%H%M%S}_ALERT_{d.id}")

    # ===================================================================== sending
    def release_due(self):
        """Send anything that is approved, or whose 'unless someone objects' window has passed."""
        now = self.svc.now()
        for rec in self.store.packs():
            if rec["status"] == "scheduled" and datetime.fromisoformat(rec["approve_at"]) <= now:
                self._send(rec, now)
            elif rec["status"] == "approved":
                self._send(rec, now)
            elif rec["status"] == "held":  # nobody reviewed and the lesson is close: shout
                start = datetime.fromisoformat(f"{rec['day']}T{rec['start']}")
                if timedelta(0) < start - now <= timedelta(minutes=60) and not rec.get("urgent_alerted"):
                    rec["urgent_alerted"] = True
                    StateStore.event(rec, "URGENT reminder sent: still held, lesson within 60 min", now)
                    self.store.put(rec)
                    for r in self.svc.reviewers:
                        self.svc.mailer.send(build_alert_email(
                            f"STILL HELD: {rec['class_name']} {rec['period']} starts {rec['start']}",
                            f"{rec['id']} is waiting for approval and the lesson starts at {rec['start']}.\n"
                            f"Approve: python run.py approve {rec['id']}\nReview page: {rec['review_html']}", r, now),
                            f"{now:%Y%m%d-%H%M%S}_URGENT_{rec['id']}")

    def _send(self, rec: dict, now: datetime):
        kind = "updated" if rec.get("previously_sent_to") else "new"
        msg = build_cover_email(rec, Path(rec["docx"]), now, kind)
        where = self.svc.mailer.send(msg, f"{now:%Y%m%d-%H%M%S}_{kind}_{rec['id']}")
        rec["status"], rec["sent_at"], rec["sent_to"] = "sent", now.isoformat(timespec="seconds"), rec["cover_email"]
        rec["previously_sent_to"] = None
        StateStore.event(rec, f"Sent ({kind}) to {rec['cover_email']}", now)
        self.store.put(rec)
        self.log(f"✉ sent {rec['id']} → {rec['cover_email']}  ({where})")

    def _retract(self, rec: dict, why: str, now: datetime):
        if rec["status"] == "sent" and rec.get("sent_to"):
            self.svc.mailer.send(build_retraction_email(rec, rec["sent_to"], rec["cover_name"], why, now),
                                 f"{now:%Y%m%d-%H%M%S}_CANCEL_{rec['id']}")

    def _reassign(self, rec: dict, d: Desired, now: datetime):
        old_name, old_email = rec["cover_name"], rec["cover_email"]
        self.log(f"  {rec['id']}: cover changed {old_name} → {d.cover.name}")
        if rec["status"] == "sent" and old_email and old_email != d.cover.email:
            self.svc.mailer.send(build_retraction_email(rec, old_email, old_name,
                                 f"You are no longer covering this lesson ({d.cover.name} has taken it).", now),
                                 f"{now:%Y%m%d-%H%M%S}_CANCEL_{rec['id']}")
        rec["cover_name"], rec["cover_email"] = d.cover.name, d.cover.email
        StateStore.event(rec, f"Cover changed: {old_name} → {d.cover.name}", now)
        if rec["status"] == "sent":
            rec["status"] = "approved"  # already vetted; just re-deliver to the new person
            rec["previously_sent_to"] = None
            msg = build_cover_email(rec, Path(rec["docx"]), now, "reassigned")
            self.svc.mailer.send(msg, f"{now:%Y%m%d-%H%M%S}_reassigned_{rec['id']}")
            rec["status"], rec["sent_to"], rec["sent_at"] = "sent", d.cover.email, now.isoformat(timespec="seconds")
            StateStore.event(rec, f"Re-sent to {d.cover.email}", now)
        elif rec["status"] in ("held", "scheduled"):
            reasons = gating.hold_reasons(rec)  # e.g. the missing-email reason may now be cleared
            rec["hold_reasons"] = reasons or rec["hold_reasons"]
        self.store.put(rec)

    def _notify_reviewers(self, rec: dict, reasons: list[str]):
        if rec.get("reviewer_notified"):
            return
        now = self.svc.now()
        for r in self.svc.reviewers:
            self.svc.mailer.send(build_reviewer_email(rec, Path(rec["review_html"]), r, now, reasons),
                                 f"{now:%Y%m%d-%H%M%S}_REVIEW_{rec['id']}")
        rec["reviewer_notified"] = True
        self.store.put(rec)

    # ===================================================================== people replying
    def approve(self, pack_id: str, by: str = "cli") -> str:
        rec = self._must(pack_id)
        if rec["status"] not in ("held", "scheduled"):
            return f"{pack_id} is '{rec['status']}', nothing to approve."
        now = self.svc.now()
        rec["status"] = "approved"
        StateStore.event(rec, f"Approved by {by}", now)
        self.store.put(rec)
        self._send(rec, now)
        return f"Approved and sent {pack_id} to {rec['cover_email'] or '(no email!)'}."

    def reject(self, pack_id: str, reason: str = "", by: str = "cli") -> str:
        rec = self._must(pack_id)
        now = self.svc.now()
        self._retract(rec, "This cover pack has been withdrawn. Please wait for another from the department.", now)
        rec["status"] = "rejected"
        StateStore.event(rec, f"Rejected by {by}: {reason}", now)
        self.store.put(rec)
        for r in self.svc.reviewers:
            self.svc.mailer.send(build_alert_email(
                f"NO PACK for {rec['class_name']} {rec['period']} on {rec['day']}",
                f"{pack_id} was rejected ({reason or 'no reason given'}). Cover teacher {rec['cover_name']} has no pack: "
                f"please arrange cover work, or run: python run.py regenerate {pack_id}", r, now),
                f"{now:%Y%m%d-%H%M%S}_NOPACK_{rec['id']}")
        return f"Rejected {pack_id}."

    def regenerate(self, pack_id: str) -> str:
        rec = self._must(pack_id)
        rec["content_fp"], rec["status"] = "", "withdrawn"
        self.store.put(rec)
        return f"{pack_id} will be rewritten on the next run."

    def feedback(self, pack_id: str, outcome: str, note: str = "", by: str = "cli") -> str:
        rec = self._must(pack_id)
        now = self.svc.now()
        rec["feedback"] = {"outcome": outcome, "note": note.strip(), "at": now.isoformat(timespec="seconds"), "by": by}
        StateStore.event(rec, f"Cover teacher reported {outcome.upper()}: {note.strip()[:150]}", now)
        self.store.put(rec)
        if outcome == "problem":
            for r in self.svc.reviewers:
                self.svc.mailer.send(build_alert_email(
                    f"problem reported: {rec['class_name']} {rec['period']} {rec['day']}",
                    f"{rec['cover_name']} reported a PROBLEM with {pack_id}: {note or '(no details)'}", r, now),
                    f"{now:%Y%m%d-%H%M%S}_PROBLEM_{rec['id']}")
        return f"Recorded {outcome.upper()} for {pack_id}; class position updated."

    def _must(self, pack_id: str) -> dict:
        rec = self.store.find(pack_id)
        if not rec:
            raise SystemExit(f"No such pack '{pack_id}'. Try: python run.py status")
        return rec

    # ===================================================================== welcome-back note
    def send_return_notes(self):
        """Once a day's lessons are all over, tell the absent teacher what happened (they do nothing)."""
        now = self.svc.now()
        groups: dict[tuple, list[dict]] = {}
        for r in self.store.packs():
            if r["status"] in ("sent", "held", "scheduled", "approved", "rejected"):
                groups.setdefault((r["teacher"], r["day"]), []).append(r)
        for (teacher, day), recs in groups.items():
            key = f"{teacher}|{day}"
            last_end = max(datetime.fromisoformat(f"{day}T{r['end']}") for r in recs)
            if key in self.store.data["return_notes"] or now < last_end:
                continue
            rows = []
            for r in recs:
                scheme = self.svc.schemes.get_scheme(r["year"], r["subject"])
                ids = [l["id"] for l in scheme["lessons"]]
                nxt = ids.index(r["lesson_id"]) if r["lesson_id"] in ids else None
                outcome = (r.get("feedback") or {}).get("outcome")
                if r["status"] != "sent":
                    covered, next_step = "No pack was delivered", "Check what the class did with the cover teacher or department."
                elif r.get("mode") == "consolidate":
                    covered = f"Revision of '{r['lesson_title']}' (nothing new taught)"
                    next_step = (f"Check with {r['cover_name']}: they reported a problem. " if outcome == "problem" else "") + \
                        f"Carry on with '{r['resume_title']}'." if r.get("resume_title") else "Carry on with your plan."
                else:
                    covered = r["lesson_title"]
                    if outcome == "part":
                        next_step = f"Finish '{r['lesson_title']}', then continue the scheme."
                    elif outcome == "problem":
                        next_step = f"Check with {r['cover_name']}: they reported a problem. Likely re-teach '{r['lesson_title']}'."
                    elif nxt is not None and nxt + 1 < len(ids):
                        next_step = f"Next lesson: '{scheme['lessons'][nxt + 1]['title']}'."
                    else:
                        next_step = "Unit complete. Continue with your plan."
                rows.append({"period": r["period"], "class_name": r["class_name"], "cover_name": r["cover_name"],
                             "covered": covered, "outcome": outcome, "note": (r.get("feedback") or {}).get("note", ""),
                             "next_step": next_step})
            email = next((r["teacher_email"] for r in recs if r.get("teacher_email")), "")
            msg = build_return_note(teacher, email, day, rows, now)
            where = self.svc.mailer.send(msg, f"{now:%Y%m%d-%H%M%S}_RETURN_{teacher.replace(' ', '')}_{day}")
            self.store.data["return_notes"][key] = now.isoformat(timespec="seconds")
            self.store.save()
            self.log(f"✉ welcome-back note for {teacher} ({day}) → {email or '(no email)'}  ({where})")

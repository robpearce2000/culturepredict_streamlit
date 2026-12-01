"""Scenario tests. Run:  python -m unittest discover -s tests -v   (no API key or network needed)"""
import json
import shutil
import sys
import tempfile
import unittest
from datetime import date, datetime
from email.message import EmailMessage
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coverdesk import config, inbox
from coverdesk.adapters.base import Mailer
from coverdesk.adapters.local_json import LocalAbsences, LocalClasses, LocalTimetable
from coverdesk.adapters.scheme_yaml import YamlScheme
from coverdesk.examiner import Examiner
from coverdesk.pipeline import Orchestrator, Services
from coverdesk.position import KeywordLocator
from coverdesk.store import StateStore
from coverdesk.writers import OfflinePackWriter, PackWriter, ReviewedPackWriter

DAY, DAY2 = date(2026, 12, 2), date(2026, 12, 3)
HOD = "hod-science@example.org"


class CaptureMailer(Mailer):
    def __init__(self): self.sent = []
    def send(self, message: EmailMessage, stem: str) -> str:
        self.sent.append(message); return stem
    def subjects(self, to=None): return [m["Subject"] for m in self.sent if to is None or m["To"] == to]


class TrustedWriter(OfflinePackWriter):
    """Offline pack, but marked as written + reviewed OK, so we can test the auto-send paths."""
    def __init__(self): self.calls = 0
    def write(self, ctx, feedback=None):
        self.calls += 1
        p = super().write(ctx, feedback)
        p.pop("_offline"); p["_warnings"] = []
        p["pupil_sheet"]["word_bank"] = list("abcdefg"); p["pupil_sheet"]["sentence_starters"] = list("abc")
        p["_examiner"] = {"status": "passed", "errors": [], "warnings": []}
        return p


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = self.tmp / "data"
        shutil.copytree(config.DATA_DIR, self.data, ignore=shutil.ignore_patterns(".state", ".google", "inbox"))
        self.now = datetime(2026, 12, 1, 16, 0)
        self.mail = CaptureMailer()
        self.writer = TrustedWriter()
        self.set_absence()
        self.orch = self.make()

    def tearDown(self): shutil.rmtree(self.tmp, ignore_errors=True)

    def set_absence(self, periods=("P1", "P3", "P5"), covers=None, date_="2026-12-02", present=True, also=()):
        """Write the fake iSAMS absences. `also` = extra dates with the same absence (like real iSAMS keeping day 1)."""
        covers = covers or {"P1": ("Ms Okafor", "okafor@example.org"), "P3": ("Mr Hale", "hale@example.org"),
                            "P5": ("Mrs Brennan", "brennan@example.org")}
        recs = [{"teacher": "Mr Pearce", "teacher_email": "pearce@example.org", "date": d, "periods": list(periods),
                 "cover": {p: {"name": n, "email": e} for p, (n, e) in covers.items() if p in periods}}
                for d in (date_, *also)]
        (self.data / "absences.json").write_text(json.dumps({"absences": recs if present else []}))

    def make(self, approval="auto", writer=None, locator=None):
        s = Services(LocalAbsences(self.data), LocalTimetable(self.data), LocalClasses(self.data), YamlScheme(self.data),
                     writer or self.writer, self.mail, self.tmp / "out", StateStore(self.data / ".state" / "s.json"),
                     locator=locator or KeywordLocator(), approval=approval, reviewers=[HOD], workers=3,
                     now=lambda: self.now, log=lambda *_: None)
        return Orchestrator(s)

    def sync(self, days=(DAY,)): self.orch.sync(list(days))
    def rec(self, period="P1", day="20261202"): return self.orch.store.get(f"{day}-{period}-mrpearce")

    def reply(self, rid, verb, sender, note=""):
        m = EmailMessage(); m["Subject"] = f"Re: COVER {rid} {verb}"; m["From"] = sender; m["To"] = config.MAIL_FROM
        m.set_content(note + "\n\nOn Wed someone wrote:\n> quoted text")
        return inbox.handle(self.orch, m)


class TestAutoAndGate(Base):
    def test_auto_sends_verified_packs(self):
        self.sync()
        for p in ("P1", "P3", "P5"):
            self.assertEqual(self.rec(p)["status"], "sent")
        self.assertEqual(len(self.mail.subjects("okafor@example.org")), 1)
        self.assertEqual(self.rec("P1")["lesson_id"], "enz-3")
        self.assertEqual(self.rec("P3")["lesson_id"], "enz-3")  # partial post: finish it
        self.assertEqual(self.rec("P5")["lesson_id"], "enz-2")

    def test_idempotent(self):
        self.sync(); n = len(self.mail.sent); calls = self.writer.calls
        self.sync(); self.sync()
        self.assertEqual(len(self.mail.sent), n); self.assertEqual(self.writer.calls, calls)

    def test_review_mode_holds_then_approve_sends(self):
        self.orch = self.make("review"); self.sync()
        self.assertEqual(self.rec("P1")["status"], "held")
        self.assertEqual(self.mail.subjects("okafor@example.org"), [])
        self.assertTrue(any("REVIEW NEEDED" in s for s in self.mail.subjects(HOD)))
        self.orch.approve("20261202-P1-mrpearce")
        self.assertEqual(self.rec("P1")["status"], "sent")

    def test_unverified_is_held_even_in_auto(self):
        self.orch = self.make("auto", writer=OfflinePackWriter()); self.sync()
        self.assertEqual(self.rec("P1")["status"], "held")
        self.assertEqual(self.mail.subjects("okafor@example.org"), [])

    def test_uncertain_position_held(self):
        (self.data / "posts.json").write_text(json.dumps({"posts": []}))
        self.orch = self.make("auto"); self.sync()
        self.assertEqual(self.rec("P1")["status"], "held")
        self.assertIn("not certain", " ".join(self.rec("P1")["hold_reasons"]))

    def test_missing_cover_email_held(self):
        self.set_absence(covers={"P1": ("Ms Okafor", ""), "P3": ("Mr Hale", "hale@example.org"), "P5": ("Mrs B", "b@example.org")})
        self.orch = self.make("auto"); self.sync()
        self.assertEqual(self.rec("P1")["status"], "held")
        self.assertEqual(self.rec("P3")["status"], "sent")

    def test_auto_after_never_waits_past_lesson_start(self):
        self.now = datetime(2026, 12, 2, 8, 30)  # 20 min before P1
        self.orch = self.make("auto_after:30"); self.sync()
        r = self.rec("P1"); self.assertEqual(r["status"], "scheduled")
        self.assertEqual(r["approve_at"], "2026-12-02T08:40:00")  # start 08:50 minus 10, not now+30
        self.now = datetime(2026, 12, 2, 8, 41); self.orch.release_due()
        self.assertEqual(self.rec("P1")["status"], "sent")

    def test_urgent_alert_when_held_and_lesson_close(self):
        self.orch = self.make("review"); self.sync()
        self.now = datetime(2026, 12, 2, 8, 0); self.orch.release_due()
        self.assertTrue(any("STILL HELD" in s for s in self.mail.subjects(HOD)))
        n = len(self.mail.sent); self.orch.release_due()
        self.assertEqual(len(self.mail.sent), n)  # only once

    def test_past_lessons_skipped_same_day(self):
        self.now = datetime(2026, 12, 2, 12, 30)  # P1, P3 over
        self.sync(); self.assertIsNone(self.rec("P1")); self.assertEqual(self.rec("P5")["status"], "sent")

    def test_generation_failure_alerts(self):
        class Boom(PackWriter):
            def write(self, ctx, feedback=None): raise RuntimeError("API down")
        self.orch = self.make("auto", writer=Boom()); self.sync()
        self.assertEqual(self.rec("P1")["status"], "failed")
        self.assertTrue(any("ALERT" in s for s in self.mail.subjects(HOD)))
        self.orch = self.make("auto"); self.sync()  # recovers on the next cycle
        self.assertEqual(self.rec("P1")["status"], "sent")


class TestChanges(Base):
    def test_cover_teacher_changed_after_send(self):
        self.sync()
        self.set_absence(covers={"P1": ("Mr Stone", "stone@example.org"), "P3": ("Mr Hale", "hale@example.org"),
                                 "P5": ("Mrs Brennan", "brennan@example.org")})
        self.sync()
        self.assertTrue(any("CANCELLED" in s for s in self.mail.subjects("okafor@example.org")))
        self.assertTrue(any("now covering" in s for s in self.mail.subjects("stone@example.org")))
        self.assertEqual(self.rec("P1")["sent_to"], "stone@example.org")
        self.assertEqual(self.mail.subjects("hale@example.org").__len__(), 1)  # untouched

    def test_absence_cancelled_withdraws_and_retracts(self):
        self.sync(); self.set_absence(present=False); self.sync()
        self.assertEqual(self.rec("P1")["status"], "withdrawn")
        self.assertTrue(any("CANCELLED" in s for s in self.mail.subjects("okafor@example.org")))

    def test_one_period_dropped_only_withdraws_that_one(self):
        self.sync(); self.set_absence(periods=("P1", "P5")); self.sync()
        self.assertEqual(self.rec("P3")["status"], "withdrawn"); self.assertEqual(self.rec("P1")["status"], "sent")

    def test_late_added_period_generates_only_new(self):
        self.set_absence(periods=("P1",)); self.sync(); calls = self.writer.calls
        self.set_absence(periods=("P1", "P3")); self.sync()
        self.assertEqual(self.writer.calls, calls + 1); self.assertEqual(self.rec("P3")["status"], "sent")

    def test_timetable_change_regenerates_and_marks_updated(self):
        self.sync()
        tt = json.loads((self.data / "timetable.json").read_text())
        for l in tt["lessons"]:
            if l["period"] == "P1": l["class_id"] = "9B2"
        (self.data / "timetable.json").write_text(json.dumps(tt)); self.orch = self.make(); self.sync()
        self.assertEqual(self.rec("P1")["class_id"], "9B2"); self.assertEqual(self.rec("P1")["version"], 2)
        self.assertTrue(any("UPDATED" in s for s in self.mail.subjects("okafor@example.org")))


class TestSameClassSequence(Base):
    def test_two_lessons_same_class_same_day_are_consecutive(self):
        tt = json.loads((self.data / "timetable.json").read_text())
        tt["lessons"].append({"teacher": "Mr Pearce", "period": "P4", "class_id": "9B1", "room": "S3"})
        (self.data / "timetable.json").write_text(json.dumps(tt))
        self.set_absence(periods=("P1", "P4"), covers={"P1": ("A", "a@example.org"), "P4": ("B", "b@example.org")})
        self.orch = self.make(); self.sync()
        self.assertEqual((self.rec("P1")["lesson_id"], self.rec("P4")["lesson_id"]), ("enz-3", "enz-4"))
        self.assertIn("Continues after cover lesson", self.rec("P4")["position_note"])


class TestLoop(Base):
    def test_feedback_advances_next_day_and_part_repeats(self):
        self.set_absence(periods=("P1",), covers={"P1": ("Ms Okafor", "okafor@example.org")}); self.sync()
        self.assertEqual(self.rec("P1")["lesson_id"], "enz-3")
        out = self.reply("20261202-p1-mrpearce", "PART", "okafor@example.org", "Ran out of time on bile")
        self.assertIn("PART", out)
        self.assertEqual(self.rec("P1")["feedback"]["note"], "Ran out of time on bile")
        self.set_absence(periods=("P1",), covers={"P1": ("Ms Okafor", "okafor@example.org")}, date_="2026-12-03", also=("2026-12-02",))
        self.sync([DAY, DAY2])
        d2 = self.rec("P1", "20261203")
        self.assertEqual(d2["lesson_id"], "enz-3")  # part-finished: repeat first
        self.assertIn("part", d2["position_note"])

    def test_done_advances_to_next_lesson(self):
        self.set_absence(periods=("P1",), covers={"P1": ("Ms Okafor", "okafor@example.org")}); self.sync()
        self.reply("20261202-P1-mrpearce", "DONE", "okafor@example.org")
        self.set_absence(periods=("P1",), covers={"P1": ("Ms Okafor", "okafor@example.org")}, date_="2026-12-03", also=("2026-12-02",))
        self.sync([DAY, DAY2]); self.assertEqual(self.rec("P1", "20261203")["lesson_id"], "enz-4")

    def test_problem_does_not_count_as_taught_and_alerts(self):
        self.set_absence(periods=("P1",), covers={"P1": ("Ms Okafor", "okafor@example.org")}); self.sync()
        self.reply("20261202-P1-mrpearce", "PROBLEM", "okafor@example.org", "Class refused")
        self.assertTrue(any("problem reported" in s for s in self.mail.subjects(HOD)))
        self.set_absence(periods=("P1",), covers={"P1": ("Ms Okafor", "okafor@example.org")}, date_="2026-12-03", also=("2026-12-02",))
        self.sync([DAY, DAY2]); self.assertEqual(self.rec("P1", "20261203")["lesson_id"], "enz-3")

    def test_spoofed_and_unauthorised_replies_ignored(self):
        self.orch = self.make("review"); self.sync()
        self.assertIn("IGNORED", self.reply("20261202-P1-mrpearce", "DONE", "evil@example.org"))
        self.assertIn("IGNORED", self.reply("20261202-P1-mrpearce", "APPROVE", "okafor@example.org"))  # cover can't approve
        self.assertEqual(self.rec("P1")["status"], "held")
        self.assertIn("Approved", self.reply("20261202-P1-mrpearce", "APPROVE", HOD))
        self.assertEqual(self.rec("P1")["status"], "sent")

    def test_verb_in_body_and_reject(self):
        self.orch = self.make("review"); self.sync()
        m = EmailMessage(); m["Subject"] = "Re: COVER 20261202-P3-mrpearce"; m["From"] = HOD
        m.set_content("REJECT too hard for them\n\n> quoted")
        self.assertIn("Rejected", inbox.handle(self.orch, m))
        self.assertEqual(self.rec("P3")["status"], "rejected")
        self.assertTrue(any("NO PACK" in s for s in self.mail.subjects(HOD)))

    def test_return_note_sent_once_after_last_lesson(self):
        self.sync(); self.reply("20261202-P1-mrpearce", "DONE", "okafor@example.org", "Lovely class")
        self.reply("20261202-P3-mrpearce", "PART", "hale@example.org")
        self.now = datetime(2026, 12, 2, 14, 0); self.orch.send_return_notes()
        self.assertEqual(self.mail.subjects("pearce@example.org"), [])  # P5 not over yet
        self.now = datetime(2026, 12, 2, 15, 0); self.orch.send_return_notes(); self.orch.send_return_notes()
        notes = [m for m in self.mail.sent if m["To"] == "pearce@example.org"]
        self.assertEqual(len(notes), 1)
        body = notes[0].get_body(("plain",)).get_content()
        self.assertIn("Lovely class", body); self.assertIn("Finish 'Digestive enzymes'", body)
        self.assertNotIn("Priya", body)


class FakeExaminer(Examiner):
    def __init__(self, results): self.results, self.n = results, 0
    def review(self, pack, ctx):
        r = self.results[min(self.n, len(self.results) - 1)]; self.n += 1; return r


class TestExaminer(unittest.TestCase):
    def setUp(self):
        from datetime import date as d
        from coverdesk.models import CoverTeacher, PackContext
        from coverdesk.progress import plan_cover_lessons
        from coverdesk.models import Position
        l = LocalTimetable(config.DATA_DIR).get_lessons("Mr Pearce", d(2026, 12, 2), ["P1"])[0]
        prof = LocalClasses(config.DATA_DIR).get_profile("9B1"); sc = YamlScheme(config.DATA_DIR).get_scheme(9, "biology")
        self.ctx = PackContext(l, prof, plan_cover_lessons(sc, Position(1, "complete", "x"), 1)[0], sc, [], "Mr Pearce", CoverTeacher("X"))

    def test_error_triggers_rewrite_with_feedback_then_passes(self):
        seen = []
        class W(TrustedWriter):
            def write(s, ctx, feedback=None): seen.append(feedback); return super().write(ctx, feedback)
        ex = FakeExaminer([{"status": "failed", "errors": ["Q3: amylase breaks down protein"], "warnings": []},
                           {"status": "passed", "errors": [], "warnings": []}])
        pack = ReviewedPackWriter(W(), ex).write(self.ctx)
        self.assertEqual(pack["_examiner"]["status"], "passed")
        self.assertIn("amylase breaks down protein", seen[1][0])

    def test_persistent_error_is_flagged_so_it_gets_held(self):
        bad = {"status": "failed", "errors": ["wrong fact"], "warnings": []}
        pack = ReviewedPackWriter(TrustedWriter(), FakeExaminer([bad])).write(self.ctx)
        self.assertEqual(pack["_examiner"]["status"], "failed")
        from coverdesk.gating import hold_reasons
        self.assertTrue(hold_reasons({"examiner": pack["_examiner"], "check_problems": pack["_warnings"], "cover_email": "x"}))


if __name__ == "__main__":
    unittest.main()

"""All emails. They are built from the stored pack record, so they contain no pupil data and no absence reason.
One-tap reply links: the cover teacher replies DONE / PART / PROBLEM; the reviewer APPROVE / REJECT."""
from __future__ import annotations

import html
from datetime import datetime
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path
from urllib.parse import quote

from . import config

_DOCX = ("application", "vnd.openxmlformats-officedocument.wordprocessingml.document")


def _mailto(rec_id: str, verb: str, hint: str) -> str:
    return f"mailto:{config.MAIL_FROM}?subject={quote(f'COVER {rec_id} {verb}')}&body={quote(hint)}"


def _day(rec) -> datetime:
    return datetime.fromisoformat(rec["day"])


def _btn(href, label, colour):
    return (f"<a href='{href}' style='display:inline-block;margin:4px 6px 4px 0;padding:8px 14px;background:{colour};"
            f"color:#fff;text-decoration:none;border-radius:6px;font-weight:bold'>{html.escape(label)}</a>")


def _facts_rows(rec):
    rows = [("Class", f"{rec['class_name']} (Year {rec['year']} {rec['subject'].title()}, Set {rec['set']}, {rec['size']} pupils)"),
            ("When", f"{_day(rec):%A %d %B}, {rec.get('label', rec['period'])} ({rec.get('kind', 'single')}, {rec.get('minutes', '')} min), {rec['start']}–{rec['end']}"),
            ("Room", rec.get("room") or "see timetable"),
            ("Lesson", rec["title"])]
    return rows


def _table(rows):
    return ("<table style='border-collapse:collapse'>" + "".join(
        f"<tr><td style='padding:2px 14px 2px 0'><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>" for k, v in rows)
        + "</table>")


def _base(to, subject, text, htm, now):
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = config.MAIL_FROM, to, subject
    m["Date"] = format_datetime(now)
    m.set_content(text)
    m.add_alternative(f"<html><body style='font-family:Calibri,Arial,sans-serif;font-size:14px;color:#222'>{htm}</body></html>",
                      subtype="html")
    return m


def build_cover_email(rec: dict, docx_path: Path, now: datetime, kind: str = "new") -> EmailMessage:
    """kind: new | updated | reassigned (pack re-sent to a new cover teacher)"""
    prefix = {"new": "Cover pack", "updated": "UPDATED cover pack (replaces the earlier one)",
              "reassigned": "Cover pack (you are now covering)"}[kind]
    subject = f"{prefix}: {rec['class_name']} {_day(rec):%a %d %b} {rec.get('label', rec['period'])} ({rec['start']}–{rec['end']}) – {rec['title']}"
    facts = "\n".join(f"  {k}: {v}" for k, v in _facts_rows(rec))
    done = _mailto(rec["id"], "DONE", "Optional: anything the teacher should know?")
    part = _mailto(rec["id"], "PART", "Where did you get up to? Anything the teacher should know?")
    prob = _mailto(rec["id"], "PROBLEM", "What went wrong?")
    text = (f"Hello {rec['cover_name']},\n\nThank you for covering {rec['teacher']}'s lesson. Everything you need is in "
            f"the attached Word document.\n\n{facts}\n\n"
            "Page 1 is your one-page sheet: read it before the lesson. Print the pupil pages (2 onwards), about "
            f"{rec['size']} copies. Keep the final answers page for yourself.\nNo subject knowledge or equipment needed.\n\n"
            "AFTER THE LESSON (30 seconds): reply to this email with one word as the first line of your reply, DONE, "
            "PART (not finished) or PROBLEM, and a line about anything the teacher should know. Keep the subject line as it is.\n"
            f"Subject must contain: COVER {rec['id']}\n\n{config.SCHOOL_NAME} Science Department\n")
    htm = (f"<p>Hello {html.escape(rec['cover_name'])},</p><p>Thank you for covering <b>{html.escape(rec['teacher'])}</b>'s lesson. "
           f"Everything you need is in the attached Word document.</p>{_table(_facts_rows(rec))}"
           f"<p><b>Page 1</b> is your one-page sheet: read it before the lesson. Print the pupil pages (2 onwards), about "
           f"{rec['size']} copies. Keep the final answers page for yourself.<br>No subject knowledge or equipment needed.</p>"
           f"<p><b>After the lesson (30 seconds):</b> tap one, then send.</p>"
           f"{_btn(done, 'Lesson done', '#2e7d32')}{_btn(part, 'Part-finished', '#ef6c00')}{_btn(prob, 'There was a problem', '#c62828')}"
           f"<p style='color:#666;font-size:12px'>{html.escape(config.SCHOOL_NAME)} Science Department</p>")
    m = _base(rec["cover_email"], subject, text, htm, now)
    m.add_attachment(docx_path.read_bytes(), maintype=_DOCX[0], subtype=_DOCX[1], filename=docx_path.name)
    return m


def build_retraction_email(rec: dict, to: str, to_name: str, why: str, now: datetime) -> EmailMessage:
    subject = f"CANCELLED: cover pack {rec['class_name']} {_day(rec):%a %d %b} {rec.get('label', rec['period'])}"
    text = (f"Hello {to_name},\n\n{why}\n\n" + "\n".join(f"  {k}: {v}" for k, v in _facts_rows(rec)) +
            "\n\nPlease disregard the earlier pack for this lesson.\n")
    htm = f"<p>Hello {html.escape(to_name)},</p><p>{html.escape(why)}</p>{_table(_facts_rows(rec))}<p>Please disregard the earlier pack for this lesson.</p>"
    return _base(to, subject, text, htm, now)


def build_reviewer_email(rec: dict, review_html: Path, to: str, now: datetime, reasons: list[str]) -> EmailMessage:
    subject = f"REVIEW NEEDED: {rec['class_name']} {_day(rec):%a %d %b} {rec.get('label', rec['period'])} ({rec['start']}) – {rec['title']}"
    approve = _mailto(rec["id"], "APPROVE", "")
    reject = _mailto(rec["id"], "REJECT", "Reason (optional):")
    why = reasons or ["Approval mode requires a person's OK."]
    text = (f"A cover pack needs your OK before it is sent to {rec['cover_name']}.\n\n" +
            "\n".join(f"  {k}: {v}" for k, v in _facts_rows(rec)) + "\n\nWhy it is held:\n" +
            "\n".join(f"  - {r}" for r in why) +
            f"\n\nThe review page is attached. Reply APPROVE or REJECT (subject must contain: COVER {rec['id']}).\n"
            f"Or run: python run.py approve {rec['id']}\n")
    htm = (f"<p>A cover pack needs your OK before it is sent to <b>{html.escape(rec['cover_name'])}</b>.</p>{_table(_facts_rows(rec))}"
           f"<p><b>Why it is held:</b></p><ul>" + "".join(f"<li>{html.escape(r)}</li>" for r in why) + "</ul>"
           f"<p>{_btn(approve, 'Approve and send', '#2e7d32')}{_btn(reject, 'Reject', '#c62828')}</p>"
           f"<p style='color:#666'>The full review page is attached. Lessons start at {rec['start']}.</p>")
    m = _base(to, subject, text, htm, now)
    m.add_attachment(review_html.read_bytes(), maintype="text", subtype="html", filename=review_html.name)
    return m


def build_alert_email(subject: str, body: str, to: str, now: datetime) -> EmailMessage:
    return _base(to, f"COVER DESK ALERT: {subject}", body, f"<p>{html.escape(body)}</p>", now)


def build_return_note(teacher: str, teacher_email: str, day_str: str, rows: list[dict], now: datetime) -> EmailMessage:
    """'Welcome back' summary. rows: period, class_name, covered, outcome, note, cover_name, next_step"""
    d = datetime.fromisoformat(day_str)
    subject = f"Welcome back: cover summary for {d:%A %d %B}"
    label = {"done": "Went to plan", "part": "Part-finished", "problem": "Problem reported", None: "No report received"}
    text = [f"Hello {teacher},", "", f"Here is what happened in your lessons on {d:%A %d %B}. Nothing is needed from you except the follow-ups below.", ""]
    htm = [f"<p>Hello {html.escape(teacher)},</p><p>Here is what happened in your lessons on <b>{d:%A %d %B}</b>. "
           f"Nothing is needed from you except the follow-ups below.</p><table style='border-collapse:collapse' cellpadding='6' border='1'>"
           f"<tr style='background:#e8edf3'><th>Lesson</th><th>Covered</th><th>How it went</th><th>Your next step</th></tr>"]
    for r in rows:
        o = label.get(r["outcome"], r["outcome"])
        text += [f"{r['period']} {r['class_name']} (cover: {r['cover_name']})", f"  Covered:  {r['covered']}",
                 f"  Outcome:  {o}" + (f" – \"{r['note']}\"" if r["note"] else ""), f"  Next:     {r['next_step']}", ""]
        htm.append(f"<tr><td>{r['period']} {html.escape(r['class_name'])}<br><small>{html.escape(r['cover_name'])}</small></td>"
                   f"<td>{html.escape(r['covered'])}</td><td>{html.escape(o)}" +
                   (f"<br><i>“{html.escape(r['note'])}”</i>" if r["note"] else "") + f"</td><td>{html.escape(r['next_step'])}</td></tr>")
    htm.append("</table><p>Any work the classes produced will be with the cover teacher's notes. The scheme position for each class has been updated.</p>")
    return _base(teacher_email or "UNKNOWN-teacher@example.org", subject, "\n".join(text), "".join(htm), now)

"""Builds the cover email (text + HTML + docx attachment). Contains no pupil data and no absence reason."""
from __future__ import annotations

from email.message import EmailMessage
from pathlib import Path

from . import config
from .models import PackContext


def build_email(pack: dict, ctx: PackContext, docx_path: Path) -> EmailMessage:
    L, P, ct = ctx.lesson, ctx.profile, ctx.cover_teacher
    subject = f"Cover pack: {P.name} {L.day:%a %d %b} {L.period} ({L.start}–{L.end}) – {pack['title']}"
    text = (
        f"Hello {ct.name},\n\n"
        f"Thank you for covering {ctx.absent_teacher}'s lesson. Everything you need is in the attached Word document.\n\n"
        f"  Class:   {P.name} (Year {P.year} {P.subject.title()}, Set {P.set_number}, {P.size} pupils)\n"
        f"  When:    {L.day:%A %d %B}, {L.period}, {L.start}–{L.end}\n"
        f"  Room:    {L.room or 'see timetable'}\n"
        f"  Lesson:  {pack['title']}\n\n"
        "Page 1 is your one-page sheet: read it before the lesson. Print the pupil pages (2 onwards) "
        f"– about {P.size} copies. Keep the final answers page for yourself.\n\n"
        "No subject knowledge needed and no equipment: pupils only need a pen, pencil and ruler.\n\n"
        f"{config.SCHOOL_NAME} Science Department\n"
    )
    html = (
        f"<html><body style='font-family:Calibri,Arial,sans-serif;font-size:14px;color:#222'>"
        f"<p>Hello {ct.name},</p>"
        f"<p>Thank you for covering <b>{ctx.absent_teacher}</b>'s lesson. Everything you need is in the attached Word document.</p>"
        f"<table style='border-collapse:collapse'>"
        f"<tr><td style='padding:2px 12px 2px 0'><b>Class</b></td><td>{P.name} (Year {P.year} {P.subject.title()}, Set {P.set_number}, {P.size} pupils)</td></tr>"
        f"<tr><td style='padding:2px 12px 2px 0'><b>When</b></td><td>{L.day:%A %d %B}, {L.period}, {L.start}–{L.end}</td></tr>"
        f"<tr><td style='padding:2px 12px 2px 0'><b>Room</b></td><td>{L.room or 'see timetable'}</td></tr>"
        f"<tr><td style='padding:2px 12px 2px 0'><b>Lesson</b></td><td>{pack['title']}</td></tr></table>"
        f"<p><b>Page 1</b> is your one-page sheet: read it before the lesson. Print the pupil pages (2 onwards), "
        f"about {P.size} copies. Keep the final answers page for yourself.</p>"
        f"<p>No subject knowledge needed and no equipment: pupils only need a pen, pencil and ruler.</p>"
        f"<p>{config.SCHOOL_NAME} Science Department</p></body></html>"
    )
    msg = EmailMessage()
    msg["From"] = config.MAIL_FROM
    msg["To"] = ct.email or "UNASSIGNED-cover-teacher@example.org"
    msg["Subject"] = subject
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    msg.add_attachment(docx_path.read_bytes(), maintype="application",
                       subtype="vnd.openxmlformats-officedocument.wordprocessingml.document",
                       filename=docx_path.name)
    return msg

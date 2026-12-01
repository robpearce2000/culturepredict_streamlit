"""Builds the Word cover pack: page 1 supervisor sheet, then pupil sheet, then answers."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from . import config
from .models import PackContext

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = "E8EDF3"


def _shade(cell, hex_fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def _tight(par, before=0, after=2):
    par.paragraph_format.space_before = Pt(before)
    par.paragraph_format.space_after = Pt(after)
    par.paragraph_format.line_spacing = 1.0


def _heading(doc, text, size=10.5, before=5):
    p = doc.add_paragraph()
    _tight(p, before, 1)
    r = p.add_run(text.upper())
    r.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = NAVY
    p.paragraph_format.keep_with_next = True
    return p


def _bullets(doc, items, numbered=False, size=9):
    for i, t in enumerate(items, 1):
        p = doc.add_paragraph()
        _tight(p, 0, 1)
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        r = p.add_run((f"{i}. " if numbered else "• ") + t)
        r.font.size = Pt(size)


def _cell_text(cell, text, bold=False, size=8.5):
    cell.text = ""
    p = cell.paragraphs[0]
    _tight(p, 0, 0)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)


def _set_widths(table, widths_cm):
    table.autofit = False
    for row in table.rows:
        for c, w in zip(row.cells, widths_cm):
            c.width = Cm(w)


def _footer(doc, text):
    p = doc.sections[0].footer.paragraphs[0]
    r = p.add_run(text)
    r.font.size = Pt(7.5)
    r.font.color.rgb = RGBColor(0x77, 0x77, 0x77)


def build_docx(pack: dict, ctx: PackContext, path: Path) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.5)
    sec.top_margin, sec.bottom_margin = Cm(1.2), Cm(1.2)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.font.size = Pt(10)

    L, P, S = ctx.lesson, ctx.profile, pack["supervisor_sheet"]
    _footer(doc, f"{config.SCHOOL_NAME} · Cover Desk · {P.name} · {L.day:%a %d %b %Y} {L.label}")

    # ===================== PAGE 1: SUPERVISOR SHEET =====================
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _shade(t.rows[0].cells[0], "1F3A5F")
    c = t.rows[0].cells[0]
    c.text = ""
    p = c.paragraphs[0]
    _tight(p, 2, 2)
    r = p.add_run(f"COVER SUPERVISOR SHEET: {pack['title']}")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(13), RGBColor(255, 255, 255)

    info = doc.add_table(rows=2, cols=4)
    info.style = "Table Grid"
    cells = [
        ("Class", f"{P.name} (Year {P.year} {P.subject.title()}, Set {P.set_number})"),
        ("When", f"{L.day:%A %d %B} · {L.label} ({L.kind}, {L.minutes} min) · {L.start}–{L.end}"),
        ("Room", L.room or "see timetable"),
        ("Covering for", ctx.absent_teacher),
        ("Pupils", f"{P.size} · {P.eal_count} EAL · {P.send_count} SEND"),
        ("Cover teacher", ctx.cover_teacher.name),
        ("Level", {"stretch": "Stretch (high attaining)", "core": "Core", "supported": "Supported"}[P.tier]),
        ("Lesson type", "Revision of work already taught" if ctx.plan.mode == "consolidate" else "New content from the sheet"),
    ]
    for i, (k, v) in enumerate(cells):
        cell = info.rows[i // 4].cells[i % 4]
        cell.text = ""
        par = cell.paragraphs[0]
        _tight(par, 0, 0)
        rk = par.add_run(k + ": ")
        rk.bold, rk.font.size = True, Pt(8)
        rv = par.add_run(v)
        rv.font.size = Pt(8)
        _shade(cell, GREY)
    _set_widths(info, [4.8, 5.2, 3.9, 4.1])

    p = doc.add_paragraph()
    _tight(p, 4, 2)
    r = p.add_run("Today in one line: ")
    r.bold, r.font.size = True, Pt(9.5)
    r = p.add_run(S["lesson_in_one_line"])
    r.font.size = Pt(9.5)
    p = doc.add_paragraph()
    _tight(p, 0, 2)
    r = p.add_run("Pupils will learn: ")
    r.bold, r.font.size = True, Pt(9.5)
    r = p.add_run(pack["learning_objective"])
    r.font.size = Pt(9.5)

    _heading(doc, "Before pupils arrive")
    _bullets(doc, S["before_pupils_arrive"])
    _heading(doc, "Start of lesson: do these in order")
    _bullets(doc, S["start_of_lesson_steps"], numbered=True)

    _heading(doc, f"Timings ({L.minutes} minutes)")
    tl = S["timeline"]
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    for cell, h in zip(table.rows[0].cells, ["Time", "Phase", "You (supervisor)", "Pupils"]):
        _cell_text(cell, h, bold=True, size=8)
        _shade(cell, GREY)
    clock = datetime.strptime(L.start, "%H:%M")
    for ph in tl:
        end = clock + timedelta(minutes=ph["minutes"])
        row = table.add_row().cells
        _cell_text(row[0], f"{clock:%H:%M}–{end:%H:%M}\n({ph['minutes']} min)", size=8)
        _cell_text(row[1], ph["phase"], bold=True, size=8)
        _cell_text(row[2], ph["supervisor_does"], size=8)
        _cell_text(row[3], ph["pupils_do"], size=8)
        clock = end
    _set_widths(table, [2.2, 3.0, 7.2, 5.6])

    _heading(doc, "About this class: behaviour")
    _bullets(doc, S["behaviour_notes"])
    _heading(doc, "Early finishers")
    _bullets(doc, S["early_finishers"])
    _heading(doc, "If things go wrong")
    _bullets(doc, S["if_things_go_wrong"])
    _heading(doc, "End of lesson")
    _bullets(doc, S["end_of_lesson"])
    p = doc.add_paragraph()
    _tight(p, 3, 0)
    r = p.add_run("Answers are on the LAST page: do not hand that page to pupils until the marking phase.")
    r.italic, r.font.size = True, Pt(8)
    p.add_run().add_break(WD_BREAK.PAGE)

    # ===================== PUPIL SHEET =====================
    ps = pack["pupil_sheet"]
    p = doc.add_paragraph()
    _tight(p, 0, 2)
    r = p.add_run(f"{pack['title']}")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(16), NAVY
    p = doc.add_paragraph()
    _tight(p, 0, 4)
    p.add_run("Name: ________________________    Class: " + P.name + f"    Date: {L.day:%d/%m/%Y}").font.size = Pt(10)
    p = doc.add_paragraph()
    _tight(p, 0, 4)
    r = p.add_run("Learning objective: ")
    r.bold = True
    p.add_run(pack["learning_objective"])

    kt = doc.add_table(rows=1, cols=2)
    kt.style = "Table Grid"
    for cell, h in zip(kt.rows[0].cells, ["Keyword", "Meaning"]):
        _cell_text(cell, h, bold=True, size=9)
        _shade(cell, GREY)
    for k in pack["keywords"]:
        row = kt.add_row().cells
        _cell_text(row[0], k["word"], bold=True, size=9)
        _cell_text(row[1], k["meaning"], size=9)
    _set_widths(kt, [4.0, 14.0])

    if ps["word_bank"]:
        _heading(doc, "Word bank", 11, 8)
        doc.add_paragraph("  ·  ".join(ps["word_bank"]))
    if ps["sentence_starters"]:
        _heading(doc, "Sentence starters", 11, 4)
        _bullets(doc, ps["sentence_starters"], size=10)

    for s in ps["sections"]:
        label = {"starter": "Starter", "main": "Task", "challenge": "Challenge", "plenary": "Plenary"}[s["kind"]]
        _heading(doc, f"{label}: {s['title']}", 12, 10)
        if s.get("reading", "").strip():
            box = doc.add_table(rows=1, cols=1)
            box.style = "Table Grid"
            _shade(box.rows[0].cells[0], "FFF8E1")
            _cell_text(box.rows[0].cells[0], ("Remember: " if ctx.plan.mode == "consolidate" else "Read: ") + s["reading"], size=10)
        p = doc.add_paragraph(s["instructions"])
        p.runs[0].italic = True
        for q in s["questions"]:
            p = doc.add_paragraph()
            _tight(p, 4, 1)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(f"{q['number']}.  ")
            r.bold = True
            p.add_run(q["text"])
            m = p.add_run(f"   [{q['marks']} mark{'s' if q['marks'] != 1 else ''}]")
            m.font.size, m.font.color.rgb = Pt(8.5), RGBColor(0x66, 0x66, 0x66)
            for _ in range(max(1, min(q["marks"], 4))):
                ln = doc.add_paragraph("_" * 98)
                _tight(ln, 3, 0)
                ln.runs[0].font.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
                ln.runs[0].font.size = Pt(8)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ===================== ANSWERS =====================
    _heading(doc, "Answers: SUPERVISOR COPY (do not give to pupils until marking)", 13, 0)
    p = doc.add_paragraph("Read answers aloud slowly. Pupils mark their own work in a different colour pen. "
                          "Accept answers that mean the same thing. Marks in brackets.")
    p.runs[0].italic = True
    qmarks = {q["number"]: q["marks"] for s in ps["sections"] for q in s["questions"]}
    at = doc.add_table(rows=1, cols=3)
    at.style = "Table Grid"
    for cell, h in zip(at.rows[0].cells, ["Q", "Marks", "Answer"]):
        _cell_text(cell, h, bold=True, size=9)
        _shade(cell, GREY)
    for a in pack["answers"]:
        row = at.add_row().cells
        _cell_text(row[0], a["number"], bold=True, size=9)
        _cell_text(row[1], str(qmarks.get(a["number"], "")), size=9)
        _cell_text(row[2], a["answer"], size=9)
    _set_widths(at, [1.3, 1.5, 15.2])
    if pack.get("_warnings"):
        _heading(doc, "Notes for the department (delete before printing)", 9, 10)
        _bullets(doc, pack["_warnings"], size=8.5)

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path

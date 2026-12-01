"""Deterministic checks on a generated pack. Problems found here are fed back to Claude for a rewrite."""
from __future__ import annotations

import re

from . import limits
from .models import PackContext

# Equipment / practical-work words that must not appear as things for pupils to DO.
BANNED = ["bunsen", "beaker", "test tube", "boiling tube", "water bath", "goggles", "spotting tile",
          "pipette", "stopwatch", "measuring cylinder", "dissect", "microscope slide", "petri dish",
          "set up the", "carry out the experiment", "collect the equipment", "wash your hands"]


def _supervisor_text(pack: dict) -> str:
    s = pack["supervisor_sheet"]
    parts = [s["lesson_in_one_line"], *s["before_pupils_arrive"], *s["start_of_lesson_steps"],
             *s["behaviour_notes"], *s["early_finishers"], *s["if_things_go_wrong"], *s["end_of_lesson"]]
    for t in s["timeline"]:
        parts += [t["phase"], t["supervisor_does"], t["pupils_do"]]
    return " ".join(parts)


def _pupil_text(pack: dict) -> str:
    p = pack["pupil_sheet"]
    parts = [*p["word_bank"], *p["sentence_starters"]]
    for sec in p["sections"]:
        parts += [sec["title"], sec["reading"], sec["instructions"], *[q["text"] for q in sec["questions"]]]
    return " ".join(parts)


def check_pack(pack: dict, ctx: PackContext) -> list[str]:
    problems: list[str] = []
    s = pack["supervisor_sheet"]

    total = sum(t["minutes"] for t in s["timeline"])
    if total != ctx.lesson.minutes:
        problems.append(f"Timeline minutes add up to {total} but the lesson is {ctx.lesson.minutes} minutes. They must add up exactly.")

    lim = limits.limits_for(ctx.lesson.minutes, ctx.profile.tier)
    kind = f"{lim['kind']} ({ctx.lesson.minutes} min)"
    words = len(_supervisor_text(pack).split())
    if words > lim["supervisor_words"]:
        problems.append(f"Supervisor sheet is {words} words; for a {kind} the maximum is {lim['supervisor_words']}. Cut it down.")
    for label, items, cap in [("timeline blocks", s["timeline"], lim["max_timeline_blocks"]),
                              ("start-of-lesson steps", s["start_of_lesson_steps"], lim["max_start_steps"]),
                              ("'before pupils arrive' items", s["before_pupils_arrive"], lim["max_before"]),
                              ("behaviour notes", s["behaviour_notes"], lim["max_behaviour"]),
                              ("early-finisher tasks", s["early_finishers"], lim["max_early_finishers"]),
                              ("'if things go wrong' items", s["if_things_go_wrong"], lim["max_if_wrong"]),
                              ("end-of-lesson items", s["end_of_lesson"], lim["max_end"])]:
        if len(items) > cap:
            problems.append(f"{len(items)} {label}; for a {kind} the maximum is {cap}.")
    sections = pack["pupil_sheet"]["sections"]
    if len(sections) > lim["max_activities"]:
        problems.append(f"{len(sections)} pupil activities; for a {kind} the maximum is {lim['max_activities']}.")
    nq = sum(len(sec["questions"]) for sec in sections)
    if nq > lim["max_questions"]:
        problems.append(f"{nq} questions; for a {kind} {ctx.profile.tier} class the maximum is {lim['max_questions']}.")
    over = [q["number"] for sec in sections for q in sec["questions"] if q["marks"] > lim["max_marks_per_question"]]
    if over:
        problems.append(f"Question(s) {', '.join(over)} are worth more than {lim['max_marks_per_question']} marks, the maximum for a {ctx.profile.tier} class.")
    long_reading = [sec["title"] for sec in sections if len(sec["reading"].split()) > lim["max_reading_words"]]
    if long_reading:
        problems.append(f"Reading box too long in: {', '.join(long_reading)} (max {lim['max_reading_words']} words).")
    if ctx.profile.tier == "supported" and any(sec["kind"] == "challenge" for sec in sections):
        problems.append("Supported class: no challenge section.")
    if ctx.profile.tier == "core" and any(sec["kind"] == "challenge" for sec in sections):
        problems.append("Core class: no challenge section.")

    text = (_supervisor_text(pack) + " " + _pupil_text(pack)).lower()
    hits = sorted({w for w in BANNED if w in text})
    if hits:
        problems.append(f"Practical/equipment wording found ({', '.join(hits)}). No practicals or equipment: pupils only use pen, pencil, ruler and paper.")

    numbers = [q["number"] for sec in pack["pupil_sheet"]["sections"] for q in sec["questions"]]
    if len(numbers) != len(set(numbers)):
        problems.append("Question numbers are not unique.")
    answered = {a["number"] for a in pack["answers"]}
    missing = [n for n in numbers if n not in answered]
    if missing:
        problems.append(f"No answer given for question(s): {', '.join(missing)}.")

    tier = ctx.profile.tier
    ps = pack["pupil_sheet"]
    if tier == "supported" and (len(ps["word_bank"]) < 6 or len(ps["sentence_starters"]) < 3):
        problems.append("Supported set needs a word bank (6+ words) and 3+ sentence starters.")

    have = " ".join(k["word"].lower() for k in pack["keywords"])
    absent_kw = [k["word"] for k in ctx.plan.scheme_lesson.get("keywords", []) if k["word"].lower() not in have]
    if absent_kw:
        problems.append(f"Scheme keywords missing from the keywords list: {', '.join(absent_kw)}.")

    if not s["timeline"] or not s["start_of_lesson_steps"]:
        problems.append("Supervisor sheet needs start-of-lesson steps and a timeline.")
    return problems


def autofix_timeline(pack: dict, minutes: int) -> str | None:
    """Last resort: nudge the longest phase so the timings add up. Returns a warning if it had to."""
    tl = pack["supervisor_sheet"]["timeline"]
    diff = minutes - sum(t["minutes"] for t in tl)
    if diff == 0 or not tl:
        return None
    longest = max(tl, key=lambda t: t["minutes"])
    longest["minutes"] = max(1, longest["minutes"] + diff)
    return f"Timings were auto-adjusted by {diff:+d} min on '{longest['phase']}'. Check the timeline."

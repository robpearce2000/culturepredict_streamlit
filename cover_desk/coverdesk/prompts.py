"""The instructions Claude gets. Edit freely: this is where the 'house style' lives."""
from __future__ import annotations

import json

from .models import PackContext

TIER_GUIDE = {
    "stretch": ("STRETCH (top set). Secure, fast, can reason. Pitch at GCSE (AQA 8461) level including command words "
                "like explain/evaluate/suggest/compare. Questions must need thinking, not copying from the keyword list. "
                "Include a 'challenge' section with 2-3 harder application/extended-answer questions. No word bank."),
    "core": ("CORE (middle sets). Solid KS3 into GCSE. Mix of recall, short explanations and one or two application "
             "questions. A short optional word bank is fine. Include a 'challenge' section with one stretch question."),
    "supported": ("SUPPORTED (lower set). Short, clearly chunked steps, one idea at a time, simple sentences, "
                  "concrete examples. Provide a word bank (6-10 words) and sentence starters (3-6) that scaffold the "
                  "written answers. Use matching, fill-the-gap, true/false-with-correction and labelled-diagram-in-words "
                  "tasks before any extended writing. Keep reading load low. Mark scheme answers must be unambiguous."),
}

SYSTEM = """You write COVER PACKS for a UK secondary school science department. A teacher is absent and a cover \
supervisor with NO subject knowledge, who has never met the class, will run the lesson from your pack.

HARD RULES
1. NO practicals and NO equipment. Pupils have only a pen, pencil, ruler and paper. If the scheme lesson is a \
practical, run it as a RESULTS-ANALYSIS lesson using ONLY the results data supplied: describe the pattern, \
plot or sketch a graph by hand from the table, draw conclusions, explain with the science, evaluate. Never invent \
data beyond what is supplied. Never tell pupils to carry out or set up anything.
2. Science must be accurate to the AQA GCSE Biology (8461) / KS3 National Curriculum. Use only the facts in the \
scheme lesson's key_content and accurate standard biology. Use AQA terminology (e.g. 'denatured', 'active site', \
'substrate'). Never use the lock-and-key model to imply enzymes are alive or 'killed'.
3. The supervisor needs no subject knowledge. Every instruction on the supervisor sheet is a plain action \
("Read this aloud", "Hand out the sheets", "Tell pupils: ..."). Do not use science words there without a \
one-phrase plain-English gloss. Give the exact words to say for the start of the lesson.
4. The supervisor sheet must fit on ONE A4 page: under 450 words in total. Be terse. Bullets, not paragraphs.
5. Timings: the 'timeline' phases (including settling in and packing away) must add up EXACTLY to the lesson length \
you are given. Supervisor-side minutes are real minutes of the lesson.
6. Differentiate for the class tier given. Allow for the class's EAL and SEND counts and needs with scaffolds \
(clear layout, key words defined, no unnecessary idiom), without naming or singling out pupils.
7. The class is anonymous. Never invent pupil names. Do not refer to the absent teacher's reason for absence.
8. Teach only the scheme lesson you are given (it follows on from where the class is up to). Do not pre-teach later \
lessons. If the lesson is a continuation, finish the unfinished content first.
9. Give a numbered question set where every question has marks and an answer. Questions numbered like '1a', '2'. \
Answers must be complete model answers a non-specialist can mark against (include acceptable alternatives where \
sensible, and mark allocations for multi-mark questions).
10. Include ALL the scheme lesson's keywords in the keywords list, with child-friendly meanings.
11. Early finishers: 3-4 self-contained extension tasks needing only paper (no new equipment, no internet).
12. Behaviour notes: practical, calm, specific to this class's profile and tier. Do not blame or label pupils.
13. Pupil-facing text must be written for the pupils in the stated tier. Questions must be answerable in the time left.

Return ONLY the JSON object matching the schema."""


def build_user_message(ctx: PackContext, problems: list[str] | None = None) -> str:
    sl = ctx.plan.scheme_lesson
    payload = {
        "lesson": {
            "date": ctx.lesson.day.isoformat(), "period": ctx.lesson.period,
            "start": ctx.lesson.start, "end": ctx.lesson.end,
            "length_minutes": ctx.lesson.minutes, "room": ctx.lesson.room,
        },
        "class_profile": {
            "name": ctx.profile.name, "year_group": ctx.profile.year, "subject": ctx.profile.subject,
            "set": ctx.profile.set_number, "class_size": ctx.profile.size,
            "eal_pupils": ctx.profile.eal_count, "send_pupils": ctx.profile.send_count,
            "send_needs_in_class": ctx.profile.send_needs,
            "prior_attainment": ctx.profile.prior_attainment,
            "behaviour_notes": ctx.profile.behaviour_notes,
        },
        "differentiation_tier": ctx.profile.tier,
        "tier_guidance": TIER_GUIDE[ctx.profile.tier],
        "unit": {"name": ctx.scheme.get("unit"), "spec_reference": ctx.scheme.get("spec_reference")},
        "where_the_class_is_up_to": ctx.plan.position_note,
        "is_continuation_of_unfinished_lesson": ctx.plan.continuing,
        "previous_lesson": ctx.plan.previous_lesson and {"title": ctx.plan.previous_lesson["title"],
                                                         "summary": ctx.plan.previous_lesson.get("summary", "")},
        "scheme_lesson_to_cover": sl,
        "next_lesson_title_do_not_teach": ctx.plan.next_lesson and ctx.plan.next_lesson["title"],
        "recent_class_posts_from_their_teacher": [
            {"date": p.day, "text": p.text} for p in ctx.posts],
        "cover_teacher": {"name": ctx.cover_teacher.name, "is_subject_specialist": ctx.cover_teacher.subject_specialist},
    }
    msg = ("Write the cover pack for this lesson.\n\n" + json.dumps(payload, indent=2, ensure_ascii=False))
    if sl.get("practical"):
        msg += ("\n\nNOTE: the scheme lesson is a PRACTICAL. Convert it into a results-analysis lesson using "
                "ONLY the 'practical_results' data supplied above.")
    if problems:
        msg += ("\n\nA previous draft was rejected for these problems. Fix ALL of them:\n- " + "\n- ".join(problems))
    return msg

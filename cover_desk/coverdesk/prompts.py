"""The instructions Claude gets. Edit freely: this is where the 'house style' lives."""
from __future__ import annotations

import json

from . import limits
from .models import PackContext

TIER_GUIDE = {
    "stretch": ("STRETCH (top set). Secure and quick. Pitch at GCSE (AQA 8461) level with command words like "
                "explain/compare/suggest. Questions need thinking, not copying from the keyword list. At most ONE "
                "harder 'challenge' question or section, and only if it fits the limits. No word bank."),
    "core": ("CORE (middle sets). Solid KS3 into GCSE. Mostly recall and short explanations, one application question. "
             "A short word bank is optional. No challenge section."),
    "supported": ("SUPPORTED (lower set). Short chunked steps, one idea at a time, simple sentences, concrete examples. "
                  "Provide a word bank (6-10 words) and sentence starters (3-6). Use matching, fill-the-gap, "
                  "true/false-with-correction and one-line answers. NO extended writing, no challenge section. "
                  "Low reading load. Answers must be unambiguous."),
}

MODE_GUIDE = {
    "consolidate": (
        "CONSOLIDATE. The class has ALREADY been taught the scheme lesson you are given. Do NOT introduce any new "
        "idea. Structure: (1) a quick retrieval starter, 2-4 short questions, drawing on 'review_lessons' if given "
        "(otherwise the lesson itself); (2) practice and application of the lesson using ONLY facts in its key_content "
        "(e.g. apply it to a fresh example, label/complete/sort, short explain). The 'reading' box is a brief reminder "
        "of the key facts, NOT new teaching. If mixed_review is true, mix questions across the lessons listed. "
        "The teacher's next lesson is 'resume_lesson': do not teach it."),
    "keep_pace": (
        "KEEP PACE. This is NEW content for the class. The supervisor cannot teach it, so pupils learn it from the "
        "sheet: each activity's 'reading' box must give the facts needed, in the pupil's own reading level, using ONLY "
        "the scheme lesson's key_content. Then questions test exactly that reading. Do not go beyond it."),
}

SYSTEM = """You write COVER PACKS for a UK secondary school science department. A teacher is absent and a cover \
supervisor with NO subject knowledge, who has never met the class and has about two minutes to prepare, will run \
the lesson from your pack.

THE ONE PRINCIPLE: simple beats clever. Every extra section, instruction or question is another way for the lesson \
to go wrong. Do less, and make it work. One consistent task format across the pupil sheet. Short plain sentences.

HARD RULES
1. NO practicals and NO equipment. Pupils have only a pen, pencil, ruler and paper. If the scheme lesson is a \
practical, run it as a RESULTS-ANALYSIS lesson using ONLY the results data supplied: describe the pattern, \
plot or sketch a graph by hand from the table, draw conclusions, explain with the science, evaluate. Never invent \
data beyond what is supplied. Never tell pupils to carry out or set up anything.
2. Science must be accurate to the AQA GCSE Biology (8461) / KS3 National Curriculum. Use only the facts in the \
scheme lesson's key_content and accurate standard biology. Use AQA terminology ('denatured', 'active site', \
'substrate'). Never imply enzymes are alive or 'killed'.
3. The supervisor needs no subject knowledge. Every instruction on the supervisor sheet is a plain action \
("Read this aloud", "Hand out the sheets", "Tell pupils: ..."). No science words there without a one-phrase \
plain-English gloss. Give the exact words to say at the start. The supervisor never explains science and never \
has to judge an answer: they only read the answer sheet aloud.
4. SIZE LIMITS: obey `lesson_format.limits` EXACTLY (number of activities, questions, timeline blocks, list lengths, \
words, marks per question). A 35-minute single is tiny; do not write a double's worth. Never exceed them: \
if in doubt, cut. Pupil sheet length: as stated in the limits.
5. TIMINGS: the timeline blocks must add up EXACTLY to the lesson length given. Use the settle-in and pack-away \
minutes given in the limits. Leave the rest as working time; keep blocks few and long, not many and short.
6. MODE: follow `mode_guidance`.
7. Differentiate for the tier given. Allow for the class's EAL and SEND counts and needs with scaffolds (clear \
layout, defined key words, no idiom) without naming or singling out pupils.
8. The class is anonymous. Never invent pupil names. Never mention why the teacher is absent.
9. Questions are CLOSED and markable by a non-specialist from the answer sheet: one right answer, or a short \
explicit list of creditable points. Mark answers: number every question ('1', '2a'); every question has marks and a \
model answer; no question exceeds limits.max_marks_per_question.
10. Include ALL the scheme lesson's keywords in the keywords list, with child-friendly meanings.
11. Early finishers: tasks needing only paper, no new equipment, no internet, no marking.
12. Behaviour notes: practical, calm, specific to this class and tier. Do not blame or label pupils.
13. Pupil-facing text is written for pupils at the stated tier.

Return ONLY the JSON object matching the schema."""


def build_user_message(ctx: PackContext, problems: list[str] | None = None) -> str:
    sl, plan, L = ctx.plan.scheme_lesson, ctx.plan, ctx.lesson
    lim = limits.limits_for(L.minutes, ctx.profile.tier)
    payload = {
        "lesson": {
            "date": L.day.isoformat(), "periods": L.label, "start": L.start, "end": L.end,
            "length_minutes": L.minutes, "room": L.room,
        },
        "lesson_format": {
            "kind": lim["kind"] + (" (two periods back to back)" if lim["kind"] == "double" else " (one period)"),
            "limits": {k: v for k, v in lim.items() if k != "kind"},
        },
        "mode": plan.mode,
        "mode_guidance": MODE_GUIDE[plan.mode],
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
        "where_the_class_is_up_to": plan.position_note,
        "is_continuation_of_unfinished_lesson": plan.continuing,
        "scheme_lesson_to_use": sl,
        "mixed_review": plan.mixed_review,
        "review_lessons_for_retrieval_starter": [
            {"title": l["title"], "key_content": l.get("key_content", []), "keywords": l.get("keywords", [])}
            for l in plan.review_lessons],
        "previous_lesson": plan.previous_lesson and {"title": plan.previous_lesson["title"],
                                                     "summary": plan.previous_lesson.get("summary", "")},
        "resume_lesson_do_not_teach": (plan.resume_lesson or {}).get("title") if plan.mode == "consolidate"
        else (plan.next_lesson or {}).get("title"),
        "recent_class_posts_from_their_teacher": [{"date": p.day, "text": p.text} for p in ctx.posts],
        "cover_teacher": {"name": ctx.cover_teacher.name, "is_subject_specialist": ctx.cover_teacher.subject_specialist},
    }
    msg = "Write the cover pack for this lesson.\n\n" + json.dumps(payload, indent=2, ensure_ascii=False)
    if sl.get("practical"):
        msg += ("\n\nNOTE: the scheme lesson is a PRACTICAL. Convert it into a results-analysis lesson using "
                "ONLY the 'practical_results' data supplied above.")
    if problems:
        msg += ("\n\nA previous draft was rejected for these problems. Fix ALL of them:\n- " + "\n- ".join(problems))
    return msg

"""Independent accuracy review: a second Claude call acting as an AQA examiner / head of department.
It checks the finished pack against the department's own key_content, so a wrong fact is caught before
a pupil sees it."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod

from . import config
from . import limits
from .models import PackContext


class Examiner(ABC):
    @abstractmethod
    def review(self, pack: dict, ctx: PackContext) -> dict:
        """-> {"status": "passed"|"failed"|"unchecked", "errors": [str], "warnings": [str]}"""


class NullExaminer(Examiner):
    def review(self, pack, ctx):
        return {"status": "unchecked", "errors": [], "warnings": ["No accuracy review was run."]}


_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": ["error", "warning"]},
                "location": {"type": "string"},
                "problem": {"type": "string"},
                "fix": {"type": "string"},
            },
            "required": ["severity", "location", "problem", "fix"], "additionalProperties": False}},
    },
    "required": ["issues"], "additionalProperties": False,
}

_SYSTEM = """You are a very experienced AQA GCSE Biology (8461) examiner and head of department. You are checking a \
cover pack written by someone else before it goes to pupils and to a cover supervisor who has NO subject knowledge.

Report an issue ONLY if you are sure it is real. Severity "error" = something that would teach pupils something \
wrong, give a wrong model answer or mark, or break a hard rule. Severity "warning" = a weakness a teacher would \
want to know about (too hard/easy for the tier, unclear instruction, ambiguous question).

Check, in this order:
1. Every scientific statement, in pupil text, keywords and ANSWERS, is correct for AQA GCSE / KS3 and consistent with \
the department's key_content. Wrong or invented facts, mixed-up terms (substrate/product, enzyme/protein), and \
claims that enzymes are alive or 'killed' are errors.
2. Every model answer actually answers its question, and the marks make sense (a 2-mark question has two creditable points).
3. If the lesson analyses practical results: every figure, trend, optimum and calculation matches the supplied data \
EXACTLY. Invented data is an error.
4. Hard rules: no practicals or equipment for pupils to use (only pen, pencil, ruler, paper); the supervisor sheet \
needs no subject knowledge; the lesson does not teach content from later lessons.
5. The level suits the stated tier (stretch / core / supported), and the pack is not too much for the lesson length (a 35-minute single should feel light; a 70-minute double moderate).
6. CAN A NON-SPECIALIST RUN IT? Flag as an ERROR anything that would force the supervisor to explain science, judge an open answer, or improvise; as a WARNING anything confusing, fiddly or over-long for a tired supervisor with two minutes to prepare. Closed questions with clear model answers are good; "explain in your own words" for a supported class is not.
7. If the mode is "consolidate", the pack must not teach anything new beyond the scheme lesson (and the review lessons given for retrieval).
Return {"issues": []} when the pack is sound. Do not nitpick style."""


class ClaudeExaminer(Examiner):
    def __init__(self, model: str = config.EXAMINER_MODEL, effort: str = "medium", client=None):
        import anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort = model, effort

    def review(self, pack, ctx):
        sl = ctx.plan.scheme_lesson
        payload = {
            "tier": ctx.profile.tier, "lesson_length_minutes": ctx.lesson.minutes, "mode": ctx.plan.mode,
            "limits": limits.limits_for(ctx.lesson.minutes, ctx.profile.tier),
            "review_lessons": [{"title": l["title"], "key_content": l.get("key_content", [])} for l in ctx.plan.review_lessons],
            "department_scheme_lesson": {k: sl.get(k) for k in ("title", "objectives", "key_content", "keywords",
                                                                 "misconceptions", "practical_results")},
            "pack_to_check": {k: pack[k] for k in ("title", "learning_objective", "supervisor_sheet",
                                                   "pupil_sheet", "keywords", "answers")},
        }
        try:
            with self.client.messages.stream(
                model=self.model, max_tokens=8000, system=_SYSTEM,
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": _SCHEMA}},
                messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            ) as stream:
                msg = stream.get_final_message()
            if msg.stop_reason in ("refusal", "max_tokens"):
                return {"status": "unchecked", "errors": [], "warnings": [f"Accuracy review did not complete ({msg.stop_reason})."]}
            issues = json.loads(next(b.text for b in msg.content if b.type == "text"))["issues"]
        except Exception as e:  # never let a reviewer failure look like a pass
            return {"status": "unchecked", "errors": [], "warnings": [f"Accuracy review failed to run: {type(e).__name__}."]}
        fmt = lambda i: f"{i['location']}: {i['problem']} (fix: {i['fix']})"
        errors = [fmt(i) for i in issues if i["severity"] == "error"]
        return {"status": "failed" if errors else "passed", "errors": errors,
                "warnings": [fmt(i) for i in issues if i["severity"] == "warning"]}

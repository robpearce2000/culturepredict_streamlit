"""Pack writers: the real Claude one, and an offline one for testing the plumbing without a key."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod

from . import checks, config, limits
from .models import PackContext
from .prompts import SYSTEM, build_user_message
from .schema import PACK_SCHEMA


class PackWriter(ABC):
    @abstractmethod
    def write(self, ctx: PackContext, feedback: list[str] | None = None) -> dict:
        """Return a pack dict matching PACK_SCHEMA, plus a '_warnings' list.
        `feedback` = problems a reviewer found in an earlier draft, to be fixed."""


class ClaudePackWriter(PackWriter):
    MAX_ATTEMPTS = 3

    def __init__(self, model: str = config.MODEL, effort: str = config.EFFORT, client=None):
        import anthropic
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (from .env)
        self.model, self.effort = model, effort

    def _call(self, user_message: str) -> dict:
        a = self.anthropic
        try:
            with self.client.messages.stream(
                model=self.model, max_tokens=16000, system=SYSTEM,
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": PACK_SCHEMA}},
                messages=[{"role": "user", "content": user_message}],
            ) as stream:
                msg = stream.get_final_message()
        except a.AuthenticationError:
            raise SystemExit("Claude API key rejected. Check ANTHROPIC_API_KEY in your .env file.")
        except a.RateLimitError:
            raise SystemExit("Claude API rate limit hit. Wait a minute and run again.")
        except a.APIConnectionError:
            raise SystemExit("Could not reach the Claude API. Check your internet connection.")
        if msg.stop_reason == "refusal":
            raise RuntimeError("Claude declined to write this pack (safety refusal).")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError("Pack was cut off (max_tokens). Try again or lower the effort.")
        text = next(b.text for b in msg.content if b.type == "text")
        return json.loads(text)

    def write(self, ctx: PackContext, feedback: list[str] | None = None) -> dict:
        base = list(feedback or [])
        problems: list[str] = []
        pack: dict = {}
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            pack = self._call(build_user_message(ctx, (base + problems) or None))
            problems = checks.check_pack(pack, ctx)
            if not problems:
                pack["_warnings"] = []
                return pack
            print(f"    attempt {attempt}: {len(problems)} problem(s), rewriting: {problems[0][:90]}")
        warnings = list(problems)
        fix = checks.autofix_timeline(pack, ctx.lesson.minutes)
        if fix:
            warnings.append(fix)
        pack["_warnings"] = warnings
        return pack


class OfflinePackWriter(PackWriter):
    """No API. Builds a plain pack straight from the scheme so you can test docx/email output."""

    def write(self, ctx: PackContext, feedback: list[str] | None = None) -> dict:
        sl, m = ctx.plan.scheme_lesson, ctx.lesson.minutes
        lim = limits.limits_for(m, ctx.profile.tier)
        settle, away = lim["settle_minutes"], lim["packaway_minutes"]
        mark = 5 if m <= 45 else 10
        work = m - settle - away - mark
        kws = sl.get("keywords", [])[: lim["max_questions"]]
        rows = [("Settle and register", settle, "Greet pupils at the door, take the register, hand out sheets.", "Sit, take out pen and ruler."),
                ("Work on the sheet", work, "Read the instructions aloud once. Walk the room.", "Work through the sheet silently."),
                ("Mark the answers", mark, "Read the answers page aloud slowly.", "Mark in a different colour."),
                ("Pack away", away, "Collect sheets. Dismiss row by row.", "Pack away and leave quietly.")]
        questions = [{"number": str(i + 1), "text": f"What does the keyword '{k['word']}' mean?", "marks": 1}
                     for i, k in enumerate(kws)]
        return {
            "title": sl["title"], "learning_objective": (sl.get("objectives") or [""])[0],
            "supervisor_sheet": {
                "lesson_in_one_line": f"OFFLINE TEST PACK (not written by Claude): {ctx.plan.mode} of '{sl['title']}'.",
                "before_pupils_arrive": ["Print the pupil sheet (one per pupil)."],
                "start_of_lesson_steps": ["Greet at the door.", "Take the register.", "Hand out sheets.", "Read the objective aloud."],
                "timeline": [{"phase": a, "minutes": b, "supervisor_does": c, "pupils_do": d} for a, b, c, d in rows],
                "behaviour_notes": list(ctx.profile.behaviour_notes)[:3] or ["Calm, firm, fair."],
                "early_finishers": ["Write a 3-sentence summary of today's lesson."],
                "if_things_go_wrong": ["Contact the department office."],
                "end_of_lesson": ["Collect work and leave it on the teacher's desk."],
            },
            "pupil_sheet": {
                "word_bank": [k["word"] for k in kws] if ctx.profile.tier == "supported" else [],
                "sentence_starters": ["This means..."] if ctx.profile.tier == "supported" else [],
                "sections": [{"kind": "main", "title": "Keyword check", "reading": "", "instructions": "Answer in full sentences.",
                              "questions": questions}],
            },
            "keywords": [{"word": k["word"], "meaning": k["meaning"]} for k in sl.get("keywords", [])],
            "answers": [{"number": str(i + 1), "answer": k["meaning"]} for i, k in enumerate(kws)],
            "_warnings": ["OFFLINE mode: this pack was not written by Claude."],
            "_offline": True,
        }


class ReviewedPackWriter(PackWriter):
    """Wraps a writer with an independent accuracy review. If the examiner finds errors the pack is
    rewritten once with those errors as instructions; if errors remain the pack is flagged (and so held)."""

    def __init__(self, inner: PackWriter, examiner):
        self.inner, self.examiner = inner, examiner

    def write(self, ctx: PackContext, feedback: list[str] | None = None) -> dict:
        pack = self.inner.write(ctx, feedback)
        if pack.get("_offline"):
            pack["_examiner"] = {"status": "unchecked", "errors": [], "warnings": ["Offline pack: not reviewed."]}
            return pack
        res = self.examiner.review(pack, ctx)
        if res["status"] == "failed":
            print(f"    examiner found {len(res['errors'])} error(s); rewriting: {res['errors'][0][:90]}")
            pack = self.inner.write(ctx, (feedback or []) + [f"Accuracy reviewer: {e}" for e in res["errors"]])
            res = self.examiner.review(pack, ctx)
        pack["_examiner"] = res
        if res["status"] == "failed":
            pack.setdefault("_warnings", []).extend(f"Accuracy review: {e}" for e in res["errors"])
        return pack

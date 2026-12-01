"""Locators: decide where a class is up to from free-text Classroom posts."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from . import config
from .models import Position, Post


class PositionLocator(ABC):
    @abstractmethod
    def locate(self, scheme: dict, posts: list[Post]) -> Position: ...


class KeywordLocator(PositionLocator):
    """Offline/fallback: the furthest lesson whose title or keywords clearly appear in recent posts."""

    def locate(self, scheme, posts):
        text = " ".join(p.text.lower() for p in posts[:4])
        lessons = scheme["lessons"]
        freq: dict[str, int] = {}
        for l in lessons:
            for w in {k["word"].lower() for k in l.get("keywords", [])}:
                freq[w] = freq.get(w, 0) + 1
        best, best_score = None, 0.0
        for i, l in enumerate(lessons):
            score = sum(1 / freq[k["word"].lower()] for k in l.get("keywords", [])
                        if re.search(rf"\b{re.escape(k['word'].lower())}\b", text))  # rare keywords count more
            if l["title"].lower().rstrip("?") in text:
                score += 3
            if score >= 1.0 and score >= best_score:
                best, best_score = i, score
        if best is None:
            return Position(None, "complete", "Keyword match found no lesson in recent posts; starting at lesson 1.", confident=False)
        return Position(best, "complete",
                        f"Keyword match on recent posts suggests '{lessons[best]['title']}' was taught. Unverified.",
                        confident=False)


_SCHEMA = {
    "type": "object",
    "properties": {
        "last_taught_lesson_id": {"type": "string"},
        "status": {"type": "string", "enum": ["complete", "partial"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "evidence": {"type": "string"},
    },
    "required": ["last_taught_lesson_id", "status", "confidence", "evidence"],
    "additionalProperties": False,
}

_SYSTEM = """You help a science department work out where a class is up to in its scheme of work, by reading \
the teacher's recent Google Classroom stream (announcements, assignments, materials), newest first.

Decide the LAST scheme lesson that has actually been TAUGHT to the class.
- Posts about work set for the future ("next lesson we will...", homework due next week on a later topic) do not \
mean a lesson was taught. Homework or slides posted after a lesson normally refer to the lesson just taught.
- A post saying time ran out, or work will be finished next lesson, means status "partial" for that lesson.
- Use lesson ids exactly as given. Use "none" if nothing in the stream shows any lesson from the scheme was taught.
- confidence "high" only when a post clearly names or describes the lesson; "low" if you are guessing.
- evidence: one sentence quoting or paraphrasing the post you relied on."""


class ClaudeLocator(PositionLocator):
    def __init__(self, model: str = config.MODEL, effort: str = "low", client=None):
        import anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort = model, effort

    def locate(self, scheme, posts):
        lessons = [{"id": l["id"], "title": l["title"], "summary": l.get("summary", ""),
                    "keywords": [k["word"] for k in l.get("keywords", [])]} for l in scheme["lessons"]]
        user = json.dumps({"unit": scheme.get("unit"), "scheme_lessons_in_order": lessons,
                           "classroom_posts_newest_first": [{"date": p.day, "text": p.text} for p in posts]},
                          indent=2, ensure_ascii=False)
        with self.client.messages.stream(
            model=self.model, max_tokens=2000, system=_SYSTEM,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": _SCHEMA}},
            messages=[{"role": "user", "content": user}],
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason in ("refusal", "max_tokens"):
            return Position(None, "complete", f"Could not read the stream ({msg.stop_reason}); starting at lesson 1.", confident=False)
        r = json.loads(next(b.text for b in msg.content if b.type == "text"))
        ids = [l["id"] for l in scheme["lessons"]]
        if r["last_taught_lesson_id"] not in ids:
            return Position(None, "complete", f"Claude found no scheme lesson in the stream ({r['evidence']}). Starting at lesson 1.", confident=False)
        i = ids.index(r["last_taught_lesson_id"])
        return Position(i, r["status"],
                        f"Read from Google Classroom: last taught '{scheme['lessons'][i]['title']}' ({r['status']}). "
                        f"Evidence: {r['evidence']}", confident=r["confidence"] == "high")

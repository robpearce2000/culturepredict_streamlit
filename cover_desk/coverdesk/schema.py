"""JSON schema the Claude response must follow (used with structured outputs)."""

_S = {"type": "string"}
_I = {"type": "integer"}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_QUESTION = _obj({"number": _S, "text": _S, "marks": _I})

PACK_SCHEMA = _obj({
    "title": _S,
    "learning_objective": _S,
    "supervisor_sheet": _obj({
        "lesson_in_one_line": _S,
        "before_pupils_arrive": {"type": "array", "items": _S},
        "start_of_lesson_steps": {"type": "array", "items": _S},
        "timeline": {"type": "array", "items": _obj({
            "phase": _S, "minutes": _I, "supervisor_does": _S, "pupils_do": _S})},
        "behaviour_notes": {"type": "array", "items": _S},
        "early_finishers": {"type": "array", "items": _S},
        "if_things_go_wrong": {"type": "array", "items": _S},
        "end_of_lesson": {"type": "array", "items": _S},
    }),
    "pupil_sheet": _obj({
        "word_bank": {"type": "array", "items": _S},
        "sentence_starters": {"type": "array", "items": _S},
        "sections": {"type": "array", "items": _obj({
            "kind": {"type": "string", "enum": ["starter", "main", "challenge", "plenary"]},
            "title": _S,
            "reading": _S,  # short box of facts pupils need for this activity ("" if none)
            "instructions": _S,
            "questions": {"type": "array", "items": _QUESTION},
        })},
    }),
    "keywords": {"type": "array", "items": _obj({"word": _S, "meaning": _S})},
    "answers": {"type": "array", "items": _obj({"number": _S, "answer": _S})},
})

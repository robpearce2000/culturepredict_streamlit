"""Decides whether a pack may go out on its own. The safety rule: anything unverified is held for a person."""
from __future__ import annotations

from datetime import datetime, timedelta


def parse_mode(value: str) -> tuple[str, int]:
    v = (value or "review").strip().lower()
    if v.startswith("auto_after"):
        return "auto_after", int(v.split(":")[1]) if ":" in v else 30
    if v in ("auto", "review"):
        return v, 0
    raise SystemExit(f"Unknown approval mode '{value}'. Use review, auto, or auto_after:30.")


def hold_reasons(rec: dict) -> list[str]:
    """Reasons this pack must be looked at by a person, whatever the approval mode."""
    reasons = []
    if rec.get("offline"):
        reasons.append("Offline test pack (not written or verified by Claude).")
    problems = [w for w in rec.get("check_problems", []) if not w.startswith("OFFLINE")]
    if problems:
        reasons.append("Automatic checks still failing: " + "; ".join(problems))
    ex = rec.get("examiner") or {"status": "unchecked"}
    if ex["status"] == "failed":
        reasons.append("Accuracy review found errors: " + "; ".join(ex["errors"]))
    elif ex["status"] != "passed" and not rec.get("offline"):
        reasons.append("Accuracy review did not pass or did not run.")
    if not rec.get("position_confident", True):
        reasons.append("Starting point in the scheme of work is not certain: " + rec.get("position_note", ""))
    if not rec.get("cover_email"):
        reasons.append("No cover teacher email address (cover not allocated yet?).")
    return reasons


def decide(rec: dict, mode: str, minutes: int, now: datetime) -> tuple[str, str | None, list[str]]:
    """-> (status, approve_at_iso, reasons). status is 'held' or 'scheduled'."""
    reasons = hold_reasons(rec)
    if reasons or mode == "review":
        return "held", None, reasons or ["Approval mode is 'review': every pack needs a person's OK."]
    delay = timedelta(minutes=minutes if mode == "auto_after" else 0)
    start = datetime.fromisoformat(f"{rec['day']}T{rec['start']}")
    at = min(now + delay, start - timedelta(minutes=10))  # never wait so long the lesson is missed
    return "scheduled", max(at, now).isoformat(timespec="seconds"), []

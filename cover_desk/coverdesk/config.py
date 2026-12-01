"""Settings, paths and small helpers. Everything user-tunable lives here or in .env."""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("COVER_DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.getenv("COVER_OUTPUT_DIR", ROOT / "output"))
MODEL = os.getenv("COVER_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("COVER_EFFORT", "medium")
MAIL_FROM = os.getenv("COVER_MAIL_FROM", "covercentre@example.org")
SCHOOL_NAME = os.getenv("COVER_SCHOOL_NAME", "Example School")

# Approval: review (a person approves every pack) | auto (send if all checks pass) | auto_after:30
# (send if all checks pass, unless the reviewer objects within 30 minutes). Packs that fail any check
# or that nobody has verified are ALWAYS held for review, whatever this says.
APPROVAL = os.getenv("COVER_APPROVAL", "review")
REVIEWER_EMAILS = [e.strip().lower() for e in os.getenv("COVER_REVIEWER_EMAIL", "hod-science@example.org").split(",") if e.strip()]
EXAMINER_MODEL = os.getenv("COVER_EXAMINER_MODEL", MODEL)
STATE_DIR = DATA_DIR / ".state"
INBOX_DIR = Path(os.getenv("COVER_INBOX_DIR", DATA_DIR / "inbox"))
WORKERS = int(os.getenv("COVER_WORKERS", "4"))

# What a cover lesson does by default:
#   consolidate = practise what the class has ALREADY been taught (safest; doesn't disturb the teacher's sequence)
#   keep_pace   = teach the next scheme lesson from the sheet (riskier; best for confident top sets)
# Override per class with "cover_mode" in classes.json, or per run with --mode.
LESSON_MODE = os.getenv("COVER_MODE", "consolidate")

# Which differentiation tier each set gets. Override per class with "tier" in classes.json.
TIER_BY_SET = {1: "stretch", 2: "core", 3: "core", 4: "supported"}
DEFAULT_TIER = "supported"  # sets 5 and below


def tier_for_set(set_number: int) -> str:
    return TIER_BY_SET.get(set_number, DEFAULT_TIER)


def parse_date(value: str | date | None) -> date:
    """'today', 'tomorrow', 'YYYY-MM-DD' (or a date) -> date."""
    if isinstance(value, date):
        return value
    v = (value or "tomorrow").strip().lower()
    if v == "today":
        return date.today()
    if v == "tomorrow":
        return date.today() + timedelta(days=1)
    return datetime.strptime(v, "%Y-%m-%d").date()

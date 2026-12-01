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

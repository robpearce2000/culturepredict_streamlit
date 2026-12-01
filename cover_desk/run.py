#!/usr/bin/env python3
"""Cover Desk: one command.

  python run.py --absent "Mr Pearce" --date tomorrow --periods P1 P3 P5
  python run.py --absent "Mr Pearce" --date tomorrow --periods P1 P3 P5 --offline   # no API key needed
"""
import argparse

from coverdesk import config
from coverdesk.pipeline import build_default, run


def main():
    ap = argparse.ArgumentParser(description="Generate cover packs for an absent teacher.")
    ap.add_argument("--absent", help='Teacher name as in the timetable, e.g. "Mr Pearce"')
    ap.add_argument("--date", default="tomorrow", help="today | tomorrow | YYYY-MM-DD (default: tomorrow)")
    ap.add_argument("--periods", nargs="*", help="e.g. P1 P3 P5 (default: periods on the absence record)")
    ap.add_argument("--offline", action="store_true", help="Skip the Claude API; write a plain test pack from the scheme")
    ap.add_argument("--source", choices=["local", "classroom"], default="local",
                    help="Where class posts come from: data/posts.json (default) or your Google Classroom")
    ap.add_argument("--output", help="Output folder (default: ./output)")
    a = ap.parse_args()

    day = config.parse_date(a.date)
    if day.weekday() >= 5:
        raise SystemExit(f"{day:%A %d %B} is a weekend: no lessons. Use --date YYYY-MM-DD for a school day.")
    periods = [p.strip().upper() for x in (a.periods or []) for p in x.split(",") if p.strip()] or None
    from pathlib import Path
    svc = build_default(day, offline=a.offline, out_root=Path(a.output) if a.output else None,
                         source=a.source)
    print(f"Cover Desk · {day:%A %d %B %Y} · model: {'OFFLINE' if a.offline else config.MODEL}\n")
    results = run(svc, day, a.absent, periods)

    print("\nDone. Files in", svc.out_dir)
    for r in results:
        print(f"  {r['period']} {r['class']:<5} {r['lesson']}\n      pack:  {r['docx']}\n      email: {r['email']}")
        for w in r["warnings"]:
            print(f"      ⚠ {w}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Cover Desk.

  python run.py --absent "Mr Pearce" --date tomorrow --periods P1 P3 P5     # make the packs now (one-off)
  python run.py watch                                                       # run all day, hands-free
  python run.py status | review | approve ID | reject ID | feedback ID done|part|problem | inbox | return-notes
Add --offline to any pack-making command to test without a Claude key.
"""
import argparse
import sys
import time
from datetime import timedelta
from pathlib import Path

from coverdesk import config, inbox as inbox_mod
from coverdesk.pipeline import Orchestrator, build_default

COMMANDS = {"watch", "status", "review", "approve", "reject", "regenerate", "feedback", "inbox", "return-notes", "run"}


def common(ap):
    ap.add_argument("--offline", action="store_true", help="Skip the Claude API; plain test packs (always held for review)")
    ap.add_argument("--source", choices=["local", "classroom"], default="local",
                    help="Where class posts come from: data/posts.json (default) or your Google Classroom")
    ap.add_argument("--approval", help="review (default) | auto | auto_after:30  (overrides COVER_APPROVAL)")
    ap.add_argument("--mode", choices=["consolidate", "keep_pace"],
                    help="consolidate (default): revise what was taught. keep_pace: teach the next lesson from the sheet")
    ap.add_argument("--output", help="Output folder (default: ./output)")


def make(a):
    return Orchestrator(build_default(offline=a.offline, source=a.source, approval=a.approval, mode=getattr(a, "mode", None),
                                      out_root=Path(a.output) if a.output else None))


def cycle(orch, days, teacher=None, periods=None):
    orch.sync(days, teacher, periods)
    for line in inbox_mod.process_inbox_dir(orch, config.INBOX_DIR):
        print("  inbox:", line)
    orch.release_due()
    orch.send_return_notes()


def print_status(orch):
    recs = orch.store.packs()
    if not recs:
        print("No packs yet.")
    for r in recs:
        fb = (r.get("feedback") or {}).get("outcome", "")
        print(f"{r['id']:<28} {r['status']:<10} {r['class_name']:<5} {r['lesson_title'][:34]:<34} cover:{r['cover_name'][:18]:<18} {('report:' + fb) if fb else ''}")
        for h in r.get("hold_reasons", []):
            print(f"      ⚠ {h}")


def main():
    argv = sys.argv[1:]
    cmd = argv[0] if argv and argv[0] in COMMANDS else "run"
    if cmd == "run" and argv[:1] == ["run"]:
        argv = argv[1:]
    elif cmd != "run":
        argv = argv[1:]

    ap = argparse.ArgumentParser(prog=f"run.py {cmd if cmd != 'run' else ''}".strip())
    if cmd == "run":
        ap.add_argument("--absent", help='Teacher name as in the timetable, e.g. "Mr Pearce"')
        ap.add_argument("--date", default="tomorrow", help="today | tomorrow | YYYY-MM-DD (default: tomorrow)")
        ap.add_argument("--periods", nargs="*", help="e.g. P1 P3 P5 (default: periods on the absence record)")
        common(ap)
    elif cmd == "watch":
        ap.add_argument("--interval", type=int, default=60, help="seconds between checks (default 60)")
        ap.add_argument("--horizon", type=int, default=1, help="also look this many days ahead (default 1 = today + tomorrow)")
        ap.add_argument("--once", action="store_true", help="one cycle then exit (for a scheduled task / cron)")
        common(ap)
    elif cmd in ("approve", "reject", "regenerate", "feedback"):
        ap.add_argument("id")
        if cmd == "feedback":
            ap.add_argument("outcome", choices=["done", "part", "problem"])
        if cmd in ("reject", "feedback"):
            ap.add_argument("--note", default="", help="reason / what the cover teacher said")
        ap.add_argument("--offline", action="store_true"), ap.add_argument("--source", default="local")
        ap.add_argument("--approval"), ap.add_argument("--output"), ap.add_argument("--mode")
    else:
        common(ap)
    a = ap.parse_args(argv)
    orch = make(a)

    if cmd == "run":
        day = config.parse_date(a.date)
        if day.weekday() >= 5:
            raise SystemExit(f"{day:%A %d %B} is a weekend: no lessons. Use --date YYYY-MM-DD for a school day.")
        periods = [p.strip().upper() for x in (a.periods or []) for p in x.split(",") if p.strip()] or None
        print(f"Cover Desk · {day:%A %d %B %Y} · {'OFFLINE' if a.offline else config.MODEL} · approval: {orch.svc.approval} · mode: {orch.svc.mode}\n")
        orch.sync([day], a.absent, periods)
        print("\n--- status ---")
        print_status(orch)
        held = [r for r in orch.store.packs() if r["status"] == "held"]
        if held:
            print("\nHeld for review: open the *_review.html page, then e.g.  python run.py approve", held[0]["id"])
        print(f"\nPacks: {orch.svc.out_dir}/<date>/    Sent emails: {orch.svc.out_dir}/outbox/")
    elif cmd == "watch":
        print(f"Cover Desk watching iSAMS every {a.interval}s · approval: {orch.svc.approval} · Ctrl+C to stop")
        while True:
            today = orch.svc.now().date()
            days = [today + timedelta(days=i) for i in range(a.horizon + 1)]
            days = [d for d in days if d.weekday() < 5]
            cycle(orch, days)
            if a.once:
                break
            time.sleep(a.interval)
    elif cmd == "status":
        print_status(orch)
    elif cmd == "review":
        for r in [r for r in orch.store.packs() if r["status"] in ("held", "scheduled")]:
            print(f"{r['id']}  [{r['status']}]  {r['class_name']} {r['title']}\n   page: {r['review_html']}")
            for h in r["hold_reasons"]:
                print("   ⚠", h)
            print(f"   → python run.py approve {r['id']}   |   python run.py reject {r['id']} --note \"why\"")
    elif cmd == "approve":
        print(orch.approve(a.id))
    elif cmd == "reject":
        print(orch.reject(a.id, a.note))
    elif cmd == "regenerate":
        print(orch.regenerate(a.id))
    elif cmd == "feedback":
        print(orch.feedback(a.id, a.outcome, a.note))
    elif cmd == "inbox":
        for line in inbox_mod.process_inbox_dir(orch, config.INBOX_DIR) or ["(inbox empty)"]:
            print(line)
    elif cmd == "return-notes":
        orch.send_return_notes()


if __name__ == "__main__":
    main()

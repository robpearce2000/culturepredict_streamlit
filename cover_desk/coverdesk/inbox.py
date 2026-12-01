"""Reads replies to the cover emails. Local version: .eml files dropped in data/inbox/ (save a reply from Outlook there).
Later version: read the shared mailbox through Microsoft Graph and call the same handle() on each message.

Cover teacher replies   DONE / PART / PROBLEM   (first word of the reply, subject contains 'COVER <id>')
Reviewer replies        APPROVE / REJECT
Replies are only obeyed if they come from the right person (the pack's cover teacher / a listed reviewer)."""
from __future__ import annotations

import email
import re
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path

from .pipeline import Orchestrator

_SUBJ = re.compile(r"COVER\s+(\d{8}-P\d+-[a-z0-9]+)(?:\s+(DONE|PART|PROBLEM|APPROVE|REJECT))?", re.I)
_VERBS = {"DONE": "done", "PART": "part", "PROBLEM": "problem"}


def _clean_body(msg: EmailMessage) -> str:
    part = msg.get_body(("plain",))
    text = part.get_content() if part else ""
    lines = []
    for ln in text.splitlines():
        if ln.startswith(">") or re.match(r"^(On .* wrote:|From:|-----Original)", ln.strip()):
            break  # stop at the quoted original
        lines.append(ln)
    return "\n".join(lines).strip()


def parse_reply(msg: EmailMessage) -> dict | None:
    """-> {"pack_id", "verb", "note", "sender"} or None if it isn't a cover reply."""
    m = _SUBJ.search(msg["Subject"] or "")
    if not m:
        return None
    body = _clean_body(msg)
    verb = (m.group(2) or "").upper()
    if not verb:  # verb typed as first word of the body instead
        first = (body.split() or [""])[0].upper().strip(".,!:")
        verb = first if first in (*_VERBS, "APPROVE", "REJECT") else ""
        body = body[len(first):].strip(" .,:-\n") if verb else body
    return {"pack_id": m.group(1).lower(), "verb": verb, "note": body, "sender": parseaddr(msg["From"] or "")[1].lower()}


def handle(orch: Orchestrator, msg: EmailMessage) -> str:
    r = parse_reply(msg)
    if not r or not r["verb"]:
        return "not a recognised cover reply"
    rec = orch.store.find(r["pack_id"])
    if not rec:
        return f"unknown pack {r['pack_id']}"
    r["pack_id"] = rec["id"]  # canonical spelling
    if r["verb"] in _VERBS:
        if r["sender"] != (rec.get("cover_email") or "").lower():
            return f"IGNORED: {r['sender']} is not the cover teacher for {r['pack_id']}"
        return orch.feedback(r["pack_id"], _VERBS[r["verb"]], r["note"], by=r["sender"])
    if r["sender"] not in orch.svc.reviewers:
        return f"IGNORED: {r['sender']} is not an authorised reviewer"
    if r["verb"] == "APPROVE":
        return orch.approve(r["pack_id"], by=r["sender"])
    return orch.reject(r["pack_id"], r["note"], by=r["sender"])


def process_inbox_dir(orch: Orchestrator, inbox: Path) -> list[str]:
    results = []
    inbox.mkdir(parents=True, exist_ok=True)
    done = inbox / "processed"
    done.mkdir(exist_ok=True)
    for f in sorted(inbox.glob("*.eml")):
        msg = email.message_from_bytes(f.read_bytes(), policy=policy.default)
        out = handle(orch, msg)
        results.append(f"{f.name}: {out}")
        f.rename(done / f.name)
    return results

"""One self-contained HTML page per pack for the head of department: everything needed to say yes/no in two minutes."""
from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import quote

from . import config

E = html.escape


def write_review_page(rec: dict, pack: dict, path: Path) -> Path:
    s, ps = pack["supervisor_sheet"], pack["pupil_sheet"]
    ex = rec.get("examiner") or {}
    li = lambda xs: "<ul>" + "".join(f"<li>{E(x)}</li>" for x in xs) + "</ul>" if xs else "<p><i>none</i></p>"
    rid = rec['id']
    mt = lambda verb: "mailto:" + config.MAIL_FROM + "?subject=" + quote("COVER " + rid + " " + verb)
    qa = {a["number"]: a["answer"] for a in pack["answers"]}
    qs = ""
    for sec in ps["sections"]:
        qs += f"<h3>{E(sec['kind'].title())}: {E(sec['title'])}</h3><p><i>{E(sec['instructions'])}</i></p><ol style='list-style:none;padding:0'>"
        for q in sec["questions"]:
            qs += (f"<li><b>{E(q['number'])}.</b> {E(q['text'])} <small>[{q['marks']}]</small>"
                   f"<div style='margin:2px 0 8px 18px;color:#2e7d32'>✔ {E(qa.get(q['number'], '(no answer!)'))}</div></li>")
        qs += "</ol>"
    tl = "".join(f"<tr><td>{t['minutes']}</td><td>{E(t['phase'])}</td><td>{E(t['supervisor_does'])}</td><td>{E(t['pupils_do'])}</td></tr>"
                 for t in s["timeline"])
    status_col = "#c62828" if rec["hold_reasons"] else "#2e7d32"
    doc = f"""<!doctype html><html><head><meta charset='utf-8'><title>Review {E(rec['id'])}</title>
<style>body{{font:15px Calibri,Arial,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222}}
h1{{color:#1f3a5f}} table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ccc;padding:5px;vertical-align:top}}
.box{{border-left:5px solid {status_col};background:#f6f8fb;padding:8px 14px;margin:12px 0}} a.b{{display:inline-block;padding:8px 14px;color:#fff;text-decoration:none;border-radius:6px;margin-right:8px;font-weight:bold}}</style></head><body>
<h1>{E(pack['title'])}</h1>
<p><b>{E(rec['class_name'])}</b> · Year {rec['year']} {E(rec['subject'].title())} · Set {rec['set']} ({E(rec['tier'])}) · {rec['day']} {E(rec.get('label', rec['period']))} ({E(rec.get('kind', ''))}) {rec['start']}–{rec['end']} ({rec['minutes']} min) · mode: {E(rec.get('mode', ''))}<br>
Absent: {E(rec['teacher'])} · Cover: {E(rec['cover_name'])} &lt;{E(rec['cover_email'] or 'not allocated')}&gt;</p>
<p><a class='b' style='background:#2e7d32' href='{mt('APPROVE')}'>Approve and send</a><a class='b' style='background:#c62828' href='{mt('REJECT')}'>Reject</a>
<small>or: <code>python run.py approve {E(rec['id'])}</code></small></p>
<div class='box'><b>Why this needs you:</b>{li(rec['hold_reasons'])}</div>
<h2>Where the class is up to</h2><p>{E(rec['position_note'])}</p>
<h2>Accuracy review (second Claude pass): {E(ex.get('status', 'not run'))}</h2>
<p>Errors:</p>{li(ex.get('errors', []))}<p>Warnings:</p>{li(ex.get('warnings', []))}
<h2>Automatic checks</h2>{li(rec.get('check_problems', [])) if rec.get('check_problems') else '<p>All passed (timings add up, no equipment wording, every question answered, keywords present).</p>'}
<h2>Supervisor timeline</h2><table><tr><th>Min</th><th>Phase</th><th>Supervisor</th><th>Pupils</th></tr>{tl}</table>
<h2>Pupil tasks with model answers</h2>{qs}
<h2>Keywords</h2>{li([f"{k['word']}: {k['meaning']}" for k in pack['keywords']])}
<h2>Audit trail</h2>{li([f"{e['at']}  {e['what']}" for e in rec.get('events', [])])}
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return path

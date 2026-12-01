"""Saves the email as .eml (opens in Outlook) plus an .html preview. Later: GraphMailer."""
from __future__ import annotations

from email.message import EmailMessage
from pathlib import Path

from .base import Mailer


class EmlPreviewMailer(Mailer):
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir

    def send(self, message: EmailMessage, stem: str) -> str:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        eml = self.out_dir / f"{stem}.eml"
        eml.write_bytes(bytes(message))
        html = message.get_body(("html",))
        if html is not None:
            (self.out_dir / f"{stem}_email_preview.html").write_text(html.get_content(), encoding="utf-8")
        return str(eml)


# --- Later, for real sending (sketch, not used yet) -------------------------------------
# class GraphMailer(Mailer):
#     """POST https://graph.microsoft.com/v1.0/users/{shared-mailbox}/sendMail
#     with an app-only token (client credentials, Mail.Send), the docx as a fileAttachment."""

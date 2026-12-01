"""Tiny JSON state store: one record per cover lesson ("pack"), with an audit trail. Safe against crashes
(atomic writes). Later this can be a real database; nothing else needs to change."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path


class StateStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.data = {"packs": {}, "return_notes": {}}
        if path.exists():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def save(self):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)

    # packs --------------------------------------------------------------------------------
    def get(self, pack_id: str) -> dict | None:
        return self.data["packs"].get(pack_id)

    def put(self, rec: dict):
        self.data["packs"][rec["id"]] = rec
        self.save()

    def find(self, pack_id: str) -> dict | None:
        """Case-insensitive lookup (mail clients and people change case)."""
        want = pack_id.lower()
        return next((r for i, r in self.data["packs"].items() if i.lower() == want), None)

    def packs(self) -> list[dict]:
        return sorted(self.data["packs"].values(), key=lambda r: (r["day"], r["start"], r["id"]))

    @staticmethod
    def event(rec: dict, text: str, now: datetime):
        rec.setdefault("events", []).append({"at": now.isoformat(timespec="seconds"), "what": text})

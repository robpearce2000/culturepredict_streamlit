from __future__ import annotations

from pathlib import Path

import yaml

from .base import SchemeProvider


class YamlScheme(SchemeProvider):
    """data/schemes/year{Y}_{subject}.yaml, e.g. year9_biology.yaml"""

    def __init__(self, data_dir: Path):
        self.dir = data_dir / "schemes"

    def get_scheme(self, year: int, subject: str) -> dict:
        path = self.dir / f"year{year}_{subject.lower()}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"No scheme of work found at {path}")
        scheme = yaml.safe_load(path.read_text(encoding="utf-8"))
        ids = [l["id"] for l in scheme["lessons"]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate lesson ids in {path}")
        return scheme

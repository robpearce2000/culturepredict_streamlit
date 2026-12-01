"""Reads each class's Google Classroom stream (READ ONLY) so Cover Desk can see where the class is up to.

Profile data (set, size, EAL/SEND counts) still comes from the wrapped provider (local JSON now, iSAMS later).
Only teacher-written content is read: announcements, assignments (title + description) and materials.
Pupil submissions, grades and comments are never requested.

Privacy: if the roster scope is granted, pupil names are fetched ONLY to redact them from post text on
this machine before anything is sent to Claude.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..models import ClassProfile, Post
from .base import ClassProvider

SCOPES = [
    "https://www.googleapis.com/auth/classroom.courses.readonly",
    "https://www.googleapis.com/auth/classroom.announcements.readonly",
    "https://www.googleapis.com/auth/classroom.coursework.students.readonly",
    "https://www.googleapis.com/auth/classroom.courseworkmaterials.readonly",
    "https://www.googleapis.com/auth/classroom.rosters.readonly",  # names -> redaction only
]


class ClassroomError(RuntimeError):
    pass


def authorise(secrets_dir: Path):
    """First run opens a browser to sign in as the TEACHER; afterwards token.json is reused."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    secrets_dir.mkdir(parents=True, exist_ok=True)
    token, client = secrets_dir / "token.json", secrets_dir / "credentials.json"
    creds = Credentials.from_authorized_user_file(str(token), SCOPES) if token.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not client.exists():
                raise ClassroomError(f"Missing {client}. See README: 'Connect Google Classroom'.")
            creds = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES).run_local_server(port=0)
        token.write_text(creds.to_json())
    return creds


def build_service(secrets_dir: Path):
    from googleapiclient.discovery import build
    return build("classroom", "v1", credentials=authorise(secrets_dir), cache_discovery=False)


def _all(request_fn, key: str, **kw) -> list:
    out, token = [], None
    while True:
        r = request_fn(pageToken=token, **kw).execute()
        out += r.get(key, [])
        token = r.get("nextPageToken")
        if not token:
            return out


class GoogleClassroomClasses(ClassProvider):
    def __init__(self, profiles: ClassProvider, course_ids: dict[str, str], service=None,
                 secrets_dir: Path | None = None, redact_names: bool = True, posts_per_source: int = 10):
        self.profiles = profiles
        self.course_ids = course_ids  # class_id -> courseId (from classes.json 'classroom_course_id')
        self._service = service
        self.secrets_dir = secrets_dir
        self.redact_names = redact_names
        self.n = posts_per_source
        self._courses = None

    @property
    def service(self):
        if self._service is None:
            self._service = build_service(self.secrets_dir)
        return self._service

    # ---- profile: delegated -------------------------------------------------------------
    def get_profile(self, class_id: str) -> ClassProfile:
        return self.profiles.get_profile(class_id)

    # ---- course lookup ------------------------------------------------------------------
    def _course_id(self, class_id: str) -> str:
        if self.course_ids.get(class_id):
            return self.course_ids[class_id]
        if self._courses is None:
            self._courses = _all(self.service.courses().list, "courses", teacherId="me", courseStates=["ACTIVE"])
        pat = re.compile(rf"(?<![\w]){re.escape(class_id)}(?![\w])", re.I)
        hits = [c for c in self._courses if pat.search(f"{c.get('name', '')} {c.get('section', '')}")]
        if len(hits) == 1:
            return hits[0]["id"]
        names = "; ".join(f"{c.get('name')} [{c['id']}]" for c in self._courses) or "(none)"
        raise ClassroomError(
            f"Could not match class {class_id} to exactly one Google Classroom course ({len(hits)} matched). "
            f"Set 'classroom_course_id' for it in data/classes.json. Your active courses: {names}")

    # ---- posts --------------------------------------------------------------------------
    def _names(self, course_id: str) -> set[str]:
        if not self.redact_names:
            return set()
        try:
            studs = _all(self.service.courses().students().list, "students", courseId=course_id, pageSize=100)
        except Exception as e:  # scope not granted etc.
            print(f"    (could not read roster for name redaction: {type(e).__name__}; posts sent as written)")
            return set()
        names = set()
        for s in studs:
            n = s.get("profile", {}).get("name", {})
            for part in (n.get("givenName"), n.get("familyName"), n.get("fullName")):
                if part and len(part) > 2:
                    names.add(part)
        return names

    @staticmethod
    def _redact(text: str, names: set[str]) -> str:
        for n in sorted(names, key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(n)}\b", "[pupil]", text, flags=re.I)
        return text

    def get_posts(self, class_id: str, limit: int = 8) -> list[Post]:
        cid = self._course_id(class_id)
        c, n = self.service.courses(), self.n
        raw: list[tuple[str, str, str]] = []  # (timestamp, kind, text)

        for a in c.announcements().list(courseId=cid, pageSize=n, orderBy="updateTime desc",
                                        announcementStates=["PUBLISHED"]).execute().get("announcements", []):
            raw.append((a.get("updateTime", ""), "Announcement", a.get("text", "")))
        for w in c.courseWork().list(courseId=cid, pageSize=n, orderBy="updateTime desc",
                                     courseWorkStates=["PUBLISHED"]).execute().get("courseWork", []):
            raw.append((w.get("updateTime", ""), "Assignment", f"{w.get('title', '')}. {w.get('description', '')}"))
        for m in c.courseWorkMaterials().list(courseId=cid, pageSize=n, orderBy="updateTime desc",
                                              courseWorkMaterialStates=["PUBLISHED"]).execute().get("courseWorkMaterial", []):
            raw.append((m.get("updateTime", ""), "Material", f"{m.get('title', '')}. {m.get('description', '')}"))

        raw.sort(key=lambda r: r[0], reverse=True)
        names = self._names(cid)
        return [Post(day=ts[:10], author="", text=f"[{kind}] {self._redact(text.strip(), names)}"[:1200])
                for ts, kind, text in raw[:limit] if text.strip()]

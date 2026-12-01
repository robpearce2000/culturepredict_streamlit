"""Interfaces. Each local adapter below implements one; later you swap in the real one
(iSAMS REST API, Microsoft Graph sendMail) without touching the pipeline."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from email.message import EmailMessage

from ..models import Absence, ClassProfile, Lesson, Post


class AbsenceProvider(ABC):
    @abstractmethod
    def get_absences(self, day: date) -> list[Absence]:
        """Absences (with cover allocations) for a day. Later: iSAMS."""


class TimetableProvider(ABC):
    @abstractmethod
    def get_lessons(self, teacher: str, day: date, periods: list[str] | None) -> list[Lesson]:
        """The teacher's lessons that day, optionally limited to given periods. Later: iSAMS."""


class ClassProvider(ABC):
    @abstractmethod
    def get_profile(self, class_id: str) -> ClassProfile:
        """Anonymous class profile. MUST NOT expose pupil names. Later: iSAMS."""

    @abstractmethod
    def get_posts(self, class_id: str, limit: int = 6) -> list[Post]:
        """Recent class posts, newest first."""


class SchemeProvider(ABC):
    @abstractmethod
    def get_scheme(self, year: int, subject: str) -> dict:
        """Department scheme of work for a year group and subject."""


class Mailer(ABC):
    @abstractmethod
    def send(self, message: EmailMessage, stem: str) -> str:
        """Deliver (or preview) a message; return where it went. Later: Graph sendMail."""

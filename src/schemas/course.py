"""
Унифицированная схема курса для всех парсеров.
"""
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Course:
    """Унифицированная структура курса для всех парсеров."""

    # Обязательные поля
    course_id: str       # уникальный ID вида "source::original_id"
    title: str           # название курса
    description: str     # описание (может быть пустым)
    source: str          # платформа (stepik, openedu, urfu, ...)
    url: str             # ссылка на курс

    # Опциональные поля
    summary: Optional[str] = None               # краткое описание / summary
    category: Optional[str] = None              # категория / направление
    duration_hours: Optional[float] = None      # длительность в часах
    duration_seconds: Optional[int] = None      # длительность в секундах (Stepik)
    price_rub: Optional[float] = None           # цена в рублях
    is_free: bool = False                       # бесплатный ли
    difficulty: Optional[str] = None            # уровень: beginner/intermediate/advanced
    language: str = "ru"                        # язык курса
    rating: Optional[float] = None              # рейтинг 0-5
    students_count: Optional[int] = None        # количество студентов
    has_certificate: bool = False               # выдаётся сертификат
    document_type: Optional[str] = None         # тип документа (удостоверение, диплом...)
    study_format: Optional[str] = None          # формат: online/offline/blended
    requirements: Optional[str] = None          # требования к слушателям
    competencies_text: Optional[str] = None     # текст о формируемых компетенциях
    organization: Optional[str] = None          # организация-провайдер

    # Технические поля
    profile: Optional[str] = None              # объединённый текстовый профиль (title+desc)
    level_prev: Optional[int] = None           # предварительный уровень компетенции (1-4)

    def build_profile(self) -> str:
        """Строит текстовый профиль для векторизации."""
        parts = [
            self.title or "",
            self.summary or "",
            self.description or "",
            self.category or "",
            self.competencies_text or "",
        ]
        self.profile = " ".join(p for p in parts if p).lower().strip()
        return self.profile

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

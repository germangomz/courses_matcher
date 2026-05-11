"""
Гибридная модель подбора курсов: TF-IDF (быстрая фильтрация) + Sentence-BERT (точное ранжирование).
Работает с любым набором курсов из унифицированных загрузчиков.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas.course import Course
from src.schemas.competency import CompetencyGap, Competency


# ─────────────────────────────────────────────
# Ключевые слова уровней
# ─────────────────────────────────────────────

LEVEL_KEYWORDS = {
    1: ["знает", "основы", "понимает", "базовый", "введение", "начальный",
        "знакомство", "фундаментальный", "впервые", "основной"],
    2: ["умеет", "применяет", "самостоятельно", "средний", "навыки",
        "использует", "инструменты", "практика", "реализация", "выполнение"],
    3: ["анализирует", "оптимизирует", "разрабатывает", "продвинутый",
        "оценивает", "управляет", "проектирует", "улучшение", "экспертиза"],
    4: ["обучает", "методология", "стратегия", "экспертный", "стандарты",
        "руководит", "трансформация", "видение", "архитектура", "инновации"],
}


@dataclass
class CourseMatch:
    """Результат подбора курса под разрыв компетенции."""
    course: Course
    gap: CompetencyGap
    sbert_score: float          # схожесть Sentence-BERT (0-1)
    tfidf_score: float          # схожесть TF-IDF (0-1)
    combined_score: float       # взвешенная итоговая оценка
    covered_level: int          # уровень компетенции, покрываемый курсом (1-4)

    def to_dict(self) -> dict:
        return {
            "course_id": self.course.course_id,
            "source": self.course.source,
            "title": self.course.title,
            "url": self.course.url,
            "is_free": self.course.is_free,
            "price_rub": self.course.price_rub,
            "duration_hours": self.course.duration_hours,
            "competency_name": self.gap.competency.competency_name,
            "competency_group": self.gap.competency.group_name,
            "current_level": self.gap.current_level,
            "target_level": self.gap.target_level,
            "covered_level": self.covered_level,
            "gap": self.gap.gap,
            "sbert_score": round(self.sbert_score, 4),
            "tfidf_score": round(self.tfidf_score, 4),
            "combined_score": round(self.combined_score, 4),
            "organization": self.course.organization,
            "document_type": self.course.document_type,
        }


class CourseMatcher:
    """
    Гибридная модель подбора курсов.

    Этапы:
    1. TF-IDF предфильтрация (быстро, по порогу tfidf_threshold)
    2. Sentence-BERT точное ранжирование (медленно, только для кандидатов)
    3. Определение уровня покрытия курса
    4. Итоговый combined_score с буст-факторами
    """

    def __init__(
        self,
        tfidf_threshold: float = 0.08,
        sbert_threshold: float = 0.40,
        sbert_weight: float = 0.7,
        tfidf_weight: float = 0.3,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    ):
        self.tfidf_threshold = tfidf_threshold
        self.sbert_threshold = sbert_threshold
        self.sbert_weight = sbert_weight
        self.tfidf_weight = tfidf_weight
        self.model_name = model_name

        self._tfidf: Optional[TfidfVectorizer] = None
        self._course_tfidf = None
        self._course_embeddings = None
        self._courses: List[Course] = []
        self._sbert_model = None
        self._use_sbert = True

    # ── Инициализация ──

    def _load_sbert(self):
        """Ленивая загрузка Sentence-BERT."""
        if self._sbert_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"[INFO] Загрузка SBERT модели: {self.model_name} ...")
                self._sbert_model = SentenceTransformer(self.model_name)
                print("[INFO] SBERT загружен.")
            except ImportError:
                print("[WARN] sentence-transformers не установлен. Работаем только на TF-IDF.")
                self._use_sbert = False

    # ── Fit ──

    def fit(self, courses: List[Course]):
        """
        Индексирует все курсы.

        Args:
            courses: список Course (с заполненным .profile)
        """
        self._courses = [c for c in courses if c.profile]
        profiles = [c.profile for c in self._courses]

        print(f"[INFO] Индексация {len(self._courses)} курсов...")

        # TF-IDF
        self._tfidf = TfidfVectorizer(
            max_features=20_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._course_tfidf = self._tfidf.fit_transform(profiles)

        # SBERT
        self._load_sbert()
        if self._use_sbert:
            import torch
            self._course_embeddings = self._sbert_model.encode(
                profiles,
                batch_size=64,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

        print("[INFO] Индексация завершена.")

    # ── Оценка уровня ──

    def _estimate_level(self, course: Course, competency: Competency) -> int:
        """Определяет уровень компетенции, покрываемый курсом."""
        text = course.profile or ""

        level_scores = {}
        for level in [1, 2, 3, 4]:
            kw_score = sum(1 for kw in LEVEL_KEYWORDS[level] if kw in text)
            desc = competency.level_desc(level).lower()
            desc_words = set(desc.split()[:15])
            desc_score = sum(0.5 for w in desc_words if w in text)
            level_scores[level] = kw_score + desc_score

        if max(level_scores.values()) > 0:
            return max(level_scores, key=level_scores.get)

        # Эвристика по длине профиля
        n_words = len(text.split())
        if n_words < 50:
            return 1
        return 2

    # ── Поиск ──

    def find_courses_for_gap(
        self,
        gap: CompetencyGap,
        top_n: int = 10,
    ) -> List[CourseMatch]:
        """Находит курсы, покрывающие данный компетентностный разрыв."""
        if self._tfidf is None:
            raise RuntimeError("Модель не инициализирована. Вызовите fit() сначала.")

        gap_profile = gap.profile()
        if not gap_profile:
            return []

        # ── Этап 1: TF-IDF фильтрация ──
        gap_tfidf = self._tfidf.transform([gap_profile])
        tfidf_scores = cosine_similarity(gap_tfidf, self._course_tfidf)[0]
        candidates_idx = np.where(tfidf_scores >= self.tfidf_threshold)[0]

        if len(candidates_idx) == 0:
            # Снижаем порог если нет кандидатов
            top_k = min(50, len(tfidf_scores))
            candidates_idx = np.argsort(tfidf_scores)[-top_k:][::-1]

        # ── Этап 2: SBERT ранжирование ──
        matches = []
        if self._use_sbert and self._course_embeddings is not None:
            from sentence_transformers import util
            gap_emb = self._sbert_model.encode([gap_profile], convert_to_numpy=True)[0]

            for idx in candidates_idx:
                course = self._courses[idx]
                c_emb = self._course_embeddings[idx]

                # Косинусное сходство
                sbert_score = float(
                    np.dot(gap_emb, c_emb) / (
                        np.linalg.norm(gap_emb) * np.linalg.norm(c_emb) + 1e-9
                    )
                )
                tf_score = float(tfidf_scores[idx])

                if sbert_score < self.sbert_threshold:
                    continue

                # Определяем уровень покрытия
                covered_level = self._estimate_level(course, gap.competency)

                # Пропускаем если уровень не в нужном диапазоне
                if covered_level <= gap.current_level or covered_level > gap.target_level:
                    continue

                combined = self.sbert_weight * sbert_score + self.tfidf_weight * tf_score

                # Буст за бесплатность
                if course.is_free:
                    combined *= 1.05

                matches.append(CourseMatch(
                    course=course,
                    gap=gap,
                    sbert_score=sbert_score,
                    tfidf_score=tf_score,
                    combined_score=combined,
                    covered_level=covered_level,
                ))
        else:
            # Только TF-IDF режим
            for idx in candidates_idx:
                course = self._courses[idx]
                tf_score = float(tfidf_scores[idx])
                covered_level = self._estimate_level(course, gap.competency)
                if covered_level <= gap.current_level or covered_level > gap.target_level:
                    continue
                matches.append(CourseMatch(
                    course=course,
                    gap=gap,
                    sbert_score=0.0,
                    tfidf_score=tf_score,
                    combined_score=tf_score,
                    covered_level=covered_level,
                ))

        # Дедупликация по course_id
        seen = set()
        unique = []
        for m in sorted(matches, key=lambda x: -x.combined_score):
            if m.course.course_id not in seen:
                seen.add(m.course.course_id)
                unique.append(m)

        return unique[:top_n]

    def recommend(
        self,
        gaps: List[CompetencyGap],
        top_n_per_gap: int = 5,
        top_n_total: int = 20,
    ) -> List[CourseMatch]:
        """
        Подбирает курсы для всех разрывов.

        Args:
            gaps:           список CompetencyGap
            top_n_per_gap:  максимум курсов на один разрыв
            top_n_total:    максимум итоговых рекомендаций

        Returns:
            Отсортированный список CourseMatch
        """
        all_matches: List[CourseMatch] = []
        seen_courses: set = set()

        for gap in gaps:
            matches = self.find_courses_for_gap(gap, top_n=top_n_per_gap * 2)
            for m in matches:
                if m.course.course_id not in seen_courses:
                    seen_courses.add(m.course.course_id)
                    all_matches.append(m)
                if len([x for x in all_matches if x.gap == gap]) >= top_n_per_gap:
                    break

        # Сортируем: большие разрывы важнее, внутри — по combined_score
        all_matches.sort(key=lambda x: (-x.gap.gap, -x.combined_score))
        return all_matches[:top_n_total]

    def results_to_dataframe(self, matches: List[CourseMatch]) -> pd.DataFrame:
        """Конвертирует результаты в DataFrame."""
        return pd.DataFrame([m.to_dict() for m in matches])

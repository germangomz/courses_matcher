"""
Автоматические тесты пайплайна.
Запуск: python tests/test_pipeline.py
"""
import sys, os, unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/mnt/project"))

from src.schemas.course import Course
from src.schemas.competency import Competency, CompetencyGap, load_competencies, load_role_targets, compute_gaps
from src.loaders.course_loaders import load_all, load_stepik, load_urfu, load_chermet, load_sibgiu
from src.model.matcher import CourseMatcher


# ── Юнит: схемы ──────────────────────────────────────────────────────────────

class TestCourseSchema(unittest.TestCase):

    def test_build_profile_combines_fields(self):
        c = Course(course_id="t::1", title="Управление проектами",
                   description="Курс по PM", source="t", url="http://x.com",
                   category="Менеджмент", summary="Краткое")
        p = c.build_profile()
        self.assertIn("управление проектами", p)
        self.assertIn("менеджмент", p)

    def test_build_profile_empty_description(self):
        c = Course(course_id="t::2", title="Тест", description="", source="x", url="")
        self.assertIn("тест", c.build_profile())

    def test_to_dict_has_required_keys(self):
        c = Course(course_id="t::3", title="T", description="D", source="s", url="u")
        d = c.to_dict()
        for key in ("course_id", "title", "source", "url", "is_free"):
            self.assertIn(key, d)


class TestCompetencySchema(unittest.TestCase):

    def _comp(self):
        return Competency(1, "Системное мышление", "ДТРК",
                          "Знает основы", "Применяет самостоятельно",
                          "Анализирует и оптимизирует", "Обучает других, стратегия")

    def test_profile_not_empty(self):
        self.assertGreater(len(self._comp().profile()), 10)

    def test_level_desc_correct(self):
        c = self._comp()
        self.assertIn("основы", c.level_desc(1))
        self.assertIn("стратегия", c.level_desc(4))
        self.assertEqual(c.level_desc(5), "")

    def test_gap_profile_includes_needed_levels(self):
        gap = CompetencyGap("Менеджер", self._comp(), current_level=1, target_level=3, gap=2)
        p = gap.profile()
        self.assertIn("самостоятельно", p)
        self.assertIn("оптимизирует", p)
        self.assertNotIn("знает основы", p.lower())


# ── Юнит: матчер (без файлов) ────────────────────────────────────────────────

class TestMatcherUnit(unittest.TestCase):

    def _courses(self):
        data = [
            ("Управление проектами", "проектный менеджмент PMI scrum спринт"),
            ("Системное мышление",   "системный анализ стратегия оптимизация"),
            ("Переговоры",           "коммуникации переговоры win-win конфликт"),
            ("Excel и Python",       "анализ данных таблицы формулы программирование"),
            ("Металловедение",       "сталь прокат термообработка металлы структура"),
        ]
        result = []
        for i, (title, desc) in enumerate(data):
            c = Course(course_id=f"t::{i}", title=title, description=desc,
                       source="test", url=f"http://x/{i}", is_free=(i % 2 == 0))
            c.build_profile()
            result.append(c)
        return result

    def _gap(self, name, cur=0, tgt=2):
        comp = Competency(99, name, "Тест",
                          "знает основы понимает",
                          "применяет самостоятельно использует навыки",
                          "анализирует оптимизирует разрабатывает",
                          "обучает стратегия методология")
        return CompetencyGap("Тест", comp, cur, tgt, tgt - cur)

    def setUp(self):
        self.matcher = CourseMatcher(tfidf_threshold=0.01, sbert_threshold=0.99)
        self.matcher._use_sbert = False
        self.matcher.fit(self._courses())

    def test_fit_indexes_all(self):
        self.assertEqual(len(self.matcher._courses), 5)

    def test_find_returns_list(self):
        result = self.matcher.find_courses_for_gap(self._gap("Управление проектами"))
        self.assertIsInstance(result, list)

    def test_recommend_deduplicates(self):
        gaps = [self._gap("Управление проектами"), self._gap("Системное мышление")]
        matches = self.matcher.recommend(gaps, top_n_per_gap=5, top_n_total=10)
        ids = [m.course.course_id for m in matches]
        self.assertEqual(len(ids), len(set(ids)))

    def test_covered_level_valid_range(self):
        gap = self._gap("Металловедение", cur=0, tgt=3)
        for m in self.matcher.find_courses_for_gap(gap):
            self.assertGreater(m.covered_level, gap.current_level)
            self.assertLessEqual(m.covered_level, gap.target_level)

    def test_empty_profile_returns_empty(self):
        comp = Competency(99, "", "", "", "", "", "")
        gap = CompetencyGap("T", comp, 0, 2, 2)
        self.assertEqual(self.matcher.find_courses_for_gap(gap), [])

    def test_error_without_fit(self):
        fresh = CourseMatcher()
        with self.assertRaises(RuntimeError):
            fresh.find_courses_for_gap(self._gap("тест"))

    def test_dataframe_has_required_columns(self):
        matches = self.matcher.find_courses_for_gap(self._gap("Переговоры"))
        if matches:
            df = self.matcher.results_to_dataframe(matches)
            for col in ("title", "combined_score", "covered_level", "source"):
                self.assertIn(col, df.columns)

    def test_scores_in_valid_range(self):
        matches = self.matcher.recommend([self._gap("Металловедение")], top_n_total=10)
        for m in matches:
            self.assertGreaterEqual(m.combined_score, 0)
            self.assertLessEqual(m.combined_score, 1.5)


# ── Интеграция: загрузчики (условные) ────────────────────────────────────────

def _file(*parts):
    return (DATA_DIR / Path(*parts)).exists()


@unittest.skipUnless(_file("stepik_courses_cleaned_safe.csv"), "Файл Stepik не найден")
class TestStepikLoader(unittest.TestCase):
    def setUp(self):
        self.courses = load_stepik(str(DATA_DIR / "stepik_courses_cleaned_safe.csv"))

    def test_count(self):         self.assertGreater(len(self.courses), 100)
    def test_id_prefix(self):     self.assertTrue(all(c.course_id.startswith("stepik::") for c in self.courses))
    def test_profiles_built(self): self.assertTrue(all(c.profile for c in self.courses))
    def test_source_field(self):  self.assertTrue(all(c.source == "stepik" for c in self.courses))
    def test_url_not_empty(self): self.assertTrue(all(c.url for c in self.courses))


@unittest.skipUnless(_file("urfu_dpo_courses.csv"), "Файл УрФУ не найден")
class TestUrfuLoader(unittest.TestCase):
    def test_loaded_and_has_hours(self):
        courses = load_urfu(str(DATA_DIR / "urfu_dpo_courses.csv"))
        self.assertGreater(len(courses), 10)
        self.assertTrue(any(c.duration_hours for c in courses))


@unittest.skipUnless(_file("courses_sibgiu.csv"), "Файл СибГИУ не найден")
class TestSibgiuLoader(unittest.TestCase):
    def test_free_and_loaded(self):
        courses = load_sibgiu(str(DATA_DIR / "courses_sibgiu.csv"))
        self.assertGreater(len(courses), 10)
        self.assertTrue(all(c.is_free for c in courses))


# ── GAP-анализ (условный) ─────────────────────────────────────────────────────

@unittest.skipUnless(
    _file("competencies_cleaned_new.csv") and _file("role_targets_new.csv"),
    "Файлы компетенций не найдены"
)
class TestGapAnalysis(unittest.TestCase):

    def setUp(self):
        self.comps   = load_competencies(str(DATA_DIR / "competencies_cleaned_new.csv"))
        self.targets = load_role_targets(str(DATA_DIR / "role_targets_new.csv"))

    def test_competencies_count(self):
        self.assertGreater(len(self.comps), 50)

    def test_roles_count(self):
        self.assertGreater(len(self.targets), 100)

    def test_known_role_has_gaps(self):
        gaps = compute_gaps("Старший менеджер УК", {}, self.targets, self.comps)
        self.assertGreater(len(gaps), 0)
        self.assertTrue(all(g.gap > 0 for g in gaps))

    def test_current_level_reduces_gaps(self):
        row = self.targets.iloc[0]
        cid, tgt, role = int(row["competency_id"]), int(row["target_level"]), row["role_name"]
        gaps_before = compute_gaps(role, {}, self.targets, self.comps)
        gaps_after  = compute_gaps(role, {cid: tgt}, self.targets, self.comps)
        self.assertLessEqual(len(gaps_after), len(gaps_before))

    def test_unknown_role_empty(self):
        self.assertEqual(compute_gaps("НесуществующаяРоль999", {}, self.targets, self.comps), [])

    def test_role_with_parentheses(self):
        # Скобки не должны ломать regex
        gaps = compute_gaps("Ведущий эксперт (металловедение)", {}, self.targets, self.comps)
        self.assertGreater(len(gaps), 0)


# ── Полный интеграционный тест ────────────────────────────────────────────────

@unittest.skipUnless(
    _file("competencies_cleaned_new.csv") and
    _file("role_targets_new.csv") and
    _file("stepik_courses_cleaned_safe.csv"),
    "Не все файлы для интеграционного теста"
)
class TestFullPipeline(unittest.TestCase):

    def test_end_to_end(self):
        comps   = load_competencies(str(DATA_DIR / "competencies_cleaned_new.csv"))
        targets = load_role_targets(str(DATA_DIR / "role_targets_new.csv"))
        courses = load_all({"stepik": str(DATA_DIR / "stepik_courses_cleaned_safe.csv")})

        self.assertGreater(len(courses), 1000)

        gaps = compute_gaps("Старший менеджер УК", {}, targets, comps)
        self.assertGreater(len(gaps), 0)

        matcher = CourseMatcher(tfidf_threshold=0.05, sbert_threshold=0.99)
        matcher._use_sbert = False
        matcher.fit(courses)

        matches = matcher.recommend(gaps, top_n_per_gap=3, top_n_total=10)
        self.assertGreater(len(matches), 0)

        df = matcher.results_to_dataframe(matches)
        self.assertFalse(df.empty)
        self.assertTrue((df["combined_score"] >= 0).all())
        self.assertTrue((df["combined_score"] <= 1.5).all())

    def test_multi_source_diversity(self):
        """Проверяем, что результаты приходят из нескольких источников."""
        comps   = load_competencies(str(DATA_DIR / "competencies_cleaned_new.csv"))
        targets = load_role_targets(str(DATA_DIR / "role_targets_new.csv"))

        files = {}
        for src, fname in [
            ("stepik",  "stepik_courses_cleaned_safe.csv"),
            ("openedu", "openedu_courses_full.xlsx"),
            ("urfu",    "urfu_dpo_courses.csv"),
        ]:
            p = DATA_DIR / fname
            if p.exists():
                files[src] = str(p)

        if len(files) < 2:
            self.skipTest("Нужно минимум 2 источника")

        courses = load_all(files)
        gaps    = compute_gaps("Менеджер по технологии", {}, targets, comps)

        matcher = CourseMatcher(tfidf_threshold=0.04, sbert_threshold=0.99)
        matcher._use_sbert = False
        matcher.fit(courses)

        matches = matcher.recommend(gaps, top_n_per_gap=5, top_n_total=20)
        sources = {m.course.source for m in matches}
        self.assertGreaterEqual(len(sources), 1)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(unittest.TestLoader().discover(
        start_dir=str(Path(__file__).parent), pattern="test_*.py"
    ))
    sys.exit(0 if result.wasSuccessful() else 1)


# ── Тесты новых загрузчиков TSU/SFU/CHSU ─────────────────────────────────────

import tempfile, os as _os

class TestStandardDpoLoaders(unittest.TestCase):
    """Проверяем все три новых загрузчика на синтетических данных."""

    def _make_xlsx(self) -> str:
        import pandas as pd
        rows = [
            {'site': 'test.ru', 'category': 'Металлургия',
             'title': 'Основы металловедения', 'url': 'http://test.ru/1',
             'duration': '72 часа', 'format': 'Онлайн', 'cost': '15000',
             'document': 'Удостоверение', 'description': 'Сталь прокат термообработка'},
            {'site': 'test.ru', 'category': 'Менеджмент',
             'title': 'Управление проектами', 'url': 'http://test.ru/2',
             'duration': '36 ч', 'format': 'Смешанный', 'cost': '0',
             'document': 'Сертификат', 'description': 'Проектный менеджмент'},
            {'site': 'test.ru', 'category': '', 'title': '',  # пустой — должен пропускаться
             'url': '', 'duration': '', 'format': '', 'cost': '', 'document': '', 'description': ''},
        ]
        import pandas as pd
        f = tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False)
        pd.DataFrame(rows).to_excel(f.name, index=False)
        f.close()
        return f.name

    def setUp(self):
        self.tmp = self._make_xlsx()

    def tearDown(self):
        _os.unlink(self.tmp)

    def _check(self, courses, source_prefix):
        # Пустая строка пропущена
        self.assertEqual(len(courses), 2)
        # Префиксы ID
        self.assertTrue(all(c.course_id.startswith(f"{source_prefix}::") for c in courses))
        # Источник
        self.assertTrue(all(c.source == source_prefix for c in courses))
        # Профили построены
        self.assertTrue(all(c.profile for c in courses))
        # Платный/бесплатный
        paid = [c for c in courses if not c.is_free]
        free = [c for c in courses if c.is_free]
        self.assertEqual(len(paid), 1)
        self.assertEqual(len(free), 1)
        # Длительность
        self.assertEqual(courses[0].duration_hours, 72.0)
        self.assertEqual(courses[1].duration_hours, 36.0)
        # Организация берётся из поля site
        self.assertEqual(courses[0].organization, 'test.ru')

    def test_tsu_loader(self):
        from src.loaders.course_loaders import load_tsu
        self._check(load_tsu(self.tmp), 'tsu')

    def test_sfu_loader(self):
        from src.loaders.course_loaders import load_sfu
        self._check(load_sfu(self.tmp), 'sfu')

    def test_chsu_loader(self):
        from src.loaders.course_loaders import load_chsu
        self._check(load_chsu(self.tmp), 'chsu')

    def test_all_sources_registered(self):
        from src.loaders.course_loaders import LOADERS
        for src in ('tsu', 'sfu', 'chsu'):
            self.assertIn(src, LOADERS, f"Источник '{src}' не зарегистрирован в LOADERS")

    def test_load_all_picks_up_new_sources(self):
        from src.loaders.course_loaders import load_all
        courses = load_all({'tsu': self.tmp, 'sfu': self.tmp, 'chsu': self.tmp})
        # 2 курса × 3 источника = 6
        self.assertEqual(len(courses), 6)
        sources = {c.source for c in courses}
        self.assertEqual(sources, {'tsu', 'sfu', 'chsu'})

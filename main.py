"""
Главный пайплайн: загрузка курсов → GAP-анализ → подбор курсов → сохранение результатов.

Использование:
    python main.py --role "Старший менеджер УК" --data-dir /path/to/data

    или программно:
        from main import run_pipeline
        results = run_pipeline(role_name="...", data_dir="...", current_levels={})
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

# Добавляем корень проекта в PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent))

from src.loaders.course_loaders import load_all
from src.schemas.competency import load_competencies, load_role_targets, compute_gaps
from src.model.matcher import CourseMatcher


# ─────────────────────────────────────────────
# Конфигурация файлов по умолчанию
# ─────────────────────────────────────────────

DEFAULT_FILES = {
    "stepik":   "stepik_courses_cleaned_safe.csv",
    "urfu":     "urfu_dpo_courses.csv",
    "chermet":  "chermet_courses.csv",
    "bmstu":    "bmstu_do_courses_full.csv",
    "sibgiu":   "courses_sibgiu.csv",
    "tpu":      "tpu_programs.csv",
    "spbstu":   "spbstu_all_full_final.xlsx",
    "nntu":     "nntu_programs.xlsx",
    "openedu":  "openedu_courses_full.xlsx",
    "trudvsem": "trudvsem_full.xlsx",
    "misis":    "programs_final_categories.xlsx",
    "tsu":      "tsu_skills_clean.xlsx",
    "sfu":      "sfu_programs.xlsx",
    "chsu":     "chsu_programs.xlsx",
}

COMPETENCIES_FILE = "competencies_cleaned_new.csv"
ROLE_TARGETS_FILE = "role_targets_new.csv"


# ─────────────────────────────────────────────
# Основная функция
# ─────────────────────────────────────────────

def run_pipeline(
    role_name: str,
    data_dir: str = ".",
    current_levels: Optional[Dict[int, int]] = None,
    top_n_per_gap: int = 5,
    top_n_total: int = 30,
    output_path: Optional[str] = None,
    only_free: bool = False,
    sources: Optional[list] = None,
    tfidf_threshold: float = 0.08,
    sbert_threshold: float = 0.40,
) -> pd.DataFrame:
    """
    Полный пайплайн подбора курсов.

    Args:
        role_name:        название роли (или подстрока)
        data_dir:         директория с файлами данных
        current_levels:   текущие уровни сотрудника {competency_id: level}
        top_n_per_gap:    максимум курсов на каждый разрыв
        top_n_total:      максимум итоговых рекомендаций
        output_path:      путь для сохранения CSV-результата
        only_free:        возвращать только бесплатные курсы
        sources:          список источников (None = все)
        tfidf_threshold:  порог TF-IDF предфильтрации
        sbert_threshold:  порог SBERT для финального отбора

    Returns:
        DataFrame с рекомендованными курсами
    """
    data_dir = Path(data_dir)
    current_levels = current_levels or {}

    # ── 1. Загрузка компетенций ──
    comp_path = data_dir / COMPETENCIES_FILE
    targets_path = data_dir / ROLE_TARGETS_FILE

    print(f"\n{'='*60}")
    print(f"  Роль: {role_name}")
    print(f"  Источник данных: {data_dir}")
    print(f"{'='*60}\n")

    print("[1/4] Загрузка матрицы компетенций...")
    competencies = load_competencies(str(comp_path))
    role_targets = load_role_targets(str(targets_path))
    print(f"      Загружено компетенций: {len(competencies)}")
    print(f"      Загружено связей роль-компетенция: {len(role_targets)}")

    # ── 2. GAP-анализ ──
    print("\n[2/4] GAP-анализ...")
    gaps = compute_gaps(role_name, current_levels, role_targets, competencies)

    if not gaps:
        print(f"[WARN] Для роли '{role_name}' не найдено разрывов компетенций.")
        print("       Проверьте правильность названия роли.")
        # Показываем похожие роли
        all_roles = role_targets["role_name"].unique()
        similar = [r for r in all_roles if role_name.lower()[:10] in r.lower()][:5]
        if similar:
            print("       Похожие роли:")
            for r in similar:
                print(f"         - {r}")
        return pd.DataFrame()

    print(f"      Найдено разрывов: {len(gaps)}")
    print(f"      Топ разрывов:")
    for g in sorted(gaps, key=lambda x: -x.gap)[:5]:
        print(f"        [{g.current_level}→{g.target_level}] {g.competency.competency_name}")

    # ── 3. Загрузка курсов ──
    print("\n[3/4] Загрузка курсов из всех источников...")
    file_map = {}
    for source, filename in DEFAULT_FILES.items():
        if sources and source not in sources:
            continue
        full_path = data_dir / filename
        if full_path.exists():
            file_map[source] = str(full_path)
        else:
            print(f"[SKIP] {source}: файл не найден ({filename})")

    all_courses = load_all(file_map)
    print(f"      Итого загружено курсов: {len(all_courses)}")

    if not all_courses:
        print("[ERR] Нет курсов для анализа.")
        return pd.DataFrame()

    # Фильтр только бесплатных
    if only_free:
        all_courses = [c for c in all_courses if c.is_free]
        print(f"      После фильтра (только бесплатные): {len(all_courses)}")

    # ── 4. Инициализация модели и подбор ──
    print("\n[4/4] Инициализация модели и подбор курсов...")
    matcher = CourseMatcher(
        tfidf_threshold=tfidf_threshold,
        sbert_threshold=sbert_threshold,
    )
    matcher.fit(all_courses)

    matches = matcher.recommend(
        gaps=gaps,
        top_n_per_gap=top_n_per_gap,
        top_n_total=top_n_total,
    )

    if not matches:
        print("[WARN] Подходящих курсов не найдено.")
        return pd.DataFrame()

    df = matcher.results_to_dataframe(matches)

    # ── 5. Сохранение результатов ──
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".xlsx":
            df.to_excel(output_path, index=False)
        else:
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"\n[OK] Результаты сохранены: {output_path}")

    # ── 6. Вывод результатов в консоль ──
    print(f"\n{'='*60}")
    print(f"  РЕКОМЕНДОВАННЫЕ КУРСЫ ({len(df)} шт.)")
    print(f"{'='*60}")
    for i, row in df.iterrows():
        free_label = "🆓" if row["is_free"] else f"💰 {row['price_rub']} руб."
        print(f"\n  {i+1}. {row['title']} [{row['source'].upper()}]")
        print(f"     Компетенция: {row['competency_name']}")
        print(f"     Разрыв: {row['current_level']}→{row['target_level']} | Покрывает уровень: {row['covered_level']}")
        print(f"     Оценка: {row['combined_score']:.3f} | {free_label}")
        print(f"     URL: {row['url']}")

    return df


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def _parse_current_levels(s: str) -> Dict[int, int]:
    """Парсит строку вида '80160246:1,80160242:0' в словарь."""
    result = {}
    if not s:
        return result
    for pair in s.split(","):
        pair = pair.strip()
        if ":" in pair:
            k, v = pair.split(":", 1)
            try:
                result[int(k.strip())] = int(v.strip())
            except ValueError:
                pass
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Подбор курсов на основе компетентностных разрывов (14 источников: Stepik, OpenEdu, УрФУ, МГТУ, ТПУ, СибГИУ, Политех СПб, НГТУ, ЦНИИчермет, Работа России, МИСИС, ТГУ, СФУ, ЧГУ)"
    )
    parser.add_argument(
        "--role", required=True,
        help="Название роли (или подстрока для поиска)"
    )
    parser.add_argument(
        "--data-dir", default=".",
        help="Директория с файлами данных (по умолчанию: текущая)"
    )
    parser.add_argument(
        "--current-levels", default="",
        help="Текущие уровни сотрудника: 'comp_id:level,comp_id:level,...'"
    )
    parser.add_argument(
        "--top-n", type=int, default=20,
        help="Максимальное количество рекомендаций (по умолчанию: 20)"
    )
    parser.add_argument(
        "--top-n-per-gap", type=int, default=5,
        help="Максимум курсов на каждый разрыв (по умолчанию: 5)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Путь для сохранения результатов (.csv или .xlsx)"
    )
    parser.add_argument(
        "--only-free", action="store_true",
        help="Показывать только бесплатные курсы"
    )
    parser.add_argument(
        "--sources", default=None,
        help="Список источников через запятую (напр. stepik,urfu,openedu)"
    )
    parser.add_argument(
        "--tfidf-threshold", type=float, default=0.08,
        help="Порог TF-IDF предфильтрации (по умолчанию: 0.08)"
    )
    parser.add_argument(
        "--sbert-threshold", type=float, default=0.40,
        help="Порог SBERT (по умолчанию: 0.40)"
    )
    parser.add_argument(
        "--list-roles", action="store_true",
        help="Показать список доступных ролей и выйти"
    )

    args = parser.parse_args()

    # Список ролей
    if args.list_roles:
        data_dir = Path(args.data_dir)
        targets_path = data_dir / ROLE_TARGETS_FILE
        if targets_path.exists():
            df = pd.read_csv(str(targets_path), encoding="utf-8-sig")
            roles = df["role_name"].unique()
            print(f"Доступные роли ({len(roles)}):")
            for r in sorted(roles):
                print(f"  - {r}")
        else:
            print(f"[ERR] Файл не найден: {targets_path}")
        return

    current_levels = _parse_current_levels(args.current_levels)
    sources = [s.strip() for s in args.sources.split(",")] if args.sources else None

    run_pipeline(
        role_name=args.role,
        data_dir=args.data_dir,
        current_levels=current_levels,
        top_n_per_gap=args.top_n_per_gap,
        top_n_total=args.top_n,
        output_path=args.output,
        only_free=args.only_free,
        sources=sources,
        tfidf_threshold=args.tfidf_threshold,
        sbert_threshold=args.sbert_threshold,
    )


if __name__ == "__main__":
    main()

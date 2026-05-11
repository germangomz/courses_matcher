"""
Загрузчики (адаптеры) для всех источников курсов.
Каждый loader читает файл в своём формате и возвращает список Course.
"""
import re
import math
import pandas as pd
from pathlib import Path
from typing import List, Optional
from src.schemas.course import Course


# ─────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────

def _safe_str(val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val).strip()


def _safe_float(val) -> Optional[float]:
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> Optional[int]:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _hours_from_str(s: str) -> Optional[float]:
    """Извлекает количество часов из строки типа '72 часа', '510 ак.ч.' и т.п."""
    if not s:
        return None
    m = re.search(r"(\d+[\.,]?\d*)", s)
    if m:
        return float(m.group(1).replace(",", "."))
    return None


def _price_from_str(s: str) -> Optional[float]:
    """Извлекает числовое значение цены из строки."""
    if not s:
        return None
    digits = re.sub(r"[^\d.]", "", s.replace(",", ".").replace(" ", ""))
    try:
        v = float(digits)
        return v if v > 0 else None
    except ValueError:
        return None


def _read_df(path: str, **kwargs) -> pd.DataFrame:
    p = Path(path)
    if p.suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, **kwargs)
    # CSV: пробуем автоопределение разделителя
    try:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", **kwargs)
    except Exception:
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig", **kwargs)
    # Убираем BOM из названий колонок
    df.columns = [c.lstrip("\ufeff").strip('"') for c in df.columns]
    return df


# ─────────────────────────────────────────────
# Загрузчики
# ─────────────────────────────────────────────

def load_stepik(path: str) -> List[Course]:
    """Stepik — stepik_courses_cleaned_safe.csv"""
    df = _read_df(path)
    courses = []
    for _, row in df.iterrows():
        cid = _safe_str(row.get("course_id"))
        price_val = _safe_float(row.get("price"))
        is_paid = str(row.get("is_paid", "False")).lower() == "true"
        duration_sec = _safe_int(row.get("duration_seconds"))

        c = Course(
            course_id=f"stepik::{cid}",
            title=_safe_str(row.get("title")),
            description=_safe_str(row.get("description")),
            summary=_safe_str(row.get("summary")),
            source="stepik",
            url=_safe_str(row.get("url")),
            category=_safe_str(row.get("category_title")),
            duration_seconds=duration_sec,
            duration_hours=round(duration_sec / 3600, 1) if duration_sec else None,
            price_rub=price_val,
            is_free=not is_paid,
            language=_safe_str(row.get("language")) or "ru",
            students_count=_safe_int(row.get("learners_count")),
            has_certificate=str(row.get("has_certificate", "False")).lower() == "true",
            requirements=_safe_str(row.get("requirements")),
        )
        c.build_profile()
        courses.append(c)
    return courses


def load_urfu(path: str) -> List[Course]:
    """УрФУ — urfu_dpo_courses.csv"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Title"))
        if not title:
            continue
        hours_str = _safe_str(row.get("Hours"))
        prog_type = _safe_str(row.get("Program_Type"))
        c = Course(
            course_id=f"urfu::{i}",
            title=title,
            description=_safe_str(row.get("Description")),
            source="urfu",
            url=_safe_str(row.get("Url")),
            category=_safe_str(row.get("Direction")),
            duration_hours=_hours_from_str(hours_str),
            document_type=prog_type,
            level_prev=_safe_int(row.get("Level_prev")),
        )
        courses.append(c)
    return courses


def load_chermet(path: str) -> List[Course]:
    """ЦНИИчермет — chermet_courses.csv"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Title"))
        if not title:
            continue
        price = _price_from_str(_safe_str(row.get("Price")))
        c = Course(
            course_id=f"chermet::{i}",
            title=title,
            description=_safe_str(row.get("Description")),
            source="chermet",
            url=_safe_str(row.get("Url")),
            price_rub=price,
            is_free=price is None or price == 0,
            level_prev=_safe_int(row.get("Level_prev")),
        )
        courses.append(c)
    return courses


def load_bmstu(path: str) -> List[Course]:
    """МГТУ — bmstu_do_courses_full.csv"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Title"))
        if not title:
            continue
        price = _price_from_str(_safe_str(row.get("Price")))
        c = Course(
            course_id=f"bmstu::{i}",
            title=title,
            description=_safe_str(row.get("Description")),
            source="bmstu",
            url=_safe_str(row.get("Url")),
            price_rub=price,
            is_free=price is None or price == 0,
            level_prev=_safe_int(row.get("Level_prev")),
        )
        courses.append(c)
    return courses


def load_sibgiu(path: str) -> List[Course]:
    """СибГИУ — courses_sibgiu.csv"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("title"))
        if not title:
            continue
        c = Course(
            course_id=f"sibgiu::{i}",
            title=title,
            description=_safe_str(row.get("description")),
            summary=_safe_str(row.get("summary")),
            source="sibgiu",
            url=_safe_str(row.get("enroll_url")),
            category=_safe_str(row.get("category_title")),
            is_free=True,
        )
        courses.append(c)
    return courses


def load_tpu(path: str) -> List[Course]:
    """ТПУ — tpu_programs.csv"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("title"))
        if not title:
            continue
        price = _price_from_str(_safe_str(row.get("cost")))
        c = Course(
            course_id=f"tpu::{i}",
            title=title,
            description=_safe_str(row.get("description")),
            source="tpu",
            url=_safe_str(row.get("url")),
            category=_safe_str(row.get("category")),
            duration_hours=_hours_from_str(_safe_str(row.get("duration"))),
            price_rub=price,
            is_free=price is None or price == 0,
            study_format=_safe_str(row.get("format")),
            document_type=_safe_str(row.get("document")),
        )
        courses.append(c)
    return courses


def load_spbstu(path: str) -> List[Course]:
    """Политех Петра — spbstu_all_full_final.xlsx"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("title"))
        if not title:
            continue
        price = _price_from_str(_safe_str(row.get("cost")))
        c = Course(
            course_id=f"spbstu::{i}",
            title=title,
            description=_safe_str(row.get("description")),
            source="spbstu",
            url=_safe_str(row.get("url")),
            category=_safe_str(row.get("category")),
            duration_hours=_hours_from_str(_safe_str(row.get("duration"))),
            price_rub=price,
            is_free=price is None or price == 0,
            study_format=_safe_str(row.get("format")),
            document_type=_safe_str(row.get("document")),
        )
        courses.append(c)
    return courses


def load_nntu(path: str) -> List[Course]:
    """НГТУ — nntu_programs.xlsx"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Название программы"))
        if not title:
            continue
        price = _price_from_str(_safe_str(row.get("Стоимость обучения")))
        c = Course(
            course_id=f"nntu::{i}",
            title=title,
            description=_safe_str(row.get("Описание")),
            source="nntu",
            url=_safe_str(row.get("URL программы")),
            category=_safe_str(row.get("Категория")),
            duration_hours=_hours_from_str(_safe_str(row.get("Продолжительность"))),
            price_rub=price,
            is_free=price is None or price == 0,
            study_format=_safe_str(row.get("Формат обучения")),
            document_type=_safe_str(row.get("Документ об окончании")),
        )
        courses.append(c)
    return courses


def load_openedu(path: str) -> List[Course]:
    """Открытое образование — openedu_courses_full.xlsx"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Название"))
        if not title:
            continue
        # Объединяем все текстовые поля в описание
        extra_parts = [
            _safe_str(row.get("О курсе")),
            _safe_str(row.get("Результаты обучения")),
            _safe_str(row.get("Формируемые компетенции")),
            _safe_str(row.get("Программа курса")),
        ]
        full_desc = "\n".join(p for p in extra_parts if p) or _safe_str(row.get("Описание"))
        c = Course(
            course_id=f"openedu::{i}",
            title=title,
            description=full_desc,
            summary=_safe_str(row.get("Описание")),
            source="openedu",
            url=_safe_str(row.get("Ссылка на курс")),
            organization=_safe_str(row.get("Университет")),
            language=_safe_str(row.get("Язык")) or "ru",
            is_free=True,  # Открытое образование — бесплатный доступ
            has_certificate=bool(_safe_str(row.get("Сертификат"))),
            requirements=_safe_str(row.get("Требования")),
            competencies_text=_safe_str(row.get("Формируемые компетенции")),
        )
        courses.append(c)
    return courses


def load_trudvsem(path: str) -> List[Course]:
    """Работа России — trudvsem_full.xlsx"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Название"))
        if not title:
            continue
        hours = _safe_float(row.get("Количество академических часов"))
        c = Course(
            course_id=f"trudvsem::{i}",
            title=title,
            description=_safe_str(row.get("Описание")),
            source="trudvsem",
            url="https://trudvsem.ru/educational-programs",  # нет прямых ссылок
            category=_safe_str(row.get("Сфера деятельности")),
            duration_hours=hours,
            organization=_safe_str(row.get("Организация")),
            study_format=_safe_str(row.get("Форма обучения (детали)")),
            document_type=_safe_str(row.get("Получаемый документ")),
            is_free=True,  # программы субсидированы государством
        )
        courses.append(c)
    return courses


def load_misis(path: str) -> List[Course]:
    """МИСИС — programs_final_categories.xlsx"""
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("Название программы"))
        if not title:
            continue
        c = Course(
            course_id=f"misis::{i}",
            title=title,
            description=_safe_str(row.get("Описание")),
            source="misis",
            url=_safe_str(row.get("URL программы")),
            category=_safe_str(row.get("Категория")),
            duration_hours=_hours_from_str(_safe_str(row.get("Продолжительность"))),
            study_format=_safe_str(row.get("Формат обучения")),
        )
        courses.append(c)
    return courses


# ─────────────────────────────────────────────
# Реестр загрузчиков
# ─────────────────────────────────────────────

def _load_standard_dpo(path: str, source: str) -> List[Course]:
    """
    Универсальный загрузчик для источников со стандартной схемой ДПО:
    site, category, title, url, duration, format, cost, document, description.
    Используется для TSU, SFU, CHSU.
    """
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        title = _safe_str(row.get("title"))
        if not title:
            continue
        price = _price_from_str(_safe_str(row.get("cost")))
        c = Course(
            course_id=f"{source}::{i}",
            title=title,
            description=_safe_str(row.get("description")),
            source=source,
            url=_safe_str(row.get("url")),
            category=_safe_str(row.get("category")),
            duration_hours=_hours_from_str(_safe_str(row.get("duration"))),
            price_rub=price,
            is_free=price is None or price == 0,
            study_format=_safe_str(row.get("format")),
            document_type=_safe_str(row.get("document")),
            organization=_safe_str(row.get("site")),
        )
        c.build_profile()
        courses.append(c)
    return courses


def load_tsu(path: str) -> List[Course]:
    """ТГУ — tsu_skills_clean.xlsx"""
    return _load_standard_dpo(path, "tsu")


def load_sfu(path: str) -> List[Course]:
    """СФУ — sfu_programs.xlsx"""
    return _load_standard_dpo(path, "sfu")


def load_chsu(path: str) -> List[Course]:
    """ЧГУ — chsu_programs.xlsx"""
    return _load_standard_dpo(path, "chsu")


LOADERS = {
    "stepik": load_stepik,
    "urfu": load_urfu,
    "chermet": load_chermet,
    "bmstu": load_bmstu,
    "sibgiu": load_sibgiu,
    "tpu": load_tpu,
    "spbstu": load_spbstu,
    "nntu": load_nntu,
    "openedu": load_openedu,
    "trudvsem": load_trudvsem,
    "misis": load_misis,
    "tsu": load_tsu,
    "sfu": load_sfu,
    "chsu": load_chsu,
}


def load_all(file_map: dict) -> List[Course]:
    """
    Загружает все источники.

    Args:
        file_map: dict вида {"stepik": "path/to/file.csv", "urfu": "...", ...}

    Returns:
        Объединённый список Course из всех источников.
    """
    all_courses: List[Course] = []
    for source, path in file_map.items():
        loader = LOADERS.get(source)
        if loader is None:
            print(f"[WARN] Нет загрузчика для источника: {source}")
            continue
        try:
            courses = loader(path)
            for c in courses:
                c.build_profile()
            all_courses.extend(courses)
            print(f"[OK] {source}: загружено {len(courses)} курсов")
        except Exception as e:
            print(f"[ERR] {source} ({path}): {e}")
    return all_courses



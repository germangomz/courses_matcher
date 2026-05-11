"""
Веб-интерфейс для системы подбора курсов.
Запуск: streamlit run app.py --server.port 8501
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import streamlit as st

from src.loaders.course_loaders import load_all, LOADERS
from src.schemas.competency import load_competencies, load_role_targets, compute_gaps
from src.model.matcher import CourseMatcher
from main import DEFAULT_FILES, COMPETENCIES_FILE, ROLE_TARGETS_FILE

# ─────────────────────────────────────────────
# Конфигурация
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Подбор курсов | Северсталь",
    page_icon="🎓",
    layout="wide",
)

DATA_DIR = Path(".")  # корень проекта

# ─────────────────────────────────────────────
# Кэшированные загрузчики
# ─────────────────────────────────────────────

@st.cache_data(show_spinner="Загрузка матрицы компетенций...")
def get_competencies():
    path = DATA_DIR / COMPETENCIES_FILE
    return load_competencies(str(path))


@st.cache_data(show_spinner="Загрузка целевых уровней...")
def get_role_targets():
    path = DATA_DIR / ROLE_TARGETS_FILE
    return load_role_targets(str(path))


@st.cache_data(show_spinner="Загрузка курсов из всех источников...")
def get_courses(selected_sources: tuple):
    file_map = {}
    for source in selected_sources:
        filename = DEFAULT_FILES.get(source)
        if filename:
            full_path = DATA_DIR / filename
            if full_path.exists():
                file_map[source] = str(full_path)
    return load_all(file_map)


@st.cache_resource(show_spinner="Инициализация модели (TF-IDF + SBERT)...")
def get_matcher(course_ids_hash: str, tfidf_thr: float, sbert_thr: float):
    """Кэшируем модель — пересоздаём только при смене курсов или порогов."""
    return CourseMatcher(
        tfidf_threshold=tfidf_thr,
        sbert_threshold=sbert_thr,
    )


# ─────────────────────────────────────────────
# Вспомогательные функции UI
# ─────────────────────────────────────────────

SOURCE_LABELS = {
    "stepik":   "Stepik",
    "openedu":  "Открытое образование",
    "urfu":     "УрФУ",
    "chermet":  "ЦНИИчермет",
    "bmstu":    "МГТУ им. Баумана",
    "sibgiu":   "СибГИУ",
    "tpu":      "ТПУ",
    "spbstu":   "Политех СПб",
    "nntu":     "НГТУ",
    "trudvsem": "Работа России",
    "misis":    "МИСИС",
    "tsu":      "ТГУ (Томск)",
    "sfu":      "СФУ (Красноярск)",
    "chsu":     "ЧГУ (Череповец)",
}


def score_bar(score: float) -> str:
    filled = int(score * 10)
    return "█" * filled + "░" * (10 - filled)


def render_match_card(row: pd.Series, idx: int):
    free_badge = "🆓 Бесплатно" if row["is_free"] else (
        f"💰 {int(row['price_rub'])} ₽" if pd.notna(row.get("price_rub")) else "💰 Платно"
    )
    source_label = SOURCE_LABELS.get(row["source"], row["source"].upper())

    with st.container():
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{idx}. [{row['title']}]({row['url']})**")
            st.caption(
                f"📚 {source_label}  |  🏢 {row.get('organization') or '—'}  |  "
                f"📄 {row.get('document_type') or '—'}"
            )
        with col2:
            st.markdown(f"**{free_badge}**")
            if row.get("duration_hours"):
                st.caption(f"⏱ {row['duration_hours']:.0f} ч.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Компетенция", row["competency_name"][:30] + "…" if len(row["competency_name"]) > 30 else row["competency_name"])
        c2.metric("Разрыв", f"{row['current_level']} → {row['target_level']}")
        c3.metric("Покрывает уровень", row["covered_level"])
        c4.metric("Оценка", f"{row['combined_score']:.3f}  {score_bar(row['combined_score'])}")

        st.divider()


# ─────────────────────────────────────────────
# Основной интерфейс
# ─────────────────────────────────────────────

def main():
    st.title("🎓 Подбор курсов по компетентностным разрывам")
    st.markdown("_Система автоматического подбора образовательных программ из **14 источников** на основе матрицы компетенций Северстали_")

    # ── Сайдбар: настройки ──
    with st.sidebar:
        st.header("⚙️ Настройки")

        # Выбор источников
        st.subheader("Источники курсов")
        available_sources = []
        for source, filename in DEFAULT_FILES.items():
            if (DATA_DIR / filename).exists():
                available_sources.append(source)

        selected_sources = st.multiselect(
            "Выберите источники",
            options=available_sources,
            default=available_sources,
            format_func=lambda x: SOURCE_LABELS.get(x, x),
        )

        st.subheader("Параметры модели")
        tfidf_thr = st.slider("TF-IDF порог", 0.01, 0.30, 0.08, 0.01,
                              help="Минимальное TF-IDF сходство для кандидатов")
        sbert_thr = st.slider("SBERT порог", 0.20, 0.70, 0.40, 0.05,
                              help="Минимальное Sentence-BERT сходство для финального отбора")

        st.subheader("Фильтры")
        only_free = st.checkbox("Только бесплатные курсы")
        top_n_per_gap = st.number_input("Курсов на каждый разрыв", 1, 20, 5)
        top_n_total = st.number_input("Всего рекомендаций", 5, 100, 30)

    # ── Основная область ──
    if not selected_sources:
        st.warning("Выберите хотя бы один источник курсов в настройках.")
        return

    # Загрузка данных
    try:
        competencies = get_competencies()
        role_targets = get_role_targets()
    except FileNotFoundError as e:
        st.error(f"Файл не найден: {e}\n\nПроверьте, что запускаете приложение из директории с данными.")
        return

    all_roles = sorted(role_targets["role_name"].unique())

    # ── Шаг 1: выбор роли ──
    st.subheader("1️⃣ Выберите роль")
    col_search, col_select = st.columns([1, 2])
    with col_search:
        search_query = st.text_input("Поиск роли", placeholder="Введите часть названия...")
    with col_select:
        filtered_roles = [r for r in all_roles if search_query.lower() in r.lower()] if search_query else all_roles
        role_name = st.selectbox("Роль", filtered_roles, index=0 if filtered_roles else None)

    if not role_name:
        st.info("Введите поисковый запрос для выбора роли.")
        return

    # ── Шаг 2: текущие уровни ──
    st.subheader("2️⃣ Текущие уровни сотрудника (опционально)")

    # Получаем список компетенций для выбранной роли
    role_mask = role_targets["role_name"].str.contains(role_name, case=False, na=False)
    role_comps = role_targets[role_mask][["competency_id", "competency_name", "target_level"]].drop_duplicates()

    with st.expander(f"Заполнить уровни ({len(role_comps)} компетенций)", expanded=False):
        st.caption("Оставьте 0 если уровень неизвестен — будут показаны все курсы для достижения целевого уровня.")
        current_levels: dict = {}
        cols = st.columns(2)
        for i, (_, comp_row) in enumerate(role_comps.iterrows()):
            col = cols[i % 2]
            level = col.number_input(
                f"{comp_row['competency_name'][:40]} (цель: {comp_row['target_level']})",
                min_value=0, max_value=4,
                value=0,
                key=f"level_{comp_row['competency_id']}",
            )
            if level > 0:
                current_levels[int(comp_row["competency_id"])] = level

    # ── Шаг 3: запуск ──
    st.subheader("3️⃣ Запуск подбора")
    run_btn = st.button("🚀 Найти курсы", type="primary", use_container_width=True)

    if not run_btn:
        st.markdown("""
        **Как пользоваться:**
        1. Выберите роль из списка
        2. При необходимости укажите текущие уровни компетенций сотрудника
        3. Нажмите «Найти курсы»
        4. Скачайте результаты в Excel
        """)
        return

    # ── GAP-анализ ──
    with st.spinner("Вычисление разрывов компетенций..."):
        gaps = compute_gaps(role_name, current_levels, role_targets, competencies)

    if not gaps:
        st.error(f"Для роли «{role_name}» не найдено компетентностных разрывов.")
        return

    # Инфо о разрывах
    with st.expander(f"📊 Найдено разрывов: {len(gaps)}", expanded=True):
        gap_df = pd.DataFrame([{
            "Компетенция": g.competency.competency_name,
            "Группа": g.competency.group_name,
            "Текущий уровень": g.current_level,
            "Целевой уровень": g.target_level,
            "Разрыв": g.gap,
        } for g in sorted(gaps, key=lambda x: -x.gap)])
        st.dataframe(gap_df, use_container_width=True, hide_index=True)

    # ── Загрузка курсов и подбор ──
    with st.spinner(f"Загрузка курсов из {len(selected_sources)} источников..."):
        courses = get_courses(tuple(sorted(selected_sources)))

    if only_free:
        courses = [c for c in courses if c.is_free]

    st.info(f"📚 Всего доступно курсов: **{len(courses):,}**")

    # Инициализация и fit модели
    course_ids_hash = str(len(courses)) + str(sorted(selected_sources))
    matcher = get_matcher(course_ids_hash, tfidf_thr, sbert_thr)

    with st.spinner("Индексация курсов (TF-IDF + SBERT)..."):
        matcher.fit(courses)

    with st.spinner("Подбор курсов..."):
        matches = matcher.recommend(
            gaps=gaps,
            top_n_per_gap=top_n_per_gap,
            top_n_total=top_n_total,
        )

    if not matches:
        st.warning("Подходящих курсов не найдено. Попробуйте снизить пороги TF-IDF и SBERT в настройках.")
        return

    results_df = matcher.results_to_dataframe(matches)

    # ── Результаты ──
    st.subheader(f"✅ Результаты: {len(results_df)} курсов")

    # Фильтры результатов
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        filter_source = st.multiselect(
            "Фильтр по источнику",
            options=results_df["source"].unique(),
            default=results_df["source"].unique(),
            format_func=lambda x: SOURCE_LABELS.get(x, x),
        )
    with col_f2:
        filter_comp = st.multiselect(
            "Фильтр по компетенции",
            options=results_df["competency_name"].unique(),
        )
    with col_f3:
        filter_free = st.checkbox("Только бесплатные", value=False)

    filtered = results_df[results_df["source"].isin(filter_source)]
    if filter_comp:
        filtered = filtered[filtered["competency_name"].isin(filter_comp)]
    if filter_free:
        filtered = filtered[filtered["is_free"]]

    # Карточки
    for i, (_, row) in enumerate(filtered.iterrows(), 1):
        render_match_card(row, i)

    # Таблица и скачивание
    st.subheader("📋 Таблица результатов")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    xlsx_buf = _to_excel_bytes(filtered)
    st.download_button(
        "⬇️ Скачать Excel",
        data=xlsx_buf,
        file_name=f"courses_{role_name[:30].replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def _to_excel_bytes(df: pd.DataFrame) -> bytes:
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Рекомендации")
    return buf.getvalue()


if __name__ == "__main__":
    main()

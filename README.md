# 🎓 Система подбора курсов по компетентностным разрывам

Автоматический подбор образовательных программ из **14 источников** на основе
матрицы компетенций. Использует гибридную модель TF-IDF + Sentence-BERT.

## Структура проекта

```
courses_matcher/
├── main.py                          # CLI-пайплайн
├── app.py                           # Веб-интерфейс (Streamlit)
├── requirements.txt
└── src/
    ├── schemas/
    │   ├── course.py                # Унифицированная схема курса
    │   └── competency.py            # Схема компетенций + GAP-анализ
    ├── loaders/
    │   └── course_loaders.py        # Адаптеры для всех 14 источников
    └── model/
        └── matcher.py               # Гибридная модель TF-IDF + SBERT
```

## Поддерживаемые источники курсов

| Источник                    | Файл                            | Курсов  |
|-----------------------------|---------------------------------|---------|
| Stepik                      | stepik_courses_cleaned_safe.csv | ~3190   |
| Открытое образование        | openedu_courses_full.xlsx       | ~1085   |
| МИСИС                       | programs_final_categories.xlsx  | ~298    |
| СибГИУ                      | courses_sibgiu.csv              | ~250    |
| НГТУ                        | nntu_programs.xlsx              | ~185    |
| Работа России               | trudvsem_full.xlsx              | ~192    |
| Политех СПб                 | spbstu_all_full_final.xlsx      | ~154    |
| МГТУ Бауман                 | bmstu_do_courses_full.csv       | ~132    |
| УрФУ                        | urfu_dpo_courses.csv            | ~119    |
| ТПУ                         | tpu_programs.csv                | ~67     |
| ЦНИИчермет                  | chermet_courses.csv             | ~48     |
| ТГУ (Томск)                 | tsu_skills_clean.xlsx           | —       |
| СФУ (Красноярск)            | sfu_programs.xlsx               | —       |
| ЧГУ (Череповец)             | chsu_programs.xlsx              | —       |
| **Итого (без ТГУ/СФУ/ЧГУ)**|                                 | **~5720** |

> ТГУ, СФУ и ЧГУ добавлены в v2. Количество курсов зависит от актуальной выгрузки парсеров.

## Установка

```bash
pip install -r requirements.txt
```

Sentence-BERT ставится отдельно (рекомендуется, без него работает только TF-IDF):
```bash
pip install sentence-transformers torch
```

## Запуск веб-интерфейса

```bash
# Запускать из директории с файлами данных
cd /path/to/data
streamlit run /path/to/courses_matcher/app.py
```

Откроется в браузере: http://localhost:8501

## CLI — быстрый старт

```bash
# Базовый запрос
python main.py --role "Старший менеджер УК" --data-dir /path/to/data

# С текущими уровнями сотрудника и сохранением результата
python main.py \
    --role "Старший менеджер УК" \
    --data-dir /path/to/data \
    --current-levels "80160246:1,80160242:2" \
    --output results.xlsx

# Только бесплатные, только отдельные источники
python main.py \
    --role "Менеджер по технологии" \
    --data-dir /path/to/data \
    --only-free \
    --sources stepik,openedu,urfu,tsu,sfu,chsu

# Список всех доступных ролей
python main.py --role "" --data-dir /path/to/data --list-roles
```

### Все параметры CLI

| Параметр            | По умолчанию | Описание                                  |
|---------------------|-------------|-------------------------------------------|
| `--role`            | обязательно | Название роли или подстрока               |
| `--data-dir`        | `.`         | Директория с файлами данных               |
| `--current-levels`  | `""`        | Текущие уровни: `"id:level,id:level,..."` |
| `--top-n`           | `20`        | Максимум рекомендаций итого               |
| `--top-n-per-gap`   | `5`         | Максимум курсов на один разрыв            |
| `--output`          | `None`      | Путь для сохранения (.csv или .xlsx)      |
| `--only-free`       | `False`     | Только бесплатные курсы                   |
| `--sources`         | все         | Источники через запятую                   |
| `--tfidf-threshold` | `0.08`      | Порог TF-IDF предфильтрации               |
| `--sbert-threshold` | `0.40`      | Порог Sentence-BERT                       |
| `--list-roles`      | `False`     | Показать список ролей и выйти             |

## Программный интерфейс

```python
from main import run_pipeline

df = run_pipeline(
    role_name="Старший менеджер УК",
    data_dir="/path/to/data",
    current_levels={80160246: 1, 80160242: 0},
    top_n_per_gap=5,
    top_n_total=20,
    only_free=True,
    output_path="results.xlsx",
)
print(df[["title", "source", "competency_name", "combined_score"]].head())
```

## Добавление нового источника

**1.** Добавить загрузчик в `src/loaders/course_loaders.py`.

Если структура файла стандартная (колонки: `site, category, title, url, duration, format, cost, document, description`) — достаточно одной строки:

```python
def load_my_source(path: str) -> List[Course]:
    """МойУниверситет — my_source_programs.xlsx"""
    return _load_standard_dpo(path, "my_source")
```

Для нестандартной структуры — полный маппинг вручную:

```python
def load_my_source(path: str) -> List[Course]:
    df = _read_df(path)
    courses = []
    for i, row in df.iterrows():
        c = Course(
            course_id=f"my_source::{i}",
            title=_safe_str(row.get("название")),
            description=_safe_str(row.get("описание")),
            source="my_source",
            url=_safe_str(row.get("ссылка")),
        )
        c.build_profile()
        courses.append(c)
    return courses
```

**2.** Зарегистрировать в `LOADERS` (в конце того же файла):

```python
LOADERS = {
    ...,
    "my_source": load_my_source,
}
```

**3.** Добавить путь к файлу в `DEFAULT_FILES` в `main.py`:

```python
DEFAULT_FILES = {
    ...,
    "my_source": "my_source_programs.xlsx",
}
```

**4.** Добавить метку в `SOURCE_LABELS` в `app.py`:

```python
SOURCE_LABELS = {
    ...,
    "my_source": "Мой Университет",
}
```

## Как работает модель

```
Компетентностный разрыв
         │
         ▼
  [Текстовый профиль разрыва]
  = название + описания уровней, которые нужно закрыть
         │
    ┌────┴────┐
    │         │
 TF-IDF    SBERT
 фильтр   ранжирование
 ≥ 0.08    ≥ 0.40
    │         │
    └────┬────┘
         │
  Определение уровня покрытия (1–4)
  по ключевым словам + описаниям уровней
         │
  Проверка: current_level < covered ≤ target_level
         │
  combined = 0.7·sbert + 0.3·tfidf
  + буст ×1.05 за бесплатность
         │
         ▼
  Финальный список курсов
```

## История версий

| Версия | Изменения |
|--------|-----------|
| v1     | Базовая реализация: 11 источников, TF-IDF + SBERT, CLI + Streamlit, 29 тестов |
| v2     | Добавлены ТГУ, СФУ, ЧГУ (14 источников); универсальный `_load_standard_dpo`; 34 теста |

## Структура выходного файла

| Колонка            | Описание                                 |
|--------------------|------------------------------------------|
| `title`            | Название курса                           |
| `source`           | Источник (stepik, openedu, tsu, ...)     |
| `url`              | Ссылка на курс                           |
| `is_free`          | Бесплатный ли курс                       |
| `price_rub`        | Цена в рублях                            |
| `duration_hours`   | Длительность в часах                     |
| `competency_name`  | Название целевой компетенции             |
| `competency_group` | Группа компетенции                       |
| `current_level`    | Текущий уровень сотрудника               |
| `target_level`     | Целевой уровень для роли                 |
| `covered_level`    | Уровень, покрываемый курсом              |
| `gap`              | Величина разрыва (target − current)      |
| `sbert_score`      | Семантическое сходство SBERT (0–1)       |
| `tfidf_score`      | Сходство TF-IDF (0–1)                    |
| `combined_score`   | Итоговая взвешенная оценка               |
| `organization`     | Организация-провайдер                    |
| `document_type`    | Тип выдаваемого документа                |

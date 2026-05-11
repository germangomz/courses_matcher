"""
Загрузчик матрицы компетенций и логика выявления компетентностных разрывов.
"""
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class Competency:
    """Описание одной компетенции."""
    competency_id: int
    competency_name: str
    group_name: str
    level1_desc: str = ""
    level2_desc: str = ""
    level3_desc: str = ""
    level4_desc: str = ""

    def profile(self) -> str:
        """Текстовый профиль компетенции для векторизации."""
        parts = [
            self.group_name,
            self.competency_name,
            self.level1_desc,
            self.level2_desc,
            self.level3_desc,
            self.level4_desc,
        ]
        return " ".join(p for p in parts if p).lower().strip()

    def level_desc(self, level: int) -> str:
        """Описание конкретного уровня."""
        descs = {1: self.level1_desc, 2: self.level2_desc,
                 3: self.level3_desc, 4: self.level4_desc}
        return descs.get(level, "")


@dataclass
class CompetencyGap:
    """Компетентностный разрыв для конкретной роли."""
    role_name: str
    competency: Competency
    current_level: int        # текущий уровень сотрудника (0 если неизвестен)
    target_level: int         # требуемый уровень для роли
    gap: int                  # target - current

    def profile(self) -> str:
        """Профиль для поиска курсов: описание уровней, которые нужно прокачать."""
        parts = [self.competency.group_name, self.competency.competency_name]
        for lvl in range(self.current_level + 1, self.target_level + 1):
            desc = self.competency.level_desc(lvl)
            if desc:
                parts.append(desc)
        return " ".join(p for p in parts if p).lower().strip()


def load_competencies(path: str) -> Dict[int, Competency]:
    """Загружает справочник компетенций из competencies_cleaned_new.csv."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    comps = {}
    for _, row in df.iterrows():
        cid = int(row["competency_id"])
        comps[cid] = Competency(
            competency_id=cid,
            competency_name=str(row.get("competency_name", "") or ""),
            group_name=str(row.get("group_name", "") or ""),
            level1_desc=str(row.get("level1_desc", "") or ""),
            level2_desc=str(row.get("level2_desc", "") or ""),
            level3_desc=str(row.get("level3_desc", "") or ""),
            level4_desc=str(row.get("level4_desc", "") or ""),
        )
    return comps


def load_role_targets(path: str) -> pd.DataFrame:
    """Загружает целевые уровни компетенций по ролям."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_excel(path)
    return df


def compute_gaps(
    role_name: str,
    current_levels: Dict[int, int],
    role_targets: pd.DataFrame,
    competencies: Dict[int, Competency],
) -> List[CompetencyGap]:
    """
    Вычисляет разрывы компетенций для заданной роли.

    Args:
        role_name:      название роли (или подстрока для поиска)
        current_levels: словарь {competency_id: current_level}
        role_targets:   DataFrame из role_targets_new.csv
        competencies:   словарь компетенций

    Returns:
        Список CompetencyGap (только те, где gap > 0)
    """
    import re as _re
    # Экранируем спецсимволы regex в названии роли
    escaped = _re.escape(role_name)

    # Ищем роль по точному совпадению или подстроке
    mask = role_targets["role_name"].str.contains(escaped, case=False, na=False, regex=True)
    role_df = role_targets[mask]

    if role_df.empty:
        # Попробуем через role_name_clean
        if "role_name_clean" in role_targets.columns:
            mask = role_targets["role_name_clean"].str.contains(escaped, case=False, na=False, regex=True)
            role_df = role_targets[mask]

    if role_df.empty:
        print(f"[WARN] Роль не найдена: '{role_name}'")
        return []

    gaps = []
    for _, row in role_df.iterrows():
        cid = int(row["competency_id"])
        target = int(row["target_level"])
        current = current_levels.get(cid, 0)
        gap = target - current

        if gap > 0 and cid in competencies:
            gaps.append(CompetencyGap(
                role_name=role_name,
                competency=competencies[cid],
                current_level=current,
                target_level=target,
                gap=gap,
            ))

    return gaps

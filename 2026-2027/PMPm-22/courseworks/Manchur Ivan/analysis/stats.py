"""Статистика: середні ранги, тест Фрідмана, критична різниця Немені, попарний
тест Вілкоксона з поправкою Голма (Demšar, 2006)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

# Критичні значення q_α (α = 0.05) для тесту Немені, k = 2..10 (Demšar, 2006, табл. 5a)
Q_NEMENYI_005 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def block_matrix(df: pd.DataFrame, budget: float, algos: list[str], problems: list[str] | None = None) -> pd.DataFrame:
    """Блоки = (задача, екземпляр); значення — середній за сідами loss. Рядки з пропусками відкидаються."""
    d = df[np.isclose(df["budget"], budget)]
    if problems is not None:
        d = d[d["problem"].isin(problems)]
    m = d.groupby(["problem", "instance", "algo"])["loss"].mean().unstack("algo")
    return m.reindex(columns=algos).dropna()


def ranks(m: pd.DataFrame) -> pd.DataFrame:
    """Ранг у кожному блоці (1 — найкращий, тобто найменший loss; рівні — середній ранг)."""
    return m.rank(axis=1, method="average")


def friedman(m: pd.DataFrame) -> tuple[float, float]:
    if m.shape[0] < 2 or m.shape[1] < 3:
        return float("nan"), float("nan")
    st, p = stats.friedmanchisquare(*[m[c].values for c in m.columns])
    return float(st), float(p)


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    assert alpha == 0.05
    return Q_NEMENYI_005[k] * np.sqrt(k * (k + 1) / (6.0 * n))


def wilcoxon_holm(m: pd.DataFrame) -> pd.DataFrame:
    """Попарний знаково-ранговий тест Вілкоксона по блоках + поправка Голма."""
    rows = []
    for a, b in itertools.combinations(m.columns, 2):
        diff = m[a] - m[b]
        if np.allclose(diff, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(m[a], m[b], zero_method="zsplit").pvalue)
        rows.append({"a": a, "b": b, "p": p, "median_diff": float(np.median(diff)),
                     "a_better": int((diff < 0).sum()), "b_better": int((diff > 0).sum())})
    r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    k = len(r)
    adj, running = [], 0.0
    for i, p in enumerate(r["p"]):
        running = max(running, min(1.0, (k - i) * p))  # Holm step-down, монотонно
        adj.append(running)
    r["p_holm"] = adj
    return r

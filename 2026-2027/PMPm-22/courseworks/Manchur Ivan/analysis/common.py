"""Спільне для аналізу: шляхи, назви, кольори й маркери алгоритмів, завантаження даних."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

ALGOS = ["descent", "hc", "sa_lin", "sa_exp", "ta", "lahc", "gd"]
ALGO_LABEL = {"descent": "Спуск", "hc": "HC", "sa_lin": "SA-лін", "sa_exp": "SA-експ",
              "ta": "TA", "lahc": "LAHC", "gd": "GD"}
PROBLEMS = ["tsp", "ahc001", "ahc006", "ahc032", "ahc041"]
PROBLEM_LABEL = {"tsp": "TSP", "ahc001": "AHC001", "ahc006": "AHC006", "ahc032": "AHC032", "ahc041": "AHC041"}

# Категоріальна палітра (перевірена на розрізнення при дальтонізмі), фіксований порядок;
# «Спуск» — базова лінія, нейтральний сірий. Маркери й типи ліній — вторинне кодування
# для чорно-білого друку.
COLOR = {"descent": "#6b6b6b", "hc": "#257de0", "sa_lin": "#f47230", "sa_exp": "#00b894",
         "ta": "#f2a600", "lahc": "#ee7fac", "gd": "#008a17"}
MARKER = {"descent": "x", "hc": "o", "sa_lin": "s", "sa_exp": "^", "ta": "D", "lahc": "v", "gd": "P"}
LINESTYLE = {"descent": (0, (4, 3)), "hc": "-", "sa_lin": "-", "sa_exp": (0, (6, 2)), "ta": "-",
             "lahc": (0, (6, 2)), "gd": (0, (2, 1.5))}


def processed_dir(run: str) -> Path:
    return ROOT / "results/processed" / run


def output_dir(run: str) -> Path:
    """Таблиці й рисунки прогону -> results/processed/<run>/generated."""
    d = processed_dir(run) / "generated"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_runs(run: str) -> pd.DataFrame:
    df = pd.read_csv(processed_dir(run) / "runs.csv")
    df["instance"] = df["instance"].astype(str)
    return df


def load_curves(run: str) -> pd.DataFrame:
    df = pd.read_csv(processed_dir(run) / "curves.csv")
    df["instance"] = df["instance"].astype(str)
    return df


def load_meta(run: str) -> dict:
    return json.loads((processed_dir(run) / "meta.json").read_text())


def algos_present(df: pd.DataFrame) -> list[str]:
    return [a for a in ALGOS if a in set(df["algo"])]

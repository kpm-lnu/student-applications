#!/usr/bin/env python3
"""Етап 4: налаштування параметрів на tune-екземплярах (перебір по сітці).

Для кожної задачі й алгоритму: кожна конфігурація з сітки запускається на всіх
tune-екземплярах × сідах з бюджетом 1 с. Критерій вибору — середнє за екземплярами
відносне відхилення середньої (за сідами) вартості від найкращої вартості,
досягнутої на цьому екземплярі будь-яким запуском налаштування:
    gap(конфіг, екз.) = (mean_cost - best_cost) / |best_cost|.
Результат — experiments/configs/params.yaml (+ повна таблиця results/processed/tuning.csv).

  .venv/bin/python experiments/tune.py [--problems tsp ahc001 ...] [--workers 11]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runlib import ROOT, Job, default_workers, instances, load_results, machine_info, run_jobs  # noqa: E402

PROBLEMS = ["tsp", "ahc001", "ahc006", "ahc032", "ahc041"]
RAW = ROOT / "results/raw/tuning"


def fmt(x: float) -> str:
    """Компактне подання числа (2 значущі цифри для множників центру)."""
    return f"{float(f'{x:.2g}'):g}"


def configs(problem: str, cfg: dict) -> list[tuple[str, str]]:
    """[(algo, params)] для задачі."""
    c = float(cfg["center"][problem])  # PyYAML читає "2.0e4" як рядок
    g = grid_for(problem, cfg)
    res = []
    for a in ("sa_lin", "sa_exp"):
        for t0, te in itertools.product(g["sa"]["T0"], g["sa"]["T_end"]):
            if te < t0:
                res.append((a, f"T0={fmt(t0 * c)},T_end={fmt(te * c)}"))
    res += [("ta", f"tau0={fmt(v * c)}") for v in g["ta"]["tau0"]]
    res += [("gd", f"W={fmt(v * c)}") for v in g["gd"]["W"]]
    res += [("lahc", f"L={int(v)}") for v in g["lahc"]["L"]]
    res += [("hc", f"patience={int(v)}") for v in g["hc"]["patience"]]
    return res


def grid_for(problem: str, cfg: dict) -> dict:
    """Основна сітка + розширення з розділу extra (раунд 2) для задачі."""
    g = {alg: {k: list(v) for k, v in d.items()} for alg, d in cfg["grid"].items()}
    for alg, d in (cfg.get("extra") or {}).get(problem, {}).items():
        for k, v in d.items():
            g[alg][k] = sorted(set(g[alg][k]) | set(v))
    return g


def safe(s: str) -> str:
    return s.replace("=", "").replace(",", "_").replace(".", "p").replace("+", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", default=PROBLEMS)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--config", default=str(ROOT / "experiments/configs/tuning.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))

    jobs = []
    for p in a.problems:
        for (iname, ipath), (algo, params), seed in itertools.product(instances(p, "tune"), configs(p, cfg), cfg["seeds"]):
            out = RAW / p / iname / algo / f"{safe(params)}_s{seed}.json"
            jobs.append(Job(p, ipath, algo, params, float(cfg["time"]), seed, out))
    if run_jobs(jobs, a.workers, "tune"):
        print("there were errors", file=sys.stderr)
        return 1

    rows = []
    for d in load_results(RAW):
        rows.append({"problem": d["problem"], "instance": Path(d["instance"]).stem, "algo": d["algo"],
                     "params": d["params"], "seed": d["seed"], "cost": d["final_cost"]})
    df = pd.DataFrame(rows)
    best = df.groupby(["problem", "instance"])["cost"].min().rename("best")
    m = df.groupby(["problem", "instance", "algo", "params"])["cost"].mean().rename("mean_cost").reset_index()
    m = m.join(best, on=["problem", "instance"])
    m["gap"] = (m["mean_cost"] - m["best"]) / m["best"].abs()
    summary = m.groupby(["problem", "algo", "params"])["gap"].mean().rename("mean_gap").reset_index()
    out_csv = ROOT / "results/processed/tuning.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.sort_values(["problem", "algo", "mean_gap"]).to_csv(out_csv, index=False)

    params_file = ROOT / "experiments/configs/params.yaml"
    chosen = yaml.safe_load(open(params_file))["params"] if params_file.exists() else {}
    chosen = chosen or {}
    for p in sorted(summary["problem"].unique()):
        chosen.setdefault(p, {})
        for algo, grp in summary[summary["problem"] == p].groupby("algo"):
            row = grp.sort_values("mean_gap").iloc[0]
            chosen[p][algo] = row["params"]
            edge = edge_note(p, algo, row["params"], cfg)
            print(f"{p:7s} {algo:7s} {row['params']:28s} mean_gap={row['mean_gap'] * 100:.3f}%{edge}")
    doc = {
        "generated_by": "experiments/tune.py",
        "criterion": "мінімум середнього за tune-екземплярами відносного відхилення середньої за сідами вартості від найкращої",
        "tuning": {"time": cfg["time"], "seeds": cfg["seeds"], "center": cfg["center"]},
        "machine": machine_info(),
        "params": chosen,
    }
    with open(params_file, "w") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False)
    print(f"written {params_file.relative_to(ROOT)} and {out_csv.relative_to(ROOT)}")
    return 0


def edge_note(problem: str, algo: str, params: str, cfg: dict) -> str:
    """Попередження, якщо обране значення на межі сітки (тоді сітку варто розширити)."""
    c = float(cfg["center"][problem])  # PyYAML читає "2.0e4" як рядок
    g = grid_for(problem, cfg)
    kv = dict(x.split("=") for x in params.split(","))
    checks = {"sa_lin": [("T0", g["sa"]["T0"], c), ("T_end", g["sa"]["T_end"], c)],
              "sa_exp": [("T0", g["sa"]["T0"], c), ("T_end", g["sa"]["T_end"], c)],
              "ta": [("tau0", g["ta"]["tau0"], c)], "gd": [("W", g["gd"]["W"], c)],
              "lahc": [("L", g["lahc"]["L"], 1)], "hc": [("patience", g["hc"]["patience"], 1)]}.get(algo, [])
    notes = []
    for key, grid, mult in checks:
        v = float(kv[key])
        if abs(v - float(fmt(min(grid) * mult))) < 1e-12 * max(1, abs(v)) or abs(v - float(fmt(max(grid) * mult))) < 1e-12 * max(1, abs(v)):
            notes.append(key)
    return f"  [on grid edge: {', '.join(notes)}]" if notes else ""


if __name__ == "__main__":
    sys.exit(main())

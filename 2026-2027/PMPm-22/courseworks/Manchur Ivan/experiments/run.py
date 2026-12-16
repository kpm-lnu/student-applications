#!/usr/bin/env python3
"""Етап 5: сітка експериментів задача × екземпляр × алгоритм × бюджет × сід.

Параметри алгоритмів — з experiments/configs/params.yaml (результат tune.py).
Сирі результати: results/raw/<name>/<problem>/<instance>/<algo>/b<budget>_s<seed>.json;
повторний запуск продовжує з місця зупинки (готові файли пропускаються).
Агрегати (комітимо): results/processed/<name>/
  runs.csv    — рядок на запуск + метрика loss (%; менше — краще):
                TSP: відхилення від оптимуму; AHC: 100·(1 − score / найкращий score
                на цьому екземплярі серед усіх запусків цього прогону).
  curves.csv  — криві збіжності (бюджет curve_budget): середній за сідами loss
                найкращого розв'язку в точках лог-сітки часу.
  meta.json   — машина, компілятор, конфіг, параметри.

  .venv/bin/python experiments/run.py [--config experiments/configs/final.yaml] [--workers 11] [--aggregate-only]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runlib import ROOT, Job, default_workers, instances, load_results, machine_info, run_jobs, tsp_optima  # noqa: E402

CURVE_POINTS = 40


def budget_tag(b: float) -> str:
    return f"{b:g}".replace(".", "p")


def build_jobs(cfg: dict, params: dict) -> list[Job]:
    raw = ROOT / "results/raw" / cfg["name"]
    jobs = []
    for p in cfg["problems"]:
        for (iname, ipath), algo, b, seed in itertools.product(instances(p, "test"), cfg["algos"], cfg["budgets"],
                                                                range(cfg["seeds"])):
            prm = "" if algo == "descent" else params[p][algo]
            out = raw / p / iname / algo / f"b{budget_tag(b)}_s{seed}.json"
            jobs.append(Job(p, ipath, algo, prm, float(b), seed, out))
    return jobs


def aggregate(cfg: dict, params: dict, out_dir: Path) -> pd.DataFrame:
    raw = ROOT / "results/raw" / cfg["name"]
    recs = load_results(raw)
    optima = tsp_optima()
    rows, curves = [], []
    for d in recs:
        inst = Path(d["instance"]).stem
        rows.append({"problem": d["problem"], "instance": inst, "algo": d["algo"], "params": d["params"],
                     "budget": d["time_budget"], "seed": d["seed"], "init_cost": d["init_cost"],
                     "final_cost": d["final_cost"], "objective": d["objective"], "iterations": d["iterations"],
                     "accepted": d["accepted"], "restarts": d["restarts"], "elapsed": d["elapsed"],
                     "valid": d["valid"]})
        if abs(d["time_budget"] - cfg["curve_budget"]) < 1e-9:
            curves.append((d["problem"], inst, d["algo"], d["seed"], d["curve"], d["time_budget"]))
    df = pd.DataFrame(rows).sort_values(["problem", "instance", "algo", "budget", "seed"]).reset_index(drop=True)
    if not df["valid"].all():
        raise SystemExit(f"invalid solutions: {(~df['valid']).sum()}")

    # loss, %: TSP — відхилення від оптимуму; AHC — від найкращого score на екземплярі в цьому прогоні
    best_score = df[df.problem != "tsp"].groupby(["problem", "instance"])["objective"].max()
    def loss_of(problem, inst, obj):
        if problem == "tsp":
            return 100.0 * (obj - optima[inst]) / optima[inst]
        return 100.0 * (1.0 - obj / best_score[(problem, inst)])
    df["loss"] = [loss_of(p, i, o) for p, i, o in zip(df.problem, df.instance, df.objective)]
    df["ref"] = [optima[i] if p == "tsp" else best_score[(p, i)] for p, i in zip(df.problem, df.instance)]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "runs.csv", index=False)

    # криві: best cost(t) -> objective(t) -> loss(t) на спільній лог-сітці
    B = float(cfg["curve_budget"])
    grid = np.logspace(-3, np.log10(B), CURVE_POINTS)
    acc = {}
    for problem, inst, algo, seed, curve, _ in curves:
        t = np.array([c[0] for c in curve])
        best = np.array([c[1] for c in curve])
        idx = np.searchsorted(t, grid, side="right") - 1  # остання точка з t <= grid
        vals = np.where(idx >= 0, best[np.clip(idx, 0, None)], np.nan)
        ref = optima[inst] if problem == "tsp" else best_score[(problem, inst)]
        loss = np.array([cost_to_loss(problem, v, ref) for v in vals])
        acc.setdefault((problem, inst, algo), []).append(loss)
    crow = []
    for (problem, inst, algo), ls in acc.items():
        m = np.nanmean(np.vstack(ls), axis=0) if len(ls) else None
        for t, v in zip(grid, m):
            crow.append({"problem": problem, "instance": inst, "algo": algo, "t": t, "loss": v, "n": len(ls)})
    pd.DataFrame(crow).to_csv(out_dir / "curves.csv", index=False)

    meta = {"config": cfg, "params": {p: params[p] for p in cfg["problems"]}, "machine": machine_info(),
            "runs": len(df), "curve_points": CURVE_POINTS}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return df


def cost_to_loss(problem: str, cost: float, ref: float) -> float:
    """Перерахунок внутрішньої вартості (cost) у loss, %, узгоджено з objective задачі."""
    if np.isnan(cost):
        return np.nan
    if problem == "tsp":
        return 100.0 * (cost - ref) / ref
    if problem == "ahc006":       # cost = T, score = round(1e8 / (1000 + T))
        score = round(1e8 / (1000 + cost))
    elif problem == "ahc001":     # cost = -score без округлення
        score = round(-cost)
    else:                         # ahc032, ahc041: cost = -score
        score = -cost
    return 100.0 * (1.0 - score / ref)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "experiments/configs/final.yaml"))
    ap.add_argument("--params", default=str(ROOT / "experiments/configs/params.yaml"))
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    params = yaml.safe_load(open(a.params))["params"]
    jobs = build_jobs(cfg, params)
    if not a.aggregate_only:
        if run_jobs(jobs, a.workers, cfg["name"]):
            print("there were errors; rerun to retry failed jobs", file=sys.stderr)
            return 1
    df = aggregate(cfg, params, ROOT / "results/processed" / cfg["name"])
    print(f"aggregated {len(df)} runs -> results/processed/{cfg['name']}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

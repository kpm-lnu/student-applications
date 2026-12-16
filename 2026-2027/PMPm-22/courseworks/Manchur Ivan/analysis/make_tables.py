#!/usr/bin/env python3
"""Таблиці (Markdown + CSV) і ключові числа (key_numbers.json).

  .venv/bin/python analysis/make_tables.py [--run final]
Вихід: results/processed/<run>/generated/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALGO_LABEL, PROBLEM_LABEL, PROBLEMS, ROOT, algos_present, load_curves, load_meta, load_runs, output_dir  # noqa: E402
from stats import block_matrix, friedman, nemenyi_cd, ranks, wilcoxon_holm  # noqa: E402


def num(x: float, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def pval(p: float) -> str:
    if np.isnan(p):
        return "—"
    return "< 0,001" if p < 0.001 else num(p, 3)


def budget_label(b: float) -> str:
    return f"{b:g}".replace(".", ",") + " с"


def md_table(df: pd.DataFrame, caption: str, align: list[str] | None = None) -> str:
    cols = list(df.columns)
    align = align or ["l"] + ["r"] * (len(cols) - 1)
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(sep[a] for a in align) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines) + f"\n\nTable: {caption}\n"


def write(out: Path, name: str, table: pd.DataFrame, caption: str, raw: pd.DataFrame | None = None) -> None:
    (out / f"{name}.md").write_text(md_table(table, caption))
    (raw if raw is not None else table).to_csv(out / f"{name}.csv", index=False)


def bold_min(values: list[float], nd: int = 2) -> list[str]:
    """Найменше значення в рядку — жирним."""
    m = np.nanmin(values)
    return [f"**{num(v, nd)}**" if np.isclose(v, m) else num(v, nd) for v in values]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="final")
    a = ap.parse_args()
    df = load_runs(a.run)
    meta = load_meta(a.run)
    out = output_dir(a.run)
    algos = algos_present(df)
    budgets = sorted(df["budget"].unique())
    problems = [p for p in PROBLEMS if p in set(df["problem"])]
    main_budget = 1.0 if 1.0 in budgets else budgets[-1]
    key: dict = {"run": a.run, "budgets": budgets, "main_budget": main_budget, "algos": algos,
                 "n_runs": int(len(df)), "seeds": int(df["seed"].nunique())}

    # 1. Умови експерименту
    m = meta["machine"]
    cond = pd.DataFrame([
        ("Процесор", f"{m['cpu']} ({m['physical_cores']} фізичних ядер)"),
        ("Операційна система", f"{m['os']}, ядро Linux {m['kernel']}"),
        ("Компілятор і прапорці", f"{m['compiler']}; {m['flags']}"),
        ("Паралельні запуски", f"≤ {m['physical_cores'] - 1} одночасно, по одному потоку на запуск"),
        ("Бюджети часу", ", ".join(budget_label(b) for b in budgets)),
        ("Повтори", f"{key['seeds']} незалежних сідів на кожну комбінацію"),
        ("Усього запусків", f"{len(df)}"),
        ("Версія коду", f"git {m['git_commit']}" + (" (з незакоміченими змінами)" if m.get("git_dirty") else "")),
    ], columns=["Параметр", "Значення"])
    write(out, "tab_conditions", cond, "Умови обчислювального експерименту")

    # 2. Налаштовані параметри
    prm = meta["params"]
    rows = []
    for p in problems:
        for al in algos:
            if al == "descent":
                continue
            rows.append({"Задача": PROBLEM_LABEL[p], "Алгоритм": ALGO_LABEL[al],
                         "Параметри": prm[p][al].replace(",", "; ").replace("_", "\\_")})
    write(out, "tab_params", pd.DataFrame(rows), "Параметри алгоритмів, отримані налаштуванням на tune-екземплярах "
          "(для TSP T0, T_end, tau0, W — в одиницях середньої відстані до найближчого сусіда)")

    # 3. Середні ранги за бюджетами (усі задачі разом) + Фрідман + CD
    rows, raw = [], []
    key["by_budget"] = {}
    for b in budgets:
        bm = block_matrix(df, b, algos)
        rk = ranks(bm).mean()
        st, p = friedman(bm)
        cd = nemenyi_cd(len(algos), len(bm))
        rows.append([budget_label(b)] + bold_min([rk[al] for al in algos]) + [pval(p), num(cd)])
        raw.append({"budget": b, **{al: rk[al] for al in algos}, "friedman_chi2": st, "friedman_p": p, "cd": cd,
                    "n_blocks": len(bm)})
        key["by_budget"][f"{b:g}"] = {"mean_rank": {al: round(float(rk[al]), 6) for al in algos},
                                      "best": rk.idxmin(), "friedman_p": p, "cd": round(cd, 3), "n_blocks": len(bm)}
    t = pd.DataFrame(rows, columns=["Бюджет"] + [ALGO_LABEL[x] for x in algos] + ["p (Фрідман)", "CD"])
    write(out, "tab_rank_by_budget", t, f"Середні ранги алгоритмів за всіма {len(bm)} екземплярами всіх задач "
          "(1 — найкращий), p-значення тесту Фрідмана і критична різниця Немені (α = 0,05)", pd.DataFrame(raw))

    # 4. Середні ранги за задачами й бюджетами
    rows, raw = [], []
    key["by_problem"] = {}
    for p in problems:
        for b in budgets:
            bm = block_matrix(df, b, algos, [p])
            rk = ranks(bm).mean()
            _, pv = friedman(bm)
            rows.append([PROBLEM_LABEL[p], budget_label(b)] + bold_min([rk[al] for al in algos]) + [pval(pv)])
            raw.append({"problem": p, "budget": b, **{al: rk[al] for al in algos}, "friedman_p": pv})
            key["by_problem"].setdefault(p, {})[f"{b:g}"] = {"best": rk.idxmin(),
                                                             "mean_rank": {al: round(float(rk[al]), 6) for al in algos},
                                                             "friedman_p": pv}
    t = pd.DataFrame(rows, columns=["Задача", "Бюджет"] + [ALGO_LABEL[x] for x in algos] + ["p (Фрідман)"])
    write(out, "tab_rank_by_problem", t, "Середні ранги алгоритмів окремо для кожної задачі", pd.DataFrame(raw))

    # 5. Середній loss за задачами й бюджетами (усереднення за екземплярами й сідами)
    g = df.groupby(["problem", "budget", "algo"])["loss"].mean().unstack("algo")
    rows = []
    for p in problems:
        for b in budgets:
            rows.append([PROBLEM_LABEL[p], budget_label(b)] + bold_min([g.loc[(p, b), al] for al in algos], 3))
    t = pd.DataFrame(rows, columns=["Задача", "Бюджет"] + [ALGO_LABEL[x] for x in algos])
    write(out, "tab_loss_by_problem", t, "Середні втрати якості, % (TSP — відхилення від оптимуму; AHC — від "
          "найкращого score, знайденого в експерименті)", g.reset_index())

    # 6. TSP по екземплярах, основний бюджет: середнє ± ст. відхилення відхилення від оптимуму
    if "tsp" in problems:
        d = df[(df.problem == "tsp") & np.isclose(df.budget, main_budget)]
        agg = d.groupby(["instance", "algo"])["loss"].agg(["mean", "std"])
        n_of = {i: int("".join(ch for ch in i if ch.isdigit())) for i in d["instance"].unique()}
        rows = []
        for inst in sorted(n_of, key=n_of.get):
            means = [agg.loc[(inst, al), "mean"] for al in algos]
            best = np.nanmin(means)
            cells = []
            for al, mval in zip(algos, means):
                s = f"{num(mval)} ± {num(agg.loc[(inst, al), 'std'])}"
                cells.append(f"**{s}**" if np.isclose(mval, best) else s)
            rows.append([inst] + cells)
        t = pd.DataFrame(rows, columns=["Екземпляр"] + [ALGO_LABEL[x] for x in algos])
        write(out, "tab_tsp_instances", t, f"TSP: відхилення від оптимуму, % (середнє ± стандартне відхилення за "
              f"{key['seeds']} запусками), бюджет {budget_label(main_budget)}", agg.reset_index())

    # 7. Вілкоксон–Голм, основний бюджет, усі блоки
    bm = block_matrix(df, main_budget, algos)
    w = wilcoxon_holm(bm)
    rows = [[f"{ALGO_LABEL[r.a]} — {ALGO_LABEL[r.b]}", f"{r.a_better} / {r.b_better}", num(r.median_diff, 3),
             pval(r.p), pval(r.p_holm), "так" if r.p_holm < 0.05 else "ні"] for r in w.itertuples()]
    t = pd.DataFrame(rows, columns=["Пара (A — B)", "A краще / B краще", "Медіана різниці loss (A − B), п.п.", "p",
                                    "p (Голм)", "Значуще (α = 0,05)"])
    write(out, "tab_wilcoxon", t, f"Попарні порівняння (тест Вілкоксона, поправка Голма), бюджет "
          f"{budget_label(main_budget)}, {len(bm)} екземплярів", w)
    key["wilcoxon_main_significant"] = int((w["p_holm"] < 0.05).sum())
    key["wilcoxon_main_pairs"] = int(len(w))

    # 8. Перелік екземплярів TSP (з data/tsplib/instances.txt і заголовків .tsp)
    rows = []
    for line in (ROOT / "data/tsplib/instances.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, opt, role = line.split()[:3]
        if role not in ("test", "tune"):
            continue
        dim = next(int(l.split(":")[1]) for l in (ROOT / f"data/tsplib/{name}.tsp").read_text().splitlines()
                   if l.startswith("DIMENSION"))
        rows.append({"Екземпляр": name, "Кількість міст": dim, "Оптимум": opt,
                     "Призначення": "тестовий" if role == "test" else "налаштування"})
    t = pd.DataFrame(rows).sort_values(["Призначення", "Кількість міст"], ascending=[False, True])
    write(out, "tab_tsp_list", t, "Екземпляри TSPLIB, використані в роботі")
    key["tsp_test_instances"] = int((t["Призначення"] == "тестовий").sum())

    # 9. Статистика налаштування параметрів
    tcsv = ROOT / "results/processed/tuning.csv"
    if tcsv.exists():
        tun = pd.read_csv(tcsv)
        tcfg = meta["params"]  # лише для переліку задач
        n_seeds = len(yaml.safe_load(open(ROOT / "experiments/configs/params.yaml"))["tuning"]["seeds"])
        n_inst = 5
        key["tuning"] = {"configs": int(len(tun)), "runs": int(len(tun) * n_seeds * n_inst),
                         "configs_per_problem": {p: int((tun.problem == p).sum()) for p in tcfg},
                         "seeds": n_seeds, "instances_per_problem": n_inst}

    # 10. Точність дотримання бюджету
    over = (df["elapsed"] - df["budget"]) * 1000
    key["overrun_ms"] = {"max": round(float(over.max()), 3), "median": round(float(over.median()), 4),
                         "p99": round(float(over.quantile(0.99)), 3)}

    # 11. Найкраще значення loss у кожній групі для тексту
    key["mean_loss"] = {p: {f"{b:g}": {al: round(float(g.loc[(p, b), al]), 4) for al in algos} for b in budgets}
                        for p in problems}

    # 12. Застій LAHC: частка запусків (екземпляр, сід), де результат при найбільшому бюджеті
    #     збігається з результатом при основному (пошук зупинився раніше, ніж закінчився час)
    bmax = max(budgets)
    if "lahc" in algos and bmax != main_budget:
        la = df[df.algo == "lahc"].pivot_table(index=["problem", "instance", "seed"], columns="budget",
                                               values="final_cost")
        same = (la[bmax] == la[main_budget])
        key["lahc_stall"] = {"share_pct": round(100 * float(same.mean()), 1),
                             "by_problem_pct": {p: round(100 * float(same.loc[p].mean()), 1) for p in problems},
                             "from_budget": main_budget, "to_budget": bmax}
    # 13. Частка прийнятих ходів (усі задачі), щоб показати, що LAHC «завмирає»
    acc = df.assign(r=df.accepted / df.iterations).groupby(["algo", "budget"])["r"].mean()
    key["accept_ratio_pct"] = {al: {f"{b:g}": round(100 * float(acc[(al, b)]), 2) for b in budgets} for al in algos}
    # 14. Криві збіжності: якість у момент T/2 (T — бюджет кривих) порівняно з HC.
    #     Частка екземплярів, де алгоритм у середині бюджету гірший за HC, хоча в кінці кращий.
    try:
        cv = load_curves(a.run)
    except FileNotFoundError:
        cv = None
    if cv is not None and "hc" in algos:
        T = float(meta["config"].get("curve_budget", max(budgets)))
        def at(s, t):
            s = s.sort_values("t")
            return float(np.interp(np.log(t), np.log(s["t"]), s["loss"]))
        mid, end = {}, {}
        for (pp, inst, al), s in cv.groupby(["problem", "instance", "algo"]):
            mid[(pp, inst, al)] = at(s, T / 2)
            end[(pp, inst, al)] = at(s, T)
        insts = sorted({(pp, inst) for pp, inst, _ in mid})
        key["midpoint"] = {"t": T / 2, "T": T, "instances": len(insts), "worse_than_hc_pct": {}}
        for al in algos:
            if al in ("hc", "descent"):
                continue
            worse = [mid[(pp, i, al)] > mid[(pp, i, "hc")] for pp, i in insts]
            key["midpoint"]["worse_than_hc_pct"][al] = round(100 * float(np.mean(worse)), 1)
    # 15. TSP: кількість запусків (з key['seeds']), що знайшли оптимум, при основному бюджеті
    tm = df[(df.problem == "tsp") & (df.budget == main_budget)]
    if len(tm):
        cnt = tm.assign(opt=(tm.loss <= 1e-9)).groupby(["instance", "algo"])["opt"].sum()
        key["tsp_optimal_runs"] = {i: {al: int(cnt.get((i, al), 0)) for al in algos}
                                   for i in tm.instance.unique()}
    (out / "key_numbers.json").write_text(json.dumps(key, ensure_ascii=False, indent=1, default=float))
    print(f"tables -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

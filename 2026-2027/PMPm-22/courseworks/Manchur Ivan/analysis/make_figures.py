#!/usr/bin/env python3
"""Рисунки (PNG, 300 dpi, ширина 16 см).

  .venv/bin/python analysis/make_figures.py [--run final]
  fig_rank_vs_budget  — середній ранг vs бюджет (усі задачі + кожна задача)
  fig_loss_vs_budget  — середні втрати якості vs бюджет для кожної задачі
  fig_convergence     — криві збіжності (по одному екземпляру кожної задачі)
  fig_boxplot         — розподіл втрат за задачами, основний бюджет
  fig_cd_<бюджет>     — діаграми критичної різниці (Немені)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ALGO_LABEL, COLOR, LINESTYLE, MARKER, PROBLEM_LABEL, PROBLEMS, algos_present,  # noqa: E402
                    load_curves, load_runs, output_dir)
from stats import block_matrix, nemenyi_cd, ranks  # noqa: E402

CM = 1 / 2.54
WIDTH = 16 * CM
INK, INK2, GRID = "#222222", "#555555", "#dddddd"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.formatter.use_locale": False,
})
comma = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))


def log_y(ax):
    """Лог-вісь Y з десятковою комою; якщо діапазон < 1 декади — додаткові позначки 2, 3, 5."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    subs = (1.0,) if hi / lo >= 20 else (1.0, 2.0, 3.0, 5.0)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(comma)
    ax.yaxis.set_minor_formatter(NullFormatter())


def budget_label(b: float) -> str:
    return f"{b:g}".replace(".", ",")


def legend_top(fig, algos, ncol=7, y=1.0):
    handles = [plt.Line2D([], [], color=COLOR[a], marker=MARKER[a], linestyle=LINESTYLE[a], linewidth=1.6,
                          markersize=5) for a in algos]
    fig.legend(handles, [ALGO_LABEL[a] for a in algos], loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.2)


def series(ax, x, y, a):
    ax.plot(x, y, color=COLOR[a], linestyle=LINESTYLE[a], marker=MARKER[a], linewidth=1.6, markersize=4.5,
            markeredgecolor="white", markeredgewidth=0.6, label=ALGO_LABEL[a])


def fig_rank_vs_budget(df, algos, budgets, problems, out):
    groups = [("Усі задачі", None)] + [(PROBLEM_LABEL[p], [p]) for p in problems]
    ncol = 3
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 5.0 * CM * nrow), sharex=True, sharey=True)
    for ax, (title, probs) in zip(axes.flat, groups):
        rk = np.array([[ranks(block_matrix(df, b, algos, probs)).mean()[a] for b in budgets] for a in algos])
        for a, row in zip(algos, rk):
            series(ax, budgets, row, a)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: budget_label(x)))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
        ax.set_ylim(len(algos) + 0.3, 0.7)  # 1 (найкращий) угорі
        ax.set_yticks(range(1, len(algos) + 1))
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Бюджет часу, с")
    for ax in axes[:, 0]:
        ax.set_ylabel("Середній ранг")
    legend_top(fig, algos, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_rank_vs_budget.png")
    plt.close(fig)


def fig_loss_vs_budget(df, algos, budgets, problems, out):
    g = df.groupby(["problem", "budget", "algo"])["loss"].mean()
    ncol = 3
    nrow = int(np.ceil(len(problems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 5.0 * CM * nrow))
    for ax, p in zip(axes.flat, problems):
        for a in algos:
            series(ax, budgets, [g[(p, b, a)] for b in budgets], a)
        ax.set_title(PROBLEM_LABEL[p])
        ax.set_xscale("log")
        log_y(ax)
        ax.set_xticks(budgets)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: budget_label(x)))
        ax.xaxis.set_minor_formatter(NullFormatter())
    for ax in axes.flat[len(problems):]:
        ax.set_visible(False)
    for ax in axes.flat:
        if ax.get_visible():
            ax.set_xlabel("Бюджет часу, с")
    for ax in axes[:, 0]:
        ax.set_ylabel("Втрати якості, %")
    legend_top(fig, algos, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_loss_vs_budget.png")
    plt.close(fig)
    return g


def fig_convergence(curves, algos, problems, out):
    picks = []
    for p in problems:
        insts = sorted(curves[curves.problem == p]["instance"].unique(),
                       key=lambda s: (int("".join(c for c in s if c.isdigit()) or 0)))
        if insts:
            picks.append((p, insts[-1] if p == "tsp" else insts[0]))
    ncol = 3
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 5.0 * CM * nrow))
    for ax, (p, inst) in zip(axes.flat, picks):
        c = curves[(curves.problem == p) & (curves.instance == inst)]
        for a in algos:
            s = c[c.algo == a].sort_values("t")
            ax.plot(s["t"], s["loss"], color=COLOR[a], linestyle=LINESTYLE[a], linewidth=1.6)
            ax.plot(s["t"].iloc[::8], s["loss"].iloc[::8], linestyle="none", marker=MARKER[a], color=COLOR[a],
                    markersize=4, markeredgecolor="white", markeredgewidth=0.5)
        ax.set_title(f"{PROBLEM_LABEL[p]}: {inst}")
        ax.set_xscale("log")
        log_y(ax)
        ax.xaxis.set_major_formatter(comma)
        ax.set_xlabel("Час, с")
    for ax in axes.flat[len(picks):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Втрати якості, %")
    legend_top(fig, algos, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig_convergence.png")
    plt.close(fig)


def fig_boxplot(df, algos, problems, budget, out):
    ncol = 3
    nrow = int(np.ceil(len(problems) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 5.4 * CM * nrow))
    d = df[np.isclose(df.budget, budget)]
    for ax, p in zip(axes.flat, problems):
        data = [d[(d.problem == p) & (d.algo == a)]["loss"].values for a in algos]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops={"marker": ".", "markersize": 2.5, "markeredgecolor": INK2, "alpha": 0.5},
                        medianprops={"color": INK, "linewidth": 1.2}, whiskerprops={"color": INK2},
                        capprops={"color": INK2})
        for patch, a in zip(bp["boxes"], algos):
            patch.set_facecolor(COLOR[a])
            patch.set_alpha(0.55)
            patch.set_edgecolor(INK2)
        ax.set_xticks(range(1, len(algos) + 1))
        ax.set_xticklabels([ALGO_LABEL[a] for a in algos], rotation=45, ha="right")
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(bottom=0)  # втрати невід'ємні
        ax.yaxis.set_major_formatter(comma)
        ax.set_title(PROBLEM_LABEL[p])
        ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(problems):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Втрати якості, %")
    fig.tight_layout()
    fig.savefig(out / "fig_boxplot.png")
    plt.close(fig)


def fig_cd(df, algos, budget, out):
    bm = block_matrix(df, budget, algos)
    avg = ranks(bm).mean().sort_values()
    k, n = len(algos), len(bm)
    cd = nemenyi_cd(k, n)
    fig, ax = plt.subplots(figsize=(WIDTH, 4.2 * CM))
    ax.set_xlim(1 - 0.3, k + 0.3)
    ax.set_ylim(0, 1.2)
    ax.axis("off")
    ax.invert_xaxis()  # як у Demšar (2006): кращі (менший ранг) праворуч
    y_axis = 0.82
    ax.plot([1, k], [y_axis, y_axis], color=INK, linewidth=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [y_axis, y_axis + 0.04], color=INK, linewidth=1)
        ax.text(r, y_axis + 0.07, str(r), ha="center", va="bottom", fontsize=8.5)
    # CD-шкала
    ax.plot([k, k - cd], [1.08, 1.08], color=INK, linewidth=1.2)
    for x in (k, k - cd):
        ax.plot([x, x], [1.06, 1.10], color=INK, linewidth=1.2)
    ax.text(k - cd / 2, 1.11, f"CD = {cd:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=8.5)
    names = list(avg.index)
    half = (k + 1) // 2
    best = names[:half]          # праворуч
    worst = names[half:][::-1]   # ліворуч
    step = 0.62 / max(len(best), len(worst))
    for i, a in enumerate(best):
        y = y_axis - 0.14 - i * step
        ax.plot([avg[a], avg[a], 0.75], [y_axis, y, y], color=COLOR[a] if a != "descent" else INK2, linewidth=1.2)
        ax.text(0.7, y, f"{ALGO_LABEL[a]} ({avg[a]:.2f})".replace(".", ","), ha="left", va="center")
    for i, a in enumerate(worst):
        y = y_axis - 0.14 - i * step
        ax.plot([avg[a], avg[a], k + 0.25], [y_axis, y, y], color=COLOR[a] if a != "descent" else INK2, linewidth=1.2)
        ax.text(k + 0.3, y, f"({avg[a]:.2f}) {ALGO_LABEL[a]}".replace(".", ","), ha="right", va="center")
    # клікі: максимальні групи з розмахом рангів < CD
    vals = avg.values
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(s <= i and j <= e for s, e in cliques):
            cliques.append((i, j))
    for c, (i, j) in enumerate(cliques):
        y = y_axis - 0.05 - c * 0.035
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [y, y], color=INK, linewidth=2.4, solid_capstyle="round")
    fig.savefig(out / f"fig_cd_{budget_label(budget).replace(',', 'p')}.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="final")
    a = ap.parse_args()
    df = load_runs(a.run)
    curves = load_curves(a.run)
    out = output_dir(a.run)
    algos = algos_present(df)
    budgets = sorted(df["budget"].unique())
    problems = [p for p in PROBLEMS if p in set(df["problem"])]
    main_budget = 1.0 if 1.0 in budgets else budgets[-1]
    fig_rank_vs_budget(df, algos, budgets, problems, out)
    fig_loss_vs_budget(df, algos, budgets, problems, out)
    fig_convergence(curves, algos, problems, out)
    fig_boxplot(df, algos, problems, main_budget, out)
    for b in sorted({main_budget, budgets[-1]}):
        fig_cd(df, algos, b, out)
    print(f"figures -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

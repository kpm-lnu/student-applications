"""Побудувати рисунок для курсової зі збережених історій нев'язки."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CASES = (
    ("tridiagonal_n1600_gamma10000", "Тридіагональна, γ = 10000"),
    ("grid_n1600_sigma3p7", "Лапласіан, σ = 3.7"),
    ("saddle_n1600_gamma10000", "Сідлова, γ = 10000"),
)
COLORS = {"MINRES": "#BE5B20", "MINRES-J": "#16806A", "GMRES(50)": "#3666AD"}


def make_figure(source, output):
    source, output = Path(source), Path(output)
    if source.is_dir():
        source = source / "raw-results.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    records = {(row["problem_id"], row["method"]): row for row in data["results"]}
    threshold = data["settings"]["threshold"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.8), sharey=True)
    for column, (problem_id, title) in enumerate(CASES):
        axes[0, column].set_title(title, pad=13, fontsize=12, fontweight="bold")
        for method in COLORS:
            record = records[(problem_id, method)]
            history = record["history"]
            is_gmres = method == "GMRES(50)"
            unit = "cycle" if is_gmres else "iteration"
            if history is None or history["unit"] != unit:
                raise ValueError(f"Немає відповідної історії для {problem_id}, {method}")
            ax = axes[1 if is_gmres else 0, column]
            ax.plot(history["x"], history["y"], color=COLORS[method],
                    linewidth=1.7, linestyle="--" if method == "MINRES-J" else "-")
            ax.scatter(history["x"][-1], history["y"][-1], color=COLORS[method], s=20, zorder=4)
        axes[0, column].set_xlim(0, data["settings"]["maxiter"])
        axes[0, column].set_xticks([0, 1000, 2000, 3000, 4000])
        axes[0, column].set_xlabel("Ітерації MINRES / MINRES-J")
        axes[1, column].set_xlim(0, data["settings"]["cycles"])
        axes[1, column].set_xticks([0, 20, 40, 60, 80])
        axes[1, column].set_xlabel("Завершені цикли GMRES(50)")
        for ax in axes[:, column]:
            ax.set_yscale("log")
            ax.set_ylim(1e-12, 1.5)
            ax.set_yticks([1, 1e-4, 1e-8, 1e-12])
            ax.grid(axis="both", color="#D7DFE6", linewidth=0.6, alpha=0.7)
            ax.axhline(threshold, color="#545E69", linestyle=":", linewidth=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Відносна нев’язка ρ")
    quick = records[(CASES[0][0], "MINRES-J")]["history"]
    axes[0, 0].annotate(f"{quick['x'][-1]} кроків", xy=(quick["x"][-1], quick["y"][-1]),
                        xytext=(650, 2e-10), color=COLORS["MINRES-J"], fontsize=10,
                        arrowprops={"arrowstyle": "->", "color": COLORS["MINRES-J"], "lw": 0.8})
    handles = [Line2D([0], [0], color=color, lw=2,
                      linestyle="--" if name == "MINRES-J" else "-", label=name)
               for name, color in COLORS.items()]
    handles.append(Line2D([0], [0], color="#545E69", lw=1.5, linestyle=":",
                          label="Поріг ρ = 10⁻⁸"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.05),
               ncol=4, frameon=False)
    fig.suptitle("Зміна фактичної нев’язки для задач порядку n = 1600", fontsize=16, y=0.98)
    fig.text(0.5, 0.02, "Один цикл GMRES містить до 50 внутрішніх кроків. Нев’язку обчислено для початкової системи.",
             ha="center", fontsize=10, color="#545E69")
    fig.subplots_adjust(top=0.88, bottom=0.19, left=0.08, right=0.985, hspace=0.40, wspace=0.14)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="example_results")
    parser.add_argument("--output", default="example_results/convergence/convergence_n1600.png")
    args = parser.parse_args()
    print(make_figure(args.source, args.output).resolve())

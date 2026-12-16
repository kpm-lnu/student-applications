"""Окремо перевірити, як довжина перезапуску впливає на GMRES.

Беремо три вже збережені задачі порядку 400. Для кожного restart
дозволяємо до 4000 внутрішніх кроків. Час тут не вимірюється.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sparse
from scipy.sparse.linalg import gmres

from solvers import relative_error, relative_residual
from verify import verify_results


PROBLEM_IDS = (
    "tridiagonal_n400_gamma10000",
    "grid_n400_sigma3p7",
    "saddle_n400_gamma10000",
)
RESTARTS = (50, 100, 200, 400)


def save_failed_runs(data, output):
    """Зіставити кінець і середину кожного невдалого запуску основної серії."""
    problems = {item["id"]: item for item in data["problems"]}
    rows = []
    for record in data["results"]:
        if record["method"] != "GMRES(50)" or record["success"]:
            continue
        item = problems[record["problem_id"]]
        history = record.get("history")
        values = history["y"] if history is not None else []
        middle = (len(values) - 1) // 2 if values else None
        row = {"problem_id": item["id"], "family": item["family"], "n": item["n"],
               "parameter_name": item["parameter_name"], "parameter": item["parameter"],
               "iterations": record["iterations"], "info": record["info"],
               "rho": record["rho"], "error": record["error"],
               "cycles": len(values) - 1 if values else None,
               "middle_cycle": middle, "rho_middle": values[middle] if values else None,
               "decrease_after_middle": values[middle] / values[-1] if values and values[-1] > 0 else None}
        rows.append(row)
    if rows:
        with (Path(output) / "gmres-failures.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def run_diagnostics(source, output, restarts=RESTARTS, budget=4000):
    """Змінити лише restart; використати ті самі A, b, x0 та допуски."""
    source, output = Path(source), Path(output)
    if source.is_dir():
        source = source / "raw-results.json"
    checked, issues = verify_results(source)
    if issues:
        raise ValueError("Спочатку виправте збережені результати: " + "; ".join(issues))
    data = json.loads(source.read_text(encoding="utf-8"))
    problems = {item["id"]: item for item in data["problems"]}
    missing = [name for name in PROBLEM_IDS if name not in problems]
    if missing:
        raise ValueError("У серії немає потрібних задач: " + ", ".join(missing))
    if budget < 1 or not restarts or len(set(restarts)) != len(restarts):
        raise ValueError("Потрібні додатний ліміт кроків і різні значення restart.")
    for restart in restarts:
        if restart < 1 or restart > 400 or budget % restart:
            raise ValueError("restart має бути від 1 до 400 і ділити ліміт кроків без остачі.")
    rtol = float(data["settings"]["rtol"])
    threshold = float(data["settings"]["threshold"])
    solutions = output / "solutions"
    solutions.mkdir(parents=True, exist_ok=True)
    rows = []

    for problem_id in PROBLEM_IDS:
        item = problems[problem_id]
        A = sparse.load_npz(source.parent / item["matrix_file"]).tocsr()
        with np.load(source.parent / item["data_file"], allow_pickle=False) as arrays:
            b = arrays["b"]
            exact = arrays["x_exact"]
        for restart in restarts:
            iterations = 0

            def count_iteration(_):
                nonlocal iterations
                iterations += 1

            max_cycles = budget // restart
            x, info = gmres(
                A, b, x0=np.zeros(len(b)), rtol=rtol, atol=0.0,
                restart=restart, maxiter=max_cycles,
                callback=count_iteration, callback_type="pr_norm",
            )
            # callback рахує внутрішні кроки. Остаточну нев'язку
            # обчислюємо заново з отриманого вектора, а не з callback.
            rho = relative_residual(A, b, x)
            error = relative_error(x, exact)
            if iterations > budget or not np.all(np.isfinite(x)) or not np.isfinite(rho):
                raise RuntimeError("Некоректний результат контрольного запуску.")
            solution_file = f"solutions/{problem_id}_gmres{restart}.npy"
            np.save(output / solution_file, x, allow_pickle=False)
            row = {
                "problem_id": problem_id, "family": item["family"], "n": item["n"],
                "parameter_name": item["parameter_name"], "parameter": item["parameter"],
                "method": f"GMRES({restart})", "restart": restart,
                "max_cycles": max_cycles, "inner_step_budget": budget,
                "rtol": rtol, "threshold": threshold, "iterations": iterations,
                "info": int(info), "rho": rho, "error": error,
                "success": bool(rho <= threshold), "solution_file": solution_file,
            }
            rows.append(row)
            status = "поріг виконано" if row["success"] else "поріг не виконано"
            print(f"{problem_id}: {row['method']}, k={iterations}, rho={rho:.6e}; {status}", flush=True)

    report = {
        "description": "Додатковий контроль довжини перезапуску GMRES на трьох задачах n=400.",
        "source_manifest": os.path.relpath(source.resolve(), output.resolve()),
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_verified_solution_vectors": checked,
        "settings": {
            "restarts": list(restarts), "inner_step_budget": budget,
            "rtol": rtol, "atol": 0.0, "threshold": threshold,
            "x0": "zero", "preconditioner": None,
            "repeats_per_setting": 1, "timing_measured": False,
        },
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
            "thread_environment": {key: os.environ.get(key) for key in
                                   ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "results": rows,
    }
    (output / "gmres-restart.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "gmres-restart.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_failed_runs(data, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="example_results",
                        help="Папка основної серії або її raw-results.json")
    parser.add_argument("--output", default="example_results/convergence",
                        help="Окрема папка контрольних результатів")
    parser.add_argument("--restarts", nargs="+", type=int, default=RESTARTS)
    parser.add_argument("--budget", type=int, default=4000)
    args = parser.parse_args()
    try:
        run_diagnostics(args.source, args.output, args.restarts, args.budget)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Помилка: {error}\n")
    print(f"Результати збережено в {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

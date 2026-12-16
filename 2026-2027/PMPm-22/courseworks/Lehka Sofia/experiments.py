"""Повторні запуски методів і збереження результатів для перевірки."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sparse

from matrices import build_all_problems
from solvers import METHODS, SETTINGS, CalculationCancelled, history, solve


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise CalculationCancelled("Обчислення зупинено.")


def _unavailable(method, error):
    return dict(method=method, x=None, iterations=None, info=None, success=False,
                rho=None, error=None, prepare_ms=None, solve_ms=None, total_ms=None,
                fill_ratio=None, message=str(error), status="unavailable")


def _metrics(result):
    return {key: value for key, value in result.items()
            if key not in ("x", "history", "problem")}


def run_experiment(problems, methods=None, repeats=3, settings=None,
                   on_result=None, on_progress=None, cancelled=None,
                   collect_history=True):
    """Медіанні часи; вектор, нев'язка й похибка — з останнього повтору.

    Історія нев'язки обчислюється окремо після вимірювання часу.
    Невдала збіжність і недоступний метод залишаються у результатах.
    """
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("Кількість повторів має бути додатним цілим числом.")
    problems = list(problems)
    methods = list(METHODS if methods is None else methods)
    if not problems or not methods:
        raise ValueError("Виберіть хоча б одну задачу й один метод.")
    if len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError("Перелік методів містить невідоме або повторне значення.")
    config = dict(SETTINGS, **(settings or {}))
    records = []
    done, total = 0, len(problems) * len(methods) * repeats
    for problem in problems:
        for method in methods:
            runs = []
            for repeat in range(repeats):
                _check_cancelled(cancelled)
                try:
                    last = solve(problem, method, settings=config, cancelled=cancelled)
                    last["status"] = "success" if last["success"] else "not_converged"
                except CalculationCancelled:
                    raise
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    last = _unavailable(method, exc)
                runs.append(_metrics(last))
                done += 1
                if on_progress is not None:
                    label = f"{problem['id']} · {method} · повтор {repeat + 1}/{repeats}"
                    on_progress(done, total, label)
            record = dict(last)
            record.update(problem=problem, repeats=repeats, runs=runs,
                          successful_repeats=sum(bool(r["success"]) for r in runs),
                          settings=dict(config), history=None)
            for key in ("prepare_ms", "solve_ms", "total_ms", "iterations"):
                record[key] = _median([r[key] for r in runs])
            if collect_history and method != "LU" and record["x"] is not None:
                _check_cancelled(cancelled)
                try:
                    record["history"] = history(problem, method, settings=config,
                                                 cancelled=cancelled)
                except CalculationCancelled:
                    raise
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    record["history_warning"] = str(exc)
            records.append(record)
            if on_result is not None:
                on_result(record)
    return records


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _slug(text):
    return re.sub(r"[^\w-]+", "_", str(text), flags=re.UNICODE).strip("_") or "item"


def save_results(records, directory, settings=None):
    """Зберегти A, b, x*, x, CSV і JSON. Повертає шлях raw-results.json."""
    records = list(records)
    if not records:
        raise ValueError("Немає результатів для збереження.")
    directory = Path(directory)
    problems_dir, solutions_dir = directory / "problems", directory / "solutions"
    problems_dir.mkdir(parents=True, exist_ok=True)
    solutions_dir.mkdir(parents=True, exist_ok=True)
    config = dict(SETTINGS, **(settings or records[0].get("settings", {})))
    problems, result_rows, pairs = {}, [], []
    file_ids = set()
    for record in records:
        problem = record["problem"]
        identity = str(problem["id"])
        pair = [identity, record["method"]]
        if pair in pairs:
            raise ValueError(f"Повторний запис: {identity}, {record['method']}.")
        pairs.append(pair)
        if record.get("settings", config) != config:
            raise ValueError("Результати з різними параметрами слід зберігати окремо.")
        if identity not in problems:
            file_id = _slug(identity)
            if file_id in file_ids:
                raise ValueError("Ідентифікатори задач утворюють однакові назви файлів.")
            file_ids.add(file_id)
            matrix_file = Path("problems") / f"{file_id}_A.npz"
            data_file = Path("problems") / f"{file_id}_data.npz"
            A = sparse.csr_matrix(problem["A"])
            sparse.save_npz(directory / matrix_file, A)
            arrays = {"b": np.asarray(problem["b"], dtype=float)}
            if problem.get("x_exact") is not None:
                arrays["x_exact"] = np.asarray(problem["x_exact"], dtype=float)
            np.savez_compressed(directory / data_file, **arrays)
            problems[identity] = dict(id=identity, family=problem["family"],
                                     n=int(problem["n"]), nnz=int(A.nnz),
                                     parameter_name=problem.get("parameter_name"),
                                     parameter=problem.get("parameter"),
                                     matrix_file=matrix_file.as_posix(),
                                     data_file=data_file.as_posix(),
                                     has_exact="x_exact" in arrays)
        row = {k: v for k, v in record.items()
               if k not in ("problem", "x", "settings")}
        row["problem_id"] = identity
        row["solution_file"] = None
        if record["x"] is not None:
            solution_file = Path("solutions") / f"{_slug(identity)}_{_slug(record['method'])}.npy"
            np.save(directory / solution_file, np.asarray(record["x"], dtype=float),
                    allow_pickle=False)
            row["solution_file"] = solution_file.as_posix()
        result_rows.append(_plain(row))
    environment = dict(python=sys.version.split()[0], numpy=np.__version__,
                       scipy=scipy.__version__, platform=platform.platform(),
                       processor=platform.processor(), machine=platform.machine(),
                       thread_settings={key: os.environ.get(key) for key in
                                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "MKL_NUM_THREADS")})
    payload = dict(format_version=1, matrix_definition_version="slar_lab-v1",
                   created_utc=datetime.now(timezone.utc).isoformat(),
                   environment=environment, settings=config,
                   result_count=len(result_rows), problem_count=len(problems),
                   manifest=pairs, problems=list(problems.values()), results=result_rows)
    # JSON перевіряється до запису, щоб NaN не перетворився на приховану помилку.
    json_text = json.dumps(_plain(payload), ensure_ascii=False, indent=2, allow_nan=False)
    fields = ("problem_id", "family", "n", "parameter_name", "parameter", "nnz",
              "method", "status", "success", "successful_repeats", "repeats",
              "iterations", "rho", "error", "prepare_ms", "solve_ms", "total_ms",
              "fill_ratio", "info", "message", "solution_file")
    with (directory / "raw-results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in result_rows:
            p = problems[row["problem_id"]]
            writer.writerow({key: row.get(key, p.get(key)) for key in fields})
    result_path = directory / "raw-results.json"
    temporary = directory / "raw-results.pending.json"
    temporary.write_text(json_text + "\n", encoding="utf-8")
    temporary.replace(result_path)
    return result_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Порівняти методи на системах курсової.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="лише 9 задач порядку 100")
    parser.add_argument("--no-history", action="store_true", help="не обчислювати історії")
    adjustable = ("rtol", "threshold", "maxiter", "cycles")
    for key in adjustable:
        parser.add_argument(f"--{key}", type=type(SETTINGS[key]), default=SETTINGS[key])
    args = parser.parse_args(argv)
    settings = dict(SETTINGS, **{key: getattr(args, key) for key in adjustable})
    problems = build_all_problems()
    if args.quick:
        problems = [p for p in problems if p["n"] == 100]

    def report(record):
        rho = "—" if record["rho"] is None else f"{record['rho']:.3e}"
        print(f"{record['problem']['id']} | {record['method']}: "
              f"{record['status']}, ρ={rho}", flush=True)

    try:
        records = run_experiment(problems, repeats=args.repeats, settings=settings,
                                 on_result=report, collect_history=not args.no_history)
        result_path = save_results(records, args.output, settings=settings)
    except CalculationCancelled:
        print("Обчислення зупинено.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 2
    print(f"Успішно: {sum(r['success'] for r in records)}/{len(records)}.")
    print(f"Результати: {result_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

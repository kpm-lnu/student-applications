"""Незалежно перевірити збережені A, b і x без повторної побудови задач."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import scipy.sparse as sparse


def _file(base, name):
    if not isinstance(name, str) or not name:
        raise ValueError("не вказано файл")
    path = (base / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(base.resolve()):
        raise ValueError("файл має міститися в каталозі результатів")
    if not path.is_file():
        raise ValueError(f"відсутній файл {name}")
    return path


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(left, right):
    return (_finite_number(left) and _finite_number(right)
            and math.isclose(left, right, rel_tol=5e-7, abs_tol=1e-14))


def _vector(values, n, label):
    vector = np.asarray(values)
    if vector.ndim != 1 or vector.size != n:
        raise ValueError(f"{label}: потрібен вектор довжини {n}")
    if not np.issubdtype(vector.dtype, np.number) or np.iscomplexobj(vector):
        raise ValueError(f"{label}: потрібні дійсні числа")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{label}: є NaN або нескінченність")
    return vector.astype(float, copy=False)


def _load_problem(base, item):
    n = item.get("n")
    if not isinstance(n, int) or n < 1:
        raise ValueError("некоректний порядок матриці")
    A = sparse.load_npz(_file(base, item.get("matrix_file"))).tocsr()
    if A.shape != (n, n) or A.nnz != item.get("nnz"):
        raise ValueError("розмір або nnz збереженої матриці не збігається з JSON")
    if np.iscomplexobj(A.data) or not np.all(np.isfinite(A.data)):
        raise ValueError("матриця має містити скінченні дійсні числа")
    difference = A - A.T
    scale = max(1.0, float(np.max(np.abs(A.data), initial=0)))
    if np.max(np.abs(difference.data), initial=0) > 1e-12 * scale:
        raise ValueError("збережена матриця несиметрична")
    with np.load(_file(base, item.get("data_file")), allow_pickle=False) as arrays:
        b = _vector(arrays["b"], n, "b")
        has_exact = "x_exact" in arrays
        if has_exact != item.get("has_exact"):
            raise ValueError("ознака відомого розв'язку не відповідає файлу")
        exact = _vector(arrays["x_exact"], n, "x_exact") if has_exact else None
    if exact is not None:
        defect = float(np.linalg.norm(b - A @ exact))
        reference = max(float(np.linalg.norm(b)), float(np.linalg.norm(A @ exact)), 1.0)
        if defect > 1e-12 * reference:
            raise ValueError("контрольний розв'язок не задовольняє збережене рівняння A x*=b")
    return A, b, exact


def _check_repeats(record, threshold):
    issues = []
    runs, repeats = record.get("runs"), record.get("repeats")
    if not isinstance(repeats, int) or repeats < 1 or not isinstance(runs, list) or len(runs) != repeats:
        return ["кількість повторів не відповідає списку runs"]
    if any(not isinstance(run, dict) for run in runs):
        return ["некоректний запис повтору"]
    success_count = sum(run.get("success") is True for run in runs)
    if success_count != record.get("successful_repeats"):
        issues.append("successful_repeats не відповідає runs")
    for run in runs:
        if run.get("status") == "unavailable":
            if run.get("success") is not False or run.get("rho") is not None:
                issues.append("недоступний повтор містить ознаку успіху або нев'язку")
        else:
            rho = run.get("rho")
            if not _finite_number(rho) or rho < 0:
                issues.append("некоректна нев'язка повтору")
            elif run.get("success") is not (rho <= threshold):
                issues.append("успіх повтору не відповідає його нев'язці")
    for key in ("prepare_ms", "solve_ms", "total_ms", "iterations"):
        values = [run.get(key) for run in runs if run.get(key) is not None]
        if any(not _finite_number(value) or value < 0 for value in values):
            issues.append(f"некоректні значення {key}")
            continue
        expected = statistics.median(values) if values else None
        actual = record.get(key)
        if (expected is None and actual is not None) or (expected is not None and not _close(expected, actual)):
            issues.append(f"{key} не є медіаною повторів")
    for key in ("rho", "error"):
        actual, last = record.get(key), runs[-1].get(key)
        if (actual is None) != (last is None) or (actual is not None and not _close(actual, last)):
            issues.append(f"{key} не відповідає останньому повтору")
    if record.get("status") != runs[-1].get("status"):
        issues.append("статус не відповідає останньому повтору")
    return issues


def _invalid_constant(value):
    raise ValueError(f"недопустима числова константа JSON: {value}")


def verify_results(path):
    """Повертає (кількість перевірених векторів, список помилок).

    Частковий набір задач допустимий. Порожній або обрізаний експорт — помилка.
    Для unavailable перевіряється запис, вектор для нього не очікується.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "raw-results.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_invalid_constant)
    except (OSError, ValueError) as exc:
        return 0, [f"Не вдалося прочитати результати: {exc}"]
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        return 0, ["Невідомий або відсутній формат результатів."]
    rows, items = payload.get("results"), payload.get("problems")
    if not isinstance(rows, list) or not rows or not isinstance(items, list) or not items:
        return 0, ["Експорт порожній або не містить results/problemes."]
    if any(not isinstance(row, dict) for row in rows + items):
        return 0, ["Некоректний запис у списку результатів або задач."]
    issues, checked = [], 0
    if payload.get("result_count") != len(rows) or payload.get("problem_count") != len(items):
        issues.append("Кількість задач або результатів не відповідає метаданим.")
    pairs = [[row.get("problem_id"), row.get("method")] for row in rows]
    if payload.get("manifest") != pairs:
        issues.append("Список результатів не відповідає маніфесту.")
    if len({str(pair) for pair in pairs}) != len(pairs):
        issues.append("У результатах є повторні пари задача/метод.")
    settings = payload.get("settings", {})
    threshold = settings.get("threshold") if isinstance(settings, dict) else None
    if not _finite_number(threshold) or threshold <= 0:
        return 0, issues + ["Не вказано коректного порога нев'язки threshold."]
    problems = {}
    for item in items:
        identity = item.get("id")
        if not isinstance(identity, str) or not identity or identity in problems:
            issues.append("Некоректний або повторний ідентифікатор задачі.")
            continue
        problems[identity] = None
        try:
            problems[identity] = _load_problem(path.parent, item)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{identity}: {exc}.")
    referenced = {row.get("problem_id") for row in rows if isinstance(row.get("problem_id"), str)}
    if set(problems) != referenced:
        issues.append("Перелік задач не відповідає задачам у результатах.")
    for row in rows:
        identity, method = row.get("problem_id"), row.get("method")
        label = f"{identity}/{method}"
        if not isinstance(identity, str) or not isinstance(method, str):
            issues.append(f"{label}: некоректні ідентифікатор або метод.")
            continue
        issues.extend(f"{label}: {message}." for message in _check_repeats(row, threshold))
        status = row.get("status")
        if status == "unavailable":
            if (row.get("success") is not False or row.get("solution_file") is not None
                    or row.get("rho") is not None or row.get("error") is not None
                    or not row.get("message")):
                issues.append(f"{label}: непослідовний запис недоступного методу.")
            continue
        if status not in ("success", "not_converged"):
            issues.append(f"{label}: невідомий статус.")
            continue
        problem = problems.get(identity)
        if problem is None:
            continue
        A, b, exact = problem
        try:
            x = _vector(np.load(_file(path.parent, row.get("solution_file")), allow_pickle=False),
                        A.shape[0], "x")
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"{label}: {exc}.")
            continue
        checked += 1
        b_norm = float(np.linalg.norm(b))
        rho = float(np.linalg.norm(b - A @ x)) / (b_norm if b_norm else 1.0)
        if not _close(rho, row.get("rho")):
            issues.append(f"{label}: нев'язка {rho:.8g} не збігається з JSON ({row.get('rho')}).")
        success = math.isfinite(rho) and rho <= threshold
        if row.get("success") is not success or (status == "success") != success:
            issues.append(f"{label}: статус не відповідає перевіреній нев'язці.")
        if exact is None:
            if row.get("error") is not None:
                issues.append(f"{label}: похибку не можна обчислити без x_exact.")
        else:
            exact_norm = float(np.linalg.norm(exact))
            error = float(np.linalg.norm(x - exact)) / (exact_norm if exact_norm else 1.0)
            if not _close(error, row.get("error")):
                issues.append(f"{label}: похибка {error:.8g} не збігається з JSON ({row.get('error')}).")
    return checked, issues


def main(argv=None):
    parser = argparse.ArgumentParser(description="Перевірити збережені матриці й вектори.")
    parser.add_argument("path", nargs="?", type=Path, default=Path("results/raw-results.json"))
    checked, issues = verify_results(parser.parse_args(argv).path)
    if issues:
        print(f"Перевірено векторів: {checked}. Виявлено проблем: {len(issues)}.")
        for issue in issues[:30]:
            print(f"- {issue}")
        return 1
    print(f"Експорт узгоджений. Перевірено векторів: {checked}.")
    print("Нев'язки й похибки обчислено із збережених A, b, x; недоступні методи враховано окремо.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

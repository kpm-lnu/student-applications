"""Чотири методи SciPy та незалежна перевірка нев'язки Ax = b."""

from time import perf_counter

import numpy as np
import scipy.sparse.linalg as spla

from matrices import validate_problem


METHODS = ("MINRES", "MINRES-J", "GMRES(50)", "LU")
SETTINGS = {"rtol": 1e-12, "threshold": 1e-8, "maxiter": 4000,
            "restart": 50, "cycles": 80}


class CalculationCancelled(Exception):
    """Користувач зупинив обчислення."""


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise CalculationCancelled("Обчислення зупинено.")


def _options(settings):
    options = dict(SETTINGS)
    options.update(settings or {})
    for key in ("rtol", "threshold"):
        value = float(options[key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Параметр {key} має бути додатним скінченним числом.")
        options[key] = value
    for key in ("maxiter", "restart", "cycles"):
        value = float(options[key])
        if not np.isfinite(value) or value < 1 or not value.is_integer():
            raise ValueError(f"Параметр {key} має бути додатним цілим числом.")
        options[key] = int(value)
    if options["restart"] != 50:
        raise ValueError("У цій роботі використано GMRES(50); restart має дорівнювати 50.")
    return options


def relative_residual(A, b, x):
    """При b = 0 повернути абсолютну нев'язку замість невизначеного 0/0."""
    norm_b = float(np.linalg.norm(b))
    residual = float(np.linalg.norm(b - A @ x))
    return residual / norm_b if norm_b else residual


def relative_error(x, x_exact):
    norm_exact = float(np.linalg.norm(x_exact))
    error = float(np.linalg.norm(x - x_exact))
    return error / norm_exact if norm_exact else error


def _preconditioner(A):
    diagonal = np.abs(A.diagonal())
    if np.any(diagonal == 0):
        raise ValueError("MINRES-J потребує ненульових елементів на діагоналі A.")
    # У SciPy передаємо дію M^{-1}, а не саму матрицю M.
    return spla.LinearOperator(A.shape, matvec=lambda v: v / diagonal, dtype=float)


def _iterate(A, b, method, options, callback, preconditioner=None, history=False):
    if method in ("MINRES", "MINRES-J"):
        return spla.minres(A, b, x0=np.zeros(len(b)), rtol=options["rtol"],
                           maxiter=options["maxiter"], M=preconditioner, callback=callback)
    return spla.gmres(A, b, x0=np.zeros(len(b)), rtol=options["rtol"], atol=0.0,
                      restart=options["restart"], maxiter=options["cycles"],
                      callback=callback, callback_type="x" if history else "pr_norm")


def solve(problem, method, settings=None, cancelled=None):
    """Виконати один запуск; перевірка даних і нев'язки не входить у час методу."""
    _check_cancelled(cancelled)
    if method not in METHODS:
        raise ValueError(f"Невідомий метод: {method}")
    options = _options(settings)
    A, b, exact = validate_problem(problem["A"], problem["b"], problem.get("x_exact"))
    _check_cancelled(cancelled)
    preconditioner, factor, fill_ratio = None, None, None
    prepare_ms = 0.0
    if method in ("MINRES-J", "LU"):
        started = perf_counter()
        if method == "MINRES-J":
            preconditioner = _preconditioner(A)
        else:
            factor = spla.splu(A.tocsc())
            fill_ratio = float((factor.L.nnz + factor.U.nnz) / A.nnz)
        prepare_ms = (perf_counter() - started) * 1000
    _check_cancelled(cancelled)
    iterations = 0

    def count_iteration(_):
        nonlocal iterations
        _check_cancelled(cancelled)
        iterations += 1

    started = perf_counter()
    if method == "LU":
        x, info, iterations = factor.solve(b), 0, None
    else:
        x, info = _iterate(A, b, method, options, count_iteration, preconditioner)
    solve_ms = (perf_counter() - started) * 1000
    _check_cancelled(cancelled)
    x = np.asarray(x, dtype=float).reshape(-1)
    rho = relative_residual(A, b, x)
    error = None if exact is None else relative_error(x, exact)
    if not np.all(np.isfinite(x)) or not np.isfinite(rho):
        raise RuntimeError("Метод повернув нескінченні або невизначені значення.")
    success = bool(rho <= options["threshold"])
    message = ""
    if info != 0:
        message = f"Код завершення SciPy: {info}."
    if not success:
        message += " Поріг фактичної нев’язки не досягнуто."
    return {"method": method, "x": x, "iterations": iterations, "info": int(info),
            "success": success, "rho": rho, "error": error,
            "prepare_ms": prepare_ms, "solve_ms": solve_ms,
            "total_ms": prepare_ms + solve_ms, "fill_ratio": fill_ratio,
            "message": message.strip()}


def history(problem, method, settings=None, cancelled=None):
    """Окремий запуск для графіка фактичної нев'язки, без вимірювання часу."""
    _check_cancelled(cancelled)
    if method not in METHODS:
        raise ValueError(f"Невідомий метод: {method}")
    if method == "LU":
        return None
    options = _options(settings)
    A, b, _ = validate_problem(problem["A"], problem["b"], problem.get("x_exact"))
    preconditioner = _preconditioner(A) if method == "MINRES-J" else None
    values = [relative_residual(A, b, np.zeros(len(b)))]

    def record(x):
        _check_cancelled(cancelled)
        values.append(relative_residual(A, b, x))

    _check_cancelled(cancelled)
    _iterate(A, b, method, options, record, preconditioner, history=True)
    _check_cancelled(cancelled)
    return {"x": list(range(len(values))), "y": values,
            "unit": "cycle" if method == "GMRES(50)" else "iteration"}

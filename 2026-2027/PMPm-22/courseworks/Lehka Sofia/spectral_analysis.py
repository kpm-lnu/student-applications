"""Спектр і число обумовленості збережених систем курсової.

Це окреме дослідження повних матриць, а не частина вимірювання часу методів.
Передобумовлена матриця: A_tilde = M^(-1/2) A M^(-1/2), M = diag(|a_ii|).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg, sparse

from verify import verify_results


SPECTRAL_FIELDS = ("lambda_min", "lambda_max", "alpha", "beta", "kappa2",
                   "n_positive", "n_negative", "n_zero", "zero_tolerance",
                   "numerically_singular")
METHOD_PREFIXES = {"MINRES": "minres", "MINRES-J": "minres_j",
                   "GMRES(50)": "gmres_50", "LU": "lu"}
METHOD_FIELDS = ("iterations", "rho", "error", "status", "success", "total_ms")


def _spectrum(matrix):
    """Повний спектр симетричної матриці та його прості характеристики."""
    eigenvalues = linalg.eigvalsh(matrix, check_finite=True)
    if not np.all(np.isfinite(eigenvalues)):
        raise ValueError("Не вдалося отримати скінченні власні значення.")
    absolute = np.abs(eigenvalues)
    alpha, beta = float(absolute.min()), float(absolute.max())
    tolerance = 10 * len(eigenvalues) * np.finfo(np.float64).eps * beta
    return {
        "lambda_min": float(eigenvalues[0]),
        "lambda_max": float(eigenvalues[-1]),
        "alpha": alpha,
        "beta": beta,
        "kappa2": beta / alpha if alpha > 0 else math.inf,
        "n_positive": int(np.count_nonzero(eigenvalues > tolerance)),
        "n_negative": int(np.count_nonzero(eigenvalues < -tolerance)),
        "n_zero": int(np.count_nonzero(absolute <= tolerance)),
        "zero_tolerance": tolerance,
        "numerically_singular": bool(np.any(absolute <= tolerance)),
        "eigenvalues": eigenvalues,
    }


def analyze_matrix(A):
    """Повернути характеристики A та A_tilde; нульова діагональ не зупиняє аналіз A.

    n_zero рахує чисельно близькі до нуля значення за порогом 10*n*eps*beta.
    Це не доводить точної сингулярності. kappa2 = beta/alpha оцінюється за
    обчисленими власними значеннями; при alpha=0 повертається нескінченність.
    """
    source = A if sparse.issparse(A) else np.asarray(A)
    if source.ndim != 2 or source.shape[0] != source.shape[1] or source.shape[0] == 0:
        raise ValueError("Матриця має бути непорожньою та квадратною.")
    values = source.data if sparse.issparse(source) else source
    if np.iscomplexobj(values):
        raise ValueError("Для цього аналізу потрібна дійсна симетрична матриця.")
    try:
        matrix = source.toarray().astype(float) if sparse.issparse(source) else np.asarray(source, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Матриця має містити дійсні числа.") from exc
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Матриця містить NaN або нескінченність.")
    scale = max(1.0, float(np.max(np.abs(matrix))))
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    symmetry_tolerance = 1e-12 * scale
    if asymmetry > symmetry_tolerance:
        raise ValueError("Матриця несиметрична.")
    # Усереднюємо лише допустиму похибку округлення між двома трикутниками.
    matrix = 0.5 * matrix + 0.5 * matrix.T
    result = _spectrum(matrix)
    result.update(n=int(matrix.shape[0]), nnz=int(np.count_nonzero(matrix)),
                  symmetry_max_abs=asymmetry, symmetry_tolerance=symmetry_tolerance,
                  preconditioned=None, preconditioner_message="")
    diagonal = np.abs(np.diag(matrix))
    if np.any(diagonal == 0):
        result["preconditioner_message"] = (
            "A_tilde не побудовано: M = diag(|a_ii|) має нульовий елемент; "
            "M^(-1/2) не існує. Спектр A обчислено."
        )
        return result
    square_roots = np.sqrt(diagonal)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        transformed = matrix / (square_roots[:, None] * square_roots[None, :])
    if not np.all(np.isfinite(transformed)):
        result["preconditioner_message"] = (
            "A_tilde не побудовано: масштабування виходить за діапазон float64. "
            "Спектр A обчислено."
        )
        return result
    result["preconditioned"] = _spectrum(transformed)
    return result


def _relative_file(base, name):
    if not isinstance(name, str) or not name:
        raise ValueError("У маніфесті не вказано файл матриці.")
    path = (base / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(base.resolve()) or not path.is_file():
        raise ValueError(f"Недоступний файл матриці всередині експорту: {name}")
    return path


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def analyze_results(source, output, max_size=1600, on_progress=None):
    """Аналізувати матриці з raw-results.json та зберегти спектральний звіт.

    Джерело — каталог результатів або сам JSON. Матриці не відтворюються за
    формулами: читаються з точних файлів NPZ, збережених під час експерименту.
    """
    source, output = Path(source), Path(output)
    if source.is_dir():
        source = source / "raw-results.json"
    if not isinstance(max_size, int) or isinstance(max_size, bool) or max_size < 1:
        raise ValueError("max_size має бути додатним цілим числом.")
    checked, issues = verify_results(source)
    if issues:
        raise ValueError("Джерело не пройшло перевірку: " + "; ".join(issues[:5]))
    raw_bytes = source.read_bytes()
    payload = json.loads(raw_bytes)
    prepared = []
    for item in payload["problems"]:
        if item["n"] > max_size:
            raise ValueError(
                f"{item['id']}: n={item['n']} перевищує межу {max_size}. "
                "Повний спектр потребує щільної матриці. "
                "Для свідомого збільшення межі використайте --max-size."
            )
        A = sparse.load_npz(_relative_file(source.parent, item["matrix_file"])).tocsr()
        if A.shape != (item["n"], item["n"]) or A.nnz != item["nnz"]:
            raise ValueError(f"{item['id']}: форма або nnz матриці не відповідає маніфесту.")
        prepared.append((item, A))
    methods_by_problem = {}
    for record in payload["results"]:
        methods_by_problem.setdefault(record["problem_id"], {})[record["method"]] = record
    eigenvalue_dir = output / "eigenvalues"
    eigenvalue_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, (item, A) in enumerate(prepared, start=1):
        if on_progress is not None:
            on_progress(index, len(prepared), item["id"])
        result = analyze_matrix(A)
        slug = re.sub(r"[^\w-]+", "_", item["id"], flags=re.UNICODE).strip("_") or "matrix"
        stem = f"{index:02d}_{slug}"
        original_file = Path("eigenvalues") / f"{stem}_A.npy"
        np.save(output / original_file, result.pop("eigenvalues"), allow_pickle=False)
        result["eigenvalues_file"] = original_file.as_posix()
        transformed = result["preconditioned"]
        if transformed is not None:
            transformed_file = Path("eigenvalues") / f"{stem}_A_tilde.npy"
            np.save(output / transformed_file, transformed.pop("eigenvalues"), allow_pickle=False)
            transformed["eigenvalues_file"] = transformed_file.as_posix()
        entry = {key: item[key] for key in ("id", "family", "parameter_name", "parameter")}
        entry.update(result)
        source_methods = methods_by_problem.get(item["id"], {})
        entry["methods"] = {}
        for method in METHOD_PREFIXES:
            record = source_methods.get(method)
            entry["methods"][method] = (
                {field: record.get(field) for field in METHOD_FIELDS} if record is not None else None
            )
        summaries.append(entry)
    report = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(source.resolve()),
        "source_manifest_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_matrix_definition_version": payload.get("matrix_definition_version"),
        "source_settings": payload["settings"],
        "source_verified_solution_vectors": checked,
        "matrix_count": len(summaries),
        "diagnostic": {
            "method": "Dense full-spectrum scipy.linalg.eigvalsh; float64",
            "included_in_solver_timings": False,
            "preconditioned_matrix": "A_tilde = M^(-1/2) A M^(-1/2), M = diag(abs(diag(A)))",
            "zero_tolerance": "tau = 10*n*eps(float64)*beta; beta=0 gives tau=0",
            "zero_interpretation": "abs(lambda)<=tau is a numerical classification, not proof of exact singularity",
            "condition_number": "kappa2=beta/alpha from computed eigenvalues; null in JSON means infinite or unrepresentable",
            "symmetry": "Reject max(abs(A-A.T))>1e-12*max(1,max(abs(A))); average accepted roundoff asymmetry",
            "max_size": max_size,
        },
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(),
            "thread_settings": {key: os.environ.get(key) for key in
                                ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
        },
        "matrices": _json_safe(summaries),
    }
    fields = ["id", "family", "n", "nnz", "parameter_name", "parameter"]
    fields += list(SPECTRAL_FIELDS) + ["pre_" + key for key in SPECTRAL_FIELDS]
    fields += ["preconditioner_message"]
    fields += [prefix + "_" + field for prefix in METHOD_PREFIXES.values() for field in METHOD_FIELDS]
    with (output / "spectral-summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for entry in summaries:
            row = {field: entry.get(field) for field in fields}
            transformed = entry["preconditioned"]
            row.update({"pre_" + field: transformed.get(field) if transformed else None
                        for field in SPECTRAL_FIELDS})
            for method, prefix in METHOD_PREFIXES.items():
                method_result = entry["methods"][method]
                row.update({prefix + "_" + field: method_result.get(field) if method_result else None
                            for field in METHOD_FIELDS})
                if method_result is None:
                    row[prefix + "_status"] = "not_run"
            writer.writerow(row)
    json_path = output / "spectral-summary.json"
    pending = output / "spectral-summary.pending.json"
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(json_path)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Спектр і обумовленість збережених матриць.")
    parser.add_argument("source", type=Path, help="каталог результатів або raw-results.json")
    parser.add_argument("--output", type=Path, default=Path("spectral_results"))
    parser.add_argument("--max-size", type=int, default=1600,
                        help="найбільший дозволений порядок щільної спектральної задачі")
    args = parser.parse_args(argv)

    def progress(index, total, identity):
        print(f"[{index}/{total}] {identity}: спектри A та A_tilde", flush=True)

    try:
        report = analyze_results(args.source, args.output, args.max_size, progress)
    except (OSError, ValueError, linalg.LinAlgError) as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    print(f"Проаналізовано матриць: {report['matrix_count']}. Результати: {args.output.resolve()}")
    print("Ця щільна спектральна діагностика не входить у час розв'язування СЛАР.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

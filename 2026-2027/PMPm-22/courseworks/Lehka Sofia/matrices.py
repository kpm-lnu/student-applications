"""Побудова та читання систем Ax = b для курсової роботи."""

from hashlib import sha256
from math import isqrt
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.io import mmread


FAMILIES = ("Тридіагональна", "Лапласіан", "Сідлова")
PARAMETERS = {
    "Тридіагональна": (1, 100, 10000),
    "Лапласіан": (0.5, 2.3, 3.7),
    "Сідлова": (1, 100, 10000),
}


def _vector(values, name, n):
    values = np.asarray(values)
    if np.iscomplexobj(values):
        raise ValueError(f"Вектор {name} має бути дійсним.")
    if values.ndim > 2 or (values.ndim == 2 and min(values.shape) != 1):
        raise ValueError(f"{name} має бути вектором, одним рядком або стовпцем.")
    try:
        values = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Вектор {name} має містити дійсні числа.") from error
    if values.size != n or not np.all(np.isfinite(values)):
        raise ValueError(f"Вектор {name} має містити {n} скінченних чисел.")
    return values


def validate_problem(A, b, x_exact=None):
    """Перевірити дані й повернути матрицю CSR та одновимірні вектори."""
    source = A if sp.issparse(A) else np.asarray(A)
    if source.ndim != 2 or source.shape[0] != source.shape[1] or source.shape[0] == 0:
        raise ValueError("Матриця A має бути непорожньою та квадратною.")
    if np.iscomplexobj(source.data if sp.issparse(source) else source):
        raise ValueError("Матриця A має бути дійсною.")
    try:
        A = sp.csr_matrix(source, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Матриця A має містити дійсні числа.") from error
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    if not np.all(np.isfinite(A.data)):
        raise ValueError("Матриця A має містити лише скінченні числа.")
    difference = A - A.T
    scale = max(1.0, float(np.max(np.abs(A.data))) if A.nnz else 0.0)
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12 * scale:
        raise ValueError("Матриця A має бути симетричною.")
    b = _vector(b, "b", A.shape[0])
    if x_exact is not None:
        x_exact = _vector(x_exact, "x_exact", A.shape[0])
    return A, b, x_exact


def _scaled(A, gamma):
    # Множення з обох боків зберігає симетрію матриці.
    n = A.shape[0]
    scale = gamma ** (np.arange(n) / (2 * (n - 1)))
    S = sp.diags(scale, format="csr")
    return (S @ A @ S).tocsr()


def _tridiagonal(n):
    diagonal = np.linspace(1.0, 1.1, n)
    diagonal[1::2] *= -1
    off = np.full(n - 1, 0.15)
    return sp.diags((off, diagonal, off), (-1, 0, 1), format="csr")


def _grid(n, sigma):
    q = isqrt(n)
    if q * q != n:
        raise ValueError("Для лапласіана n має бути квадратом цілого числа.")
    # Кожен одновимірний оператор дає 2 на діагоналі; разом отримуємо 4.
    T = sp.diags((-np.ones(q - 1), 2 * np.ones(q), -np.ones(q - 1)),
                 (-1, 0, 1), format="csr")
    I = sp.eye(q, format="csr")
    L = sp.kron(I, T, format="csr") + sp.kron(T, I, format="csr")
    return L - sigma * sp.eye(n, format="csr")


def _saddle(n):
    if n % 5:
        raise ValueError("Розмір сідлової системи має ділитися на 5.")
    p = n // 5
    H = sp.diags((-np.ones(4 * p - 1), 2.1 * np.ones(4 * p),
                  -np.ones(4 * p - 1)), (-1, 0, 1), format="csr")
    # C має 3p стовпців, тому B = [I C] має рівно 4p стовпців.
    rng = np.random.default_rng(2026 + n)
    columns = rng.permutation(3 * p)
    rows = np.repeat(np.arange(p), 3)
    values = np.tile([-0.5, 0.5, -0.5], p)
    C = sp.coo_matrix((values, (rows, columns)), shape=(p, 3 * p)).tocsr()
    B = sp.hstack((sp.eye(p, format="csr"), C), format="csr")
    return sp.bmat([[H, B.T], [B, -0.1 * sp.eye(p)]], format="csr")


def build_problem(family, n, parameter):
    """Створити одну тестову систему з відомим точним розв'язком."""
    if family not in FAMILIES:
        raise ValueError(f"Невідоме сімейство: {family}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Розмір n має бути цілим числом, не меншим за 2.")
    n, parameter = int(n), float(parameter)
    if not np.isfinite(parameter):
        raise ValueError("Параметр має бути скінченним числом.")
    if family == "Лапласіан":
        A, name, prefix = _grid(n, parameter), "sigma", "grid"
    else:
        if parameter <= 0:
            raise ValueError("Параметр gamma має бути додатним.")
        base = _tridiagonal(n) if family == "Тридіагональна" else _saddle(n)
        A = _scaled(base, parameter)
        name = "gamma"
        prefix = "tridiagonal" if family == "Тридіагональна" else "saddle"
    j = np.arange(1, n + 1, dtype=float)
    x_exact = np.sin(j) + 0.25 * np.cos(np.sqrt(2) * j)
    A, b, x_exact = validate_problem(A, A @ x_exact, x_exact)
    value = str(int(parameter)) if parameter.is_integer() else repr(parameter)
    value = value.replace(".", "p").replace("-", "m").replace("+", "")
    return {"id": f"{prefix}_n{n}_{name}{value}", "family": family, "n": n,
            "parameter_name": name, "parameter": parameter,
            "A": A, "b": b, "x_exact": x_exact}


def build_all_problems():
    """Три сімейства, три розміри і три параметри: разом 27 задач."""
    return [build_problem(family, n, value)
            for family in FAMILIES for n in (100, 400, 1600)
            for value in PARAMETERS[family]]


def demo_problem(which=1):
    """Два малі приклади з тексту курсової."""
    if which == 1:
        A, b, exact = [[0, 1], [1, 0]], [1, 2], [2, 1]
    elif which == 2:
        A, b, exact = [[2, 1, 0], [1, -2, 1], [0, 1, 2]], [1, 5, 3], [1, -1, 2]
    else:
        raise ValueError("Номер прикладу має бути 1 або 2.")
    A, b, exact = validate_problem(A, b, exact)
    return {"id": f"demo_{which}", "family": f"Приклад {which}", "n": len(b),
            "parameter_name": None, "parameter": None,
            "A": A, "b": b, "x_exact": exact}


def load_problem(matrix_path, rhs_path):
    """Прочитати A з Matrix Market, b з CSV, TXT або NPY."""
    A = mmread(str(matrix_path))
    rhs_path = Path(rhs_path)
    if rhs_path.suffix.lower() == ".npy":
        b = np.load(rhs_path, allow_pickle=False)
    else:
        delimiter = "," if rhs_path.suffix.lower() == ".csv" else None
        b = np.loadtxt(rhs_path, delimiter=delimiter, encoding="utf-8-sig")
    A, b, _ = validate_problem(A, b)
    # ID залежить від чисел, тому переміщення файлів його не змінює.
    digest = sha256()
    for array in (np.array(A.shape, dtype="<i8"), A.indptr.astype("<i8"),
                  A.indices.astype("<i8"), A.data.astype("<f8"), b.astype("<f8")):
        digest.update(array.tobytes())
    return {"id": f"imported_{digest.hexdigest()[:16]}", "family": "Власна система",
            "n": len(b), "parameter_name": None, "parameter": None,
            "A": A, "b": b, "x_exact": None}

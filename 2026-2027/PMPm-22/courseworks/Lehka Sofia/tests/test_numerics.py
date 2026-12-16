"""Перевірки математики, відмов методів і незалежного експорту."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import mmwrite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matrices import FAMILIES, build_all_problems, build_problem, demo_problem, load_problem
from solvers import METHODS, CalculationCancelled, history, solve
from experiments import run_experiment, save_results
from verify import verify_results


class MatrixTests(unittest.TestCase):
    def test_all_27_shapes_symmetry_and_sparsity(self):
        problems = build_all_problems()
        self.assertEqual(len(problems), 27)
        self.assertEqual(len({p["id"] for p in problems}), 27)
        for problem in problems:
            with self.subTest(case=problem["id"]):
                A, n = problem["A"], problem["n"]
                self.assertEqual(A.shape, (n, n))
                difference = A - A.T
                self.assertLessEqual(np.max(np.abs(difference.data), initial=0), 1e-12)
                expected = {FAMILIES[0]: 3*n-2, FAMILIES[1]: 5*n-4*int(np.sqrt(n)),
                            FAMILIES[2]: 21*(n//5)-2}[problem["family"]]
                self.assertEqual(A.nnz, expected)

    def test_grid_against_analytic_eigenvalues(self):
        # Формула спектра 2D-п'ятиточкового оператора не використовує builder.
        q = 10
        angles = np.arange(1, q + 1) * np.pi / (q + 1)
        eigenvalues = 4 - 2*np.cos(angles)[:, None] - 2*np.cos(angles)[None, :]
        for sigma in (0.5, 2.3, 3.7):
            A = build_problem("Лапласіан", q*q, sigma)["A"].toarray()
            np.testing.assert_allclose(np.diag(A), 4-sigma)
            actual = np.linalg.eigvalsh(A)
            np.testing.assert_allclose(actual, np.sort(eigenvalues.ravel()-sigma), atol=2e-12)
            self.assertLess(actual[0], 0)
            self.assertGreater(actual[-1], 0)
            self.assertGreater(np.min(np.abs(actual)), 1e-8)

    def test_inertia_and_saddle_blocks(self):
        for family, positives, negatives in (("Тридіагональна", 50, 50), ("Сідлова", 80, 20)):
            A = build_problem(family, 100, 1)["A"].toarray()
            eigenvalues = np.linalg.eigvalsh(A)
            self.assertEqual(np.count_nonzero(eigenvalues > 1e-10), positives)
            self.assertEqual(np.count_nonzero(eigenvalues < -1e-10), negatives)
        B = A[80:, :80]
        np.testing.assert_array_equal(B[:, :20], np.eye(20))
        np.testing.assert_array_equal(np.count_nonzero(B[:, 20:], axis=1), np.full(20, 3))
        np.testing.assert_array_equal(A[80:, 80:], -0.1*np.eye(20))


class SolverTests(unittest.TestCase):
    def test_small_known_solutions(self):
        for which, exact in ((1, [2, 1]), (2, [1, -1, 2])):
            problem = demo_problem(which)
            for method in METHODS:
                if which == 1 and method == "MINRES-J":
                    continue
                with self.subTest(which=which, method=method):
                    result = solve(problem, method)
                    np.testing.assert_allclose(result["x"], exact, atol=1e-11)
                    self.assertTrue(result["success"])
                    self.assertLess(result["rho"], 1e-11)
                    if method == "LU":
                        self.assertIsNone(result["iterations"])

    def test_hand_computed_minres_step(self):
        residuals = history(demo_problem(1), "MINRES")
        self.assertEqual(residuals["unit"], "iteration")
        np.testing.assert_allclose(residuals["y"], [1, 0.6, 0], atol=1e-12)
        self.assertEqual(residuals["x"], [0, 1, 2])

    def test_unavailable_method_does_not_stop_experiment(self):
        records = run_experiment([demo_problem(1)], repeats=1, collect_history=False)
        self.assertEqual(len(records), 4)
        unavailable = next(r for r in records if r["method"] == "MINRES-J")
        self.assertEqual(unavailable["status"], "unavailable")
        self.assertIsNone(unavailable["x"])
        self.assertTrue(unavailable["message"])
        self.assertEqual(sum(r["success"] for r in records), 3)

    def test_cancellation_is_not_swallowed(self):
        with self.assertRaises(CalculationCancelled):
            run_experiment([demo_problem(1)], repeats=1, cancelled=lambda: True)


class ExportTests(unittest.TestCase):
    def test_export_roundtrip_and_tampered_solution(self):
        records = run_experiment([demo_problem(2)], repeats=2)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_results(records, temporary)
            checked, issues = verify_results(path)
            self.assertEqual((checked, issues), (4, []))
            payload = json.loads(path.read_text(encoding="utf-8"))
            vector_path = Path(temporary) / payload["results"][0]["solution_file"]
            vector = np.load(vector_path, allow_pickle=False)
            vector[0] += 1
            np.save(vector_path, vector, allow_pickle=False)
            self.assertTrue(verify_results(path)[1])

    def test_nonconvergence_is_preserved_and_can_be_verified(self):
        records = run_experiment([demo_problem(1)], methods=["MINRES"], repeats=1,
                                 settings={"maxiter": 1})
        self.assertEqual(records[0]["status"], "not_converged")
        self.assertAlmostEqual(records[0]["rho"], 0.6)
        self.assertIsNotNone(records[0]["history"])
        with tempfile.TemporaryDirectory() as temporary:
            path = save_results(records, temporary)
            self.assertEqual(verify_results(path), (1, []))

    def test_unavailable_record_is_valid_without_vector(self):
        records = run_experiment([demo_problem(1)], repeats=1, collect_history=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_results(records, temporary)
            self.assertEqual(verify_results(path), (3, []))

    def test_import_without_known_solution(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            mmwrite(folder / "A.mtx", demo_problem(2)["A"])
            np.savetxt(folder / "b.csv", [1, 5, 3], delimiter=",")
            problem = load_problem(folder / "A.mtx", folder / "b.csv")
            records = run_experiment([problem], methods=["LU"], repeats=1)
            self.assertIsNone(records[0]["error"])
            path = save_results(records, folder / "results")
            self.assertEqual(verify_results(path), (1, []))

    def test_empty_incomplete_and_missing_vector_exports_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path = folder / "raw-results.json"
            path.write_text("{}", encoding="utf-8")
            self.assertTrue(verify_results(path)[1])
            records = run_experiment([demo_problem(2)], methods=["MINRES", "LU"],
                                     repeats=1, collect_history=False)
            save_results(records, folder)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["results"].pop()
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(verify_results(path)[1])
            save_results(records, folder)
            payload = json.loads(path.read_text(encoding="utf-8"))
            (folder / payload["results"][0]["solution_file"]).unlink()
            self.assertTrue(verify_results(path)[1])


if __name__ == "__main__":
    unittest.main()

"""Незалежні перевірки спектрів і збереження спектральної діагностики."""

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import run_experiment, save_results
from matrices import build_problem, demo_problem
from spectral_analysis import analyze_matrix, analyze_results


class SpectrumTests(unittest.TestCase):
    def test_diagonal_matrix_and_condition_number(self):
        result = analyze_matrix(sparse.diags([-2.0, 1.0], format="csr"))
        np.testing.assert_array_equal(result["eigenvalues"], [-2, 1])
        self.assertEqual(result["lambda_min"], -2)
        self.assertEqual(result["lambda_max"], 1)
        self.assertEqual((result["alpha"], result["beta"], result["kappa2"]), (1, 2, 2))
        self.assertEqual((result["n_positive"], result["n_negative"], result["n_zero"]), (1, 1, 0))
        self.assertEqual(result["zero_tolerance"], 10 * 2 * np.finfo(float).eps * 2)
        np.testing.assert_allclose(result["preconditioned"]["eigenvalues"], [-1, 1], atol=1e-14)
        self.assertAlmostEqual(result["preconditioned"]["kappa2"], 1)

    def test_grid_spectrum_matches_analytic_formula(self):
        q, sigma = 5, 2.3
        A = build_problem("Лапласіан", q*q, sigma)["A"]
        angles = np.arange(1, q + 1) * np.pi / (q + 1)
        known = (4 - 2*np.cos(angles)[:, None] - 2*np.cos(angles)[None, :] - sigma).ravel()
        result = analyze_matrix(A)
        np.testing.assert_allclose(result["eigenvalues"], np.sort(known), atol=1e-12)
        np.testing.assert_allclose(result["preconditioned"]["eigenvalues"],
                                   np.sort(known)/(4-sigma), atol=1e-12)
        self.assertAlmostEqual(result["kappa2"], max(abs(known))/min(abs(known)), places=9)
        self.assertAlmostEqual(result["preconditioned"]["kappa2"], result["kappa2"], places=9)

    def test_diagonal_preconditioning_removes_introduced_scaling(self):
        for family in ("Тридіагональна", "Сідлова"):
            with self.subTest(family=family):
                unscaled = analyze_matrix(build_problem(family, 20, 1)["A"])
                scaled = analyze_matrix(build_problem(family, 20, 10000)["A"])
                np.testing.assert_allclose(
                    scaled["preconditioned"]["eigenvalues"],
                    unscaled["preconditioned"]["eigenvalues"], rtol=1e-11, atol=1e-12)
                self.assertGreater(scaled["kappa2"], unscaled["kappa2"])

    def test_zero_diagonal_only_disables_preconditioned_analysis(self):
        result = analyze_matrix(demo_problem(1)["A"])
        np.testing.assert_array_equal(result["eigenvalues"], [-1, 1])
        self.assertEqual(result["kappa2"], 1)
        self.assertIsNone(result["preconditioned"])
        self.assertIn("нульовий", result["preconditioner_message"])

    def test_numerical_zero_and_zero_matrix(self):
        result = analyze_matrix(np.diag([-2.0, 1e-16, 1.0]))
        self.assertEqual((result["n_negative"], result["n_zero"], result["n_positive"]), (1, 1, 1))
        self.assertEqual(result["alpha"], 1e-16)
        self.assertEqual(result["kappa2"], 2e16)
        self.assertTrue(result["numerically_singular"])
        zero = analyze_matrix(np.zeros((2, 2)))
        self.assertEqual(zero["zero_tolerance"], 0)
        self.assertEqual(zero["n_zero"], 2)
        self.assertTrue(math.isinf(zero["kappa2"]))

    def test_invalid_matrices_are_rejected(self):
        for matrix in (np.ones((2, 3)), np.array([[1, 2], [0, 1]]),
                       np.array([[1, 0], [0, np.nan]]), np.array([[1j]]), np.empty((0, 0))):
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    analyze_matrix(matrix)


class SpectralExportTests(unittest.TestCase):
    def test_saved_small_results_export_roundtrip(self):
        records = run_experiment([demo_problem(1), demo_problem(2)], repeats=1,
                                 collect_history=False)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source = save_results(records, folder / "source")
            output = folder / "spectral"
            report = analyze_results(source, output)
            self.assertEqual(report["matrix_count"], 2)
            self.assertEqual(report["source_verified_solution_vectors"], 7)
            self.assertFalse(report["diagnostic"]["included_in_solver_timings"])
            saved = json.loads((output / "spectral-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["matrix_count"], 2)
            first = saved["matrices"][0]
            np.testing.assert_array_equal(np.load(output / first["eigenvalues_file"], allow_pickle=False), [-1, 1])
            self.assertIsNone(first["preconditioned"])
            self.assertEqual(first["methods"]["MINRES-J"]["status"], "unavailable")
            self.assertEqual(first["methods"]["MINRES"]["iterations"], 2)
            second = saved["matrices"][1]
            self.assertTrue((output / second["preconditioned"]["eigenvalues_file"]).is_file())
            with (output / "spectral-summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["minres_j_status"], "unavailable")
            self.assertEqual(float(rows[0]["alpha"]), 1)

    def test_size_limit_and_bad_manifest_fail_before_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            records = run_experiment([demo_problem(2)], methods=["LU"], repeats=1)
            source = save_results(records, folder / "source")
            with self.assertRaisesRegex(ValueError, "--max-size"):
                analyze_results(source, folder / "too_large", max_size=2)
            self.assertFalse((folder / "too_large").exists())
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload["problems"][0]["nnz"] += 1
            source.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "перевірку"):
                analyze_results(source, folder / "bad")
            empty = folder / "empty.json"
            empty.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_results(empty, folder / "empty")


if __name__ == "__main__":
    unittest.main()

import csv
import json
import time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from src.problem.fractional_problem import FractionalProblem, FractionalProblemConfig
from src.solver.fractional_fem_solver import FractionalFemSolver
from src.analysis.error_calculator import ErrorCalculator
from src.analysis.convergence import compute_order
from src.plotter.plotter_service import PlotterService, export_vtu


class ConvergenceApplication:
    def __init__(self, config=None, problem=None):
        self.problem = problem or FractionalProblem(config or FractionalProblemConfig())

    def run(self, output="results", show=False, plots=True, vtu=True):
        c = self.problem.config
        output = Path(output); output.mkdir(parents=True,exist_ok=True)
        solver, errors = FractionalFemSolver(self.problem), ErrorCalculator(self.problem)
        rows = []
        print(f"2D spectral fractional Laplacian -> 3D extension; s={c.s}, gamma={c.gamma_mesh:g}, Y={c.Y}")
        print(" N      DOFs       L2 error    order       H1 error    order      residual")
        for n in c.mesh_sizes:
            start = time.perf_counter()
            solution = solver.solve(n)
            l2, h1 = errors.compute(solution)
            h = np.hypot(c.L1/n,c.L2/n)
            row = dict(N=n,M=n,h=h,dofs=solution.dofs,l2_error=l2,h1_error=h1,
                       l2_order=None,h1_order=None,relative_residual=solution.relative_residual,
                       seconds=time.perf_counter()-start)
            if rows:
                for name in ("l2","h1"):
                    row[name+"_order"] = compute_order(rows[-1][name+"_error"],row[name+"_error"],rows[-1]["h"],h)
            rows.append(row)
            fmt = lambda v: "          -" if v is None else f"{v:11.4e}"
            order = lambda v: "    -" if v is None else f"{v:5.2f}"
            print(f"{n:3d} {solution.dofs:9d} {fmt(l2)} {order(row['l2_order'])} {fmt(h1)} {order(row['h1_order'])} {solution.relative_residual:11.2e}",flush=True)
        with (output/"convergence.csv").open("w",newline="",encoding="utf-8") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        metadata = asdict(c)
        metadata["custom_source"] = self.problem.source_function is not None
        metadata["exact_errors_available"] = self.problem.has_exact
        (output/"config.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        np.savez_compressed(output/"solution.npz",base_vertices=solution.mesh.base_vertices,
                            triangles=solution.mesh.triangles,y=solution.mesh.y,U=solution.values,
                            trace=solution.trace)
        if vtu:
            export_vtu(solution,output/"extension.vtu")
        if plots:
            PlotterService.plot(solution,self.problem,rows,output,show)
        print(f"Saved results to {output.resolve()}")
        return rows, solution

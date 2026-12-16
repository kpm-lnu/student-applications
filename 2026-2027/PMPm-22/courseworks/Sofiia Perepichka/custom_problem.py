import numpy as np
from src.problem.fractional_problem import FractionalProblemConfig, FractionalProblem
from src.app.convergence_app import ConvergenceApplication


def source(x1, x2):
    return np.exp(-40*((x1-.4)**2+(x2-.6)**2))


if __name__ == "__main__":
    problem = FractionalProblem(FractionalProblemConfig(mesh_sizes=(8,16)),source_function=source)
    ConvergenceApplication(problem=problem).run(output="results_custom")

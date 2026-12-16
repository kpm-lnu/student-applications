import numpy as np
from src.fem.fem_functions import triangle_geometry, triangle_quadrature


class ErrorCalculator:
    def __init__(self, problem):
        self.problem = problem

    def compute(self, solution):
        if not self.problem.has_exact:
            return None, None
        mesh = solution.mesh
        p, det, gradients = triangle_geometry(mesh)
        phi, weights = triangle_quadrature(order=6)
        points = np.einsum("qi,tic->tqc",phi,p)
        nodal = solution.trace[mesh.triangles]
        uh = np.einsum("qi,ti->tq",phi,nodal)
        duh = np.einsum("ti,tic->tc",nodal,gradients)
        exact = self.problem.exact_solution(points[:,:,0],points[:,:,1])
        grad = self.problem.exact_gradient(points[:,:,0],points[:,:,1])
        l2_sq = np.einsum("t,q,tq->",det,weights,(exact-uh)**2)
        grad_sq = np.einsum("t,q,tq->",det,weights,np.sum((grad-duh[:,None,:])**2,axis=-1))
        return float(np.sqrt(l2_sq)), float(np.sqrt(l2_sq+grad_sq))

import warnings
import numpy as np
from scipy.sparse import kron, diags
from scipy.sparse.linalg import spsolve, MatrixRankWarning
from src.fem.fem_functions import assemble_base, assemble_vertical
from src.triangulation.triangulation import TriangulationService
from src.solver.solution_result import SolutionResult


class FractionalFemSolver:
    def __init__(self, problem):
        self.problem = problem

    def assemble(self, n_x, n_y=None, n_x2=None):
        c = self.problem.config
        n_y = n_x if n_y is None else n_y
        n_x2 = n_x if n_x2 is None else n_x2
        mesh = TriangulationService.generate_fractional_mesh(
            c.L1,c.L2,c.Y,n_x,n_x2,n_y,c.gamma_mesh)
        Kx, Mx, bx = assemble_base(mesh, self.problem.source)
        Ky, My = assemble_vertical(mesh.y, c.alpha)
        ii = mesh.interior
        Kx, Mx = Kx[ii][:,ii], Mx[ii][:,ii]
        Ky, My = Ky[:-1,:-1], My[:-1,:-1]
        A = (kron(My,Kx,format="csr") + kron(Ky,Mx,format="csr"))
        rhs = np.zeros(n_y*len(ii))
        rhs[:len(ii)] = c.d_s*bx[ii]
        return mesh, A, rhs

    def solve(self, n_x, n_y=None, n_x2=None):
        mesh, A, rhs = self.assemble(n_x,n_y,n_x2)
        diagonal = A.diagonal()
        if np.any(diagonal <= 0) or not np.all(np.isfinite(diagonal)):
            raise RuntimeError("Invalid stiffness diagonal; reduce mesh grading")
        scale = 1/np.sqrt(diagonal)
        D = diags(scale)
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            u = scale*spsolve((D@A@D).tocsc(), scale*rhs)
        residual = np.linalg.norm(A@u-rhs)/max(np.linalg.norm(rhs),1e-30)
        if not np.all(np.isfinite(u)) or residual > 1e-7:
            raise RuntimeError(f"Linear solve failed residual check: {residual:.3e}")
        values = np.zeros((len(mesh.y),len(mesh.base_vertices)))
        values[:-1,mesh.interior] = u.reshape(len(mesh.y)-1,-1)
        return SolutionResult(mesh,values,len(rhs),float(residual))

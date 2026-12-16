from dataclasses import dataclass
import numpy as np


@dataclass
class PrismMesh:
    base_vertices: np.ndarray
    triangles: np.ndarray
    y: np.ndarray
    interior: np.ndarray
    n1: int
    n2: int

    @property
    def vertices(self):
        xy = np.tile(self.base_vertices, (len(self.y), 1))
        return np.column_stack((xy, np.repeat(self.y, len(self.base_vertices))))

    @property
    def prisms(self):
        nb = len(self.base_vertices)
        lower = (self.triangles[None, :, :] +
                 nb*np.arange(len(self.y)-1)[:, None, None]).reshape(-1, 3)
        return np.column_stack((lower, lower + nb))


class TriangulationService:
    @staticmethod
    def generate_fractional_mesh(L1, L2, Y, N1, N2, M, gamma):
        if any(type(n) is not int or n < 2 for n in (N1, N2, M)):
            raise ValueError("N1, N2 and M must be integers >= 2")
        x1, x2 = np.meshgrid(np.linspace(0, L1, N1+1), np.linspace(0, L2, N2+1))
        base = np.column_stack((x1.ravel(), x2.ravel()))
        i, j = np.meshgrid(np.arange(N1), np.arange(N2))
        a = (j*(N1+1)+i).ravel()
        b, c, d = a+1, a+N1+1, a+N1+2
        triangles = np.stack((np.column_stack((a,b,d)), np.column_stack((a,d,c))), axis=1).reshape(-1,3)
        ids = np.arange(len(base)).reshape(N2+1, N1+1)
        interior = ids[1:-1, 1:-1].ravel()
        y = Y * (np.arange(M+1, dtype=float)/M)**gamma
        if np.any(np.diff(y) <= 0):
            raise ValueError("Grading is too extreme for floating-point coordinates")
        return PrismMesh(base, triangles, y, interior, N1, N2)

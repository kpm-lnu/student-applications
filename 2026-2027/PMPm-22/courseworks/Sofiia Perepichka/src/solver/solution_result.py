from dataclasses import dataclass
import numpy as np
from src.triangulation.triangulation import PrismMesh


@dataclass
class SolutionResult:
    mesh: PrismMesh
    values: np.ndarray
    dofs: int
    relative_residual: float

    @property
    def trace(self):
        return self.values[0]

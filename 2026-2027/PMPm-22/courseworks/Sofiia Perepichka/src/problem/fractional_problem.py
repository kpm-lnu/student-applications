from dataclasses import dataclass
from math import gamma
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class FractionalProblemConfig:
    s: float = 0.75
    L1: float = 1.0
    L2: float = 1.0
    Y: float = 5.0
    gamma_mesh: float | None = None
    mesh_sizes: tuple[int, ...] = (8, 16, 32)
    modes: tuple[int, int] = (1, 1)

    def __post_init__(self):
        if not np.isfinite(self.s) or not 0 < self.s < 1:
            raise ValueError("s must be strictly between 0 and 1")
        if any(not np.isfinite(v) or v <= 0 for v in (self.L1, self.L2, self.Y)):
            raise ValueError("L1, L2 and Y must be finite and positive")
        if not self.mesh_sizes or any(type(n) is not int or n < 2 for n in self.mesh_sizes):
            raise ValueError("mesh_sizes must contain integers >= 2")
        if any(b <= a for a, b in zip(self.mesh_sizes, self.mesh_sizes[1:])):
            raise ValueError("mesh_sizes must be strictly increasing")
        if len(self.modes) != 2 or any(type(k) is not int or k < 1 for k in self.modes):
            raise ValueError("modes must be two positive integers")
        if self.gamma_mesh is None:
            object.__setattr__(self, "gamma_mesh", max(4.0, 1.5 / self.s + 0.5))
        if not np.isfinite(self.gamma_mesh) or self.gamma_mesh <= 1.5 / self.s:
            raise ValueError("gamma_mesh must satisfy gamma > 3/(2s)")

    @property
    def alpha(self):
        return 1 - 2 * self.s

    @property
    def d_s(self):
        return 2 ** (1 - 2 * self.s) * gamma(1 - self.s) / gamma(self.s)


@dataclass
class FractionalProblem:
    config: FractionalProblemConfig
    source_function: Callable | None = None
    exact_function: Callable | None = None
    exact_gradient_function: Callable | None = None

    @property
    def wave_numbers(self):
        c = self.config
        return np.pi * c.modes[0] / c.L1, np.pi * c.modes[1] / c.L2

    @property
    def eigenvalue(self):
        k1, k2 = self.wave_numbers
        return k1*k1 + k2*k2

    @property
    def has_exact(self):
        return self.source_function is None or (
            self.exact_function is not None and self.exact_gradient_function is not None
        )

    def source(self, x1, x2):
        if self.source_function is not None:
            return self.source_function(x1, x2)
        k1, k2 = self.wave_numbers
        return np.sin(k1*x1) * np.sin(k2*x2)

    def exact_solution(self, x1, x2):
        if self.exact_function is not None:
            return self.exact_function(x1, x2)
        if self.source_function is not None:
            raise ValueError("Supply exact_function for a custom source")
        return self.source(x1, x2) / self.eigenvalue ** self.config.s

    def exact_gradient(self, x1, x2):
        if self.exact_gradient_function is not None:
            return self.exact_gradient_function(x1, x2)
        if self.source_function is not None:
            raise ValueError("Supply exact_gradient_function for a custom source")
        k1, k2 = self.wave_numbers
        factor = self.eigenvalue ** (-self.config.s)
        return np.stack((factor*k1*np.cos(k1*x1)*np.sin(k2*x2),
                         factor*k2*np.sin(k1*x1)*np.cos(k2*x2)), axis=-1)

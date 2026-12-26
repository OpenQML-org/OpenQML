"""A closed sparse Pauli transition graph shared by CPU and GPU kernels."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PauliOrbit:
    labels: tuple[tuple[int, int], ...]
    offsets: np.ndarray
    targets: np.ndarray
    signs: np.ndarray
    cumulative: np.ndarray
    potential: np.ndarray

    def moments(self, expectation):
        return np.fromiter(
            (expectation(x, z) for x, z in self.labels), dtype=np.float64, count=len(self.labels)
        )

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

    def csr(self):
        return self.offsets, self.targets, self.signs, self.cumulative, self.potential

    def moments(self, expectation=None):
        if expectation is None:
            expectation = _zero_state_moment
        return np.fromiter(
            (expectation(x, z) for x, z in self.labels), dtype=np.float64, count=len(self.labels)
        )


def _zero_state_moment(x, z):
    return float(x == 0)

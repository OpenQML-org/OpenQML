"""Floquet parity checks on a supplied three-colour matching schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ResourceError
from ..ir.core import integer
from ._state_workspace import budget_bytes, require_bytes
from .qldpc_holographic import build_stabilizer_isometry, gf2_rank


@dataclass(frozen=True)
class FloquetHoneycombReport:
    """Plaquette observables and fault responses at the selected sites."""

    n_qubits: int
    hilbert_dim: int
    max_commutator_norm: float
    plaquette_product_err: float
    isg_rank: int
    logical_qubits_k: int
    round_plaquette_expectations: tuple[tuple[float, float, float], ...]
    x_site: int
    z_site: int
    x_fault_delta_wx: float
    x_fault_delta_wy: float
    x_fault_delta_wz: float
    z_fault_delta_pair: float
    z_fault_delta_wx: float
    z_fault_delta_wy: float
    syndrome_integrity_score: float
    born_probabilities: tuple[float, ...]
    protected_state: np.ndarray


class FloquetHoneycombDynamicalQECEngine:
    """Project X, Y and Z pair matchings, then return to the X matching.

    Each matching partitions the sites into pairs. The parity of the last
    X pair follows from the measured global Z and the other pair parities.
    """

    def __init__(
        self,
        matchings: Sequence[Sequence[tuple[int, int]]],
        *,
        x_site: int,
        z_site: int,
        max_memory_mb: float | None = None,
    ) -> None:
        if len(matchings) != 3:
            raise ValueError("Supply one matching per Pauli axis in X, Y, Z order.")
        self.n_qubits = n = 2 * len(matchings[0])
        if n < 4:
            raise ValueError("At least two pairs are needed to encode a logical qubit.")
        self.max_memory_mb = max_memory_mb
        self._budget = budget_bytes(max_memory_mb)
        if n >= self._budget.bit_length():
            raise ResourceError("The Floquet state exceeds the memory budget.")
        self.dim = 1 << n
        require_bytes(256 * self.dim, self._budget, "Floquet state and parity work arrays")
        self.matchings = tuple(
            tuple((integer(i, "site"), integer(j, "site")) for i, j in pairs) for pairs in matchings
        )
        for pairs in self.matchings:
            if sorted(i for pair in pairs for i in pair) != list(range(n)):
                raise ValueError("Each matching must cover every site exactly once.")
        self.x_site = integer(x_site, "x_site")
        self.z_site = integer(z_site, "z_site")
        if max(self.x_site, self.z_site) >= n:
            raise ValueError("A fault site lies outside the supplied register.")
        self.x_check = next(pair for pair in self.matchings[0] if self.z_site in pair)
        self._pauli = {
            "I": np.eye(2, dtype=np.complex128),
            "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
            "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
            "Z": np.diag([1.0, -1.0]).astype(np.complex128),
        }
        self.checks = tuple(
            tuple(self.word(axis, pair) for pair in pairs)
            for axis, pairs in zip("XYZ", self.matchings, strict=True)
        )
        self.plaquettes = tuple(axis * n for axis in "XYZ")
        self.generators = (*self.checks[0], self.plaquettes[2])
        symp = np.array(
            [[ch in "XY" for ch in word] + [ch in "ZY" for ch in word] for word in self.generators],
            dtype=np.uint8,
        )
        self.isg_rank = gf2_rank(symp)
        self._indices = np.arange(self.dim, dtype=np.intp)

    def word(self, axis, sites):
        return "".join(axis if i in sites else "I" for i in range(self.n_qubits))

    def isometry(self):
        return build_stabilizer_isometry(self.generators, max_memory_mb=self.max_memory_mb)

    def pauli_op(self, label: str) -> np.ndarray:
        """Materialize an operator only when a density-matrix consumer requests it."""
        if len(label) != self.n_qubits or set(label) - set(self._pauli):
            raise ValueError("Expected one Pauli symbol per site.")
        require_bytes(16 * 4 * self.dim**2, self._budget, "Dense Pauli operator")
        op = np.ones((1, 1), dtype=np.complex128)
        for ch in label:
            op = np.kron(op, self._pauli[ch])
        return op

    def _apply(self, psi, word):
        flip = 0
        parity = np.zeros(self.dim, dtype=np.int8)
        for j, ch in enumerate(reversed(word)):
            if ch in "XY":
                flip |= 1 << j
            if ch in "YZ":
                parity ^= ((self._indices >> j) & 1).astype(np.int8)
        out = np.empty_like(psi, dtype=np.complex128)
        out[self._indices ^ flip] = psi * ((1 - 2 * parity) * (1j ** word.count("Y")))
        return out

    def _plaquette_exps(self, psi):
        return tuple(float(np.vdot(psi, self._apply(psi, word)).real) for word in self.plaquettes)

    def verify_algebra(self) -> tuple[float, float]:
        """Use Pauli anticommutation parity and the local product XYZ."""
        anticommutes = any(
            sum(a != "I" and a != b for a, b in zip(check, word, strict=True)) % 2
            for group in self.checks
            for check in group
            for word in self.plaquettes
        )
        prod = self._pauli["X"] @ self._pauli["Y"] @ self._pauli["Z"]
        delta = np.linalg.norm(prod - 1j * self._pauli["I"])
        return float(2 * np.sqrt(self.dim) * anticommutes), float(delta)

    def evaluate(self, stimulus: Sequence[float]) -> FloquetHoneycombReport:
        max_comm, prod_err = self.verify_algebra()
        vec = np.asarray(stimulus, dtype=np.float64).ravel()
        if not vec.size or not np.isfinite(vec).all():
            raise ValueError("Supply finite, nonempty rotation angles.")
        # Accumulate all supplied rotations even if there are more than n.
        angles = np.bincount(
            np.arange(vec.size) % self.n_qubits, weights=vec, minlength=self.n_qubits
        )
        psi = np.ones(1, dtype=np.complex128)
        for theta in angles:
            psi = np.kron(psi, [np.cos(theta / 2), np.sin(theta / 2)])
        round_exps = []
        for group in (*self.checks, self.checks[0]):
            for word in group:
                other = self._apply(psi, word)
                projected = psi + other
                if np.linalg.norm(projected) < 1e-12:
                    projected = psi - other
                psi = projected / np.linalg.norm(projected)
            round_exps.append(self._plaquette_exps(psi))

        isg_rank = self.isg_rank
        k_logical = self.n_qubits - isg_rank
        wx0, wy0, wz0 = round_exps[-1]
        x_check = self.word("X", self.x_check)
        pair_0 = float(np.vdot(psi, self._apply(psi, x_check)).real)
        psi_x = self._apply(psi, self.word("X", (self.x_site,)))
        wx_xfault, wy_xfault, wz_xfault = self._plaquette_exps(psi_x)
        # Normalized sign flip delta: (after * before) gives -1.0 for deterministic flip, +1.0 for
        # invariant
        d_wx_xfault = float(wx_xfault - wx0)
        # Express as exact flip indicator: -1.0 if flipped, 0.0 if unchanged
        flip_wy_xfault = -1.0 if (wy0 * wy_xfault < -0.5) else 0.0
        flip_wz_xfault = -1.0 if (wz0 * wz_xfault < -0.5) else 0.0

        psi_z = self._apply(psi, self.word("Z", (self.z_site,)))
        wx_zfault, wy_zfault, _ = self._plaquette_exps(psi_z)
        pair_zfault = float(np.real(np.vdot(psi_z, self._apply(psi_z, x_check))))
        flip_pair_zfault = -1.0 if (pair_0 * pair_zfault < -0.5) else 0.0
        flip_wx_zfault = -1.0 if (wx0 * wx_zfault < -0.5) else 0.0
        flip_wy_zfault = -1.0 if (wy0 * wy_zfault < -0.5) else 0.0

        # Deterministic syndrome integrity score (1.0 when all 5 flips fire and W_X stays invariant
        # under the X fault)
        checks_passed = (
            (abs(d_wx_xfault) < 1e-10)
            and (flip_wy_xfault == -1.0)
            and (flip_wz_xfault == -1.0)
            and (flip_pair_zfault == -1.0)
            and (flip_wx_zfault == -1.0)
            and (flip_wy_zfault == -1.0)
        )
        integrity = 1.0 if checks_passed else 0.0

        sectors = np.zeros(self.dim, dtype=np.intp)
        for i, j in self.matchings[0][:-1]:
            parity = (
                (self._indices >> (self.n_qubits - 1 - i))
                ^ (self._indices >> (self.n_qubits - 1 - j))
            ) & 1
            sectors = (sectors << 1) | parity
        probs = np.bincount(sectors, weights=np.abs(psi) ** 2, minlength=1 << k_logical)

        return FloquetHoneycombReport(
            n_qubits=self.n_qubits,
            hilbert_dim=self.dim,
            max_commutator_norm=max_comm,
            plaquette_product_err=prod_err,
            isg_rank=isg_rank,
            logical_qubits_k=k_logical,
            round_plaquette_expectations=tuple(round_exps),
            x_site=self.x_site,
            z_site=self.z_site,
            x_fault_delta_wx=d_wx_xfault,
            x_fault_delta_wy=flip_wy_xfault,
            x_fault_delta_wz=flip_wz_xfault,
            z_fault_delta_pair=flip_pair_zfault,
            z_fault_delta_wx=flip_wx_zfault,
            z_fault_delta_wy=flip_wy_zfault,
            syndrome_integrity_score=integrity,
            born_probabilities=tuple(map(float, probs)),
            protected_state=psi,
        )

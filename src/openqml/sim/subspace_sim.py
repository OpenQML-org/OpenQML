"""Symmetry-protected subspace and checkpointed low-memory statevector simulators."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from ..autodiff._common import _binding_columns, _names, _observables, _real_array
from ..autodiff.adjoint import _costate, _derivative_matrix
from ..errors import ValidationError
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _masks,
    _pauli_terms,
)
from ._device_ops import matrix_cotangent
from .dense import _apply_matrix, _gate_matrix, _TensorOps

_DIAG_1Q_GATES = frozenset({"id", "i", "z", "s", "sdg", "t", "tdg", "rz", "p"})
_DIAG_2Q_GATES = frozenset({"cz", "cp", "rzz"})
_HOP_2Q_GATES = frozenset({"swap", "iswap", "xx_plus_yy", "givens"})
_SUPPORTED_SUBSPACE_GATES = _DIAG_1Q_GATES | _DIAG_2Q_GATES | _HOP_2Q_GATES | {"unitary", "barrier"}
_UNSET = object()


def _popcount_u64(x: np.ndarray) -> np.ndarray:
    """Vectorized population count for uint64 arrays."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) & np.uint64(0xFFFFFFFFFFFFFFFF)) >> np.uint64(56)


def _parity_u64(x: np.ndarray, mask: int) -> np.ndarray:
    """Return boolean parity (True if odd) of (x & mask) for uint64 array x."""
    masked = x & np.uint64(mask)
    return (_popcount_u64(masked) & np.uint64(1)) != 0


def _pascal_table(n: int, k: int) -> np.ndarray:
    """Precompute binomial coefficients C[m, r] for 0 <= m <= n, 0 <= r <= k + 1."""
    table = np.zeros((n + 1, k + 2), dtype=np.int64)
    table[:, 0] = 1
    for m in range(1, n + 1):
        limit = min(m, k + 1)
        for r in range(1, limit + 1):
            table[m, r] = table[m - 1, r - 1] + table[m - 1, r]
    return table


def _generate_subspace_basis(n: int, k: int) -> np.ndarray:
    """Generate sorted uint64 basis integers of length C(n, k) with Hamming weight k."""
    dim = math.comb(n, k)
    if k == 0:
        return np.zeros(1, dtype=np.uint64)
    if k == n:
        return np.array([(1 << n) - 1], dtype=np.uint64)
    # Gosper's hack generates k-bit combinations in strictly ascending integer order.
    basis = np.empty(dim, dtype=np.uint64)
    cur = (1 << k) - 1
    limit = 1 << n
    idx = 0
    while cur < limit:
        basis[idx] = cur
        idx += 1
        c = cur & -cur
        r = cur + c
        cur = (((r ^ cur) >> 2) // c) | r
    return basis


def _combinadic_rank(states: np.ndarray, pascal: np.ndarray, k: int) -> np.ndarray:
    """Map uint64 states of Hamming weight k to their lexicographical rank in [0, C(n, k))."""
    if k == 0:
        return np.zeros(states.shape, dtype=np.int64)
    ranks = np.zeros(states.shape, dtype=np.int64)
    rem = states.copy()
    for j in range(1, k + 1):
        lsb = rem & (~rem + np.uint64(1))
        # For 1 <= lsb < 2^52, frexp(lsb)[1] - 1 gives exact bit index.
        _, exp = np.frexp(lsb.astype(np.float64))
        bit_pos = exp.astype(np.int64) - 1
        ranks += pascal[bit_pos, j]
        rem ^= lsb
    return ranks


@dataclass(frozen=True)
class SubspaceSimConfig:
    """Configuration for symmetry-subspace and checkpointed statevector simulators."""

    max_qubits: int = 28
    max_subspace_dim: int = 1 << 20
    tolerance: float = 1e-12
    dtype: str = "complex128"
    segments: int = 4

    def __post_init__(self) -> None:
        if integer(self.max_qubits, "max_qubits", 1) > 64:
            raise ValidationError("max_qubits must be <= 64 for uint64 basis encoding.")
        integer(self.max_subspace_dim, "max_subspace_dim", 1)
        if (
            not isinstance(self.tolerance, (int, float))
            or isinstance(self.tolerance, bool)
            or self.tolerance <= 0
        ):
            raise ValidationError("tolerance must be a positive finite number.")
        if not math.isfinite(self.tolerance):
            raise ValidationError("tolerance must be finite.")
        if self.dtype not in ("complex128", "complex64"):
            raise ValidationError("dtype must be 'complex128' or 'complex64'.")
        integer(self.segments, "segments", 1)


@dataclass(frozen=True)
class SubspaceSimReport:
    """Result report from SymmetrySubspaceSimulator.simulate."""

    num_qubits: int
    particle_number: int
    subspace_dim: int
    full_dim: int
    compression_ratio: float
    statevector_subspace: np.ndarray
    expectations: tuple[float, ...]
    elapsed_ms: float = 0.0


def _normalize_occupation(initial_occupation, num_qubits: int) -> tuple[int, ...]:
    if initial_occupation is None:
        return ()
    if isinstance(initial_occupation, str):
        if len(initial_occupation) != num_qubits or set(initial_occupation) - {"0", "1"}:
            raise ValidationError(
                f"Bitstring initial_occupation must have length {num_qubits} over '0' and '1'."
            )
        return tuple(q for q, ch in enumerate(initial_occupation) if ch == "1")
    if isinstance(initial_occupation, (bytes, Mapping)):
        raise ValidationError("initial_occupation must be a sequence of occupied qubit indices.")
    try:
        occ = tuple(integer(q, "occupied qubit") for q in initial_occupation)
    except TypeError as exc:
        raise ValidationError("initial_occupation must be an iterable of qubit indices.") from exc
    if any(q >= num_qubits for q in occ) or len(set(occ)) != len(occ):
        raise ValidationError(
            f"initial_occupation indices must be unique integers in [0, {num_qubits})."
        )
    return occ


def _normalize_observables(observables, num_qubits: int) -> tuple:
    if observables is None:
        return ()
    if isinstance(observables, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)):
        obs_tuple = (observables,)
    else:
        obs_tuple = _observables(observables, num_qubits, label="Subspace")
    for ob in obs_tuple:
        for term in _pauli_terms(ob):
            width = len(term.paulis) if isinstance(term, PauliString) else term.num_qubits
            if width != num_qubits:
                raise ValidationError("Observable width must match circuit.num_qubits.")
    return obs_tuple


def _normalize_scalar_bindings(
    circuit: Circuit, bindings: Mapping[str, object] | None
) -> dict[str, float]:
    required = set(circuit.parameters)
    if bindings is None:
        if required:
            raise ValidationError("Circuit has unbound parameters; bindings must be provided.")
        return {}
    if not isinstance(bindings, Mapping):
        raise ValidationError("bindings must be a mapping from parameter name to real scalar.")
    if set(bindings) != required:
        raise ValidationError("bindings must match circuit parameter names exactly.")
    resolved: dict[str, float] = {}
    for name, val in bindings.items():
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Binding for {name!r} must be a real scalar.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValidationError(f"Binding for {name!r} must be finite.")
        resolved[name] = fval
    return resolved


class SymmetrySubspaceSimulator:
    """U(1) particle-number (fixed Hamming weight k) subspace simulator."""

    def __init__(self, config: SubspaceSimConfig | None = None) -> None:
        if config is not None and not isinstance(config, SubspaceSimConfig):
            raise ValidationError("config must be a SubspaceSimConfig instance.")
        self.config = config or SubspaceSimConfig()

    def _validate_unitary_u1(self, matrix: np.ndarray, num_gate_qubits: int) -> None:
        tol = self.config.tolerance
        if num_gate_qubits == 1:
            if abs(matrix[0, 1]) > tol or abs(matrix[1, 0]) > tol:
                raise ValidationError(
                    "1-qubit unitary gate does not conserve U(1) particle number."
                )
        elif num_gate_qubits == 2:
            # Indices: 0=|00>, 1=|01>, 2=|10>, 3=|11>
            for r in range(4):
                for c in range(4):
                    rw = 0 if r == 0 else (2 if r == 3 else 1)
                    cw = 0 if c == 0 else (2 if c == 3 else 1)
                    if rw != cw and abs(matrix[r, c]) > tol:
                        raise ValidationError(
                            "2-qubit unitary gate does not conserve U(1) particle number."
                        )
        else:
            raise ValidationError(
                f"Subspace simulator supports 1- or 2-qubit unitary gates; got "
                f"{num_gate_qubits} qubits."
            )

    def _apply_1q_diag(
        self,
        state: np.ndarray,
        basis: np.ndarray,
        num_qubits: int,
        qubit: int,
        d0: complex,
        d1: complex,
    ) -> None:
        bit = np.uint64(1 << (num_qubits - 1 - qubit))
        mask1 = (basis & bit) != 0
        if d0 != 1.0:
            state[~mask1] *= d0
        if d1 != 1.0:
            state[mask1] *= d1

    def _apply_2q_block(
        self,
        state: np.ndarray,
        basis: np.ndarray,
        pascal: np.ndarray,
        num_qubits: int,
        k: int,
        q0: int,
        q1: int,
        u00: complex,
        u11: complex,
        u01_01: complex,
        u01_10: complex,
        u10_01: complex,
        u10_10: complex,
    ) -> None:
        bit0 = np.uint64(1 << (num_qubits - 1 - q0))
        bit1 = np.uint64(1 << (num_qubits - 1 - q1))
        m0 = (basis & bit0) != 0
        m1 = (basis & bit1) != 0

        if u00 != 1.0:
            state[(~m0) & (~m1)] *= u00
        if u11 != 1.0:
            state[m0 & m1] *= u11

        # Pairs where (q0=0, q1=1) and (q0=1, q1=0)
        if k == 0 or k == num_qubits:
            return
        idx_01 = np.flatnonzero((~m0) & m1)
        if idx_01.size == 0:
            return
        flipped = basis[idx_01] ^ (bit0 | bit1)
        idx_10 = _combinadic_rank(flipped, pascal, k)

        a01 = state[idx_01].copy()
        a10 = state[idx_10].copy()
        state[idx_01] = u01_01 * a01 + u01_10 * a10
        state[idx_10] = u10_01 * a01 + u10_10 * a10

    def _expectation_subspace(
        self,
        state: np.ndarray,
        basis: np.ndarray,
        pascal: np.ndarray,
        num_qubits: int,
        k: int,
        observable,
    ) -> float:
        total = 0.0
        probs: np.ndarray | None = None
        for term in _pauli_terms(observable):
            coeff = float(term.coefficient)
            if coeff == 0.0:
                continue
            word = _dense_word(term)
            # _masks expects q0 at bit 0; word[::-1] puts q_{n-1} at bit 0, matching big-endian
            # basis.
            flip_mask, z_mask = _masks(word[::-1])
            y_count = word.count("Y")

            if flip_mask == 0:
                if probs is None:
                    probs = np.real(state * np.conj(state))
                if z_mask == 0:
                    total += coeff * float(np.sum(probs))
                else:
                    neg = _parity_u64(basis, z_mask)
                    total += coeff * float(np.sum(np.where(neg, -probs, probs)))
                continue

            # Off-diagonal (hopping) Pauli term: flip_mask != 0
            # Only conserves Hamming weight if popcount(flip_mask) is even and flipped state has
            # weight k.
            if int(flip_mask).bit_count() % 2 != 0:
                continue
            target_states = basis ^ np.uint64(flip_mask)
            valid = _popcount_u64(target_states) == np.uint64(k)
            if not np.any(valid):
                continue
            src_idx = np.flatnonzero(valid)
            dst_idx = _combinadic_rank(target_states[src_idx], pascal, k)
            amp_prod = np.conj(state[dst_idx]) * state[src_idx]
            if z_mask:
                neg = _parity_u64(basis[src_idx], z_mask)
                amp_prod = np.where(neg, -amp_prod, amp_prod)
            phase = (1j) ** y_count
            total += coeff * float(np.real(phase * np.sum(amp_prod)))
        return total

    def expand_statevector(self, report: SubspaceSimReport) -> np.ndarray:
        """Expand a subspace statevector into the full 2^n Hilbert space."""
        if report.num_qubits > 24:
            raise ValidationError("expand_statevector is restricted to num_qubits <= 24.")
        basis = _generate_subspace_basis(report.num_qubits, report.particle_number)
        full = np.zeros(report.full_dim, dtype=report.statevector_subspace.dtype)
        full[basis] = report.statevector_subspace
        return full

    def simulate(
        self,
        circuit: Circuit,
        initial_occupation: Iterable[int] | str | None = None,
        observables=None,
        bindings: Mapping[str, object] | None = None,
    ) -> SubspaceSimReport:
        """Simulate a U(1)-conserving circuit directly in the C(n, k) subspace."""
        t0 = time.perf_counter()
        _require_circuit(circuit)
        if circuit.has_effects:
            raise ValidationError(
                "SymmetrySubspaceSimulator requires a unitary circuit without effects."
            )
        n = circuit.num_qubits
        if n > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {n} qubits, exceeding max_qubits={self.config.max_qubits}."
            )

        occ = _normalize_occupation(initial_occupation, n)
        k = len(occ)
        subspace_dim = math.comb(n, k)
        if subspace_dim > self.config.max_subspace_dim:
            raise ValidationError(
                f"Subspace dimension C({n}, {k})={subspace_dim} exceeds "
                f"max_subspace_dim={self.config.max_subspace_dim}."
            )
        full_dim = 1 << n

        obs_tuple = _normalize_observables(observables, n)
        resolved = _normalize_scalar_bindings(circuit, bindings)

        # Validate all gates before allocating subspace arrays.
        for op in circuit.operations:
            if op.name not in _SUPPORTED_SUBSPACE_GATES:
                raise ValidationError(
                    f"Gate {op.name!r} does not conserve U(1) particle number or is "
                    f"unsupported in subspace mode."
                )

        basis = _generate_subspace_basis(n, k)
        pascal = _pascal_table(n, k)
        cdtype = np.dtype(self.config.dtype)
        state = np.zeros(subspace_dim, dtype=cdtype)

        init_int = sum(1 << (n - 1 - q) for q in occ)
        init_rank = int(_combinadic_rank(np.array([init_int], dtype=np.uint64), pascal, k)[0])
        state[init_rank] = 1.0

        for op in circuit.operations:
            name = op.name
            if name == "barrier" or name in ("id", "i"):
                continue
            params = [float(p.evaluate(resolved)) for p in op.params]

            if name == "z":
                self._apply_1q_diag(state, basis, n, op.qubits[0], 1.0, -1.0)
            elif name == "s":
                self._apply_1q_diag(state, basis, n, op.qubits[0], 1.0, 1j)
            elif name == "sdg":
                self._apply_1q_diag(state, basis, n, op.qubits[0], 1.0, -1j)
            elif name == "t":
                self._apply_1q_diag(state, basis, n, op.qubits[0], 1.0, np.exp(1j * math.pi / 4.0))
            elif name == "tdg":
                self._apply_1q_diag(state, basis, n, op.qubits[0], 1.0, np.exp(-1j * math.pi / 4.0))
            elif name == "p":
                self._apply_1q_diag(state, basis, n, op.qubits[0], 1.0, np.exp(1j * params[0]))
            elif name == "rz":
                theta = params[0]
                self._apply_1q_diag(
                    state, basis, n, op.qubits[0], np.exp(-0.5j * theta), np.exp(0.5j * theta)
                )
            elif name == "cz":
                q0, q1 = op.qubits
                bit0 = np.uint64(1 << (n - 1 - q0))
                bit1 = np.uint64(1 << (n - 1 - q1))
                state[((basis & bit0) != 0) & ((basis & bit1) != 0)] *= -1.0
            elif name == "cp":
                q0, q1 = op.qubits
                bit0 = np.uint64(1 << (n - 1 - q0))
                bit1 = np.uint64(1 << (n - 1 - q1))
                state[((basis & bit0) != 0) & ((basis & bit1) != 0)] *= np.exp(1j * params[0])
            elif name == "rzz":
                q0, q1 = op.qubits
                theta = params[0]
                bit0 = np.uint64(1 << (n - 1 - q0))
                bit1 = np.uint64(1 << (n - 1 - q1))
                same = ((basis & bit0) != 0) == ((basis & bit1) != 0)
                ep = np.exp(-0.5j * theta)
                em = np.exp(0.5j * theta)
                state[same] *= ep
                state[~same] *= em
            elif name == "swap":
                q0, q1 = op.qubits
                self._apply_2q_block(
                    state, basis, pascal, n, k, q0, q1, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0
                )
            elif name == "iswap":
                q0, q1 = op.qubits
                self._apply_2q_block(state, basis, pascal, n, k, q0, q1, 1.0, 1.0, 0.0, 1j, 1j, 0.0)
            elif name == "givens":
                q0, q1 = op.qubits
                c, s = math.cos(params[0]), math.sin(params[0])
                self._apply_2q_block(state, basis, pascal, n, k, q0, q1, 1.0, 1.0, c, -s, s, c)
            elif name == "xx_plus_yy":
                q0, q1 = op.qubits
                theta = params[0]
                beta = params[1] if len(params) > 1 else 0.0
                c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
                off01 = -1j * s * np.exp(-1j * beta)
                off10 = -1j * s * np.exp(1j * beta)
                self._apply_2q_block(
                    state, basis, pascal, n, k, q0, q1, 1.0, 1.0, c, off01, off10, c
                )
            elif name == "unitary":
                mat = np.asarray(op.matrix, dtype=cdtype)
                nq = len(op.qubits)
                self._validate_unitary_u1(mat, nq)
                if nq == 1:
                    self._apply_1q_diag(state, basis, n, op.qubits[0], mat[0, 0], mat[1, 1])
                else:
                    q0, q1 = op.qubits
                    self._apply_2q_block(
                        state,
                        basis,
                        pascal,
                        n,
                        k,
                        q0,
                        q1,
                        mat[0, 0],
                        mat[3, 3],
                        mat[1, 1],
                        mat[1, 2],
                        mat[2, 1],
                        mat[2, 2],
                    )

        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            state *= np.exp(1j * gp)

        expectations = tuple(
            self._expectation_subspace(state, basis, pascal, n, k, ob) for ob in obs_tuple
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SubspaceSimReport(
            num_qubits=n,
            particle_number=k,
            subspace_dim=subspace_dim,
            full_dim=full_dim,
            compression_ratio=full_dim / subspace_dim,
            statevector_subspace=state,
            expectations=expectations,
            elapsed_ms=elapsed_ms,
        )


class CheckpointStatevectorSimulator:
    """Low-memory statevector simulator with segmented gradient checkpointing for adjoint VJP."""

    def __init__(self, config: SubspaceSimConfig | None = None) -> None:
        if config is not None and not isinstance(config, SubspaceSimConfig):
            raise ValidationError("config must be a SubspaceSimConfig instance.")
        self.config = config or SubspaceSimConfig()
        self.last_num_checkpoints: int = 0
        self.last_peak_states: int = 0

    def statevector(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Compute full statevector for a unitary circuit."""
        _require_circuit(circuit)
        if circuit.has_effects:
            raise ValidationError(
                "CheckpointStatevectorSimulator requires a unitary circuit without effects."
            )
        if circuit.num_qubits > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {circuit.num_qubits} qubits, exceeding max_qubits="
                f"{self.config.max_qubits}."
            )
        resolved = _normalize_scalar_bindings(circuit, bindings)
        ops = _TensorOps()
        cdtype = np.dtype(self.config.dtype)
        state = np.zeros((1 << circuit.num_qubits,), dtype=cdtype)
        state[0] = 1.0
        for op in circuit.operations:
            if op.name == "barrier":
                continue
            matrix = _gate_matrix(
                op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
            ).astype(state.dtype, copy=False)
            state = _apply_matrix(state, matrix, op.qubits, circuit.num_qubits, ops)
        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            state *= cdtype.type(np.exp(1j * gp))
        return state

    def adjoint_vjp_checkpointed(
        self,
        circuit: Circuit,
        observable,
        bindings,
        segments: int | None = _UNSET,  # type: ignore[assignment]
        *,
        cotangents=None,
        parameters=None,
    ) -> np.ndarray:
        """Compute exact adjoint VJP using segmented gradient checkpointing.

        Caches only O(sqrt(G)) or `segments` checkpoint statevectors during the
        forward sweep, recomputing each segment's local forward states during the
        reverse sweep.
        """
        _require_circuit(circuit)
        if circuit.has_effects:
            raise ValidationError(
                "Adjoint differentiation requires a unitary circuit without effects."
            )
        if circuit.num_qubits > self.config.max_qubits:
            raise ValidationError(
                f"Circuit has {circuit.num_qubits} qubits, exceeding max_qubits="
                f"{self.config.max_qubits}."
            )

        if isinstance(observable, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)):
            obs_input = (observable,)
        else:
            obs_input = observable
        obs_tuple = _observables(obs_input, circuit.num_qubits, label="CheckpointedAdjoint")

        symbols = circuit.parameters
        names = _names(parameters, symbols)
        positions = {name: i for i, name in enumerate(names)}

        resolved_bindings, count = _binding_columns(
            bindings, symbols, None, label="CheckpointedAdjoint"
        )
        if cotangents is None:
            cotangent_arr = np.ones((count, len(obs_tuple)), dtype=float)
        else:
            cotangent_arr = _real_array(cotangents, (count, len(obs_tuple)), "Cotangents")

        # Validate all angle expressions upfront.
        circuit.global_phase.evaluate(resolved_bindings)
        for op in circuit.operations:
            for angle in op.params:
                angle.evaluate(resolved_bindings)

        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        num_ops = len(ops_list)
        if segments is _UNSET:
            seg_count = min(self.config.segments, max(1, num_ops))
        elif segments is None:
            seg_count = max(1, math.isqrt(num_ops)) if num_ops > 0 else 1
        else:
            integer(segments, "segments", 1)
            seg_count = min(segments, max(1, num_ops))

        op_derivs = [
            tuple(
                (
                    index,
                    tuple(
                        (positions[name], angle.derivative(name))
                        for name in sorted(angle.parameters & positions.keys())
                    ),
                )
                for index, angle in enumerate(op.params)
                if angle.parameters & positions.keys()
            )
            for op in ops_list
        ]

        result = np.zeros((count, len(names)), dtype=float)
        if count == 0 or not any(op_derivs):
            self.last_num_checkpoints = 0
            self.last_peak_states = 0
            return result

        # Partition operations into seg_count balanced segments.
        seg_ranges: list[tuple[int, int]] = []
        if num_ops > 0:
            base, extra = divmod(num_ops, seg_count)
            cursor = 0
            for s in range(seg_count):
                length = base + (1 if s < extra else 0)
                if length > 0:
                    seg_ranges.append((cursor, cursor + length))
                    cursor += length

        ops = _TensorOps()
        cdtype = np.dtype(self.config.dtype)
        state = np.zeros((count, 1 << circuit.num_qubits), dtype=cdtype)
        state[:, 0] = 1.0

        # Forward pass: retain only segment-boundary checkpoint states.
        checkpoints: list[np.ndarray] = []
        for start, end in seg_ranges:
            checkpoints.append(state.copy())
            for k in range(start, end):
                op = ops_list[k]
                matrix = _gate_matrix(
                    op.name, [p.evaluate(resolved_bindings) for p in op.params], ops, op.matrix
                ).astype(state.dtype, copy=False)
                state = _apply_matrix(state, matrix, op.qubits, circuit.num_qubits, ops)

        self.last_num_checkpoints = len(checkpoints)
        max_seg_len = max((end - start for start, end in seg_ranges), default=0)
        # Peak = remaining checkpoints + recomputed local segment states + costate
        self.last_peak_states = len(checkpoints) + max_seg_len + 1

        costate = _costate(state, obs_tuple, cotangent_arr).astype(cdtype, copy=False)
        del state

        # Reverse pass: recompute one segment at a time from its checkpoint.
        for start, end in reversed(seg_ranges):
            seg_state = checkpoints.pop()
            local_states: list[np.ndarray] = [seg_state]
            local_matrices: list[np.ndarray] = []
            for k in range(start, end):
                op = ops_list[k]
                params = [p.evaluate(resolved_bindings) for p in op.params]
                matrix = _gate_matrix(op.name, params, ops, op.matrix).astype(
                    seg_state.dtype, copy=False
                )
                local_matrices.append(matrix)
                if k + 1 < end:
                    seg_state = _apply_matrix(seg_state, matrix, op.qubits, circuit.num_qubits, ops)
                    local_states.append(seg_state)

            for k in range(end - 1, start - 1, -1):
                op = ops_list[k]
                angles = op_derivs[k]
                matrix = local_matrices[k - start]
                before = local_states[k - start]
                if angles:
                    params = [p.evaluate(resolved_bindings) for p in op.params]
                    local_grad = matrix_cotangent(
                        before, costate, op.qubits, circuit.num_qubits, ops
                    ).conj()
                    for index, coefficients in angles:
                        derivative = _derivative_matrix(op.name, params, index, matrix)
                        local = 2.0 * np.real(np.einsum("...ij,...ij->...", local_grad, derivative))
                        for position, coefficient in coefficients:
                            result[:, position] += local * coefficient.evaluate(resolved_bindings)
                inverse = matrix.conj().swapaxes(-1, -2)
                costate = _apply_matrix(costate, inverse, op.qubits, circuit.num_qubits, ops)

            del local_states, local_matrices

        if not np.isfinite(result).all():
            raise ValidationError("Checkpointed adjoint derivatives exceed finite real precision.")
        return result

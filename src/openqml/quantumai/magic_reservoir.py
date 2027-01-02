"""Quantum Magic (Stabilizer Rényi Entropy M_2), Pauli Complexity & Feedback-QRC / TD-QELM.

Implements:
- Exact O(n 4^n) Fast Walsh-Hadamard Transform (FWHT) Stabilizer Rényi Entropy M_2 for both
  pure and mixed n-qubit states (Sierant et al., arXiv:2601.07824, Jan 2026; Plodzien,
  arXiv:2609.32025, Sep 2026; Maronese et al., arXiv:2506.13605).
- Unified Entanglement-Magic Operator Complexity R_4 = W(O) + S_4(O) for Pauli-propagation
  resistance auditing (Kaneyasu & Hasegawa, arXiv:2508.11969, Aug 2026).
- Measurement-Feedback Quantum Reservoir Computing (QRC) & Non-Autoregressive Time-Delayed
  Quantum Extreme Learning Machine (TD-QELM) with closed-form ridge readout (Monomi et al.,
  arXiv:2503.17939; Kawanabe et al., arXiv:2602.21544; Ramon-Escandell et al., arXiv:2608.28440).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..sim._mps import _validate_mps_truncation_params, mps_factorization_device
from ..sim._mps_readout import read_words
from ..sim._mps_trajectory import MPSTrajectory, dense_fits
from ..sim.dense import _FIXED
from ..sim.tensor_train import TensorTrainState
from ._state_workspace import budget_bytes, require_bytes, state_bytes


@dataclass(frozen=True, slots=True)
class MagicAuditResult:
    """Joint magic & simulability audit for an n-qubit quantum state."""

    num_qubits: int
    m2_sre: float  # Stabilizer Rényi Entropy M_2 (0 for all Clifford/stabilizer states)
    product_magic_ceiling: float  # n * log2(3/2) ~= 0.585 * n
    exceeds_product_magic_ceiling: bool
    is_non_clifford: bool


def _fwht_inplace(a: np.ndarray) -> np.ndarray:
    """Unnormalized Fast Walsh-Hadamard Transform along the last axis in O(n 2^n)."""
    out = np.asarray(a, dtype=np.complex128).copy()
    n = out.shape[-1]
    h = 1
    while h < n:
        out = out.reshape(*out.shape[:-1], -1, 2 * h)
        u = out[..., :h].copy()
        v = out[..., h:]
        out[..., :h] = u + v
        out[..., h:] = u - v
        out = out.reshape(*out.shape[:-2], n)
        h <<= 1
    return out


def exact_m2_pure_fwht(psi: np.ndarray) -> float:
    """Exact M_2 Stabilizer Rényi Entropy for an n-qubit pure state in O(n 4^n).

    M_2(|psi>) = -log2( (1/2^n) * sum_{P in P_n} <psi|P|psi>^4 ).
    Satisfies M_2 = 0 iff |psi> is a stabilizer (Clifford) state, and
    M_2(product) <= n * log2(3/2) ~= 0.585 * n.
    """
    vec = np.asarray(psi, dtype=np.complex128).ravel()
    dim = vec.size
    if dim == 0 or (dim & (dim - 1)) != 0:
        raise ValueError("Statevector dimension must be a power of 2.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Statevector must contain only finite entries.")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Statevector must have finite non-zero norm.")
    vec = vec / norm

    idx = np.arange(dim, dtype=np.int64)
    sum_p4 = 0.0
    for x_mask in range(dim):
        v = np.conj(vec) * vec[idx ^ x_mask]
        pauli_exp = _fwht_inplace(v)
        sum_p4 += float(np.sum(np.abs(pauli_exp) ** 4))
    return float(max(0.0, -np.log2(max(sum_p4 / dim, 1e-15))))


def exact_m2_mixed_fwht(rho: np.ndarray) -> float:
    """Exact mixed-state M_2 SRE: M2_tilde(rho) = -log2(sum_P Tr(P rho)^4 / (2^n Tr(rho^2))).

    Vanishes identically for pure stabilizer states and uniform stabilizer projectors
    including maximally mixed I / 2^n.
    """
    mat = np.asarray(rho, dtype=np.complex128)
    if (
        mat.ndim != 2
        or mat.shape[0] == 0
        or mat.shape[1] != mat.shape[0]
        or (mat.shape[0] & (mat.shape[0] - 1) != 0)
    ):
        raise ValueError("rho must be a (2^n, 2^n) density matrix.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("rho must contain only finite entries.")
    dim = mat.shape[0]
    purity = float(np.real(np.trace(mat @ mat)))
    if not np.isfinite(purity) or purity <= 1e-15:
        raise ValueError("rho must have strictly positive finite purity.")
    idx = np.arange(dim, dtype=np.int64)
    sum_p4 = 0.0
    for x_mask in range(dim):
        diag_x = mat[idx ^ x_mask, idx]
        pauli_exp = _fwht_inplace(diag_x)
        sum_p4 += float(np.sum(np.abs(pauli_exp) ** 4))
    return float(max(0.0, -np.log2(max(sum_p4 / max(dim * purity, 1e-15), 1e-15))))


def _exact_m2_mps(state: TensorTrainState, budget: int) -> float:
    """Contract the normalized four-replica Pauli moment in virtual-bond space.

    On each site (I^4 + X^4 + Y^4 + Z^4)/2 is the sum of four projectors
    onto unnormalized even-parity complementary bit-pair vectors. Contracting
    these physical legs leaves only the four-copy virtual bonds. Rescaling
    the environment at each site avoids underflow on wide magic states.
    """
    if any(d != 2 for d in state.phys_dims):
        raise ValidationError("Stabilizer Rényi entropy requires qubit MPS cores.")
    # Reject large replica environments before any four-copy allocation.
    input_bytes = state_bytes(state.cores)
    for a in state.cores:
        left, right = a.shape[0] ** 4, a.shape[2] ** 4
        require_bytes(
            3 * input_bytes + 128 * (left**2 + left * right + right**2),
            budget,
            "Four-replica magic contraction",
        )
    normalized = MPSTrajectory(state.n_sites, budget, initial=state).sites
    env = np.ones((1, 1), dtype=complex)
    log_scale = 0.0
    for a in normalized:
        right = a.shape[2] ** 4
        out = np.zeros((right, right), dtype=complex)
        # Select the four complementary pairs with first bit zero and even parity.
        for bits in ((0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)):
            block = np.ones((1, 1), dtype=complex)
            inverse = block.copy()
            for bit in bits:
                block = np.kron(block, a[:, bit, :])
                inverse = np.kron(inverse, a[:, 1 - bit, :])
            block += inverse
            out += block.conj().T @ (env @ block)
        scale = float(np.max(np.abs(out)))
        if not np.isfinite(scale) or scale <= 0:
            raise NumericalError("Four-replica Pauli moment is zero or nonfinite.")
        env = out / scale
        log_scale += math.log(scale)
    value = float(env[0, 0].real)
    if value <= 0 or not np.isfinite(value):
        raise NumericalError("Invalid normalized Pauli moment.")
    return max(0.0, -(log_scale + math.log(value)) / math.log(2))


@dataclass(frozen=True, slots=True)
class MagicEstimateResult:
    """Pure-state M2 estimate with a fixed-sample confidence interval.

    The Pauli fourth moment is estimated without bias; its logarithm need
    not be unbiased. The statistical interval excludes numerical and
    pre-existing MPS truncation errors.
    """

    num_qubits: int
    shots: int
    m2_sre: float
    m2_lower: float
    m2_upper: float
    confidence: float
    log_mean_pauli_fourth_moment: float


def _pauli_amplitude_cores(state, budget):
    # Hilbert-Schmidt normalized Pauli coefficients form a pure TT with
    # local dimension 4 and squared virtual bonds, not fourth-power bonds.
    sizes = [64 * a.shape[0] ** 2 * a.shape[2] ** 2 for a in state.cores]
    input_bytes = state_bytes(state.cores)
    require_bytes(
        3 * input_bytes + 3 * sum(sizes) + 12 * max(sizes) + 1024 * state.n_sites,
        budget,
        "Pauli-amplitude canonicalization",
    )
    normalized = MPSTrajectory(state.n_sites, budget, initial=state).sites
    paulis = (
        np.eye(2, dtype=np.complex128),
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.diag([1.0, -1.0]),
    )
    cores = []
    for a in normalized:
        left, _, right = a.shape
        core = np.empty((left**2, 4, right**2), dtype=np.complex128)
        conjugate = a.conj()
        for i, pauli in enumerate(paulis):
            core[:, i, :] = np.einsum(
                "lpr,mqs,qp->lmrs", a, conjugate, pauli, optimize=True
            ).reshape(left**2, right**2) / math.sqrt(2.0)
        cores.append(core)
    del normalized
    return TensorTrainState(cores).canonicalize().cores


def estimate_m2_mps(
    state: TensorTrainState,
    *,
    shots: int,
    seed: int | None = None,
    confidence: float = 0.95,
    max_memory_mb: float | None = None,
) -> MagicEstimateResult:
    """Sample the Pauli distribution p(P) = |<P>|² / 2**n of a pure MPS.

    The sampled variable |<P>|² lies in [0, 1], with mean equal to the
    normalized fourth moment 2**(-M2). A right-canonical Pauli-amplitude
    tensor train gives independent draws with log probabilities. Its
    storage is O(sum_i chi_left² * chi_right²), rather than the chi**8
    four-copy transfer environment of the exact contraction.

    Hoeffding's fixed-sample interval can be very broad for extensive
    magic; the number of shots needed for useful relative precision may
    still grow exponentially. This function does not change the exact
    semantics of audit_quantum_magic or accept mixed-state purifications.
    """
    if not isinstance(state, TensorTrainState) or any(d != 2 for d in state.phys_dims):
        raise ValidationError("Magic estimation requires a pure qubit TensorTrainState.")
    shots = integer(shots, "shots", 1)
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValidationError("confidence must be strictly between zero and one.")
    budget = budget_bytes(max_memory_mb)
    cores = _pauli_amplitude_cores(state, budget)
    n = state.n_sites
    rank = max(max(a.shape[0], a.shape[2]) for a in cores)
    per_shot = 256 * rank + 256
    available = budget - state_bytes(state.cores) - state_bytes(cores) - 512 * n
    if available < per_shot:
        raise ResourceError("Pauli-amplitude sampling workspace exceeds memory.")
    capacity = min(shots, available // per_shot)
    rng = np.random.default_rng(seed)
    # Normalize the first boundary to suppress floating-point scale drift.
    norm = float(np.linalg.norm(cores[0]))
    if not math.isfinite(norm) or norm <= 0:
        raise NumericalError("Invalid Pauli-amplitude normalization.")
    cores[0] /= norm
    log_sum = -math.inf
    n_log2 = n * math.log(2.0)
    for start in range(0, shots, capacity):
        size = min(capacity, shots - start)
        prefix = np.ones((size, 1), dtype=np.complex128)
        log_p = np.zeros(size)
        rows = np.arange(size)
        for a in cores:
            candidates = (prefix @ a.reshape(a.shape[0], -1)).reshape(size, 4, a.shape[2])
            probs = np.sum(np.abs(candidates) ** 2, axis=2)
            total = probs.sum(axis=1)
            if not np.all(np.isfinite(total) & (total > 0)):
                raise NumericalError("Invalid conditional Pauli probability.")
            cdf = np.cumsum(probs, axis=1)
            draw = np.minimum(rng.random(size) * total, np.nextafter(total, 0.0))
            index = np.sum(draw[:, None] >= cdf, axis=1)
            selected = probs[rows, index]
            if not np.all(selected > 0):
                raise NumericalError("Selected a zero-probability Pauli component.")
            log_p += np.log(selected) - np.log(total)
            prefix = candidates[rows, index] / np.sqrt(selected[:, None])
        # Recover |<P>|² from its normalized Born probability in log space.
        # Overshoots above one can only arise from floating-point roundoff.
        log_values = np.minimum(log_p + n_log2, 0.0)
        log_sum = float(np.logaddexp(log_sum, np.logaddexp.reduce(log_values)))
    log_mean = min(0.0, log_sum - math.log(shots))
    mean = math.exp(log_mean)
    radius = math.sqrt((math.log(2.0) - math.log1p(-confidence)) / (2.0 * shots))
    lo, hi = max(0.0, mean - radius), min(1.0, mean + radius)
    log2 = math.log(2.0)
    # The identity Pauli term alone implies M2 <= n.
    lower = min(float(n), max(0.0, -math.log(hi) / log2))
    upper = float(n) if lo == 0 else min(float(n), -math.log(lo) / log2)
    return MagicEstimateResult(
        n, shots, min(float(n), -log_mean / log2), lower, upper, confidence, log_mean
    )


def audit_quantum_magic(
    state_or_rho: np.ndarray | TensorTrainState,
    *,
    max_memory_mb: float | None = None,
) -> MagicAuditResult:
    """Audit magic directly on a qubit MPS or an explicit dense quantum state."""
    budget = budget_bytes(max_memory_mb)
    if isinstance(state_or_rho, TensorTrainState):
        n_qubits = state_or_rho.n_sites
        m2 = _exact_m2_mps(state_or_rho, budget)
    else:
        shape = np.shape(state_or_rho)
        if len(shape) not in (1, 2) or not all(shape):
            raise ValidationError("Magic audit requires a statevector or density matrix.")
        require_bytes(128 * int(np.prod(shape, dtype=object)), budget, "Dense magic audit")
        arr = np.asarray(state_or_rho, dtype=np.complex128)
        dim = arr.shape[0]
        m2 = exact_m2_pure_fwht(arr) if arr.ndim == 1 else exact_m2_mixed_fwht(arr)
        n_qubits = dim.bit_length() - 1
    ceiling = float(n_qubits * np.log2(1.5))
    return MagicAuditResult(
        num_qubits=n_qubits,
        m2_sre=m2,
        product_magic_ceiling=ceiling,
        exceeds_product_magic_ceiling=m2 > ceiling,
        is_non_clifford=m2 > 1e-6,
    )


def pauli_operator_complexity(
    pauli_coeffs: np.ndarray, pauli_weights: np.ndarray
) -> dict[str, float]:
    """Kaneyasu-Hasegawa (arXiv:2508.11969) entanglement W(O), magic S_4(O) & total R_4(O)."""
    p = np.abs(np.asarray(pauli_coeffs, dtype=np.complex128)) ** 2
    p = p / max(float(np.sum(p)), 1e-15)
    w_arr = np.asarray(pauli_weights, dtype=np.float64)
    nz = p[p > 1e-15]
    w_ent = float(np.sum(p * w_arr))
    s4_mag = float(-np.sum(nz * (np.log(nz) / np.log(4.0))))
    return {"W_entanglement": w_ent, "S4_magic": s4_mag, "R4_total": w_ent + s4_mag}


class FeedbackQRCAndTDQELM:
    """Mixed-field Ising reservoir with dense or MPS evolution and local readout.

    The MPS representation uses a symmetric product formula for the commuting
    X/XX and Z groups. Its unitary approximation bound and most recent
    per-trajectory truncation diagnostic are exposed separately.
    """

    def __init__(
        self,
        num_qubits: int,
        *,
        j_coupling: float,
        hx: float,
        hz: float,
        dt: float,
        a_in: float,
        a_fb: float,
        backend: str = "auto",
        max_memory_mb: float | None = None,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float | None = 1e-12,
        factorization_device: str = "cpu",
        trotter_steps: int | None = None,
        max_trotter_error: float = 0.02,
    ) -> None:
        self.num_qubits = integer(num_qubits, "num_qubits", 1)
        self._budget = budget_bytes(max_memory_mb)
        require_bytes(1024 * self.num_qubits, self._budget, "Reservoir site metadata")
        self.a_in, self.a_fb = float(a_in), float(a_fb)
        j, x, z, time = map(float, (j_coupling, hx, hz, dt))
        if not all(math.isfinite(v) for v in (j, x, z, time, self.a_in, self.a_fb)):
            raise ValidationError("Reservoir coefficients and evolution time must be finite.")
        if backend not in ("auto", "dense", "mps"):
            raise ValidationError("backend must be auto, dense or mps.")
        self.factorization_device = factorization_device
        self.max_bond_dimension = (
            None
            if max_bond_dimension is None
            else integer(max_bond_dimension, "max_bond_dimension", 1)
        )
        _, self.max_discarded_weight = _validate_mps_truncation_params(1, max_discarded_weight)
        fits = dense_fits(2 * self.num_qubits, self._budget, copies=16)
        requires_mps = (
            trotter_steps is not None
            or max_bond_dimension is not None
            or factorization_device != "cpu"
        )
        if backend == "dense" and requires_mps:
            raise ValidationError("Tensor-network controls require an MPS reservoir.")
        self.backend = (
            "mps"
            if backend == "mps" or (backend == "auto" and (requires_mps or not fits))
            else "dense"
        )
        self.last_discarded_weight = 0.0
        self.readout_weight: np.ndarray | None = None
        self.u_res: np.ndarray | None = None
        self.trotter_steps = 0
        self.trotter_error_bound = 0.0
        if self.backend == "dense":
            if not fits:
                raise ResourceError("Dense reservoir unitary exceeds memory; use backend='mps'.")
            self.u_res = self._build_mfim_unitary(self.num_qubits, j, x, z, time)
        else:
            # A=sum(hx X + J XX), B=sum(hz Z); only overlapping terms contribute
            # to nested commutators. Bound both by repeated ||[P,Q]|| <= 2||P||||Q||.
            n = self.num_qubits
            edges = n - 1
            aj, ax, az = abs(j), abs(x), abs(z)
            try:
                aab = (
                    4
                    * az
                    * (
                        n * ax**2
                        + 2 * edges * ax * aj
                        + 2 * aj * (2 * edges * ax + (edges + 2 * max(0, edges - 1)) * aj)
                    )
                )
                bba = 4 * az**2 * (n * ax + 4 * edges * aj)
                # Conservative Strang bound (larger than the 1/12,1/24 coefficients).
                bound = abs(time) ** 3 * (aab + bba) / 6
            except OverflowError as exc:
                raise ResourceError("Reservoir product-formula error bound overflowed.") from exc
            target = float(max_trotter_error)
            if not math.isfinite(target) or not 0 < target <= 2:
                raise ValidationError("max_trotter_error must be in (0,2].")
            if not math.isfinite(bound):
                raise ResourceError("Reservoir product-formula error bound overflowed.")
            try:
                steps = (
                    max(1, math.ceil(math.sqrt(bound) / math.sqrt(target)))
                    if trotter_steps is None
                    else integer(trotter_steps, "trotter_steps", 1)
                )
                self.trotter_steps = steps
                self.trotter_error_bound = min(2.0, (bound / steps) / steps)
                delta = time / steps
            except OverflowError as exc:
                raise ResourceError(
                    "Reservoir step count is not numerically representable."
                ) from exc
            self._x_gate = self._rotation(_FIXED["x"], x * delta)
            self._xx_gate = self._rotation(np.kron(_FIXED["x"], _FIXED["x"]), j * delta)
            self._z_half = self._rotation(_FIXED["z"], z * delta / 2)
            self._z_full = self._rotation(_FIXED["z"], z * delta)
            self._active = (x != 0 and delta != 0, j != 0 and delta != 0, z != 0 and delta != 0)

    @staticmethod
    def _rotation(pauli, angle):
        return np.cos(angle) * np.eye(len(pauli), dtype=complex) - 1j * np.sin(angle) * pauli

    @staticmethod
    def _build_mfim_unitary(n: int, j_c: float, hx: float, hz: float, dt: float) -> np.ndarray:
        # Only called after dense admission. Fill the Ising matrix by bit
        # transitions, not by allocating a global Kronecker product per term.
        dim = 1 << n
        indices = np.arange(dim, dtype=np.intp)
        h = np.zeros((dim, dim), dtype=complex)
        diagonal = np.zeros(dim)
        for q in range(n):
            mask = 1 << (n - 1 - q)
            diagonal += hz * (1.0 - 2.0 * ((indices & mask) != 0))
            h[indices, indices ^ mask] += hx
            if q + 1 < n:
                h[indices, indices ^ (mask | (mask >> 1))] += j_c
        h[indices, indices] += diagonal
        return expm(-1j * h * dt)

    def _encode_ry_product(self, angles: np.ndarray) -> np.ndarray:
        """Prepare batch (B, n) -> (B, 2^n) product states."""
        ang = np.asarray(angles, dtype=np.float64)
        bsz = ang.shape[0]
        state = np.stack([np.cos(0.5 * ang[:, 0]), np.sin(0.5 * ang[:, 0])], axis=-1)
        for q in range(1, self.num_qubits):
            qs = np.stack([np.cos(0.5 * ang[:, q]), np.sin(0.5 * ang[:, q])], axis=-1)
            state = (state[:, :, None] * qs[:, None, :]).reshape(bsz, -1)
        return state.astype(np.complex128)

    def _measure_z_and_zz(self, state: np.ndarray) -> np.ndarray:
        """Extract local <Z_i> and nearest-neighbor <Z_i Z_{i+1}> features: (B, 2n - 1)."""
        bsz = state.shape[0]
        probs = (state.real**2 + state.imag**2).reshape(bsz, *([2] * self.num_qubits))
        feats: list[np.ndarray] = []
        for q in range(self.num_qubits):
            axes = tuple(i + 1 for i in range(self.num_qubits) if i != q)
            p0 = np.take(probs, 0, axis=q + 1).sum(
                axis=tuple(a - (1 if a > q + 1 else 0) for a in axes)
            )
            feats.append(2.0 * p0 - 1.0)
        for q in range(self.num_qubits - 1):
            p00 = np.take(np.take(probs, 0, axis=q + 1), 0, axis=q + 1)
            p11 = np.take(np.take(probs, 1, axis=q + 1), 1, axis=q + 1)
            p_same = p00 + p11
            if p_same.ndim > 1:
                p_same = p_same.sum(axis=tuple(range(1, p_same.ndim)))
            feats.append(2.0 * p_same - 1.0)
        return np.stack(feats, axis=-1)

    def _mps_features(self, angles, budget):
        n = self.num_qubits
        initial = TensorTrainState(
            [
                np.array([np.cos(angle / 2), np.sin(angle / 2)], dtype=complex).reshape(1, 2, 1)
                for angle in angles
            ]
        )
        work = MPSTrajectory(
            n,
            budget,
            initial=initial,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        use_x, use_xx, use_z = self._active
        if use_z:
            for q in range(n):
                work.apply((q,), self._z_half)
        for step in range(self.trotter_steps):
            if use_x:
                for q in range(n):
                    work.apply((q,), self._x_gate)
            if use_xx:
                for q in range(n - 1):
                    work.apply((q, q + 1), self._xx_gate)
            if use_z:
                gate = self._z_half if step == self.trotter_steps - 1 else self._z_full
                for q in range(n):
                    work.apply((q,), gate)
        words = [((q, "Z"),) for q in range(n)]
        words.extend(((q, "Z"), (q + 1, "Z")) for q in range(n - 1))
        available = budget - state_bytes(work.sites)
        peak = 256 * max(a.size + a.shape[0] ** 2 + a.shape[-1] ** 2 for a in work.sites)
        require_bytes(peak + 512 * len(words), available, "Reservoir local Pauli readout")
        result, _ = read_words(work.sites, range(n), words, available - peak)
        return np.array([result[word] for word in words]), work.discarded_weight

    def _features(self, angles, budget):
        batch = len(angles)
        result = np.empty((batch, 2 * self.num_qubits - 1))
        budget -= result.nbytes + angles.nbytes
        if budget <= 0:
            raise ResourceError("Reservoir input and feature output exceed memory.")
        if not np.isfinite(angles).all():
            raise ValidationError("Reservoir encoded angles must be finite.")
        loss = 0.0
        if self.backend == "dense":
            budget -= self.u_res.nbytes
            if not dense_fits(self.num_qubits, budget, copies=8):
                raise ResourceError("Dense reservoir trajectory exceeds memory.")
            chunk = max(1, budget // (128 * (1 << self.num_qubits)))
            for start in range(0, batch, chunk):
                stop = min(start + chunk, batch)
                psi = self._encode_ry_product(angles[start:stop]) @ self.u_res.T
                result[start:stop] = self._measure_z_and_zz(psi)
        else:
            with mps_factorization_device(self.factorization_device):
                for i, row in enumerate(angles):
                    result[i], discarded = self._mps_features(row, budget)
                    loss = max(loss, discarded)
        return result, loss

    def _readout_budget(self):
        return self._budget - (0 if self.readout_weight is None else self.readout_weight.nbytes)

    def extract_parallel_td_qelm(self, windows: np.ndarray) -> np.ndarray:
        """Encode each supplied window and measure local Z and adjacent ZZ."""
        shape = np.shape(windows)
        if len(shape) != 2 or shape[1] != self.num_qubits:
            raise ValidationError("Reservoir windows must have shape (batch,num_qubits).")
        budget = self._readout_budget()
        require_bytes(64 * math.prod(shape), budget, "Reservoir windows")
        result, loss = self._features(self.a_in * np.asarray(windows, dtype=float), budget)
        self.last_discarded_weight = loss
        return result

    def extract_feedback_qrc(self, seq_batch: np.ndarray) -> np.ndarray:
        """Measurement-feedback QRC: (batch,time,n) -> (batch,time,2n-1)."""
        shape = np.shape(seq_batch)
        if len(shape) != 3 or shape[2] != self.num_qubits:
            raise ValidationError("Reservoir sequence must have shape (batch,time,num_qubits).")
        budget = self._readout_budget()
        require_bytes(64 * math.prod(shape), budget, "Reservoir sequence and features")
        seq = np.asarray(seq_batch, dtype=float)
        if not np.isfinite(seq).all():
            raise ValidationError("Reservoir sequence must be finite.")
        bsz, steps, _ = shape
        z_prev = np.zeros((bsz, self.num_qubits))
        output = np.empty((bsz, steps, 2 * self.num_qubits - 1))
        workspace = budget - seq.nbytes - output.nbytes - z_prev.nbytes
        total_loss = 0.0
        for t in range(steps):
            features, loss = self._features(self.a_in * seq[:, t] + self.a_fb * z_prev, workspace)
            output[:, t] = features
            z_prev = output[:, t, : self.num_qubits]
            total_loss = max(total_loss, loss)
        self.last_discarded_weight = total_loss
        return output

    def fit_ridge(self, features: np.ndarray, targets: np.ndarray, lam: float) -> np.ndarray:
        """Fit an unpenalized intercept with a memory-admitted primal/dual ridge solve."""
        shape, target_shape = np.shape(features), np.shape(targets)
        if (
            len(shape) != 2
            or not all(shape)
            or len(target_shape) not in (1, 2)
            or target_shape[0] != shape[0]
            or not all(target_shape)
            or not np.isfinite(lam)
            or lam < 0
        ):
            raise ValidationError(
                "Ridge requires aligned nonempty matrices and finite nonnegative lam."
            )
        bsz, dim = shape
        outputs = 1 if len(target_shape) == 1 else target_shape[1]
        resident = 0 if self.u_res is None else self.u_res.nbytes
        require_bytes(
            resident + 128 * (bsz * dim + bsz * outputs + dim * outputs + min(bsz, dim) ** 2),
            self._readout_budget(),
            "Reservoir ridge workspace",
        )
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float).reshape(bsz, outputs)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValidationError("Ridge data must be finite.")
        x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x - x_mean, y - y_mean
        if lam == 0:
            w = np.linalg.lstsq(xc, yc, rcond=None)[0]
        elif dim <= bsz:
            gram = xc.T @ xc
            gram.flat[:: dim + 1] += lam
            w = np.linalg.solve(gram, xc.T @ yc)
        else:
            gram = xc @ xc.T
            gram.flat[:: bsz + 1] += lam
            w = xc.T @ np.linalg.solve(gram, yc)
        self.readout_weight = np.vstack((w, y_mean - x_mean @ w))
        return self.readout_weight

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.readout_weight is None:
            raise RuntimeError("Call fit_ridge() before predict().")
        shape = np.shape(features)
        if len(shape) != 2 or shape[1] + 1 != self.readout_weight.shape[0]:
            raise ValidationError("Prediction features must match the fitted readout.")
        resident = 0 if self.u_res is None else self.u_res.nbytes
        require_bytes(
            resident + 32 * shape[0] * (shape[1] + self.readout_weight.shape[1]),
            self._readout_budget(),
            "Reservoir prediction workspace",
        )
        x = np.asarray(features, dtype=float)
        if not np.isfinite(x).all():
            raise ValidationError("Prediction features must be finite.")
        return x @ self.readout_weight[:-1] + self.readout_weight[-1]

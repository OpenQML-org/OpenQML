"""Backprop-Free Quantum Equilibrium Propagation (QEP) & MIPT/Anyonic/Hodge Memory.

Implements:
1. Backprop-Free Quantum Equilibrium Propagation (QEP) via Hellmann-Feynman static
   susceptibility symmetry, extracting ALL M_train Hamiltonian gradients simultaneously
   from free and positively/negatively nudged equilibrium preparations, supporting both
   zero-temperature ground states and finite-temperature Gibbs thermal states
   (Massar & Mognetti, Quantum Studies 2025, arXiv:2405.08467;
    Gandotra, Noachtar & Clerk, Oct 2026, arXiv:2610.35585).
2. Measurement-Induced Phase Transition (MIPT) Adaptive Monitored Memory (MINN)
   with bipartite entanglement entropy tracking across monitoring rate p
   (Argyle et al., Mar 2026, arXiv:2603.19200; He & Brun, Jul 2026, arXiv:2511.21866).
3. Fractional-Statistics Anyonic Quantum Kernel (Zhang et al., Jun 2026, arXiv:2606.16090)
   and Quantum Topological Data Encoding (QTDE) Simplicial Hodge-Laplacian spectral
   features (Wesolowski et al., Jul 2026, arXiv:2607.13847).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ResourceError, ValidationError
from ..ir.core import integer
from ..sim._mps import (
    _mps_add,
    _mps_local_matrix_element,
    _validate_mps_truncation_params,
    mps_factorization_device,
)
from ..sim._mps_trajectory import MPSTrajectory, dense_fits
from ..sim.tensor_train import (
    TensorTrainOperator,
    TensorTrainState,
    tt_apply_mpo,
    tt_canonicalize,
    tt_dmrg_ground_state,
    tt_inner,
)
from ._state_workspace import budget_bytes, require_bytes

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_single_site(op: np.ndarray, site: int, n_qubits: int) -> np.ndarray:
    ops = [_I2] * n_qubits
    ops[site] = op
    out = ops[0]
    for m in ops[1:]:
        out = np.kron(out, m)
    return out


@dataclass(frozen=True, slots=True)
class QEPStepResult:
    """Result of one backprop-free Quantum Equilibrium Propagation gradient step."""

    loss: float
    y_pred: np.ndarray
    qep_grad: np.ndarray
    num_equilibrium_preps: int
    equilibrium_backend: str = "dense"
    max_equilibrium_residual: float = 0.0


@dataclass(frozen=True, slots=True)
class MIPTMergeResult:
    """Result of adaptive monitored MIPT quantum memory trajectory."""

    final_state: np.ndarray | TensorTrainState
    measurement_records: np.ndarray
    bipartite_entropy: float
    monitoring_rate: float
    forgetting_rate: float
    backend: str = "dense"
    discarded_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class QTDEHodgeResult:
    """Result of simplicial Hodge-Laplacian Quantum Topological Data Encoding."""

    characteristic_features: np.ndarray
    betti_number: int
    harmonic_weight: float
    eigenvalues: np.ndarray


class QuantumEquilibriumPropTrainer:
    """Equilibrium propagation for a transverse-field Ising chain.

    The ground-state route uses a bond-three MPO and the shared two-site
    variational DMRG solver when dense diagonalization is not admitted.
    Exact finite-temperature Gibbs expectations retain the dense route.
    """

    def __init__(
        self,
        n_qubits: int,
        input_sites: Sequence[int],
        output_sites: Sequence[int],
        coupling_j: float,
        temperature: float,
        seed: int | None = None,
        *,
        backend: str = "auto",
        max_memory_mb: float | None = None,
        max_bond_dimension: int | None = None,
        dmrg_sweeps: int = 8,
        dmrg_tolerance: float = 1e-10,
        dmrg_cutoff: float = 1e-14,
        max_equilibrium_residual: float | None = None,
    ) -> None:
        self.n_qubits = integer(n_qubits, "n_qubits", 1)
        self._budget = budget_bytes(max_memory_mb)
        require_bytes(4096 * self.n_qubits, self._budget, "QEP Hamiltonian and site metadata")
        self.input_sites = self._sites(input_sites)
        self.output_sites = self._sites(output_sites)
        inputs = set(self.input_sites)
        self.train_sites = tuple(i for i in range(self.n_qubits) if i not in inputs)
        self.temperature = float(temperature)
        self.coupling_j = float(coupling_j)
        if (
            not np.isfinite(self.temperature)
            or self.temperature < 0
            or not np.isfinite(self.coupling_j)
        ):
            raise ValidationError(
                "Temperature must be finite and nonnegative; coupling must be finite."
            )
        if backend not in ("auto", "dense", "mps"):
            raise ValidationError("backend must be auto, dense or mps.")
        if self.temperature > 0 and (backend == "mps" or max_bond_dimension is not None):
            raise ValidationError(
                "MPS equilibrium is a ground-state solver, not an exact Gibbs solver."
            )
        fits = self._dense_fits(16)
        self.backend = (
            "mps"
            if (
                backend == "mps"
                or (
                    backend == "auto"
                    and self.temperature == 0
                    and (not fits or max_bond_dimension is not None)
                )
            )
            and self.n_qubits > 1
            else "dense"
        )
        if self.backend == "dense" and not fits:
            raise ResourceError(
                "Exact dense QEP equilibrium exceeds memory; "
                "positive-temperature Gibbs states cannot use DMRG."
            )
        if backend == "dense" and max_bond_dimension is not None:
            raise ValidationError("max_bond_dimension is a DMRG control.")
        self.dmrg_sweeps = integer(dmrg_sweeps, "dmrg_sweeps", 1)
        self.dmrg_tolerance = float(dmrg_tolerance)
        self.dmrg_cutoff = float(dmrg_cutoff)
        self.max_equilibrium_residual = (
            None if max_equilibrium_residual is None else float(max_equilibrium_residual)
        )
        if (
            not np.isfinite(self.dmrg_tolerance)
            or self.dmrg_tolerance < 0
            or not np.isfinite(self.dmrg_cutoff)
            or self.dmrg_cutoff < 0
            or (
                self.max_equilibrium_residual is not None
                and (
                    not np.isfinite(self.max_equilibrium_residual)
                    or self.max_equilibrium_residual < 0
                )
            )
        ):
            raise ValidationError("DMRG tolerances must be finite and nonnegative.")
        # Conservative cap for all cores/environments plus the matrix-free
        # two-site Lanczos vectors and H|psi> residual contractions.
        available = self._budget - 4096 * self.n_qubits
        capacity = math.isqrt(max(0, available) // (4096 * (self.n_qubits + 8)))
        requested = (
            None
            if max_bond_dimension is None
            else integer(max_bond_dimension, "max_bond_dimension", 1)
        )
        if self.backend == "mps" and (
            capacity < 1 or (requested is not None and requested > capacity)
        ):
            raise ResourceError("QEP DMRG bond workspace exceeds memory.")
        self.max_bond_dimension = max(1, capacity) if requested is None else requested
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-0.4, 0.4, size=len(self.train_sites))
        # Reuse a deterministic initial product state across the free and
        # nudged solves so initialization noise cannot dominate the derivative.
        self._initial_mps = (
            TensorTrainState(
                [
                    (v / np.linalg.norm(v)).reshape(1, 2, 1)
                    for v in rng.normal(size=(self.n_qubits, 2))
                    + 1j * rng.normal(size=(self.n_qubits, 2))
                ]
            )
            if self.backend == "mps"
            else None
        )

    def _sites(self, values):
        sites = tuple(integer(q, "site", 0) for q in values)
        if len(set(sites)) != len(sites) or any(q >= self.n_qubits for q in sites):
            raise ValidationError("Sites must be distinct and within the qubit register.")
        return sites

    def _dense_fits(self, copies):
        return dense_fits(2 * self.n_qubits, self._budget, copies=copies)

    def _dense_operators(self, op, sites):
        if not self._dense_fits(max(1, len(sites)) + 2):
            raise ResourceError(
                "Dense QEP observables exceed memory; use the local equilibrium path."
            )
        return [_kron_single_site(op, j, self.n_qubits) for j in sites]

    @property
    def O_train(self):
        return self._dense_operators(_X, self.train_sites)

    @property
    def O_out(self):
        return self._dense_operators(_X, self.output_sites)

    @property
    def X_in(self):
        return self._dense_operators(_Z, self.input_sites)

    @property
    def H_int(self):
        return self.build_hamiltonian(
            np.zeros(len(self.input_sites)), np.zeros(len(self.train_sites))
        )

    def build_mpo(
        self,
        x: np.ndarray,
        theta: np.ndarray | None = None,
        beta: float = 0.0,
        err: np.ndarray | None = None,
    ) -> TensorTrainOperator:
        """Build the nearest-neighbor Ising Hamiltonian in O(n) MPO storage."""
        x = np.asarray(x, dtype=float)
        th = self.theta if theta is None else np.asarray(theta, dtype=float)
        if (
            x.shape != (len(self.input_sites),)
            or th.shape != (len(self.train_sites),)
            or not np.isfinite(x).all()
            or not np.isfinite(th).all()
            or not np.isfinite(beta)
        ):
            raise ValidationError("QEP fields must be finite and match the declared sites.")
        z_fields = np.zeros(self.n_qubits)
        x_fields = np.zeros(self.n_qubits)
        z_fields[list(self.input_sites)] = x
        x_fields[list(self.train_sites)] = th
        if err is not None:
            error = np.asarray(err, dtype=float)
            if error.shape != (len(self.output_sites),) or not np.isfinite(error).all():
                raise ValidationError("QEP error must match output sites and be finite.")
            x_fields[list(self.output_sites)] += beta * error
        if not np.isfinite(x_fields).all():
            raise ValidationError("QEP nudged fields overflowed.")
        cores = []
        for site, (z, field) in enumerate(zip(z_fields, x_fields, strict=True)):
            # Transfer automaton: not started -> active ZZ bond -> finished,
            # plus a direct transition for the local X/Z field.
            w = np.zeros((3, 2, 2, 3), dtype=complex)
            w[0, :, :, 0] = w[2, :, :, 2] = _I2
            w[0, :, :, 1] = -self.coupling_j * _Z
            w[1, :, :, 2] = _Z
            w[0, :, :, 2] = z * _Z + field * _X
            if site == 0:
                w = w[:1]
            if site == self.n_qubits - 1:
                w = w[..., 2:3]
            cores.append(np.ascontiguousarray(w))
        return TensorTrainOperator(cores)

    def build_hamiltonian(
        self,
        x: np.ndarray,
        theta: np.ndarray | None = None,
        beta: float = 0.0,
        err: np.ndarray | None = None,
    ) -> np.ndarray:
        """Explicit dense Hamiltonian export, guarded independently of the solver."""
        if not self._dense_fits(8):
            raise ResourceError("Dense QEP Hamiltonian exceeds memory; use build_mpo().")
        return self.build_mpo(x, theta, beta, err).to_dense()

    def equilibrium_expectations(self, H: np.ndarray, ops: Sequence[np.ndarray]) -> np.ndarray:
        """Exact small-system expectation for explicitly supplied dense operators."""
        if not self._dense_fits(8 + len(ops)):
            raise ResourceError("Dense QEP expectation exceeds memory.")
        evals, evecs = np.linalg.eigh(H)
        if self.temperature == 0:
            psi = evecs[:, 0]
            return np.array([np.vdot(psi, op @ psi).real for op in ops])
        weights = np.exp(-(evals - evals[0]) / self.temperature)
        weights /= weights.sum()
        return np.array(
            [np.dot(weights, np.sum(evecs.conj() * (op @ evecs), axis=0).real) for op in ops]
        )

    def _local_equilibrium(self, hamiltonian, sites):
        if self.backend == "dense":
            energies, vectors = np.linalg.eigh(hamiltonian.to_dense())
            if self.temperature == 0:
                vectors = vectors[:, :1]
                weights = np.ones(1)
            else:
                weights = np.exp(-(energies - energies[0]) / self.temperature)
                weights /= weights.sum()
            result = []
            for q in sites:
                view = vectors.reshape(1 << q, 2, 1 << (self.n_qubits - 1 - q), -1)
                local_x = 2 * np.sum(view[:, 0].conj() * view[:, 1], axis=(0, 1)).real
                result.append(float(weights @ local_x))
            return np.asarray(result), 0.0
        ground = tt_dmrg_ground_state(
            hamiltonian,
            max_bond=self.max_bond_dimension,
            sweeps=self.dmrg_sweeps,
            tol=self.dmrg_tolerance,
            cutoff=self.dmrg_cutoff,
            initial_state=TensorTrainState([c.copy() for c in self._initial_mps.cores]),
        )
        psi = ground.state
        hpsi = tt_apply_mpo(hamiltonian, psi)
        energy = tt_inner(psi, hpsi).real
        # Compute ||(H-E)|psi>|| by canonicalizing its direct-sum MPS.
        # Subtracting <H^2>-<H>^2 loses all precision for extensive energies.
        residual_sites = _mps_add(hpsi.cores, [-energy * psi.cores[0], *psi.cores[1:]])
        residual_state = tt_canonicalize(TensorTrainState(residual_sites), center=0)
        residual = float(np.linalg.norm(residual_state.cores[0]))
        if not np.isfinite(residual) or (
            self.max_equilibrium_residual is not None and residual > self.max_equilibrium_residual
        ):
            raise ResourceError("Variational QEP equilibrium did not meet the requested residual.")
        result = np.array(
            [_mps_local_matrix_element(psi.cores, psi.cores, (q,), _X).real for q in sites]
        )
        return result, residual

    def qep_gradient(
        self,
        x: np.ndarray,
        y_target: np.ndarray,
        *,
        beta: float,
        symmetric: bool = True,
    ) -> QEPStepResult:
        """Estimate gradients by free/nudged equilibrium preparations."""
        if not np.isfinite(beta) or beta <= 0:
            raise ValidationError("beta must be finite and positive.")
        y_target = np.asarray(y_target, dtype=float)
        if y_target.shape != (len(self.output_sites),) or not np.isfinite(y_target).all():
            raise ValidationError("QEP target must be finite and match output sites.")
        sites = self.output_sites if symmetric else (*self.output_sites, *self.train_sites)
        free, residual = self._local_equilibrium(self.build_mpo(x), sites)
        y_pred = free[: len(self.output_sites)]
        err = y_pred - y_target
        plus, plus_res = self._local_equilibrium(
            self.build_mpo(x, beta=beta, err=err), self.train_sites
        )
        if symmetric:
            minus, minus_res = self._local_equilibrium(
                self.build_mpo(x, beta=-beta, err=err), self.train_sites
            )
            grad = (plus - minus) / (2 * beta)
            n_preps = 3  # free, positively nudged, negatively nudged
        else:
            minus_res = residual
            grad = (plus - free[len(self.output_sites) :]) / beta
            n_preps = 2
        return QEPStepResult(
            loss=0.5 * float(err @ err),
            y_pred=y_pred,
            qep_grad=grad,
            num_equilibrium_preps=n_preps,
            equilibrium_backend=self.backend,
            max_equilibrium_residual=max(residual, plus_res, minus_res),
        )

    def train_step(
        self,
        x: np.ndarray,
        y_target: np.ndarray,
        *,
        lr: float,
        beta: float,
    ) -> QEPStepResult:
        res = self.qep_gradient(x, y_target, beta=beta, symmetric=True)
        self.theta = self.theta - lr * res.qep_grad
        return res


def bipartite_von_neumann_entropy(
    state: np.ndarray | TensorTrainState,
    n_qubits: int,
    cut: int | None = None,
    *,
    max_memory_mb: float | None = None,
) -> float:
    """Compute Schmidt entropy in bits directly on dense or tensor-train input."""
    width = integer(n_qubits, "n_qubits", 1)
    k = width // 2 if cut is None else integer(cut, "cut", 0)
    if k > width:
        raise ValidationError("Entropy cut must lie within the register.")
    budget = budget_bytes(max_memory_mb)
    if isinstance(state, TensorTrainState):
        return MPSTrajectory(width, budget, initial=state).entropy(k)
    if not dense_fits(width, budget, copies=8):
        raise ResourceError("Dense entropy workspace exceeds memory; use an MPS.")
    psi = np.asarray(state, dtype=np.complex128)
    if psi.shape != (1 << width,) or not np.isfinite(psi).all():
        raise ValidationError("Entropy requires a finite statevector matching the register.")
    norm = float(np.linalg.norm(psi))
    if not np.isfinite(norm) or norm <= 0:
        raise ValidationError("Entropy requires a finite nonzero state.")
    if k in (0, width):
        return 0.0
    svals = np.linalg.svd((psi / norm).reshape(1 << k, -1), compute_uv=False)
    probs = svals**2
    probs = probs[probs > 0]
    return max(0.0, -float(np.sum(probs * np.log2(probs))))


class MonitoredMIPTMemory:
    """Adaptive Measurement-Induced Phase Transition (MIPT / MINN) Quantum Memory.

    Interleaves measurement-conditioned unitary layers (Ry + Rzz) with mid-circuit
    projective Z-measurements at monitoring rate p_meas and optional measure-and-forget
    dephasing rate p_forget, tracking bipartite entanglement entropy across the
    volume-law to area-law phase transition.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int,
        p_meas: float,
        p_forget: float,
        seed: int | None = None,
        *,
        backend: str = "auto",
        max_memory_mb: float | None = None,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float | None = None,
        factorization_device: str = "cpu",
        adaptation_weights: np.ndarray | None = None,
    ) -> None:
        self.n_qubits = integer(n_qubits, "n_qubits", 1)
        self.depth = integer(depth, "depth", 0)
        self.p_meas = float(p_meas)
        self.p_forget = float(p_forget)
        if not 0 <= self.p_meas <= 1 or not 0 <= self.p_forget <= 1:
            raise ValidationError("Monitoring and forgetting rates must be probabilities.")
        if backend not in ("auto", "dense", "mps"):
            raise ValidationError("backend must be auto, dense or mps.")
        self.backend = backend
        self.max_bond_dimension = (
            None
            if max_bond_dimension is None
            else integer(max_bond_dimension, "max_bond_dimension", 1)
        )
        _, self.max_discarded_weight = _validate_mps_truncation_params(1, max_discarded_weight)
        if backend == "dense" and (
            self.max_bond_dimension is not None
            or max_discarded_weight is not None
            or factorization_device != "cpu"
        ):
            raise ValidationError("MPS controls require backend='auto' or 'mps'.")
        self.factorization_device = factorization_device
        self._budget = budget_bytes(max_memory_mb)
        # Dense feedback is retained for compatibility, but diagonal feedback can
        # be supplied as (depth, width) for linear memory and computation.
        expected = (self.depth, self.n_qubits, self.n_qubits)
        if adaptation_weights is None:
            weight_count = self.depth * self.n_qubits**2
        else:
            shape = np.shape(adaptation_weights)
            if shape not in (expected, expected[:2]):
                raise ValidationError(
                    "Adaptation weights must have shape (depth,n,n) or (depth,n)."
                )
            weight_count = int(np.prod(shape, dtype=object))
        require_bytes(
            16 * (weight_count + 4 * self.depth * self.n_qubits),
            self._budget,
            "Monitored MIPT parameters and records",
        )
        rng = np.random.default_rng(seed)
        self.base_theta = rng.uniform(0.6, 2.2, size=(self.depth, self.n_qubits))
        self.adapt_w = (
            rng.normal(0.0, 0.35, size=expected)
            if adaptation_weights is None
            else np.array(adaptation_weights, dtype=float, copy=True)
        )
        if not np.isfinite(self.adapt_w).all():
            raise ValidationError("Adaptation weights must be finite.")
        self.entangle_phi = rng.uniform(0.8, 1.5, size=(self.depth, self.n_qubits - 1))

    def _angles(self, layer, previous):
        weights = self.adapt_w[layer]
        return self.base_theta[layer] + (
            weights @ previous if weights.ndim == 2 else weights * previous
        )

    def _apply_ry(self, state: np.ndarray, qubit: int, angle: float) -> np.ndarray:
        c, s = np.cos(angle / 2.0), np.sin(angle / 2.0)
        psi = state.reshape((2,) * self.n_qubits)
        psi = np.moveaxis(psi, qubit, 0)
        out = np.empty_like(psi)
        out[0] = c * psi[0] - s * psi[1]
        out[1] = s * psi[0] + c * psi[1]
        return np.moveaxis(out, 0, qubit).reshape(-1)

    def _apply_rzz(self, state: np.ndarray, q0: int, q1: int, angle: float) -> np.ndarray:
        idx = np.arange(1 << self.n_qubits, dtype=np.intp)
        z0 = 1.0 - 2.0 * ((idx >> (self.n_qubits - 1 - q0)) & 1)
        z1 = 1.0 - 2.0 * ((idx >> (self.n_qubits - 1 - q1)) & 1)
        return state * np.exp(-0.5j * angle * (z0 * z1))

    def run_trajectory(
        self,
        initial_state: np.ndarray | TensorTrainState | None = None,
        seed: int | None = None,
        *,
        output: str = "auto",
    ) -> MIPTMergeResult:
        """Run one monitored pure-state trajectory without expanding a large MPS.

        Forgetting hides the classical record, not the sampled quantum outcome.
        Auto uses the dense reference when admitted; otherwise MPS. Explicit MPS
        output or input always uses the common tensor-network trajectory engine.
        """
        if output not in ("auto", "dense", "mps"):
            raise ValidationError("output must be auto, dense or mps.")
        resident = self.base_theta.nbytes + self.adapt_w.nbytes + self.entangle_phi.nbytes
        workspace = self._budget - resident - 16 * (self.depth + 4) * self.n_qubits
        fits = dense_fits(self.n_qubits, workspace, copies=8)
        use_mps = self.backend == "mps" or (
            self.backend == "auto"
            and (
                not fits
                or output == "mps"
                or isinstance(initial_state, TensorTrainState)
                or self.max_bond_dimension is not None
                or self.max_discarded_weight is not None
                or self.factorization_device != "cpu"
            )
        )
        if not use_mps and (
            not fits or isinstance(initial_state, TensorTrainState) or output == "mps"
        ):
            raise ResourceError(
                "Requested dense MIPT execution is incompatible with the state or budget."
            )
        if output == "dense" and not fits:
            raise ResourceError("Dense MIPT output exceeds memory; request output='mps'.")
        if use_mps:
            with mps_factorization_device(self.factorization_device):
                return self._run_mps(initial_state, seed, output, workspace)
        return self._run_dense(initial_state, seed)

    def _run_mps(self, initial_state, seed, output, workspace):
        rng = np.random.default_rng(seed)
        trajectory = MPSTrajectory(
            self.n_qubits,
            workspace,
            initial=initial_state,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        prev_rec = np.zeros(self.n_qubits)
        records = np.zeros((self.depth, self.n_qubits))
        for layer in range(self.depth):
            angles = self._angles(layer, prev_rec)
            for q, angle in enumerate(angles):
                c, s = np.cos(angle / 2), np.sin(angle / 2)
                trajectory.apply((q,), np.array([[c, -s], [s, c]], dtype=complex))
            for q, angle in enumerate(self.entangle_phi[layer]):
                gate = np.diag(np.exp(-0.5j * angle * np.array([1, -1, -1, 1])))
                trajectory.apply((q, q + 1), gate)
            rec = records[layer]
            for q in range(self.n_qubits):
                if rng.random() < self.p_meas:
                    outcome = trajectory.measure_z(q, rng.random())
                    if self.p_forget == 0 or rng.random() >= self.p_forget:
                        rec[q] = 1.0 if outcome == 0 else -1.0
            prev_rec = rec
        entropy = trajectory.entropy(self.n_qubits // 2)
        use_dense = output == "dense" or (
            output == "auto"
            and self.backend != "mps"
            and not isinstance(initial_state, TensorTrainState)
            and dense_fits(self.n_qubits, workspace, copies=8)
        )
        return MIPTMergeResult(
            final_state=trajectory.dense() if use_dense else trajectory.state(),
            measurement_records=records,
            bipartite_entropy=entropy,
            monitoring_rate=self.p_meas,
            forgetting_rate=self.p_forget,
            backend="mps",
            discarded_weight=trajectory.discarded_weight,
        )

    def _run_dense(self, initial_state, seed):
        rng = np.random.default_rng(seed)
        if initial_state is None:
            state = np.zeros(1 << self.n_qubits, dtype=np.complex128)
            state[0] = 1.0
        else:
            state = np.asarray(initial_state, dtype=np.complex128).copy()
            if state.shape != (1 << self.n_qubits,) or not np.isfinite(state).all():
                raise ValidationError("Initial state must be a finite qubit statevector.")
            norm = float(np.linalg.norm(state))
            if not np.isfinite(norm) or norm <= 0:
                raise ValidationError("Initial state must have finite nonzero norm.")
            state /= norm

        prev_rec = np.zeros(self.n_qubits, dtype=np.float64)
        all_records = np.zeros((self.depth, self.n_qubits), dtype=np.float64)
        idx = np.arange(1 << self.n_qubits, dtype=np.intp)

        for layer in range(self.depth):
            angles = self._angles(layer, prev_rec)
            for q in range(self.n_qubits):
                state = self._apply_ry(state, q, float(angles[q]))
            for q in range(self.n_qubits - 1):
                state = self._apply_rzz(state, q, q + 1, float(self.entangle_phi[layer, q]))

            rec = np.zeros(self.n_qubits, dtype=np.float64)
            for q in range(self.n_qubits):
                if rng.random() < self.p_meas:
                    bit = (idx >> (self.n_qubits - 1 - q)) & 1
                    p0 = float(np.sum(np.abs(state[bit == 0]) ** 2))
                    p1 = float(np.sum(np.abs(state[bit == 1]) ** 2))
                    outcome = 1.0 if rng.random() < p0 / (p0 + p1) else -1.0
                    mask = (bit == 0) if outcome > 0 else (bit == 1)
                    prob = p0 if outcome > 0 else p1
                    state = (state * mask) / np.sqrt(prob)
                    # Optional measure-and-forget dephasing
                    if self.p_forget > 0.0 and rng.random() < self.p_forget:
                        rec[q] = 0.0
                    else:
                        rec[q] = outcome
            all_records[layer] = rec
            prev_rec = rec

        ent = bipartite_von_neumann_entropy(state, self.n_qubits)
        return MIPTMergeResult(
            final_state=state,
            measurement_records=all_records,
            bipartite_entropy=ent,
            monitoring_rate=self.p_meas,
            forgetting_rate=self.p_forget,
        )


def _inversion_count(perm: tuple[int, ...]) -> int:
    return sum(perm[i] > perm[j] for i in range(len(perm)) for j in range(i + 1, len(perm)))


def anyonic_quantum_kernel_entry(
    u_i: np.ndarray,
    u_j: np.ndarray,
    modes: Sequence[int],
    exchange_phase: float,
) -> float:
    """Fractional-statistics N-particle anyonic quantum kernel K_phi(x_i, x_j).

    exchange_phase = 0      -> bosonic permanent interference
    0 < exchange_phase < pi -> anyonic fractional-statistics immanant interference
    exchange_phase = pi     -> fermionic determinant interference
    (Zhang et al., arXiv:2606.16090).
    """
    M_full = np.asarray(u_i, dtype=np.complex128).conj().T @ np.asarray(u_j, dtype=np.complex128)
    idx = list(modes)
    M = M_full[np.ix_(idx, idx)]
    n = len(idx)
    amp = 0.0 + 0.0j
    for sigma in itertools.permutations(range(n)):
        phase = np.exp(-1j * exchange_phase * _inversion_count(sigma))
        prod = 1.0 + 0.0j
        for k in range(n):
            prod *= M[k, sigma[k]]
        amp += phase * prod
    return float(np.abs(amp) ** 2)


def qtde_hodge_laplacian_features(
    hodge_laplacian: np.ndarray,
    times: Sequence[float],
    probe_state: np.ndarray | None = None,
    zero_tol: float = 1e-8,
) -> QTDEHodgeResult:
    """Quantum Topological Data Encoding (QTDE) via simplicial Hodge Laplacian L_k.

    Computes chi_k(t) = <s | exp(-i L_k t) | s>; the time-stationary weight isolates
    the harmonic kernel ker(L_k) whose dimension is the k-th Betti number beta_k
    (Wesolowski et al., arXiv:2607.13847).
    """
    L_k = np.asarray(hodge_laplacian, dtype=np.complex128)
    evals, evecs = np.linalg.eigh(L_k)
    d = L_k.shape[0]
    if probe_state is None:
        s = np.ones(d, dtype=np.complex128) / np.sqrt(d)
    else:
        s = np.asarray(probe_state, dtype=np.complex128)
        s = s / max(float(np.linalg.norm(s)), 1e-15)

    spec_weights = np.abs(evecs.conj().T @ s) ** 2
    t_arr = np.asarray(times, dtype=np.float64)
    phases = np.exp(-1j * np.outer(t_arr, evals))
    chi_t = phases @ spec_weights
    feats = np.concatenate([np.real(chi_t), np.imag(chi_t)])

    zero_mask = np.abs(evals) <= zero_tol
    betti_k = int(np.sum(zero_mask))
    harmonic_w = float(np.sum(spec_weights[zero_mask]))

    return QTDEHodgeResult(
        characteristic_features=feats,
        betti_number=betti_k,
        harmonic_weight=harmonic_w,
        eigenvalues=evals,
    )


__all__ = [
    "MIPTMergeResult",
    "MonitoredMIPTMemory",
    "QEPStepResult",
    "QTDEHodgeResult",
    "QuantumEquilibriumPropTrainer",
    "anyonic_quantum_kernel_entry",
    "bipartite_von_neumann_entropy",
    "qtde_hodge_laplacian_features",
]

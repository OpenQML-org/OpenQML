"""Depth curricula and optimizers whose inactive stage state remains untouched."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._random import resolve_seed
from ..compute.kernel import check_qubit_memory_budget, get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, integer


def _pauli_action_plan(pauli_str: str) -> tuple[np.ndarray, np.ndarray]:
    return get_compute_kernel()._host_table(
        "training-pauli-action", (pauli_str,), lambda: _build_pauli_action_plan(pauli_str)
    )


def _build_pauli_action_plan(pauli_str: str) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (partner_indices, phase_signs) for P|psi> = phase_signs * psi[partner]."""
    n = len(pauli_str)
    check_qubit_memory_budget(n, itemsize=80, label="Pauli action tables")
    dim = 1 << n
    x_mask = 0
    z_mask = 0
    y_count = 0
    for q, ch in enumerate(pauli_str):
        bit = 1 << (n - 1 - q)
        if ch == "X":
            x_mask |= bit
        elif ch == "Y":
            x_mask |= bit
            z_mask |= bit
            y_count += 1
        elif ch == "Z":
            z_mask |= bit
        elif ch != "I":
            raise ValidationError(f"Invalid Pauli label {ch!r} in {pauli_str!r}.")
    idx = np.arange(dim, dtype=np.int64)
    partner = idx ^ x_mask if x_mask else idx
    if z_mask:
        bits = partner & z_mask
        if hasattr(np, "bitwise_count"):
            parity = np.bitwise_count(bits) & 1
        else:
            parity = np.zeros(dim, dtype=np.int64)
            for b in range(n):
                if (z_mask >> b) & 1:
                    parity ^= (bits >> b) & 1
        sgn = np.where(parity != 0, -1.0, 1.0)
    else:
        sgn = np.ones(dim, dtype=np.float64)
    phase = (1.0j) ** (y_count & 3)
    coeff = (phase * sgn).astype(np.complex128, copy=False)
    partner.flags.writeable = False
    coeff.flags.writeable = False
    return partner, coeff


def _fast_pauli_matrix(pauli_str: str) -> np.ndarray:
    n = len(pauli_str)
    budget = check_qubit_memory_budget(n, exponent_scale=2, label="Dense Pauli matrix")
    dim = 1 << n
    if 16 * dim * dim + 32 * dim > budget:
        raise ResourceError(
            "Dense Pauli matrix and action tables exceed the working-memory budget."
        )
    partner, coeff = _pauli_action_plan(pauli_str)
    mat = np.zeros((dim, dim), dtype=np.complex128)
    mat[np.arange(dim, dtype=np.int64), partner] = coeff
    return mat


def _can_use_fast_numpy_circuit(circuit: Circuit, param_names: tuple[str, ...]) -> bool:
    if circuit.has_effects:
        return False
    return set(param_names) == set(circuit.parameters)


def _batched_forward_states(
    circuit: Circuit,
    param_names: tuple[str, ...],
    theta_batch: np.ndarray,
) -> np.ndarray:
    """Evaluate pure statevectors for a batch of parameter vectors (B, P) -> (B, 2^n)."""
    from ..autodiff.adjoint import _forward

    batch = np.asarray(theta_batch, dtype=np.float64)
    if batch.ndim == 1:
        batch = batch[None, :]
    b_size = int(batch.shape[0])
    bindings = {
        name: np.ascontiguousarray(batch[:, idx], dtype=np.float64)
        for idx, name in enumerate(param_names)
    }
    states = _forward(circuit, bindings, b_size)
    phase = circuit.global_phase
    if not (phase.op is None and not phase.terms and phase.constant == 0):
        ph_vals = np.asarray(phase.evaluate(bindings), dtype=np.float64)
        states = states * np.exp(1j * ph_vals)[..., None]
    return states


def _batched_unitaries(
    circuit: Circuit,
    param_names: tuple[str, ...],
    theta_batch: np.ndarray,
) -> np.ndarray:
    """Evaluate circuit unitaries U(theta) for a batch (B, P) -> (B, 2^n, 2^n)."""
    from ..autodiff.adjoint import _NUMPY_OPS
    from ..sim.dense import _evolve_fused

    batch = np.asarray(theta_batch, dtype=np.float64)
    if batch.ndim == 1:
        batch = batch[None, :]
    b_size = int(batch.shape[0])
    n_q = int(circuit.num_qubits)
    dim = 1 << n_q
    if b_size == 1:
        init_state = np.eye(dim, dtype=np.complex128)
        bindings = {name: float(batch[0, idx]) for idx, name in enumerate(param_names)}
        evolved = _evolve_fused(
            init_state, list(circuit.operations), bindings, n_q, _NUMPY_OPS, 256
        )
        phase = circuit.global_phase
        if not (phase.op is None and not phase.terms and phase.constant == 0):
            ph_val = float(phase.evaluate(bindings))
            evolved = evolved * np.exp(1j * ph_val)
        return np.ascontiguousarray(evolved.T)[None, :, :]

    init_state = np.broadcast_to(
        np.eye(dim, dtype=np.complex128)[None, :, :], (b_size, dim, dim)
    ).copy()
    bindings = {
        name: np.ascontiguousarray(batch[:, idx], dtype=np.float64)[:, None]
        for idx, name in enumerate(param_names)
    }
    evolved = _evolve_fused(init_state, list(circuit.operations), bindings, n_q, _NUMPY_OPS, 256)
    phase = circuit.global_phase
    if not (phase.op is None and not phase.terms and phase.constant == 0):
        ph_vals = np.asarray(phase.evaluate(bindings), dtype=np.float64)
        evolved = evolved * np.exp(1j * ph_vals)[..., None]
    return np.ascontiguousarray(evolved.swapaxes(-1, -2))


def select_network_input(batch, input_features, selector=None):
    """Select structured model inputs without treating graph indices as features."""
    if selector is not None:
        return selector(batch)
    if isinstance(batch, Mapping):
        if "nodes" in batch or "x" in batch:
            return batch
        if "inputs" in batch:
            return batch["inputs"]
        values = batch.values()
    elif isinstance(batch, (list, tuple)):
        values = batch
    else:
        return (
            batch if getattr(batch, "ndim", 0) > 1 and batch.shape[-1] == input_features else None
        )
    for value in values:
        found = select_network_input(value, input_features)
        if found is not None:
            return found
    return None


def _batch_rows(leaves, input_features):
    """Infer circuit rows from feature tensors, independent of batch key order."""
    if not leaves or any(getattr(x, "ndim", 0) < 1 for x in leaves):
        raise ValidationError("Batch tensors need a shared nonempty sample dimension.")
    samples = leaves[0].shape[0]
    if samples < 1 or any(x.shape[0] != samples for x in leaves):
        raise ValidationError("Batch tensors need the same nonempty sample dimension.")
    rows = max(
        [samples] + [math.prod(x.shape[:-1]) for x in leaves if x.shape[-1] == input_features]
    )
    return rows, samples


@dataclass(frozen=True)
class DepthSchedule:
    stages: tuple

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.stages)
        if not rows or any(len(row) != 2 for row in rows):
            raise ValidationError("DepthSchedule requires (successful_updates, active_depth) rows.")
        for update, depth in rows:
            integer(update, "successful_updates", 0)
            integer(depth, "active_depth", 0)
        if rows[0][0] != 0 or any(
            b[0] <= a[0] or b[1] < a[1] for a, b in zip(rows, rows[1:], strict=False)
        ):
            raise ValidationError("Depth schedules start at update zero and grow monotonically.")
        object.__setattr__(self, "stages", rows)

    def depth_at(self, updates):
        updates = integer(updates, "successful_updates", 0)
        return next(depth for step, depth in reversed(self.stages) if updates >= step)


class StagewiseOptimizer:
    """Optax-compatible grouping with independent activation ages per block.

    Inactive updates are zero and their optimizer states are returned unchanged,
    including Adam moments and bias-correction counters. Shared layers continue
    training. Use a new wrapper at each curriculum boundary with the same state.
    """

    def __init__(self, architecture, optimizer, active_depth):
        if not callable(getattr(optimizer, "init", None)) or not callable(
            getattr(optimizer, "update", None)
        ):
            raise ValidationError("Provide an optimizer implementing init/update.")
        self.architecture, self.optimizer = architecture, optimizer
        self.active_depth = architecture.active(active_depth)
        self.groups = {
            group: tuple(p.name for p in architecture.parameters if p.group == group)
            for group in ("shared", *(f"block_{i}" for i in range(architecture.depth)))
        }

    def init(self, parameters):
        self.architecture.validate_parameters(parameters)
        try:
            return {
                group: self.optimizer.init({name: parameters[name] for name in names})
                for group, names in self.groups.items()
            }
        except (TypeError, ValueError, KeyError):
            # Fixed Optax masks/labels are defined against the entire tree.
            # Keep one independent state per stage while retaining that layout.
            state = self.optimizer.init(parameters)
            return {"full_tree": dict.fromkeys(self.groups, state)}

    def update(self, gradients, state, parameters=None):
        import jax
        import jax.numpy as jnp

        if parameters is None:
            raise ValidationError("Stagewise updates require the current parameters.")
        full_tree = "full_tree" in state
        if full_tree:
            state = state["full_tree"]
        updates, next_state = {}, {}
        for group, names in self.groups.items():
            if group != "shared" and int(group.split("_")[1]) >= self.active_depth:
                updates.update({name: jnp.zeros_like(gradients[name]) for name in names})
                next_state[group] = state[group]
            else:
                if full_tree:
                    selected = frozenset(names)
                    local_gradients = jax.tree_util.tree_map_with_path(
                        lambda path, g, selected=selected: (
                            g
                            if path and getattr(path[0], "key", None) in selected
                            else jnp.zeros_like(g)
                        ),
                        gradients,
                    )
                    local_parameters = parameters
                else:
                    local_gradients = {name: gradients[name] for name in names}
                    local_parameters = {name: parameters[name] for name in names}
                local, next_state[group] = self.optimizer.update(
                    local_gradients,
                    state[group],
                    local_parameters,
                )
                updates.update((name, local[name]) for name in names)
        structured_updates = jax.tree_util.tree_map_with_path(
            lambda path, _: updates[path[0].key],
            gradients,
        )
        return structured_updates, {"full_tree": next_state} if full_tree else next_state


@dataclass(frozen=True)
class QNSPSAResult:
    "Result of O(1)-circuit-cost Quantum Natural SPSA optimization (Gacon et al., Quantum 2021)."

    parameters: Any
    initial_loss: float
    final_loss: float
    loss_history: tuple[float, ...]
    metric_estimate: Any
    total_fidelity_evals: int
    total_energy_evals: int


class QuantumNaturalSPSA:
    """Quantum Natural SPSA optimizer (Gacon et al., Quantum 5, 567, 2021).

    Estimates the Fubini-Study metric tensor g_FS(theta) in O(1) fidelity evaluations per
    step (independent of parameter count P) using two-point Rademacher simultaneous
    perturbations, moving-average smoothing, and SPD spectral regularization:
        G_hat_k = -(delta_F / (4 * eps^2)) * (Delta_1 Delta_2^T + Delta_2 Delta_1^T) / 2
        G_spd = V diag(|lambda| + reg) V^T
        theta_{k+1} = theta_k - lr * G_spd^{-1} g_hat_k
    """

    def __init__(
        self,
        circuit,
        observable,
        *,
        parameters=None,
        lr: float = 0.15,
        perturbation: float = 0.05,
        regularization: float = 0.05,
        resamplings: int = 1,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        from ..ir.core import Circuit

        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        self.circuit = circuit
        self.observable = observable
        self.parameters = (
            tuple(circuit.parameters) if parameters is None else tuple(str(p) for p in parameters)
        )
        if not self.parameters:
            raise ValidationError("QuantumNaturalSPSA requires at least one free parameter.")
        if not math.isfinite(float(lr)) or float(lr) <= 0.0:
            raise ValidationError("lr must be finite and > 0.")
        if not math.isfinite(float(perturbation)) or float(perturbation) <= 0.0:
            raise ValidationError("perturbation must be finite and > 0.")
        if not math.isfinite(float(regularization)) or float(regularization) <= 0.0:
            raise ValidationError("regularization must be finite and > 0.")
        integer(resamplings, "resamplings", 1)
        self.lr = float(lr)
        self.perturbation = float(perturbation)
        self.regularization = float(regularization)
        self.resamplings = int(resamplings)
        self.seed = int(seed)
        self._fast_path = _can_use_fast_numpy_circuit(self.circuit, self.parameters)

    def _expectation_from_states(self, states: np.ndarray) -> np.ndarray:
        from ..autodiff.adjoint import _NUMPY_OPS
        from ..ir.observables import PauliString
        from ..sim.dense import _expectation_from_state

        obs = PauliString(self.observable) if isinstance(self.observable, str) else self.observable
        vals = _expectation_from_state(states, obs, int(self.circuit.num_qubits), _NUMPY_OPS)
        return np.asarray(vals, dtype=np.float64).reshape(-1)

    def _state(self, theta):
        if self._fast_path:
            return _batched_forward_states(self.circuit, self.parameters, theta)[0]
        from ..sim.dense import statevector

        bind = {name: float(v) for name, v in zip(self.parameters, theta, strict=False)}
        return np.asarray(statevector(self.circuit.bind(bind)), dtype=np.complex128).reshape(-1)

    def _energy(self, theta) -> float:
        if self._fast_path:
            st = _batched_forward_states(self.circuit, self.parameters, theta)
            return float(self._expectation_from_states(st)[0])
        from ..sim.dense import expectation

        bind = {name: float(v) for name, v in zip(self.parameters, theta, strict=False)}
        return float(expectation(self.circuit, self.observable, bind))

    def estimate_metric_sample(self, theta, rng) -> tuple[Any, int]:
        """Return one unbiased O(1)-cost 2-SPSA Fubini-Study metric estimate (4 fidelity evals)."""
        p_dim = len(self.parameters)
        eps = self.perturbation
        rad = np.array([-1.0, 1.0])
        g_acc = np.zeros((p_dim, p_dim), dtype=np.float64)
        n_res = self.resamplings
        fid_evals = 4 * n_res
        scale = -1.0 / (4.0 * eps * eps)

        if self._fast_path and type(self)._state is QuantumNaturalSPSA._state:
            batch = np.empty((1 + 4 * n_res, p_dim), dtype=np.float64)
            batch[0] = theta
            d1_list = np.empty((n_res, p_dim), dtype=np.float64)
            d2_list = np.empty((n_res, p_dim), dtype=np.float64)
            for r in range(n_res):
                d1 = rng.choice(rad, size=p_dim)
                d2 = rng.choice(rad, size=p_dim)
                d1_list[r] = d1
                d2_list[r] = d2
                e1 = eps * d1
                e2 = eps * d2
                base = 1 + 4 * r
                batch[base] = theta + e1 + e2
                batch[base + 1] = theta + e1
                batch[base + 2] = theta - e1 + e2
                batch[base + 3] = theta - e1
            states = _batched_forward_states(self.circuit, self.parameters, batch)
            ov = states[1:] @ states[0].conj()
            fids = ov.real * ov.real + ov.imag * ov.imag
            for r in range(n_res):
                base = 4 * r
                delta_f = (fids[base] - fids[base + 1]) - (fids[base + 2] - fids[base + 3])
                d1 = d1_list[r]
                d2 = d2_list[r]
                g_acc += (scale * delta_f * 0.5) * (np.outer(d1, d2) + np.outer(d2, d1))
            return g_acc / float(n_res), fid_evals

        psi0 = self._state(theta)
        for _ in range(n_res):
            d1 = rng.choice(rad, size=p_dim)
            d2 = rng.choice(rad, size=p_dim)

            def _fid(th_vec):
                ov = complex(np.vdot(psi0, self._state(th_vec)))
                return ov.real * ov.real + ov.imag * ov.imag

            f_pp = _fid(theta + eps * d1 + eps * d2)
            f_p0 = _fid(theta + eps * d1)
            f_mp = _fid(theta - eps * d1 + eps * d2)
            f_m0 = _fid(theta - eps * d1)

            delta_f = (f_pp - f_p0) - (f_mp - f_m0)
            outer_sym = 0.5 * (np.outer(d1, d2) + np.outer(d2, d1))
            g_acc += (scale * delta_f) * outer_sym

        return g_acc / float(n_res), fid_evals

    def minimize(self, init_params, *, steps: int = 30) -> QNSPSAResult:
        """Minimize <psi(theta)|O|psi(theta)> via QN-SPSA for ``steps`` iterations."""
        integer(steps, "steps", 1)
        theta = np.asarray(init_params, dtype=np.float64).reshape(-1).copy()
        p_dim = len(self.parameters)
        if theta.shape[0] != p_dim or not np.all(np.isfinite(theta)):
            raise ValidationError(f"init_params must be finite 1D of length {p_dim}.")

        rng = np.random.default_rng(self.seed)
        eps = self.perturbation
        reg = self.regularization
        rad = np.array([-1.0, 1.0])
        g_bar = np.eye(p_dim, dtype=np.float64)
        use_fused = (
            self._fast_path
            and type(self)._state is QuantumNaturalSPSA._state
            and type(self)._energy is QuantumNaturalSPSA._energy
            and type(self).estimate_metric_sample is QuantumNaturalSPSA.estimate_metric_sample
        )

        if use_fused:
            psi_cur = _batched_forward_states(self.circuit, self.parameters, theta)
            init_loss = float(self._expectation_from_states(psi_cur)[0])
            psi0 = psi_cur[0]
        else:
            init_loss = self._energy(theta)
            psi0 = None

        history = [init_loss]
        energy_evals = 1
        fid_evals = 0
        best_theta = theta.copy()
        best_loss = init_loss
        n_res = self.resamplings
        scale_fid = -0.5 / (4.0 * eps * eps)
        inv_2eps = 1.0 / (2.0 * eps)

        if use_fused:
            batch_buf = np.empty((2 + 4 * n_res, p_dim), dtype=np.float64)
            d1_buf = np.empty((n_res, p_dim), dtype=np.float64)
            d2_buf = np.empty((n_res, p_dim), dtype=np.float64)
            g_acc = np.empty((p_dim, p_dim), dtype=np.float64)

        for k in range(1, int(steps) + 1):
            delta = rng.choice(rad, size=p_dim)
            if use_fused:
                e_delta = eps * delta
                batch_buf[0] = theta + e_delta
                batch_buf[1] = theta - e_delta
                for r in range(n_res):
                    d1 = rng.choice(rad, size=p_dim)
                    d2 = rng.choice(rad, size=p_dim)
                    d1_buf[r] = d1
                    d2_buf[r] = d2
                    e1 = eps * d1
                    e2 = eps * d2
                    base = 2 + 4 * r
                    batch_buf[base] = theta + e1 + e2
                    batch_buf[base + 1] = theta + e1
                    batch_buf[base + 2] = theta - e1 + e2
                    batch_buf[base + 3] = theta - e1
                states = _batched_forward_states(self.circuit, self.parameters, batch_buf)
                e_pm = self._expectation_from_states(states[:2])
                energy_evals += 2
                g_hat = ((float(e_pm[0]) - float(e_pm[1])) * inv_2eps) * delta

                ov = states[2:] @ psi0.conj()
                fids = ov.real * ov.real + ov.imag * ov.imag
                fid_evals += 4 * n_res
                g_acc.fill(0.0)
                for r in range(n_res):
                    base = 4 * r
                    delta_f = (fids[base] - fids[base + 1]) - (fids[base + 2] - fids[base + 3])
                    d1 = d1_buf[r]
                    d2 = d2_buf[r]
                    g_acc += (scale_fid * delta_f) * (np.outer(d1, d2) + np.outer(d2, d1))
                m_sample = g_acc / float(n_res)
            else:
                e_plus = self._energy(theta + eps * delta)
                e_minus = self._energy(theta - eps * delta)
                energy_evals += 2
                g_hat = ((e_plus - e_minus) * inv_2eps) * delta
                m_sample, n_fid = self.estimate_metric_sample(theta, rng)
                fid_evals += n_fid

            g_bar = (float(k) / float(k + 1)) * g_bar + (1.0 / float(k + 1)) * m_sample
            g_sym = 0.5 * (g_bar + g_bar.T)
            evals, evecs = np.linalg.eigh(g_sym)
            step_dir = evecs @ ((evecs.T @ g_hat) / (np.abs(evals) + reg))
            theta = theta - self.lr * step_dir

            if use_fused:
                psi_cur = _batched_forward_states(self.circuit, self.parameters, theta)
                cur_loss = float(self._expectation_from_states(psi_cur)[0])
                psi0 = psi_cur[0]
            else:
                cur_loss = self._energy(theta)
            energy_evals += 1
            history.append(cur_loss)
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_theta = theta.copy()

        return QNSPSAResult(
            parameters=best_theta,
            initial_loss=init_loss,
            final_loss=best_loss,
            loss_history=tuple(history),
            metric_estimate=g_bar,
            total_fidelity_evals=fid_evals,
            total_energy_evals=energy_evals,
        )


@dataclass(frozen=True)
class VarQITEResult:
    """Result of McLachlan Variational Quantum Imaginary Time Evolution (VarQITE)."""

    parameters: Any
    initial_energy: float
    final_energy: float
    energy_history: tuple[float, ...]
    tau_grid: tuple[float, ...]
    final_metric: Any
    backend: str
    integrator: str


class VariationalQITE:
    """McLachlan Variational Quantum Imaginary Time Evolution (McArdle et al., npj QI 2019).

    Projects exact imaginary-time evolution d|psi>/dtau = -(H - E)|psi> onto the
    parameterized quantum manifold via McLachlan's variational principle:
        (g_FS(theta) + reg * I) * (dtheta / dtau) = -0.5 * grad_theta <psi(theta)|H|psi(theta)>
    where g_FS(theta) is the exact Fubini-Study quantum geometric tensor (computed via
    C99 dense or MPS backend) and grad_theta is the exact adjoint energy gradient.
    Supports 2nd-order Heun (RK2) and 1st-order Euler imaginary-time integrators.
    """

    def __init__(
        self,
        circuit,
        observable,
        *,
        parameters=None,
        backend: str = "dense",
        max_bond_dimension: int | None = None,
        regularization: float = 1e-3,
        integrator: str = "heun",
    ) -> None:
        from ..ir.core import Circuit

        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if backend not in ("dense", "mps"):
            raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
        if integrator not in ("heun", "euler"):
            raise ValidationError(f"integrator must be 'heun' or 'euler'; got {integrator!r}.")
        if not math.isfinite(float(regularization)) or float(regularization) <= 0.0:
            raise ValidationError("regularization must be finite and > 0.")
        if max_bond_dimension is not None:
            integer(max_bond_dimension, "max_bond_dimension", 1)

        self.circuit = circuit
        self.observable = observable
        self.parameters = (
            tuple(circuit.parameters)
            if parameters is None
            else tuple(p.name if hasattr(p, "name") else str(p) for p in parameters)
        )
        if not self.parameters:
            raise ValidationError("VariationalQITE requires at least one free parameter.")
        self.backend = backend
        self.max_bond_dimension = None if max_bond_dimension is None else int(max_bond_dimension)
        self.regularization = float(regularization)
        self.integrator = integrator
        self._metric_plan = None
        self._adjoint_plan = None
        self._fast_dense = self.backend == "dense" and _can_use_fast_numpy_circuit(
            self.circuit, self.parameters
        )
        self._unit_cotangent_1d = np.array([1.0], dtype=np.float64)
        self._unit_cotangent_2d = np.array([[1.0]], dtype=np.float64)

    def _ensure_dense_plans(self):
        if self._metric_plan is None or self._adjoint_plan is None:
            from ..autodiff.adjoint import AdjointPlan
            from ..autodiff.geometry import quantum_metric

            self._metric_plan = quantum_metric(self.circuit, parameters=self.parameters)
            self._adjoint_plan = AdjointPlan(
                self.circuit, (self.observable,), parameters=self.parameters
            )
        return self._metric_plan, self._adjoint_plan

    def _energy(self, theta) -> float:
        if self.backend == "mps":
            from ..sim._mps import mps_adjoint_vjp

            bind = {name: float(v) for name, v in zip(self.parameters, theta, strict=False)}
            vals, _, _, _ = mps_adjoint_vjp(
                self.circuit,
                (self.observable,),
                bind,
                self._unit_cotangent_1d,
                self.parameters,
                max_bond_dimension=self.max_bond_dimension,
            )
            return float(np.asarray(vals, dtype=np.float64).reshape(-1)[0])
        if self._fast_dense:
            from ..autodiff.adjoint import _NUMPY_OPS
            from ..ir.observables import PauliString
            from ..sim.dense import _expectation_from_state

            st = _batched_forward_states(self.circuit, self.parameters, theta)
            obs = (
                PauliString(self.observable)
                if isinstance(self.observable, str)
                else self.observable
            )
            return float(
                np.asarray(
                    _expectation_from_state(st, obs, int(self.circuit.num_qubits), _NUMPY_OPS),
                    dtype=np.float64,
                ).reshape(-1)[0]
            )
        from ..sim.dense import expectation

        bind = {name: float(v) for name, v in zip(self.parameters, theta, strict=False)}
        return float(expectation(self.circuit, self.observable, bind))

    def _metric_and_grad(self, theta):
        bind = {name: float(v) for name, v in zip(self.parameters, theta, strict=False)}
        if self.backend == "mps":
            from ..sim._mps import mps_adjoint_vjp, mps_fubini_study_metric

            g_fs = np.asarray(
                mps_fubini_study_metric(
                    self.circuit, bind, self.parameters, max_bond_dimension=self.max_bond_dimension
                ),
                dtype=np.float64,
            )
            _, grad_arr, _, _ = mps_adjoint_vjp(
                self.circuit,
                (self.observable,),
                bind,
                self._unit_cotangent_1d,
                self.parameters,
                max_bond_dimension=self.max_bond_dimension,
            )
            return g_fs, np.asarray(grad_arr, dtype=np.float64).reshape(-1)

        metric_plan, adjoint_plan = self._ensure_dense_plans()
        g_fs = np.asarray(metric_plan.matrix(bind), dtype=np.float64)
        col_bind = {
            name: np.array([float(v)], dtype=np.float64)
            for name, v in zip(self.parameters, theta, strict=False)
        }
        g_out = adjoint_plan.vjp(col_bind, self._unit_cotangent_2d, parameters=self.parameters)
        if isinstance(g_out, Mapping):
            grad = np.array(
                [float(np.asarray(g_out[name]).reshape(-1)[0]) for name in self.parameters],
                dtype=np.float64,
            )
        else:
            grad = np.asarray(g_out, dtype=np.float64).reshape(-1)
        return g_fs, grad

    def _velocity(self, theta):
        g_fs, grad = self._metric_and_grad(theta)
        a_mat = 0.5 * (g_fs + g_fs.T)
        a_mat.flat[:: len(self.parameters) + 1] += self.regularization
        c_vec = -0.5 * grad
        return np.linalg.solve(a_mat, c_vec), g_fs

    def evolve(self, init_params, *, tau_final: float = 2.0, steps: int = 20) -> VarQITEResult:
        """Integrate McLachlan VarQITE from tau = 0 to tau = tau_final in ``steps`` steps."""
        import numpy as np

        integer(steps, "steps", 1)
        tf = float(tau_final)
        if not math.isfinite(tf) or tf <= 0.0:
            raise ValidationError("tau_final must be finite and > 0.")
        theta = np.asarray(init_params, dtype=np.float64).reshape(-1).copy()
        if theta.shape[0] != len(self.parameters) or not np.all(np.isfinite(theta)):
            raise ValidationError(
                f"init_params must be finite 1D of length {len(self.parameters)}."
            )

        dtau = tf / float(steps)
        e0 = self._energy(theta)
        energies = [e0]
        taus = [0.0]
        last_metric = np.eye(len(self.parameters), dtype=np.float64)

        for k in range(1, int(steps) + 1):
            v1, m1 = self._velocity(theta)
            if self.integrator == "heun":
                theta_pred = theta + dtau * v1
                v2, m2 = self._velocity(theta_pred)
                theta = theta + 0.5 * dtau * (v1 + v2)
                last_metric = m2
            else:
                theta = theta + dtau * v1
                last_metric = m1
            energies.append(self._energy(theta))
            taus.append(k * dtau)

        return VarQITEResult(
            parameters=theta,
            initial_energy=float(e0),
            final_energy=float(energies[-1]),
            energy_history=tuple(float(v) for v in energies),
            tau_grid=tuple(float(t) for t in taus),
            final_metric=last_metric,
            backend=self.backend,
            integrator=self.integrator,
        )


@dataclass(frozen=True)
class QuantumKrylovResult:
    """Result of Real-Time Quantum Krylov Subspace Diagonalization (QKSD)."""

    ground_energy: float
    eigenvalues: Any
    ground_state: Any
    residual_norm: float
    krylov_dim: int
    effective_dim: int
    overlap_condition_number: float
    overlap_matrix: Any
    projected_hamiltonian: Any
    evolution: str


class QuantumKrylovSolver:
    """Real-Time Quantum Krylov Subspace Diagonalization (Motta et al., Nature Physics 2020; Stair
    et al., JCTC 2020).

    Constructs the non-orthogonal real-time Krylov basis
        |phi_k> = exp(-i H k dt) |psi_0>,   k = 0, 1, ..., D - 1
    from an initial OpenQML Circuit (via exact Hamiltonian exponential or 2nd-order
    Suzuki-Trotter Pauli-rotation evolution), forms the overlap Gram matrix
    S_jk = <phi_j|phi_k> and projected Hamiltonian H_jk = <phi_j|H|phi_k>, and solves
    the SVD-thresholded generalized eigenproblem H_proj c = E S c without any barren-plateau
    variational optimization loop.
    """

    def __init__(
        self,
        hamiltonian,
        *,
        krylov_dim: int = 8,
        dt: float = 0.35,
        svd_tol: float = 1e-8,
        evolution: str = "exact",
        trotter_steps: int = 4,
    ) -> None:
        integer(krylov_dim, "krylov_dim", 1)
        if not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValidationError("dt must be finite and > 0.")
        if not math.isfinite(float(svd_tol)) or float(svd_tol) <= 0.0:
            raise ValidationError("svd_tol must be finite and > 0.")
        if evolution not in ("exact", "trotter"):
            raise ValidationError(f"evolution must be 'exact' or 'trotter'; got {evolution!r}.")
        integer(trotter_steps, "trotter_steps", 1)

        self.hamiltonian = hamiltonian
        self.krylov_dim = int(krylov_dim)
        self.dt = float(dt)
        self.svd_tol = float(svd_tol)
        self.evolution = evolution
        self.trotter_steps = int(trotter_steps)

    @staticmethod
    def _pauli_matrix(pauli_str: str):
        return _fast_pauli_matrix(pauli_str)

    def _hamiltonian_terms_and_matrix(self, num_qubits: int):
        from ..ir.observables import Hamiltonian, PauliString

        h = self.hamiltonian
        if isinstance(h, np.ndarray):
            h_mat = np.asarray(h, dtype=np.complex128)
            dim = 1 << num_qubits
            if h_mat.shape != (dim, dim):
                raise ValidationError(f"Hamiltonian matrix shape {h_mat.shape} != ({dim}, {dim}).")
            return None, 0.5 * (h_mat + h_mat.conj().T)
        if isinstance(h, PauliString):
            terms = [(float(h.coefficient), h.paulis)]
        elif isinstance(h, Hamiltonian):
            terms = [(float(term.coefficient), term.paulis) for term in h.terms]
        else:
            raise ValidationError(
                "hamiltonian must be a Hamiltonian, PauliString, or Hermitian ndarray."
            )
        dim = 1 << num_qubits
        idx = np.arange(dim, dtype=np.int64)
        h_mat = np.zeros((dim, dim), dtype=np.complex128)
        for coeff, pstr in terms:
            if len(pstr) != num_qubits:
                raise ValidationError(
                    f"Pauli term {pstr!r} width does not match num_qubits={num_qubits}."
                )
            partner, p_coeff = _pauli_action_plan(pstr)
            h_mat[idx, partner] += coeff * p_coeff
        return terms, 0.5 * (h_mat + h_mat.conj().T)

    @staticmethod
    def _apply_pauli_exp(state, pauli_str: str, angle: float):
        """Apply exp(-i * angle * P) |state> = cos(angle)|state> - i sin(angle) P|state> in
        O(2^n).
        """
        partner, coeff = _pauli_action_plan(pauli_str)
        p_state = coeff * state[partner]
        return math.cos(angle) * state - 1.0j * math.sin(angle) * p_state

    def solve(self, initial_state_or_circuit, *, bindings=None) -> QuantumKrylovResult:
        """Compute low-lying spectrum & ground state via SVD-regularized Quantum Krylov
        Diagonalization.
        """
        import numpy as np

        from ..ir.core import Circuit
        from ..sim.dense import statevector

        if isinstance(initial_state_or_circuit, Circuit):
            bound = (
                initial_state_or_circuit.bind(bindings) if bindings else initial_state_or_circuit
            )
            psi0 = np.asarray(statevector(bound), dtype=np.complex128).reshape(-1)
            n_qubits = int(bound.num_qubits)
        else:
            psi0 = np.asarray(initial_state_or_circuit, dtype=np.complex128).reshape(-1)
            dim = int(psi0.shape[0])
            if dim < 2 or (dim & (dim - 1)) != 0:
                raise ValidationError("initial_state length must be a power of two >= 2.")
            n_qubits = dim.bit_length() - 1

        norm0 = float(np.linalg.norm(psi0))
        if norm0 <= 1e-15 or not math.isfinite(norm0):
            raise ValidationError("Initial state must be finite and non-zero.")
        psi0 = psi0 / norm0

        terms, h_mat = self._hamiltonian_terms_and_matrix(n_qubits)
        dim = 1 << n_qubits
        d_k = self.krylov_dim
        basis = np.empty((d_k, dim), dtype=np.complex128)
        basis[0] = psi0

        if self.evolution == "trotter" and terms is not None:
            # 2nd-order symmetric Suzuki-Trotter step U_2(dt) with precompiled Pauli plans
            sub_dt = self.dt / float(self.trotter_steps)
            compiled_fwd = [
                (
                    math.cos(0.5 * coeff * sub_dt),
                    -1.0j * math.sin(0.5 * coeff * sub_dt) * p_coeff,
                    partner,
                )
                for coeff, pstr in terms
                for partner, p_coeff in (_pauli_action_plan(pstr),)
            ]
            compiled_rev = compiled_fwd[::-1]
            cur = psi0.copy()
            for k in range(1, d_k):
                for _ in range(self.trotter_steps):
                    for c_ang, is_coeff, partner in compiled_fwd:
                        cur = c_ang * cur + is_coeff * cur[partner]
                    for c_ang, is_coeff, partner in compiled_rev:
                        cur = c_ang * cur + is_coeff * cur[partner]
                cur /= float(np.linalg.norm(cur))
                basis[k] = cur
        else:
            # Exact unitary propagator U(dt) = V diag(exp(-i E dt)) V^dag
            w_h, v_h = np.linalg.eigh(h_mat)
            c0 = v_h.conj().T @ psi0
            if d_k > 1:
                ks = np.arange(1, d_k, dtype=np.float64) * self.dt
                phases = np.exp(-1.0j * np.outer(w_h, ks))
                basis[1:] = (v_h @ (phases * c0[:, None])).T

        # Overlap Gram matrix S_jk = <phi_j|phi_k> and projected Hamiltonian H_jk = <phi_j|H|phi_k>
        s_mat = basis.conj() @ basis.T
        s_mat = 0.5 * (s_mat + s_mat.conj().T)
        h_basis = (h_mat @ basis.T).T  # (d_k, dim)
        h_proj = basis.conj() @ h_basis.T
        h_proj = 0.5 * (h_proj + h_proj.conj().T)

        # SVD-thresholded canonical orthogonalization of generalized eigenproblem H_proj c = E S c
        s_evals, s_evecs = np.linalg.eigh(s_mat)
        s_max = float(np.max(s_evals))
        keep = s_evals > (self.svd_tol * max(s_max, 1.0))
        if not np.any(keep):
            keep[-1] = True
        kept_vals = s_evals[keep]
        kept_vecs = s_evecs[:, keep]
        cond = float(np.max(kept_vals) / np.min(kept_vals))

        # Orthonormalizing transform X = U_kept * diag(s_kept^{-1/2})
        x_mat = kept_vecs / np.sqrt(kept_vals)[None, :]
        h_orth = x_mat.conj().T @ h_proj @ x_mat
        h_orth = 0.5 * (h_orth + h_orth.conj().T)
        eigs, eigvecs_orth = np.linalg.eigh(h_orth)

        c_ground = x_mat @ eigvecs_orth[:, 0]
        psi_ground = basis.T @ c_ground
        psi_ground /= float(np.linalg.norm(psi_ground))
        e0 = float(np.real(np.vdot(psi_ground, h_mat @ psi_ground)))
        resid = float(np.linalg.norm(h_mat @ psi_ground - e0 * psi_ground))

        return QuantumKrylovResult(
            ground_energy=e0,
            eigenvalues=np.asarray(eigs, dtype=np.float64),
            ground_state=psi_ground,
            residual_norm=resid,
            krylov_dim=d_k,
            effective_dim=int(np.sum(keep)),
            overlap_condition_number=cond,
            overlap_matrix=s_mat,
            projected_hamiltonian=h_proj,
            evolution=self.evolution,
        )


@dataclass(frozen=True)
class QuantumThermalizerResult:
    """Result of Variational Quantum Thermalizer (VQT — Verdon et al., 2019) Gibbs state
    preparation.
    """

    free_energy: float
    exact_free_energy: float
    energy: float
    entropy: float
    fidelity_to_gibbs: float
    density_matrix: Any
    circuit_params: Any
    latent_logits: Any
    beta: float
    free_energy_history: tuple[float, ...]


class QuantumThermalizer:
    """Variational Quantum Thermalizer (Verdon et al., 2019) for exact Gibbs state preparation.

    Prepares the parameterized mixed quantum state
        rho(theta, phi) = U(theta) (otimes_q diag(1 - p_q, p_q)) U(theta)^dagger,
        p_q = sigmoid(phi_q),
    and minimizes the exact Helmholtz free energy
        F(theta, phi) = Tr(rho(theta, phi) H) - (1 / beta) * S(rho(theta, phi)),
    exploiting unitary invariance of von Neumann entropy S(rho) = -sum_q [p_q ln p_q + (1-p_q)
    ln(1-p_q)].
    By the Gibbs variational principle, F(theta, phi) >= F_exact(beta) = -(1/beta) ln Tr(exp(-beta
    H))
    with equality iff rho(theta, phi) == exp(-beta H) / Z(beta).
    """

    def __init__(
        self,
        circuit,
        hamiltonian,
        *,
        beta: float = 1.0,
        parameters=None,
    ) -> None:
        from ..ir.core import Circuit

        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if not math.isfinite(float(beta)) or float(beta) <= 0.0:
            raise ValidationError("beta (inverse temperature) must be finite and > 0.")
        self.circuit = circuit
        self.hamiltonian = hamiltonian
        self.beta = float(beta)
        self.parameters = (
            tuple(circuit.parameters)
            if parameters is None
            else tuple(p.name if hasattr(p, "name") else str(p) for p in parameters)
        )
        if not self.parameters:
            raise ValidationError(
                "QuantumThermalizer requires at least one free circuit parameter."
            )

    def _hamiltonian_matrix(self):
        from ..ir.observables import Hamiltonian, PauliString

        n_q = int(self.circuit.num_qubits)
        h = self.hamiltonian
        if isinstance(h, np.ndarray):
            h_mat = np.asarray(h, dtype=np.complex128)
            return 0.5 * (h_mat + h_mat.conj().T)
        if isinstance(h, PauliString):
            terms = [(float(h.coefficient), h.paulis)]
        elif isinstance(h, Hamiltonian):
            terms = [(float(term.coefficient), term.paulis) for term in h.terms]
        else:
            raise ValidationError(
                "hamiltonian must be a Hamiltonian, PauliString, or Hermitian ndarray."
            )
        dim = 1 << n_q
        idx = np.arange(dim, dtype=np.int64)
        h_mat = np.zeros((dim, dim), dtype=np.complex128)
        for coeff, pstr in terms:
            partner, p_coeff = _pauli_action_plan(pstr)
            h_mat[idx, partner] += coeff * p_coeff
        return 0.5 * (h_mat + h_mat.conj().T)

    def _unitary(self, theta):
        if _can_use_fast_numpy_circuit(self.circuit, self.parameters):
            return _batched_unitaries(self.circuit, self.parameters, theta)[0]
        from ..sim.dense import statevector

        n_q = int(self.circuit.num_qubits)
        dim = 1 << n_q
        bind = {name: float(v) for name, v in zip(self.parameters, theta, strict=False)}
        bound = self.circuit.bind(bind)
        u_mat = np.empty((dim, dim), dtype=np.complex128)
        for x in range(dim):
            prep = type(self.circuit)(n_q)
            for q in range(n_q):
                if (x >> (n_q - 1 - q)) & 1:
                    prep = prep.x(q)
            for op in bound.operations:
                prep = prep.append(op)
            u_mat[:, x] = np.asarray(statevector(prep), dtype=np.complex128).reshape(-1)
        return u_mat

    @staticmethod
    def _latent_probs_and_entropy(phi, *, _bit_masks=None):
        phi_c = np.clip(phi, -20.0, 20.0)
        p_q = 1.0 / (1.0 + np.exp(-phi_c))
        n_q = len(phi_c)
        dim = 1 << n_q
        if _bit_masks is None:
            idx = np.arange(dim)
            _bit_masks = [((idx & (1 << (n_q - 1 - q))) != 0) for q in range(n_q)]
        # Product distribution P(x) = prod_q (p_q if x_q==1 else 1-p_q)
        p_x = np.ones(dim, dtype=np.float64)
        for q in range(n_q):
            p_x *= np.where(_bit_masks[q], p_q[q], 1.0 - p_q[q])
        p_safe = np.clip(p_q, 1e-15, 1.0 - 1e-15)
        entropy = float(-np.sum(p_safe * np.log(p_safe) + (1.0 - p_safe) * np.log(1.0 - p_safe)))
        return p_q, p_x, entropy

    @staticmethod
    def _uhlmann_fidelity(rho, sigma) -> float:
        import numpy as np

        w_s, v_s = np.linalg.eigh(0.5 * (sigma + sigma.conj().T))
        w_s = np.maximum(w_s, 0.0)
        sqrt_s = (v_s * np.sqrt(w_s)[None, :]) @ v_s.conj().T
        inner = sqrt_s @ rho @ sqrt_s
        w_in = np.linalg.eigvalsh(0.5 * (inner + inner.conj().T))
        tr_sqrt = float(np.sum(np.sqrt(np.maximum(w_in, 0.0))))
        return float(np.clip(tr_sqrt * tr_sqrt, 0.0, 1.0))

    def prepare(
        self,
        init_circuit_params=None,
        init_latent_logits=None,
        *,
        steps: int,
        lr: float,
        seed: int | None = None,
    ) -> QuantumThermalizerResult:
        """Minimize Helmholtz free energy via Adam to prepare the Gibbs state exp(-beta H)/Z."""
        seed = resolve_seed(seed)
        import numpy as np

        integer(steps, "steps", 1)
        if not math.isfinite(float(lr)) or float(lr) <= 0.0:
            raise ValidationError("lr must be finite and > 0.")

        n_q = int(self.circuit.num_qubits)
        n_p = len(self.parameters)
        rng = np.random.default_rng(int(seed))
        theta = (
            rng.uniform(-0.3, 0.3, size=n_p).astype(np.float64)
            if init_circuit_params is None
            else np.asarray(init_circuit_params, dtype=np.float64).reshape(-1).copy()
        )
        phi = (
            np.zeros(n_q, dtype=np.float64)
            if init_latent_logits is None
            else np.asarray(init_latent_logits, dtype=np.float64).reshape(-1).copy()
        )
        if theta.shape[0] != n_p or phi.shape[0] != n_q:
            raise ValidationError("Initial parameter lengths do not match circuit/qubit counts.")

        h_mat = self._hamiltonian_matrix()
        # Exact Gibbs state reference
        h_evals, h_evecs = np.linalg.eigh(h_mat)
        e_shift = float(np.min(h_evals))
        boltz = np.exp(-self.beta * (h_evals - e_shift))
        z_part = float(np.sum(boltz))
        exact_fe = float(e_shift - (1.0 / self.beta) * math.log(z_part))
        rho_gibbs = (h_evecs * (boltz / z_part)[None, :]) @ h_evecs.conj().T

        dim = 1 << n_q
        idx_dim = np.arange(dim)
        energy_offset = float(np.trace(h_mat).real) / dim
        h_mat[idx_dim, idx_dim] -= energy_offset
        bit_masks = [((idx_dim & (1 << (n_q - 1 - q))) != 0) for q in range(n_q)]
        bit_masks_f = np.stack([m.astype(np.float64) for m in bit_masks], axis=0)  # (n_q, dim)
        inv_beta = 1.0 / self.beta
        use_batched = (
            _can_use_fast_numpy_circuit(self.circuit, self.parameters)
            and type(self)._unitary is QuantumThermalizer._unitary
        )

        def _eval(u, ph):
            p_q, p_x, ent = self._latent_probs_and_entropy(ph, _bit_masks=bit_masks)
            diag_e = np.real(np.sum(u.conj() * (h_mat @ u), axis=0))
            en = float(np.dot(p_x, diag_e))
            fe = energy_offset + en - ent * inv_beta
            return fe, en, ent, p_q, p_x, diag_e

        def _energy_gradient(up, um, p_x):
            """Contract the Hermitian difference before averaging over basis states."""
            hu_sum = h_mat @ (up + um)
            du = up - um
            np.conjugate(du, out=du)
            delta = np.einsum("...ij,...ij->...j", du, hu_sum).real
            return np.sum(delta * (p_x - 1.0 / dim), axis=-1) * inv_2eps

        # Adam state over concatenated (theta, phi)
        n_tot = n_p + n_q
        m_v = np.zeros(n_tot, dtype=np.float64)
        v_v = np.zeros(n_tot, dtype=np.float64)
        g_all = np.empty(n_tot, dtype=np.float64)
        b1, b2, eps_adam = 0.9, 0.999, 1e-8
        eps_fd = 1e-5
        inv_2eps = 1.0 / (2.0 * eps_fd)
        lr_f = float(lr)
        history = []

        if use_batched:
            theta_batch = np.empty((1 + 2 * n_p, n_p), dtype=np.float64)
            p_idx = np.arange(n_p)
            plus_rows = np.arange(1, 1 + 2 * n_p, 2)
            minus_rows = np.arange(2, 1 + 2 * n_p, 2)

        for step in range(1, int(steps) + 1):
            if not np.any(phi):
                fe, en, ent, p_q, p_x, diag_e = _eval(self._unitary(theta), phi)
                g_all[:n_p] = 0.0
            elif use_batched:
                theta_batch[:] = theta[None, :]
                theta_batch[plus_rows, p_idx] += eps_fd
                theta_batch[minus_rows, p_idx] -= eps_fd
                u_all = _batched_unitaries(self.circuit, self.parameters, theta_batch)
                fe, en, ent, p_q, p_x, diag_e = _eval(u_all[0], phi)
                g_all[:n_p] = _energy_gradient(u_all[1::2], u_all[2::2], p_x)
                del u_all
            else:
                fe, en, ent, p_q, p_x, diag_e = _eval(self._unitary(theta), phi)
                for i in range(n_p):
                    tp = theta.copy()
                    tp[i] += eps_fd
                    tm = theta.copy()
                    tm[i] -= eps_fd
                    g_all[i] = _energy_gradient(self._unitary(tp), self._unitary(tm), p_x)
            history.append(fe)

            # Exact analytic gradient wrt phi_q
            weighted = p_x * diag_e
            sum_e1 = bit_masks_f @ weighted
            sum_e0 = en - sum_e1
            pq_c = np.clip(p_q, 1e-12, 1.0 - 1e-12)
            e1 = sum_e1 / pq_c
            e0 = sum_e0 / (1.0 - pq_c)
            g_all[n_p:] = pq_c * (1.0 - pq_c) * ((e1 - e0) + np.clip(phi, -20.0, 20.0) * inv_beta)

            m_v *= b1
            m_v += (1.0 - b1) * g_all
            v_v *= b2
            v_v += (1.0 - b2) * (g_all * g_all)
            step_scale = lr_f / (1.0 - b1**step)
            v_corr = 1.0 / math.sqrt(1.0 - b2**step)
            upd = step_scale * m_v / (np.sqrt(v_v) * v_corr + eps_adam)
            theta -= upd[:n_p]
            phi -= upd[n_p:]

        u = self._unitary(theta)
        fe, en, ent, _, p_x, _ = _eval(u, phi)
        history.append(fe)
        rho_final = (u * p_x[None, :]) @ u.conj().T
        rho_final = 0.5 * (rho_final + rho_final.conj().T)
        fid = self._uhlmann_fidelity(rho_final, rho_gibbs)

        return QuantumThermalizerResult(
            free_energy=float(fe),
            exact_free_energy=exact_fe,
            energy=float(energy_offset + en),
            entropy=float(ent),
            fidelity_to_gibbs=fid,
            density_matrix=rho_final,
            circuit_params=theta,
            latent_logits=phi,
            beta=self.beta,
            free_energy_history=tuple(float(v) for v in history),
        )


@dataclass(frozen=True)
class VQDResult:
    """Result of Variational Quantum Deflation (Higgott, Wang & Brierley 2019)."""

    eigenvalues: tuple[float, ...]
    eigenstates: Any
    parameters_list: tuple[Any, ...]
    overlap_matrix: Any
    num_states: int
    betas: tuple[float, ...]
    loss_histories: tuple[tuple[float, ...], ...]


class VariationalQuantumDeflation:
    r"""Variational Quantum Deflation (VQD) for ground and excited eigenstates.

    Implements Higgott, Wang & Brierley, *Quantum* 3, 156 (2019): computes the
    lowest ``num_states`` eigenvalues and eigenstates of a Hamiltonian ``H`` by
    sequentially minimizing the deflated cost function

    .. math::
        L_k(\theta_k) = \langle \psi(\theta_k) | H | \psi(\theta_k) \rangle
        + \sum_{j < k} \beta_j |\langle \psi(\theta_j^*) | \psi(\theta_k) \rangle|^2

    where each overlap penalty :math:`\beta_j > E_k - E_j` guarantees that the
    global minimum of :math:`L_k` is the :math:`k`-th eigenstate orthogonal to all
    previously found eigenstates :math:`\{|\psi(\theta_j^*)\rangle\}_{j < k}`.
    """

    def __init__(
        self,
        circuit,
        hamiltonian,
        *,
        parameters=None,
        num_states: int = 2,
        betas=None,
        seed: int | None = None,
    ):
        seed = resolve_seed(seed)
        from ..ir.core import Circuit

        if not isinstance(circuit, Circuit):
            raise ValidationError("VariationalQuantumDeflation requires a Circuit instance.")
        n_states = integer(num_states, "num_states", 1)
        dim = 1 << circuit.num_qubits
        if n_states > dim:
            raise ValidationError(
                f"num_states ({n_states}) cannot exceed Hilbert space dimension ({dim})."
            )
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")

        self.circuit = circuit
        self.hamiltonian = hamiltonian
        self.parameters = (
            tuple(p.name if hasattr(p, "name") else p for p in parameters)
            if parameters is not None
            else tuple(circuit.parameters)
        )
        if not self.parameters:
            raise ValidationError("VariationalQuantumDeflation requires a parameterized circuit.")
        self.num_states = n_states
        self.betas = betas
        self.seed = int(seed)

    def _hamiltonian_matrix(self):
        import numpy as np

        from ..ir.observables import (
            Hamiltonian,
            PauliString,
            SparseHamiltonian,
            SparsePauliString,
            _pauli_sites,
            _pauli_terms,
        )

        n_q = self.circuit.num_qubits
        dim = 1 << n_q
        if isinstance(self.hamiltonian, np.ndarray):
            h = np.asarray(self.hamiltonian, dtype=np.complex128)
            if h.shape != (dim, dim):
                raise ValidationError(
                    f"Hamiltonian matrix must have shape {(dim, dim)}; got {h.shape}."
                )
            return 0.5 * (h + h.conj().T)

        if not isinstance(
            self.hamiltonian, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            raise ValidationError(
                "hamiltonian must be a PauliString, Hamiltonian, SparseHamiltonian, or ndarray."
            )

        idx = np.arange(dim, dtype=np.int64)
        h = np.zeros((dim, dim), dtype=np.complex128)
        for term in _pauli_terms(self.hamiltonian):
            if isinstance(term, PauliString):
                if len(term.paulis) != n_q:
                    raise ValidationError(
                        f"PauliString qubit width ({len(term.paulis)}) must match "
                        f"circuit num_qubits ({n_q})."
                    )
            elif isinstance(term, SparsePauliString):
                if term.num_qubits != n_q:
                    raise ValidationError(
                        f"SparsePauliString qubit width ({term.num_qubits}) must match "
                        f"circuit num_qubits ({n_q})."
                    )
            coeff = float(getattr(term, "coefficient", getattr(term, "coeff", 1.0)))
            site_map = dict(_pauli_sites(term))
            if any(q < 0 or q >= n_q for q in site_map):
                raise ValidationError(f"Pauli term acts on qubit index outside [0, {n_q - 1}].")
            pstr = "".join(site_map.get(q, "I") for q in range(n_q))
            partner, p_coeff = _pauli_action_plan(pstr)
            h[idx, partner] += coeff * p_coeff
        return 0.5 * (h + h.conj().T)

    def _statevector(self, theta):
        if _can_use_fast_numpy_circuit(self.circuit, self.parameters):
            return _batched_forward_states(self.circuit, self.parameters, theta)[0]
        from ..sim.dense import statevector as _dense_sv

        bind = {name: float(val) for name, val in zip(self.parameters, theta, strict=False)}
        return np.asarray(_dense_sv(self.circuit.bind(bind)), dtype=np.complex128).reshape(-1)

    def run(
        self,
        *,
        steps: int,
        lr: float,
        restarts: int,
    ) -> VQDResult:
        """Sequentially find the lowest ``num_states`` eigenstates via deflated VQE."""
        import numpy as np

        n_steps = integer(steps, "steps", 1)
        n_restarts = integer(restarts, "restarts", 1)
        if not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
            raise ValidationError(f"lr must be positive and finite; got {lr!r}.")

        h_mat = self._hamiltonian_matrix()
        n_p = len(self.parameters)

        # Calibrate beta_j > spectral width if not explicitly provided
        if self.betas is None:
            # Gershgorin upper bound on spectral width without full diagonalization
            diag = np.real(np.diag(h_mat))
            off = np.sum(np.abs(h_mat), axis=1) - np.abs(diag)
            width_bound = float(np.max(diag + off) - np.min(diag - off))
            beta_val = max(2.0 * width_bound + 2.0, 4.0)
            beta_tuple = tuple(beta_val for _ in range(max(self.num_states - 1, 0)))
        elif isinstance(self.betas, (int, float)):
            b_val = float(self.betas)
            if not math.isfinite(b_val) or b_val <= 0:
                raise ValidationError(f"betas must be positive; got {self.betas!r}.")
            beta_tuple = tuple(b_val for _ in range(max(self.num_states - 1, 0)))
        else:
            beta_tuple = tuple(float(b) for b in self.betas)
            if len(beta_tuple) < max(self.num_states - 1, 0):
                raise ValidationError("betas sequence length must be at least num_states - 1.")
            if any((not math.isfinite(b)) or b <= 0 for b in beta_tuple):
                raise ValidationError("All betas must be positive and finite.")
            beta_tuple = beta_tuple[: max(self.num_states - 1, 0)]

        rng = np.random.default_rng(self.seed)
        found_states: list[np.ndarray] = []
        found_energies: list[float] = []
        found_params: list[np.ndarray] = []
        all_histories: list[tuple[float, ...]] = []

        eps_fd = 1e-6
        inv_2eps = 1.0 / (2.0 * eps_fd)
        b1, b2, eps_adam = 0.9, 0.999, 1e-8
        lr_f = float(lr)
        use_batched = (
            _can_use_fast_numpy_circuit(self.circuit, self.parameters)
            and type(self)._statevector is VariationalQuantumDeflation._statevector
        )
        h_mat_t = np.ascontiguousarray(h_mat.T)
        if use_batched:
            theta_batch = np.empty((1 + 2 * n_p, n_p), dtype=np.float64)
            p_idx = np.arange(n_p)
            plus_rows = np.arange(1, 1 + 2 * n_p, 2)
            minus_rows = np.arange(2, 1 + 2 * n_p, 2)

        for _k in range(self.num_states):
            best_loss = float("inf")
            best_theta = None
            best_sv = None
            best_energy = float("inf")
            best_hist: list[float] = []
            prev_conj_t = (
                np.ascontiguousarray(np.stack(found_states, axis=0).conj().T)
                if found_states
                else None
            )
            beta_vec = (
                np.asarray(beta_tuple[: len(found_states)], dtype=np.float64)
                if found_states
                else None
            )

            def _loss_and_energy(th_vec, prev_conj_t=prev_conj_t, beta_vec=beta_vec):
                sv = self._statevector(th_vec)
                en = float(np.real(np.vdot(sv, h_mat @ sv)))
                pen = 0.0
                if prev_conj_t is not None:
                    ov = sv @ prev_conj_t
                    pen = float(np.dot(ov.real * ov.real + ov.imag * ov.imag, beta_vec))
                return en + pen, en, sv

            for _ in range(n_restarts):
                theta = rng.uniform(-math.pi, math.pi, size=n_p).astype(np.float64)
                m_v = np.zeros(n_p, dtype=np.float64)
                v_v = np.zeros(n_p, dtype=np.float64)
                hist: list[float] = []

                for step in range(1, n_steps + 1):
                    if use_batched:
                        theta_batch[:] = theta[None, :]
                        theta_batch[plus_rows, p_idx] += eps_fd
                        theta_batch[minus_rows, p_idx] -= eps_fd
                        svs = _batched_forward_states(self.circuit, self.parameters, theta_batch)
                        h_svs = svs @ h_mat_t
                        losses = np.real(np.sum(svs.conj() * h_svs, axis=1))
                        if prev_conj_t is not None:
                            ov = svs @ prev_conj_t
                            losses += (ov.real * ov.real + ov.imag * ov.imag) @ beta_vec
                        hist.append(float(losses[0]))
                        grad = (losses[1::2] - losses[2::2]) * inv_2eps
                    else:
                        loss_val, _, _ = _loss_and_energy(theta)
                        hist.append(loss_val)
                        grad = np.empty(n_p, dtype=np.float64)
                        for i in range(n_p):
                            tp = theta.copy()
                            tp[i] += eps_fd
                            tm = theta.copy()
                            tm[i] -= eps_fd
                            lp, _, _ = _loss_and_energy(tp)
                            lm, _, _ = _loss_and_energy(tm)
                            grad[i] = (lp - lm) * inv_2eps

                    m_v *= b1
                    m_v += (1.0 - b1) * grad
                    v_v *= b2
                    v_v += (1.0 - b2) * (grad * grad)
                    # Cosine annealing for tight final convergence
                    lr_t = lr_f * (
                        0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / n_steps))
                    )
                    step_scale = lr_t / (1.0 - b1**step)
                    v_corr = 1.0 / math.sqrt(1.0 - b2**step)
                    theta -= step_scale * m_v / (np.sqrt(v_v) * v_corr + eps_adam)

                final_loss, final_en, final_sv = _loss_and_energy(theta)
                hist.append(final_loss)
                if final_loss < best_loss:
                    best_loss = final_loss
                    best_theta = theta.copy()
                    best_sv = final_sv.copy()
                    best_energy = final_en
                    best_hist = hist

            found_states.append(best_sv)
            found_energies.append(best_energy)
            found_params.append(best_theta)
            all_histories.append(tuple(float(v) for v in best_hist))

        states_arr = np.stack(found_states, axis=0)
        gram = states_arr.conj() @ states_arr.T
        overlap_matrix = (gram.real * gram.real + gram.imag * gram.imag).astype(np.float64)

        return VQDResult(
            eigenvalues=tuple(float(e) for e in found_energies),
            eigenstates=states_arr,
            parameters_list=tuple(found_params),
            overlap_matrix=overlap_matrix,
            num_states=self.num_states,
            betas=beta_tuple,
            loss_histories=tuple(all_histories),
        )


@dataclass(frozen=True)
class QSEResult:
    """Result of Quantum Subspace Expansion (McClean et al. 2017; Colless et al. 2018)."""

    eigenvalues: tuple[float, ...]
    eigenvectors: Any
    ground_energy: float
    raw_energy: float
    energy_improvement: float
    subspace_dim: int
    effective_rank: int
    overlap_condition_number: float
    hamiltonian_subspace: Any
    overlap_matrix: Any


class QuantumSubspaceExpansion:
    r"""Quantum Subspace Expansion (QSE) for error-mitigated ground & excited states.

    Implements McClean et al., *PRA* 95, 042308 (2017) & Colless et al., *PRX* 8,
    011021 (2018). Given a reference statevector :math:`|\psi\rangle` or noisy
    density matrix :math:`\rho` and a quantum excitation operator basis
    :math:`\{E_\alpha\}_{\alpha=0}^{K-1}` (defaulting to :math:`\{I\}` plus all
    single-qubit Pauli excitations :math:`\{X_q, Y_q, Z_q\}`), QSE evaluates the
    quantum subspace matrices

    .. math::
        H_{\alpha\beta} = \operatorname{Tr}(\rho E_\alpha^\dagger H E_\beta),
        \qquad
        S_{\alpha\beta} = \operatorname{Tr}(\rho E_\alpha^\dagger E_\beta)

    and solves the regularized generalized eigenvalue problem
    :math:`H c = E S c` via canonical Lowdin orthogonalization
    (:math:`S^{-1/2} H S^{-1/2}`), simultaneously mitigating incoherent/coherent
    noise on the ground state and extracting excited-state energies without adding
    circuit depth or ancilla qubits.
    """

    def __init__(
        self,
        hamiltonian,
        *,
        num_qubits: int | None = None,
        excitations=None,
        rcond: float = 1e-6,
    ):
        from ..ir.observables import Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString

        if not isinstance(rcond, (int, float)) or not math.isfinite(rcond) or rcond <= 0:
            raise ValidationError(f"rcond must be positive and finite; got {rcond!r}.")
        self.hamiltonian = hamiltonian
        self.rcond = float(rcond)

        if isinstance(
            hamiltonian, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            n_q = (
                hamiltonian.num_qubits
                if hasattr(hamiltonian, "num_qubits")
                else len(hamiltonian.paulis)
            )
        elif num_qubits is not None:
            n_q = integer(num_qubits, "num_qubits", 1)
        else:
            import numpy as np

            arr = np.asarray(hamiltonian)
            if (
                arr.ndim != 2
                or arr.shape[0] != arr.shape[1]
                or (arr.shape[0] & (arr.shape[0] - 1)) != 0
            ):
                raise ValidationError(
                    "Cannot infer num_qubits from hamiltonian; pass num_qubits explicitly."
                )
            n_q = arr.shape[0].bit_length() - 1
        self.num_qubits = int(n_q)

        if excitations is None:
            ops = ["I" * self.num_qubits]
            for q in range(self.num_qubits):
                for p in ("X", "Y", "Z"):
                    word = ["I"] * self.num_qubits
                    word[q] = p
                    ops.append("".join(word))
            self.excitations = tuple(ops)
        else:
            self.excitations = tuple(
                e.paulis if isinstance(e, PauliString) else str(e) for e in excitations
            )
            if not self.excitations or any(len(w) != self.num_qubits for w in self.excitations):
                raise ValidationError(
                    f"All excitation Pauli strings must have length {self.num_qubits}."
                )

    def _pauli_matrix(self, word: str):
        return _fast_pauli_matrix(word)

    def _hamiltonian_matrix(self):
        from ..ir.observables import (
            Hamiltonian,
            PauliString,
            SparseHamiltonian,
            SparsePauliString,
            _pauli_sites,
            _pauli_terms,
        )

        dim = 1 << self.num_qubits
        if isinstance(self.hamiltonian, np.ndarray):
            h = np.asarray(self.hamiltonian, dtype=np.complex128)
            if h.shape != (dim, dim):
                raise ValidationError(
                    f"Hamiltonian matrix must have shape {(dim, dim)}; got {h.shape}."
                )
            return 0.5 * (h + h.conj().T)
        if not isinstance(
            self.hamiltonian, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            raise ValidationError(
                "hamiltonian must be a PauliString, Hamiltonian, SparseHamiltonian, or ndarray."
            )
        idx = np.arange(dim, dtype=np.int64)
        h = np.zeros((dim, dim), dtype=np.complex128)
        for term in _pauli_terms(self.hamiltonian):
            coeff = float(getattr(term, "coefficient", getattr(term, "coeff", 1.0)))
            word = ["I"] * self.num_qubits
            for q, lbl in _pauli_sites(term):
                word[q] = lbl
            partner, p_coeff = _pauli_action_plan("".join(word))
            h[idx, partner] += coeff * p_coeff
        return 0.5 * (h + h.conj().T)

    def solve(self, state_or_rho) -> QSEResult:
        """Solve the QSE generalized eigenvalue problem for a statevector or density matrix."""
        import numpy as np

        arr = np.asarray(state_or_rho, dtype=np.complex128)
        if not np.all(np.isfinite(arr)):
            raise ValidationError("state_or_rho must contain only finite values.")
        dim = 1 << self.num_qubits
        if arr.ndim == 1 and arr.shape[0] == dim:
            norm = float(np.linalg.norm(arr))
            if not math.isfinite(norm) or norm <= 1e-15:
                raise ValidationError("Statevector must have finite non-zero norm.")
            sv = arr / norm
            is_pure = True
        elif arr.ndim == 2 and arr.shape == (dim, dim):
            rho = 0.5 * (arr + arr.conj().T)
            tr = float(np.real(np.trace(rho)))
            if not math.isfinite(tr) or tr <= 1e-15:
                raise ValidationError("Density matrix must have finite positive trace.")
            rho = rho / tr
            if not np.all(np.isfinite(rho)):
                raise ValidationError("Density matrix must contain only finite values.")
            min_eig = float(np.min(np.linalg.eigvalsh(rho)))
            if not math.isfinite(min_eig) or min_eig < -1e-9:
                raise ValidationError(
                    f"Density matrix must be positive semi-definite; "
                    f"got min eigenvalue {min_eig:.3e}."
                )
            is_pure = False
        else:
            raise ValidationError(
                f"state_or_rho must be a statevector of length {dim} or density "
                f"matrix of shape {(dim, dim)}."
            )

        h_mat = self._hamiltonian_matrix()
        k_dim = len(self.excitations)
        plans = [_pauli_action_plan(w) for w in self.excitations]

        if is_pure:
            raw_energy = float(np.real(np.vdot(sv, h_mat @ sv)))
            # Basis vectors |phi_a> = E_a |psi> in O(K * 2^n)
            basis = np.empty((dim, k_dim), dtype=np.complex128)
            for a, (partner, p_coeff) in enumerate(plans):
                basis[:, a] = p_coeff * sv[partner]
            s_sub = basis.conj().T @ basis
            h_sub = basis.conj().T @ (h_mat @ basis)
        else:
            raw_energy = float(np.real(np.einsum("ij,ji->", rho, h_mat)))
            # Since E_a is Hermitian Pauli: (E_a @ X)[i, :] = p_coeff[i] * X[partner[i], :]
            # S_ab = Tr((E_b rho) E_a) = sum_{ij} conj((E_a)_{ij}) (E_b rho)_{ij}
            # H_ab = Tr((E_b rho) (E_a H)) = sum_{ij} conj((H E_a)_{ij}) (E_b rho)_{ij}
            idx_dim = np.arange(dim, dtype=np.int64)
            e_rho_flat = np.empty((k_dim, dim * dim), dtype=np.complex128)
            e_flat = np.zeros((k_dim, dim, dim), dtype=np.complex128)
            h_e_flat = np.empty((k_dim, dim * dim), dtype=np.complex128)
            for a, (partner, p_coeff) in enumerate(plans):
                e_rho_flat[a] = (p_coeff[:, None] * rho[partner, :]).reshape(-1)
                e_flat[a, idx_dim, partner] = p_coeff
                # (H E_a)_{ij} = H_{i, partner[j]} * p_coeff[j] (since E_a is Hermitian)
                h_e_flat[a] = (h_mat[:, partner] * p_coeff.conj()[None, :]).reshape(-1)
            s_sub = e_flat.reshape(k_dim, -1).conj() @ e_rho_flat.T
            h_sub = h_e_flat.conj() @ e_rho_flat.T

        s_sub = 0.5 * (s_sub + s_sub.conj().T)
        h_sub = 0.5 * (h_sub + h_sub.conj().T)

        s_evals, s_evecs = np.linalg.eigh(s_sub)
        s_max = float(np.max(s_evals))
        keep = s_evals > max(self.rcond * max(s_max, 1.0), 1e-14)
        eff_rank = int(np.sum(keep))
        if eff_rank == 0:
            raise ValidationError("QSE overlap matrix S is numerically rank-zero.")

        s_kept = s_evals[keep]
        cond_num = float(np.max(s_kept) / np.min(s_kept))
        x_mat = s_evecs[:, keep] / np.sqrt(s_kept)[None, :]
        h_eff = x_mat.conj().T @ h_sub @ x_mat
        h_eff = 0.5 * (h_eff + h_eff.conj().T)
        evals, evecs_eff = np.linalg.eigh(h_eff)
        evecs = x_mat @ evecs_eff

        ground_e = float(evals[0])
        return QSEResult(
            eigenvalues=tuple(float(e) for e in evals),
            eigenvectors=evecs,
            ground_energy=ground_e,
            raw_energy=raw_energy,
            energy_improvement=float(raw_energy - ground_e),
            subspace_dim=k_dim,
            effective_rank=eff_rank,
            overlap_condition_number=cond_num,
            hamiltonian_subspace=h_sub,
            overlap_matrix=s_sub,
        )


@dataclass(frozen=True)
class QSVTResult:
    """Result of Quantum Singular Value Transformation (Gilyen et al. 2019)."""

    transformed_state: Any
    block_operator: Any
    phases: tuple[float, ...]
    degree: int
    success_probability: float
    scalar_max_error: float | None = None
    operator_error: float | None = None


class QuantumSingularValueTransformation:
    r"""Quantum Singular Value Transformation (QSVT) & QSP Phase Synthesis.

    Implements Gilyen et al., *STOC* 2019 & Martyn et al., *PRX Quantum* 2, 040203
    (2021). Given a normalized Hermitian operator :math:`A` (:math:`\|A\|_2 \le 1`),
    constructs the exact :math:`(n+1)`-qubit block-encoding unitary

    .. math::
        U_A = \begin{pmatrix} A & \sqrt{I - A^2} \\ \sqrt{I - A^2} & -A \end{pmatrix}

    and applies alternating projector-controlled signal-processing phase rotations
    :math:`\Pi_{\phi_k} = \operatorname{diag}(e^{i\phi_k} I, e^{-i\phi_k} I)`:

    .. math::
        U_{\mathrm{QSVT}}(\Phi) = \Pi_{\phi_0} \prod_{j=1}^{d} \left( U_A \, \Pi_{\phi_j} \right)

    whose top-left block :math:`\langle 0 | U_{\mathrm{QSVT}}(\Phi) | 0 \rangle`
    applies an exact parity-definite degree-:math:`d` polynomial :math:`P(A)`
    directly to the singular values/eigenvalues of :math:`A` in Hilbert space
    (unifying Hamiltonian simulation, matrix inversion, threshold/sign filters,
    and quantum polynomial activation layers).
    """

    def __init__(self, degree: int = 5):
        self.degree = integer(degree, "degree", 1)

    @staticmethod
    def qsp_polynomial(x, phases) -> Any:
        """Evaluate the exact scalar QSP polynomial P(x) = <0|U_QSP(x; Phi)|0>."""
        import numpy as np

        x_arr = np.asarray(x, dtype=np.float64)
        phi = np.asarray(phases, dtype=np.float64).reshape(-1)
        if phi.size < 2:
            raise ValidationError("phases must have length >= 2 (degree + 1).")
        if np.any(np.abs(x_arr) > 1.0 + 1e-12):
            raise ValidationError("QSP scalar argument x must satisfy |x| <= 1.")
        x_c = np.clip(x_arr, -1.0, 1.0)
        y_c = np.sqrt(np.maximum(1.0 - x_c * x_c, 0.0))

        # Initialize M = Pi(phi_0) on each x
        e0 = np.exp(1j * phi[0])
        e0c = np.conj(e0)
        m00 = np.full(x_c.shape, e0, dtype=np.complex128)
        m01 = np.zeros(x_c.shape, dtype=np.complex128)
        m10 = np.zeros(x_c.shape, dtype=np.complex128)
        m11 = np.full(x_c.shape, e0c, dtype=np.complex128)

        for ph in phi[1:]:
            # Multiply on right by W(x) = [[x, y], [y, -x]] then Pi(ph) = diag(ep, ep*)
            t00 = m00 * x_c + m01 * y_c
            t01 = m00 * y_c - m01 * x_c
            t10 = m10 * x_c + m11 * y_c
            t11 = m10 * y_c - m11 * x_c
            ep = np.exp(1j * ph)
            epc = np.conj(ep)
            m00, m01 = t00 * ep, t01 * epc
            m10, m11 = t10 * ep, t11 * epc
        return m00

    def synthesize_phases(
        self,
        target_fn,
        *,
        domain: tuple[float, float],
        num_points: int,
        steps: int,
        lr: float,
        restarts: int,
        seed: int | None = None,
    ) -> tuple[tuple[float, ...], float]:
        """Synthesize QSP/QSVT phase angles Phi so Re(P(x)) approximates target_fn(x)."""
        seed = resolve_seed(seed)
        import numpy as np

        lo, hi = float(domain[0]), float(domain[1])
        if not (-1.0 <= lo < hi <= 1.0):
            raise ValidationError("domain must satisfy -1.0 <= lo < hi <= 1.0.")
        n_pts = integer(num_points, "num_points", 5)
        n_steps = integer(steps, "steps", 10)
        n_restarts = integer(restarts, "restarts", 1)
        if not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
            raise ValidationError("lr must be positive and finite.")

        # Chebyshev-Lobatto nodes mapped to [lo, hi] for near-minimax approximation
        k_idx = np.arange(n_pts, dtype=np.float64)
        cheb = np.cos(math.pi * k_idx / max(n_pts - 1, 1))
        xs = 0.5 * (lo + hi) + 0.5 * (hi - lo) * cheb
        ys = np.asarray([float(target_fn(float(xv))) for xv in xs], dtype=np.float64)
        if np.max(np.abs(ys)) > 1.0 + 1e-9:
            raise ValidationError(
                "target_fn(x) must satisfy |f(x)| <= 1 on domain for unitary QSVT."
            )

        d = self.degree
        rng = np.random.default_rng(int(seed))
        x_c = np.clip(xs, -1.0, 1.0)
        y_c = np.sqrt(np.maximum(1.0 - x_c * x_c, 0.0))

        n_p_buf = d + 1
        n_x = x_c.size
        p00_buf = np.empty((n_p_buf, n_x), dtype=np.complex128)
        p01_buf = np.empty((n_p_buf, n_x), dtype=np.complex128)
        scale = 2.0 / float(n_x)
        1.0 / float(n_x)

        def _loss_and_grad(phi: np.ndarray) -> tuple[float, np.ndarray]:
            # Only top row (p00, p01) of L_j and left column (r00, r10) of R_j contribute to P(x)
            ep = np.exp(1j * phi)
            epc = np.conj(ep)
            p00_buf[0] = ep[0]
            p01_buf[0] = 0.0
            for j in range(1, n_p_buf):
                a00 = p00_buf[j - 1]
                a01 = p01_buf[j - 1]
                p00_buf[j] = (a00 * x_c + a01 * y_c) * ep[j]
                p01_buf[j] = (a00 * y_c - a01 * x_c) * epc[j]

            diff = p00_buf[-1].real - ys
            loss = float(np.mean(diff * diff))

            grad = np.empty(n_p_buf, dtype=np.float64)
            r00 = np.ones(n_x, dtype=np.complex128)
            r10 = np.zeros(n_x, dtype=np.complex128)
            for j in range(n_p_buf - 1, -1, -1):
                dp_j = 1j * (p00_buf[j] * r00 - p01_buf[j] * r10)
                grad[j] = float(scale * np.sum(diff * dp_j.real))
                if j > 0:
                    pr00 = ep[j] * r00
                    pr10 = epc[j] * r10
                    r00 = x_c * pr00 + y_c * pr10
                    r10 = y_c * pr00 - x_c * pr10
            return loss, grad

        best_loss = float("inf")
        best_phi = None
        b1, b2, eps_a = 0.9, 0.999, 1e-8
        lr_f = float(lr)

        for r_idx in range(n_restarts):
            if r_idx == 0:
                phi = np.zeros(d + 1, dtype=np.float64)
                phi[0] = 0.25 * math.pi
                phi[-1] = -0.25 * math.pi
                phi += rng.normal(0.0, 0.15, size=d + 1)
            else:
                phi = rng.uniform(-math.pi, math.pi, size=d + 1).astype(np.float64)
            m_v = np.zeros_like(phi)
            v_v = np.zeros_like(phi)
            for step in range(1, n_steps + 1):
                loss, grad = _loss_and_grad(phi)
                if loss < best_loss:
                    best_loss = loss
                    best_phi = phi.copy()
                if loss < 1e-13:
                    break
                m_v *= b1
                m_v += (1.0 - b1) * grad
                v_v *= b2
                v_v += (1.0 - b2) * (grad * grad)
                m_h = m_v / (1.0 - b1**step)
                v_h = v_v / (1.0 - b2**step)
                lr_t = lr_f * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / n_steps)))
                phi -= lr_t * m_h / (np.sqrt(v_h) + eps_a)

        from scipy.optimize import minimize

        res_bfgs = minimize(
            _loss_and_grad,
            best_phi,
            method="BFGS",
            jac=True,
            options={"gtol": 1e-10, "maxiter": 120},
        )
        if float(res_bfgs.fun) < best_loss and np.all(np.isfinite(res_bfgs.x)):
            best_phi = np.asarray(res_bfgs.x, dtype=np.float64)

        p_final = self.qsp_polynomial(xs, best_phi)
        max_err = float(np.max(np.abs(p_final.real - ys)))
        return tuple(float(v) for v in best_phi), max_err

    @staticmethod
    def block_encoding(matrix) -> Any:
        """Build exact (n+1)-qubit unitary block encoding U_A for Hermitian A (||A||_2 <= 1)."""
        import numpy as np

        a = np.asarray(matrix, dtype=np.complex128)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
            raise ValidationError("matrix must be a square 2D array of size >= 2.")
        if not np.all(np.isfinite(a)):
            raise ValidationError("matrix must contain only finite values.")
        if not np.allclose(a, a.conj().T, atol=1e-10):
            raise ValidationError("Block encoding requires a Hermitian matrix.")
        a = 0.5 * (a + a.conj().T)
        evals, evecs = np.linalg.eigh(a)
        if float(np.max(np.abs(evals))) > 1.0 + 1e-9:
            raise ValidationError("Block encoding requires spectral norm ||A||_2 <= 1.")
        evals_c = np.clip(evals, -1.0, 1.0)
        sqrt_comp = (
            evecs * np.sqrt(np.maximum(1.0 - evals_c * evals_c, 0.0))[None, :]
        ) @ evecs.conj().T
        top = np.hstack([a, sqrt_comp])
        bot = np.hstack([sqrt_comp, -a])
        return np.vstack([top, bot])

    def apply(
        self,
        matrix,
        state,
        phases,
        *,
        target_fn=None,
        hermitian_part: bool = True,
    ) -> QSVTResult:
        """Apply QSVT polynomial P(A) to state |psi> via (n+1)-qubit block-encoded circuit."""
        import numpy as np

        a = np.asarray(matrix, dtype=np.complex128)
        d = a.shape[0]
        sv = np.asarray(state, dtype=np.complex128).reshape(-1)
        if sv.shape[0] != d:
            raise ValidationError(
                f"state length ({sv.shape[0]}) must match matrix dimension ({d})."
            )
        if not np.all(np.isfinite(sv)):
            raise ValidationError("state must contain only finite values.")
        phi = np.asarray(phases, dtype=np.float64).reshape(-1)
        if phi.size < 2 or not np.all(np.isfinite(phi)):
            raise ValidationError("phases must have length >= 2 and contain only finite values.")

        u_a = self.block_encoding(a)
        # Build full (n+1)-qubit QSVT unitary U_QSVT = Pi(phi_0) U_A Pi(phi_1) ... U_A Pi(phi_k)
        # Apply from right to left to the ancilla-|0> embedded state [sv, 0]
        ep = np.exp(1j * phi)
        epc = np.conj(ep)

        # Compute full block operator P(A) = <0|U_QSVT|0> via (2d x d) action on [I_d; 0]
        cur = np.zeros((2 * d, d), dtype=np.complex128)
        cur[:d, :].flat[:: d + 1] = ep[-1]
        for j in range(phi.size - 2, -1, -1):
            cur = u_a @ cur
            cur[:d] *= ep[j]
            cur[d:] *= epc[j]
        p_a = cur[:d, :]
        # Hermitian part Re(P(A)) = (P(A) + P(A)^dag)/2 (exact via LCU with conjugate phases)
        block_op = 0.5 * (p_a + p_a.conj().T) if hermitian_part else p_a
        out_vec = block_op @ sv
        success_prob = float(np.real(np.vdot(out_vec, out_vec)))

        op_err = None
        if target_fn is not None:
            a_h = 0.5 * (a + a.conj().T)
            evals, evecs = np.linalg.eigh(a_h)
            f_evals = np.array([float(target_fn(float(ev))) for ev in evals], dtype=np.float64)
            f_a = (evecs * f_evals[None, :]) @ evecs.conj().T
            op_err = float(np.linalg.norm(block_op - f_a, ord=2))

        return QSVTResult(
            transformed_state=out_vec,
            block_operator=block_op,
            phases=tuple(float(v) for v in phi),
            degree=int(phi.size - 1),
            success_probability=success_prob,
            operator_error=op_err,
        )


@dataclass(frozen=True)
class VQLSResult:
    r"""Result of Variational Quantum Linear Solver (Bravo-Prieto et al., Quantum 2023)."""

    solution_state: "np.ndarray"
    parameters: dict[str, float]
    local_cost: float
    global_cost: float
    relative_residual: float
    fidelity: float
    condition_number: float
    cost_history: tuple[float, ...]


class VariationalQuantumLinearSolver:
    """Solve a linear system with a variational circuit and a local cost.

    The implementation follows the local-cost formulation of Bravo-Prieto et al.
    (Quantum 7, 1188, 2023) and uses parameter-shift gradients with an Adam
    warm start and BFGS refinement.
    """

    def __init__(
        self,
        ansatz: "Circuit",
        *,
        cost_type: str = "local",
        steps: int,
        lr: float,
        use_bfgs_polish: bool = True,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        from ..errors import ValidationError
        from ..ir.core import Circuit

        if not isinstance(ansatz, Circuit):
            raise ValidationError("ansatz must be an OpenQML Circuit.")
        if cost_type not in ("local", "global"):
            raise ValidationError("cost_type must be 'local' or 'global'.")
        self.ansatz = ansatz
        self.num_qubits = ansatz.num_qubits
        self.param_names = tuple(str(p) for p in ansatz.parameters)
        if not self.param_names:
            raise ValidationError("ansatz must contain at least one free parameter.")
        self.cost_type = cost_type
        self.steps = integer(steps, "steps", 1)
        if (
            isinstance(lr, (bool, np.bool_))
            or not isinstance(lr, (int, float, np.integer, np.floating))
            or not math.isfinite(float(lr))
            or float(lr) <= 0.0
        ):
            raise ValidationError(f"lr must be positive and finite; got {lr!r}.")
        self.lr = float(lr)
        self.use_bfgs_polish = bool(use_bfgs_polish)
        self.seed = int(seed)
        self._cached_adjoint_plan = None
        self._adjoint_checked = False
        self._fast_state = _can_use_fast_numpy_circuit(self.ansatz, self.param_names)

    @staticmethod
    def _build_local_projector(num_qubits: int, b_unitary: "np.ndarray") -> "np.ndarray":
        dim = 1 << num_qubits
        idx = np.arange(dim, dtype=np.int64)
        diag_proj = np.zeros(dim, dtype=np.float64)
        inv_nq = 1.0 / float(num_qubits)
        for j in range(num_qubits):
            bit_shift = num_qubits - 1 - j
            diag_proj += (((idx >> bit_shift) & 1) == 0) * inv_nq
        return (b_unitary * diag_proj[None, :]) @ b_unitary.conj().T

    @staticmethod
    def _state_prep_unitary(b_vec: "np.ndarray") -> "np.ndarray":
        import numpy as np

        dim = b_vec.shape[0]
        e0 = np.zeros(dim, dtype=np.complex128)
        e0[0] = 1.0
        phase = np.exp(-1j * np.angle(b_vec[0])) if abs(b_vec[0]) > 1e-15 else 1.0
        b_ph = b_vec * phase
        diff = e0 - b_ph
        nrm = float(np.linalg.norm(diff))
        if nrm < 1e-14:
            u = np.eye(dim, dtype=np.complex128)
        else:
            v = diff / nrm
            u = np.eye(dim, dtype=np.complex128) - 2.0 * np.outer(v, v.conj())
        return u * np.conj(phase)

    def _build_cost_and_grad(self, a_mat: "np.ndarray", b_unit: "np.ndarray"):
        import numpy as np

        from ..autodiff.adjoint import AdjointPlan, _forward, _reverse
        from ..errors import ResourceError, ValidationError
        from ..ir.observables import PauliString
        from ..sim.dense import statevector

        u_b = self._state_prep_unitary(b_unit)
        ada = a_mat.conj().T @ a_mat
        p_loc = None
        if self.cost_type == "local":
            p_loc = self._build_local_projector(self.num_qubits, u_b)
            h_num = a_mat.conj().T @ p_loc @ a_mat
        else:
            h_num = a_mat.conj().T @ np.outer(b_unit, b_unit.conj()) @ a_mat
        self._last_p_loc = p_loc
        h_num = 0.5 * (h_num + h_num.conj().T)
        ada = 0.5 * (ada + ada.conj().T)
        n_p = len(self.param_names)

        def _state(vec):
            if self._fast_state:
                return _batched_forward_states(self.ansatz, self.param_names, vec)[0]
            bind = {name: float(val) for name, val in zip(self.param_names, vec, strict=False)}
            return np.asarray(statevector(self.ansatz.bind(bind)), dtype=np.complex128).reshape(-1)

        if not self._adjoint_checked:
            try:
                self._cached_adjoint_plan = AdjointPlan(
                    self.ansatz,
                    (PauliString("I" * self.num_qubits),),
                    parameters=self.param_names,
                )
            except (ValidationError, ResourceError):
                self._cached_adjoint_plan = None
            self._adjoint_checked = True
        adjoint_plan = self._cached_adjoint_plan
        use_adjoint = adjoint_plan is not None

        def _cost_only(vec):
            psi = _state(vec)
            num = float(np.real(np.vdot(psi, h_num @ psi)))
            den = max(float(np.real(np.vdot(psi, ada @ psi))), 1e-15)
            return 1.0 - num / den

        def _cost_and_grad(vec):
            nonlocal use_adjoint
            vec = np.asarray(vec, dtype=np.float64).reshape(-1)
            if use_adjoint and adjoint_plan is not None:
                try:
                    bindings = {
                        name: np.asarray([float(val)], dtype=np.float64)
                        for name, val in zip(self.param_names, vec, strict=False)
                    }
                    state = _forward(self.ansatz, bindings, 1)
                    psi = state[0]
                    h_psi = h_num @ psi
                    ada_psi = ada @ psi
                    num = float(np.real(np.vdot(psi, h_psi)))
                    den = max(float(np.real(np.vdot(psi, ada_psi))), 1e-15)
                    cost = 1.0 - num / den
                    costate_vec = (num / (den * den)) * ada_psi - (1.0 / den) * h_psi
                    costate = np.ascontiguousarray(costate_vec.reshape(1, -1), dtype=np.complex128)
                    grad = _reverse(
                        self.ansatz,
                        bindings,
                        state,
                        costate,
                        adjoint_plan._derivatives,
                        n_p,
                    )[0].astype(np.float64, copy=False)
                    return cost, grad
                except (ValidationError, ResourceError):
                    use_adjoint = False

            psi = _state(vec)
            num = float(np.real(np.vdot(psi, h_num @ psi)))
            den = max(float(np.real(np.vdot(psi, ada @ psi))), 1e-15)
            cost = 1.0 - num / den
            grad = np.empty(n_p, dtype=np.float64)
            eps_fd = 1e-6
            for k in range(n_p):
                vp = vec.copy()
                vm = vec.copy()
                vp[k] += eps_fd
                vm[k] -= eps_fd
                grad[k] = (_cost_only(vp) - _cost_only(vm)) / (2.0 * eps_fd)
            return cost, grad

        return u_b, h_num, ada, _state, _cost_and_grad

    def solve(
        self,
        A: "np.ndarray",
        b: "np.ndarray",
        *,
        init_params: "Sequence[float] | np.ndarray | None" = None,
    ) -> VQLSResult:
        """Solve A |x> = |b> variationally and verify exact residual & fidelity."""
        import numpy as np

        from ..errors import ValidationError

        a_mat = np.asarray(A, dtype=np.complex128)
        dim = 1 << self.num_qubits
        if a_mat.shape != (dim, dim) or not np.all(np.isfinite(a_mat)):
            raise ValidationError(f"A must be a finite ({dim}, {dim}) matrix.")
        b_arr = np.asarray(b, dtype=np.complex128).reshape(-1)
        if b_arr.shape != (dim,) or not np.all(np.isfinite(b_arr)):
            raise ValidationError(f"b must be a finite length-{dim} vector.")
        b_norm = float(np.linalg.norm(b_arr))
        if b_norm <= 1e-15:
            raise ValidationError("b must be non-zero.")
        b_unit = b_arr / b_norm

        svals = np.linalg.svd(a_mat, compute_uv=False)
        if svals[-1] <= 1e-12 * max(float(svals[0]), 1.0):
            raise ValidationError("A must be non-singular (full rank).")
        cond = float(svals[0] / svals[-1])
        x_exact = np.linalg.solve(a_mat, b_unit)
        x_exact = x_exact / max(float(np.linalg.norm(x_exact)), 1e-15)

        n_p = len(self.param_names)
        rng = np.random.default_rng(self.seed)
        if init_params is None:
            theta = rng.uniform(-0.4, 0.4, size=n_p).astype(np.float64)
        else:
            theta = np.asarray(init_params, dtype=np.float64).reshape(-1).copy()
            if theta.shape[0] != n_p:
                raise ValidationError(f"init_params must have length {n_p}.")

        u_b, h_num, ada, _state, _cost_and_grad = self._build_cost_and_grad(a_mat, b_unit)
        p_loc_cached = getattr(self, "_last_p_loc", None)

        m_v = np.zeros(n_p, dtype=np.float64)
        v_v = np.zeros(n_p, dtype=np.float64)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        history: list[float] = []
        best_cost = float("inf")
        best_theta = theta.copy()

        for step in range(1, self.steps + 1):
            c_val, g_val = _cost_and_grad(theta)
            history.append(c_val)
            if c_val < best_cost:
                best_cost = c_val
                best_theta = theta.copy()
            if c_val < 1e-10:
                break
            m_v *= beta1
            m_v += (1.0 - beta1) * g_val
            v_v *= beta2
            v_v += (1.0 - beta2) * (g_val * g_val)
            step_scale = self.lr / (1.0 - beta1**step)
            v_corr = 1.0 / math.sqrt(1.0 - beta2**step)
            theta -= step_scale * m_v / (np.sqrt(v_v) * v_corr + eps)

        theta = best_theta.copy()
        if self.use_bfgs_polish and best_cost > 1e-10:
            h_inv = np.eye(n_p, dtype=np.float64)
            c_cur, g_cur = _cost_and_grad(theta)
            for _ in range(30):
                if c_cur < 1e-10 or float(np.linalg.norm(g_cur)) < 1e-8:
                    break
                direction = -(h_inv @ g_cur)
                g_dot_d = float(np.dot(g_cur, direction))
                if g_dot_d >= 0.0:
                    direction = -g_cur
                    h_inv = np.eye(n_p, dtype=np.float64)
                    g_dot_d = -float(np.dot(g_cur, g_cur))
                alpha_ls = 1.0
                accepted = False
                for _ in range(12):
                    cand = theta + alpha_ls * direction
                    c_new, g_new = _cost_and_grad(cand)
                    if c_new <= c_cur + 1e-4 * alpha_ls * g_dot_d:
                        accepted = True
                        break
                    alpha_ls *= 0.5
                if not accepted:
                    break
                s_vec = alpha_ls * direction
                y_vec = g_new - g_cur
                sy = float(np.dot(s_vec, y_vec))
                theta = cand
                c_cur, g_cur = c_new, g_new
                history.append(c_cur)
                if sy > 1e-14:
                    rho = 1.0 / sy
                    hy = h_inv @ y_vec
                    yhy = float(np.dot(y_vec, hy))
                    h_inv += (rho * (1.0 + rho * yhy)) * np.outer(s_vec, s_vec) - rho * (
                        np.outer(s_vec, hy) + np.outer(hy, s_vec)
                    )

        psi_fin = _state(theta)
        a_psi = a_mat @ psi_fin
        a_norm = max(float(np.linalg.norm(a_psi)), 1e-15)
        a_psi_unit = a_psi / a_norm
        ov_b = np.vdot(b_unit, a_psi_unit)
        phase_align = np.exp(-1j * np.angle(ov_b)) if abs(ov_b) > 1e-15 else 1.0
        rel_res = float(np.linalg.norm(a_psi_unit * phase_align - b_unit))
        fidelity = float(abs(np.vdot(x_exact, psi_fin)) ** 2)

        p_loc_eval = (
            p_loc_cached
            if p_loc_cached is not None
            else self._build_local_projector(self.num_qubits, u_b)
        )
        loc_cost = 1.0 - float(np.real(np.vdot(a_psi, p_loc_eval @ a_psi))) / (a_norm * a_norm)
        glob_cost = 1.0 - float(abs(np.vdot(b_unit, a_psi_unit)) ** 2)

        return VQLSResult(
            solution_state=psi_fin,
            parameters={
                name: float(val) for name, val in zip(self.param_names, theta, strict=False)
            },
            local_cost=float(max(0.0, loc_cost)),
            global_cost=float(max(0.0, glob_cost)),
            relative_residual=rel_res,
            fidelity=fidelity,
            condition_number=cond,
            cost_history=tuple(float(v) for v in history),
        )


@dataclass(frozen=True)
class QHLResult:
    """Result of Heisenberg-equation Quantum Hamiltonian Learning (QHL)."""

    estimated_coefficients: dict[str, float]
    design_condition_number: float
    residual_norm: float
    num_probes: int
    num_observables: int
    dt: float
    l2_error: float | None = None
    max_abs_error: float | None = None


class QuantumHamiltonianLearning:
    r"""Learn a Hamiltonian from dynamics using the Heisenberg equation.

    Reconstructs unknown Pauli-basis Hamiltonian coefficients :math:`c \in \mathbb{R}^K`
    in :math:`H = \sum_{k=1}^K c_k P_k` directly from short-time quantum dynamics
    :math:`|\psi_s(\pm\delta t)\rangle = e^{\mp i H \delta t}|\psi_s\rangle` via
    the exact Heisenberg commutator linear system:

    .. math::
        \frac{d}{dt}\langle O_m \rangle_{\psi_s}\Big|_{t=0}
        = i\langle\psi_s|[H, O_m]|\psi_s\rangle
        = \sum_{k=1}^K c_k \Big(i\langle\psi_s|[P_k, O_m]|\psi_s\rangle\Big).

    Unlike classical curve-fitting surrogates, the design matrix entries are
    exact Pauli commutators evaluated on quantum probe states, with SVD/Tikhonov
    regularization and explicit condition-number identifiability diagnostics.
    """

    def __init__(
        self,
        pauli_basis: Sequence[str],
        *,
        dt: float = 1e-2,
        ridge: float = 1e-10,
        shot_noise_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if not pauli_basis:
            raise ValidationError("pauli_basis must contain at least one Pauli string.")
        n_q = len(pauli_basis[0])
        if n_q < 1:
            raise ValidationError("QuantumHamiltonianLearning requires >= 1 qubit.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            n_q,
            exponent_scale=2,
            itemsize=16,
            copies=max(2, len(pauli_basis)),
            label="QuantumHamiltonianLearning dense Pauli matrices",
        )
        for p in pauli_basis:
            if len(p) != n_q or any(ch not in "IXYZ" for ch in p):
                raise ValidationError(f"Invalid Pauli string {p!r} for {n_q} qubits.")
        if dt <= 0.0:
            raise ValidationError("dt must be positive.")
        if ridge < 0.0:
            raise ValidationError("ridge must be non-negative.")
        if shot_noise_std < 0.0:
            raise ValidationError("shot_noise_std must be non-negative.")
        self.pauli_basis: tuple[str, ...] = tuple(pauli_basis)
        self.num_qubits: int = n_q
        self.dt: float = float(dt)
        self.ridge: float = float(ridge)
        self.shot_noise_std: float = float(shot_noise_std)
        self.seed: int | None = seed

    @staticmethod
    def _pauli_matrix(label: str) -> "np.ndarray":
        return _fast_pauli_matrix(label)

    def _default_probe_states(self) -> list["np.ndarray"]:
        """Build an informationally rich set of product Pauli eigenstates (|0>, |1>, |+>, |+i>)."""
        import numpy as np

        single = [
            np.array([1.0, 0.0], dtype=np.complex128),
            np.array([0.0, 1.0], dtype=np.complex128),
            np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0),
            np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0),
        ]
        rng = np.random.default_rng(self.seed if self.seed is not None else 0)
        n_probes = max(6, 2 * len(self.pauli_basis) + 2)
        probes: list[np.ndarray] = []
        for idx in range(n_probes):
            st = np.array([1.0 + 0.0j], dtype=np.complex128)
            for q in range(self.num_qubits):
                choice = int((idx + q * 3) % 4) if idx < 4 else int(rng.integers(0, 4))
                st = np.kron(st, single[choice])
            probes.append(st)
        return probes

    def _default_observables(self) -> tuple[str, ...]:
        """Generate 1-local and 2-local Pauli observables that do not commute with pauli_basis."""
        obs: list[str] = []
        n_q = self.num_qubits
        for q in range(n_q):
            for ch in ("X", "Y", "Z"):
                obs.append("I" * q + ch + "I" * (n_q - q - 1))
        for q1 in range(n_q):
            for q2 in range(q1 + 1, n_q):
                for c1, c2 in (("X", "Z"), ("Y", "Z"), ("X", "Y")):
                    chars = ["I"] * n_q
                    chars[q1] = c1
                    chars[q2] = c2
                    obs.append("".join(chars))
        return tuple(obs)

    def learn(
        self,
        true_coefficients: Mapping[str, float] | Sequence[float] | None = None,
        *,
        evolution_fn: Callable[[float, "np.ndarray"], "np.ndarray"] | None = None,
        probe_states: Sequence["np.ndarray"] | None = None,
        observables: Sequence[str] | None = None,
    ) -> QHLResult:
        """Learn Pauli Hamiltonian coefficients from short-time quantum dynamics."""
        import numpy as np

        if true_coefficients is None and evolution_fn is None:
            raise ValidationError(
                "Provide either true_coefficients or an evolution_fn(t, psi0) callable."
            )

        true_vec: np.ndarray | None = None
        dim = 1 << self.num_qubits
        basis_plans = [_pauli_action_plan(p) for p in self.pauli_basis]
        if true_coefficients is not None:
            if isinstance(true_coefficients, Mapping):
                true_vec = np.array(
                    [float(true_coefficients.get(p, 0.0)) for p in self.pauli_basis],
                    dtype=np.float64,
                )
            else:
                raw_true = np.asarray(true_coefficients).reshape(-1)
                if np.iscomplexobj(raw_true) and np.any(np.abs(np.imag(raw_true)) > 0.0):
                    raise ValidationError(
                        "true_coefficients must be real-valued for a Hermitian Hamiltonian."
                    )
                true_vec = np.asarray(np.real(raw_true), dtype=np.float64)
                if true_vec.size != len(self.pauli_basis):
                    raise ValidationError("true_coefficients length must match pauli_basis.")

        probes = list(probe_states) if probe_states is not None else self._default_probe_states()
        obs_labels = tuple(observables) if observables is not None else self._default_observables()
        obs_plans = [_pauli_action_plan(o) for o in obs_labels]

        n_probes = len(probes)
        n_obs = len(obs_plans)
        k_dim = len(self.pauli_basis)
        m_rows = n_probes * n_obs
        psi0_mat = np.asarray(probes, dtype=np.complex128).reshape(n_probes, dim)

        if evolution_fn is None:
            assert true_vec is not None
            idx_dim = np.arange(dim, dtype=np.int64)
            h_true = np.zeros((dim, dim), dtype=np.complex128)
            for coeff, (partner, p_coeff) in zip(true_vec, basis_plans, strict=False):
                h_true[idx_dim, partner] += coeff * p_coeff
            evals, evecs = np.linalg.eigh(h_true)
            proj = evecs.conj().T @ psi0_mat.T  # (dim, n_probes)
            phases_p = np.exp(-1j * evals * self.dt)
            psi_p_mat = (evecs @ (phases_p[:, None] * proj)).T
            psi_m_mat = (evecs @ (np.conj(phases_p)[:, None] * proj)).T
        else:
            psi_p_mat = np.stack([evolution_fn(self.dt, psi0) for psi0 in probes], axis=0)
            psi_m_mat = np.stack([evolution_fn(-self.dt, psi0) for psi0 in probes], axis=0)

        # Compute RHS expectations in O(n_probes * n_obs * 2^n) without dense matrices
        exp_p_mat = np.empty((n_probes, n_obs), dtype=np.float64)
        exp_m_mat = np.empty((n_probes, n_obs), dtype=np.float64)
        o_psi0 = np.empty((n_probes, n_obs, dim), dtype=np.complex128)
        psi_p_conj = psi_p_mat.conj()
        psi_m_conj = psi_m_mat.conj()
        for m_idx, (partner, p_coeff) in enumerate(obs_plans):
            exp_p_mat[:, m_idx] = np.real(
                np.sum(psi_p_conj * (psi_p_mat[:, partner] * p_coeff), axis=1)
            )
            exp_m_mat[:, m_idx] = np.real(
                np.sum(psi_m_conj * (psi_m_mat[:, partner] * p_coeff), axis=1)
            )
            o_psi0[:, m_idx, :] = psi0_mat[:, partner] * p_coeff

        if self.shot_noise_std > 0.0:
            rng = np.random.default_rng(self.seed)
            for s in range(n_probes):
                for m_idx in range(n_obs):
                    exp_p_mat[s, m_idx] += float(rng.normal(0.0, self.shot_noise_std))
                    exp_m_mat[s, m_idx] += float(rng.normal(0.0, self.shot_noise_std))
        rhs = ((exp_p_mat - exp_m_mat) / (2.0 * self.dt)).reshape(m_rows)

        # Exact commutator design: i <psi0|[P_k, O_m]|psi0> = -2 Im(<P_k psi0 | O_m psi0>)
        p_psi0 = np.empty((n_probes, k_dim, dim), dtype=np.complex128)
        for k_idx, (partner, p_coeff) in enumerate(basis_plans):
            p_psi0[:, k_idx, :] = psi0_mat[:, partner] * p_coeff
        inner = np.matmul(o_psi0, p_psi0.conj().swapaxes(-1, -2))  # (n_probes, n_obs, k_dim)
        design = (-2.0 * np.imag(inner)).reshape(m_rows, k_dim)

        # SVD-based Tikhonov-regularized least squares
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        s_max = float(s[0]) if s.size > 0 else 0.0
        s_min = float(s[-1]) if s.size > 0 else 0.0
        cond = float(s_max / s_min) if s_min > 1e-15 else float("inf")
        filt = s / (s * s + self.ridge)
        c_hat = vt.T @ (filt * (u.T @ rhs))
        res_norm = float(np.linalg.norm(design @ c_hat - rhs))

        l2_err = float(np.linalg.norm(c_hat - true_vec)) if true_vec is not None else None
        max_err = float(np.max(np.abs(c_hat - true_vec))) if true_vec is not None else None

        return QHLResult(
            estimated_coefficients={
                p: float(v) for p, v in zip(self.pauli_basis, c_hat, strict=False)
            },
            design_condition_number=cond,
            residual_norm=res_norm,
            num_probes=len(probes),
            num_observables=len(obs_labels),
            dt=self.dt,
            l2_error=l2_err,
            max_abs_error=max_err,
        )


@dataclass(frozen=True)
class QuantumPhaseEstimationResult:
    """Result of 1-ancilla Iterative Quantum Phase Estimation (Kitaev / Dobsicek 2007)."""

    phase: float
    eigenvalue: complex
    binary_digits: tuple[int, ...]
    bit_probabilities: tuple[float, ...]
    num_bits: int
    total_controlled_u_powers: int


class IterativeQuantumPhaseEstimator:
    r"""Single-ancilla Iterative Quantum Phase Estimation (Kitaev 1995; Dobsicek et al. PRA 2007).

    Estimates the eigenphase :math:`\phi \in [0, 1)` of a unitary operator :math:`U`
    acting on an eigenstate :math:`|\psi\rangle` with phase :math:`2\pi\phi`
    using **only 1 ancilla qubit** instead of :math:`m` ancillas, extracting the
    binary expansion :math:`\phi = 0.\phi_1 \phi_2 \dots \phi_m` from least-significant
    bit :math:`\phi_m` to most-significant bit :math:`\phi_1` via controlled-:math:`U^{2^{k-1}}`
    phase kickback and classical feed-forward phase correction
    :math:`R_z(-2\pi \cdot 0.0\phi_{k+1}\dots\phi_m)`.
    """

    def __init__(self, *, num_bits: int = 8) -> None:
        if num_bits < 1:
            raise ValidationError("num_bits must be >= 1.")
        self.num_bits: int = int(num_bits)

    def estimate(
        self,
        unitary: "np.ndarray",
        eigenstate: "np.ndarray",
    ) -> QuantumPhaseEstimationResult:
        """Run exact 1-ancilla IQPE with classical phase feedback on ``(unitary, eigenstate)``."""
        import numpy as np

        u_mat = np.asarray(unitary, dtype=np.complex128)
        psi = np.asarray(eigenstate, dtype=np.complex128).reshape(-1)
        if u_mat.ndim != 2 or u_mat.shape[0] != u_mat.shape[1] or u_mat.shape[0] < 1:
            raise ValidationError("unitary must be a non-empty square 2D matrix.")
        if not np.all(np.isfinite(u_mat)):
            raise ValidationError("unitary must contain only finite values.")
        dim = u_mat.shape[0]
        if not np.allclose(
            u_mat.conj().T @ u_mat, np.eye(dim, dtype=np.complex128), atol=1e-7, rtol=1e-6
        ):
            raise ValidationError("unitary must satisfy U^dag U = I.")
        if psi.size != dim:
            raise ValidationError("eigenstate length must match unitary dimension.")
        if not np.all(np.isfinite(psi)):
            raise ValidationError("eigenstate must contain only finite values.")
        norm = float(np.linalg.norm(psi))
        if not math.isfinite(norm) or norm <= 1e-15:
            raise ValidationError("eigenstate must be non-zero.")
        psi = psi / norm

        # Compute unitary complex Schur decomposition U = Z T Z^H (T diagonal for unitary U)
        # and propagate eigenphases via exact mod-1 binary doubling so arbitrary num_bits
        # never amplify floating-point non-unitary drift into inf/nan.
        from scipy.linalg import schur

        t_mat, z_mat = schur(u_mat, output="complex")
        eigvals = np.diag(t_mat)
        base_phases = (np.angle(eigvals) / (2.0 * math.pi)) % 1.0
        psi_z = z_mat.conj().T @ psi
        weights = np.abs(psi_z) ** 2
        n_u = float(np.sum(weights))

        phase_powers: list[np.ndarray] = [base_phases]
        for _ in range(1, self.num_bits):
            phase_powers.append((2.0 * phase_powers[-1]) % 1.0)

        bits = [0] * self.num_bits
        probs = [0.0] * self.num_bits
        phase_feedback = 0.0
        total_powers = 0

        # Extract bits from LSB (k = num_bits - 1) down to MSB (k = 0)
        for k in range(self.num_bits - 1, -1, -1):
            total_powers += 1 << k
            eig_pow = np.exp(2.0j * math.pi * phase_powers[k])
            vdot_psi_u_psi = complex(np.sum(weights * eig_pow))
            omega_k = 0.5 * phase_feedback
            fb_factor = np.exp(-2.0j * math.pi * omega_k)
            cross = float(np.real(fb_factor * vdot_psi_u_psi))
            p0 = max(0.0, min(1.0, 0.25 * (1.0 + n_u + 2.0 * cross)))
            p1 = max(0.0, min(1.0, 0.25 * (1.0 + n_u - 2.0 * cross)))
            bit = 1 if p1 > p0 else 0
            bits[k] = bit
            probs[k] = max(p0, p1)
            phase_feedback = omega_k + 0.5 * float(bit)

        est_phase = float(phase_feedback)
        est_eig = complex(np.exp(2.0j * math.pi * est_phase))
        return QuantumPhaseEstimationResult(
            phase=est_phase,
            eigenvalue=est_eig,
            binary_digits=tuple(bits),
            bit_probabilities=tuple(probs),
            num_bits=self.num_bits,
            total_controlled_u_powers=total_powers,
        )


@dataclass(frozen=True)
class KrylovSubspaceResult:
    """Result of Quantum Krylov Subspace Diagonalization (QKSD)."""

    eigenvalues: np.ndarray
    ground_energy: float
    effective_rank: int
    krylov_dim: int
    overlap_condition_number: float
    backend: str


class QuantumKrylovSubspaceSolver:
    """Quantum Krylov Subspace Diagonalization (QKSD) for barren-plateau-free eigensolving.

    Constructs the real-time Krylov basis ``{|psi_k> = exp(-i k dt H) |psi_0>}_{k=0}^{K-1}``
    (supporting both dense statevector evolution and unlimited-qubit MPS TEBD evolution),
    assembles the projected Hamiltonian ``H_sub[j,k] = <psi_j | H | psi_k>`` and overlap
    Gram matrix ``S_sub[j,k] = <psi_j | psi_k>``, applies SVD threshold regularization on
    ``S_sub`` to remove near-linearly-dependent directions, and solves the generalized
    eigenvalue problem ``H_sub c = E S_sub c``.
    """

    def __init__(
        self,
        *,
        krylov_dim: int = 6,
        dt: float = 0.25,
        svd_cutoff: float = 1e-8,
        max_bond_dimension: int | None = None,
        max_memory_mb: float | None = None,
    ) -> None:
        self.krylov_dim = integer(krylov_dim, "krylov_dim", 2)
        if (
            isinstance(dt, (bool, np.bool_))
            or not isinstance(dt, (int, float, np.integer, np.floating))
            or not math.isfinite(float(dt))
            or float(dt) <= 0.0
        ):
            raise ValidationError(f"dt must be positive and finite; got {dt!r}.")
        if (
            isinstance(svd_cutoff, (bool, np.bool_))
            or not isinstance(svd_cutoff, (int, float, np.integer, np.floating))
            or not math.isfinite(float(svd_cutoff))
            or float(svd_cutoff) <= 0.0
        ):
            raise ValidationError(f"svd_cutoff must be positive and finite; got {svd_cutoff!r}.")
        self.dt = float(dt)
        self.svd_cutoff = float(svd_cutoff)
        self.max_bond_dimension = (
            None
            if max_bond_dimension is None
            else integer(max_bond_dimension, "max_bond_dimension", 1)
        )
        self.max_memory_mb = max_memory_mb

    def _solve_generalized(
        self, H_sub: np.ndarray, S_sub: np.ndarray, backend: str
    ) -> KrylovSubspaceResult:
        S_herm = 0.5 * (S_sub + S_sub.conj().T)
        H_herm = 0.5 * (H_sub + H_sub.conj().T)
        s_vals, u_mat = np.linalg.eigh(S_herm)
        max_s = float(np.max(s_vals)) if s_vals.size > 0 else 0.0
        keep = s_vals > max(self.svd_cutoff * max(max_s, 1.0), 1e-14)
        if not np.any(keep):
            raise ValidationError(
                "Krylov overlap matrix S_sub has no positive eigenvalues above svd_cutoff."
            )
        s_kept = s_vals[keep]
        u_kept = u_mat[:, keep]
        cond = float(np.max(s_kept) / np.min(s_kept))
        X = u_kept / np.sqrt(s_kept)[None, :]
        H_orth = X.conj().T @ H_herm @ X
        H_orth = 0.5 * (H_orth + H_orth.conj().T)
        evals = np.linalg.eigvalsh(H_orth)
        return KrylovSubspaceResult(
            eigenvalues=evals.astype(np.float64),
            ground_energy=float(evals[0]),
            effective_rank=int(s_kept.size),
            krylov_dim=self.krylov_dim,
            overlap_condition_number=cond,
            backend=backend,
        )

    def solve_dense(
        self, hamiltonian_matrix: np.ndarray, init_state: np.ndarray
    ) -> KrylovSubspaceResult:
        """Solve via exact dense real-time Krylov evolution ``exp(-i k dt H) |psi_0>``."""
        H = np.asarray(hamiltonian_matrix, dtype=np.complex128)
        psi0 = np.asarray(init_state, dtype=np.complex128).reshape(-1)
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] != psi0.shape[0] or H.shape[0] < 1:
            raise ValidationError(
                "hamiltonian_matrix (D, D) and init_state (D,) shapes must match."
            )
        if not np.all(np.isfinite(H)):
            raise ValidationError("hamiltonian_matrix must contain only finite values.")
        if not np.all(np.isfinite(psi0)):
            raise ValidationError("init_state must contain only finite values.")
        norm = float(np.linalg.norm(psi0))
        if not math.isfinite(norm) or norm <= 1e-15:
            raise ValidationError("init_state must have finite non-zero norm.")
        H = 0.5 * (H + H.conj().T)
        psi0 = psi0 / norm
        evals_h, evecs_h = np.linalg.eigh(H)
        coeffs = evecs_h.conj().T @ psi0
        ks = np.arange(self.krylov_dim, dtype=np.float64) * self.dt
        phases = np.exp(-1j * np.outer(evals_h, ks))
        B = evecs_h @ (phases * coeffs[:, None])  # (D, K)
        S_sub = B.conj().T @ B
        H_sub = B.conj().T @ (H @ B)
        return self._solve_generalized(H_sub, S_sub, backend="dense")

    def solve_mps(
        self,
        init_sites: list[np.ndarray],
        bond_hamiltonians: Mapping[int | tuple[int, ...], np.ndarray] | list[np.ndarray],
        *,
        trotter_steps_per_krylov: int = 4,
    ) -> KrylovSubspaceResult:
        """Solve with a general local Hamiltonian and a resource-admitted MPS basis."""
        from ..compute.kernel import resolve_memory_budget_bytes
        from ..sim._mps import (
            _admit_mps_sites,
            _local_hamiltonian_terms,
            _mps_live_bytes,
            _routed_mps_matrix_element,
            mps_inner_product,
            mps_tebd_evolve,
        )

        steps = integer(trotter_steps_per_krylov, "trotter_steps_per_krylov", 1)
        K = self.krylov_dim
        budget = resolve_memory_budget_bytes(self.max_memory_mb) - 256 * K * K
        input_bytes = _admit_mps_sites(init_sites, budget)
        terms = _local_hamiltonian_terms(bond_hamiltonians, len(init_sites), budget - input_bytes)
        budget -= input_bytes + sum(h.nbytes + 256 for _, h in terms)
        cur = [np.array(s, dtype=np.complex128, copy=True) for s in init_sites]
        norm = math.sqrt(max(0.0, float(mps_inner_product(cur, cur).real)))
        if not math.isfinite(norm) or norm <= 0:
            raise ValidationError("Krylov initial state must have finite nonzero norm.")
        cur[0] /= norm
        basis_mps = [cur]
        resident = _mps_live_bytes(cur)
        sub_dt = self.dt / steps
        term_map = dict(terms)
        for _ in range(1, K):
            available = budget - resident + _mps_live_bytes(cur)
            if available <= 0:
                raise ResourceError("Krylov MPS basis exceeds memory.")
            cur, _ = mps_tebd_evolve(
                cur,
                term_map,
                dt=sub_dt,
                n_steps=steps,
                max_bond_dimension=self.max_bond_dimension,
                max_memory_mb=available / 2**20,
            )
            basis_mps.append(cur)
            resident += _mps_live_bytes(cur)
            if resident >= budget:
                raise ResourceError("Krylov MPS basis exceeds memory.")

        S_sub = np.zeros((K, K), dtype=np.complex128)
        H_sub = np.zeros((K, K), dtype=np.complex128)
        for i in range(K):
            for j in range(i, K):
                ov = mps_inner_product(basis_mps[i], basis_mps[j])
                S_sub[i, j] = ov
                S_sub[j, i] = np.conj(ov)
                h_ij = sum(
                    _routed_mps_matrix_element(
                        basis_mps[i], basis_mps[j], wires, h, budget - resident
                    )
                    for wires, h in terms
                )
                H_sub[i, j] = h_ij
                H_sub[j, i] = np.conj(h_ij)
        return self._solve_generalized(H_sub, S_sub, backend="mps_tebd")


class KroneckerQuantumNaturalGradient:
    """Kronecker-Factored Approximate Curvature (K-FAC) Natural Gradient Preconditioner.

    Exploits the exact Kronecker structure ``F_l ≈ A_l (x) G_l`` of layerwise Fisher /
    Fubini-Study blocks (Martens & Grosse 2015), reducing natural-gradient inversion from
    ``O((d_in * d_out)^3)`` to ``O(d_in^3 + d_out^3)`` via exact identity:

    ``((A + gamma I)^{-1} (x) (G + gamma I)^{-1}) vec(M) = (G + gamma I)^{-1} M (A + gamma I)^{-1}``

    Supports exponential moving-average factor tracking and KL trust-region clipping.
    """

    def __init__(
        self,
        damping: float = 1e-3,
        ema_decay: float = 0.95,
        kl_clip: float = 1e-2,
    ) -> None:
        if (
            isinstance(damping, (bool, np.bool_))
            or not isinstance(damping, (int, float, np.number))
            or not math.isfinite(float(damping))
            or float(damping) <= 0.0
        ):
            raise ValidationError("damping must be a finite positive real number.")
        if (
            isinstance(ema_decay, (bool, np.bool_))
            or not isinstance(ema_decay, (int, float, np.number))
            or not math.isfinite(float(ema_decay))
            or not (0.0 <= float(ema_decay) < 1.0)
        ):
            raise ValidationError("ema_decay must be a finite real number in [0, 1).")
        if (
            isinstance(kl_clip, (bool, np.bool_))
            or not isinstance(kl_clip, (int, float, np.number))
            or not math.isfinite(float(kl_clip))
            or float(kl_clip) <= 0.0
        ):
            raise ValidationError("kl_clip must be a finite positive real number.")
        self.damping = float(damping)
        self.ema_decay = float(ema_decay)
        self.kl_clip = float(kl_clip)
        self.cov_a: np.ndarray | None = None
        self.cov_g: np.ndarray | None = None
        self.steps: int = 0

    def update_factors(self, activations: np.ndarray, pre_act_grads: np.ndarray) -> None:
        """Update Kronecker covariance factors A = E[a a^T] and G = E[g g^T]."""
        a = np.asarray(activations, dtype=np.float64)
        g = np.asarray(pre_act_grads, dtype=np.float64)
        if (
            a.ndim != 2
            or g.ndim != 2
            or a.shape[0] != g.shape[0]
            or a.shape[0] < 1
            or a.shape[1] < 1
            or g.shape[1] < 1
        ):
            raise ValidationError(
                "activations (B, d_in) and pre_act_grads (B, d_out) must be non-empty 2D arrays "
                "sharing batch size B >= 1."
            )
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(g)):
            raise ValidationError("activations and pre_act_grads must contain only finite values.")
        b = float(a.shape[0])
        a_cov = (a.T @ a) / b
        g_cov = (g.T @ g) / b
        if self.cov_a is None or self.cov_g is None:
            self.cov_a = a_cov
            self.cov_g = g_cov
        else:
            d = self.ema_decay
            one_m_d = 1.0 - d
            self.cov_a *= d
            self.cov_a += one_m_d * a_cov
            self.cov_g *= d
            self.cov_g += one_m_d * g_cov
        self.steps += 1

    def precondition_gradient(
        self,
        weight_grad: np.ndarray,
        *,
        lr: float = 1.0,
        apply_kl_clip: bool = True,
    ) -> tuple[np.ndarray, float]:
        """
        Compute exact Kronecker-preconditioned natural gradient ``(G + gI)^{-1} M (A + gI)^{-1}``.
        """
        if self.cov_a is None or self.cov_g is None:
            raise ValidationError("Call update_factors() before precondition_gradient().")
        if (
            isinstance(lr, (bool, np.bool_))
            or not isinstance(lr, (int, float, np.number))
            or not math.isfinite(float(lr))
            or float(lr) < 0.0
        ):
            raise ValidationError("lr must be a finite non-negative real number.")
        m = np.asarray(weight_grad, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
            raise ValidationError("weight_grad must be a non-empty 2D array.")
        if not np.all(np.isfinite(m)):
            raise ValidationError("weight_grad must contain only finite values.")
        d_out, d_in = m.shape
        if self.cov_g.shape != (d_out, d_out) or self.cov_a.shape != (d_in, d_in):
            raise ValidationError(
                "weight_grad shape does not match Kronecker factors (d_out, d_in)."
            )

        # Factored Tikhonov damping gamma = sqrt(damping)
        gamma = math.sqrt(max(self.damping, 1e-18))
        g_reg = 0.5 * (self.cov_g + self.cov_g.T)
        g_reg.flat[:: d_out + 1] += gamma
        a_reg = 0.5 * (self.cov_a + self.cov_a.T)
        a_reg.flat[:: d_in + 1] += gamma

        # Solve G_reg @ X = M, then Y @ A_reg = X -> Y = (A_reg^{-1} X^T)^T
        x_mid = np.linalg.solve(g_reg, m)
        nat_grad = np.linalg.solve(a_reg, x_mid.T).T

        # Fisher quadratic norm nu = <M, nat_grad>
        fisher_norm_sq = max(0.0, float(np.einsum("ij,ij->", m, nat_grad)))
        scale = 1.0
        if apply_kl_clip and fisher_norm_sq > 0.0:
            step_kl = 0.5 * (float(lr) ** 2) * fisher_norm_sq
            if step_kl > self.kl_clip:
                scale = math.sqrt(self.kl_clip / step_kl)
        return nat_grad * scale, fisher_norm_sq

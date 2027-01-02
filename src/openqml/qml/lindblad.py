"""Native, completely positive splitting and matrix-free solvers for Lindblad dynamics."""

import math
from copy import copy
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from ..compute.kernel import (
    _array_backend,
    _torch_checkpointing,
    compute_operation,
    get_compute_kernel,
    memory_budget,
)
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import PauliString, z_observables
from ..ir.parameters import _checked, real
from ..runtime._dependencies import scipy_tolerance
from ..sim.dense import _apply_matrix, _gate_matrix, _TensorOps


class LindbladResult(NamedTuple):
    outputs: object
    state: object
    error_bound: object


class LindbladUncertainty(NamedTuple):
    state_error_bound: object
    observable_error_bounds: object


class LindbladReadoutExtrapolation(NamedTuple):
    outputs: object
    finest_outputs: object
    error_bound: object
    substeps: tuple[int, ...]
    weights: tuple[float, ...]
    amplification: float


def _step_weights(counts, order):
    # Evaluate the Lagrange basis at zero in x = 1/count**order.
    # Form the rational products before converting to float, avoiding
    # an ill-conditioned Vandermonde solve and cancellation in x_i-x_j.
    scales = tuple(n**order for n in counts)
    try:
        weights = tuple(
            float(math.prod(Fraction(scale, scale - other) for other in scales if other != scale))
            for scale in scales
        )
        amplification = math.fsum(abs(weight) for weight in weights)
    except (OverflowError, ValueError) as exc:
        raise NumericalError("Lindblad extrapolation weights exceed finite precision.") from exc
    if not math.isfinite(amplification) or abs(math.fsum(weights) - 1) > 1e-9:
        raise NumericalError("Lindblad extrapolation weights are numerically ill-conditioned.")
    return weights, amplification


def _words(values, width):
    result = tuple(PauliString(x) if isinstance(x, str) else x for x in values)
    if any(not isinstance(x, PauliString) or len(x.paulis) != width for x in result):
        raise ValidationError("Lindblad Pauli terms must match the declared register width.")
    return result


class _PauliSpec(NamedTuple):
    flip: int
    z_mask: int
    y_count: int
    single_q: int  # -1 if weight != 1, else qubit index
    single_sym: str  # "", "X", "Y", or "Z"
    perm: np.ndarray | None
    sign: np.ndarray
    phase: np.ndarray
    phase_conj: np.ndarray
    sign_2d: np.ndarray | None
    anti_mask: np.ndarray | None


def _compile_pauli(word, num_qubits):
    """Precompute permutation and phase tables for a Pauli word of length num_qubits."""
    dim = 1 << num_qubits
    flip = 0
    z_mask = 0
    y_count = 0
    non_id = []
    for q, ch in enumerate(word):
        if ch != "I":
            non_id.append((q, ch))
            bit = 1 << (num_qubits - 1 - q)
            if ch == "X":
                flip |= bit
            elif ch == "Y":
                flip |= bit
                z_mask |= bit
                y_count += 1
            elif ch == "Z":
                z_mask |= bit
    if len(non_id) == 1:
        single_q, single_sym = non_id[0]
    else:
        single_q, single_sym = -1, ""
    idx = np.arange(dim, dtype=np.intp)
    sign = np.ones(dim, dtype=np.float64)
    m = z_mask
    while m:
        lsb = m & -m
        sign[(idx & lsb) != 0] *= -1.0
        m ^= lsb
    y_mod = y_count & 3
    if y_mod == 0:
        phase = sign.astype(np.complex128)
    elif y_mod == 1:
        phase = (-1j * sign).astype(np.complex128)
    elif y_mod == 2:
        phase = (-sign).astype(np.complex128)
    else:
        phase = (1j * sign).astype(np.complex128)
    phase_conj = np.ascontiguousarray(phase.conj())
    perm = None if flip == 0 else np.ascontiguousarray(idx ^ flip)
    if dim <= 128:
        sign_2d = np.ascontiguousarray(np.outer(sign, sign))
        anti_mask = (sign[:, None] != sign[None, :]) if flip == 0 else None
    else:
        sign_2d = None
        anti_mask = None
    return _PauliSpec(
        flip=flip,
        z_mask=z_mask,
        y_count=y_count,
        single_q=single_q,
        single_sym=single_sym,
        perm=perm,
        sign=sign,
        phase=phase,
        phase_conj=phase_conj,
        sign_2d=sign_2d,
        anti_mask=anti_mask,
    )


def _apply_damping_np(rho, q, n, prefix, prob, surv, decay):
    """Apply local amplitude damping in-place on a NumPy density tensor (..., D, D)."""
    left = 1 << q
    right = 1 << (n - 1 - q)
    v = rho.reshape(prefix + (left, 2, right, left, 2, right))
    if prefix:
        p = prob[..., None, None, None, None]
        s = surv[..., None, None, None, None]
        d = decay[..., None, None, None, None]
    else:
        p, s, d = prob, surv, decay
    v00 = v[..., :, 0, :, :, 0, :]
    v11 = v[..., :, 1, :, :, 1, :]
    v00 += p * v11
    v11 *= d
    v[..., :, 0, :, :, 1, :] *= s
    v[..., :, 1, :, :, 0, :] *= s


def _apply_pauli_jump_np(rho, spec, n, prefix, prob, decay, scratch, tmp):
    """Apply (1 - p) rho + p P rho P in-place on a NumPy density tensor (..., D, D)."""
    if spec.flip == 0:
        if spec.single_q >= 0:
            q = spec.single_q
            left = 1 << q
            right = 1 << (n - 1 - q)
            v = rho.reshape(prefix + (left, 2, right, left, 2, right))
            d = decay[..., None, None, None, None] if prefix else decay
            v[..., :, 0, :, :, 1, :] *= d
            v[..., :, 1, :, :, 0, :] *= d
            return
        if not prefix and spec.anti_mask is not None:
            rho[spec.anti_mask] *= decay
            return
        p = prob[..., None, None] if prefix else prob
        if spec.sign_2d is not None:
            rho *= (1.0 - p) + p * spec.sign_2d
        else:
            rho *= (1.0 - p) + p * (spec.sign[:, None] * spec.sign[None, :])
        return

    if spec.single_q >= 0:
        q = spec.single_q
        left = 1 << q
        right = 1 << (n - 1 - q)
        v = rho.reshape(prefix + (left, 2, right, left, 2, right))
        p = prob[..., None, None, None, None] if prefix else prob
        om = 1.0 - p
        v00 = v[..., :, 0, :, :, 0, :]
        v11 = v[..., :, 1, :, :, 1, :]
        t00 = om * v00 + p * v11
        v11[:] = om * v11 + p * v00
        v00[:] = t00
        v01 = v[..., :, 0, :, :, 1, :]
        v10 = v[..., :, 1, :, :, 0, :]
        if spec.single_sym == "X":
            t01 = om * v01 + p * v10
            v10[:] = om * v10 + p * v01
            v01[:] = t01
        else:  # "Y": off-diagonal sign product is -1
            t01 = om * v01 - p * v10
            v10[:] = om * v10 - p * v01
            v01[:] = t01
        return

    perm = spec.perm
    np.take(rho, perm, axis=-2, out=scratch)
    np.take(scratch, perm, axis=-1, out=tmp)
    p = prob[..., None, None] if prefix else prob
    if spec.sign_2d is not None:
        tmp *= spec.sign_2d
    else:
        tmp *= spec.sign[:, None]
        tmp *= spec.sign[None, :]
    tmp *= p
    rho *= 1.0 - p
    rho += tmp


def _apply_hamiltonian_np(rho, spec, n, prefix, cos_a, sin_a, scratch, tmp):
    """Apply exp(-i a P) rho exp(+i a P) in-place on a NumPy density tensor (..., D, D)."""
    dim = 1 << n
    if spec.flip == 0:
        if spec.single_q >= 0:
            q = spec.single_q
            left = 1 << q
            right = 1 << (n - 1 - q)
            v = rho.reshape(prefix + (left, 2, right, left, 2, right))
            # exp(-2i a) = (c^2 - s^2) - 2i c s
            re = cos_a * cos_a - sin_a * sin_a
            im = -2.0 * cos_a * sin_a
            ph = re + 1j * im
            ph_c = re - 1j * im
            if prefix:
                ph = ph[..., None, None, None, None]
                ph_c = ph_c[..., None, None, None, None]
            v[..., :, 0, :, :, 1, :] *= ph
            v[..., :, 1, :, :, 0, :] *= ph_c
            return
        if prefix:
            u = cos_a[..., None] - (1j * sin_a[..., None]) * spec.sign
            rho *= u[..., :, None]
            rho *= u.conj()[..., None, :]
        else:
            u = cos_a - (1j * sin_a) * spec.sign
            rho *= u[:, None]
            rho *= u.conj()[None, :]
        return

    if spec.single_q >= 0:
        q = spec.single_q
        left = 1 << q
        right = 1 << (n - 1 - q)
        c = cos_a[..., None, None, None] if prefix else cos_a
        s = sin_a[..., None, None, None] if prefix else sin_a
        # Left multiply by U = c I - i s P
        vl = rho.reshape(prefix + (left, 2, right, dim))
        a = vl[..., :, 0, :, :]
        b = vl[..., :, 1, :, :]
        if spec.single_sym == "X":
            ms = -1j * s
            tmp = c * a + ms * b
            b[:] = c * b + ms * a
            a[:] = tmp
            # Right multiply by U^dag = c I + i s X
            vr = rho.reshape(prefix + (dim, left, 2, right))
            ra = vr[..., :, :, 0, :]
            rb = vr[..., :, :, 1, :]
            ps = 1j * s
            tmp = c * ra + ps * rb
            rb[:] = c * rb + ps * ra
            ra[:] = tmp
        else:  # "Y": U = [[c, -s], [s, c]], U^dag = [[c, s], [-s, c]]
            tmp = c * a - s * b
            b[:] = s * a + c * b
            a[:] = tmp
            vr = rho.reshape(prefix + (dim, left, 2, right))
            ra = vr[..., :, :, 0, :]
            rb = vr[..., :, :, 1, :]
            tmp = c * ra - s * rb
            rb[:] = s * ra + c * rb
            ra[:] = tmp
        return

    perm = spec.perm
    if prefix:
        c = cos_a[..., None, None]
        ms_ph = (-1j * sin_a)[..., None] * spec.phase
        ps_ph = (1j * sin_a)[..., None] * spec.phase_conj
        np.multiply(rho, c, out=tmp)
        np.take(rho, perm, axis=-2, out=scratch)
        scratch *= ms_ph[..., :, None]
        scratch += tmp
        np.multiply(scratch, c, out=tmp)
        np.take(scratch, perm, axis=-1, out=rho)
        rho *= ps_ph[..., None, :]
        rho += tmp
    else:
        ms_ph = (-1j * sin_a) * spec.phase
        ps_ph = (1j * sin_a) * spec.phase_conj
        np.multiply(rho, cos_a, out=tmp)
        np.take(rho, perm, axis=-2, out=scratch)
        scratch *= ms_ph[:, None]
        scratch += tmp
        np.multiply(scratch, cos_a, out=tmp)
        np.take(scratch, perm, axis=-1, out=rho)
        rho *= ps_ph[None, :]
        rho += tmp


@dataclass(frozen=True, eq=False)
class LindbladPlan:
    """Piecewise-constant Pauli Hamiltonians, Pauli jumps and local energy decay.

    Coefficients have shape [...,time,H], nonnegative rates [...,time,J],
    with Pauli jumps followed by amplitude-damping sites. Symmetric splitting
    composes exact CPTP maps; its trace-norm bound excludes floating roundoff.
    State is caller-owned. Intermediate expectations are simulator readouts.
    """

    num_qubits: int
    hamiltonians: tuple = ()
    pauli_jumps: tuple = ()
    damping_qubits: tuple = ()
    observables: tuple | None = None
    substeps: int = 4
    max_memory_mb: float | None = None
    max_work: int = 10_000_000_000
    _components: tuple = field(init=False, repr=False)
    _commuting: bool = field(init=False, repr=False)
    _comp_specs: tuple = field(init=False, repr=False)
    _obs_diag_idx: tuple = field(init=False, repr=False)
    _obs_diag_weights: object = field(init=False, repr=False)
    _obs_offdiag: tuple = field(init=False, repr=False)
    _obs_all_diag: bool = field(init=False, repr=False)
    _obs_perm_order: object = field(init=False, repr=False)

    def __post_init__(self):
        width = integer(self.num_qubits, "num_qubits", 1)
        integer(self.substeps, "substeps", 1)
        integer(self.max_work, "max_work", 1)
        budget = memory_budget(self.max_memory_mb)
        if budget <= 0:
            raise ValidationError("Lindblad memory budget must be positive.")
        ham, jumps = _words(self.hamiltonians, width), _words(self.pauli_jumps, width)
        sites = tuple(integer(q, "damping qubit") for q in self.damping_qubits)
        if len(set(sites)) != len(sites) or any(q >= width for q in sites):
            raise ValidationError("Damping sites must be unique and within the register.")
        observables = (
            z_observables(width) if self.observables is None else _words(self.observables, width)
        )
        if not observables or not (ham or jumps or sites):
            raise ValidationError("A Lindblad plan needs generator terms and readouts.")
        components = tuple(
            (kind, i, term.paulis, term.coefficient)
            for kind, terms in (("hamiltonian", ham), ("pauli", jumps))
            for i, term in enumerate(terms)
            if term.coefficient != 0 and set(term.paulis) != {"I"}
        ) + tuple(("damping", len(jumps) + i, q, 1) for i, q in enumerate(sites))
        words = tuple(c for c in components if c[0] != "damping")
        commuting = (
            len(components) <= 1
            or not words
            or (
                not sites
                and all(
                    (x[0] == y[0] == "pauli")
                    or sum(
                        a != b and a != "I" and b != "I" for a, b in zip(x[2], y[2], strict=True)
                    )
                    % 2
                    == 0
                    for i, x in enumerate(words)
                    for y in words[i + 1 :]
                )
            )
        )
        for name, value in (
            ("num_qubits", width),
            ("hamiltonians", ham),
            ("pauli_jumps", jumps),
            ("damping_qubits", sites),
            ("observables", observables),
            ("max_memory_mb", budget),
            ("_components", components),
            ("_commuting", commuting),
        ):
            object.__setattr__(self, name, value)
        self.resource_profile(1)

        # Precompile Pauli permutation/phase tables and observable readout specs.
        pauli_cache = {}

        def _get_spec(word):
            spec = pauli_cache.get(word)
            if spec is None:
                spec = _compile_pauli(word, width)
                pauli_cache[word] = spec
            return spec

        comp_specs = tuple(
            None if kind == "damping" else _get_spec(payload) for kind, _, payload, _ in components
        )
        diag_idx = []
        diag_rows = []
        offdiag = []
        for out_i, obs in enumerate(observables):
            spec = _get_spec(obs.paulis)
            coeff = float(obs.coefficient)
            if spec.flip == 0:
                diag_idx.append(out_i)
                diag_rows.append(coeff * spec.sign)
            else:
                offdiag.append((out_i, spec.perm, np.ascontiguousarray(coeff * spec.phase)))
        all_diag = len(offdiag) == 0
        diag_weights = (
            np.ascontiguousarray(np.vstack(diag_rows), dtype=np.float64) if diag_rows else None
        )
        if not all_diag:
            order = [0] * len(observables)
            for pos, oi in enumerate(diag_idx):
                order[oi] = pos
            base = len(diag_idx)
            for pos, (oi, _, _) in enumerate(offdiag):
                order[oi] = base + pos
            perm_order = tuple(order)
        else:
            perm_order = None
        for name, value in (
            ("_comp_specs", comp_specs),
            ("_obs_diag_idx", tuple(diag_idx)),
            ("_obs_diag_weights", diag_weights),
            ("_obs_offdiag", tuple(offdiag)),
            ("_obs_all_diag", all_diag),
            ("_obs_perm_order", perm_order),
        ):
            object.__setattr__(self, name, value)

    @property
    def num_rates(self):
        return len(self.pauli_jumps) + len(self.damping_qubits)

    def resource_profile(self, intervals, *, batch_size=1):
        t, b = integer(intervals, "intervals", 1), integer(batch_size, "batch_size", 1)
        size = 1 << (2 * self.num_qubits)
        applications = sum(
            len(c[2].replace("I", "")) if c[0] != "damping" else 1 for c in self._components
        )
        work = 64 * b * size * t * (1 if self._commuting else self.substeps) * max(1, applications)
        elements = b * (
            24 * size + t * (len(self.hamiltonians) + self.num_rates + len(self.observables) + 4)
        )
        if work > self.max_work:
            raise ResourceError("Lindblad evolution exceeds max_work.")
        get_compute_kernel().admit(elements, self.max_memory_mb, itemsize=16)
        return dict(
            intervals=t,
            batch_size=b,
            primal_workspace_bytes=16 * elements,
            arithmetic_work_estimate=work,
            generator_matrix_materialized=False,
            commuting_fast_path=self._commuting,
            excludes="autodiff_tapes_compiler_workspaces_and_allocator_reserves",
        )

    def to_dict(self):
        return dict(
            num_qubits=self.num_qubits,
            hamiltonians=[(p.paulis, p.coefficient) for p in self.hamiltonians],
            pauli_jumps=[(p.paulis, p.coefficient) for p in self.pauli_jumps],
            damping_qubits=list(self.damping_qubits),
            substeps=self.substeps,
            observables=[(p.paulis, p.coefficient) for p in self.observables],
            method="CPTP_symmetric_splitting; matrix_free_Liouvillian",
            commuting_generators=self._commuting,
        )

    @staticmethod
    def _like(backend, *values):
        if backend == "numpy":
            return None
        for value in values:
            if value is not None and _array_backend(value) == backend:
                return value
        return values[0]

    def _real(self, value, ops):
        if isinstance(value, (list, tuple)):
            try:
                value = np.asarray(value)
            except (TypeError, ValueError) as exc:
                raise ValidationError("Lindblad controls require regular numeric arrays.") from exc
        if _array_backend(value) not in {"numpy", ops.backend}:
            raise ValidationError("Lindblad controls must use one native framework.")
        result = ops.array(_checked(value), real_value=True)
        return ops.check(result, ops.xp.isfinite(result), "Lindblad controls must be finite.")

    def _mask(self, value, ops):
        if value is None:
            return ops.array(1, real_value=True)
        if _array_backend(value) not in {"numpy", ops.backend}:
            raise ValidationError("Time masks must use the evolution's native framework.")
        try:
            if ops.backend == "torch":
                value = ops.xp.as_tensor(value, device=ops.device)
                if value.dtype == ops.xp.bool:
                    value = value.to(dtype=ops.xp.int8)
            else:
                value = ops.xp.asarray(value)
                if value.dtype == ops.xp.bool_:
                    value = value.astype("int8")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError("Time masks require boolean or real numeric values.") from exc
        return self._real(value, ops)

    @compute_operation
    def uncertainty_bound(
        self,
        coefficient_errors,
        rate_errors,
        durations=1,
        *,
        initial_error=0,
        numerical_error=0,
        mask=None,
        backend="numpy",
    ):
        """Propagate absolute generator-error envelopes to final observable bounds.

        Both generators must be CPTP and use this plan's operator family.
        Envelopes have the same [...,time,term] layout as evolve controls.
        This Duhamel/contraction bound is deterministic conditional on those
        envelopes; calibrating statistical coverage remains the caller's job.
        Supply evolve.error_bound as numerical_error to include splitting.
        Initial and state errors use trace norm, without the half factor.
        """
        ops = _TensorOps(
            backend,
            self._like(
                backend, coefficient_errors, rate_errors, durations, initial_error, numerical_error
            ),
        )
        h, r, dt, start, numerical = (
            self._real(value, ops)
            for value in (
                coefficient_errors,
                rate_errors,
                durations,
                initial_error,
                numerical_error,
            )
        )
        if (
            h.ndim < 2
            or r.ndim < 2
            or (h.shape[-1] != len(self.hamiltonians) or r.shape[-1] != self.num_rates)
        ):
            raise ValidationError("Uncertainty envelopes require [...,time,term] control shapes.")
        from ..sim.dense import _broadcast_shape

        time = _broadcast_shape((h.shape[-2:-1], r.shape[-2:-1], dt.shape[-1:]))
        if not time or time[0] < 1:
            raise ValidationError("Uncertainty envelopes need at least one interval.")
        active = self._mask(mask, ops)
        self._validate_time_axis(active, time[0], "Time mask")
        prefix = _broadcast_shape(
            (
                h.shape[:-2],
                r.shape[:-2],
                dt.shape[:-1],
                start.shape,
                numerical.shape,
                active.shape[:-1],
            )
        )
        xp, shape = ops.xp, prefix + time
        elements = math.prod(shape) * (len(self.hamiltonians) + self.num_rates + 16)
        get_compute_kernel().admit(
            8 * elements,
            self.max_memory_mb,
            itemsize=16,
            work=8 * elements,
            max_work=self.max_work,
        )
        h = xp.broadcast_to(h, shape + (len(self.hamiltonians),))
        r = xp.broadcast_to(r, shape + (self.num_rates,))
        dt, active = xp.broadcast_to(dt, shape), xp.broadcast_to(active, shape)
        start, numerical = xp.broadcast_to(start, prefix), xp.broadcast_to(numerical, prefix)
        h = ops.check(h, h >= 0, "Coefficient error envelopes must be nonnegative.")
        r = ops.check(r, r >= 0, "Rate error envelopes must be nonnegative.")
        dt = ops.check(dt, dt >= 0, "Uncertainty durations must be nonnegative.")
        active = ops.check(active, (active == 0) | (active == 1), "Use a boolean interval mask.")
        start = ops.check(
            start, (start >= 0) & (start <= 2), "Initial trace-norm error is in [0,2]."
        )
        numerical = ops.check(numerical, numerical >= 0, "Numerical error must be nonnegative.")
        bound = dt * 0
        safe_dt = xp.where(dt > 0, dt, 1)
        for kind, index, _, scale in self._components:
            envelope = h[..., index] if kind == "hamiltonian" else r[..., index]
            safe_error = xp.where(envelope > 0, envelope, 1)
            power = 1 if kind == "hamiltonian" else 2
            logarithm = (
                math.log(2) + power * math.log(abs(scale)) + xp.log(safe_dt) + xp.log(safe_error)
            )
            term = xp.exp(xp.minimum(logarithm, ops.array(math.log(2), real_value=True)))
            bound = bound + xp.where((envelope > 0) & (dt > 0) & (active != 0), term, 0)
        total = bound.sum(dim=-1) if ops.backend == "torch" else bound.sum(axis=-1)
        two = ops.array(2, real_value=True)
        total = xp.minimum(start + xp.minimum(numerical, two) + total, two)
        valid = (
            xp.isfinite(h).all(-1) & xp.isfinite(r).all(-1) & xp.isfinite(dt) & xp.isfinite(active)
        ).all(-1)
        total = xp.where(valid, total, math.nan)
        norms = ops.array([abs(p.coefficient) for p in self.observables], real_value=True)
        return LindbladUncertainty(total, total[..., None] * norms)

    @staticmethod
    def _validate_time_axis(value, count, label):
        if value.ndim and value.shape[-1] not in (1, count):
            raise ValidationError(f"{label} must broadcast to {count} time intervals.")

    def _state(self, value, prefix, ops):
        n, xp = self.num_qubits, ops.xp
        dimension = 1 << n
        if value is None:
            if ops.backend == "numpy":
                rho = np.zeros(prefix + (dimension, dimension), dtype=ops.dtype)
                rho[..., 0, 0] = 1.0
                return rho
            if ops.backend == "torch":
                rho = xp.zeros(prefix + (dimension, dimension), dtype=ops.dtype, device=ops.device)
                rho[..., 0, 0] = 1.0
                return rho
            rho = xp.zeros(prefix + (dimension, dimension), dtype=ops.dtype)
            return rho.at[..., 0, 0].set(1.0)
        value = ops.array(value)
        if value.shape[-2:] != (dimension, dimension):
            raise ValidationError("Lindblad initial state must match the density dimension.")
        value = xp.broadcast_to(value, prefix + (dimension, dimension))
        axes = (-2, -1)
        finite = (
            xp.all(xp.isfinite(value), dim=axes)
            if ops.backend == "torch"
            else xp.all(xp.isfinite(value), axis=axes)
        )
        safe = xp.where(
            finite[..., None, None],
            value,
            ops.array(np.eye(dimension) / dimension),
        )
        adjoint = safe.conj().swapaxes(-2, -1)
        defect = xp.abs(safe - adjoint)
        defect = defect.amax(dim=axes) if ops.backend == "torch" else xp.max(defect, axis=axes)
        trace = ops.einsum("...ii->...", safe)
        eigen = xp.linalg.eigvalsh((safe + adjoint) * 0.5)[..., 0]
        epsilon = 2.220446049250313e-16 if ops.real_dtype == xp.float64 else 1.1920928955078125e-7
        tolerance = 64 * epsilon * dimension
        valid = (
            finite
            & (defect <= tolerance)
            & (xp.abs(trace - 1) <= tolerance)
            & (eigen >= -tolerance)
        )
        checked = ops.check(
            value,
            valid[..., None, None],
            "Initial density must be Hermitian, positive and trace one.",
        )
        if ops.backend == "numpy":
            return np.array(checked, dtype=ops.dtype, copy=True, order="C")
        return checked

    def _pauli(self, rho, word, ops, *, bra=False):
        for q, symbol in enumerate(word):
            if symbol != "I":
                matrix = _gate_matrix(symbol.lower(), (), ops)
                rho = _apply_matrix(
                    rho,
                    matrix.conj() if bra else matrix,
                    (q + (self.num_qubits if bra else 0),),
                    2 * self.num_qubits,
                    ops,
                )
        return rho

    def _map(self, rho, component, hamiltonian, rates, dt, ops):
        kind, index, payload, scale = component
        xp = ops.xp
        if kind == "damping":
            exposure = rates[..., index] * dt
            survival = xp.exp(-exposure * 0.5)
            probability = -xp.expm1(-exposure)
            matrix = ops.matrix(
                (
                    (1, 0, 0, probability),
                    (0, survival, 0, 0),
                    (0, 0, survival, 0),
                    (0, 0, 0, xp.exp(-exposure)),
                )
            )
            return _apply_matrix(
                rho, matrix, (payload, self.num_qubits + payload), 2 * self.num_qubits, ops
            )
        left = self._pauli(rho, payload, ops)
        both = self._pauli(left, payload, ops, bra=True)
        if kind == "pauli":
            probability = -xp.expm1(-2 * rates[..., index] * (scale * scale) * dt) * 0.5
            return (1 - probability)[..., None] * rho + probability[..., None] * both
        angle = hamiltonian[..., index] * scale * dt
        cosine, sine = xp.cos(angle)[..., None], xp.sin(angle)[..., None]
        right = self._pauli(rho, payload, ops, bra=True)
        return (
            cosine * cosine * rho
            + sine * sine * both
            - ops.array(1j) * cosine * sine * (left - right)
        )

    def _advance_numpy(self, rho, hamiltonian, rates, duration, prefix, scratch, tmp):
        """In-place NumPy Strang splitting with precomputed interval coefficients and
        FSAL fusion.
        """
        n = self.num_qubits
        comps = self._components
        specs = self._comp_specs
        m = len(comps)
        if m == 0:
            return

        def _prep(comp, spec, dt_val):
            kind, index, payload, scale = comp
            if kind == "damping":
                exposure = rates[..., index] * dt_val
                if not prefix:
                    exposure = float(exposure)
                    return (
                        -math.expm1(-exposure),
                        math.exp(-0.5 * exposure),
                        math.exp(-exposure),
                    )
                return (
                    -np.expm1(-exposure),
                    np.exp(-0.5 * exposure),
                    np.exp(-exposure),
                )
            if kind == "pauli":
                arg = 2.0 * rates[..., index] * (scale * scale) * dt_val
                if not prefix:
                    arg = float(arg)
                    return (-0.5 * math.expm1(-arg), math.exp(-arg))
                return (-0.5 * np.expm1(-arg), np.exp(-arg))
            angle = hamiltonian[..., index] * (scale * dt_val)
            if not prefix:
                angle = float(angle)
                return (math.cos(angle), math.sin(angle))
            return (np.cos(angle), np.sin(angle))

        def _apply(comp, spec, params):
            kind = comp[0]
            if kind == "damping":
                _apply_damping_np(rho, comp[2], n, prefix, params[0], params[1], params[2])
            elif kind == "pauli":
                _apply_pauli_jump_np(rho, spec, n, prefix, params[0], params[1], scratch, tmp)
            else:
                _apply_hamiltonian_np(rho, spec, n, prefix, params[0], params[1], scratch, tmp)

        if self._commuting:
            for comp, spec in zip(comps, specs, strict=True):
                _apply(comp, spec, _prep(comp, spec, duration))
            return

        dt = duration / self.substeps
        dt_half = dt * 0.5
        half_params = [_prep(comps[j], specs[j], dt_half) for j in range(m - 1)]
        last_params = _prep(comps[m - 1], specs[m - 1], dt)
        first_full = _prep(comps[0], specs[0], dt) if self.substeps > 1 else None

        _apply(comps[0], specs[0], half_params[0])
        last_sub = self.substeps - 1
        for s in range(self.substeps):
            for j in range(1, m - 1):
                _apply(comps[j], specs[j], half_params[j])
            _apply(comps[m - 1], specs[m - 1], last_params)
            for j in range(m - 2, 0, -1):
                _apply(comps[j], specs[j], half_params[j])
            if s < last_sub:
                _apply(comps[0], specs[0], first_full)
            else:
                _apply(comps[0], specs[0], half_params[0])

    def _eval_observables_numpy(self, rho, prefix, real_dtype):
        """Evaluate all plan observables on a NumPy density tensor (..., D, D)."""
        diag_rho = np.diagonal(rho, axis1=-2, axis2=-1).real
        if self._obs_all_diag:
            out = diag_rho @ self._obs_diag_weights.T
            return out.astype(real_dtype, copy=False)
        out = np.empty(prefix + (len(self.observables),), dtype=real_dtype)
        if self._obs_diag_weights is not None:
            diag_vals = diag_rho @ self._obs_diag_weights.T
            for pos, oi in enumerate(self._obs_diag_idx):
                out[..., oi] = diag_vals[..., pos]
        idx_arange = np.arange(1 << self.num_qubits, dtype=np.intp)
        for oi, perm, wphase in self._obs_offdiag:
            out[..., oi] = (rho[..., perm, idx_arange] * wphase).sum(axis=-1).real
        return out

    def _prepare_backend_tables(self, ops):
        """Convert precompiled Pauli and observable tables once per evolve() for Torch/JAX."""
        xp = ops.xp
        is_torch = ops.backend == "torch"
        dim = 1 << self.num_qubits

        def _idx_arr(arr):
            if arr is None:
                return None
            if is_torch:
                return xp.as_tensor(arr, dtype=xp.int64, device=ops.device)
            return xp.asarray(arr, dtype=xp.int32)

        def _real_arr(arr):
            if arr is None:
                return None
            if is_torch:
                return xp.as_tensor(arr, dtype=ops.real_dtype, device=ops.device)
            return xp.asarray(arr, dtype=ops.real_dtype)

        def _cplx_arr(arr):
            if arr is None:
                return None
            if is_torch:
                return xp.as_tensor(arr, dtype=ops.dtype, device=ops.device)
            return xp.asarray(arr, dtype=ops.dtype)

        comp_tables = []
        for spec in self._comp_specs:
            if spec is None:
                comp_tables.append(None)
            else:
                sign_t = _real_arr(spec.sign)
                sign_2d_t = (
                    _real_arr(spec.sign_2d)
                    if spec.sign_2d is not None
                    else sign_t[:, None] * sign_t[None, :]
                )
                comp_tables.append(
                    (
                        spec.flip,
                        spec.single_q,
                        spec.single_sym,
                        _idx_arr(spec.perm),
                        sign_t,
                        _cplx_arr(spec.phase),
                        _cplx_arr(spec.phase_conj),
                        sign_2d_t,
                    )
                )

        diag_w_t = (
            _real_arr(self._obs_diag_weights.T) if self._obs_diag_weights is not None else None
        )
        idx_arange_t = _idx_arr(np.arange(dim, dtype=np.intp)) if not self._obs_all_diag else None
        offdiag_t = tuple(
            (oi, _idx_arr(perm), _cplx_arr(wphase)) for oi, perm, wphase in self._obs_offdiag
        )
        neg_1j = ops.array(-1j)
        pos_1j = ops.array(1j)
        return comp_tables, diag_w_t, idx_arange_t, offdiag_t, neg_1j, pos_1j

    def _advance_backend(self, rho, hamiltonian, rates, duration, prefix, ops, tables):
        """Functional, autodiff-safe Strang splitting for Torch and JAX."""
        comp_tables, _, _, _, neg_1j, pos_1j = tables
        xp = ops.xp
        is_torch = ops.backend == "torch"
        n = self.num_qubits
        dim = 1 << n
        comps = self._components
        m = len(comps)
        if m == 0:
            return rho

        def _prep(comp, dt_val):
            kind, index, _, scale = comp
            if kind == "damping":
                exposure = rates[..., index] * dt_val
                return (
                    (-xp.expm1(-exposure))[..., None, None, None, None],
                    xp.exp(-exposure * 0.5)[..., None, None, None, None],
                    xp.exp(-exposure)[..., None, None, None, None],
                )
            if kind == "pauli":
                prob = -xp.expm1(-2 * rates[..., index] * (scale * scale) * dt_val) * 0.5
                return (prob,)
            angle = hamiltonian[..., index] * (scale * dt_val)
            return (xp.cos(angle), xp.sin(angle))

        def _apply(cur, comp, tbl, params):
            kind = comp[0]
            if kind == "damping":
                q = comp[2]
                left = 1 << q
                right = 1 << (n - 1 - q)
                prob, surv, decay = params
                v = cur.reshape(prefix + (left, 2, right, left, 2, right))
                v00 = v[..., :, 0, :, :, 0, :] + prob * v[..., :, 1, :, :, 1, :]
                v01 = v[..., :, 0, :, :, 1, :] * surv
                v10 = v[..., :, 1, :, :, 0, :] * surv
                v11 = v[..., :, 1, :, :, 1, :] * decay
                if is_torch:
                    k0 = xp.stack((v00, v01), dim=-2)
                    k1 = xp.stack((v10, v11), dim=-2)
                    return xp.stack((k0, k1), dim=-5).reshape(prefix + (dim, dim))
                k0 = xp.stack((v00, v01), axis=-2)
                k1 = xp.stack((v10, v11), axis=-2)
                return xp.stack((k0, k1), axis=-5).reshape(prefix + (dim, dim))

            flip, single_q, single_sym, perm_t, sign_t, phase_t, phase_conj_t, sign_2d_t = tbl
            if kind == "pauli":
                (prob,) = params
                p = prob[..., None, None]
                if flip == 0:
                    return cur * ((1 - p) + p * sign_2d_t)
                if is_torch:
                    both = xp.index_select(xp.index_select(cur, -2, perm_t), -1, perm_t) * sign_2d_t
                else:
                    both = xp.take(xp.take(cur, perm_t, axis=-2), perm_t, axis=-1) * sign_2d_t
                return (1 - p) * cur + p * both

            cos_a, sin_a = params
            if flip == 0:
                u = cos_a[..., None] + (neg_1j * sin_a[..., None]) * sign_t
                return (u[..., :, None] * cur) * u.conj()[..., None, :]
            c = cos_a[..., None, None]
            ms = neg_1j * sin_a[..., None, None]
            ps = pos_1j * sin_a[..., None, None]
            if is_torch:
                left_p = xp.index_select(cur, -2, perm_t) * phase_t[:, None]
                tmp = c * cur + ms * left_p
                right_p = xp.index_select(tmp, -1, perm_t) * phase_conj_t[None, :]
            else:
                left_p = xp.take(cur, perm_t, axis=-2) * phase_t[:, None]
                tmp = c * cur + ms * left_p
                right_p = xp.take(tmp, perm_t, axis=-1) * phase_conj_t[None, :]
            return c * tmp + ps * right_p

        if self._commuting:
            for comp, tbl in zip(comps, comp_tables, strict=True):
                rho = _apply(rho, comp, tbl, _prep(comp, duration))
            return rho

        dt = duration / self.substeps
        dt_half = dt * 0.5
        half_params = [_prep(comps[j], dt_half) for j in range(m - 1)]
        last_params = _prep(comps[m - 1], dt)
        first_full = _prep(comps[0], dt) if self.substeps > 1 else None

        rho = _apply(rho, comps[0], comp_tables[0], half_params[0])
        last_sub = self.substeps - 1
        for s in range(self.substeps):
            for j in range(1, m - 1):
                rho = _apply(rho, comps[j], comp_tables[j], half_params[j])
            rho = _apply(rho, comps[m - 1], comp_tables[m - 1], last_params)
            for j in range(m - 2, 0, -1):
                rho = _apply(rho, comps[j], comp_tables[j], half_params[j])
            if s < last_sub:
                rho = _apply(rho, comps[0], comp_tables[0], first_full)
            else:
                rho = _apply(rho, comps[0], comp_tables[0], half_params[0])
        return rho

    def _eval_observables_backend(self, rho, ops, tables):
        """Evaluate all plan observables on a Torch/JAX density tensor (..., D, D)."""
        _, diag_w_t, idx_arange_t, offdiag_t, _, _ = tables
        xp = ops.xp
        is_torch = ops.backend == "torch"
        if self._obs_all_diag:
            diag_rho = ops.real(
                rho.diagonal(dim1=-2, dim2=-1) if is_torch else rho.diagonal(axis1=-2, axis2=-1)
            )
            return diag_rho @ diag_w_t
        pieces = []
        if diag_w_t is not None:
            diag_rho = ops.real(
                rho.diagonal(dim1=-2, dim2=-1) if is_torch else rho.diagonal(axis1=-2, axis2=-1)
            )
            diag_vals = diag_rho @ diag_w_t
            for pos in range(len(self._obs_diag_idx)):
                pieces.append(diag_vals[..., pos])
        for _, perm_t, wphase_t in offdiag_t:
            gathered = rho[..., perm_t, idx_arange_t] * wphase_t
            val = ops.real(gathered.sum(dim=-1) if is_torch else gathered.sum(axis=-1))
            pieces.append(val)
        ordered = tuple(pieces[idx] for idx in self._obs_perm_order)
        return xp.stack(ordered, dim=-1) if is_torch else xp.stack(ordered, axis=-1)

    def _error(self, hamiltonian, rates, duration, mask, ops):
        total = ops.xp.zeros_like(duration)
        for kind, index, _, scale in self._components:
            total = total + (
                2 * ops.xp.abs(hamiltonian[..., index] * scale)
                if kind == "hamiltonian"
                else 2 * rates[..., index] * scale * scale
            )
        if self._commuting:
            return ops.xp.zeros_like(total[..., 0])
        finite_total = ops.xp.isfinite(total)
        safe_total = ops.xp.where(finite_total, total, 0)
        z = ops.xp.where((duration > 0) & finite_total, duration * safe_total / self.substeps, 0)
        safe = ops.xp.where(z > 0, z, 1)
        log_error = math.log(self.substeps / 3) + z + 3 * ops.xp.log(safe)
        two = ops.array(2, real_value=True)
        term = ops.xp.exp(ops.xp.minimum(log_error, ops.array(math.log(2), real_value=True)))
        term = ops.xp.where((z > 0) & mask, term, 0)
        term = ops.xp.where((duration > 0) & (~finite_total) & mask, two, term)
        error = term.sum(dim=-1) if ops.backend == "torch" else term.sum(axis=-1)
        return ops.xp.minimum(error, two)

    @compute_operation
    def evolve(
        self,
        coefficients,
        rates,
        durations=1,
        *,
        state=None,
        backend="numpy",
        mask=None,
        checkpoint=True,
        tolerance=None,
    ):
        ops = _TensorOps(backend, self._like(backend, coefficients, rates, durations, state))
        h, r, t = (self._real(v, ops) for v in (coefficients, rates, durations))
        if type(checkpoint) is not bool:
            raise ValidationError("checkpoint must be a boolean.")
        if state is not None and _array_backend(state) not in {"numpy", ops.backend}:
            raise ValidationError("Lindblad initial state must use one native framework.")
        state = None if state is None else ops.array(state)
        active = self._mask(mask, ops)
        if (
            h.ndim < 2
            or h.shape[-1] != len(self.hamiltonians)
            or h.shape[-2] < 1
            or r.ndim < 2
            or r.shape[-2:] != (h.shape[-2], self.num_rates)
        ):
            raise ValidationError("Lindblad controls require matching time and generator axes.")
        count = h.shape[-2]
        self._validate_time_axis(t, count, "Durations")
        self._validate_time_axis(active, count, "Time mask")
        prefix = ops.broadcast_shape(
            h.shape[:-2],
            r.shape[:-2],
            t.shape[:-1] if t.ndim else (),
            getattr(state, "shape", ())[:-2],
            active.shape[:-1],
        )
        self.resource_profile(count, batch_size=math.prod(prefix))
        h = ops.xp.broadcast_to(h, prefix + (count, len(self.hamiltonians)))
        r = ops.xp.broadcast_to(r, prefix + (count, self.num_rates))
        t = ops.xp.broadcast_to(t, prefix + (count,))
        r = ops.check(r, r >= 0, "Lindblad rates must be nonnegative.")
        t = ops.check(t, t >= 0, "Lindblad durations must be nonnegative.")
        active = ops.xp.broadcast_to(active, prefix + (count,))
        active = ops.check(
            active, (active == 0) | (active == 1), "Time masks must contain zero or one."
        )
        valid = (
            ops.xp.isfinite(h).all(-1)
            & ops.xp.isfinite(r).all(-1)
            & ops.xp.isfinite(t)
            & ops.xp.isfinite(active)
        ).all(-1)
        active = active > 0
        error = self._error(h, r, t, active, ops)
        error = ops.xp.where(valid, error, math.nan)
        marker = ops.xp.where(valid, ops.xp.zeros_like(error), math.nan)
        if tolerance is not None:
            tolerance = real(tolerance)
            if tolerance <= 0:
                raise ValidationError("Lindblad tolerance must be positive.")
            marker = ops.check(
                marker,
                error <= tolerance,
                "Lindblad splitting bound exceeds tolerance; increase substeps.",
                error=ResourceError,
            )
        rho = self._state(state, prefix, ops) + marker[..., None, None]

        if backend == "numpy":
            outputs = np.empty(prefix + (count, len(self.observables)), dtype=ops.real_dtype)
            scratch = np.empty_like(rho)
            tmp = np.empty_like(rho)
            work = np.empty_like(rho) if prefix else None
            for index in range(count):
                act = active[..., index]
                if not prefix:
                    if bool(act):
                        self._advance_numpy(
                            rho,
                            h[..., index, :],
                            r[..., index, :],
                            t[..., index],
                            prefix,
                            scratch,
                            tmp,
                        )
                else:
                    if bool(np.all(act)):
                        self._advance_numpy(
                            rho,
                            h[..., index, :],
                            r[..., index, :],
                            t[..., index],
                            prefix,
                            scratch,
                            tmp,
                        )
                    elif bool(np.any(act)):
                        np.copyto(work, rho)
                        self._advance_numpy(
                            work,
                            h[..., index, :],
                            r[..., index, :],
                            t[..., index],
                            prefix,
                            scratch,
                            tmp,
                        )
                        np.copyto(rho, work, where=act[..., None, None])
                outputs[..., index, :] = self._eval_observables_numpy(rho, prefix, ops.real_dtype)
            rho = ops.check(rho, ops.xp.isfinite(rho), "Lindblad state exceeds finite precision.")
            return LindbladResult(outputs, rho, error)

        tables = self._prepare_backend_tables(ops)

        def step(current, h_step, r_step, dt_step, active_step):
            updated = self._advance_backend(current, h_step, r_step, dt_step, prefix, ops, tables)
            updated = ops.xp.where(active_step[..., None, None], updated, current)
            output = self._eval_observables_backend(updated, ops, tables)
            return updated, output

        if backend == "jax":
            import jax

            axis = len(prefix)

            def scan_step(current, values):
                return step(current, *values)

            native_step = jax.checkpoint(scan_step) if checkpoint else scan_step
            values = tuple(ops.xp.moveaxis(v, axis, 0) for v in (h, r, t, active))
            rho, outputs = jax.lax.scan(native_step, rho, values)
            outputs = ops.xp.moveaxis(outputs, 0, axis)
        else:
            outputs = []
            for index in range(count):
                values = (
                    rho,
                    h[..., index, :],
                    r[..., index, :],
                    t[..., index],
                    active[..., index],
                )
                if backend == "torch" and checkpoint and _torch_checkpointing(rho):
                    from torch.utils.checkpoint import checkpoint as rematerialize

                    rho, output = rematerialize(
                        step, *values, use_reentrant=False, preserve_rng_state=False
                    )
                else:
                    rho, output = step(*values)
                outputs.append(output)
            outputs = ops.xp.stack(tuple(outputs), dim=-2)
        rho = ops.check(rho, ops.xp.isfinite(rho), "Lindblad state exceeds finite precision.")
        return LindbladResult(outputs, rho, error)

    @staticmethod
    def extrapolation_weights(substeps, *, order=2):
        """Weights for fixed-time readouts at distinct positive step counts.

        order=2 is appropriate for symmetric splitting; use order=1 for
        collision models with errors analytic in the step size. The
        coefficient L1 norm is a worst-case amplification diagnostic,
        not a bound on interpolation bias.
        """
        counts = tuple(integer(n, "substeps", 1) for n in substeps)
        if len(counts) < 2 or len(set(counts)) != len(counts):
            raise ValidationError("Extrapolation requires distinct positive substep counts.")
        order = integer(order, "extrapolation order", 1)
        # Charge the quadratic coefficient work/storage against the
        # shared admission policy before constructing rational products.
        scale_bytes = max(n.bit_length() for n in counts) * order // 8 + 1
        get_compute_kernel().admit(len(counts) ** 2, itemsize=max(16, 4 * scale_bytes))
        return _step_weights(counts, order)

    @compute_operation
    def extrapolate_readout(
        self,
        coefficients,
        rates,
        durations=1,
        *,
        substeps,
        state=None,
        backend="numpy",
        mask=None,
        checkpoint=True,
        max_amplification=None,
    ) -> LindbladReadoutExtrapolation:
        """Extrapolate symmetric CPTP splitting readouts to zero step size.

        Every component evolves the same input over the same intervals.
        Only observable outputs are linearly combined; negative weights
        do not define a CPTP map or a physical density operator.
        error_bound is a conservative per-observable splitting bound
        from the constituent evolutions, excluding floating roundoff.
        """
        counts = tuple(integer(n, "substeps", 1) for n in substeps)
        if len(counts) < 2 or len(set(counts)) != len(counts):
            raise ValidationError("Extrapolation requires distinct positive substep counts.")
        if max_amplification is not None:
            max_amplification = real(max_amplification)
            if max_amplification < 1:
                raise ValidationError("max_amplification must be at least one.")
        ops = _TensorOps(backend, self._like(backend, coefficients, rates, durations, state))
        h, r, t = (self._real(v, ops) for v in (coefficients, rates, durations))
        if h.ndim < 2 or h.shape[-2] < 1 or r.ndim < 2:
            raise ValidationError("Lindblad controls require matching time and generator axes.")
        count = h.shape[-2]
        active = self._mask(mask, ops)
        self._validate_time_axis(t, count, "Durations")
        self._validate_time_axis(active, count, "Time mask")
        if state is not None and _array_backend(state) not in {"numpy", ops.backend}:
            raise ValidationError("Lindblad initial state must use one native framework.")
        native_state = None if state is None else ops.array(state)
        prefix = ops.broadcast_shape(
            h.shape[:-2],
            r.shape[:-2],
            t.shape[:-1] if t.ndim else (),
            getattr(native_state, "shape", ())[:-2],
            active.shape[:-1],
        )
        batch = math.prod(prefix)
        finest_steps = max(counts)
        # A shallow frozen-plan copy shares every compiled Pauli/observable
        # table. Admit total forward work before executing any constituent.
        profile_plan = copy(self)
        object.__setattr__(profile_plan, "substeps", sum(counts))
        profile = profile_plan.resource_profile(count, batch_size=batch)
        if profile["arithmetic_work_estimate"] + len(counts) ** 2 > self.max_work:
            raise ResourceError("Lindblad extrapolation exceeds max_work.")
        extra = 16 * (6 * batch * count * len(self.observables) + 4 * batch + len(counts) ** 2)
        get_compute_kernel().admit(
            profile["primal_workspace_bytes"] + extra, self.max_memory_mb, itemsize=1
        )
        if self._commuting:
            weights = tuple(float(n == finest_steps) for n in counts)
            amplification = 1.0
        else:
            weights, amplification = _step_weights(counts, 2)
        if max_amplification is not None and amplification > max_amplification:
            raise ResourceError("Lindblad extrapolation exceeds max_amplification.")

        outputs = weighted_bound = finest = finest_bound = None
        for n, weight in zip(counts, weights, strict=True):
            if weight == 0:
                continue
            plan = copy(self)
            object.__setattr__(plan, "substeps", n)
            result = plan.evolve(
                h,
                r,
                t,
                state=native_state,
                backend=backend,
                mask=active,
                checkpoint=checkpoint,
            )
            term = weight * result.outputs
            bound = abs(weight) * result.error_bound
            outputs = term if outputs is None else outputs + term
            weighted_bound = bound if weighted_bound is None else weighted_bound + bound
            if n == finest_steps:
                finest, finest_bound = result.outputs, result.error_bound
            del result
        norm = ops.array([abs(float(obs.coefficient)) for obs in self.observables], real_value=True)
        error = ops.xp.minimum(
            weighted_bound[..., None, None] * norm,
            ops.xp.abs(outputs - finest) + finest_bound[..., None, None] * norm,
        )
        return LindbladReadoutExtrapolation(outputs, finest, error, counts, weights, amplification)

    def _liouvillian_action_fast(self, rho, h, r, *, hermitian=True):
        dim = 1 << self.num_qubits
        out = np.zeros((dim, dim), dtype=np.complex128)
        n = self.num_qubits
        for comp, spec in zip(self._components, self._comp_specs, strict=True):
            kind, index, payload, scale = comp
            if kind == "hamiltonian":
                w = float(h[index]) * float(scale)
                if w == 0.0:
                    continue
                if spec.flip == 0:
                    left_p = spec.sign[:, None] * rho
                else:
                    left_p = spec.phase[:, None] * rho[spec.perm, :]
                term = (-1j * w) * left_p
                out += term
                if hermitian:
                    out += term.conj().T
                elif spec.flip == 0:
                    out += (1j * w) * (rho * spec.sign[None, :])
                else:
                    out += (1j * w) * (rho[:, spec.perm] * spec.phase_conj[None, :])
            elif kind == "pauli":
                rate = float(r[index]) * float(scale * scale)
                if rate == 0.0:
                    continue
                if spec.flip == 0:
                    if spec.anti_mask is not None:
                        out[spec.anti_mask] -= (2.0 * rate) * rho[spec.anti_mask]
                    else:
                        s2 = spec.sign[:, None] * spec.sign[None, :]
                        out += rate * (s2 * rho - rho)
                else:
                    both = rho[spec.perm, :][:, spec.perm]
                    if spec.sign_2d is not None:
                        out += rate * (spec.sign_2d * both - rho)
                    else:
                        out += rate * ((spec.sign[:, None] * both) * spec.sign[None, :] - rho)
            else:
                rate = float(r[index])
                if rate == 0.0:
                    continue
                left = 1 << payload
                right = 1 << (n - 1 - payload)
                vr = rho.reshape(left, 2, right, left, 2, right)
                vo = out.reshape(left, 2, right, left, 2, right)
                v11 = vr[:, 1, :, :, 1, :]
                vo[:, 0, :, :, 0, :] += rate * v11
                vo[:, 1, :, :, 1, :] -= rate * v11
                vo[:, 0, :, :, 1, :] -= (0.5 * rate) * vr[:, 0, :, :, 1, :]
                vo[:, 1, :, :, 0, :] -= (0.5 * rate) * vr[:, 1, :, :, 0, :]
        return out

    def liouvillian_action(self, rho, coefficients, rates, *, hermitian=True):
        """Matrix-free action L(rho) of this plan's generator on a density matrix (D, D)."""
        dim = 1 << self.num_qubits
        rho = np.asarray(rho, dtype=np.complex128)
        if rho.shape != (dim, dim):
            raise ValidationError("rho must have shape (2**n, 2**n).")
        h = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        r = np.asarray(rates, dtype=np.float64).reshape(-1)
        if h.shape[0] != len(self.hamiltonians) or r.shape[0] != self.num_rates:
            raise ValidationError("coefficients and rates must match plan generator counts.")
        if not np.all(np.isfinite(h)) or not np.all(np.isfinite(r)) or np.any(r < 0):
            raise ValidationError(
                "Lindblad coefficients and rates must be finite and rates nonnegative."
            )
        return self._liouvillian_action_fast(rho, h, r, hermitian=hermitian)

    def steady_state(self, coefficients, rates, *, tol=1e-12, maxiter=500, restart=None):
        """Find the steady-state density matrix L(rho) = 0, Tr(rho) = 1 without dense
        superoperators.
        """
        dim = 1 << self.num_qubits
        h = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        r = np.asarray(rates, dtype=np.float64).reshape(-1)
        if h.shape[0] != len(self.hamiltonians) or r.shape[0] != self.num_rates:
            raise ValidationError("coefficients and rates must match plan generator counts.")
        if not np.all(np.isfinite(h)) or not np.all(np.isfinite(r)) or np.any(r < 0):
            raise ValidationError(
                "Lindblad coefficients and rates must be finite and rates nonnegative."
            )

        scale = float(np.sum(np.abs(h)) + np.sum(r))
        alpha = max(1.0, scale)
        return _solve_hermitian_steady_state(
            dim,
            lambda rho: self._liouvillian_action_fast(rho, h, r, hermitian=True),
            alpha=alpha,
            tol=tol,
            maxiter=maxiter,
            restart=restart,
        )

    def torch_layer(self, input_features, **options):
        from .interfaces._torch_lindblad import LindbladLayer

        return LindbladLayer(self, input_features, **options)

    def flax_layer(self, **options):
        from .interfaces._flax_lindblad import LindbladLayer

        return LindbladLayer(self, **options)


# ---------------------------------------------------------------------------
# General Matrix-Free Lindblad Master Equation Integrators & Steady-State
# ---------------------------------------------------------------------------


def _prepare_jump_stacks(jump_ops, rates, dim):
    """Stack jump operators weighted by sqrt(gamma_k) into contiguous 3D batches (K, D, D)."""
    if not jump_ops:
        return None, None
    ops_list = [np.asarray(op, dtype=np.complex128) for op in jump_ops]
    if any(op.shape != (dim, dim) for op in ops_list):
        raise ValidationError("All jump operators must match Hamiltonian dimension.")
    k = len(ops_list)
    if rates is None:
        r = np.ones(k, dtype=np.float64)
    else:
        r = np.asarray(rates, dtype=np.float64).reshape(-1)
        if r.shape[0] != k:
            raise ValidationError("rates length must match number of jump_ops.")
        if not np.all(np.isfinite(r)) or np.any(r < 0):
            raise ValidationError("Lindblad rates must be finite and nonnegative.")
    sqrt_r = np.sqrt(r)
    l_stack = np.empty((k, dim, dim), dtype=np.complex128)
    for idx, (sr, op) in enumerate(zip(sqrt_r, ops_list, strict=True)):
        l_stack[idx] = sr * op
    l_dag_stack = np.ascontiguousarray(l_stack.conj().transpose(0, 2, 1))
    return l_stack, l_dag_stack


def effective_hamiltonian(hamiltonian, jump_ops=(), rates=None):
    """Precompute H_eff = H - (i / 2) sum_k gamma_k L_k^dag L_k."""
    h = np.asarray(hamiltonian, dtype=np.complex128)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValidationError("Hamiltonian must be a square 2D matrix.")
    dim = h.shape[0]
    if not jump_ops:
        return h.copy()
    l_stack, _ = _prepare_jump_stacks(jump_ops, rates, dim)
    return h - 0.5j * np.einsum("kji,kjl->il", l_stack.conj(), l_stack)


def _lindblad_rhs_prepped(rho, neg_i_heff, l_stack, l_dag_stack, *, hermitian=True):
    """Evaluate L(rho) using H_eff symmetry and batched 3D jump-operator contractions."""
    a = neg_i_heff @ rho
    if hermitian:
        out = a + a.conj().T
    else:
        out = a + rho @ neg_i_heff.conj().T
    if l_stack is not None:
        tmp = np.matmul(l_stack, rho)
        out += np.matmul(tmp, l_dag_stack).sum(axis=0)
    return out


def lindblad_rhs(
    rho,
    hamiltonian,
    jump_ops=(),
    rates=None,
    *,
    h_eff=None,
    hermitian=True,
):
    """Evaluate L(rho) = -i(H_eff rho - rho H_eff^dag) + sum_k gamma_k L_k rho L_k^dag."""
    rho = np.asarray(rho, dtype=np.complex128)
    dim = rho.shape[0]
    if rho.shape != (dim, dim):
        raise ValidationError("rho must be a square 2D matrix.")
    l_stack, l_dag_stack = _prepare_jump_stacks(jump_ops, rates, dim)
    if h_eff is None:
        h = np.asarray(hamiltonian, dtype=np.complex128)
        if h.shape != (dim, dim):
            raise ValidationError("Hamiltonian must match rho dimension.")
        h_eff = (
            h if l_stack is None else (h - 0.5j * np.einsum("kji,kjl->il", l_stack.conj(), l_stack))
        )
    else:
        h_eff = np.asarray(h_eff, dtype=np.complex128)
    return _lindblad_rhs_prepped(rho, -1j * h_eff, l_stack, l_dag_stack, hermitian=hermitian)


def lindblad_rk4(
    rho0,
    hamiltonian,
    jump_ops=(),
    rates=None,
    *,
    dt,
    steps,
    return_trajectory=False,
):
    """Integrate d rho / dt = L(rho) with 4th-order Runge-Kutta using H_eff symmetry."""
    rho = np.array(rho0, dtype=np.complex128, copy=True)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] < 1:
        raise ValidationError("rho0 must be a square 2D matrix.")
    dim = rho.shape[0]
    if isinstance(dt, bool):
        raise ValidationError("dt must be a finite positive number.")
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValidationError("dt must be a finite positive number.")
    steps = integer(steps, "steps", 1)
    h = np.asarray(hamiltonian, dtype=np.complex128)
    if h.shape != (dim, dim):
        raise ValidationError("Hamiltonian must match rho0 dimension.")
    l_stack, l_dag_stack = _prepare_jump_stacks(jump_ops, rates, dim)
    h_eff = h if l_stack is None else (h - 0.5j * np.einsum("kji,kjl->il", l_stack.conj(), l_stack))
    neg_i_heff = np.ascontiguousarray(-1j * h_eff)

    if return_trajectory:
        traj = np.empty((steps + 1, dim, dim), dtype=np.complex128)
        traj[0] = rho

    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    for step_idx in range(steps):
        k1 = _lindblad_rhs_prepped(rho, neg_i_heff, l_stack, l_dag_stack, hermitian=True)
        k2 = _lindblad_rhs_prepped(
            rho + half_dt * k1, neg_i_heff, l_stack, l_dag_stack, hermitian=True
        )
        k3 = _lindblad_rhs_prepped(
            rho + half_dt * k2, neg_i_heff, l_stack, l_dag_stack, hermitian=True
        )
        k4 = _lindblad_rhs_prepped(rho + dt * k3, neg_i_heff, l_stack, l_dag_stack, hermitian=True)
        rho = rho + sixth_dt * (k1 + 2.0 * (k2 + k3) + k4)
        rho = 0.5 * (rho + rho.conj().T)
        if return_trajectory:
            traj[step_idx + 1] = rho

    return traj if return_trajectory else rho


_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2 = math.sqrt(0.5)


def _pack_hermitian(mat, triu_r, triu_c, inv_sqrt2=_SQRT_2):
    """Isometrically pack a Hermitian (D, D) matrix into a real vector of length D^2."""
    d = mat.shape[0]
    out = np.empty(d * d, dtype=np.float64)
    out[:d] = np.diagonal(mat).real
    upper = mat[triu_r, triu_c]
    n_upper = triu_r.shape[0]
    out[d : d + n_upper] = inv_sqrt2 * upper.real
    out[d + n_upper :] = inv_sqrt2 * upper.imag
    return out


def _unpack_hermitian(vec, d, triu_r, triu_c, scale=_INV_SQRT_2):
    """Unpack a real vector of length D^2 into a Hermitian (D, D) complex128 matrix."""
    mat = np.zeros((d, d), dtype=np.complex128)
    idx = np.arange(d)
    mat[idx, idx] = vec[:d]
    n_upper = triu_r.shape[0]
    upper = scale * (vec[d : d + n_upper] + 1j * vec[d + n_upper :])
    mat[triu_r, triu_c] = upper
    mat[triu_c, triu_r] = upper.conj()
    return mat


def _solve_hermitian_steady_state(
    dim, action_fn, *, alpha=1.0, tol=1e-12, maxiter=500, restart=None
):
    """Solve L(rho) + alpha * Tr(rho) * (I / D) = alpha * (I / D) in the real Hermitian subspace."""
    from scipy.sparse.linalg import LinearOperator, gmres

    triu_r, triu_c = np.triu_indices(dim, k=1)
    n_vec = dim * dim
    eye_scale = alpha / dim
    rhs_mat = np.eye(dim, dtype=np.complex128) * eye_scale
    rhs_vec = _pack_hermitian(rhs_mat, triu_r, triu_c)
    x0 = _pack_hermitian(np.eye(dim, dtype=np.complex128) / dim, triu_r, triu_c)

    diag_idx = np.arange(dim)

    def matvec(x):
        rho = _unpack_hermitian(x, dim, triu_r, triu_c)
        res = action_fn(rho)
        tr = float(np.trace(rho).real)
        res[diag_idx, diag_idx] += eye_scale * tr
        return _pack_hermitian(res, triu_r, triu_c)

    linop = LinearOperator((n_vec, n_vec), matvec=matvec, dtype=np.float64)
    if restart is None:
        restart = min(n_vec, 100)
    sol, info = gmres(
        linop,
        rhs_vec,
        x0=x0,
        atol=0.0,
        restart=restart,
        maxiter=maxiter,
        **scipy_tolerance(gmres, tol),
    )
    if info != 0:
        raise RuntimeError(
            f"GMRES did not converge in lindblad_steady_state "
            f"(info={info}, maxiter={maxiter}, tol={tol})."
        )
    rho_ss = _unpack_hermitian(sol, dim, triu_r, triu_c)
    rho_ss = 0.5 * (rho_ss + rho_ss.conj().T)
    tr = float(np.trace(rho_ss).real)
    if abs(tr) > 0:
        rho_ss /= tr
    return rho_ss


def lindblad_steady_state(
    hamiltonian,
    jump_ops=(),
    rates=None,
    *,
    tol=1e-12,
    maxiter=500,
    restart=None,
):
    """Solve for the steady state L(rho_ss) = 0, Tr(rho_ss) = 1 matrix-free via real Hermitian
    GMRES.
    """
    h = np.asarray(hamiltonian, dtype=np.complex128)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValidationError("Hamiltonian must be a square 2D matrix.")
    dim = h.shape[0]
    l_stack, l_dag_stack = _prepare_jump_stacks(jump_ops, rates, dim)
    h_eff = h if l_stack is None else (h - 0.5j * np.einsum("kji,kjl->il", l_stack.conj(), l_stack))
    neg_i_heff = np.ascontiguousarray(-1j * h_eff)
    alpha = max(1.0, float(np.linalg.norm(h_eff, ord="fro")))
    return _solve_hermitian_steady_state(
        dim,
        lambda rho: _lindblad_rhs_prepped(rho, neg_i_heff, l_stack, l_dag_stack, hermitian=True),
        alpha=alpha,
        tol=tol,
        maxiter=maxiter,
        restart=restart,
    )

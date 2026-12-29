"""Matrix-free pure-state quantum geometry using tangent and adjoint sweeps.

The Fubini--Study product is Re[J* (I-|psi><psi|) J v]. A directional
forward sweep and reverse contraction avoid storing all parameter tangents or
the quadratic metric. Natural gradients solve the damped system by linear CG.
Independent state factors contribute additive metrics, including shared
parameters. State-vector cost is exponential in the largest connected factor.
Research background: https://arxiv.org/abs/1909.02108 and
https://arxiv.org/abs/2011.02991. This is not the nonlinear CQNG algorithm.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from ..compute.kernel import compute_operation, memory_budget
from ..errors import ResourceError, ValidationError
from ..ir._structure import split_circuit
from ..ir.compiler import _check_circuit_limits
from ..ir.core import _require_circuit, integer
from ..ir.observables import PauliString
from ._common import _binding_columns, _names, _real_array
from .adjoint import AdjointPlan, _check_adjoint, _is_simple_param, _reverse, _tangent_forward


@dataclass(frozen=True)
class NaturalGradientResult:
    direction: np.ndarray
    parameters: tuple[str, ...]
    converged: bool
    iterations: int
    metric_products: int
    residual_norm: float
    damping: float
    reason: str


@dataclass(frozen=True, eq=False)
class QuantumMetricPlan:
    """Exact numeric pure-state metric products at one binding, on CPU.

    The metric is Re(QGT), not four-times QGT (quantum Fisher information).
    Symbolic angle chain rules include parameter reuse and nonlinear maps.
    Global phase directions cancel. Effects and hardware sampling are excluded.
    """

    circuit: object
    parameters: tuple | None = None
    max_qubits: int | None = None
    max_memory_mb: float | None = None
    max_work: int = 1_000_000
    _plans: tuple = field(init=False, repr=False)
    _row_mib: float = field(init=False, repr=False)
    _check_exprs: tuple = field(init=False, repr=False)
    _metric_kind = "fubini-study"

    def __post_init__(self):
        _require_circuit(self.circuit)
        _check_circuit_limits(self.circuit)
        if self.circuit.has_effects:
            raise ValidationError("Quantum geometry requires a unitary pure-state circuit.")
        if self.max_qubits is not None:
            integer(self.max_qubits, "max_qubits", 1)
            if self.circuit.num_qubits > self.max_qubits:
                raise ResourceError("Quantum geometry exceeds the explicit max_qubits limit.")
        budget = memory_budget(self.max_memory_mb)
        if budget <= 0:
            raise ValidationError("max_memory_mb must be positive.")
        integer(self.max_work, "max_work", 1)
        names = _names(self.parameters, self.circuit.parameters)
        work = 0

        def charge(amount):
            nonlocal work
            work += amount
            if work > self.max_work:
                raise ResourceError("Quantum geometry dependency analysis exceeds max_work.")

        components = split_circuit(self.circuit, charge)
        metadata = (256 * work + 128 * len(names)) / 2**20
        if metadata >= budget:
            raise ResourceError("Quantum geometry descriptors exceed max_memory_mb.")
        plans, peak = [], 0
        positions = {name: i for i, name in enumerate(names)}
        for _, _, child in components:
            indices = tuple(sorted(positions[p] for p in child.parameters if p in positions))
            if not indices:
                continue
            _check_adjoint(child, None, budget - metadata)
            plan = AdjointPlan(
                child,
                (PauliString("I" * child.num_qubits),),
                tuple(names[i] for i in indices),
                None,
                budget - metadata,
            )
            plans.append((plan, indices))
            peak = max(peak, plan._row_mib)
        check_exprs = []
        gp = self.circuit.global_phase
        if not _is_simple_param(gp) and (gp.op is not None or gp.terms):
            check_exprs.append(gp)
        seen_exprs = set()
        for op in self.circuit.operations:
            for angle in op.params:
                if not _is_simple_param(angle) and (angle.op is not None or angle.terms):
                    key = id(angle)
                    if key not in seen_exprs:
                        seen_exprs.add(key)
                        check_exprs.append(angle)
        object.__setattr__(self, "_plans", tuple(plans))
        object.__setattr__(self, "_row_mib", peak + metadata)
        object.__setattr__(self, "_check_exprs", tuple(check_exprs))
        object.__setattr__(self, "parameters", names)
        object.__setattr__(self, "max_memory_mb", budget)

    def to_dict(self):
        return {
            "scope": "real_Fubini_Study_of_zero_initialized_pure_product_factors",
            "num_qubits": self.circuit.num_qubits,
            "parameters": list(self.parameters),
            "differentiated_components": len(self._plans),
            "max_component_qubits": max((p.circuit.num_qubits for p, _ in self._plans), default=0),
            "working_mb": self._row_mib,
            "parameter_reuse": "additive_factor_metrics_in_shared_global_coordinates",
            "roundoff_excluded": True,
        }

    def _bindings(self, bindings):
        columns, count = _binding_columns(
            {} if bindings is None else bindings, self.circuit.parameters, None, label="Metric"
        )
        if count != 1:
            raise ValidationError("Quantum metric products require one binding at a time.")
        for expr in self._check_exprs:
            expr.evaluate(columns)
        return columns

    def _product(self, bindings, vector):
        result = np.zeros(len(self.parameters))
        for plan, indices in self._plans:
            local = {p: bindings[p] for p in plan.circuit.parameters}
            state, tangent = _tangent_forward(
                plan.circuit, local, plan._derivatives, vector[np.asarray(indices)][None, :]
            )
            overlap = np.sum(state.conj() * tangent, axis=-1)
            projected = tangent - state * overlap[:, None]
            result[np.asarray(indices)] += (
                0.5
                * _reverse(plan.circuit, local, state, projected, plan._derivatives, len(indices))[
                    0
                ]
            )
        if not np.isfinite(result).all():
            raise ValidationError("Quantum metric products exceed finite real precision.")
        return result

    def matvec(self, bindings, vector):
        """Apply the real Fubini--Study metric without constructing it."""
        value = _real_array(vector, (len(self.parameters),), "Metric vector")
        return self._product(self._bindings(bindings), value)

    def matrix(self, bindings):
        """Explicit small-metric diagnostic; the natural-gradient solver avoids it."""
        from ..sim.dense import _cpu_kernels

        columns = self._bindings(bindings)
        count = len(self.parameters)
        budget_bytes = memory_budget(self.max_memory_mb) * 2**20
        if count * count * 8 + self._row_mib * 2**20 > budget_bytes:
            raise ResourceError("Explicit metric plus working state exceeds max_memory_mb.")
        result = np.zeros((count, count), dtype=np.float64)
        if count == 0:
            return result
        has_gram = _cpu_kernels is not None and hasattr(_cpu_kernels, "fubini_study_gram")
        for plan, indices in self._plans:
            idx_arr = np.asarray(indices, dtype=np.intp)
            p_comp = int(idx_arr.size)
            if p_comp == 0:
                continue
            dim = 1 << int(plan.circuit.num_qubits)
            tangent_bytes = p_comp * dim * 16
            if count * count * 8 + tangent_bytes + self._row_mib * 2**20 <= budget_bytes:
                local = {p: np.broadcast_to(columns[p], (p_comp,)) for p in plan.circuit.parameters}
                state, tangent = _tangent_forward(
                    plan.circuit, local, plan._derivatives, np.eye(p_comp, dtype=np.float64)
                )
                psi = np.ascontiguousarray(state[0], dtype=np.complex128)
                dpsi = np.ascontiguousarray(tangent, dtype=np.complex128)
                gram = np.empty((p_comp, p_comp), dtype=np.float64)
                if has_gram and dim >= 1:
                    _cpu_kernels.fubini_study_gram(psi, dpsi, gram, True)
                else:
                    ov = dpsi.conj() @ psi
                    gram[:] = np.real(dpsi @ dpsi.conj().T - np.outer(ov, ov.conj()))
                result[np.ix_(idx_arr, idx_arr)] += gram
            else:
                local = {p: columns[p] for p in plan.circuit.parameters}
                for j_local, j_global in enumerate(idx_arr):
                    e_local = np.zeros((1, p_comp), dtype=np.float64)
                    e_local[0, j_local] = 1.0
                    state, tangent = _tangent_forward(
                        plan.circuit, local, plan._derivatives, e_local
                    )
                    overlap = np.sum(state.conj() * tangent, axis=-1)
                    projected = tangent - state * overlap[:, None]
                    result[idx_arr, int(j_global)] += (
                        0.5
                        * _reverse(
                            plan.circuit, local, state, projected, plan._derivatives, p_comp
                        )[0]
                    )
        if not np.isfinite(result).all():
            raise ValidationError("Quantum metric products exceed finite real precision.")
        return (result + result.T) * 0.5

    def native_matvec(
        self, bindings, vector, *, backend="torch", sample_weights=None, sample_chunk_size=None
    ):
        """Apply the exact metric on native Torch/JAX tensors and their device."""
        from .native_geometry import native_matvec

        return native_matvec(
            self,
            bindings,
            vector,
            backend=backend,
            sample_weights=sample_weights,
            sample_chunk_size=sample_chunk_size,
        )

    def native_natural_gradient(self, bindings, gradient, *, backend="torch", **options):
        """Certified native CG with gradients retained through metric products."""
        from .native_geometry import native_natural_gradient

        return native_natural_gradient(self, bindings, gradient, backend=backend, **options)

    def spectral_step(self, bindings, gradient, *, block_shapes, backend="torch", **options):
        """Geometry-first active-polar mixing with an explicit displacement bound."""
        from .native_geometry import spectral_step

        return spectral_step(
            self, bindings, gradient, block_shapes=block_shapes, backend=backend, **options
        )

    @compute_operation
    def natural_gradient(
        self,
        bindings,
        gradient,
        *,
        damping=1e-3,
        tolerance=1e-10,
        max_iterations=64,
        preconditioner_rank=0,
    ):
        """Solve (metric + damping*I) direction = gradient by linear CG.

        Convergence and a freshly recomputed residual are reported explicitly.
        This is not a promise of convergence to the global optimum of a loss.
        """
        from ..qml._native_training import _solve_metric
        from ..sim.dense import _TensorOps

        columns = self._bindings(bindings)
        gradient = _real_array(gradient, (len(self.parameters),), "Gradient")
        result, breakdown = _solve_metric(
            lambda row: {"coordinates": self._product(columns, row["coordinates"])},
            {"coordinates": gradient},
            _TensorOps(),
            damping=damping,
            tolerance=tolerance,
            max_iterations=max_iterations,
            preconditioner_rank=preconditioner_rank,
            max_memory_mb=self.max_memory_mb,
            reserved_bytes=math.ceil(self._row_mib * 2**20),
            require_convergence=False,
        )
        reason = (
            "converged"
            if result.converged
            else ("nonpositive_numeric_curvature" if breakdown else "iteration_limit")
        )
        return NaturalGradientResult(
            result.direction["coordinates"],
            self.parameters,
            bool(result.converged),
            int(result.iterations),
            int(result.metric_products),
            float(result.residual_norm),
            result.damping,
            reason,
        )


def quantum_metric(
    circuit, *, parameters=None, max_qubits=None, max_memory_mb=None, max_work=1_000_000
):
    """Prepare matrix-free metric products and damped natural-gradient solves."""
    return QuantumMetricPlan(circuit, parameters, max_qubits, max_memory_mb, max_work)

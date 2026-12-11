"""Pauli-Propagation fast Heisenberg-picture expectation simulator (Rudolph et al., PRX Quantum
2026).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, Operation
from ..ir.dla import _pauli_commutes, _pauli_key, _pauli_mul
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Expression, real


@dataclass(frozen=True)
class PauliPropagationResult:
    """Heisenberg Pauli-propagation expectation estimate with certified truncation error bounds."""

    expectation: float
    eps_trunc_hs: float  # Certified normalized HS bound: sum_l ||Delta_l||_{HS,norm}
    eps_trunc_op: float  # Certified deterministic |E - E_hat| bound: sum_l ||Delta_l||_{Pauli,1}
    hs_norm_deficit: float  # sqrt(sum_l ||Delta_l||_{HS,norm}^2) diagnostic
    peak_terms: int
    final_terms: int
    truncated_terms: int
    n_qubits: int


def _eval_angle(p: float | Expression, bindings: Mapping[str, float]) -> float:
    if isinstance(p, Expression):
        return real(p.evaluate(bindings))
    return real(p)


class PauliPropagationPlan:
    """Heisenberg-picture Pauli-propagation simulator scaling to 40-50+ qubits in pure Python+NumPy.

    Back-propagates O = sum_P c_P P through Clifford gates (exact O(1) symplectic updates,
    zero branching) and non-Clifford Pauli rotations R_G(theta) (branching only when {G, P}=0),
    applying coefficient cutoff `tau`, Pauli-weight cap `w_max`, and optional local
    depolarizing damping `(1 - p)^{w(P)}`. Returns exact <0|O_tilde|0> alongside strict
    certified Hilbert-Schmidt (`eps_trunc_hs`) and operator-norm (`eps_trunc_op`) bounds.
    """

    def __init__(
        self,
        circuit: Circuit,
        observable: PauliString | Hamiltonian | str,
        *,
        tau: float = 1e-4,
        w_max: int | None = 8,
        max_terms: int = 100_000,
        depolarizing_rate: float = 0.0,
    ) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if (
            isinstance(tau, bool)
            or not isinstance(tau, (int, float, np.number))
            or not math.isfinite(float(tau))
            or float(tau) < 0.0
            or isinstance(max_terms, bool)
            or not isinstance(max_terms, (int, np.integer))
            or int(max_terms) < 1
            or isinstance(depolarizing_rate, bool)
            or not isinstance(depolarizing_rate, (int, float, np.number))
            or not math.isfinite(float(depolarizing_rate))
            or not (0.0 <= float(depolarizing_rate) <= 1.0)
        ):
            raise ValidationError("Invalid tau, max_terms, or depolarizing_rate.")
        if w_max is not None and (
            isinstance(w_max, bool) or not isinstance(w_max, (int, np.integer)) or int(w_max) < 0
        ):
            raise ValidationError("w_max must be an integer >= 0 or None.")
        self.circuit = circuit
        self.num_qubits = circuit.num_qubits
        self.tau = float(tau)
        self.w_max = None if w_max is None else int(w_max)
        self.max_terms = int(max_terms)
        self.depolarizing_rate = float(depolarizing_rate)
        self._init_map = self._parse_observable(observable)

    def _parse_observable(
        self, observable: PauliString | Hamiltonian | str
    ) -> dict[tuple[int, int], float]:
        if isinstance(observable, str):
            observable = PauliString(observable)
        if not isinstance(observable, (PauliString, Hamiltonian)):
            raise ValidationError("observable must be a PauliString, Hamiltonian, or Pauli string.")
        terms = (observable,) if isinstance(observable, PauliString) else observable.terms
        out: dict[tuple[int, int], float] = {}
        for t in terms:
            if len(t.paulis) != self.num_qubits:
                raise ValidationError(
                    f"Observable length {len(t.paulis)} does not match circuit qubits "
                    f"{self.num_qubits}."
                )
            if abs(np.imag(t.coefficient)) > 1e-12:
                raise ValidationError("PauliPropagationPlan requires Hermitian observables.")
            key = _pauli_key(t.paulis)
            val = float(np.real(t.coefficient))
            if abs(val) > 0.0:
                out[key] = out.get(key, 0.0) + val
        return {k: v for k, v in out.items() if abs(v) > 0.0}

    def _truncate(
        self, cur: dict[tuple[int, int], float]
    ) -> tuple[dict[tuple[int, int], float], float, float, int]:
        """Apply (tau, w_max, max_terms) truncation and return (kept, l2_sq_drop, l1_drop,
        n_dropped).
        """
        kept: dict[tuple[int, int], float] = {}
        drop_l2_sq = 0.0
        drop_l1 = 0.0
        n_dropped = 0
        for k, v in cur.items():
            if v == 0.0:
                continue
            wt = (k[0] | k[1]).bit_count()
            if abs(v) < self.tau or (self.w_max is not None and wt > self.w_max):
                drop_l2_sq += v * v
                drop_l1 += abs(v)
                n_dropped += 1
            else:
                kept[k] = v

        if len(kept) > self.max_terms:
            # Drop smallest-|c_P| tail into certified error budget
            items = sorted(kept.items(), key=lambda kv: abs(kv[1]), reverse=True)
            for _, v in items[self.max_terms :]:
                drop_l2_sq += v * v
                drop_l1 += abs(v)
                n_dropped += 1
            kept = dict(items[: self.max_terms])
        return kept, drop_l2_sq, drop_l1, n_dropped

    def _apply_rot(
        self,
        cur: dict[tuple[int, int], float],
        gen_key: tuple[int, int],
        theta: float,
    ) -> dict[tuple[int, int], float]:
        c_ang = math.cos(theta)
        s_ang = math.sin(theta)
        # Degenerate angle fast paths
        if abs(s_ang) <= 1e-15:
            if c_ang >= 0.0:
                return cur
            return {k: (v if _pauli_commutes(k, gen_key) else -v) for k, v in cur.items()}
        if abs(c_ang) <= 1e-15:
            nxt: dict[tuple[int, int], float] = {}
            for p_key, coeff in cur.items():
                if _pauli_commutes(p_key, gen_key):
                    nxt[p_key] = nxt.get(p_key, 0.0) + coeff
                else:
                    phase, qp_key = _pauli_mul(gen_key, p_key, self.num_qubits)
                    sign = float(np.real(1.0j * phase)) * (1.0 if s_ang > 0.0 else -1.0)
                    nxt[qp_key] = nxt.get(qp_key, 0.0) + coeff * sign
            return nxt

        nxt = {}
        for p_key, coeff in cur.items():
            if _pauli_commutes(p_key, gen_key):
                nxt[p_key] = nxt.get(p_key, 0.0) + coeff
            else:
                nxt[p_key] = nxt.get(p_key, 0.0) + coeff * c_ang
                phase, qp_key = _pauli_mul(gen_key, p_key, self.num_qubits)
                sign = float(np.real(1.0j * phase))
                nxt[qp_key] = nxt.get(qp_key, 0.0) + coeff * s_ang * sign
        return nxt

    def _step_op(
        self,
        cur: dict[tuple[int, int], float],
        op: Operation,
        bindings: Mapping[str, float],
    ) -> tuple[dict[tuple[int, int], float], bool]:
        """Back-propagate through one gate; returns (updated_map, did_branch)."""
        name = op.name
        if name in {"id", "barrier"}:
            return cur, False
        if name == "rx":
            return self._apply_rot(
                cur, (1 << op.qubits[0], 0), _eval_angle(op.params[0], bindings)
            ), True
        if name == "ry":
            q = op.qubits[0]
            return self._apply_rot(cur, (1 << q, 1 << q), _eval_angle(op.params[0], bindings)), True
        if name in {"rz", "p"}:
            return self._apply_rot(
                cur, (0, 1 << op.qubits[0]), _eval_angle(op.params[0], bindings)
            ), True
        if name == "x":
            return self._apply_rot(cur, (1 << op.qubits[0], 0), math.pi), False
        if name == "y":
            q = op.qubits[0]
            return self._apply_rot(cur, (1 << q, 1 << q), math.pi), False
        if name == "z":
            return self._apply_rot(cur, (0, 1 << op.qubits[0]), math.pi), False
        if name == "s":
            return self._apply_rot(cur, (0, 1 << op.qubits[0]), 0.5 * math.pi), False
        if name == "sdg":
            return self._apply_rot(cur, (0, 1 << op.qubits[0]), -0.5 * math.pi), False
        if name == "t":
            return self._apply_rot(cur, (0, 1 << op.qubits[0]), 0.25 * math.pi), True
        if name == "tdg":
            return self._apply_rot(cur, (0, 1 << op.qubits[0]), -0.25 * math.pi), True
        if name == "sx":
            return self._apply_rot(cur, (1 << op.qubits[0], 0), 0.5 * math.pi), False
        if name == "sxdg":
            return self._apply_rot(cur, (1 << op.qubits[0], 0), -0.5 * math.pi), False
        if name == "h":
            q = op.qubits[0]
            # Exact O(1) Clifford H conjugation: X <-> Z, Y -> -Y
            nxt: dict[tuple[int, int], float] = {}
            bit = 1 << q
            for (xm, zm), coeff in cur.items():
                xq = (xm >> q) & 1
                zq = (zm >> q) & 1
                sign = -1.0 if (xq and zq) else 1.0
                n_xm = (xm & ~bit) | (zq << q)
                n_zm = (zm & ~bit) | (xq << q)
                nxt[(n_xm, n_zm)] = nxt.get((n_xm, n_zm), 0.0) + sign * coeff
            return nxt, False
        if name == "cx":
            c, t = op.qubits
            nxt = {}
            for (xm, zm), coeff in cur.items():
                xc, zc = (xm >> c) & 1, (zm >> c) & 1
                xt, zt = (xm >> t) & 1, (zm >> t) & 1
                sign = -1.0 if (xc and zt and not (xt ^ zc)) else 1.0
                nxt[(xm ^ (xc << t), zm ^ (zt << c))] = (
                    nxt.get((xm ^ (xc << t), zm ^ (zt << c)), 0.0) + sign * coeff
                )
            return nxt, False
        if name == "cz":
            c, t = op.qubits
            cur, _ = self._step_op(cur, Operation("h", (t,)), bindings)
            cur, _ = self._step_op(cur, Operation("cx", (c, t)), bindings)
            cur, _ = self._step_op(cur, Operation("h", (t,)), bindings)
            return cur, False
        if name == "cy":
            # CY = S_t CX Sdg_t -> Heisenberg: S_t^dag, CX, S_t
            c, t = op.qubits
            cur, _ = self._step_op(cur, Operation("s", (t,)), bindings)
            cur, _ = self._step_op(cur, Operation("cx", (c, t)), bindings)
            cur, _ = self._step_op(cur, Operation("sdg", (t,)), bindings)
            return cur, False
        if name == "iswap":
            # iSWAP = S_a S_b SWAP CZ -> Heisenberg: CZ, SWAP, S_b, S_a
            a, b = op.qubits
            cur, _ = self._step_op(cur, Operation("cz", (a, b)), bindings)
            cur, _ = self._step_op(cur, Operation("swap", (a, b)), bindings)
            cur, _ = self._step_op(cur, Operation("s", (b,)), bindings)
            cur, _ = self._step_op(cur, Operation("s", (a,)), bindings)
            return cur, False
        if name == "u":
            # U(theta, phi, lam) = RZ(phi) RY(theta) RZ(lam) up to global phase
            # Heisenberg order (reverse of circuit order): RZ(phi), RY(theta), RZ(lam)
            q = op.qubits[0]
            theta = _eval_angle(op.params[0], bindings)
            phi = _eval_angle(op.params[1], bindings)
            lam = _eval_angle(op.params[2], bindings)
            cur = self._apply_rot(cur, (0, 1 << q), phi)
            cur = self._apply_rot(cur, (1 << q, 1 << q), theta)
            cur = self._apply_rot(cur, (0, 1 << q), lam)
            return cur, True
        if name == "swap":
            a, b = op.qubits
            nxt = {}
            for (xm, zm), coeff in cur.items():
                xa, xb = (xm >> a) & 1, (xm >> b) & 1
                za, zb = (zm >> a) & 1, (zm >> b) & 1
                n_xm = xm ^ ((xa ^ xb) << a) ^ ((xa ^ xb) << b)
                n_zm = zm ^ ((za ^ zb) << a) ^ ((za ^ zb) << b)
                nxt[(n_xm, n_zm)] = nxt.get((n_xm, n_zm), 0.0) + coeff
            return nxt, False
        if name == "rxx":
            q0, q1 = op.qubits
            return self._apply_rot(
                cur, ((1 << q0) | (1 << q1), 0), _eval_angle(op.params[0], bindings)
            ), True
        if name == "ryy":
            q0, q1 = op.qubits
            m = (1 << q0) | (1 << q1)
            return self._apply_rot(cur, (m, m), _eval_angle(op.params[0], bindings)), True
        if name == "rzz":
            q0, q1 = op.qubits
            return self._apply_rot(
                cur, (0, (1 << q0) | (1 << q1)), _eval_angle(op.params[0], bindings)
            ), True
        raise ValidationError(f"PauliPropagationPlan does not support gate {name!r}.")

    def run(self, bindings: Mapping[str, float] | None = None) -> PauliPropagationResult:
        """Back-propagate the observable and evaluate <0...0| U^dag O U |0...0> with error
        certificates.
        """
        if bindings is None:
            raw_bindings: Mapping[str, float] = {}
        elif not isinstance(bindings, Mapping):
            raise ValidationError(
                f"bindings must be a mapping or None; got {type(bindings).__name__}."
            )
        else:
            raw_bindings = bindings
        if set(raw_bindings) != set(self.circuit.parameters):
            raise ValidationError(
                f"Expected exactly these parameter bindings: {self.circuit.parameters}."
            )
        bind: dict[str, float] = {}
        for name, value in raw_bindings.items():
            if isinstance(value, (bool, np.bool_, complex, str, bytes)):
                raise ValidationError(
                    f"Binding for {name!r} must be a finite real scalar; got {value!r}."
                )
            if isinstance(value, np.ndarray):
                if value.ndim != 0 or value.dtype.kind not in "iuf":
                    raise ValidationError(
                        f"Binding for {name!r} must be a finite real scalar; "
                        f"got shape {value.shape} and dtype {value.dtype}."
                    )
                bind[name] = real(value.item())
            else:
                bind[name] = real(value)
        real(self.circuit.global_phase.evaluate(bind))
        cur, init_l2_sq, init_l1, init_nd = self._truncate(dict(self._init_map))
        peak = max(len(self._init_map), len(cur))
        eps_hs = math.sqrt(init_l2_sq) if init_nd > 0 else 0.0
        eps_op = init_l1 if init_nd > 0 else 0.0
        hs_def_sq = init_l2_sq if init_nd > 0 else 0.0
        total_dropped = init_nd
        damp = 1.0 - self.depolarizing_rate

        for op in reversed(self.circuit.operations):
            if self.depolarizing_rate > 0.0 and op.name not in {"id", "barrier"}:
                # Heisenberg adjoint of post-gate noise (E o U)^dag(O) = U^dag E^dag(O) U:
                # apply E^dag diagonally on touched qubits BEFORE conjugating by U^dag!
                qmask = 0
                for q in op.qubits:
                    qmask |= 1 << q
                cur = {
                    k: v * (damp ** (((k[0] | k[1]) & qmask).bit_count())) for k, v in cur.items()
                }
            cur, branched = self._step_op(cur, op, bind)
            peak = max(peak, len(cur))
            if branched or self.depolarizing_rate > 0.0 or self.w_max is not None:
                cur, l2_sq, l1, nd = self._truncate(cur)
                if nd > 0:
                    eps_hs += math.sqrt(l2_sq)
                    eps_op += l1
                    hs_def_sq += l2_sq
                    total_dropped += nd

        # Readout on |0...0>: only pure-Z/I terms (x_mask == 0) survive with eigenvalue +1
        exp_val = float(sum(v for (xm, _), v in cur.items() if xm == 0))
        return PauliPropagationResult(
            expectation=exp_val,
            eps_trunc_hs=float(eps_hs),
            eps_trunc_op=float(eps_op),
            hs_norm_deficit=float(math.sqrt(hs_def_sq)),
            peak_terms=peak,
            final_terms=len(cur),
            truncated_terms=total_dropped,
            n_qubits=self.num_qubits,
        )


__all__ = [
    "PauliPropagationPlan",
    "PauliPropagationResult",
]

"""Large-Scale Low-Entanglement MPS Native Hybrid Quantum Layer.

Bridges OpenQML's Matrix Product State engine (`MPSBackend`) directly into
PyTorch `nn.Module` (with full `torch.func.vmap`/`jvp`/`jacfwd`/`jacrev` and
`create_graph=True` double-backward) and JAX (`@jax.custom_vjp`, `@jax.custom_jvp`,
`jax.vmap`, `jax.jit`, `jax.jacrev`, `jax.jacfwd`, `jax_mps_hvp`, `jax_mps_hessian`,
`jax_mps_gauss_newton_vp`), enabling end-to-end differentiable quantum-classical
hybrid training at 20-200+ qubits on low-entanglement circuits where dense 2^n
statevector simulation OOMs.
"""

from __future__ import annotations

import contextvars
import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import islice
from typing import Any

import numpy as np

from ..compute.kernel import _torch_capturing, resolve_memory_budget_bytes
from ..errors import MissingDependencyError, NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, CircuitBuilder
from ..ir.observables import Hamiltonian, PauliString, _pauli_sites, _pauli_terms
from ..ir.parameters import Parameter
from ..sim._mps import (
    MPSBackend,
    MPSEntanglementReport,
    mps_adjoint_vjp,
    mps_entanglement_report,
    mps_fubini_study_metric,
)
from .init_strategies import gaussian_small_angle_init, identity_block_init

_MPS_HVP_EPS: contextvars.ContextVar[float] = contextvars.ContextVar("_MPS_HVP_EPS", default=1e-4)


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValidationError(f"{name} must be a positive integer.")
    ival = int(val)
    if ival < 1:
        raise ValidationError(f"{name} must be >= 1.")
    return ival


def _optional_bond(value):
    return None if value is None else _validate_positive_int(value, "max_bond_dimension")


def build_mps_brickwall_circuit(
    num_qubits: int,
    depth: int,
    input_dim: int,
    *,
    entangler: str = "rzz",
    reupload: bool = True,
) -> tuple[Circuit, tuple[str, ...], tuple[str, ...]]:
    """Build a 1D nearest-neighbor brick-wall circuit tailored for MPS execution.

    Every entangling gate acts strictly on adjacent wires (q, q+1), keeping the
    entanglement controlled by the number of entangling layers. Features
    wider than the register are loaded in consecutive blocks with alternating
    rotation axes. Reupload repeats the feature map before each trained block.
    """
    n_q = _validate_positive_int(num_qubits, "num_qubits")
    d = _validate_positive_int(depth, "depth")
    n_in = _validate_positive_int(input_dim, "input_dim")
    if not isinstance(reupload, bool):
        raise ValidationError("reupload must be a boolean.")
    if entangler not in {"rzz", "cz", "cx"}:
        raise ValidationError(f"Unsupported entangler {entangler!r}; choose 'rzz', 'cz', or 'cx'.")

    x_params = tuple(Parameter(f"x_{i}") for i in range(n_in))
    input_names = tuple(p.name for p in x_params)
    weight_names: list[str] = []

    c = CircuitBuilder(n_q)
    for layer in range(d):
        if layer == 0 or reupload:
            if n_in <= n_q:
                for wire in range(n_q):
                    c.ry(x_params[wire % n_in], wire)
            else:
                for block, start in enumerate(range(0, n_in, n_q)):
                    rotate = c.rx if block % 2 else c.ry
                    for wire, parameter in enumerate(x_params[start : start + n_q]):
                        rotate(parameter, wire)
        for q in range(n_q):
            wy = Parameter(f"wy_l{layer}_q{q}")
            wz = Parameter(f"wz_l{layer}_q{q}")
            weight_names.extend((wy.name, wz.name))
            c.ry(wy, q).rz(wz, q)
        if n_q > 1:
            start = layer % 2
            pairs = [(q, q + 1) for q in range(start, n_q - 1, 2)]
            if not pairs:
                pairs = [(0, 1)]
            for q0, q1 in pairs:
                if entangler == "rzz":
                    we = Parameter(f"wzz_l{layer}_q{q0}_{q1}")
                    weight_names.append(we.name)
                    c.rzz(we, q0, q1)
                elif entangler == "cz":
                    c.cz(q0, q1)
                else:
                    c.cx(q0, q1)
    return c.build(), input_names, tuple(weight_names)


# Constant anti-Hermitian generators dU/dtheta @ U^dagger for standard 1/2-qubit rotations
_GEN_RX = np.array([[0.0, -0.5j], [-0.5j, 0.0]], dtype=np.complex128)
_GEN_RY = np.array([[0.0, -0.5], [0.5, 0.0]], dtype=np.complex128)
_GEN_RZ_DIAG = np.array([-0.5j, 0.5j], dtype=np.complex128)
_GEN_RZ = np.diag(_GEN_RZ_DIAG)
_GEN_RZZ_DIAG = np.array([-0.5j, 0.5j, 0.5j, -0.5j], dtype=np.complex128)
_GEN_RZZ = np.diag(_GEN_RZZ_DIAG)

_PAULI_2X2: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _b_apply_1q(site: np.ndarray, mat: np.ndarray, *, in_place: bool = False) -> np.ndarray:
    """Apply a 1-qubit gate matrix ``(2, 2)`` or batched ``(B, 2, 2)`` to site ``(B,
    cl, 2, cr)``.
    """
    if mat.ndim == 2:
        m01 = mat[0, 1]
        m10 = mat[1, 0]
        if m01 == 0.0 and m10 == 0.0:
            out = site if (in_place and site.flags.writeable) else site.copy()
            out[:, :, 0, :] *= mat[0, 0]
            out[:, :, 1, :] *= mat[1, 1]
            return out
        s0 = site[:, :, 0, :]
        s1 = site[:, :, 1, :]
        out = np.empty_like(site)
        out[:, :, 0, :] = mat[0, 0] * s0 + m01 * s1
        out[:, :, 1, :] = m10 * s0 + mat[1, 1] * s1
        return out
    s0 = site[:, :, 0, :]
    s1 = site[:, :, 1, :]
    out = np.empty_like(site)
    out[:, :, 0, :] = mat[:, 0, 0, None, None] * s0 + mat[:, 0, 1, None, None] * s1
    out[:, :, 1, :] = mat[:, 1, 0, None, None] * s0 + mat[:, 1, 1, None, None] * s1
    return out


def _b_apply_1q_diag(site: np.ndarray, diag: np.ndarray, *, in_place: bool = False) -> np.ndarray:
    """Apply a diagonal 1-qubit gate ``(2,)`` or ``(B, 2)`` to site ``(B, cl, 2, cr)``."""
    out = site if (in_place and site.flags.writeable) else site.copy()
    if diag.ndim == 1:
        out[:, :, 0, :] *= diag[0]
        out[:, :, 1, :] *= diag[1]
    else:
        out[:, :, 0, :] *= diag[:, 0, None, None]
        out[:, :, 1, :] *= diag[:, 1, None, None]
    return out


def _b_apply_pauli_1q(site: np.ndarray, pauli: str) -> np.ndarray:
    if pauli == "I":
        return site
    if pauli == "Z":
        out = site.copy()
        out[:, :, 1, :] = -out[:, :, 1, :]
        return out
    out = np.empty_like(site)
    if pauli == "X":
        out[:, :, 0, :] = site[:, :, 1, :]
        out[:, :, 1, :] = site[:, :, 0, :]
    else:  # "Y"
        out[:, :, 0, :] = -1.0j * site[:, :, 1, :]
        out[:, :, 1, :] = 1.0j * site[:, :, 0, :]
    return out


def _b_contract_2q(
    left: np.ndarray,
    right: np.ndarray,
    mat: np.ndarray | None,
    *,
    diag: np.ndarray | None = None,
) -> np.ndarray:
    """Contract adjacent batched MPS sites and apply a 2-qubit gate -> ``(B, 2*cl, 2*cr)``."""
    b_sz, cl, _, cm = left.shape
    cr = right.shape[3]
    theta = np.matmul(
        left.reshape(b_sz, cl * 2, cm),
        right.reshape(b_sz, cm, 2 * cr),
    )
    if diag is not None:
        t4 = theta.reshape(b_sz, cl, 4, cr)
        if diag.ndim == 1:
            t4 *= diag[None, None, :, None]
        else:
            t4 *= diag[:, None, :, None]
        return theta
    assert mat is not None
    t4 = theta.reshape(b_sz, cl, 4, cr)
    if mat.ndim == 2:
        out = np.matmul(mat, t4.reshape(b_sz * cl, 4, cr))
        return out.reshape(b_sz, cl * 2, 2 * cr)
    out = np.matmul(mat[:, None, :, :], t4)
    return out.reshape(b_sz, cl * 2, 2 * cr)


def _b_move_center(sites: list[np.ndarray], center: int, target: int) -> None:
    """Move MPS orthogonality center in batched mode via thin QR sweeps."""
    if center < target:
        for q in range(center, target):
            s = sites[q]
            b_sz, cl, _, cr = s.shape
            q_mat, r_mat = np.linalg.qr(s.reshape(b_sz, cl * 2, cr), mode="reduced")
            new_r = q_mat.shape[2]
            sites[q] = np.ascontiguousarray(q_mat).reshape(b_sz, cl, 2, new_r)
            nxt = sites[q + 1]
            nr = nxt.shape[3]
            sites[q + 1] = np.matmul(r_mat, nxt.reshape(b_sz, cr, 2 * nr)).reshape(
                b_sz, new_r, 2, nr
            )
    elif center > target:
        for q in range(center, target, -1):
            s = sites[q]
            b_sz, cl, _, cr = s.shape
            q_mat, r_mat = np.linalg.qr(
                s.reshape(b_sz, cl, 2 * cr).transpose(0, 2, 1), mode="reduced"
            )
            new_l = q_mat.shape[2]
            sites[q] = np.ascontiguousarray(q_mat.transpose(0, 2, 1)).reshape(b_sz, new_l, 2, cr)
            prv = sites[q - 1]
            pl = prv.shape[1]
            sites[q - 1] = np.matmul(
                prv.reshape(b_sz, pl * 2, cl), r_mat.transpose(0, 2, 1)
            ).reshape(b_sz, pl, 2, new_l)


def _b_two_site(
    sites: list[np.ndarray],
    qubits: tuple[int, ...],
    mat: np.ndarray | None,
    max_bond: int,
    *,
    diag: np.ndarray | None = None,
    normalize: bool = True,
) -> tuple[np.ndarray, int, bool]:
    """Apply a 2-qubit gate to batched MPS sites ``(B, cl, 2, cm)`` and ``(B, cm, 2, cr)``."""
    a, b = (qubits[0], qubits[1]) if qubits[0] < qubits[1] else (qubits[1], qubits[0])
    if qubits[0] != a:
        if diag is not None:
            diag = diag[..., [0, 2, 1, 3]]
        elif mat is not None:
            if mat.ndim == 2:
                mat = mat.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
            else:
                mat = mat.reshape(-1, 2, 2, 2, 2).transpose(0, 2, 1, 4, 3).reshape(-1, 4, 4)
    left, right = sites[a], sites[b]
    b_sz, cl = left.shape[0], left.shape[1]
    cr = right.shape[3]
    rows, cols = 2 * cl, 2 * cr
    block = _b_contract_2q(left, right, mat, diag=diag)
    min_dim = rows if rows < cols else cols
    if min_dim <= max_bond:
        size = min_dim
        if not np.isfinite(block).all():
            raise NumericalError("Compute input or result is not finite.")
        if rows <= cols:
            u = np.broadcast_to(np.eye(rows, dtype=np.complex128), (b_sz, rows, rows)).copy()
            rem = block
        else:
            try:
                u, rem = np.linalg.qr(block, mode="reduced")
            except np.linalg.LinAlgError as exc:
                raise NumericalError("MPS QR decomposition did not converge.") from exc
        discarded = np.zeros(b_sz, dtype=np.float64)
        truncated = False
    else:
        if not np.isfinite(block).all():
            raise NumericalError("Compute input or result is not finite.")
        try:
            u_full, singular, vh_full = np.linalg.svd(block, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise NumericalError("MPS SVD decomposition did not converge.") from exc
        size = max_bond
        s2 = np.square(singular)
        total_weight = np.sum(s2, axis=1)
        if not np.all(np.isfinite(total_weight)) or (normalize and np.any(total_weight <= 0.0)):
            raise NumericalError("MPS SVD singular values collapsed to non-finite or zero norm.")
        tail_weight = np.sum(s2[:, size:], axis=1)
        discarded = np.minimum(
            1.0,
            np.divide(
                tail_weight, total_weight, out=np.zeros_like(total_weight), where=total_weight > 0
            ),
        )
        u = u_full[:, :, :size]
        kept = singular[:, :size]
        vh = vh_full[:, :size, :]
        if normalize:
            kept_norm = np.linalg.norm(kept, axis=1, keepdims=True)
            if not np.all(np.isfinite(kept_norm)) or np.any(kept_norm <= 0.0):
                raise NumericalError(
                    "MPS SVD singular values collapsed to non-finite or zero norm."
                )
            scaled = kept / kept_norm
        else:
            scaled = kept
        rem = scaled[:, :, None] * vh
        truncated = True
    sites[a] = np.ascontiguousarray(u).reshape(b_sz, cl, 2, size)
    sites[b] = np.ascontiguousarray(rem).reshape(b_sz, size, 2, cr)
    return discarded, size, truncated


def _b_interval_tensor(sites, start, end):
    batch, left, _, _ = sites[start].shape
    block = sites[start].reshape(batch, 2 * left, -1)
    for site in sites[start + 1 : end]:
        block = (block @ site.reshape(batch, site.shape[1], -1)).reshape(
            batch, block.shape[1] * 2, site.shape[-1]
        )
    return block.reshape(batch, left, 1 << (end - start), sites[end - 1].shape[-1])


def _b_wide_gate(sites, wires, matrix, max_bond, *, normalize):
    """Batched local contraction and unnormalized or normalized TT splitting."""
    from ..sim._mps import _ordered_multisite_matrix

    start, end = min(wires), max(wires) + 1
    block = _b_interval_tensor(sites, start, end)
    batch, left, _, right = block.shape
    matrix = _ordered_multisite_matrix(matrix, wires)
    block = (matrix[:, None] if matrix.ndim == 3 else matrix) @ block
    lost = np.zeros(batch)
    truncated = False
    peak = 1
    for index in range(start, end - 1):
        rows = 2 * left
        theta = block.reshape(batch, rows, -1)
        columns = theta.shape[-1]
        rank = min(rows, columns)
        if not np.isfinite(theta).all():
            raise NumericalError("MPS multi-site contraction produced nonfinite results.")
        try:
            if rank <= max_bond:
                if rows <= columns:
                    u = np.broadcast_to(np.eye(rank, dtype=theta.dtype), (batch, rank, rank))
                    rem = theta
                else:
                    u, rem = np.linalg.qr(theta, mode="reduced")
            else:
                u, singular, vh = np.linalg.svd(theta, full_matrices=False)
                power = singular**2
                total = power.sum(axis=1)
                if not np.isfinite(total).all() or (normalize and np.any(total <= 0)):
                    raise NumericalError("MPS multi-site factorization lost the state norm.")
                tail = power[:, max_bond:].sum(axis=1)
                lost += np.minimum(
                    1.0, np.divide(tail, total, out=np.zeros_like(total), where=total > 0)
                )
                rank = max_bond
                kept = singular[:, :rank]
                if normalize:
                    kept /= np.linalg.norm(kept, axis=1, keepdims=True)
                rem = kept[:, :, None] * vh[:, :rank]
                u = u[:, :, :rank]
                truncated = True
        except np.linalg.LinAlgError as exc:
            raise NumericalError("MPS multi-site decomposition did not converge.") from exc
        sites[index] = np.array(u, copy=True, order="C").reshape(batch, left, 2, rank)
        block, left = rem, rank
        peak = max(peak, rank)
    sites[end - 1] = np.ascontiguousarray(block).reshape(batch, left, 2, right)
    return lost, peak, truncated


def _b_apply_gate(sites, wires, matrix, max_bond, *, diag=None, normalize=True):
    if len(wires) == 2:
        return _b_two_site(sites, wires, matrix, max_bond, diag=diag, normalize=normalize)
    return _b_wide_gate(sites, wires, matrix, max_bond, normalize=normalize)


def _b_rank_bound(sites, wires):
    from ..sim._mps import _multisite_rank_bound

    return _multisite_rank_bound(
        sites[min(wires)].shape[1], sites[max(wires)].shape[-1], len(wires)
    )


def _physical_word(term, positions):
    word = _pauli_sites(term)
    if positions is None:
        return word
    return tuple(sorted((positions[q], axis) for q, axis in word))


def _b_gram_envs(
    bra_sites: list[np.ndarray], ket_sites: list[np.ndarray]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build batched left and right overlap environments in one L-to-R and R-to-L sweep."""
    n = len(ket_sites)
    b_sz = ket_sites[0].shape[0]
    unit = np.ones((b_sz, 1, 1), dtype=np.complex128)
    left_envs: list[np.ndarray] = [unit] * (n + 1)
    right_envs: list[np.ndarray] = [unit] * (n + 1)
    cur_l = unit
    for q in range(n):
        bs = bra_sites[q]
        ks = ket_sites[q]
        bl, _, br = bs.shape[1], bs.shape[2], bs.shape[3]
        kl, _, kr = ks.shape[1], ks.shape[2], ks.shape[3]
        tmp = np.matmul(cur_l.transpose(0, 2, 1), np.conj(bs).reshape(b_sz, bl, 2 * br)).reshape(
            b_sz, kl * 2, br
        )
        cur_l = np.matmul(tmp.transpose(0, 2, 1), ks.reshape(b_sz, kl * 2, kr))
        left_envs[q + 1] = cur_l
    cur_r = unit
    for q in range(n - 1, -1, -1):
        bs = bra_sites[q]
        ks = ket_sites[q]
        bl, _, br = bs.shape[1], bs.shape[2], bs.shape[3]
        kl, _, kr = ks.shape[1], ks.shape[2], ks.shape[3]
        tmp = np.matmul(np.conj(bs).reshape(b_sz, bl * 2, br), cur_r).reshape(b_sz, bl, 2 * kr)
        cur_r = np.matmul(tmp, ks.reshape(b_sz, kl, 2 * kr).transpose(0, 2, 1))
        right_envs[q] = cur_r
    return left_envs, right_envs


def _b_read_observables(
    bra_sites: list[np.ndarray],
    ket_sites: list[np.ndarray],
    obs_tuple: tuple[PauliString | Hamiltonian, ...],
    *,
    factor: float = 1.0,
    wire_order=None,
) -> np.ndarray:
    """Evaluate ``factor * Re(<bra|O_m|ket>)`` for all observables using cached Gram
    environments.
    """
    n = len(ket_sites)
    b_sz = ket_sites[0].shape[0]
    positions = None if wire_order is None else {wire: site for site, wire in enumerate(wire_order)}
    terms_by_out = tuple(
        tuple(
            (_physical_word(term, positions), term.coefficient)
            for term in _pauli_terms(obs)
            if term.coefficient
        )
        for obs in obs_tuple
    )
    unique_words = dict.fromkeys(word for row in terms_by_out for word, _ in row if word)

    left_envs, right_envs = _b_gram_envs(bra_sites, ket_sites)
    word_vals = {}
    for word in unique_words:
        q_start, q_end = word[0][0], word[-1][0]
        active = dict(word)
        cur = left_envs[q_start]
        for q in range(q_start, q_end + 1):
            bs = bra_sites[q]
            ks = _b_apply_pauli_1q(ket_sites[q], active.get(q, "I"))
            bl, br = bs.shape[1], bs.shape[3]
            kl, kr = ks.shape[1], ks.shape[3]
            tmp = np.matmul(cur.transpose(0, 2, 1), np.conj(bs).reshape(b_sz, bl, 2 * br)).reshape(
                b_sz, kl * 2, br
            )
            cur = np.matmul(tmp.transpose(0, 2, 1), ks.reshape(b_sz, kl * 2, kr))
        word_vals[word] = np.sum(cur * right_envs[q_end + 1], axis=(1, 2)).real

    id_overlap = np.sum(left_envs[n], axis=(1, 2)).real if factor != 1.0 else None
    out = np.zeros((b_sz, len(obs_tuple)), dtype=np.float64)
    for m, row in enumerate(terms_by_out):
        acc = np.zeros(b_sz, dtype=np.float64)
        for w, c in row:
            if w in word_vals:
                acc += c * word_vals[w]
            else:
                if id_overlap is None:
                    acc += c
                else:
                    acc += c * id_overlap
        out[:, m] = factor * acc
    return out


def _compile_batched_tape(
    circuit: Circuit,
    x_2d: np.ndarray,
    w_arr: np.ndarray,
    in_names: tuple[str, ...],
    w_names: tuple[str, ...],
    active_params: tuple[str, ...] | None = None,
    *,
    wire_order=None,
) -> list[tuple[object | None, tuple[int, ...], np.ndarray | None, np.ndarray | None, list]]:
    """Compile routed circuit gates into batched static/vectorized matrices and derivative specs."""
    from ..autodiff.adjoint import _derivative_matrix
    from ..sim._mps import _routed
    from ..sim.dense import _FIXED, _gate_matrix, _TensorOps

    b_sz = x_2d.shape[0]
    in_index = {name: i for i, name in enumerate(in_names)}
    in_set = set(in_names)
    w_bind = {name: float(val) for name, val in zip(w_names, w_arr, strict=False)}
    zero_x_bind = dict(w_bind)
    for name in in_names:
        zero_x_bind[name] = 0.0
    p_index = {name: i for i, name in enumerate(active_params)} if active_params else {}
    need_derivs = bool(p_index)

    ops = _TensorOps()
    order = list(range(circuit.num_qubits)) if wire_order is None else wire_order
    bindings_cache: list[dict[str, float]] | None = None

    def _get_bindings() -> list[dict[str, float]]:
        nonlocal bindings_cache
        if bindings_cache is None:
            bindings_cache = []
            for b in range(b_sz):
                bd = dict(w_bind)
                for idx_i, name in enumerate(in_names):
                    bd[name] = float(x_2d[b, idx_i])
                bindings_cache.append(bd)
        return bindings_cache

    compiled: list[
        tuple[object | None, tuple[int, ...], np.ndarray | None, np.ndarray | None, list]
    ] = []
    for gate, wires in _routed(circuit, order, multisite=True):
        if gate is None:
            compiled.append((None, wires, _FIXED["swap"], None, []))
            continue

        # Check whether any parameter expression depends on input_parameters
        uses_input = False
        for expr in gate.params:
            if getattr(expr, "parameters", frozenset()) & in_set:
                uses_input = True
                break

        if not uses_input:
            eval_params = tuple(float(v.evaluate(w_bind)) for v in gate.params)
            mat = _gate_matrix(gate.name, eval_params, ops, gate.matrix)
            diag: np.ndarray | None = None
            if len(wires) == 2 and gate.name in ("rzz", "cz"):
                diag = np.diag(mat).copy()
                mat_store: np.ndarray | None = None
            elif len(wires) == 1 and gate.name in ("rz", "z", "s", "t", "p", "phase"):
                diag = np.diag(mat).copy()
                mat_store = None
            else:
                mat_store = mat

            derivs: list[tuple[int, np.ndarray | None, np.ndarray | None, float | np.ndarray]] = []
            if need_derivs:
                mat_dag = mat.conj().T
                slot_cache: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}
                for p_slot, expr in enumerate(gate.params):
                    for pname in getattr(expr, "parameters", ()):
                        if pname in p_index:
                            dval = float(expr.derivative(pname).evaluate(w_bind))
                            if dval != 0.0:
                                if p_slot not in slot_cache:
                                    if gate.name == "ry":
                                        slot_cache[p_slot] = (_GEN_RY, None)
                                    elif gate.name == "rx":
                                        slot_cache[p_slot] = (_GEN_RX, None)
                                    elif gate.name == "rz":
                                        slot_cache[p_slot] = (None, _GEN_RZ_DIAG)
                                    elif gate.name == "rzz":
                                        slot_cache[p_slot] = (None, _GEN_RZZ_DIAG)
                                    else:
                                        du = _derivative_matrix(gate.name, eval_params, p_slot, mat)
                                        slot_cache[p_slot] = (du @ mat_dag, None)
                                op_m, op_d = slot_cache[p_slot]
                                derivs.append((p_index[pname], op_m, op_d, dval))
            compiled.append((gate, wires, mat_store, diag, derivs))
            continue

        # Input-dependent gate: try vectorized affine rotation path first
        fast_rot = len(gate.params) == 1 and gate.name in ("rx", "ry", "rz", "rzz")
        theta_vec: np.ndarray | None = None
        if fast_rot:
            expr0 = gate.params[0]
            expr_in = getattr(expr0, "parameters", frozenset()) & in_set
            is_affine = True
            coeffs: list[tuple[int, float]] = []
            for pname in expr_in:
                d_e = expr0.derivative(pname)
                if getattr(d_e, "parameters", frozenset()) & in_set:
                    is_affine = False
                    break
                coeffs.append((in_index[pname], float(d_e.evaluate(w_bind))))
            if is_affine:
                offset = float(expr0.evaluate(zero_x_bind))
                theta_vec = np.full(b_sz, offset, dtype=np.float64)
                for col_i, cval in coeffs:
                    if cval != 0.0:
                        theta_vec += cval * x_2d[:, col_i]

        if theta_vec is not None:
            half = 0.5 * theta_vec
            mat_store = None
            diag = None
            if gate.name == "ry":
                c = np.cos(half)
                s = np.sin(half)
                mat_b = np.empty((b_sz, 2, 2), dtype=np.complex128)
                mat_b[:, 0, 0] = c
                mat_b[:, 0, 1] = -s
                mat_b[:, 1, 0] = s
                mat_b[:, 1, 1] = c
                mat_store = mat_b
                gen_m, gen_d = _GEN_RY, None
            elif gate.name == "rx":
                c = np.cos(half)
                s = -1.0j * np.sin(half)
                mat_b = np.empty((b_sz, 2, 2), dtype=np.complex128)
                mat_b[:, 0, 0] = c
                mat_b[:, 0, 1] = s
                mat_b[:, 1, 0] = s
                mat_b[:, 1, 1] = c
                mat_store = mat_b
                gen_m, gen_d = _GEN_RX, None
            elif gate.name == "rz":
                em = np.exp(-1.0j * half)
                diag = np.empty((b_sz, 2), dtype=np.complex128)
                diag[:, 0] = em
                diag[:, 1] = np.conj(em)
                gen_m, gen_d = None, _GEN_RZ_DIAG
            else:  # rzz
                em = np.exp(-1.0j * half)
                ep = np.conj(em)
                diag = np.empty((b_sz, 4), dtype=np.complex128)
                diag[:, 0] = em
                diag[:, 1] = ep
                diag[:, 2] = ep
                diag[:, 3] = em
                gen_m, gen_d = None, _GEN_RZZ_DIAG

            derivs = []
            if need_derivs:
                expr0 = gate.params[0]
                for pname in getattr(expr0, "parameters", ()):
                    if pname in p_index:
                        d_e = expr0.derivative(pname)
                        if getattr(d_e, "parameters", frozenset()) & in_set:
                            bds = _get_bindings()
                            d_arr = np.fromiter(
                                (float(d_e.evaluate(bd)) for bd in bds),
                                dtype=np.float64,
                                count=b_sz,
                            )
                            if np.any(d_arr != 0.0):
                                derivs.append((p_index[pname], gen_m, gen_d, d_arr))
                        else:
                            dval = float(d_e.evaluate(w_bind))
                            if dval != 0.0:
                                derivs.append((p_index[pname], gen_m, gen_d, dval))
            compiled.append((gate, wires, mat_store, diag, derivs))
            continue

        # General fallback for nonlinear / multi-parameter input-dependent gates
        bds = _get_bindings()
        dim = 1 << len(wires)
        mat_b = np.empty((b_sz, dim, dim), dtype=np.complex128)
        eval_params_list: list[tuple[float, ...]] = []
        for b in range(b_sz):
            ep_b = tuple(float(v.evaluate(bds[b])) for v in gate.params)
            eval_params_list.append(ep_b)
            mat_b[b] = _gate_matrix(gate.name, ep_b, ops, gate.matrix)

        derivs = []
        if need_derivs:
            slot_ops: dict[int, np.ndarray] = {}
            for p_slot, expr in enumerate(gate.params):
                for pname in getattr(expr, "parameters", ()):
                    if pname in p_index:
                        d_e = expr.derivative(pname)
                        d_arr = np.fromiter(
                            (float(d_e.evaluate(bd)) for bd in bds),
                            dtype=np.float64,
                            count=b_sz,
                        )
                        if np.any(d_arr != 0.0):
                            if p_slot not in slot_ops:
                                op_b = np.empty((b_sz, dim, dim), dtype=np.complex128)
                                for b in range(b_sz):
                                    du = _derivative_matrix(
                                        gate.name, eval_params_list[b], p_slot, mat_b[b]
                                    )
                                    op_b[b] = du @ mat_b[b].conj().T
                                slot_ops[p_slot] = op_b
                            derivs.append((p_index[pname], slot_ops[p_slot], None, d_arr))
        compiled.append((gate, wires, mat_b, None, derivs))

    return compiled


def _exact_batch_admission(circuit, observables, input_names, weight_names, bond, *, derivative):
    from ..ir.observables import SparseHamiltonian, SparsePauliString
    from ..sim._mps import _layout
    from ..sim._mps_readout import sparse_readout_cone

    if set(circuit.parameters) - (set(input_names) | set(weight_names)):
        raise ValidationError("Bind parameters before numeric MPS execution.")
    budget = resolve_memory_budget_bytes()
    cap = MPSBackend(max_bond_dimension=bond)._effective_bond_limit(budget)
    if any(isinstance(term, (SparsePauliString, SparseHamiltonian)) for term in observables):
        circuit, observables, _, budget = sparse_readout_cone(
            circuit, observables, max_work=math.inf, budget=budget
        )
    if 256 * circuit.num_qubits + 512 * len(circuit.operations) > budget:
        raise ResourceError("Batched MPS circuit bookkeeping exceeds available memory.")
    profile, reason = _layout(circuit, cap, math.inf, truncate=False, multisite=True)
    if profile is None or not profile["analysis_complete"]:
        raise ResourceError("MPS admission rejected the circuit: " + reason)
    # Bound the resident gate tape (including parameter-dependent local
    # generators) before any batch tensors or matrix arrays are allocated.
    tape = 512 * profile["routing_swaps"]
    for op in circuit.operations:
        if op.name == "barrier":
            continue
        arity = len(op.qubits)
        matrix_bytes = 16 * (1 << (2 * arity))
        slots = len(op.params) if derivative else 0
        references = sum(len(param.parameters) for param in op.params) if derivative else 0
        tape += 512 + matrix_bytes * (1 + slots) + 128 * references
    per_row = (
        profile["workspace_bytes"]
        + tape
        + 128 * (len(input_names) + len(weight_names) + len(observables))
    )
    if derivative:
        # Reverse ket and independent costate workspaces have separate
        # runtime admission; reserve at least three forward working sets.
        per_row += 2 * profile["workspace_bytes"]
    tile = budget // max(1, per_row)
    if tile < 1:
        raise ResourceError("A single batched MPS row exceeds the available memory workspace.")
    return circuit, tuple(observables), profile["max_bond"], tile


def _batched_mps_forward_eval(
    circuit: Circuit,
    obs_tuple: tuple[PauliString | Hamiltonian, ...],
    x_2d: np.ndarray,
    w_arr: np.ndarray,
    in_names: tuple[str, ...],
    w_names: tuple[str, ...],
    max_bond_dimension: int | None,
) -> tuple[np.ndarray, float]:
    """True batched BLAS3 MPS forward pass when ``max_discarded_weight is None``."""
    from ..sim.batch import _observables

    b_sz = x_2d.shape[0]
    obs_norm = _observables(obs_tuple, (circuit,), allow_sparse=True)
    if b_sz == 0:
        return np.empty((0, len(obs_norm)), dtype=np.float64), 0.0
    circuit, obs_norm, max_bond_dimension, tile = _exact_batch_admission(
        circuit, obs_norm, in_names, w_names, max_bond_dimension, derivative=False
    )
    if tile < b_sz:
        result = np.empty((b_sz, len(obs_norm)), dtype=np.float64)
        discarded = 0.0
        for offset in range(0, b_sz, tile):
            stop = min(b_sz, offset + tile)
            values, loss = _batched_mps_forward_eval(
                circuit,
                obs_norm,
                x_2d[offset:stop],
                w_arr,
                in_names,
                w_names,
                max_bond_dimension,
            )
            result[offset:stop] = values
            discarded = max(discarded, loss)
        return result, discarded

    n_q = circuit.num_qubits
    order = list(range(n_q))
    compiled = _compile_batched_tape(
        circuit, x_2d, w_arr, in_names, w_names, active_params=None, wire_order=order
    )

    sites: list[np.ndarray] = []
    for _ in range(n_q):
        s = np.zeros((b_sz, 1, 2, 1), dtype=np.complex128)
        s[:, 0, 0, 0] = 1.0
        sites.append(s)

    total_discarded = np.zeros(b_sz, dtype=np.float64)
    for _, wires, mat, diag, _ in compiled:
        if len(wires) == 1:
            q = wires[0]
            if diag is not None:
                sites[q] = _b_apply_1q_diag(sites[q], diag, in_place=True)
            else:
                sites[q] = _b_apply_1q(sites[q], mat, in_place=True)
        else:
            disc, _, _ = _b_apply_gate(
                sites, wires, mat, max_bond_dimension, diag=diag, normalize=True
            )
            total_discarded += disc

    out = _b_read_observables(sites, sites, obs_norm, wire_order=order)
    if not np.all(np.isfinite(out)):
        raise ValidationError("MPS observable exceeds finite precision.")
    return out, float(np.max(total_discarded))


def _b_tile_gate_param(arr: np.ndarray | None, k_costates: int) -> np.ndarray | None:
    if arr is None:
        return None
    # Batched (B, ...) -> repeat along K axis to (K * B, ...)
    b_sz = arr.shape[0]
    return np.broadcast_to(arr[None], (k_costates,) + arr.shape).reshape(
        (k_costates * b_sz,) + arr.shape[1:]
    )


def _b_run_forward_with_tape(
    compiled: list,
    n_sites: int,
    b_sz: int,
    max_bond_dimension: int | None,
) -> tuple[list[np.ndarray], int, bool, int]:
    """Run batched forward pass tracking canonical center and earliest differentiated gate."""
    psi_sites: list[np.ndarray] = []
    for _ in range(n_sites):
        s = np.zeros((b_sz, 1, 2, 1), dtype=np.complex128)
        s[:, 0, 0, 0] = 1.0
        psi_sites.append(s)

    center = 0
    canonical = True
    earliest_deriv_idx = len(compiled)
    for idx_g, (_, wires, mat, diag, derivs) in enumerate(compiled):
        if derivs and idx_g < earliest_deriv_idx:
            earliest_deriv_idx = idx_g
        if len(wires) == 1:
            q = wires[0]
            if diag is not None:
                psi_sites[q] = _b_apply_1q_diag(psi_sites[q], diag, in_place=True)
            else:
                psi_sites[q] = _b_apply_1q(psi_sites[q], mat, in_place=True)
        else:
            a, b = min(wires), max(wires)
            will_trunc = _b_rank_bound(psi_sites, wires) > max_bond_dimension
            if will_trunc:
                if canonical:
                    _b_move_center(psi_sites, center, a)
                else:
                    _b_move_center(psi_sites, 0, a)
                    _b_move_center(psi_sites, n_sites - 1, a)
                    canonical = True
                center = b
            elif a == center:
                center = b
            else:
                canonical = False
            _b_apply_gate(psi_sites, wires, mat, max_bond_dimension, diag=diag, normalize=True)
    return psi_sites, center, canonical, earliest_deriv_idx


def _b_reverse_adjoint_multi(
    psi_sites: list[np.ndarray],
    lam_sites: list[np.ndarray],
    k_costates: int,
    compiled: list,
    earliest_deriv_idx: int,
    center: int,
    canonical: bool,
    max_bond_dimension: int | None,
    max_bond_costate: int,
    on_overlap: Callable[[int, np.ndarray, float | np.ndarray], None],
) -> None:
    """Shared reverse-mode adjoint sweep for ``k_costates`` batched costates simultaneously.

    ``psi_sites[q]`` has shape ``(B, kl, 2, kr)`` and ``lam_sites[q]`` has shape
    ``(K * B, bl, 2, br)``, avoiding ``O(K^3)`` bond-dimension inflation across costates.
    """
    n_sites = len(psi_sites)
    b_sz = psi_sites[0].shape[0]
    unit_env = np.ones((k_costates, b_sz, 1, 1), dtype=np.complex128)
    left_envs: list[np.ndarray | None] = [None] * (n_sites + 1)
    right_envs: list[np.ndarray | None] = [None] * (n_sites + 1)
    left_envs[0] = unit_env
    right_envs[n_sites] = unit_env
    valid_left = 0
    valid_right = n_sites

    for idx_g in range(len(compiled) - 1, earliest_deriv_idx - 1, -1):
        gate, wires, mat, diag, derivs = compiled[idx_g]
        a = min(wires)
        b_stop = max(wires) + 1
        if gate is not None and derivs:
            while valid_left < a:
                bs = lam_sites[valid_left]
                ks = psi_sites[valid_left]
                bl, br = bs.shape[1], bs.shape[3]
                kl, kr = ks.shape[1], ks.shape[3]
                bs_k = np.conj(bs).reshape(k_costates, b_sz, bl, 2 * br)
                ks_1 = ks.reshape(1, b_sz, kl * 2, kr)
                tmp_l = np.matmul(left_envs[valid_left].transpose(0, 1, 3, 2), bs_k).reshape(
                    k_costates, b_sz, kl * 2, br
                )
                left_envs[valid_left + 1] = np.matmul(tmp_l.transpose(0, 1, 3, 2), ks_1)
                valid_left += 1
            while valid_right > b_stop:
                k = valid_right - 1
                bs = lam_sites[k]
                ks = psi_sites[k]
                bl, br = bs.shape[1], bs.shape[3]
                kl, kr = ks.shape[1], ks.shape[3]
                bs_k = np.conj(bs).reshape(k_costates, b_sz, bl * 2, br)
                ks_1 = ks.reshape(1, b_sz, kl, 2 * kr).transpose(0, 1, 3, 2)
                tmp_r = np.matmul(bs_k, right_envs[valid_right]).reshape(
                    k_costates, b_sz, bl, 2 * kr
                )
                right_envs[k] = np.matmul(tmp_r, ks_1)
                valid_right = k

            l_env = left_envs[a]
            r_env = right_envs[b_stop]
            if len(wires) == 1:
                bs = lam_sites[a]
                bl, br = bs.shape[1], bs.shape[3]
                kl, kr = psi_sites[a].shape[1], psi_sites[a].shape[3]
                bs_k = np.conj(bs).reshape(k_costates, b_sz, bl, 2 * br)
                t1 = np.matmul(l_env.transpose(0, 1, 3, 2), bs_k).reshape(
                    k_costates, b_sz, kl * 2, br
                )
                t1_t = t1.transpose(0, 1, 3, 2)
                for p_idx, op_m, op_d, d_expr in derivs:
                    if op_d is not None:
                        k_eff = _b_apply_1q_diag(psi_sites[a], op_d, in_place=False)
                    else:
                        k_eff = _b_apply_1q(psi_sites[a], op_m, in_place=False)
                    t2 = np.matmul(t1_t, k_eff.reshape(1, b_sz, kl * 2, kr))
                    ov = np.sum(t2 * r_env, axis=(2, 3)).real
                    on_overlap(p_idx, ov, d_expr)
            elif len(wires) == 2:
                ka, kb = psi_sites[a], psi_sites[a + 1]
                ba, bb = lam_sites[a], lam_sites[a + 1]
                al, am, ar = ba.shape[1], ba.shape[3], bb.shape[3]
                cl, cr = ka.shape[1], kb.shape[3]
                bra_blk = np.matmul(
                    np.conj(ba).reshape(k_costates * b_sz, al * 2, am),
                    np.conj(bb).reshape(k_costates * b_sz, am, 2 * ar),
                ).reshape(k_costates, b_sz, al, 4 * ar)
                t1 = np.matmul(l_env.transpose(0, 1, 3, 2), bra_blk).reshape(
                    k_costates, b_sz, cl * 4, ar
                )
                t1_t = t1.transpose(0, 1, 3, 2)
                for p_idx, op_m, op_d, d_expr in derivs:
                    m_use = op_m
                    d_use = op_d
                    if wires[0] != a:
                        if d_use is not None:
                            d_use = d_use[..., [0, 2, 1, 3]]
                        elif m_use is not None:
                            if m_use.ndim == 2:
                                m_use = (
                                    m_use.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                                )
                            else:
                                m_use = (
                                    m_use.reshape(-1, 2, 2, 2, 2)
                                    .transpose(0, 2, 1, 4, 3)
                                    .reshape(-1, 4, 4)
                                )
                    ket_op = _b_contract_2q(ka, kb, m_use, diag=d_use).reshape(1, b_sz, cl * 4, cr)
                    t2 = np.matmul(t1_t, ket_op)
                    ov = np.sum(t2 * r_env, axis=(2, 3)).real
                    on_overlap(p_idx, ov, d_expr)

            else:
                from ..sim._mps import _ordered_multisite_matrix

                dim = 1 << len(wires)
                ket = _b_interval_tensor(psi_sites, a, b_stop)
                bra = _b_interval_tensor(lam_sites, a, b_stop)
                cl, cr, al, ar = ket.shape[1], ket.shape[-1], bra.shape[1], bra.shape[-1]
                bra_blk = bra.conj().reshape(k_costates, b_sz, al, dim * ar)
                t1 = (
                    np.matmul(l_env.transpose(0, 1, 3, 2), bra_blk)
                    .reshape(k_costates, b_sz, cl * dim, ar)
                    .transpose(0, 1, 3, 2)
                )
                for p_idx, op_m, op_d, d_expr in derivs:
                    if op_d is not None:
                        op_m = np.eye(dim) * op_d[..., None, :]
                    derivative_matrix = _ordered_multisite_matrix(op_m, wires)
                    ket_op = (
                        (
                            derivative_matrix[:, None]
                            if derivative_matrix.ndim == 3
                            else derivative_matrix
                        )
                        @ ket
                    ).reshape(1, b_sz, cl * dim, cr)
                    ov = np.sum(np.matmul(t1, ket_op) * r_env, axis=(2, 3)).real
                    on_overlap(p_idx, ov, d_expr)

        if idx_g == earliest_deriv_idx:
            break

        # Uncompute |psi> and |lambda> by U^dagger
        if len(wires) == 1:
            q = wires[0]
            if diag is not None:
                diag_dag = np.conj(diag)
                psi_sites[q] = _b_apply_1q_diag(psi_sites[q], diag_dag, in_place=True)
                lam_diag = (
                    diag_dag if diag_dag.ndim == 1 else _b_tile_gate_param(diag_dag, k_costates)
                )
                lam_sites[q] = _b_apply_1q_diag(lam_sites[q], lam_diag, in_place=True)
            else:
                mat_dag = np.conj(mat.T) if mat.ndim == 2 else np.conj(mat.transpose(0, 2, 1))
                psi_sites[q] = _b_apply_1q(psi_sites[q], mat_dag, in_place=True)
                lam_mat = mat_dag if mat_dag.ndim == 2 else _b_tile_gate_param(mat_dag, k_costates)
                lam_sites[q] = _b_apply_1q(lam_sites[q], lam_mat, in_place=True)
            if valid_left > q:
                valid_left = q
            if valid_right < q + 1:
                valid_right = q + 1
        else:
            b = b_stop - 1
            will_trunc = _b_rank_bound(psi_sites, wires) > max_bond_dimension
            if will_trunc:
                if canonical:
                    lo_mod = min(center, a)
                    hi_mod = max(center + 1, b_stop)
                    _b_move_center(psi_sites, center, a)
                else:
                    lo_mod = 0
                    hi_mod = n_sites
                    _b_move_center(psi_sites, 0, a)
                    _b_move_center(psi_sites, n_sites - 1, a)
                    canonical = True
                center = b
                if valid_left > lo_mod:
                    valid_left = lo_mod
                if valid_right < hi_mod:
                    valid_right = hi_mod
            else:
                if a == center:
                    center = b
                else:
                    canonical = False
                if valid_left > a:
                    valid_left = a
                if valid_right < b_stop:
                    valid_right = b_stop

            if diag is not None:
                diag_dag = np.conj(diag)
                mat_dag = None
                lam_diag = (
                    diag_dag if diag_dag.ndim == 1 else _b_tile_gate_param(diag_dag, k_costates)
                )
                lam_mat = None
            else:
                diag_dag = None
                mat_dag = np.conj(mat.T) if mat.ndim == 2 else np.conj(mat.transpose(0, 2, 1))
                lam_diag = None
                lam_mat = mat_dag if mat_dag.ndim == 2 else _b_tile_gate_param(mat_dag, k_costates)
            _b_apply_gate(
                psi_sites, wires, mat_dag, max_bond_dimension, diag=diag_dag, normalize=True
            )

            lam_will_trunc = _b_rank_bound(lam_sites, wires) > max_bond_costate
            if lam_will_trunc:
                _b_move_center(lam_sites, 0, a)
                _b_move_center(lam_sites, n_sites - 1, a)
                valid_left = 0
                valid_right = n_sites
            _b_apply_gate(
                lam_sites, wires, lam_mat, max_bond_costate, diag=lam_diag, normalize=False
            )


def _b_collect_costate_terms(
    psi_sites: list[np.ndarray],
    obs_tuple: tuple[PauliString | Hamiltonian, ...],
    cot_2d: np.ndarray,
    *,
    wire_order=None,
):
    """Collect grouped single-bond-dimension costate term MPSs without adding/inflating bonds."""
    positions = None if wire_order is None else {wire: site for site, wire in enumerate(wire_order)}
    terms_by_out = tuple(map(_pauli_terms, obs_tuple))
    word_weights: dict[tuple, np.ndarray] = {}
    for m, row in enumerate(terms_by_out):
        c_m = cot_2d[:, m]
        if not np.any(c_m != 0.0):
            continue
        for t in row:
            tc = float(t.coefficient)
            if tc == 0.0:
                continue
            w = _physical_word(t, positions)
            if w in word_weights:
                word_weights[w] = word_weights[w] + tc * c_m
            else:
                word_weights[w] = tc * c_m

    single_site_ops: dict[int, np.ndarray] = {}
    multi_site_terms: list[tuple[tuple, np.ndarray]] = []
    for word, w_vec in word_weights.items():
        if not np.any(w_vec != 0.0):
            continue
        if len(word) <= 1:
            q, ch = word[0] if word else (0, "I")
            op = w_vec[:, None, None] * _PAULI_2X2[ch][None, :, :]
            if q in single_site_ops:
                single_site_ops[q] = single_site_ops[q] + op
            else:
                single_site_ops[q] = op
        else:
            multi_site_terms.append((word, w_vec))

    for q, op_b in single_site_ops.items():
        sites_copy = list(psi_sites)
        sites_copy[q] = _b_apply_1q(sites_copy[q], op_b, in_place=False)
        yield sites_copy

    for word, w_vec in multi_site_terms:
        sites_copy = list(psi_sites)
        for q, ch in word:
            sites_copy[q] = _b_apply_pauli_1q(sites_copy[q], ch)
        first = word[0][0]
        sites_copy[first] = sites_copy[first] * w_vec[:, None, None, None]
        yield sites_copy


def _b_reverse_workspace(psi, compiled, cap):
    """Upper bound on per-batch resident sites, overlap environments and local splits."""
    batch = psi[0].shape[0]
    ranks = [psi[0].shape[1], *(site.shape[-1] for site in psi)]
    largest_ranks = ranks.copy()
    payload = 32 * sum(a * b for a, b in zip(ranks[:-1], ranks[1:], strict=True))
    peak = payload
    for _, wires, _, _, _ in reversed(compiled):
        if len(wires) < 2:
            continue
        a, b = min(wires), max(wires) + 1
        dim = 1 << len(wires)
        left, right = ranks[a], ranks[b]
        largest = max(left * (1 << j) * ranks[a + j] for j in range(1, len(wires) + 1))
        old_payload = 32 * sum(ranks[i] * ranks[i + 1] for i in range(a, b))
        partial = 0
        peak = max(peak, payload + 512 * largest + 64 * dim**2)
        for cut in range(a + 1, b):
            rows = 2 * ranks[cut - 1]
            cols = (1 << (b - cut)) * right
            rank = min(rows, cols) if cap is None else min(rows, cols, cap)
            peak = max(peak, payload + partial + 512 * rows * cols + 64 * dim**2)
            partial += 32 * ranks[cut - 1] * rank
            ranks[cut] = rank
            largest_ranks[cut] = max(largest_ranks[cut], rank)
        new_payload = 32 * sum(ranks[i] * ranks[i + 1] for i in range(a, b))
        peak = max(peak, payload + new_payload)
        payload += new_payload - old_payload
    environments = 64 * sum(rank**2 for rank in largest_ranks)
    return batch * (peak + environments + 256 * len(psi)), max(largest_ranks)


def _b_costate_resources(psi, compiled, forward_cap):
    """Choose a rank capacity and independent-costate tile from available workspace."""
    budget = resolve_memory_budget_bytes()
    matrices = {}
    for _, _, matrix, diag, derivs in compiled:
        for value in (matrix, diag, *(v for d in derivs for v in d[1:])):
            if isinstance(value, np.ndarray):
                matrices[id(value)] = value.nbytes
    psi_bytes, _ = _b_reverse_workspace(psi, compiled, forward_cap)
    available = budget - sum(matrices.values()) - 2 * psi_bytes
    if available <= 0:
        raise ResourceError("Batched MPS reverse workspace exceeds available memory.")
    required, peak = _b_reverse_workspace(psi, compiled, None)
    if required > available:
        raise ResourceError("Exact batched MPS costate tensors exceed available memory.")
    return peak, max(1, available // required)


def _b_tiles(iterator, size):
    while chunk := list(islice(iterator, size)):
        yield chunk


def _batched_mps_vjp_eval(
    circuit: Circuit,
    obs_tuple: tuple[PauliString | Hamiltonian, ...],
    x_2d: np.ndarray,
    w_arr: np.ndarray,
    go_2d: np.ndarray,
    in_names: tuple[str, ...],
    w_names: tuple[str, ...],
    max_bond_dimension: int | None,
    need_x: bool,
    need_w: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """True batched reverse-mode MPS adjoint VJP when ``max_discarded_weight is None``."""
    from ..sim.batch import _observables

    b_sz = x_2d.shape[0]
    gx_2d = np.zeros_like(x_2d)
    gw = np.zeros_like(w_arr)
    if b_sz == 0 or not (need_x or need_w) or not np.any(go_2d):
        return gx_2d, gw

    obs_norm = _observables(obs_tuple, (circuit,), allow_sparse=True)
    active_params: list[str] = []
    if need_x:
        active_params.extend(in_names)
    if need_w:
        active_params.extend(w_names)
    if not active_params:
        return gx_2d, gw
    n_in_act = len(in_names) if need_x else 0

    circuit, obs_norm, max_bond_dimension, tile = _exact_batch_admission(
        circuit, obs_norm, in_names, w_names, max_bond_dimension, derivative=True
    )
    if tile < b_sz:
        for offset in range(0, b_sz, tile):
            stop = min(b_sz, offset + tile)
            g_x, g_w = _batched_mps_vjp_eval(
                circuit,
                obs_norm,
                x_2d[offset:stop],
                w_arr,
                go_2d[offset:stop],
                in_names,
                w_names,
                max_bond_dimension,
                need_x,
                need_w,
            )
            gx_2d[offset:stop] = g_x
            gw += g_w
        return gx_2d, gw

    order = list(range(circuit.num_qubits))
    compiled = _compile_batched_tape(
        circuit,
        x_2d,
        w_arr,
        in_names,
        w_names,
        active_params=tuple(active_params),
        wire_order=order,
    )
    n_sites = circuit.num_qubits
    psi_sites, center, canonical, earliest_deriv_idx = _b_run_forward_with_tape(
        compiled, n_sites, b_sz, max_bond_dimension
    )
    if earliest_deriv_idx == len(compiled):
        return gx_2d, gw

    try:
        max_bond_costate, capacity = _b_costate_resources(psi_sites, compiled, max_bond_dimension)
    except ResourceError:
        # A smaller input tile may fit the exact auxiliary ranks. Release
        # the current tape before retrying; never lower the auxiliary rank.
        if b_sz <= 1:
            raise
        capacity = 0
    if not capacity:
        # Retry after leaving the exception handler, so its traceback no
        # longer keeps the previous tensor/tape allocation alive.
        del psi_sites, compiled
        for offset in range(0, b_sz, (b_sz + 1) // 2):
            stop = min(b_sz, offset + (b_sz + 1) // 2)
            g_x, g_w = _batched_mps_vjp_eval(
                circuit,
                obs_norm,
                x_2d[offset:stop],
                w_arr,
                go_2d[offset:stop],
                in_names,
                w_names,
                max_bond_dimension,
                need_x,
                need_w,
            )
            gx_2d[offset:stop] = g_x
            gw += g_w
        return gx_2d, gw
    terms = _b_collect_costate_terms(psi_sites, obs_norm, go_2d, wire_order=order)
    for chunk in _b_tiles(terms, capacity):
        k_costates = len(chunk)
        lam_sites = [np.concatenate([t[q] for t in chunk], axis=0) for q in range(n_sites)]
        psi_run = [site.copy() for site in psi_sites]

        def _accum_vjp(p_idx: int, ov: np.ndarray, d_expr: float | np.ndarray) -> None:
            contrib = 2.0 * np.sum(ov, axis=0) * d_expr
            if need_x and p_idx < n_in_act:
                gx_2d[:, p_idx] += contrib
            else:
                gw[p_idx - n_in_act] += float(np.sum(contrib))

        _b_reverse_adjoint_multi(
            psi_run,
            lam_sites,
            k_costates,
            compiled,
            earliest_deriv_idx,
            center,
            canonical,
            max_bond_dimension,
            max_bond_costate,
            _accum_vjp,
        )
    return gx_2d, gw


def _batched_mps_jvp_eval(
    circuit: Circuit,
    obs_tuple: tuple[PauliString | Hamiltonian, ...],
    x_2d: np.ndarray,
    w_arr: np.ndarray,
    dx_2d: np.ndarray,
    dw_arr: np.ndarray,
    in_names: tuple[str, ...],
    w_names: tuple[str, ...],
    max_bond_dimension: int | None,
) -> np.ndarray:
    """Single-forward-pass multi-costate batched MPS JVP (exact when no truncation occurs)."""
    from ..sim.batch import _observables

    b_sz = x_2d.shape[0]
    obs_norm = _observables(obs_tuple, (circuit,), allow_sparse=True)
    n_obs = len(obs_norm)
    out = np.zeros((b_sz, n_obs), dtype=np.float64)
    if b_sz == 0:
        return out
    all_params = in_names + w_names
    if not all_params:
        return out
    if not np.any(dx_2d) and not np.any(dw_arr):
        return out

    circuit, obs_norm, max_bond_dimension, tile = _exact_batch_admission(
        circuit, obs_norm, in_names, w_names, max_bond_dimension, derivative=True
    )
    if tile < b_sz:
        for offset in range(0, b_sz, tile):
            stop = min(b_sz, offset + tile)
            out[offset:stop] = _batched_mps_jvp_eval(
                circuit,
                obs_norm,
                x_2d[offset:stop],
                w_arr,
                dx_2d[offset:stop],
                dw_arr,
                in_names,
                w_names,
                max_bond_dimension,
            )
        return out

    n_in = len(in_names)
    order = list(range(circuit.num_qubits))
    compiled = _compile_batched_tape(
        circuit, x_2d, w_arr, in_names, w_names, active_params=all_params, wire_order=order
    )
    n_sites = circuit.num_qubits
    psi_sites, center, canonical, earliest_deriv_idx = _b_run_forward_with_tape(
        compiled, n_sites, b_sz, max_bond_dimension
    )
    if earliest_deriv_idx == len(compiled):
        return out

    try:
        max_bond_costate, capacity = _b_costate_resources(psi_sites, compiled, max_bond_dimension)
    except ResourceError:
        if b_sz <= 1:
            raise
        capacity = 0
    if not capacity:
        # Retry after leaving the exception handler, so its traceback no
        # longer keeps the previous tensor/tape allocation alive.
        del psi_sites, compiled
        for offset in range(0, b_sz, (b_sz + 1) // 2):
            stop = min(b_sz, offset + (b_sz + 1) // 2)
            out[offset:stop] = _batched_mps_jvp_eval(
                circuit,
                obs_norm,
                x_2d[offset:stop],
                w_arr,
                dx_2d[offset:stop],
                dw_arr,
                in_names,
                w_names,
                max_bond_dimension,
            )
        return out

    def slices():
        ones_b = np.ones((b_sz, 1), dtype=np.float64)
        for m, observable in enumerate(obs_norm):
            for term in _b_collect_costate_terms(
                psi_sites, (observable,), ones_b, wire_order=order
            ):
                yield m, term

    for chunk in _b_tiles(slices(), capacity):
        obs_map, states = zip(*chunk, strict=True)
        k_chunk = len(chunk)
        lam_sites = [np.concatenate([term[q] for term in states], axis=0) for q in range(n_sites)]
        psi_run = [site.copy() for site in psi_sites]

        def _accum_jvp(
            p_idx: int,
            ov: np.ndarray,
            d_expr: float | np.ndarray,
            _obs_map: list[int] = obs_map,
            _k: int = k_chunk,
        ) -> None:
            if p_idx < n_in:
                v_b = dx_2d[:, p_idx] * d_expr
            else:
                v_b = dw_arr[p_idx - n_in] * d_expr
            scale = 2.0 * v_b
            for loc_k in range(_k):
                out[:, _obs_map[loc_k]] += ov[loc_k] * scale

        _b_reverse_adjoint_multi(
            psi_run,
            lam_sites,
            k_chunk,
            compiled,
            earliest_deriv_idx,
            center,
            canonical,
            max_bond_dimension,
            max_bond_costate,
            _accum_jvp,
        )
    return out


def _mps_eval_single(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    binding: dict[str, float],
    backend: MPSBackend,
) -> tuple[np.ndarray, float]:
    bound = circuit.bind(binding)
    readout = backend.readout(bound, observables)
    vals = np.asarray(readout.values, dtype=np.float64).reshape(-1)
    raw_disc = getattr(readout, "discarded_weight", None)
    if raw_disc is None:
        raw_disc = getattr(readout, "trace_distance_bound", 0.0)
    disc = float(raw_disc)
    return vals, disc


def _mps_param_shift_vjp_single(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    binding: dict[str, float],
    cotangent: np.ndarray,
    param_names: tuple[str, ...],
    backend: MPSBackend,
) -> np.ndarray:
    """Exact O(1) reverse-mode MPS adjoint VJP (handles shared & nonlinear params exactly)."""
    _, grads, _, _ = mps_adjoint_vjp(
        circuit,
        observables,
        binding,
        cotangent,
        param_names,
        max_bond_dimension=backend.max_bond_dimension,
        max_discarded_weight=backend.max_discarded_weight,
    )
    return grads


def _mps_jvp_single(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    binding: dict[str, float],
    param_names: tuple[str, ...],
    tangent: np.ndarray,
    backend: MPSBackend,
) -> np.ndarray:
    """Exact forward-mode directional derivative J @ tangent for one MPS evaluation."""
    n_obs = len(observables)
    out = np.zeros(n_obs, dtype=np.float64)
    if len(param_names) == 0 or not np.any(tangent):
        return out
    for k in range(n_obs):
        cot = np.zeros(n_obs, dtype=np.float64)
        cot[k] = 1.0
        g_k = _mps_param_shift_vjp_single(circuit, observables, binding, cot, param_names, backend)
        out[k] = float(np.dot(g_k, tangent))
    return out


def _mps_batch_vjp_np(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    x_np: np.ndarray,
    w_np: np.ndarray,
    go_np: np.ndarray,
    input_parameters: tuple[str, ...],
    weight_parameters: tuple[str, ...],
    max_bond_dimension: int | None,
    max_discarded_weight: float | None,
    need_x: bool = True,
    need_w: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched MPS adjoint VJP supporting 1D or 2D inputs."""
    x_arr = np.asarray(x_np, dtype=np.float64)
    w_arr = np.asarray(w_np, dtype=np.float64).reshape(-1)
    go_arr = np.asarray(go_np, dtype=np.float64)
    squeeze = x_arr.ndim == 1
    x_2d = x_arr[None, :] if squeeze else x_arr
    go_2d = go_arr[None, :] if squeeze else go_arr
    if max_discarded_weight is None:
        gx_2d, gw = _batched_mps_vjp_eval(
            circuit,
            observables,
            x_2d,
            w_arr,
            go_2d,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            need_x,
            need_w,
        )
        return (gx_2d[0] if squeeze else gx_2d), gw
    backend = MPSBackend(
        max_bond_dimension=max_bond_dimension,
        max_discarded_weight=max_discarded_weight,
    )
    active_params: list[str] = []
    if need_x:
        active_params.extend(input_parameters)
    if need_w:
        active_params.extend(weight_parameters)
    gx_2d = np.zeros_like(x_2d)
    gw = np.zeros_like(w_arr)
    if active_params:
        active_tuple = tuple(active_params)
        n_in = len(input_parameters) if need_x else 0
        w_bind = {name: float(val) for name, val in zip(weight_parameters, w_arr, strict=False)}
        for b in range(x_2d.shape[0]):
            binding = dict(w_bind)
            for name, val in zip(input_parameters, x_2d[b], strict=False):
                binding[name] = float(val)
            g_all = _mps_param_shift_vjp_single(
                circuit, observables, binding, go_2d[b], active_tuple, backend
            )
            if need_x:
                gx_2d[b] = g_all[:n_in]
            if need_w:
                gw += g_all[n_in:]
    return (gx_2d[0] if squeeze else gx_2d), gw


def _mps_batch_jvp_np(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    x_np: np.ndarray,
    w_np: np.ndarray,
    dx_np: np.ndarray | None,
    dw_np: np.ndarray | None,
    input_parameters: tuple[str, ...],
    weight_parameters: tuple[str, ...],
    max_bond_dimension: int | None,
    max_discarded_weight: float | None,
) -> np.ndarray:
    """Batched MPS forward-mode JVP supporting 1D or 2D inputs."""
    x_arr = np.asarray(x_np, dtype=np.float64)
    w_arr = np.asarray(w_np, dtype=np.float64).reshape(-1)
    squeeze = x_arr.ndim == 1
    x_2d = x_arr[None, :] if squeeze else x_arr
    dx_2d = (
        np.zeros_like(x_2d)
        if dx_np is None
        else (
            np.asarray(dx_np, dtype=np.float64)[None, :]
            if squeeze
            else np.asarray(dx_np, dtype=np.float64)
        )
    )
    dw_arr = (
        np.zeros_like(w_arr) if dw_np is None else np.asarray(dw_np, dtype=np.float64).reshape(-1)
    )
    if max_discarded_weight is None:
        res = _batched_mps_jvp_eval(
            circuit,
            observables,
            x_2d,
            w_arr,
            dx_2d,
            dw_arr,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
        )
        return res[0] if squeeze else res
    backend = MPSBackend(
        max_bond_dimension=max_bond_dimension,
        max_discarded_weight=max_discarded_weight,
    )
    all_params = input_parameters + weight_parameters
    out = np.zeros((x_2d.shape[0], len(observables)), dtype=np.float64)
    w_bind = {name: float(val) for name, val in zip(weight_parameters, w_arr, strict=False)}
    for b in range(x_2d.shape[0]):
        binding = dict(w_bind)
        for name, val in zip(input_parameters, x_2d[b], strict=False):
            binding[name] = float(val)
        tangent = np.concatenate([dx_2d[b], dw_arr])
        out[b] = _mps_jvp_single(circuit, observables, binding, all_params, tangent, backend)
    return out[0] if squeeze else out


def mps_layer_forward(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    inputs: np.ndarray,
    weights: np.ndarray,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    *,
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = None,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy batched forward pass through an MPS-backed quantum layer."""
    x_arr = np.asarray(inputs, dtype=np.float64)
    lead_shape: tuple[int, ...] | None = None
    if x_arr.ndim == 1:
        x_2d = x_arr[None, :]
        squeeze = True
    elif x_arr.ndim == 2:
        x_2d = x_arr
        squeeze = False
    elif x_arr.ndim >= 3:
        lead_shape = x_arr.shape[:-1]
        x_2d = x_arr.reshape(-1, x_arr.shape[-1])
        squeeze = False
    else:
        raise ValidationError(f"inputs must have ndim >= 1, got shape {x_arr.shape}.")
    in_names = tuple(str(p) for p in input_parameters)
    w_names = tuple(str(p) for p in weight_parameters)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if x_2d.shape[1] != len(in_names):
        raise ValidationError(
            f"Expected inputs with {len(in_names)} features, got {x_2d.shape[1]}."
        )
    if w_arr.shape[0] != len(w_names):
        raise ValidationError(f"Expected {len(w_names)} weights, got {w_arr.shape[0]}.")
    obs_tuple = tuple(observables)
    chi = _optional_bond(max_bond_dimension)
    if max_discarded_weight is None:
        out, max_disc = _batched_mps_forward_eval(
            circuit, obs_tuple, x_2d, w_arr, in_names, w_names, chi
        )
        if lead_shape is not None:
            return out.reshape(lead_shape + (out.shape[-1],)), max_disc
        return (out[0] if squeeze else out), max_disc
    backend = MPSBackend(
        max_bond_dimension=chi,
        max_discarded_weight=max_discarded_weight,
    )
    out = np.empty((x_2d.shape[0], len(obs_tuple)), dtype=np.float64)
    max_disc = 0.0
    w_bind = {name: float(val) for name, val in zip(w_names, w_arr, strict=False)}
    for b in range(x_2d.shape[0]):
        binding = dict(w_bind)
        for name, val in zip(in_names, x_2d[b], strict=False):
            binding[name] = float(val)
        vals, disc = _mps_eval_single(circuit, obs_tuple, binding, backend)
        out[b] = vals
        if disc > max_disc:
            max_disc = disc
    if lead_shape is not None:
        return out.reshape(lead_shape + (out.shape[-1],)), max_disc
    return (out[0] if squeeze else out), max_disc


@lru_cache(maxsize=1)
def _empty_vmap_tensor(torch, shape, dtype, device, *refs):
    out = torch.zeros(shape, dtype=dtype, device=device)
    for ref in refs:
        if ref is not None and isinstance(ref, torch.Tensor) and ref.requires_grad:
            out = out + ref.sum().to(dtype=dtype, device=device) * 0.0
    return out


@lru_cache(maxsize=1)
def _get_torch_mps_layer_fn():
    import torch

    def _torch_out_dtype(x: torch.Tensor, weights: torch.Tensor) -> torch.dtype:
        out_dtype = torch.promote_types(x.dtype, weights.dtype)
        if not out_dtype.is_floating_point:
            out_dtype = torch.get_default_dtype()
        device_type = x.device.type
        if device_type not in ("cpu", "cuda") or out_dtype == torch.float64:
            return out_dtype
        try:
            autocast_on = bool(torch.is_autocast_enabled(device_type))
        except TypeError:
            autocast_on = bool(
                torch.is_autocast_cpu_enabled()
                if device_type == "cpu"
                else torch.is_autocast_enabled()
            )
        if autocast_on:
            try:
                out_dtype = torch.get_autocast_dtype(device_type)
            except AttributeError:
                out_dtype = (
                    torch.get_autocast_cpu_dtype()
                    if device_type == "cpu"
                    else torch.get_autocast_gpu_dtype()
                )
        return out_dtype

    class _MPSHVPFunction(torch.autograd.Function):
        """Composable vmap-compatible directional derivative of MPS VJP (second-order HVP)."""

        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            grad_output: torch.Tensor,
            vx: torch.Tensor | None,
            vw: torch.Tensor | None,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int | None,
            max_discarded_weight: float | None,
            need_x: bool,
            need_w: bool,
        ):
            if any(
                t is not None and _torch_capturing(t) for t in (x, weights, grad_output, vx, vw)
            ):
                raise ResourceError(
                    "MPSQuantumLayer does not support execution during CUDA Graph capture."
                )
            out_dtype = _torch_out_dtype(x, weights)
            x_dt = x.dtype if x.is_floating_point() else out_dtype
            w_dt = weights.dtype if weights.is_floating_point() else out_dtype
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            go_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy()
            vx_np = (
                np.zeros_like(x_np)
                if vx is None
                else vx.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            vw_np = (
                np.zeros_like(w_np)
                if vw is None
                else vw.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            norm = float(np.sqrt(np.sum(vx_np * vx_np) + np.sum(vw_np * vw_np)))
            if norm == 0.0 or not (need_x or need_w):
                return (
                    torch.zeros(x.shape, dtype=x_dt, device=x.device),
                    torch.zeros(weights.shape, dtype=w_dt, device=weights.device),
                )
            step = float(_MPS_HVP_EPS.get()) / max(norm, 1.0)
            gxp, gwp = _mps_batch_vjp_np(
                circuit,
                observables,
                x_np + step * vx_np,
                w_np + step * vw_np,
                go_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x=need_x,
                need_w=need_w,
            )
            gxm, gwm = _mps_batch_vjp_np(
                circuit,
                observables,
                x_np - step * vx_np,
                w_np - step * vw_np,
                go_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x=need_x,
                need_w=need_w,
            )
            hx_t = (
                torch.as_tensor((gxp - gxm) / (2.0 * step), dtype=x_dt, device=x.device)
                if need_x
                else torch.zeros(x.shape, dtype=x_dt, device=x.device)
            )
            hw_t = (
                torch.as_tensor((gwp - gwm) / (2.0 * step), dtype=w_dt, device=weights.device)
                if need_w
                else torch.zeros(weights.shape, dtype=w_dt, device=weights.device)
            )
            return hx_t, hw_t

        @staticmethod
        def setup_context(ctx, inputs, output):
            pass

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            grad_output,
            vx,
            vw,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
            need_x,
            need_w,
        ):
            x_dim, w_dim, go_dim, vx_dim, vw_dim = in_dims[:5]
            if (
                x_dim is None
                and w_dim is None
                and go_dim is None
                and vx_dim is None
                and vw_dim is None
            ):
                hx, hw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    vx,
                    vw,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                return (hx, hw), (None, None)
            x_b = x.movedim(x_dim, 0) if (x_dim is not None and x is not None) else None
            w_b = weights.movedim(w_dim, 0) if (w_dim is not None and weights is not None) else None
            go_b = (
                grad_output.movedim(go_dim, 0)
                if (go_dim is not None and grad_output is not None)
                else None
            )
            vx_b = vx.movedim(vx_dim, 0) if (vx_dim is not None and vx is not None) else None
            vw_b = vw.movedim(vw_dim, 0) if (vw_dim is not None and vw is not None) else None
            ref = next(t for t in (x_b, w_b, go_b, vx_b, vw_b) if t is not None)
            batch_size = int(ref.shape[0])
            if batch_size == 0:
                out_dtype = _torch_out_dtype(x, weights)
                x_dt = x.dtype if x.is_floating_point() else out_dtype
                w_dt = weights.dtype if weights.is_floating_point() else out_dtype
                x_shape = (
                    tuple(d for idx, d in enumerate(x.shape) if idx != (x_dim % x.ndim))
                    if x_dim is not None
                    else tuple(x.shape)
                )
                w_shape = (
                    tuple(d for idx, d in enumerate(weights.shape) if idx != (w_dim % weights.ndim))
                    if w_dim is not None
                    else tuple(weights.shape)
                )
                return (
                    _empty_vmap_tensor(
                        torch, (0,) + x_shape, x_dt, x.device, x, weights, grad_output, vx, vw
                    ),
                    _empty_vmap_tensor(
                        torch,
                        (0,) + w_shape,
                        w_dt,
                        weights.device,
                        x,
                        weights,
                        grad_output,
                        vx,
                        vw,
                    ),
                ), (0, 0)
            hxs, hws = [], []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                goi = go_b[idx] if go_b is not None else grad_output
                vxi = vx_b[idx] if vx_b is not None else vx
                vwi = vw_b[idx] if vw_b is not None else vw
                hxi, hwi = _MPSHVPFunction.apply(
                    xi,
                    wi,
                    goi,
                    vxi,
                    vwi,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                hxs.append(hxi)
                hws.append(hwi)
            return (torch.stack(hxs, dim=0), torch.stack(hws, dim=0)), (0, 0)

    class _MPSVJPFunction(torch.autograd.Function):
        """
        Differentiable VJP node enabling native ``create_graph=True`` and ``torch.func``
        higher-order AD.
        """

        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            grad_output: torch.Tensor,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int | None,
            max_discarded_weight: float | None,
            need_x: bool,
            need_w: bool,
        ):
            if any(_torch_capturing(t) for t in (x, weights, grad_output)):
                raise ResourceError(
                    "MPSQuantumLayer does not support execution during CUDA Graph capture."
                )
            out_dtype = _torch_out_dtype(x, weights)
            x_dt = x.dtype if x.is_floating_point() else out_dtype
            w_dt = weights.dtype if weights.is_floating_point() else out_dtype
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            go_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy()
            gx_np, gw_np = _mps_batch_vjp_np(
                circuit,
                observables,
                x_np,
                w_np,
                go_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x=need_x,
                need_w=need_w,
            )
            gx_t = torch.as_tensor(gx_np, dtype=x_dt, device=x.device)
            gw_t = torch.as_tensor(gw_np, dtype=w_dt, device=weights.device)
            return gx_t, gw_t

        @staticmethod
        def setup_context(ctx, inputs, output):
            (
                x,
                weights,
                grad_output,
                circuit,
                observables,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x,
                need_w,
            ) = inputs
            ctx.save_for_backward(x, weights, grad_output)
            ctx.save_for_forward(x, weights, grad_output)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight
            ctx.need_x = need_x
            ctx.need_w = need_w

        @staticmethod
        def backward(ctx, d_gx: torch.Tensor, d_gw: torch.Tensor):
            x, weights, grad_output = ctx.saved_tensors
            vx = d_gx if ctx.need_x else None
            vw = d_gw if ctx.need_w else None

            # 1. Gradient w.r.t. grad_output is exact J_x @ d_gx + J_w @ d_gw
            d_go_t = None
            if ctx.needs_input_grad[2]:
                d_go_t = _MPSJVPFunction.apply(
                    x,
                    weights,
                    vx,
                    vw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                ).to(dtype=grad_output.dtype, device=grad_output.device)

            # 2. Second-order gradients w.r.t. (x, weights) via vmap-compatible HVP node
            need_hx = bool(ctx.needs_input_grad[0])
            need_hw = bool(ctx.needs_input_grad[1])
            hx_t = None
            hw_t = None
            if need_hx or need_hw:
                hx_raw, hw_raw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    vx,
                    vw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    need_hx,
                    need_hw,
                )
                if need_hx:
                    hx_t = hx_raw
                if need_hw:
                    hw_t = hw_raw

            return hx_t, hw_t, d_go_t, None, None, None, None, None, None, None, None

        @staticmethod
        def jvp(ctx, tx, tw, t_go, *rest):
            x, weights, grad_output = ctx.saved_for_forward
            out_dtype = _torch_out_dtype(x, weights)
            x_dt = x.dtype if x.is_floating_point() else out_dtype
            w_dt = weights.dtype if weights.is_floating_point() else out_dtype
            if tx is not None or tw is not None:
                d_gx, d_gw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    tx,
                    tw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    ctx.need_x,
                    ctx.need_w,
                )
            else:
                d_gx = torch.zeros(x.shape, dtype=x_dt, device=x.device)
                d_gw = torch.zeros(weights.shape, dtype=w_dt, device=weights.device)
            if t_go is not None:
                gxo, gwo = _MPSVJPFunction.apply(
                    x,
                    weights,
                    t_go,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    ctx.need_x,
                    ctx.need_w,
                )
                d_gx = d_gx + gxo
                d_gw = d_gw + gwo
            return d_gx, d_gw

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            grad_output,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
            need_x,
            need_w,
        ):
            x_dim, w_dim, go_dim = in_dims[0], in_dims[1], in_dims[2]
            if x_dim is None and w_dim is None and go_dim is None:
                gx, gw = _MPSVJPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                return (gx, gw), (None, None)
            x_b = x.movedim(x_dim, 0) if x_dim is not None else None
            w_b = weights.movedim(w_dim, 0) if w_dim is not None else None
            go_b = grad_output.movedim(go_dim, 0) if go_dim is not None else None
            batch_size = int(
                x_b.shape[0]
                if x_b is not None
                else (w_b.shape[0] if w_b is not None else go_b.shape[0])
            )
            if batch_size == 0:
                out_dtype = _torch_out_dtype(x, weights)
                x_dt = x.dtype if x.is_floating_point() else out_dtype
                w_dt = weights.dtype if weights.is_floating_point() else out_dtype
                x_shape = (
                    tuple(d for idx, d in enumerate(x.shape) if idx != (x_dim % x.ndim))
                    if x_dim is not None
                    else tuple(x.shape)
                )
                w_shape = (
                    tuple(d for idx, d in enumerate(weights.shape) if idx != (w_dim % weights.ndim))
                    if w_dim is not None
                    else tuple(weights.shape)
                )
                return (
                    _empty_vmap_tensor(
                        torch, (0,) + x_shape, x_dt, x.device, x, weights, grad_output
                    ),
                    _empty_vmap_tensor(
                        torch, (0,) + w_shape, w_dt, weights.device, x, weights, grad_output
                    ),
                ), (0, 0)
            gxs, gws = [], []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                goi = go_b[idx] if go_b is not None else grad_output
                gxi, gwi = _MPSVJPFunction.apply(
                    xi,
                    wi,
                    goi,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                gxs.append(gxi)
                gws.append(gwi)
            return (torch.stack(gxs, dim=0), torch.stack(gws, dim=0)), (0, 0)

    class _MPSJVPFunction(torch.autograd.Function):
        """
        Composable forward-mode JVP node supporting ``torch.func.vmap`` and ``torch.func.jacfwd``.
        """

        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            dx: torch.Tensor | None,
            dw: torch.Tensor | None,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int | None,
            max_discarded_weight: float | None,
        ) -> torch.Tensor:
            if any(t is not None and _torch_capturing(t) for t in (x, weights, dx, dw)):
                raise ResourceError(
                    "MPSQuantumLayer does not support execution during CUDA Graph capture."
                )
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            dx_np = (
                None if dx is None else dx.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            dw_np = (
                None if dw is None else dw.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            dy_np = _mps_batch_jvp_np(
                circuit,
                observables,
                x_np,
                w_np,
                dx_np,
                dw_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
            )
            return torch.as_tensor(dy_np, dtype=_torch_out_dtype(x, weights), device=x.device)

        @staticmethod
        def setup_context(ctx, inputs, output):
            (
                x,
                weights,
                dx,
                dw,
                circuit,
                observables,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
            ) = inputs
            ctx.save_for_backward(x, weights, dx, dw)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight

        @staticmethod
        def backward(ctx, grad_dy: torch.Tensor):
            x, weights, dx, dw = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            need_dx = bool(ctx.needs_input_grad[2]) and dx is not None
            need_dw = bool(ctx.needs_input_grad[3]) and dw is not None
            hx_t = hw_t = g_dx = g_dw = None
            if need_x or need_w:
                hx_raw, hw_raw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_dy,
                    dx,
                    dw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    need_x,
                    need_w,
                )
                if need_x:
                    hx_t = hx_raw
                if need_w:
                    hw_t = hw_raw
            if need_dx or need_dw:
                gdx_raw, gdw_raw = _MPSVJPFunction.apply(
                    x,
                    weights,
                    grad_dy,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    need_dx,
                    need_dw,
                )
                if need_dx:
                    g_dx = gdx_raw
                if need_dw:
                    g_dw = gdw_raw
            return hx_t, hw_t, g_dx, g_dw, None, None, None, None, None, None

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            dx,
            dw,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
        ):
            x_dim, w_dim, dx_dim, dw_dim = in_dims[0], in_dims[1], in_dims[2], in_dims[3]
            if x_dim is None and w_dim is None and dx_dim is None and dw_dim is None:
                return (
                    _MPSJVPFunction.apply(
                        x,
                        weights,
                        dx,
                        dw,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                    ),
                    None,
                )
            x_b = x.movedim(x_dim, 0) if (x_dim is not None and x is not None) else None
            w_b = weights.movedim(w_dim, 0) if (w_dim is not None and weights is not None) else None
            dx_b = dx.movedim(dx_dim, 0) if (dx_dim is not None and dx is not None) else None
            dw_b = dw.movedim(dw_dim, 0) if (dw_dim is not None and dw is not None) else None
            ref = next(t for t in (x_b, w_b, dx_b, dw_b) if t is not None)
            batch_size = int(ref.shape[0])
            if batch_size == 0:
                x_shape = (
                    tuple(d for idx, d in enumerate(x.shape) if idx != (x_dim % x.ndim))
                    if x_dim is not None
                    else tuple(x.shape)
                )
                out_shape = (0,) + x_shape[:-1] + (len(observables),)
                return (
                    _empty_vmap_tensor(
                        torch, out_shape, _torch_out_dtype(x, weights), x.device, x, weights, dx, dw
                    ),
                    0,
                )
            outs = []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                dxi = dx_b[idx] if dx_b is not None else dx
                dwi = dw_b[idx] if dw_b is not None else dw
                outs.append(
                    _MPSJVPFunction.apply(
                        xi,
                        wi,
                        dxi,
                        dwi,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                    )
                )
            return torch.stack(outs, dim=0), 0

    class _MPSLayerAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int | None,
            max_discarded_weight: float | None,
            tracker: dict[str, float],
        ) -> torch.Tensor:
            if _torch_capturing(x) or _torch_capturing(weights):
                raise ResourceError(
                    "MPSQuantumLayer does not support execution during CUDA Graph capture."
                )
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            out_np, max_disc = mps_layer_forward(
                circuit,
                observables,
                x_np,
                w_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension=max_bond_dimension,
                max_discarded_weight=max_discarded_weight,
            )
            tracker["last_max_discarded_weight"] = max_disc
            return torch.as_tensor(out_np, dtype=_torch_out_dtype(x, weights), device=x.device)

        @staticmethod
        def setup_context(ctx, inputs, output):
            (
                x,
                weights,
                circuit,
                observables,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                tracker,
            ) = inputs
            ctx.save_for_backward(x, weights)
            ctx.save_for_forward(x, weights)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight
            ctx.tracker = tracker

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            x, weights = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            if not (need_x or need_w):
                return None, None, None, None, None, None, None, None, None
            gx_t, gw_t = _MPSVJPFunction.apply(
                x,
                weights,
                grad_output,
                ctx.circuit,
                ctx.observables,
                ctx.input_parameters,
                ctx.weight_parameters,
                ctx.max_bond_dimension,
                ctx.max_discarded_weight,
                need_x,
                need_w,
            )
            return (
                gx_t if need_x else None,
                gw_t if need_w else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        @staticmethod
        def jvp(ctx, dx, dw, *rest):
            x, weights = ctx.saved_for_forward
            return _MPSJVPFunction.apply(
                x,
                weights,
                dx,
                dw,
                ctx.circuit,
                ctx.observables,
                ctx.input_parameters,
                ctx.weight_parameters,
                ctx.max_bond_dimension,
                ctx.max_discarded_weight,
            )

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
            tracker,
        ):
            x_dim, w_dim = in_dims[0], in_dims[1]
            if x_dim is None and w_dim is None:
                return (
                    _MPSLayerAutogradFn.apply(
                        x,
                        weights,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                        tracker,
                    ),
                    None,
                )
            x_b = x.movedim(x_dim, 0) if x_dim is not None else None
            w_b = weights.movedim(w_dim, 0) if w_dim is not None else None
            batch_size = int(x_b.shape[0]) if x_b is not None else int(w_b.shape[0])
            if batch_size == 0:
                x_shape = (
                    tuple(d for idx, d in enumerate(x.shape) if idx != (x_dim % x.ndim))
                    if x_dim is not None
                    else tuple(x.shape)
                )
                out_shape = (0,) + x_shape[:-1] + (len(observables),)
                return (
                    _empty_vmap_tensor(
                        torch, out_shape, _torch_out_dtype(x, weights), x.device, x, weights
                    ),
                    0,
                )
            if w_b is None and x_b is not None and x_b.ndim == 2:
                return (
                    _MPSLayerAutogradFn.apply(
                        x_b,
                        weights,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                        tracker,
                    ),
                    0,
                )
            outs = []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                outs.append(
                    _MPSLayerAutogradFn.apply(
                        xi,
                        wi,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                        tracker,
                    )
                )
            return torch.stack(outs, dim=0), 0

    return _MPSLayerAutogradFn


def _reconstruct_torch_mps_quantum_layer():
    cls = _create_torch_mps_quantum_layer()
    return cls.__new__(cls)


@lru_cache(maxsize=1)
def _create_torch_mps_quantum_layer():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise MissingDependencyError("PyTorch is required for MPSQuantumLayer.") from exc

    class _MPSQuantumLayer(nn.Module):
        """End-to-end differentiable PyTorch layer backed by OpenQML's MPS engine."""

        def __init__(
            self,
            circuit: Circuit,
            observables: Sequence[PauliString | Hamiltonian],
            *,
            input_parameters: Sequence[str],
            weight_parameters: Sequence[str],
            max_bond_dimension: int | None = None,
            max_discarded_weight: float | None = None,
            init_strategy: str = "gaussian",
            seed: int | None = None,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            if not isinstance(circuit, Circuit):
                raise ValidationError("circuit must be an OpenQML Circuit.")
            self.circuit = circuit
            self.observables = tuple(observables)
            if not self.observables:
                raise ValidationError("observables must be non-empty.")
            self.input_parameters = tuple(str(p) for p in input_parameters)
            self.weight_parameters = tuple(str(p) for p in weight_parameters)
            if len(set(self.input_parameters)) != len(self.input_parameters):
                raise ValidationError("input_parameters must not contain duplicate names.")
            if len(set(self.weight_parameters)) != len(self.weight_parameters):
                raise ValidationError("weight_parameters must not contain duplicate names.")
            overlap = set(self.input_parameters) & set(self.weight_parameters)
            if overlap:
                raise ValidationError(
                    f"Parameters cannot be both input and weight parameters: {sorted(overlap)}."
                )
            circuit_params = set(circuit.parameters)
            unknown_in = [p for p in self.input_parameters if p not in circuit_params]
            if unknown_in:
                raise ValidationError(
                    f"Unknown input_parameters not in circuit.parameters: {unknown_in}."
                )
            unknown_w = [p for p in self.weight_parameters if p not in circuit_params]
            if unknown_w:
                raise ValidationError(
                    f"Unknown weight_parameters not in circuit.parameters: {unknown_w}."
                )
            self.max_bond_dimension = _optional_bond(max_bond_dimension)
            self.max_discarded_weight = max_discarded_weight
            self._tracker: dict[str, float] = {"last_max_discarded_weight": 0.0}

            if init_strategy == "identity_block":
                raw_init = identity_block_init(circuit, seed=seed)
            elif init_strategy == "gaussian":
                raw_init = gaussian_small_angle_init(circuit, seed=seed)
            else:
                raise ValidationError("init_strategy must be 'gaussian' or 'identity_block'.")
            name_to_val = dict(zip(circuit.parameters, raw_init, strict=False))
            w_init = [float(name_to_val.get(wn, 0.0)) for wn in self.weight_parameters]
            t_dtype = torch.float32 if dtype is None else dtype
            self.weights = nn.Parameter(torch.tensor(w_init, dtype=t_dtype))

        def __reduce__(self):
            return (_reconstruct_torch_mps_quantum_layer, (), self.__dict__)

        @property
        def last_max_discarded_weight(self) -> float:
            return float(self._tracker["last_max_discarded_weight"])

        def functional(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            """
            Evaluate with explicit weights tensor (compatible with
            torch.func.vmap/jvp/jacfwd/jacrev).
            Readouts follow type promotion and the active autocast dtype.
            """
            fn = _get_torch_mps_layer_fn()
            return fn.apply(
                x,
                weights,
                self.circuit,
                self.observables,
                self.input_parameters,
                self.weight_parameters,
                self.max_bond_dimension,
                self.max_discarded_weight,
                self._tracker,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.functional(self.weights, x)

        def fubini_study_metric(self, sample_input: Any) -> np.ndarray:
            """Compute the exact MPS Fubini-Study metric tensor g_{ij} w.r.t. circuit weights."""
            x_np = np.asarray(
                sample_input.detach().to(device="cpu", dtype=torch.float64).numpy()
                if hasattr(sample_input, "detach")
                else sample_input,
                dtype=np.float64,
            ).reshape(-1)
            w_np = self.weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            binding = {name: float(v) for name, v in zip(self.input_parameters, x_np, strict=False)}
            binding.update(
                {name: float(v) for name, v in zip(self.weight_parameters, w_np, strict=False)}
            )
            return mps_fubini_study_metric(
                self.circuit,
                binding,
                self.weight_parameters,
                max_bond_dimension=self.max_bond_dimension,
                max_discarded_weight=self.max_discarded_weight,
            )

        def hvp(
            self,
            x: torch.Tensor,
            weight_tangent: torch.Tensor,
            *,
            loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
            eps: float = 1e-4,
        ) -> torch.Tensor:
            """
            Compute Hessian-vector product ``H_w @ weight_tangent`` for unlimited-qubit MPS layers.
            """
            if (
                isinstance(eps, bool)
                or not isinstance(eps, (int, float, np.floating, np.integer))
                or not math.isfinite(float(eps))
                or float(eps) <= 0.0
            ):
                raise ValueError(f"eps must be a finite strictly positive float; got {eps!r}.")
            v = weight_tangent.detach().to(dtype=self.weights.dtype, device=self.weights.device)
            if v.shape != self.weights.shape:
                raise ValueError(
                    f"weight_tangent shape {tuple(v.shape)} must match weights "
                    f"{tuple(self.weights.shape)}."
                )
            v_norm = float(torch.linalg.norm(v).item())
            if v_norm == 0.0:
                return torch.zeros_like(self.weights)
            token = _MPS_HVP_EPS.set(float(eps))
            try:
                with torch.enable_grad():
                    w = self.weights.detach().clone().requires_grad_(True)
                    out = self.functional(w, x)
                    loss = out.sum() if loss_fn is None else loss_fn(out)
                    (gw,) = torch.autograd.grad(loss, (w,), create_graph=True)
                    (hv,) = torch.autograd.grad((gw * v).sum(), (w,), create_graph=False)
                    return hv
            finally:
                _MPS_HVP_EPS.reset(token)

        def hessian(
            self,
            x: torch.Tensor,
            *,
            loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ) -> torch.Tensor:
            """Compute the symmetrized ``(P, P)`` Hessian matrix w.r.t. circuit weights."""
            n_w = int(self.weights.numel())
            cols = []
            eye = torch.eye(n_w, dtype=self.weights.dtype, device=self.weights.device)
            for idx in range(n_w):
                cols.append(self.hvp(x, eye[idx], loss_fn=loss_fn))
            h_mat = (
                torch.stack(cols, dim=1)
                if cols
                else torch.zeros((0, 0), dtype=self.weights.dtype, device=self.weights.device)
            )
            return 0.5 * (h_mat + h_mat.T)

        def entanglement_report(self, sample_input: Sequence[float]) -> MPSEntanglementReport:
            """Compute bipartite entanglement entropy & bond-dimension profile at a sample point."""
            x_vec = np.asarray(
                sample_input.detach().to(device="cpu", dtype=torch.float64).numpy()
                if isinstance(sample_input, torch.Tensor)
                else sample_input,
                dtype=np.float64,
            ).reshape(-1)
            if x_vec.shape[0] != len(self.input_parameters):
                raise ValidationError(
                    f"sample_input must have length {len(self.input_parameters)}, got "
                    f"{x_vec.shape[0]}."
                )
            w_np = self.weights.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
            binding = {
                name: float(val) for name, val in zip(self.weight_parameters, w_np, strict=False)
            }
            for name, val in zip(self.input_parameters, x_vec, strict=False):
                binding[name] = float(val)
            bound = self.circuit.bind(binding)
            return mps_entanglement_report(
                bound, backend=MPSBackend(max_bond_dimension=self.max_bond_dimension)
            )

    return _MPSQuantumLayer


def MPSQuantumLayer(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = None,
    init_strategy: str = "gaussian",
    seed: int | None = None,
    dtype: Any = None,
):
    """Instantiate an end-to-end differentiable MPS-backed PyTorch quantum layer."""
    cls = _create_torch_mps_quantum_layer()
    return cls(
        circuit=circuit,
        observables=observables,
        input_parameters=input_parameters,
        weight_parameters=weight_parameters,
        max_bond_dimension=max_bond_dimension,
        max_discarded_weight=max_discarded_weight,
        init_strategy=init_strategy,
        seed=seed,
        dtype=dtype,
    )


def jax_mps_layer(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = None,
):
    """Create a JAX-differentiable (`@jax.custom_vjp`) MPS-backed quantum layer function.

    Returns ``apply_fn(x, weights)`` compatible with ``jax.grad``, ``jax.value_and_grad``,
    ``jax.jacrev``, ``jax.vmap``, and ``jax.jit``, computing exact MPS adjoint VJPs for
    both input features and variational weights without dense 2^n statevector allocation.
    """
    try:
        import jax
    except ImportError as exc:
        raise MissingDependencyError("JAX is required for jax_mps_layer.") from exc

    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    obs_tuple = tuple(observables)
    if not obs_tuple:
        raise ValidationError("observables must be non-empty.")
    in_names = tuple(str(p) for p in input_parameters)
    w_names = tuple(str(p) for p in weight_parameters)
    chi = _optional_bond(max_bond_dimension)

    def _eval_np(x_np: np.ndarray, w_np: np.ndarray) -> np.ndarray:
        out_np, _ = mps_layer_forward(
            circuit,
            obs_tuple,
            np.asarray(x_np, dtype=np.float64),
            np.asarray(w_np, dtype=np.float64),
            in_names,
            w_names,
            max_bond_dimension=chi,
            max_discarded_weight=max_discarded_weight,
        )
        return out_np

    def _vjp_np(
        x_np: np.ndarray, w_np: np.ndarray, go_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return _mps_batch_vjp_np(
            circuit,
            obs_tuple,
            x_np,
            w_np,
            go_np,
            in_names,
            w_names,
            chi,
            max_discarded_weight,
            need_x=True,
            need_w=True,
        )

    import jax.numpy as jnp

    @jax.custom_vjp
    def apply_fn(x, weights):
        out_dtype = jnp.result_type(x.dtype, weights.dtype)
        if not jnp.issubdtype(out_dtype, jnp.floating):
            out_dtype = jnp.float32
        out_shape = jax.ShapeDtypeStruct(
            (len(obs_tuple),) if x.ndim == 1 else (x.shape[0], len(obs_tuple)),
            out_dtype,
        )
        return jax.pure_callback(
            lambda xa, wa: _eval_np(xa, wa).astype(out_dtype),
            out_shape,
            x,
            weights,
            vmap_method="sequential",
        )

    def _fwd(x, weights):
        return apply_fn(x, weights), (x, weights)

    def _bwd(res, g):
        x, weights = res
        out_dtype = jnp.result_type(x.dtype, weights.dtype)
        if not jnp.issubdtype(out_dtype, jnp.floating):
            out_dtype = jnp.float32
        x_float = jnp.issubdtype(x.dtype, jnp.floating)
        w_float = jnp.issubdtype(weights.dtype, jnp.floating)
        gx_dt = x.dtype if x_float else out_dtype
        gw_dt = weights.dtype if w_float else out_dtype
        gx_spec = jax.ShapeDtypeStruct(x.shape, gx_dt)
        gw_spec = jax.ShapeDtypeStruct(weights.shape, gw_dt)
        gx, gw = jax.pure_callback(
            lambda xa, wa, ga: tuple(
                arr.astype(dt) for arr, dt in zip(_vjp_np(xa, wa, ga), (gx_dt, gw_dt), strict=False)
            ),
            (gx_spec, gw_spec),
            x,
            weights,
            g,
            vmap_method="sequential",
        )
        return (gx if x_float else None), (gw if w_float else None)

    apply_fn.defvjp(_fwd, _bwd)
    return apply_fn


def jax_mps_jvp_layer(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = None,
):
    """Create a forward-mode JAX-differentiable (`@jax.custom_jvp`) MPS quantum layer.

    Returns ``apply_fn(x, weights)`` compatible with ``jax.jvp``, ``jax.jacfwd``,
    ``jax.vmap``, and ``jax.jit`` on unlimited-qubit MPS circuits.
    """
    try:
        import jax
    except ImportError as exc:
        raise MissingDependencyError("JAX is required for jax_mps_jvp_layer.") from exc

    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    obs_tuple = tuple(observables)
    if not obs_tuple:
        raise ValidationError("observables must be non-empty.")
    in_names = tuple(str(p) for p in input_parameters)
    w_names = tuple(str(p) for p in weight_parameters)
    chi = _optional_bond(max_bond_dimension)

    def _eval_np(x_np: np.ndarray, w_np: np.ndarray) -> np.ndarray:
        out_np, _ = mps_layer_forward(
            circuit,
            obs_tuple,
            np.asarray(x_np, dtype=np.float64),
            np.asarray(w_np, dtype=np.float64),
            in_names,
            w_names,
            max_bond_dimension=chi,
            max_discarded_weight=max_discarded_weight,
        )
        return out_np

    def _jvp_np(
        x_np: np.ndarray, w_np: np.ndarray, dx_np: np.ndarray, dw_np: np.ndarray
    ) -> np.ndarray:
        return _mps_batch_jvp_np(
            circuit,
            obs_tuple,
            x_np,
            w_np,
            dx_np,
            dw_np,
            in_names,
            w_names,
            chi,
            max_discarded_weight,
        )

    import jax.numpy as jnp

    @jax.custom_jvp
    def apply_fn(x, weights):
        out_dtype = jnp.result_type(x.dtype, weights.dtype)
        if not jnp.issubdtype(out_dtype, jnp.floating):
            out_dtype = jnp.float32
        out_shape = jax.ShapeDtypeStruct(
            (len(obs_tuple),) if x.ndim == 1 else (x.shape[0], len(obs_tuple)),
            out_dtype,
        )
        return jax.pure_callback(
            lambda xa, wa: _eval_np(xa, wa).astype(out_dtype),
            out_shape,
            x,
            weights,
            vmap_method="sequential",
        )

    @apply_fn.defjvp
    def _jvp_rule(primals, tangents):
        x, weights = primals
        dx, dw = tangents
        primal_out = apply_fn(x, weights)
        dx_num = jnp.zeros(x.shape, dtype=primal_out.dtype) if dx.dtype == jax.dtypes.float0 else dx
        dw_num = (
            jnp.zeros(weights.shape, dtype=primal_out.dtype)
            if dw.dtype == jax.dtypes.float0
            else dw
        )
        out_shape = jax.ShapeDtypeStruct(primal_out.shape, primal_out.dtype)
        tangent_out = jax.pure_callback(
            lambda xa, wa, dxa, dwa: _jvp_np(xa, wa, dxa, dwa).astype(primal_out.dtype),
            out_shape,
            x,
            weights,
            dx_num,
            dw_num,
            vmap_method="sequential",
        )
        return primal_out, tangent_out

    return apply_fn


def jax_mps_hvp(
    apply_fn: Callable,
    x: Any,
    weights: Any,
    weight_tangent: Any,
    *,
    loss_fn: Callable | None = None,
    eps: float = 1e-4,
):
    """Compute Hessian-vector product ``H_w @ weight_tangent`` for an unlimited-qubit
    ``jax_mps_layer``.

    Evaluates symmetric directional finite differences of exact ``jax.grad`` MPS adjoint
    gradients in O(1) memory, enabling Newton-CG and second-order curvature diagnostics on
    50-200+ qubit JAX tensor-network quantum layers.
    """
    import jax
    import jax.numpy as jnp

    w = jnp.asarray(weights)
    v = jnp.asarray(weight_tangent, dtype=w.dtype)
    if v.shape != w.shape:
        raise ValueError(f"weight_tangent shape {v.shape} must match weights {w.shape}.")
    v_norm = jnp.linalg.norm(v)
    is_zero = v_norm == 0.0
    step = jnp.asarray(eps, dtype=w.dtype) / jnp.maximum(v_norm, jnp.asarray(1.0, dtype=w.dtype))

    def _scalar(ww):
        out = apply_fn(x, ww)
        return jnp.sum(out) if loss_fn is None else loss_fn(out)

    grad_fn = jax.grad(_scalar)
    gp = grad_fn(w + step * v)
    gm = grad_fn(w - step * v)
    hvp = (gp - gm) / (2.0 * step)
    return jnp.where(is_zero, jnp.zeros_like(w), hvp)


def jax_mps_hessian(
    apply_fn: Callable,
    x: Any,
    weights: Any,
    *,
    loss_fn: Callable | None = None,
    eps: float = 1e-4,
):
    """
    Compute the symmetrized ``(P, P)`` weight Hessian for an unlimited-qubit ``jax_mps_layer``.
    """
    import jax.numpy as jnp

    w = jnp.asarray(weights)
    n_w = int(w.size)
    if n_w == 0:
        return jnp.zeros((0, 0), dtype=w.dtype)
    eye = jnp.eye(n_w, dtype=w.dtype)
    cols = [jax_mps_hvp(apply_fn, x, w, eye[idx], loss_fn=loss_fn, eps=eps) for idx in range(n_w)]
    h_mat = jnp.stack(cols, axis=1)
    return 0.5 * (h_mat + h_mat.T)


def jax_mps_gauss_newton_vp(
    jvp_apply_fn: Callable,
    vjp_apply_fn: Callable,
    x: Any,
    weights: Any,
    weight_tangent: Any,
):
    """Compute exact PSD Gauss-Newton product ``(J_w^T J_w) @ weight_tangent`` on MPS layers."""
    import jax
    import jax.numpy as jnp

    w = jnp.asarray(weights)
    v = jnp.asarray(weight_tangent, dtype=w.dtype)
    if v.shape != w.shape:
        raise ValueError(f"weight_tangent shape {v.shape} must match weights {w.shape}.")
    _, jv = jax.jvp(lambda ww: jvp_apply_fn(x, ww), (w,), (v,))
    _, vjp_fn = jax.vjp(lambda ww: vjp_apply_fn(x, ww), w)
    return vjp_fn(jv)[0]


__all__ = [
    "MPSBlockNaturalGradientOptimizer",
    "MPSNaturalGradientOptimizer",
    "MPSQuantumLayer",
    "build_mps_brickwall_circuit",
    "jax_mps_gauss_newton_vp",
    "jax_mps_hessian",
    "jax_mps_hvp",
    "jax_mps_jvp_layer",
    "jax_mps_layer",
    "mps_layer_forward",
]


class MPSNaturalGradientOptimizer:
    """Quantum Natural Gradient (Fubini-Study preconditioned) optimizer for unlimited-qubit MPS
    circuits.

    Solves the Tikhonov-damped Quantum Fisher Information system
    ``(G_FS(theta) + damping * I) delta = grad`` at every step using exact MPS adjoint VJPs
    and exact MPS Fubini-Study metric tensors (accelerated by C99 ``mps_overlap``), with
    optional Armijo backtracking line search in Hilbert space.
    """

    def __init__(
        self,
        circuit: Circuit,
        observables: Sequence[PauliString | Hamiltonian],
        weight_parameters: Sequence[str],
        *,
        learning_rate: float = 0.25,
        damping: float = 1e-2,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float | None = None,
    ) -> None:
        self.circuit = circuit
        self.observables = tuple(observables)
        self.weight_parameters = tuple(str(p) for p in weight_parameters)
        lr_val = float(learning_rate)
        damp_val = float(damping)
        if not np.isfinite(lr_val) or lr_val <= 0.0:
            raise ValidationError("learning_rate must be a finite positive number.")
        if not np.isfinite(damp_val) or damp_val <= 0.0:
            raise ValidationError("damping must be a finite positive number.")
        self.learning_rate = lr_val
        self.damping = damp_val
        self.max_bond_dimension = _optional_bond(max_bond_dimension)
        self.max_discarded_weight = max_discarded_weight

    def step(
        self,
        weights: np.ndarray,
        *,
        fixed_binding: dict[str, float] | None = None,
        cotangent: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Perform one exact Fubini-Study natural-gradient step; return (new_weights, loss,
        natural_grad).
        """
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        n_w = len(self.weight_parameters)
        if w.shape[0] != n_w:
            raise ValidationError(f"Expected {n_w} weights, got {w.shape[0]}.")
        binding = dict(fixed_binding) if fixed_binding else {}
        for name, val in zip(self.weight_parameters, w, strict=False):
            binding[name] = float(val)
        cot = (
            np.ones(len(self.observables), dtype=np.float64)
            if cotangent is None
            else np.asarray(cotangent, dtype=np.float64).reshape(-1)
        )
        vals, grad, _, _ = mps_adjoint_vjp(
            self.circuit,
            self.observables,
            binding,
            cot,
            self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        loss = float(np.dot(cot, vals))
        metric = mps_fubini_study_metric(
            self.circuit,
            binding,
            self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        if n_w > 0:
            metric.flat[:: n_w + 1] += self.damping
            nat_grad = np.linalg.solve(metric, grad)
        else:
            nat_grad = np.zeros_like(grad)
        return w - self.learning_rate * nat_grad, loss, nat_grad


class MPSBlockNaturalGradientOptimizer:
    """Layer-wise Block-Diagonal Fubini-Study Quantum Natural Gradient for 100+ qubit MPS layers.

    Implements Stokes et al. (Quantum 4, 269, 2020) on Matrix Product States: partitions the
    ``P`` variational parameters into disjoint blocks (explicit ``blocks`` or uniform
    ``block_size``),
    computes exact ``(B, B)`` Fubini-Study metric blocks via C99-accelerated
    ``mps_fubini_study_metric``
    and exact ``O(G * chi^3)`` MPS adjoint gradients, and solves each damped block independently.
    Reduces metric assembly & inversion complexity from ``O(P^2) / O(P^3)`` to linear ``O(P * B)``.
    """

    def __init__(
        self,
        circuit: Circuit,
        observables: Sequence[PauliString | Hamiltonian],
        weight_parameters: Sequence[str],
        *,
        block_size: int = 8,
        blocks: Sequence[Sequence[int]] | None = None,
        learning_rate: float = 0.25,
        damping: float = 1e-2,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float | None = None,
    ) -> None:
        self.circuit = circuit
        self.observables = tuple(observables)
        self.weight_parameters = tuple(str(p) for p in weight_parameters)
        n_p = len(self.weight_parameters)
        if blocks is not None:
            parsed = [tuple(int(i) for i in blk) for blk in blocks if len(blk) > 0]
            flat = [i for blk in parsed for i in blk]
            if sorted(flat) != list(range(n_p)):
                raise ValidationError(
                    "blocks must form an exact disjoint partition of 0..len(weight_parameters)-1."
                )
            self.blocks = tuple(parsed)
        else:
            bs = _validate_positive_int(block_size, "block_size")
            self.blocks = tuple(tuple(range(i, min(i + bs, n_p))) for i in range(0, n_p, bs))
        self._block_names = tuple(
            tuple(self.weight_parameters[i] for i in blk) for blk in self.blocks
        )
        self._block_indices = tuple(np.asarray(blk, dtype=np.intp) for blk in self.blocks)
        lr_val = float(learning_rate)
        damp_val = float(damping)
        if not np.isfinite(lr_val) or lr_val <= 0.0:
            raise ValidationError("learning_rate must be a finite positive number.")
        if not np.isfinite(damp_val) or damp_val <= 0.0:
            raise ValidationError("damping must be a finite positive number.")
        self.learning_rate = lr_val
        self.damping = damp_val
        self.max_bond_dimension = _optional_bond(max_bond_dimension)
        self.max_discarded_weight = max_discarded_weight

    def step(
        self,
        weights: np.ndarray,
        *,
        fixed_binding: dict[str, float] | None = None,
        cotangent: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Perform one block-diagonal Fubini-Study natural-gradient step; return (new_weights, loss,
        nat_grad).
        """
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != len(self.weight_parameters):
            raise ValidationError(
                f"Expected {len(self.weight_parameters)} weights, got {w.shape[0]}."
            )
        binding = dict(fixed_binding) if fixed_binding else {}
        for name, val in zip(self.weight_parameters, w, strict=False):
            binding[name] = float(val)
        cot = (
            np.ones(len(self.observables), dtype=np.float64)
            if cotangent is None
            else np.asarray(cotangent, dtype=np.float64).reshape(-1)
        )
        vals, grad, _, _ = mps_adjoint_vjp(
            self.circuit,
            self.observables,
            binding,
            cot,
            self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        loss = float(np.dot(cot, vals))
        nat_grad = np.zeros_like(grad)
        for blk_names, idx_arr in zip(self._block_names, self._block_indices, strict=True):
            g_blk = mps_fubini_study_metric(
                self.circuit,
                binding,
                blk_names,
                max_bond_dimension=self.max_bond_dimension,
                max_discarded_weight=self.max_discarded_weight,
            )
            n_b = len(blk_names)
            g_blk.flat[:: n_b + 1] += self.damping
            nat_grad[idx_arr] = np.linalg.solve(g_blk, grad[idx_arr])
        return w - self.learning_rate * nat_grad, loss, nat_grad


class RiemannianMPOLayer:
    """Quantum-inspired Matrix Product Operator (MPO) linear layer with Riemannian tangent-space
    projection.

    Factorizes a dense weight matrix ``W`` of shape ``(prod(out_dims), prod(in_dims))`` into
    a sequence of 4-index MPO cores ``G_k`` of shape ``(r_k, out_dims[k], in_dims[k], r_{k+1})``
    with bond dimension ``r_k <= max_bond``.

    Implements:
    - Exact TT-SVD compression (``from_dense``) with certified Frobenius approximation error.
    - Factorized MPO-batch contraction (``forward``) without materializing the dense matrix.
    - Exact Lubich-Oseledets-Vandereycken (2015) Riemannian tangent-space projection and
      TT-SVD retraction (``riemannian_step``) for low-rank manifold optimization.
    """

    def __init__(
        self,
        cores: list[np.ndarray],
        out_dims: tuple[int, ...],
        in_dims: tuple[int, ...],
        max_bond: int,
    ) -> None:
        self.cores = [np.asarray(c, dtype=np.float64) for c in cores]
        self.out_dims = tuple(int(d) for d in out_dims)
        self.in_dims = tuple(int(d) for d in in_dims)
        self.n_modes = len(self.out_dims)
        self.max_bond = int(max_bond)
        self._out_total = math.prod(self.out_dims)
        self._in_total = math.prod(self.in_dims)
        self._mode_dims = tuple(o * i for o, i in zip(self.out_dims, self.in_dims, strict=False))
        out_pref: list[int] = [1] * self.n_modes
        acc = 1
        for k in range(self.n_modes):
            out_pref[k] = acc
            acc *= self.out_dims[k]
        self._out_prefixes = tuple(out_pref)
        in_suff: list[int] = [1] * self.n_modes
        acc = 1
        for k in range(self.n_modes - 1, -1, -1):
            in_suff[k] = acc
            acc *= self.in_dims[k]
        self._in_suffixes = tuple(in_suff)
        self._interleave_perm = tuple(
            idx for k in range(self.n_modes) for idx in (k, self.n_modes + k)
        )
        self._deinterleave_perm = tuple(range(0, 2 * self.n_modes, 2)) + tuple(
            range(1, 2 * self.n_modes, 2)
        )
        self._interleaved_shape = tuple(
            d for pair in zip(self.out_dims, self.in_dims, strict=False) for d in pair
        )

    @property
    def num_parameters(self) -> int:
        return int(sum(c.size for c in self.cores))

    @property
    def dense_parameters(self) -> int:
        return int(self._out_total * self._in_total)

    @property
    def compression_ratio(self) -> float:
        return float(self.dense_parameters) / float(max(1, self.num_parameters))

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(c.shape[0]) for c in self.cores) + (int(self.cores[-1].shape[3]),)

    @classmethod
    def from_dense(
        cls,
        weight: np.ndarray,
        out_dims: tuple[int, ...],
        in_dims: tuple[int, ...],
        max_bond: int = 8,
    ) -> RiemannianMPOLayer:
        """Compress a dense matrix into an MPO via exact left-to-right TT-SVD."""
        w = np.asarray(weight, dtype=np.float64)
        n_modes = len(out_dims)
        if len(in_dims) != n_modes or n_modes < 1:
            raise ValueError("out_dims and in_dims must have identical positive length.")
        out_tot = math.prod(out_dims)
        in_tot = math.prod(in_dims)
        if w.shape != (out_tot, in_tot):
            raise ValueError(f"Expected weight shape {(out_tot, in_tot)}, got {w.shape}.")

        tensor = w.reshape(out_dims + in_dims)
        perm = tuple(idx for k in range(n_modes) for idx in (k, n_modes + k))
        cur = np.transpose(tensor, perm)

        cores: list[np.ndarray] = []
        r_prev = 1
        mb = int(max_bond)
        for k in range(n_modes - 1):
            d_k = out_dims[k] * in_dims[k]
            mat = cur.reshape(r_prev * d_k, -1)
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            r_next = min(mb, s.shape[0])
            u = u[:, :r_next]
            s = s[:r_next]
            vt = vt[:r_next, :]
            cores.append(np.ascontiguousarray(u).reshape(r_prev, out_dims[k], in_dims[k], r_next))
            cur = s[:, None] * vt
            r_prev = r_next

        cores.append(np.ascontiguousarray(cur).reshape(r_prev, out_dims[-1], in_dims[-1], 1))
        return cls(cores=cores, out_dims=out_dims, in_dims=in_dims, max_bond=max_bond)

    def to_dense(self) -> np.ndarray:
        """Reconstruct the dense (prod(out_dims), prod(in_dims)) matrix."""
        acc = self.cores[0]
        for k in range(1, self.n_modes):
            core = self.cores[k]
            r_k = core.shape[0]
            acc = acc.reshape(-1, r_k) @ core.reshape(r_k, -1)
        acc = acc.reshape(self._interleaved_shape)
        acc = np.transpose(acc, self._deinterleave_perm)
        return acc.reshape(self._out_total, self._in_total)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Apply the MPO to input batch ``x`` of shape ``(..., prod(in_dims))`` without materializing
        dense W.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim < 1 or x_arr.shape[-1] != self._in_total:
            raise ValueError(f"Expected input of shape (..., {self._in_total}); got {x_arr.shape}.")
        prefix = x_arr.shape[:-1]
        batch = math.prod(prefix) if prefix else 1
        # Zero-transpose BLAS3 contraction keeping (batch * out_prefix, r_k * i_k, in_suffix)
        state = np.ascontiguousarray(x_arr).reshape(batch, self.in_dims[0], self._in_suffixes[0])
        for k in range(self.n_modes):
            core = self.cores[k]  # (r_k, o_k, i_k, r_{k+1})
            r_k, o_k, i_k, r_next = core.shape
            m = batch * self._out_prefixes[k]
            in_suffix = self._in_suffixes[k]
            core_mat = np.ascontiguousarray(core.transpose(1, 3, 0, 2)).reshape(
                o_k * r_next, r_k * i_k
            )
            if in_suffix == 1:
                state = state.reshape(m, r_k * i_k) @ core_mat.T
            elif m == 1:
                state = core_mat @ state.reshape(r_k * i_k, in_suffix)
            else:
                state = np.matmul(core_mat, state.reshape(m, r_k * i_k, in_suffix))
        return state.reshape(prefix + (self._out_total,))

    def _left_right_orthogonal_factors(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build rank-consistent left-orthogonal U_k (k=0..L-2) and right-orthogonal V_k (k=1..L-1)
        cores.
        """

        def _right_sweep(src: list[np.ndarray]) -> list[np.ndarray]:
            cores = [c.copy() for c in src]
            for k in range(self.n_modes - 1, 0, -1):
                r_l, o_k, i_k, r_r = cores[k].shape
                q, r_mat = np.linalg.qr(cores[k].reshape(r_l, o_k * i_k * r_r).T, mode="reduced")
                r_new = q.shape[1]
                cores[k] = np.ascontiguousarray(q.T).reshape(r_new, o_k, i_k, r_r)
                prv = cores[k - 1]
                pr_l, po_k, pi_k, _ = prv.shape
                cores[k - 1] = (prv.reshape(pr_l * po_k * pi_k, r_l) @ r_mat.T).reshape(
                    pr_l, po_k, pi_k, r_new
                )
            return cores

        def _left_sweep(src: list[np.ndarray]) -> list[np.ndarray]:
            cores = [c.copy() for c in src]
            for k in range(self.n_modes - 1):
                r_l, o_k, i_k, r_r = cores[k].shape
                q, r_mat = np.linalg.qr(cores[k].reshape(r_l * o_k * i_k, r_r), mode="reduced")
                r_new = q.shape[1]
                cores[k] = q.reshape(r_l, o_k, i_k, r_new)
                nxt = cores[k + 1]
                _, no_k, ni_k, nr_r = nxt.shape
                cores[k + 1] = (r_mat @ nxt.reshape(r_r, no_k * ni_k * nr_r)).reshape(
                    r_new, no_k, ni_k, nr_r
                )
            return cores

        v_cores = _right_sweep(self.cores)
        u_cores = _left_sweep(v_cores)
        if any(u.shape != v.shape for u, v in zip(u_cores, v_cores, strict=False)):
            v_cores = _right_sweep(u_cores)
        return u_cores, v_cores

    def riemannian_step(
        self,
        ambient_grad: np.ndarray,
        lr: float = 0.1,
    ) -> float:
        """Perform one Lubich-Oseledets-Vandereycken Riemannian tangent-space gradient step +
        retraction.

        Projects the ambient Euclidean gradient ``ambient_grad`` (shape ``(prod(out), prod(in))``)
        orthogonally onto the fixed-rank MPO tangent space ``T_W M_r``, steps along ``-lr *
        P_T(G)``,
        and retracts cleanly back to bond dimension ``<= max_bond`` via TT-SVD.
        Returns the Frobenius norm of the Riemannian tangent-space gradient ``||P_T(G)||_F``.
        """
        g_dense = np.asarray(ambient_grad, dtype=np.float64)
        g_t = np.transpose(
            g_dense.reshape(self.out_dims + self.in_dims), self._interleave_perm
        ).reshape(self._mode_dims)

        n_modes = self.n_modes
        if n_modes == 1:
            tangent_norm = float(np.linalg.norm(g_t))
            self.cores = [
                self.cores[0] - float(lr) * g_t.reshape(1, self.out_dims[0], self.in_dims[0], 1)
            ]
            return tangent_norm

        u_cores, v_cores = self._left_right_orthogonal_factors()
        dims = self._mode_dims

        # 1. Single right-to-left environment sweep contracting V_{k..L-1} into G
        r_envs: list[np.ndarray | None] = [None] * (n_modes + 1)
        r_envs[n_modes] = g_t.reshape(-1, 1)
        for k in range(n_modes - 1, 0, -1):
            r_l, o_k, i_k, r_r = v_cores[k].shape
            v_mat = v_cores[k].reshape(r_l, o_k * i_k * r_r)
            r_envs[k] = r_envs[k + 1].reshape(-1, o_k * i_k * r_r) @ v_mat.T

        # 2. Compute gauge-fixed orthogonal tangent cores delta_C_k (U_k^T delta_C_k = 0 for k <
        # L-1)
        delta_cores: list[np.ndarray] = []
        norm_sq = 0.0
        for k in range(n_modes):
            r_k, o_k, i_k, r_next = u_cores[k].shape
            d_k = dims[k]
            cur = r_envs[k + 1]
            for j in range(k):
                r_j, o_j, i_j, r_jn = u_cores[j].shape
                u_j = u_cores[j].reshape(r_j * o_j * i_j, r_jn)
                cur = u_j.T @ cur.reshape(r_j * o_j * i_j, -1)
            k_mat = cur.reshape(r_k * d_k, r_next)
            if k < n_modes - 1:
                u_k = u_cores[k].reshape(r_k * d_k, r_next)
                s_k = u_k.T @ k_mat
                dc_mat = k_mat - u_k @ s_k
            else:
                dc_mat = k_mat
            norm_sq += float(np.sum(dc_mat * dc_mat))
            delta_cores.append(dc_mat.reshape(r_k, d_k, r_next))

        tangent_norm = math.sqrt(norm_sq)

        # 3. Assemble exact bond-2r TT representation of W - lr * P_T(G)
        step = -float(lr)
        tt_cores: list[np.ndarray] = []
        for k in range(n_modes):
            r_k, o_k, i_k, r_next = u_cores[k].shape
            d_k = dims[k]
            u_k3 = u_cores[k].reshape(r_k, d_k, r_next)
            if k == 0:
                tt_cores.append(np.concatenate([step * delta_cores[0], u_k3], axis=2))
            elif k == n_modes - 1:
                v_k3 = v_cores[k].reshape(r_k, d_k, 1)
                tt_cores.append(np.concatenate([v_k3, u_k3 + step * delta_cores[k]], axis=0))
            else:
                v_k3 = v_cores[k].reshape(r_k, d_k, r_next)
                blk = np.zeros((2 * r_k, d_k, 2 * r_next), dtype=np.float64)
                blk[:r_k, :, :r_next] = v_k3
                blk[r_k:, :, :r_next] = step * delta_cores[k]
                blk[r_k:, :, r_next:] = u_k3
                tt_cores.append(blk)

        # 4. Exact TT-rounding retraction (right-to-left QR, then left-to-right SVD truncation)
        for k in range(n_modes - 1, 0, -1):
            r_l, d_k, r_r = tt_cores[k].shape
            q, r_mat = np.linalg.qr(tt_cores[k].reshape(r_l, d_k * r_r).T, mode="reduced")
            r_new = q.shape[1]
            tt_cores[k] = np.ascontiguousarray(q.T).reshape(r_new, d_k, r_r)
            pr_l, pd_k, _ = tt_cores[k - 1].shape
            tt_cores[k - 1] = (tt_cores[k - 1].reshape(pr_l * pd_k, r_l) @ r_mat.T).reshape(
                pr_l, pd_k, r_new
            )

        retracted_cores: list[np.ndarray] = []
        for k in range(n_modes - 1):
            r_l, d_k, r_r = tt_cores[k].shape
            u, s, vt = np.linalg.svd(tt_cores[k].reshape(r_l * d_k, r_r), full_matrices=False)
            r_new = min(self.max_bond, s.shape[0])
            retracted_cores.append(
                np.ascontiguousarray(u[:, :r_new]).reshape(
                    r_l, self.out_dims[k], self.in_dims[k], r_new
                )
            )
            svt = s[:r_new, None] * vt[:r_new, :]
            _, nd_k, nr_r = tt_cores[k + 1].shape
            tt_cores[k + 1] = (svt @ tt_cores[k + 1].reshape(r_r, nd_k * nr_r)).reshape(
                r_new, nd_k, nr_r
            )
        last_rl = tt_cores[-1].shape[0]
        retracted_cores.append(
            np.ascontiguousarray(tt_cores[-1]).reshape(
                last_rl, self.out_dims[-1], self.in_dims[-1], 1
            )
        )
        self.cores = retracted_cores
        return tangent_norm

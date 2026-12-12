"""ADAPT-QNN: Gradient-screened operator pool growth with live DLA trainability telemetry."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ResourceError, ValidationError
from ..ir.dla import compute_dla
from ..ir.observables import PauliString

_PAULI_MATS = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}

_NEG_I_POWERS = np.array([1.0 + 0.0j, -1.0j, -1.0 + 0.0j, 1.0j], dtype=np.complex128)

_CPU_KERNELS_CHECKED = False
_CPU_APPLY_PAULI_ROTATION = None
_CPU_PAULI_COMM_GRAD_BATCH = None
_CPU_FUBINI_STUDY_GRAM = None


def _get_cpu_kernels():
    """Lazily resolve optional native C99 kernels once."""
    global _CPU_KERNELS_CHECKED
    global _CPU_APPLY_PAULI_ROTATION
    global _CPU_PAULI_COMM_GRAD_BATCH
    global _CPU_FUBINI_STUDY_GRAM
    if not _CPU_KERNELS_CHECKED:
        _CPU_KERNELS_CHECKED = True
        try:
            from ..sim import _cpu_kernels

            _CPU_APPLY_PAULI_ROTATION = getattr(_cpu_kernels, "apply_pauli_rotation", None)
            _CPU_PAULI_COMM_GRAD_BATCH = getattr(
                _cpu_kernels, "pauli_commutator_gradient_batch", None
            )
            _CPU_FUBINI_STUDY_GRAM = getattr(_cpu_kernels, "fubini_study_gram", None)
        except Exception:
            pass
    return _CPU_APPLY_PAULI_ROTATION, _CPU_PAULI_COMM_GRAD_BATCH, _CPU_FUBINI_STUDY_GRAM


def _pauli_to_matrix(label: str) -> np.ndarray:
    out = _PAULI_MATS[label[0]]
    for ch in label[1:]:
        out = np.kron(out, _PAULI_MATS[ch])
    return out


def _pauli_masks(label: str) -> tuple[int, int, int]:
    n = len(label)
    x_mask = z_mask = y_cnt = 0
    for q, ch in enumerate(label):
        bit = 1 << (n - 1 - q)
        if ch in ("X", "Y"):
            x_mask |= bit
        if ch in ("Z", "Y"):
            z_mask |= bit
        if ch == "Y":
            y_cnt += 1
    return x_mask, z_mask, y_cnt & 3


def _pauli_sign(pauli_string: PauliString) -> float:
    """Return +1.0 or -1.0 matching the normalized real sign of a PauliString coefficient."""
    coeff = complex(pauli_string.coefficient)
    if not (np.isfinite(coeff.real) and np.isfinite(coeff.imag)):
        raise ValidationError(
            "PoolOperator PauliString coefficient must be finite; "
            f"got {pauli_string.coefficient!r}."
        )
    if abs(coeff.imag) > 1e-12 or abs(coeff.real) <= 1e-12:
        raise ValidationError(
            f"PoolOperator PauliString coefficient must be non-zero real; "
            f"got {pauli_string.coefficient!r}."
        )
    return -1.0 if float(coeff.real) < 0.0 else 1.0


def _compile_pauli_plan(
    paulis: str, sign: float
) -> tuple[int, tuple[slice, ...], bool, tuple[int, ...], complex]:
    """Compile a matrix-free Pauli action plan (flip slices, Z-phase strides, global phase)."""
    n = len(paulis)
    flip_slices = tuple(slice(None, None, -1) if ch in ("X", "Y") else slice(None) for ch in paulis)
    has_flip = any(ch in ("X", "Y") for ch in paulis)
    z_strides = tuple(1 << (n - 1 - q) for q, ch in enumerate(paulis) if ch in ("Z", "Y"))
    y_mod = paulis.count("Y") & 3
    phase = complex(_NEG_I_POWERS[y_mod] * sign)
    return n, flip_slices, has_flip, z_strides, phase


def _get_pauli_plan(op: PoolOperator):
    plan = op.__dict__.get("_pauli_plan")
    if plan is None and op.pauli_string is not None:
        sign = _pauli_sign(op.pauli_string)
        plan = _compile_pauli_plan(op.pauli_string.paulis, sign)
        object.__setattr__(op, "_pauli_plan", plan)
    return plan


def _get_eigendecomp(op: PoolOperator) -> tuple[np.ndarray, np.ndarray]:
    """Return cached Hermitian eigendecomposition (evals, evecs) for a non-Pauli operator."""
    eig = op.__dict__.get("_eig_cache")
    if eig is None:
        mat = op.matrix
        evals, evecs = np.linalg.eigh(0.5 * (mat + mat.conj().T))
        eig = (evals, evecs)
        object.__setattr__(op, "_eig_cache", eig)
    return eig


def _apply_pauli_unscaled(plan, state: np.ndarray) -> np.ndarray:
    """Apply bit-flips and Z-signs of a Pauli string without the global phase factor."""
    n, flip_slices, has_flip, z_strides, _ = plan
    if has_flip:
        out = state.reshape((2,) * n)[flip_slices].copy().reshape(-1)
    else:
        out = np.array(state, dtype=np.complex128, copy=True)
    for stride in z_strides:
        view = out.reshape(-1, 2, stride)
        view[:, 1, :] = -view[:, 1, :]
    return out


def _apply_pool_op(op: PoolOperator, state: np.ndarray) -> np.ndarray:
    """Apply op |state> matrix-free for Pauli operators, or via matvec for dense operators."""
    if op.pauli_string is not None and state.shape[0] == (1 << len(op.pauli_string.paulis)):
        plan = _get_pauli_plan(op)
        out = _apply_pauli_unscaled(plan, state)
        phase = plan[4]
        if phase == -1.0:
            out = -out
        elif phase != 1.0:
            out *= phase
        return out
    return op.matrix @ state


def _apply_pool_exp(op: PoolOperator, angle: float, state: np.ndarray) -> np.ndarray:
    """Apply exp(-i * angle * op) |state> using matrix-free Pauli rotation or cached eigendecomp."""
    ang = float(angle)
    if ang == 0.0:
        return np.array(state, dtype=np.complex128, copy=True)
    if op.pauli_string is not None and state.shape[0] == (1 << len(op.pauli_string.paulis)):
        c_rot, _, _ = _get_cpu_kernels()
        if c_rot is not None:
            sign = _pauli_sign(op.pauli_string)
            xm, zm, ym = _pauli_masks(op.pauli_string.paulis)
            out = np.ascontiguousarray(state, dtype=np.complex128).copy()
            c_rot(out, xm, zm, ym, 2.0 * sign * ang, True)
            return out
        plan = _get_pauli_plan(op)
        out = _apply_pauli_unscaled(plan, state)
        out *= (-1.0j * math.sin(ang)) * plan[4]
        out += math.cos(ang) * state
        return out
    evals, evecs = _get_eigendecomp(op)
    phases = np.exp(-1.0j * ang * evals)
    return evecs @ (phases * (evecs.conj().T @ state))


def _apply_pool_exp_batch(op: PoolOperator, angle: float, states: np.ndarray) -> np.ndarray:
    """Apply exp(-i * angle * op) to a batch of row-major statevectors of shape (B, D)."""
    ang = float(angle)
    if ang == 0.0:
        return states.copy()
    batch_size, dim = states.shape
    if op.pauli_string is not None and dim == (1 << len(op.pauli_string.paulis)):
        plan = _get_pauli_plan(op)
        n, flip_slices, has_flip, z_strides, phase = plan
        if has_flip:
            out = states.reshape((batch_size,) + (2,) * n)[(slice(None),) + flip_slices].copy()
            out = out.reshape(batch_size, dim)
        else:
            out = states.copy()
        for stride in z_strides:
            view = out.reshape(batch_size, -1, 2, stride)
            view[:, :, 1, :] = -view[:, :, 1, :]
        out *= (-1.0j * math.sin(ang)) * phase
        out += math.cos(ang) * states
        return out
    evals, evecs = _get_eigendecomp(op)
    phases = np.exp(-1.0j * ang * evals)
    return ((states @ evecs.conj()) * phases[None, :]) @ evecs.T


def _expm_hermitian(mat: np.ndarray, angle: float) -> np.ndarray:
    """Compute exp(-i * angle * H) stably via Hermitian eigendecomposition."""
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.conj().T))
    return (evecs * np.exp(-1.0j * angle * evals)) @ evecs.conj().T


def _fwht_rows(arr: np.ndarray) -> np.ndarray:
    """In-place unnormalized Walsh-Hadamard transform along the last axis (power-of-2 length)."""
    n_rows, dim = arr.shape
    h = 1
    while h < dim:
        view = arr.reshape(n_rows, -1, 2, h)
        a = view[:, :, 0, :]
        b = view[:, :, 1, :]
        diff = a - b
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = diff
        h <<= 1
    return arr


@dataclass(frozen=True)
class PoolOperator:
    """Normalized Hermitian operator candidate for ADAPT-QNN circuit growth."""

    name: str
    matrix: np.ndarray
    weight: int
    pauli_string: PauliString | None = None

    def __getattribute__(self, item: str):
        val = object.__getattribute__(self, item)
        if item == "matrix" and val is None:
            ps = object.__getattribute__(self, "pauli_string")
            if ps is not None:
                sign = _pauli_sign(ps)
                mat = _pauli_to_matrix(ps.paulis)
                if sign < 0.0:
                    mat = -mat
                object.__setattr__(self, "matrix", mat)
                return mat
        return val


@dataclass(frozen=True)
class AdaptStepTelemetry:
    """Per-growth-step diagnostics including gradient screening and DLA trainability."""

    step: int
    selected_operator: str
    max_grad: float
    pool_grad_norm: float
    loss_before: float
    loss_after: float
    dla_dim: int
    dla_dim_delta: int
    trainability_index: float


@dataclass(frozen=True)
class AdaptQNNConfig:
    """Configuration for ADAPT-QNN operator pool growth."""

    max_depth: int = 12
    grad_tol: float = 1e-4
    grad_norm_tol: float = 1e-3
    forbid_consecutive_repeat: bool = True
    track_dla_telemetry: bool = True
    dla_dim_cap: int = 256
    reopt_steps: int = 25
    reopt_lr: float = 0.2
    use_natural_gradient: bool = False
    qng_damping: float = 1e-2

    def __post_init__(self) -> None:
        for name, val, low in (
            ("max_depth", self.max_depth, 0),
            ("dla_dim_cap", self.dla_dim_cap, 1),
            ("reopt_steps", self.reopt_steps, 0),
        ):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, np.integer))
                or int(val) < low
            ):
                raise ValidationError(f"{name} must be an integer >= {low}; got {val!r}.")
        for name, val in (("grad_tol", self.grad_tol), ("grad_norm_tol", self.grad_norm_tol)):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.integer, np.floating))
                or not np.isfinite(val)
                or float(val) < 0.0
            ):
                raise ValidationError(f"{name} must be finite and >= 0; got {val!r}.")
        for name, val in (("reopt_lr", self.reopt_lr), ("qng_damping", self.qng_damping)):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.integer, np.floating))
                or not np.isfinite(val)
                or float(val) <= 0.0
            ):
                raise ValidationError(f"{name} must be finite and > 0; got {val!r}.")


class OperatorPool:
    """Collection of normalized Hermitian pool operators (Pauli-local or commutator-generated)."""

    def __init__(self, operators: Sequence[PoolOperator]) -> None:
        cleaned: list[PoolOperator] = []
        expected_dim: int | None = None
        for op in operators:
            mat = np.asarray(op.matrix, dtype=np.complex128)
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 1:
                raise ValidationError(
                    f"PoolOperator {op.name!r} matrix must be non-empty square 2D; got {mat.shape}."
                )
            if not np.all(np.isfinite(mat)):
                raise ValidationError(f"PoolOperator {op.name!r} matrix contains NaN or Inf.")
            if expected_dim is None:
                expected_dim = mat.shape[0]
            elif mat.shape[0] != expected_dim:
                raise ValidationError(
                    f"PoolOperator {op.name!r} dimension {mat.shape[0]} != {expected_dim}."
                )
            h = 0.5 * (mat + mat.conj().T)
            norm = float(np.max(np.abs(np.linalg.eigvalsh(h))))
            if norm < 1e-12:
                continue
            if op.pauli_string is not None:
                _pauli_sign(op.pauli_string)
            cleaned.append(PoolOperator(op.name, h / norm, op.weight, op.pauli_string))
        if not cleaned:
            raise ValidationError(
                "OperatorPool must contain at least one non-zero Hermitian operator."
            )
        self.operators = tuple(cleaned)
        self._dim = int(expected_dim)
        self._all_pauli = all(
            op.pauli_string is not None and (1 << len(op.pauli_string.paulis)) == self._dim
            for op in self.operators
        )

    @classmethod
    def _from_pauli_ops(cls, operators: Sequence[PoolOperator], dim: int) -> OperatorPool:
        obj = cls.__new__(cls)
        obj.operators = tuple(operators)
        obj._dim = int(dim)
        obj._all_pauli = True
        return obj

    def __len__(self) -> int:
        return len(self.operators)

    @classmethod
    def pauli_local(cls, n_qubits: int, *, max_weight: int = 2) -> OperatorPool:
        """Build k-local Pauli operator pool up to max_weight (excluding identity)."""
        if (
            isinstance(n_qubits, (bool, np.bool_))
            or not isinstance(n_qubits, (int, np.integer))
            or int(n_qubits) < 1
        ):
            raise ValidationError(f"n_qubits must be an integer >= 1; got {n_qubits!r}.")
        n_q = int(n_qubits)
        if (
            isinstance(max_weight, (bool, np.bool_))
            or not isinstance(max_weight, (int, np.integer))
            or int(max_weight) < 1
            or int(max_weight) > n_q
        ):
            raise ValidationError(
                f"max_weight must be an integer in [1, {n_q}]; got {max_weight!r}."
            )
        max_w = min(int(max_weight), n_q)
        ops: list[PoolOperator] = []
        for weight in range(1, max_w + 1):
            for sites in itertools.combinations(range(n_q), weight):
                for axes in itertools.product(("X", "Y", "Z"), repeat=weight):
                    chars = ["I"] * n_q
                    for site, ax in zip(sites, axes, strict=False):
                        chars[site] = ax
                    lbl = "".join(chars)
                    ops.append(PoolOperator(lbl, None, weight, PauliString(lbl)))
        return cls._from_pauli_ops(ops, 1 << n_q)


class AdaptQNNBuilder:
    """ADAPT-QNN dynamic circuit growth via exact zero-point gradient screening.

    Scores every candidate A_k in O(1) matvec via:
        g_k = dL/dtheta_k |_{theta_k=0} = 2 * Im <H_eff psi | A_k | psi>
    appends the highest-|g_k| operator at theta_{m+1} = 0 (identity initialization),
    re-optimizes all angles jointly, and tracks live DLA dimension & trainability.
    """

    def __init__(self, pool: OperatorPool, config: AdaptQNNConfig | None = None) -> None:
        self.pool = pool
        self.config = config or AdaptQNNConfig()
        self._ansatz: list[PoolOperator] = []
        self._params: np.ndarray = np.zeros(0, dtype=np.float64)
        self._last_dla_dim: int = 0

    @property
    def ansatz_operators(self) -> tuple[PoolOperator, ...]:
        return tuple(self._ansatz)

    @property
    def parameters(self) -> np.ndarray:
        return self._params.copy()

    def _pool_dim(self) -> int:
        dim = getattr(self.pool, "_dim", None)
        if dim is not None:
            return int(dim)
        return int(self.pool.operators[0].matrix.shape[0])

    def _validate_state(self, psi: np.ndarray, name: str = "psi_0") -> np.ndarray:
        arr = np.asarray(psi, dtype=np.complex128)
        dim = self._pool_dim()
        if arr.ndim != 1 or arr.shape[0] != dim:
            raise ValidationError(f"{name} must be 1D of length {dim}; got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValidationError(f"{name} contains NaN or Inf.")
        return arr

    def _forward_states(self, psi_0: np.ndarray, thetas: np.ndarray) -> list[np.ndarray]:
        states = [np.array(psi_0, dtype=np.complex128, copy=True)]
        for op, th in zip(self._ansatz, thetas, strict=False):
            states.append(_apply_pool_exp(op, float(th), states[-1]))
        return states

    def statevector(self, psi_0: np.ndarray, params: np.ndarray | None = None) -> np.ndarray:
        psi = self._validate_state(psi_0, "psi_0").copy()
        if params is None:
            thetas = self._params
        else:
            thetas = np.asarray(params, dtype=np.float64).reshape(-1)
            if thetas.shape[0] != len(self._ansatz):
                raise ValidationError(
                    f"Expected {len(self._ansatz)} parameters; got {thetas.shape[0]}."
                )
            if not np.all(np.isfinite(thetas)):
                raise ValidationError("params contains NaN or Inf.")
        for op, th in zip(self._ansatz, thetas, strict=False):
            psi = _apply_pool_exp(op, float(th), psi)
        return psi

    def _get_fwht_cache(self, dim: int):
        cache = getattr(self.pool, "_fwht_screen_cache", None)
        if cache is None:
            ops = self.pool.operators
            parsed = [_pauli_masks(op.pauli_string.paulis) for op in ops]
            signs = np.asarray([_pauli_sign(op.pauli_string) for op in ops], dtype=np.float64)
            x_masks = np.asarray([m[0] for m in parsed], dtype=np.intp)
            z_masks = np.asarray([m[1] for m in parsed], dtype=np.intp)
            y_mods = np.asarray([m[2] for m in parsed], dtype=np.uint8)
            signed_phases = _NEG_I_POWERS[y_mods] * signs
            uniq_x, inv_x = np.unique(x_masks, return_inverse=True)
            idx = np.arange(dim, dtype=np.intp)
            perm = idx[None, :] ^ uniq_x[:, None] if uniq_x.shape[0] * dim <= 262144 else None
            cache = (uniq_x, inv_x, z_masks, signed_phases, idx, perm)
            self.pool._fwht_screen_cache = cache
        return cache

    def _get_dense_stack_cache(self) -> np.ndarray | None:
        cache = getattr(self.pool, "_dense_stack_cache", None)
        if cache is None:
            ops = self.pool.operators
            dim = self._pool_dim()
            if len(ops) * dim * dim <= 4_194_304:
                stacked = np.ascontiguousarray(
                    np.stack([op.matrix for op in ops], axis=0), dtype=np.complex128
                )
                cache = stacked.reshape(len(ops) * dim, dim)
                self.pool._dense_stack_cache = cache
        return cache

    def screen_pool(
        self,
        psi: np.ndarray,
        h_eff: np.ndarray,
        *,
        exclude_names: Sequence[str] = (),
    ) -> tuple[PoolOperator, np.ndarray]:
        """Score all pool operators in a single |chi> = H_eff |psi> matvec."""
        psi_v = self._validate_state(psi, "psi")
        h_mat = np.asarray(h_eff, dtype=np.complex128)
        dim = psi_v.shape[0]
        if h_mat.shape != (dim, dim) or not np.all(np.isfinite(h_mat)):
            raise ValidationError(
                f"h_eff must be a finite ({dim}, {dim}) matrix; got {h_mat.shape}."
            )
        psi = psi_v
        chi = h_mat @ psi
        n_ops = len(self.pool)
        grads = np.empty(n_ops, dtype=np.float64)
        excl = set(exclude_names)

        all_pauli = getattr(self.pool, "_all_pauli", None)
        if all_pauli is None:
            all_pauli = all(
                op.pauli_string is not None and (1 << len(op.pauli_string.paulis)) == dim
                for op in self.pool.operators
            )
            self.pool._all_pauli = all_pauli

        _, c_comm, _ = _get_cpu_kernels()
        if all_pauli and c_comm is not None:
            masks_cache = getattr(self.pool, "_pauli_masks_cache", None)
            if masks_cache is None:
                parsed = [_pauli_masks(op.pauli_string.paulis) for op in self.pool.operators]
                signs = np.asarray(
                    [_pauli_sign(op.pauli_string) for op in self.pool.operators],
                    dtype=np.float64,
                )
                masks_cache = (
                    np.asarray([m[0] for m in parsed], dtype=np.uint64),
                    np.asarray([m[1] for m in parsed], dtype=np.uint64),
                    np.asarray([m[2] for m in parsed], dtype=np.uint32),
                    signs,
                )
                self.pool._pauli_masks_cache = masks_cache
            c_comm(
                np.ascontiguousarray(chi, dtype=np.complex128),
                np.ascontiguousarray(psi, dtype=np.complex128),
                masks_cache[0],
                masks_cache[1],
                masks_cache[2],
                grads,
                True,
            )
            grads *= masks_cache[3]
            grads[np.abs(grads) < 1e-14] = 0.0
        elif all_pauli:
            uniq_x, inv_x, z_masks, signed_phases, idx, perm = self._get_fwht_cache(dim)
            chi_conj = chi.conj()
            if perm is not None:
                w = chi_conj[None, :] * psi[perm]
                _fwht_rows(w)
                inners = w[inv_x, z_masks]
            else:
                n_uniq = uniq_x.shape[0]
                chunk = max(1, 262144 // max(1, dim))
                inners = np.empty(n_ops, dtype=np.complex128)
                for start in range(0, n_uniq, chunk):
                    end = min(n_uniq, start + chunk)
                    ux = uniq_x[start:end]
                    w = chi_conj[None, :] * psi[idx[None, :] ^ ux[:, None]]
                    _fwht_rows(w)
                    mask = (inv_x >= start) & (inv_x < end)
                    inners[mask] = w[inv_x[mask] - start, z_masks[mask]]
            grads = 2.0 * np.imag(inners * signed_phases)
            grads[np.abs(grads) < 1e-14] = 0.0
        else:
            stacked_flat = self._get_dense_stack_cache()
            if stacked_flat is not None:
                applied = (stacked_flat @ psi).reshape(n_ops, dim)
                inners = applied @ chi.conj()
                grads = 2.0 * np.imag(inners)
                grads[np.abs(grads) < 1e-14] = 0.0
            else:
                for idx_op, op in enumerate(self.pool.operators):
                    g = float(2.0 * np.imag(np.vdot(chi, _apply_pool_op(op, psi))))
                    grads[idx_op] = 0.0 if abs(g) < 1e-14 else g

        masked = np.abs(grads).copy()
        if excl:
            for idx_op, op in enumerate(self.pool.operators):
                if op.name in excl:
                    masked[idx_op] = -1.0
        best_idx = int(np.argmax(masked))
        if masked[best_idx] < 0.0:
            # All operators were excluded
            best_idx = int(np.argmax(np.abs(grads)))
        return self.pool.operators[best_idx], grads

    def _reoptimize(
        self,
        psi_0: np.ndarray,
        loss_and_h_eff_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> tuple[np.ndarray, float]:
        """Exact reverse-mode gradient descent over all current ansatz parameters."""
        thetas = self._params.copy()
        best_thetas = thetas.copy()
        states = self._forward_states(psi_0, thetas)
        loss_val, h_eff = loss_and_h_eff_fn(states[-1])
        best_loss = float(loss_val)
        lr = self.config.reopt_lr

        if self.config.reopt_steps == 0:
            return best_thetas, best_loss

        if not np.isfinite(loss_val) or not np.all(np.isfinite(h_eff)):
            raise ValidationError("loss_and_h_eff_fn returned NaN or Inf.")

        _, _, fs_fn = _get_cpu_kernels()
        m_ops = len(self._ansatz)
        need_grad = True
        step_dir = np.zeros_like(thetas)

        for _ in range(self.config.reopt_steps):
            if need_grad:
                # Adjoint backward pass
                lam = h_eff @ states[-1]
                grad = np.zeros_like(thetas)
                for k in range(m_ops - 1, -1, -1):
                    op = self._ansatz[k]
                    grad[k] = float(2.0 * np.imag(np.vdot(lam, _apply_pool_op(op, states[k + 1]))))
                    lam = _apply_pool_exp(op, -float(thetas[k]), lam)
                if float(np.linalg.norm(grad)) < 1e-9:
                    break
                step_dir = grad
                if self.config.use_natural_gradient and m_ops > 0:
                    psi_f = states[-1]
                    dpsi = np.empty((m_ops, psi_f.shape[0]), dtype=np.complex128)
                    # Propagate exact tangent vectors |d_k psi> = U_m ... U_{k+1} (-i A_k)
                    # |psi_{k+1}>
                    for k in range(m_ops):
                        if k > 0:
                            dpsi[:k] = _apply_pool_exp_batch(
                                self._ansatz[k], float(thetas[k]), dpsi[:k]
                            )
                        dpsi[k] = -1.0j * _apply_pool_op(self._ansatz[k], states[k + 1])
                    if fs_fn is not None:
                        metric = np.empty((m_ops, m_ops), dtype=np.float64)
                        fs_fn(
                            np.ascontiguousarray(psi_f),
                            np.ascontiguousarray(dpsi),
                            metric,
                            True,
                        )
                    else:
                        ov = dpsi @ psi_f.conj()
                        metric = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))
                        metric = 0.5 * (metric + metric.T)
                    reg = metric + float(self.config.qng_damping) * np.eye(m_ops, dtype=np.float64)
                    step_dir = np.linalg.solve(reg, grad)
                need_grad = False

            cand = thetas - lr * step_dir
            cand_states = self._forward_states(psi_0, cand)
            cand_loss, cand_h_eff = loss_and_h_eff_fn(cand_states[-1])
            if cand_loss <= loss_val + 1e-12:
                thetas = cand
                states = cand_states
                loss_val = cand_loss
                h_eff = cand_h_eff
                if not np.isfinite(loss_val) or not np.all(np.isfinite(h_eff)):
                    raise ValidationError("loss_and_h_eff_fn returned NaN or Inf.")
                if cand_loss < best_loss:
                    best_loss = float(cand_loss)
                    best_thetas = cand.copy()
                need_grad = True
            else:
                lr *= 0.5
        return best_thetas, float(best_loss)

    def fit(
        self,
        psi_0: np.ndarray,
        loss_and_h_eff_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> list[AdaptStepTelemetry]:
        """Iteratively grow and optimize the ADAPT-QNN ansatz until convergence or max_depth."""
        history: list[AdaptStepTelemetry] = []
        for step in range(self.config.max_depth):
            psi = self.statevector(psi_0)
            loss_before, h_eff = loss_and_h_eff_fn(psi)
            excl = (
                (self._ansatz[-1].name,)
                if (self.config.forbid_consecutive_repeat and self._ansatz)
                else ()
            )
            chosen, grads = self.screen_pool(psi, h_eff, exclude_names=excl)
            elig_grads = np.array(
                [
                    g
                    for op, g in zip(self.pool.operators, grads, strict=False)
                    if op.name not in excl
                ],
                dtype=np.float64,
            )
            if elig_grads.size == 0:
                break
            max_g = float(np.max(np.abs(elig_grads)))
            norm_g = float(np.linalg.norm(elig_grads))
            if max_g < self.config.grad_tol or norm_g < self.config.grad_norm_tol:
                break

            # Identity-preserving growth: append chosen operator with theta = 0.0
            self._ansatz.append(chosen)
            self._params = np.append(self._params, 0.0)
            new_params, loss_after = self._reoptimize(psi_0, loss_and_h_eff_fn)
            self._params = new_params

            dla_dim = self._last_dla_dim
            dla_delta = 0
            trainability = 1.0
            if self.config.track_dla_telemetry and all(
                op.pauli_string is not None for op in self._ansatz
            ):
                try:
                    rep = compute_dla(
                        [op.pauli_string for op in self._ansatz if op.pauli_string is not None],
                        max_dim=self.config.dla_dim_cap,
                    )
                    dla_dim = rep.dim
                    dla_delta = dla_dim - self._last_dla_dim
                    self._last_dla_dim = dla_dim
                    trainability = 1.0 / max(1, dla_dim)
                except (ResourceError, ValidationError):
                    dla_dim = self.config.dla_dim_cap
                    trainability = 1.0 / max(1, dla_dim)

            history.append(
                AdaptStepTelemetry(
                    step=step,
                    selected_operator=chosen.name,
                    max_grad=max_g,
                    pool_grad_norm=norm_g,
                    loss_before=float(loss_before),
                    loss_after=float(loss_after),
                    dla_dim=dla_dim,
                    dla_dim_delta=dla_delta,
                    trainability_index=float(trainability),
                )
            )
        return history

    def export_circuit(
        self,
        *,
        parameter_prefix: str = "theta",
        bind_parameters: bool = True,
    ):
        """Compile the grown Pauli-operator ADAPT-QNN ansatz into an executable OpenQML Circuit.

        Decomposes each Pauli exponential exp(-i * theta_k * P_k) into native
        {H, S, Sdg, CX, RZ(2 * theta_k)} Pauli gadgets so the grown ansatz can run
        directly on MPS, GPU, PyTorch, JAX, or export to OpenQASM 3.0.
        """
        from ..ir.core import Circuit
        from ..ir.parameters import Parameter

        if not self._ansatz:
            dim = self._pool_dim()
            if dim < 2 or (dim & (dim - 1)) != 0:
                raise ValidationError(
                    "export_circuit requires operator dimension to be a power of 2 >= 2; "
                    f"got {dim}."
                )
            n_q = dim.bit_length() - 1
            return Circuit(n_q)
        if any(op.pauli_string is None for op in self._ansatz):
            raise ValidationError(
                "export_circuit requires all grown operators to carry a PauliString."
            )
        n_q = len(self._ansatz[0].pauli_string.paulis)
        circ = Circuit(n_q)
        for idx, (op, th) in enumerate(zip(self._ansatz, self._params, strict=False)):
            paulis = op.pauli_string.paulis
            active = [q for q, ch in enumerate(paulis) if ch != "I"]
            if not active:
                continue
            # Basis rotation into Z-basis
            for q in active:
                if paulis[q] == "X":
                    circ = circ.h(q)
                elif paulis[q] == "Y":
                    circ = circ.sdg(q).h(q)
            # CNOT ladder
            for a, b in zip(active[:-1], active[1:], strict=False):
                circ = circ.cx(a, b)
            sign = _pauli_sign(op.pauli_string)
            angle = (
                float(2.0 * sign * th)
                if bind_parameters
                else ((2.0 * sign) * Parameter(f"{parameter_prefix}_{idx}"))
            )
            circ = circ.rz(angle, active[-1])
            # Uncompute CNOT ladder
            for a, b in reversed(list(zip(active[:-1], active[1:], strict=False))):
                circ = circ.cx(a, b)
            # Uncompute basis rotation
            for q in active:
                if paulis[q] == "X":
                    circ = circ.h(q)
                elif paulis[q] == "Y":
                    circ = circ.h(q).s(q)
        return circ


__all__ = [
    "AdaptQNNBuilder",
    "AdaptQNNConfig",
    "AdaptStepTelemetry",
    "OperatorPool",
    "PoolOperator",
]

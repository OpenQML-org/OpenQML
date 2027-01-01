"""Locally purified density operators with canonical, budgeted tensor-network updates."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..sim._mps import (
    _apply_1q_site,
    _contract_2q_block,
    _mps_qr,
    _svd_gesdd,
    _validate_mps_truncation_params,
    mps_factorization_device,
)
from ..sim._mps_trajectory import MPSTrajectory, dense_fits
from ..sim.dense import _FIXED
from ..sim.tensor_train import TensorTrainOperator, TensorTrainState, _operator_moments
from ._state_workspace import budget_bytes, require_bytes, state_bytes


class LPDOState:
    """Purification of a qubit density operator as cores (left, 2, environment, right).

    Physical gates and CPTP channels preserve positivity. Bond/environment caps
    are optional; all growth is subject to the workspace budget. If a per-split
    tolerance is specified, a cap or taper cannot silently exceed it. The
    cumulative loss is a local-purification diagnostic, not a global error bound.
    Treat the exposed tensors as read-only; updates maintain canonical form.
    """

    def __init__(
        self,
        num_qubits: int,
        chi_max: int | None = None,
        kappa_max: int | None = None,
        *,
        max_discarded_weight: float | None = None,
        max_memory_mb: float | None = None,
        factorization_device: str = "cpu",
    ) -> None:
        self.num_qubits = integer(num_qubits, "num_qubits", 1)
        self.chi_max = None if chi_max is None else integer(chi_max, "chi_max", 1)
        self.kappa_max = None if kappa_max is None else integer(kappa_max, "kappa_max", 1)
        _, self.max_discarded_weight = _validate_mps_truncation_params(1, max_discarded_weight)
        self._budget = budget_bytes(max_memory_mb)
        require_bytes(1024 * self.num_qubits, self._budget, "LPDO site storage")
        self.factorization_device = factorization_device
        self.tensors = [
            np.array([[[[1.0]], [[0.0]]]], dtype=np.complex128) for _ in range(self.num_qubits)
        ]
        self._center = 0
        self.discarded_weight = 0.0
        self.max_step_discarded_weight = 0.0

    @classmethod
    def maximally_mixed(cls, num_qubits: int, **options) -> LPDOState:
        """Prepare I / 2**n with a product purification and no global matrix."""
        obj = cls(num_qubits, **options)
        if obj.kappa_max is not None and obj.kappa_max < 2:
            raise ValidationError("A maximally mixed site needs purification rank two.")
        core = (np.eye(2, dtype=complex) / math.sqrt(2)).reshape(1, 2, 2, 1)
        obj.tensors = [core.copy() for _ in range(obj.num_qubits)]
        return obj

    @classmethod
    def from_mps(cls, state: TensorTrainState, **options) -> LPDOState:
        """Lift a pure tensor train to a density operator without expanding its amplitudes."""
        if not isinstance(state, TensorTrainState):
            raise ValidationError("LPDO initialization requires a TensorTrainState.")
        obj = cls(state.n_sites, **options)
        with mps_factorization_device(obj.factorization_device):
            pure = MPSTrajectory(
                state.n_sites,
                obj._budget,
                initial=state,
                max_bond_dimension=obj.chi_max,
                max_discarded_weight=obj.max_discarded_weight,
            )
        obj.tensors = [a[:, :, None, :] for a in pure.sites]
        return obj

    def _wires(self, wires: Sequence[int]) -> tuple[int, ...]:
        values = tuple(integer(q, "wire", 0) for q in wires)
        if not values or len(set(values)) != len(values) or max(values) >= self.num_qubits:
            raise ValidationError("Supply distinct wires within the LPDO register.")
        return values

    def _admit(self, sites, workspace: int) -> None:
        # The old cores remain alive until a complete operation commits. Counting
        # them again is conservative even when unmodified cores are shared.
        require_bytes(
            state_bytes(self.tensors) + state_bytes(sites) + workspace,
            self._budget,
            "LPDO contraction and factorization",
        )

    def _move(self, sites, center, target):
        if center == target:
            return target
        step = 1 if center < target else -1
        for q in range(center, target, step):
            a = sites[q]
            b = sites[q + step]
            left_dim, d, k, r = a.shape
            self._admit(sites, 64 * (a.nbytes + b.nbytes))
            if step > 0:
                u, h = _mps_qr(a.reshape(left_dim * d * k, r))
                rank = u.shape[1]
                sites[q] = np.ascontiguousarray(u).reshape(left_dim, d, k, rank)
                sites[q + 1] = (h @ b.reshape(r, -1)).reshape(rank, *b.shape[1:])
            else:
                u, h = _mps_qr(a.reshape(left_dim, d * k * r).T)
                rank = u.shape[1]
                sites[q] = np.ascontiguousarray(u.T).reshape(rank, d, k, r)
                sites[q - 1] = (b.reshape(-1, left_dim) @ h.T).reshape(*b.shape[:-1], rank)
        return target

    def _singular_values(self, singular, cap, taper_p=0.0):
        weights = singular**2
        total = float(weights.sum())
        if total <= 0 or not np.isfinite(total):
            raise NumericalError("LPDO factorization has invalid purification norm.")
        tail = np.cumsum(weights[::-1])
        threshold = 0.0 if self.max_discarded_weight is None else self.max_discarded_weight
        drop = int(tail.searchsorted(threshold * total, side="right"))
        rank = max(1, len(singular) - drop)
        if cap is not None:
            rank = min(rank, cap)
        keep = singular[:rank].copy()
        loss = float(tail[len(singular) - rank - 1] / total) if rank < len(singular) else 0.0
        if taper_p > 0 and rank > 1:
            keep *= 1.0 - (np.arange(rank, dtype=float) / rank) ** taper_p
            # Overlap of the normalized original and tapered purification.
            loss = max(
                loss, 1.0 - float(np.dot(singular[:rank], keep) ** 2 / (total * np.dot(keep, keep)))
            )
        loss = max(0.0, min(1.0, loss))
        if self.max_discarded_weight is not None and (
            loss > self.max_discarded_weight + 16 * np.finfo(float).eps
        ):
            raise ResourceError("LPDO rank cap or taper exceeds the discarded-weight limit.")
        return keep / np.linalg.norm(keep), rank, loss

    def _split(self, sites, q, block, left_shape, right_shape, taper_p):
        # The two-site center has normalized left/right environments.
        rows, cols = block.shape
        self._admit(sites, 512 * rows * cols)
        u, s, vh = _svd_gesdd(block)
        keep, rank, loss = self._singular_values(s, self.chi_max, taper_p)
        left_dim, ka = left_shape
        kb, r = right_shape
        sites[q] = np.ascontiguousarray(
            u[:, :rank].reshape(left_dim, ka, 2, rank).transpose(0, 2, 1, 3)
        )
        sites[q + 1] = np.ascontiguousarray((keep[:, None] * vh[:rank]).reshape(rank, 2, kb, r))
        return q + 1, loss

    def _compress_site(self, sites, center, q):
        center = self._move(sites, center, q)
        a = sites[q]
        left_dim, d, k, r = a.shape
        if k == 1:
            return center, 0.0
        self._admit(sites, 512 * a.size)
        mat = np.ascontiguousarray(a.transpose(0, 1, 3, 2)).reshape(left_dim * d * r, k)
        u, s, _ = _svd_gesdd(mat)
        keep, rank, loss = self._singular_values(s, self.kappa_max)
        sites[q] = np.ascontiguousarray(
            (u[:, :rank] * keep).reshape(left_dim, d, r, rank).transpose(0, 1, 3, 2)
        )
        return center, loss

    def _pair(self, sites, center, q, operators, taper_p=0.0):
        center = self._move(sites, center, q)
        a, b = sites[q : q + 2]
        left_dim, _, ka, m = a.shape
        _, _, kb, r = b.shape
        nk = len(operators)
        rows, cols = 2 * left_dim * ka, 2 * kb * r
        self._admit(sites, 512 * rows * cols * nk + 64 * (a.nbytes + b.nbytes))
        left = np.ascontiguousarray(a.transpose(0, 2, 1, 3)).reshape(left_dim * ka, 2, m)
        right = b.reshape(m, 2, kb * r)
        # Bundle the channel's environment on the smaller side of the split.
        if nk == 1:
            mat = _contract_2q_block(left, right, operators[0])
            center, loss = self._split(sites, q, mat, (left_dim, ka), (kb, r), taper_p)
            return center, [loss]
        stack = np.empty((nk, left_dim, ka, 2, 2, kb, r), dtype=complex)
        for i, operator in enumerate(operators):
            stack[i] = _contract_2q_block(left, right, operator).reshape(left_dim, ka, 2, 2, kb, r)
        if rows <= cols:
            mat = np.ascontiguousarray(stack.transpose(1, 2, 0, 3, 4, 5, 6)).reshape(
                rows * nk, cols
            )
            center, loss1 = self._split(sites, q, mat, (left_dim, ka * nk), (kb, r), 0.0)
            center, loss2 = self._compress_site(sites, center, q)
        else:
            mat = np.ascontiguousarray(stack.transpose(1, 2, 3, 4, 5, 0, 6)).reshape(
                rows, cols * nk
            )
            center, loss1 = self._split(sites, q, mat, (left_dim, ka), (kb * nk, r), 0.0)
            center, loss2 = self._compress_site(sites, center, q + 1)
        return center, [loss1, loss2]

    def _block(self, sites, center, first, width, operators, taper_p=0.0):
        """Contract only the selected consecutive block and split its purification."""
        center = self._move(sites, center, first)
        kernel = get_compute_kernel()
        block = sites[first]
        env_dims = [block.shape[2]]
        for site in sites[first + 1 : first + width]:
            left, physical, env, _ = block.shape
            _, d, k, right = site.shape
            self._admit(
                sites, 128 * (block.size + site.size + left * physical * d * env * k * right)
            )
            # Keep physical and purification indices in separate packed axes.
            block = kernel.tensordot(block, site, axes=1).transpose(0, 1, 3, 2, 4, 5)
            block = np.ascontiguousarray(block).reshape(left, physical * d, env * k, right)
            env_dims.append(k)

        left, dim, env, right = block.shape
        nk = len(operators)
        self._admit(sites, 512 * block.size * nk + 128 * operators.size)
        physical = np.ascontiguousarray(block.transpose(1, 0, 2, 3)).reshape(dim, -1)
        evolved = kernel.matmul(operators, physical).reshape(
            (nk,) + (2,) * width + (left,) + tuple(env_dims) + (right,)
        )
        # Attach the new Kraus environment to the last site. This retains all
        # correlations, including those with untouched sites and earlier noise.
        axes = [width + 1]
        for i in range(width):
            axes.extend((i + 1, width + 2 + i))
        axes.extend((0, 2 * width + 2))
        residual = np.ascontiguousarray(evolved.transpose(axes))
        env_dims[-1] *= nk
        del evolved, physical, block

        losses = []
        rank = left
        for i, k in enumerate(env_dims[:-1]):
            rows = rank * 2 * k
            mat = residual.reshape(rows, -1)
            self._admit(sites, 512 * mat.size)
            u, singular, vh = _svd_gesdd(mat)
            keep, new_rank, loss = self._singular_values(singular, self.chi_max, taper_p)
            sites[first + i] = np.ascontiguousarray(u[:, :new_rank]).reshape(rank, 2, k, new_rank)
            residual = np.ascontiguousarray(keep[:, None] * vh[:new_rank])
            rank = new_rank
            losses.append(loss)
            del mat, u, singular, vh, keep
        center = first + width - 1
        sites[center] = residual.reshape(rank, 2, env_dims[-1], right)
        if nk > 1:
            center, loss = self._compress_site(sites, center, center)
            losses.append(loss)
        return center, losses

    def _local_channel(self, sites, center, q, operators):
        center = self._move(sites, center, q)
        a = sites[q]
        left_dim, d, k, r = a.shape
        nk = len(operators)
        self._admit(sites, 512 * a.size * nk)
        new = np.empty((left_dim, d, k, nk, r), dtype=complex)
        for i, operator in enumerate(operators):
            new[:, :, :, i, :] = _apply_1q_site(
                a.reshape(left_dim, d, k * r), operator, in_place=False
            ).reshape(left_dim, d, k, r)
        sites[q] = new.reshape(left_dim, d, k * nk, r)
        return self._compress_site(sites, center, q)

    def _apply(self, wires, operators, *, channel, taper_p=0.0):
        sites, center = list(self.tensors), self._center
        losses = []
        with mps_factorization_device(self.factorization_device):
            if len(wires) == 1:
                q = wires[0]
                if channel:
                    center, loss = self._local_channel(sites, center, q, operators)
                    losses.append(loss)
                else:
                    a = sites[q]
                    self._admit(sites, 64 * a.nbytes)
                    left_dim, d, k, r = a.shape
                    sites[q] = _apply_1q_site(
                        a.reshape(left_dim, d, k * r), operators[0], in_place=False
                    ).reshape(a.shape)
            elif len(wires) == 2:
                a, b = sorted(wires)
                if wires[0] != a:
                    operators = (
                        operators.reshape(-1, 2, 2, 2, 2).transpose(0, 2, 1, 4, 3).reshape(-1, 4, 4)
                    )
                swap = _FIXED["swap"][None, :, :]
                for q in range(b - 1, a, -1):
                    center, loss = self._pair(sites, center, q, swap)
                    losses.extend(loss)
                center, loss = self._pair(sites, center, a, operators, taper_p)
                losses.extend(loss)
                for q in range(a + 1, b):
                    center, loss = self._pair(sites, center, q, swap)
                    losses.extend(loss)
            else:
                # Gather sites into the caller's basis order by physical SWAPs.
                # Restore the original positions after the local block update.
                first = min(wires)
                positions = list(range(self.num_qubits))
                inverse = positions.copy()
                swaps = []
                swap = _FIXED["swap"][None, :, :]
                for target, wire in enumerate(wires, start=first):
                    for q in range(inverse[wire] - 1, target - 1, -1):
                        center, loss = self._pair(sites, center, q, swap)
                        losses.extend(loss)
                        a, b = positions[q], positions[q + 1]
                        positions[q], positions[q + 1] = b, a
                        inverse[a], inverse[b] = q + 1, q
                        swaps.append(q)
                center, loss = self._block(sites, center, first, len(wires), operators, taper_p)
                losses.extend(loss)
                for q in reversed(swaps):
                    center, loss = self._pair(sites, center, q, swap)
                    losses.extend(loss)
        # All updates are functional. A failed admission leaves the state untouched.
        self.tensors, self._center = sites, center
        self.discarded_weight += sum(losses)
        self.max_step_discarded_weight = max(self.max_step_discarded_weight, *losses, 0.0)

    def apply_unitary(self, wires: Sequence[int], matrix: np.ndarray, *, taper_p=0.0) -> None:
        """Apply a local unitary on ordered, possibly nonadjacent wires."""
        wires = self._wires(wires)
        dim = 1 << len(wires)
        if np.shape(matrix) != (dim, dim):
            raise ValidationError("LPDO gate must match the wire dimension.")
        self._admit(self.tensors, 128 * dim * dim)
        u = np.asarray(matrix, dtype=complex)
        taper = float(taper_p)
        if not np.isfinite(u).all() or not np.allclose(
            u.conj().T @ u, np.eye(dim), atol=1e-10, rtol=0
        ):
            raise ValidationError("LPDO gate must be a finite unitary of the wire dimension.")
        if not math.isfinite(taper) or taper < 0 or (len(wires) == 1 and taper != 0):
            raise ValidationError(
                "Taper must be finite, nonnegative, and used on a multiwire gate."
            )
        self._apply(wires, u[None, :, :], channel=False, taper_p=taper)

    def apply_kraus(self, wires: Sequence[int], kraus_ops) -> None:
        """Apply an arbitrary-rank trace-preserving Kraus channel on ordered wires."""
        wires = self._wires(wires)
        dim = 1 << len(wires)
        shape = np.shape(kraus_ops)
        if len(shape) != 3 or shape[0] < 1 or shape[1:] != (dim, dim):
            raise ValidationError("Kraus operators must have shape (rank, dim, dim).")
        self._admit(self.tensors, 128 * math.prod(shape))
        operators = np.asarray(kraus_ops, dtype=complex)
        if not np.isfinite(operators).all() or not np.allclose(
            np.einsum("kij,kil->jl", operators.conj(), operators),
            np.eye(dim),
            atol=1e-10,
            rtol=0,
        ):
            raise ValidationError("Kraus operators must define a finite trace-preserving channel.")
        self._apply(wires, operators, channel=True)

    def apply_gate_1q(self, site: int, u_1q: np.ndarray) -> None:
        self.apply_unitary((site,), u_1q)

    def apply_kraus_1q(self, site: int, kraus_ops) -> None:
        self.apply_kraus((site,), kraus_ops)

    def apply_gate_2q(self, site: int, u_2q: np.ndarray, *, taper_p=0.0) -> None:
        q = integer(site, "site", 0)
        self.apply_unitary((q, q + 1), u_2q, taper_p=taper_p)

    def apply_kraus_2q(self, site: int, kraus_ops) -> None:
        q = integer(site, "site", 0)
        self.apply_kraus((q, q + 1), kraus_ops)

    @staticmethod
    def _transfer(env, a):
        return np.einsum("ab,apr,bps->rs", env, a, a.conj(), optimize=True)

    def _readout_workspace(self, *, environments=False):
        resident = state_bytes(self.tensors)
        peak = max(128 * (a.size + a.shape[0] ** 2 + a.shape[-1] ** 2) for a in self.tensors)
        storage = sum(16 * a.shape[0] ** 2 + 128 for a in self.tensors) if environments else 0
        require_bytes(resident + peak + storage, self._budget, "LPDO readout")

    def trace(self) -> float:
        """Contract the actual trace of the represented mixed state."""
        self._readout_workspace()
        env = np.ones((1, 1), dtype=complex)
        for a in self.tensors:
            env = self._transfer(env, a.reshape(a.shape[0], -1, a.shape[-1]))
        return float(env[0, 0].real)

    def born_probability(self, bitstring: Sequence[int]) -> float:
        """Compute Born probability for a complete physical register assignment."""
        if len(bitstring) != self.num_qubits:
            raise ValidationError("Born probability needs one bit per LPDO site.")
        self._readout_workspace()
        env = np.ones((1, 1), dtype=complex)
        for a, bit in zip(self.tensors, bitstring, strict=True):
            bit = integer(bit, "measurement bit", 0)
            if bit > 1:
                raise ValidationError("Measurement outcomes must be binary.")
            env = self._transfer(env, a[:, bit, :, :])
        return max(0.0, float(env[0, 0].real))

    def marginal_probability(self, wires: Sequence[int], bits: Sequence[int]) -> float:
        """Contract one computational-basis outcome without a reduced density matrix."""
        values = self._wires(wires)
        outcome = tuple(integer(bit, "measurement bit", 0) for bit in bits)
        if len(outcome) != len(values) or any(bit > 1 for bit in outcome):
            raise ValidationError("Supply one binary outcome per selected wire.")
        selected = dict(zip(values, outcome, strict=True))
        self._readout_workspace()
        env = np.ones((1, 1), dtype=complex)
        for q, a in enumerate(self.tensors):
            core = (
                a[:, selected[q], :, :]
                if q in selected
                else a.reshape(a.shape[0], -1, a.shape[-1])
            )
            env = self._transfer(env, core)
        return max(0.0, float(env[0, 0].real))

    def marginal_probabilities(self, wires: Sequence[int]) -> np.ndarray:
        """Return joint Born probabilities in the given wire order.

        Only the diagonal marginal is contracted, with storage proportional
        to the number of requested outcomes rather than its square.
        """
        values = self._wires(wires)
        ordered = sorted(values)
        selected = set(ordered)
        dim = 1
        resident = state_bytes(self.tensors)
        env = np.ones((1, 1, 1), dtype=complex)
        for q, a in enumerate(self.tensors):
            next_dim = 2 * dim if q in selected else dim
            require_bytes(
                resident + 256 * next_dim * (a.size + a.shape[0] ** 2 + a.shape[-1] ** 2),
                self._budget,
                "LPDO diagonal marginal",
            )
            if q in selected:
                env = np.einsum("xab,apkr,bpks->xprs", env, a, a.conj(), optimize=True)
                env = env.reshape(next_dim, a.shape[-1], a.shape[-1])
            else:
                env = np.einsum("xab,apkr,bpks->xrs", env, a, a.conj(), optimize=True)
            dim = next_dim
        probabilities = env[:, 0, 0].real.copy()
        if list(values) != ordered:
            perm = [ordered.index(q) for q in values]
            probabilities = probabilities.reshape((2,) * len(values)).transpose(perm).reshape(dim)
        return np.maximum(probabilities, 0.0)

    def sample_marginal(
        self, wires: Sequence[int], *, rng: np.random.Generator
    ) -> tuple[int, ...]:
        """Draw a single joint computational-basis sample without enumerating outcomes.

        Contract the right environments once and condition the left environment
        on the sampled bits. This samples the joint Born distribution and
        does not alter the represented density operator.
        """
        values = self._wires(wires)
        selected = set(values)
        self._readout_workspace(environments=True)
        right = [None] * self.num_qubits + [np.ones((1, 1), dtype=complex)]
        for q in range(self.num_qubits - 1, -1, -1):
            a = self.tensors[q].reshape(self.tensors[q].shape[0], -1, self.tensors[q].shape[-1])
            right[q] = np.einsum("apr,bps,rs->ab", a, a.conj(), right[q + 1], optimize=True)
        env = np.ones((1, 1), dtype=complex)
        outcome = {}
        for q, a in enumerate(self.tensors):
            if q not in selected:
                env = self._transfer(env, a.reshape(a.shape[0], -1, a.shape[-1]))
                continue
            z0 = self._transfer(env, a[:, 0, :, :])
            z1 = self._transfer(env, a[:, 1, :, :])
            p0 = max(0.0, float(np.sum(z0 * right[q + 1]).real))
            p1 = max(0.0, float(np.sum(z1 * right[q + 1]).real))
            total = p0 + p1
            if not math.isfinite(total) or total <= 0:
                raise NumericalError("Invalid conditional Born probabilities.")
            bit = int(rng.random() >= p0 / total)
            env = z1 / p1 if bit else z0 / p0
            outcome[q] = bit
        return tuple(outcome[q] for q in values)

    def local_z_expectations(self) -> np.ndarray:
        """Evaluate all single-site Z moments with shared environments."""
        self._readout_workspace(environments=True)
        n = self.num_qubits
        right = [None] * n + [np.ones((1, 1), dtype=complex)]
        for q in range(n - 1, -1, -1):
            a = self.tensors[q].reshape(self.tensors[q].shape[0], -1, self.tensors[q].shape[-1])
            right[q] = np.einsum("apr,bps,rs->ab", a, a.conj(), right[q + 1], optimize=True)
        env = np.ones((1, 1), dtype=complex)
        values = np.empty(n)
        for q, a in enumerate(self.tensors):
            z0 = self._transfer(env, a[:, 0, :, :])
            z1 = self._transfer(env, a[:, 1, :, :])
            values[q] = float(np.sum((z0 - z1) * right[q + 1]).real)
            env = z0 + z1
        return values

    def reduced_density_matrix(self, wires: Sequence[int]) -> np.ndarray:
        """Contract a requested subsystem, preserving its supplied wire order."""
        values = tuple(integer(q, "wire", 0) for q in wires)
        if not values or len(set(values)) != len(values) or max(values) >= self.num_qubits:
            raise ValidationError("Reduction requires distinct valid wires.")
        if not dense_fits(2 * len(values), self._budget, copies=8):
            raise ResourceError("Requested LPDO reduced density matrix exceeds memory.")
        ordered = sorted(values)
        selected = set(ordered)
        env = np.ones((1, 1, 1, 1), dtype=complex)
        resident = state_bytes(self.tensors)
        dim = 1
        for q, a in enumerate(self.tensors):
            next_dim = 2 * dim if q in selected else dim
            require_bytes(
                resident + 256 * next_dim**2 * (a.size + a.shape[0] ** 2 + a.shape[-1] ** 2),
                self._budget,
                "LPDO subsystem contraction",
            )
            if q in selected:
                env = np.einsum("xyab,apkr,bqks->xpyqrs", env, a, a.conj(), optimize=True)
                env = env.reshape(next_dim, next_dim, a.shape[-1], a.shape[-1])
            else:
                env = np.einsum("xyab,apkr,bpks->xyrs", env, a, a.conj(), optimize=True)
            dim = next_dim
        rho = env[:, :, 0, 0]
        if list(values) != ordered:
            n = len(values)
            perm = [ordered.index(q) for q in values]
            rho = (
                rho.reshape((2,) * (2 * n))
                .transpose(*perm, *(n + i for i in perm))
                .reshape(dim, dim)
            )
        return rho

    def operator_moments(
        self, operator: TensorTrainOperator, *, max_memory_mb: float | None = None
    ) -> tuple[complex, float]:
        """Normalized physical MPO mean and variance, without a dense mixed state."""
        budget = (
            self._budget
            if max_memory_mb is None
            else min(self._budget, budget_bytes(max_memory_mb))
        )
        if self.factorization_device == "cpu":
            return _operator_moments(self.tensors, operator, budget)
        with mps_factorization_device(self.factorization_device):
            return _operator_moments(self.tensors, operator, budget, qr=_mps_qr)

    def hilbert_schmidt_overlap(self, other: LPDOState) -> float:
        """Compute Tr(rho sigma) by contracting local purification double layers.

        The contraction is exact for the represented states to numerical
        precision. Its workspace depends on their actual virtual bonds, not
        the global density-matrix dimension.
        """
        if not isinstance(other, LPDOState) or other.num_qubits != self.num_qubits:
            raise ValidationError("LPDO overlap requires states on the same qubit register.")
        limit = min(self._budget, other._budget)
        resident = state_bytes(self.tensors)
        if self is not other:
            resident += state_bytes(other.tensors)
        env = np.ones((1, 1, 1, 1), dtype=complex)
        for a, b in zip(self.tensors, other.tensors, strict=True):
            la, ra = a.shape[0] ** 2, a.shape[-1] ** 2
            lb, rb = b.shape[0] ** 2, b.shape[-1] ** 2
            middle = 4 * min(lb * ra, la * rb)
            # The matrix products retain the local density cores, both
            # environments and one intermediate. Account for layout copies.
            workspace = 128 * (
                a.size + b.size + 4 * la * ra + 4 * lb * rb + la * lb + ra * rb + middle
            )
            require_bytes(resident + workspace, limit, "LPDO Hilbert-Schmidt contraction")
            rho = np.einsum("apkc,bqkd->abpqcd", a, a.conj(), optimize=True)
            sigma = rho if a is b else np.einsum("epkg,fqkh->efpqgh", b, b.conj(), optimize=True)
            if lb * ra <= la * rb:
                mid = np.einsum("abef,abpqcd->efpqcd", env, rho, optimize=True)
                env = np.einsum("efpqcd,efqpgh->cdgh", mid, sigma, optimize=True)
            else:
                mid = np.einsum("abef,efqpgh->abpqgh", env, sigma, optimize=True)
                env = np.einsum("abpqgh,abpqcd->cdgh", mid, rho, optimize=True)
            del mid, rho, sigma
        value = float(env[0, 0, 0, 0].real)
        if not math.isfinite(value):
            raise NumericalError("Non-finite LPDO Hilbert-Schmidt overlap.")
        return max(0.0, value)

    def purity(self) -> float:
        """Return Tr(rho squared) without expanding the density matrix."""
        return self.hilbert_schmidt_overlap(self)

    def bures_distance_bounds(self, other: LPDOState) -> tuple[float, float]:
        """Return lower and upper Bures chord distance bounds for normalized LPDOs.

        Hilbert-Schmidt overlap lower-bounds squared Uhlmann fidelity;
        adding the geometric mean of the two linear entropies gives the
        superfidelity upper bound. They coincide for a pure endpoint. These
        are mathematical bounds on the represented states, not a certificate
        for truncation error or a tight estimate for every mixed state.
        """
        if not isinstance(other, LPDOState) or other.num_qubits != self.num_qubits:
            raise ValidationError("LPDO Bures bounds require states on the same qubit register.")
        if self is other:
            return 0.0, 0.0
        trace_a, trace_b = self.trace(), other.trace()
        if min(trace_a, trace_b) <= 0 or not all(math.isfinite(v) for v in (trace_a, trace_b)):
            raise NumericalError("Bures bounds require finite nonzero state traces.")
        overlap = self.hilbert_schmidt_overlap(other) / (trace_a * trace_b)
        purity_a = min(1.0, self.purity() / trace_a**2)
        purity_b = min(1.0, other.purity() / trace_b**2)
        lower = min(1.0, max(0.0, overlap))
        upper = min(1.0, lower + math.sqrt((1.0 - purity_a) * (1.0 - purity_b)))

        # Stable equivalent of sqrt(2-2*sqrt(F)) near identical states.
        def distance(fidelity):
            return math.sqrt(2 * (1 - fidelity) / (1 + math.sqrt(fidelity)))

        return distance(upper), distance(lower)

    def memory_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

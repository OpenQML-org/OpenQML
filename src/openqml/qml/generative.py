"""Born-rule distributions, teacher forcing and quantum-state diffusion."""

import math
from dataclasses import dataclass, field

import numpy as np

from .._random import resolve_seed
from ..compute.kernel import _array_backend, memory_budget
from ..errors import ResourceError, ValidationError
from ..ir._serialization import resolve_operation_limit
from ..ir.core import integer
from ..ir.observables import PauliString
from ..ir.parameters import real
from ..sim.dense import _TensorOps
from .cells import FeatureCircuitPlan
from .channels import QuantumChannelPlan, _checked, _real_tensor, _validate_density
from .layers import LayerSpec


@dataclass(frozen=True)
class BornCircuitPlan:
    num_qubits: int = 2
    visible_qubits: int = 1
    depth: int = 2
    reupload: bool = True
    max_operations: int | None = None
    max_memory_mb: float | None = None
    spec: LayerSpec = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("num_qubits", "visible_qubits", "depth"):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        object.__setattr__(self, "max_operations", resolve_operation_limit(self.max_operations))
        if self.visible_qubits > self.num_qubits:
            raise ValidationError("Visible width exceeds the circuit width.")
        object.__setattr__(self, "max_memory_mb", memory_budget(self.max_memory_mb))
        if (
            self.max_memory_mb <= 0
            or self.visible_qubits > int(memory_budget(self.max_memory_mb) * 2**20).bit_length()
            or 64 * (1 << self.visible_qubits) * self.num_qubits
            > memory_budget(self.max_memory_mb) * 2**20
        ):
            raise ResourceError("Born readout descriptors exceed max_memory_mb.")
        base = FeatureCircuitPlan(
            self.num_qubits, self.depth, 1, self.reupload, self.max_operations
        ).to_spec()
        observables = tuple(
            PauliString(
                "".join(
                    "Z" if i & (1 << (self.visible_qubits - q - 1)) else "I"
                    for q in range(self.visible_qubits)
                )
                + "I" * (self.num_qubits - self.visible_qubits)
            )
            for i in range(1, 1 << self.visible_qubits)
        )
        object.__setattr__(
            self,
            "spec",
            LayerSpec(base.circuit, base.input_parameters, base.weight_parameters, observables),
        )

    def to_spec(self):
        return self.spec

    def to_dict(self):
        return {
            "architecture": "born_circuit",
            "num_qubits": self.num_qubits,
            "visible_qubits": self.visible_qubits,
            "parameters": len(self.spec.weight_parameters),
            "readouts": len(self.spec.observables),
        }


def born_probabilities(moments, *, backend="numpy", like=None, depolarization=0.001):
    ops = _TensorOps(backend, moments if like is None else like)
    moments = _real_tensor(moments, ops)
    if not moments.ndim:
        raise ValidationError("Born moments require a final readout axis.")
    classes = moments.shape[-1] + 1
    if classes < 2 or classes & (classes - 1):
        raise ValidationError("Born moments require a complete nonidentity Z basis.")
    noise = real(depolarization)
    if not 0 <= noise < 1:
        raise ValidationError("depolarization must lie in [0,1).")
    xp = ops.xp
    moment_tol = 8 * xp.finfo(moments.dtype).eps
    moments = _checked(
        moments,
        xp.isfinite(moments) & (moments >= -1 - moment_tol) & (moments <= 1 + moment_tol),
        ops,
        "Born moments must be finite and in [-1, 1].",
    )
    identity = xp.ones_like(moments[..., :1])
    value = (
        xp.cat((identity, moments), dim=-1)
        if backend == "torch"
        else xp.concatenate((identity, moments), axis=-1)
    )
    stride = 1
    while stride < classes:
        original = value.shape
        paired = value.reshape(value.shape[:-1] + (classes // (2 * stride), 2, stride))
        a, b = paired[..., 0, :], paired[..., 1, :]
        value = (
            xp.stack((a + b, a - b), dim=-2)
            if backend == "torch"
            else xp.stack((a + b, a - b), axis=-2)
        ).reshape(original)
        stride *= 2
    probabilities = value / classes
    prob_tol = max(
        64 * classes * xp.finfo(probabilities.dtype).eps,
        1e-12 if "64" in str(probabilities.dtype) else 1e-5,
    )
    probabilities = _checked(
        probabilities,
        xp.isfinite(probabilities) & (probabilities >= -prob_tol),
        ops,
        "Born moments yield negative probabilities.",
    )
    zero = ops.array(0, real_value=True)
    probabilities = (
        probabilities.clamp_min(0.0) if backend == "torch" else xp.maximum(probabilities, zero)
    )
    return (1 - noise) * probabilities + noise / classes if noise else probabilities


def _validate_and_cast_mask(mask, *, backend: str, ops, xp, err_msg: str):
    raw_m = ops.kernel.asarray(mask, xp=xp, backend=backend, device=ops.device)
    dtype_str = str(raw_m.dtype).replace("torch.", "")
    if dtype_str == "bool":
        return raw_m.to(xp.bool) if backend == "torch" else raw_m.astype(bool)
    if "int" in dtype_str:
        binary_ok = (raw_m == 0) | (raw_m == 1)
        if backend == "numpy":
            if not bool(np.all(binary_ok)):
                raise ValidationError(err_msg)
        elif backend == "torch":
            is_compiling = getattr(xp.compiler, "is_compiling", lambda: False)()
            if not xp.jit.is_tracing() and not is_compiling:
                if not bool(xp.all(binary_ok).item()):
                    raise ValidationError(err_msg)
        elif backend == "jax":
            import jax as _jax

            if not isinstance(raw_m, _jax.core.Tracer):
                if not bool(xp.all(binary_ok)):
                    raise ValidationError(err_msg)
        return raw_m.to(xp.bool) if backend == "torch" else raw_m.astype(bool)
    raise ValidationError(err_msg)


def born_nll(probabilities, targets, *, backend="numpy", mask=None, reduction="mean"):
    ops = _TensorOps(backend, probabilities)
    p = _real_tensor(probabilities, ops)
    xp = ops.xp
    if not p.ndim or p.shape[-1] == 0:
        raise ValidationError("Born NLL requires a nonempty class axis.")
    y = ops.kernel.asarray(targets, xp=xp, backend=backend, device=ops.device)
    if y.shape != p.shape[:-1] or "int" not in str(y.dtype) or "uint" in str(y.dtype):
        raise ValidationError("Targets must be signed integers with the probability batch shape.")
    valid = (
        xp.ones_like(y, dtype=xp.bool if backend == "torch" else bool)
        if mask is None
        else _validate_and_cast_mask(
            mask,
            backend=backend,
            ops=ops,
            xp=xp,
            err_msg="NLL mask must be boolean or 0/1 integer array.",
        )
    )
    if valid.shape != y.shape or reduction not in {"none", "sum", "mean"}:
        raise ValidationError("Invalid NLL mask or reduction.")
    dtype = getattr(probabilities, "dtype", p.dtype)
    eff_dtype = dtype if "float" in str(dtype) else p.dtype
    eps = xp.finfo(eff_dtype).eps
    tolerance = 8 * eps
    p = _checked(
        p,
        ~valid[..., None] | (xp.isfinite(p) & (p >= -tolerance) & (p <= 1 + tolerance)),
        ops,
        "Active Born probabilities must be in [0,1].",
    )
    sum_tol = max(64 * p.shape[-1] * eps, 1e-6 if "64" in str(eff_dtype) else 1e-4)
    prob_sum = p.sum(dim=-1) if backend == "torch" else p.sum(axis=-1)
    p = _checked(
        p,
        (~valid | (xp.abs(prob_sum - 1) <= sum_tol))[..., None],
        ops,
        "Active Born probabilities must sum to 1.",
    )
    in_range = ~valid | ((y >= 0) & (y < p.shape[-1]))
    marker = _checked(
        ops.array(0, real_value=True), in_range, ops, "Active target outside vocabulary."
    )
    safe = xp.where(valid & in_range, y, 0)
    safe = safe.to(xp.int64) if backend == "torch" else safe.astype("int32")
    gathered = (
        xp.take_along_dim(p, safe[..., None], dim=-1)[..., 0]
        if backend == "torch"
        else xp.take_along_axis(p, safe[..., None], axis=-1)[..., 0]
    )
    floor = ops.array(xp.finfo(p.dtype).tiny, real_value=True)
    gathered = xp.minimum(gathered, ops.array(1, real_value=True))
    loss = -xp.log(xp.maximum(xp.where(valid, gathered, 1), floor))
    loss = loss + marker
    if reduction == "none":
        return loss
    total = loss.sum()
    if reduction == "sum":
        return total
    count = valid.sum()
    return total / (count.clamp_min(1) if backend == "torch" else xp.maximum(count, 1))


def shifted_tokens(
    tokens, classes, *, backend="numpy", like=None, mask=None, reset_mask=None, max_memory_mb=None
):
    classes = integer(classes, "classes", 2)
    ops = _TensorOps(backend, like)
    xp = ops.xp
    ids = ops.kernel.asarray(tokens, xp=xp, backend=backend, device=ops.device)
    if (
        ids.ndim != 2
        or "int" not in str(ids.dtype)
        or "uint" in str(ids.dtype)
        or min(ids.shape) < 1
    ):
        raise ValidationError("Tokens require nonempty signed integer IDs[B,T].")
    if 16 * math.prod(ids.shape) * classes > memory_budget(max_memory_mb) * 2**20:
        raise ResourceError("Teacher-forcing features exceed max_memory_mb.")

    def boolean(value, default):
        if value is None:
            result = ops.kernel.asarray(
                np.full(ids.shape, default, bool),
                xp=xp,
                backend=backend,
                device=ops.device,
                dtype=xp.bool if backend == "torch" else bool,
            )
        else:
            result = _validate_and_cast_mask(
                value,
                backend=backend,
                ops=ops,
                xp=xp,
                err_msg="Token masks must be boolean or 0/1 integer arrays.",
            )
        if result.shape != ids.shape:
            raise ValidationError("Token masks must match IDs[B,T].")
        return result

    valid, reset = boolean(mask, True), boolean(reset_mask, False)
    checked = _checked(
        ops.array(ids, real_value=True),
        ~valid | ((ids >= 0) & (ids < classes)),
        ops,
        "Active token outside vocabulary.",
    )
    # Equality avoids unsafe indexing and works with arbitrary caller integer width.
    vocab = xp.arange(classes, device=ops.device) if backend == "torch" else xp.arange(classes)
    features = (
        (ids[..., None] == vocab).to(ops.real_dtype)
        if backend == "torch"
        else (ids[..., None] == vocab).astype(ops.real_dtype)
    )
    features = xp.where(valid[..., None], features, 0) + checked[..., None] * 0
    bos = xp.zeros_like(features[:, :1])
    shifted = (
        xp.cat((bos, features[:, :-1]), dim=1)
        if backend == "torch"
        else xp.concatenate((bos, features[:, :-1]), axis=1)
    )
    return xp.where((valid & ~reset)[..., None], shifted, 0) + checked[..., None] * 0


@dataclass(frozen=True)
class QuantumDiffusionPlan:
    channel: QuantumChannelPlan = field(default_factory=QuantumChannelPlan)
    steps: int = 16
    schedule: str = "cosine"

    def __post_init__(self):
        if not isinstance(self.channel, QuantumChannelPlan) or self.schedule not in {
            "cosine",
            "linear",
        }:
            raise ValidationError(
                "Diffusion requires a QuantumChannelPlan and linear/cosine schedule."
            )
        object.__setattr__(self, "steps", integer(self.steps, "steps", 1))
        if 8 * (self.steps + 1) > memory_budget(self.channel.max_memory_mb) * 2**20:
            raise ResourceError("Diffusion schedule exceeds max_memory_mb.")

    @property
    def retention(self):
        t = np.arange(self.steps + 1) / self.steps
        value = 1 - t if self.schedule == "linear" else np.cos(t * math.pi / 2) ** 2
        value[0], value[-1] = 1, 0
        return value

    def training_pair(self, rho, times, *, backend="numpy", like=None):
        ops = self._ops(backend, like, rho)
        d = 1 << self.channel.memory_qubits
        rho = _validate_density(rho, d, ops)
        t = (
            ops.xp.as_tensor(times, device=ops.device)
            if backend == "torch"
            else ops.xp.asarray(times)
        )
        if t.shape != rho.shape[:-2] or "int" not in str(t.dtype) or "uint" in str(t.dtype):
            raise ValidationError(
                "Diffusion times must be signed integers with the density batch shape."
            )
        checked = _checked(
            ops.array(t, real_value=True),
            (t >= 1) & (t <= self.steps),
            ops,
            "Diffusion timestep outside [1,steps].",
        )
        t = (
            t.clamp(1, self.steps).to(ops.xp.int64)
            if backend == "torch"
            else ops.xp.clip(t, 1, self.steps).astype("int32")
        )
        retention = ops.array(self.retention, real_value=True)
        identity = ops.array(np.eye(d) / d)

        def at(index):
            alpha = retention[index][..., None, None]
            return alpha * rho + (1 - alpha) * identity + checked[..., None, None] * 0

        return at(t), at(t - 1)

    def loss(self, denoiser, rho, times, *, backend="numpy", like=None):
        ops = self._ops(backend, like, rho)
        noisy, target = self.training_pair(rho, times, backend=backend, like=ops.like)
        predicted = _validate_density(
            denoiser(noisy, ops.array(times, real_value=True) / self.steps),
            1 << self.channel.memory_qubits,
            ops,
        )
        if predicted.shape != target.shape:
            raise ValidationError("Denoiser output must match the density batch shape.")
        return ops.real(
            ops.einsum("...ab,...ab->...", predicted - target, ops.conj(predicted - target))
        )

    def sample(self, denoiser, batch_size, *, backend="numpy", like=None):
        batch = integer(batch_size, "batch_size", 1)
        self.channel._admit(batch)
        ops = self._ops(backend, like)
        d = 1 << self.channel.memory_qubits
        rho = ops.array(np.broadcast_to(np.eye(d) / d, (batch, d, d)).copy())
        for time in range(self.steps, 0, -1):
            predicted = _validate_density(
                denoiser(rho, ops.array(np.full(batch, time / self.steps), real_value=True)), d, ops
            )
            if predicted.shape != rho.shape:
                raise ValidationError("Denoiser output must match the density batch shape.")
            rho = predicted
        return rho

    @staticmethod
    def _ops(backend, like, rho=None):
        if like is None and backend != "numpy" and _array_backend(rho) == backend:
            like = rho
        return _TensorOps(backend, getattr(like, "real", like))


@dataclass(frozen=True)
class MPSBornMachineResult:
    """Training summary for Matrix Product State Born Machine (Han et al., PRX 2018)."""

    nll_history: tuple[float, ...]
    final_nll: float
    bond_dimensions: tuple[int, ...]
    num_qubits: int


class MPSBornMachine:
    """Unlimited-qubit Matrix Product State Born Machine (Han et al., Phys. Rev. X 8, 031012, 2018).

    Represents a normalized joint probability distribution over binary strings
    ``x in {0, 1}^N`` via the Born rule ``p(x) = |<x|psi_MPS>|^2`` with exact partition
    function ``Z = <psi|psi> = 1`` (maintained in right-canonical QR form):
    - ``log_prob(samples)``: exact ``O(B * N * chi^2)`` normalized log-likelihood.
    - ``sample(num_samples)``: exact ``O(N * chi^2)`` autoregressive ancestral sampling
      (zero MCMC burn-in, zero autocorrelation).
    - ``fit(samples)``: two-site DMRG-style bond-tensor NLL gradient descent with adaptive SVD.
    """

    def __init__(
        self,
        num_qubits: int,
        *,
        bond_dim: int | None = None,
        max_bond_dim: int = 16,
        cutoff: float = 1e-10,
        seed: int | None = None,
        max_memory_mb: float | None = None,
    ) -> None:
        from ..compute.kernel import resolve_memory_budget_bytes
        from ..errors import ResourceError

        seed = resolve_seed(seed)
        self._max_memory_mb = max_memory_mb
        budget = resolve_memory_budget_bytes(max_memory_mb)
        self.num_qubits = integer(num_qubits, "num_qubits", 2)
        self.max_bond_dim = integer(max_bond_dim, "max_bond_dim", 1)
        if bond_dim is None:
            self.bond_dim = min(8, self.max_bond_dim)
        else:
            self.bond_dim = integer(bond_dim, "bond_dim", 1)
            if self.bond_dim > self.max_bond_dim:
                raise ValidationError(
                    f"bond_dim ({self.bond_dim}) cannot exceed max_bond_dim ({self.max_bond_dim})."
                )
        if (
            isinstance(cutoff, (bool, np.bool_))
            or not isinstance(cutoff, (int, float, np.number))
            or isinstance(cutoff, (complex, np.complexfloating))
        ):
            raise ValidationError(
                f"cutoff must be a finite non-negative real number; got {cutoff!r}."
            )
        self.cutoff = float(cutoff)
        if not math.isfinite(self.cutoff) or self.cutoff < 0.0:
            raise ValidationError(
                f"cutoff must be a finite non-negative real number; got {cutoff!r}."
            )
        rng = np.random.default_rng(int(seed))
        self.cores: list[np.ndarray] = []
        if 256 * self.num_qubits > budget:
            raise ResourceError("Born machine tensor descriptions exceed max_memory_mb.")
        b_dims = [
            1
            if k == 0 or k == self.num_qubits
            else min(
                self.bond_dim, 1 << min(k, self.num_qubits - k, (self.bond_dim - 1).bit_length())
            )
            for k in range(self.num_qubits + 1)
        ]
        resident = sum(
            16 * left * right + 256 for left, right in zip(b_dims[:-1], b_dims[1:], strict=True)
        )
        largest = 16 * max(
            left * right for left, right in zip(b_dims[:-1], b_dims[1:], strict=True)
        )
        if resident + 32 * largest > budget:
            raise ResourceError("Born machine initialization exceeds max_memory_mb.")
        for k in range(self.num_qubits):
            dl, dr = b_dims[k], b_dims[k + 1]
            # Near-uniform initialization plus small random perturbation
            core = np.zeros((dl, 2, dr), dtype=np.float64)
            core[0, :, 0] = 1.0 / math.sqrt(2.0)
            core += rng.normal(0.0, 0.05, size=(dl, 2, dr))
            self.cores.append(core)
        self._right_canonicalize()

    def _right_canonicalize(self) -> None:
        """Sweep right-to-left via QR so every core k >= 1 is right-isometric and ||psi|| = 1."""
        for k in range(self.num_qubits - 1, 0, -1):
            c = self.cores[k]
            dl, d, dr = c.shape
            q, r = np.linalg.qr(c.reshape(dl, d * dr).T, mode="reduced")
            new_dl = q.shape[1]
            self.cores[k] = q.T.reshape(new_dl, d, dr)
            self.cores[k - 1] = np.einsum("asd,de->ase", self.cores[k - 1], r.T)
        nrm = float(np.linalg.norm(self.cores[0]))
        if nrm > 0.0:
            self.cores[0] = self.cores[0] / nrm

    def _amplitudes(self, samples: np.ndarray) -> np.ndarray:
        raw = np.asarray(samples)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValidationError("samples must be an integer array with binary entries in {0, 1}.")
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.ndim != 2 or raw.shape[1] != self.num_qubits or raw.shape[0] < 1:
            raise ValidationError(
                f"Expected samples with {self.num_qubits} bits and at least 1 row, "
                f"got shape {raw.shape}."
            )
        if not np.all((raw == 0) | (raw == 1)):
            raise ValidationError("samples must contain only binary entries in {0, 1}.")
        x = raw.astype(np.int64, copy=False)
        # v has shape (B, chi)
        v = self.cores[0][0, x[:, 0], :]  # (B, chi_1)
        for k in range(1, self.num_qubits):
            ck = self.cores[k]  # (chi_l, 2, chi_r)
            mats = ck[:, x[:, k], :]  # (chi_l, B, chi_r)
            v = np.einsum("bl,lbr->br", v, mats)
        return v[:, 0]

    def log_prob(self, samples: np.ndarray) -> np.ndarray:
        """Exact normalized log p(x) = log(|<x|psi>|^2) in O(B * N * chi^2)."""
        amps = self._amplitudes(samples)
        probs = np.maximum(amps * amps, 1e-300)
        return np.log(probs)

    def nll(self, samples: np.ndarray) -> float:
        """Exact mean negative log-likelihood -(1/B) sum log p(x)."""
        return float(-np.mean(self.log_prob(samples)))

    def sample(
        self,
        num_samples: int,
        *,
        seed: int | None = None,
        backend="auto",
        workers=0,
        max_memory_mb=None,
    ) -> np.ndarray:
        """Independent exact Born measurements using the shared native MPS sampler."""
        from ..compute.kernel import resolve_memory_budget_bytes
        from ..errors import ResourceError
        from ..sim._mps_sampling import _CanonicalMPSSampler

        seed = resolve_seed(seed)
        n_samp = integer(num_samples, "num_samples", 1)
        budget = resolve_memory_budget_bytes(
            getattr(self, "_max_memory_mb", None) if max_memory_mb is None else max_memory_mb
        )
        resident = sum(core.nbytes + 256 for core in self.cores)
        largest = max(core.nbytes for core in self.cores)
        output = n_samp * self.num_qubits
        if resident + 32 * largest + output > budget:
            raise ResourceError("Born machine measurements exceed max_memory_mb.")
        self._right_canonicalize()
        resident = sum(core.nbytes + 256 for core in self.cores)
        sampler = _CanonicalMPSSampler(
            self.cores, budget - resident - output, backend=backend, workers=workers
        )
        out = np.empty((n_samp, self.num_qubits), dtype=np.int8)
        start = 0
        for block in sampler.batches(n_samp, np.random.default_rng(int(seed))):
            out[start : start + len(block)] = block
            start += len(block)
        return out

    def fit(
        self,
        samples: np.ndarray,
        *,
        epochs: int,
        lr: float,
    ) -> MPSBornMachineResult:
        """Train MPS Born Machine via two-site DMRG-style exact NLL gradient sweeps."""
        x_raw = np.asarray(samples)
        if x_raw.dtype == np.bool_ or not np.issubdtype(x_raw.dtype, np.integer):
            raise ValidationError("samples must be an integer array with binary entries in {0, 1}.")
        if x_raw.ndim != 2 or x_raw.shape[1] != self.num_qubits or x_raw.shape[0] < 1:
            raise ValidationError(f"samples must have shape (B, {self.num_qubits}) with B >= 1.")
        if not np.all((x_raw == 0) | (x_raw == 1)):
            raise ValidationError("samples must contain only binary entries in {0, 1}.")
        x = x_raw.astype(np.int64)
        B = x.shape[0]
        n_ep = integer(epochs, "epochs", 1)
        if (
            isinstance(lr, (bool, np.bool_))
            or not isinstance(lr, (int, float, np.number))
            or not math.isfinite(float(lr))
            or float(lr) <= 0.0
        ):
            raise ValidationError(f"lr must be a finite positive real number; got {lr!r}.")
        step_lr = float(lr)
        history: list[float] = []

        for _ in range(n_ep):
            self._right_canonicalize()
            # Precompute right environments R[k] of shape (B, chi_k) for k = 0..N-1
            R_envs: list[np.ndarray] = [np.empty(0)] * self.num_qubits
            r_cur = np.ones((B, 1), dtype=np.float64)
            for k in range(self.num_qubits - 1, -1, -1):
                R_envs[k] = r_cur
                ck = self.cores[k]  # (chi_l, 2, chi_r)
                mats = ck[:, x[:, k], :]  # (chi_l, B, chi_r)
                r_cur = np.einsum("lbr,br->bl", mats, r_cur)
                r_norms = np.linalg.norm(r_cur, axis=1, keepdims=True)
                r_cur = np.where(
                    r_norms > 0.0, r_cur / np.where(r_norms > 0.0, r_norms, 1.0), r_cur
                )

            # Left-to-right 2-site DMRG sweep
            l_cur = np.ones((B, 1), dtype=np.float64)
            for k in range(self.num_qubits - 1):
                a = self.cores[k]  # (chi_l, 2, chi_m)
                b = self.cores[k + 1]  # (chi_m, 2, chi_r)
                chi_l, _, _ = a.shape
                _, _, chi_r = b.shape
                bond = np.einsum("asm,mtr->astr", a, b)  # (chi_l, 2, 2, chi_r)
                bond_norm_sq = max(float(np.sum(bond * bond)), 1e-30)
                r_next = R_envs[k + 1]  # (B, chi_r)

                # psi(x) = sum_{l, r} l_cur[b, l] * bond[l, x_k, x_{k+1}, r] * r_next[b, r]
                # d(NLL)/d(bond) = 2 * bond / ||bond||^2 - (2/B) * sum_b (l_cur[b] x r_next[b]) /
                # psi(x_b)
                b_sel = bond[:, x[:, k], x[:, k + 1], :]  # (chi_l, B, chi_r)
                psi_vals = np.einsum("bl,lbr,br->b", l_cur, b_sel, r_next)
                inv_psi = np.where(
                    np.abs(psi_vals) > 1e-300,
                    1.0 / np.where(np.abs(psi_vals) > 1e-300, psi_vals, 1.0),
                    0.0,
                )

                grad_data = np.zeros_like(bond)
                for s0 in (0, 1):
                    for s1 in (0, 1):
                        mask = (x[:, k] == s0) & (x[:, k + 1] == s1)
                        if np.any(mask):
                            w_l = l_cur[mask] * inv_psi[mask, None]
                            grad_data[:, s0, s1, :] = w_l.T @ r_next[mask]
                grad = (2.0 / bond_norm_sq) * bond - (2.0 / float(B)) * grad_data
                g_max = float(np.max(np.abs(grad)))
                if g_max > 0.0:
                    g_unit = grad / g_max
                    unit_norm = float(np.linalg.norm(g_unit))
                    if g_max > 5.0 / unit_norm:
                        grad = g_unit * (5.0 / unit_norm)
                bond_new = bond - step_lr * grad
                bn = float(np.linalg.norm(bond_new))
                if bn > 0.0:
                    bond_new = bond_new / bn

                u, s, vh = np.linalg.svd(
                    bond_new.reshape(chi_l * 2, 2 * chi_r), full_matrices=False
                )
                keep = min(self.max_bond_dim, int(np.sum(s > self.cutoff * max(float(s[0]), 1.0))))
                keep = max(1, keep)
                u_k = u[:, :keep]
                s_k = s[:keep]
                vh_k = vh[:keep, :]
                s_norm = float(np.linalg.norm(s_k))
                if s_norm > 0.0:
                    s_k = s_k / s_norm
                self.cores[k] = u_k.reshape(chi_l, 2, keep)
                self.cores[k + 1] = (s_k[:, None] * vh_k).reshape(keep, 2, chi_r)

                # Advance left environment
                mats_k = self.cores[k][:, x[:, k], :]
                l_cur = np.einsum("bl,lbr->br", l_cur, mats_k)
                l_norms = np.linalg.norm(l_cur, axis=1, keepdims=True)
                l_cur = np.where(
                    l_norms > 0.0, l_cur / np.where(l_norms > 0.0, l_norms, 1.0), l_cur
                )

            self._right_canonicalize()
            history.append(self.nll(x))

        bdims = tuple(int(c.shape[2]) for c in self.cores[:-1])
        return MPSBornMachineResult(
            nll_history=tuple(history),
            final_nll=history[-1],
            bond_dimensions=bdims,
            num_qubits=self.num_qubits,
        )

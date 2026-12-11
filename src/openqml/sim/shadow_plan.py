"""Derandomized & Median-of-Means Classical Shadow Estimator (Huang-Kueng-Preskill 2020/2021)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError

_PAULI_CODE = {"I": 0, "X": 1, "Y": 2, "Z": 3}


def _validate_real_vector(values: object, name: str, expected_len: int | None = None) -> np.ndarray:
    """
    Validate a sequence of finite real numbers, rejecting bool, complex, and non-numeric inputs.
    """
    if isinstance(values, (str, bytes, bytearray)):
        raise ValidationError(f"{name} must be a sequence of finite real numbers.")
    if isinstance(values, np.ndarray):
        raw = values
    else:
        try:
            raw = np.asarray(values, dtype=object)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} must be a sequence of finite real numbers.") from exc
    if raw.dtype == object:
        for item in raw.flat:
            if (
                isinstance(item, (bool, np.bool_))
                or isinstance(item, (complex, np.complexfloating))
                or not isinstance(item, (int, float, np.integer, np.floating))
            ):
                raise ValidationError(
                    f"{name} must contain only finite real numbers (not bool/complex/str)."
                )
    elif (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValidationError(
            f"{name} must contain only finite real numbers (not bool/complex/str)."
        )
    try:
        arr = raw.astype(np.float64, copy=False).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{name} must contain only finite real numbers.") from exc
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValidationError(
            f"{name} length must match expected length {expected_len}, got {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite real numbers.")
    return arr


@dataclass(frozen=True)
class DerandomizedShadowEstimate:
    """Classical shadow expectation estimates with rigorous Hoeffding/Bernstein/MoM bounds."""

    observables: tuple[str, ...]
    values: np.ndarray
    confidence_radii: np.ndarray
    hit_counts: np.ndarray
    bound_type: Literal["hoeffding", "empirical_bernstein", "mom", "auto"]
    delta: float
    hamiltonian_value: float | None = None
    hamiltonian_radius: float | None = None


class ShadowEstimatorPlan:
    """Huang-Kueng-Preskill derandomized Pauli measurement schedule + MoM & Bernstein bounds.

    Builds a deterministic Pauli basis schedule P in {X, Y, Z}^{M x n} minimizing
    the log-space Hoeffding confidence bound potential Conf(P), or generates a
    randomized Pauli shadow schedule for Median-of-Means (MoM) estimation.
    """

    def __init__(
        self,
        observables: Sequence[str],
        n_measurements: int,
        *,
        mode: Literal["derandomized", "randomized_mom"] = "derandomized",
        epsilon: float = 0.1,
        delta: float = 0.05,
        n_mom_blocks: int | None = None,
        seed: int = 0,
    ) -> None:
        if isinstance(observables, (str, bytes, bytearray, Mapping, Set)):
            raise ValidationError(
                "observables must be an ordered sequence of Pauli strings, not a bare string, "
                "bytes, mapping, or set."
            )
        if not observables:
            raise ValidationError("observables must be non-empty.")
        if (
            isinstance(n_measurements, bool)
            or not isinstance(n_measurements, (int, np.integer))
            or int(n_measurements) < 1
        ):
            raise ValidationError("n_measurements must be an integer >= 1.")
        if (
            isinstance(delta, bool)
            or isinstance(epsilon, bool)
            or not isinstance(delta, (int, float, np.number))
            or not isinstance(epsilon, (int, float, np.number))
            or not math.isfinite(float(delta))
            or not math.isfinite(float(epsilon))
            or not (0.0 < float(delta) < 1.0)
            or float(epsilon) <= 0.0
        ):
            raise ValidationError("Require finite epsilon > 0 and 0 < delta < 1.")
        if mode not in {"derandomized", "randomized_mom"}:
            raise ValidationError("mode must be 'derandomized' or 'randomized_mom'.")

        self.observables = tuple(str(o).upper() for o in observables)
        n = len(self.observables[0])
        if n < 1:
            raise ValidationError("Observables must act on at least 1 qubit.")
        if any(len(o) != n for o in self.observables):
            raise ValidationError("All Pauli observables must have identical length.")
        for o in self.observables:
            if set(o) - _PAULI_CODE.keys():
                raise ValidationError(
                    f"Invalid Pauli observable {o!r}; expected characters in I, X, Y, Z."
                )
        self.num_qubits = n
        self.n_measurements = int(n_measurements)
        self.mode = mode
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        if n_mom_blocks is not None:
            if (
                isinstance(n_mom_blocks, bool)
                or not isinstance(n_mom_blocks, (int, np.integer))
                or int(n_mom_blocks) < 1
                or int(n_mom_blocks) > int(n_measurements)
            ):
                raise ValidationError(
                    f"n_mom_blocks must be an integer in [1, {int(n_measurements)}], "
                    f"got {n_mom_blocks!r}."
                )
            self.n_mom_blocks: int | None = int(n_mom_blocks)
        else:
            self.n_mom_blocks = None
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValidationError("seed must be an integer.")
        self.seed = int(seed)

        # Encode observables as uint8 array (L, n) in {0:I, 1:X, 2:Y, 3:Z}
        self._obs_codes = np.array(
            [[_PAULI_CODE[ch] for ch in o] for o in self.observables], dtype=np.uint8
        )
        self._obs_weights = np.sum(self._obs_codes != 0, axis=1).astype(np.int64)
        self._schedule = self.build_schedule()
        self._hits = self._compute_hit_matrix(self._schedule)

    @property
    def schedule(self) -> np.ndarray:
        return self._schedule.copy()

    @property
    def hit_counts(self) -> np.ndarray:
        return np.sum(self._hits, axis=0).astype(np.int64)

    def _compute_hit_matrix(self, sched: np.ndarray) -> np.ndarray:
        # hits[m, i] = True iff sched[m, q] == obs[i, q] for all q where obs[i, q] != 0
        # shape (M, L)
        match = (self._obs_codes[None, :, :] == 0) | (
            sched[:, None, :] == self._obs_codes[None, :, :]
        )
        return np.all(match, axis=2)

    def build_schedule(self) -> np.ndarray:
        """Build the (M, n) Pauli measurement schedule in {1:X, 2:Y, 3:Z}."""
        M, n = self.n_measurements, self.num_qubits
        L = len(self.observables)
        if self.mode == "randomized_mom":
            rng = np.random.default_rng(self.seed)
            return rng.integers(1, 4, size=(M, n), dtype=np.uint8)

        # HKP (2021) derandomized greedy schedule minimizing log-space Hoeffding potential
        nu = 0.5 * self.epsilon * self.epsilon
        eta = -math.expm1(-nu)
        sched = np.zeros((M, n), dtype=np.uint8)
        hits_done = np.zeros(L, dtype=np.float64)
        p_unassigned_row = 3.0 ** (-self._obs_weights.astype(np.float64))  # (L,)

        def _log_one_minus_eta_p(p: np.ndarray) -> np.ndarray:
            # When p == 1, log(1 - eta * 1) = log(exp(-nu)) = -nu exactly, avoiding log1p(-1) = -inf
            is_one = np.abs(p - 1.0) <= 1e-15
            safe_p = np.where(is_one, 0.0, p)
            return np.where(is_one, -nu, np.log1p(-eta * safe_p))

        log_unassigned_step = _log_one_minus_eta_p(p_unassigned_row)  # (L,)

        for m in range(M):
            rem_rows = M - m - 1
            # Track which observables remain compatible with current row m and how many
            # support qubits are still unassigned in row m.
            compatible = np.ones(L, dtype=bool)
            unassigned_supp = self._obs_weights.copy()

            for q in range(n):
                obs_q = self._obs_codes[:, q]  # (L,)
                best_w = 1
                best_pot = float("inf")
                for w in (1, 2, 3):
                    comp_w = compatible & ((obs_q == 0) | (obs_q == w))
                    unass_w = unassigned_supp - (obs_q != 0).astype(np.int64)
                    # Probability current row hits obs i given assignment w at qubit q
                    p_cur = np.where(
                        comp_w, 3.0 ** (-np.maximum(unass_w, 0).astype(np.float64)), 0.0
                    )
                    rem_term = rem_rows * log_unassigned_step if rem_rows > 0 else 0.0
                    log_terms = -nu * hits_done + _log_one_minus_eta_p(p_cur) + rem_term
                    # Shifted log-sum-exp for numerical stability
                    shift = float(np.max(log_terms))
                    if math.isinf(shift) and shift < 0.0:
                        pot = float("-inf")
                    else:
                        pot = shift + math.log(float(np.sum(np.exp(log_terms - shift))))
                    if pot < best_pot:
                        best_pot = pot
                        best_w = w
                sched[m, q] = best_w
                compatible &= (obs_q == 0) | (obs_q == best_w)
                unassigned_supp -= (obs_q != 0).astype(np.int64)
            hits_done += compatible.astype(np.float64)

        return sched

    def estimate_from_outcomes(
        self,
        bitstrings: np.ndarray,
        *,
        coeffs: Sequence[float] | None = None,
        bound: Literal["auto", "hoeffding", "empirical_bernstein", "mom"] = "auto",
    ) -> DerandomizedShadowEstimate:
        """Estimate expectations and certified confidence radii from measured bitstrings (M, n)."""
        if bound not in {"auto", "hoeffding", "empirical_bernstein", "mom"}:
            raise ValidationError(
                "bound must be 'auto', 'hoeffding', 'empirical_bernstein', or 'mom'."
            )
        if self.mode == "randomized_mom" and bound not in {"auto", "mom"}:
            raise ValidationError(
                f"bound={bound!r} is not supported in mode='randomized_mom'; "
                "use bound='mom' or bound='auto'."
            )
        try:
            raw_bits = np.asarray(bitstrings)
        except (TypeError, ValueError) as exc:
            raise ValidationError("bitstrings must be a numeric array of 0 and 1.") from exc
        if (
            raw_bits.dtype == np.bool_
            or np.issubdtype(raw_bits.dtype, np.complexfloating)
            or not np.issubdtype(raw_bits.dtype, np.number)
        ):
            raise ValidationError(
                "bitstrings must contain only integer 0 and 1 (not bool/complex/str)."
            )
        if raw_bits.shape != (self.n_measurements, self.num_qubits):
            raise ValidationError(
                f"Expected bitstrings shape {(self.n_measurements, self.num_qubits)}, "
                f"got {raw_bits.shape}."
            )
        if not np.all(np.isfinite(raw_bits)) or np.any((raw_bits != 0) & (raw_bits != 1)):
            raise ValidationError("bitstrings must contain only 0 and 1.")
        bits = raw_bits.astype(np.int8, copy=False)
        L = len(self.observables)
        signs = 1.0 - 2.0 * bits.astype(np.float64)  # +1 for 0, -1 for 1

        # Parity product over support of each observable: shape (M, L)
        supp = self._obs_codes != 0  # (L, n)
        parities = np.ones((self.n_measurements, L), dtype=np.float64)
        for i in range(L):
            cols = np.flatnonzero(supp[i])
            if cols.size > 0:
                parities[:, i] = np.prod(signs[:, cols], axis=1)

        values = np.empty(L, dtype=np.float64)
        radii = np.empty(L, dtype=np.float64)
        hits = self.hit_counts

        if self.mode == "randomized_mom" or bound == "mom":
            if self.n_mom_blocks is not None:
                K = int(self.n_mom_blocks)
                if K < 1 or K > self.n_measurements:
                    raise ValidationError(
                        f"n_mom_blocks must lie in [1, {self.n_measurements}], got {K}."
                    )
            else:
                K = min(
                    self.n_measurements,
                    max(1, int(math.ceil(2.0 * math.log(2.0 * L / self.delta)))),
                )
            if self.mode == "derandomized":
                # Unbiased MoM over direct hitting shots (no 3^{w_i} inflation!)
                for i in range(L):
                    h_i = int(hits[i])
                    if h_i == 0:
                        values[i] = float("nan")
                        radii[i] = float("inf")
                        continue
                    ys = parities[self._hits[:, i], i]
                    k_i = min(K, max(1, h_i // 2))
                    if k_i == 1:
                        values[i] = float(np.clip(np.mean(ys), -1.0, 1.0))
                        radii[i] = math.sqrt(2.0 * math.log(2.0 * L / self.delta) / h_i)
                    else:
                        b_i = h_i // k_i
                        block_means = [float(np.mean(blk)) for blk in np.array_split(ys, k_i)]
                        values[i] = float(np.clip(np.median(block_means), -1.0, 1.0))
                        # Rigorous Chernoff/Hoeffding block-median upper bound for [-1, 1]
                        # variables:
                        # Pr(|MoM - mu| >= eps) <= (4 * 2 * exp(-b_i * eps^2 / 2))^(k_i / 2) <=
                        # delta / L
                        radii[i] = math.sqrt(
                            (2.0 / b_i) * (math.log(8.0) + 2.0 * math.log(L / self.delta) / k_i)
                        )
            else:
                B = self.n_measurements // K
                used = K * B
                # Single-shot unbiased randomized shadow estimator: 3^{w_i} * I(hit) * parity
                scale = (3.0 ** self._obs_weights.astype(np.float64))[None, :]
                snaps = np.where(self._hits[:used], scale * parities[:used], 0.0)
                blocks = snaps.reshape(K, B, L)
                block_means = np.mean(blocks, axis=1)
                values = np.clip(np.median(block_means, axis=0), -1.0, 1.0)
                # Chebyshev + binomial median-tail bound valid for any K >= 1 and delta in (0, 1):
                # Pr(|block_mean - mu| >= eps) <= 3^{w_i} / (B * eps^2) = p;
                # K == 1: p <= delta / L; K >= 2: Pr(Bin(K, p) >= K/2) <= (4p)^{K/2} <= delta / L.
                if K == 1:
                    delta_factor = L / self.delta
                else:
                    log_factor = (2.0 / K) * math.log(L / self.delta)
                    delta_factor = (
                        4.0 * math.exp(log_factor) if log_factor < 700.0 else float("inf")
                    )
                radii = np.sqrt(
                    (3.0 ** self._obs_weights.astype(np.float64)) * delta_factor / max(B, 1)
                )
            used_bound: Literal["hoeffding", "empirical_bernstein", "mom", "auto"] = "mom"
        else:
            log_h = math.log(2.0 * L / self.delta)
            log_b = math.log(4.0 * L / self.delta)
            for i in range(L):
                h_i = int(hits[i])
                if h_i == 0:
                    values[i] = float("nan")
                    radii[i] = float("inf")
                    continue
                ys = parities[self._hits[:, i], i]
                mean_i = float(np.mean(ys))
                values[i] = float(np.clip(mean_i, -1.0, 1.0))
                r_hoeff = math.sqrt(2.0 * log_h / h_i)
                if h_i >= 2:
                    s2 = max(float(np.var(ys, ddof=1)), 0.0)
                    r_bern = math.sqrt(2.0 * s2 * log_b / h_i) + (14.0 * log_b) / (3.0 * (h_i - 1))
                else:
                    r_bern = float("inf")
                if bound == "hoeffding":
                    radii[i] = r_hoeff
                elif bound == "empirical_bernstein":
                    radii[i] = r_bern
                else:
                    # Auto: split union bound delta/2 to pick tightest certified radius
                    log_h2 = math.log(4.0 * L / self.delta)
                    log_b2 = math.log(8.0 * L / self.delta)
                    rh = math.sqrt(2.0 * log_h2 / h_i)
                    rb = (
                        math.sqrt(2.0 * max(float(np.var(ys, ddof=1)), 0.0) * log_b2 / h_i)
                        + (14.0 * log_b2) / (3.0 * (h_i - 1))
                        if h_i >= 2
                        else float("inf")
                    )
                    radii[i] = min(rh, rb)
            used_bound = bound

        ham_val = None
        ham_rad = None
        if coeffs is not None:
            c = _validate_real_vector(coeffs, "coeffs", expected_len=L)
            nz = c != 0.0
            if np.any(nz):
                ham_val = float(np.dot(c[nz], values[nz]))
                ham_rad = float(np.dot(np.abs(c[nz]), radii[nz]))
            else:
                ham_val = 0.0
                ham_rad = 0.0

        return DerandomizedShadowEstimate(
            observables=self.observables,
            values=values,
            confidence_radii=radii,
            hit_counts=hits,
            bound_type=used_bound,
            delta=self.delta,
            hamiltonian_value=ham_val,
            hamiltonian_radius=ham_rad,
        )

    def parameter_shift_gradient(
        self,
        theta: np.ndarray,
        sample_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        coeffs: Sequence[float],
        *,
        shift: float = 0.5 * math.pi,
        bound: Literal["auto", "hoeffding", "empirical_bernstein", "mom"] = "auto",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shadow-assisted parameter-shift gradient with certified per-parameter radii."""
        if (
            isinstance(shift, bool)
            or not isinstance(shift, (int, float, np.number))
            or not math.isfinite(float(shift))
        ):
            raise ValidationError("shift must be a finite real number.")
        shift = float(shift)
        sin_s = math.sin(shift)
        if abs(sin_s) < 1e-12:
            raise ValidationError("Parameter-shift angle must not be a multiple of pi.")
        inv_2sin = 0.5 / sin_s
        th = _validate_real_vector(theta, "theta")
        c = _validate_real_vector(coeffs, "coeffs", expected_len=len(self.observables))
        grads = np.zeros_like(th)
        radii = np.zeros_like(th)
        for j in range(th.shape[0]):
            tp = th.copy()
            tm = th.copy()
            tp[j] += shift
            tm[j] -= shift
            est_p = self.estimate_from_outcomes(
                sample_fn(tp, self._schedule), coeffs=c, bound=bound
            )
            est_m = self.estimate_from_outcomes(
                sample_fn(tm, self._schedule), coeffs=c, bound=bound
            )
            assert est_p.hamiltonian_value is not None and est_m.hamiltonian_value is not None
            assert est_p.hamiltonian_radius is not None and est_m.hamiltonian_radius is not None
            grads[j] = inv_2sin * (est_p.hamiltonian_value - est_m.hamiltonian_value)
            radii[j] = abs(inv_2sin) * (est_p.hamiltonian_radius + est_m.hamiltonian_radius)
        return grads, radii


__all__ = [
    "DerandomizedShadowEstimate",
    "ShadowEstimatorPlan",
]

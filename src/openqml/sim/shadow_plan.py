"""Derandomized & Median-of-Means Classical Shadow Estimator (Huang-Kueng-Preskill 2020/2021)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..errors import ValidationError

_PAULI_CODE = {"I": 0, "X": 1, "Y": 2, "Z": 3}

_ASCII_TO_PAULI = np.full(256, 255, dtype=np.uint8)
_ASCII_TO_PAULI[ord("I")] = 0
_ASCII_TO_PAULI[ord("X")] = 1
_ASCII_TO_PAULI[ord("Y")] = 2
_ASCII_TO_PAULI[ord("Z")] = 3


def _pack_bits_u64(bits_01: np.ndarray) -> np.ndarray:
    """Pack a 2D boolean/0-1 array (rows, n) into contiguous uint64 words (rows, n_words)."""
    rows = bits_01.shape[0]
    packed_u8 = np.packbits(bits_01, axis=1, bitorder="little")
    rem = packed_u8.shape[1] & 7
    if rem:
        packed_u8 = np.pad(packed_u8, ((0, 0), (0, 8 - rem)), mode="constant")
    return np.ascontiguousarray(packed_u8).view(np.uint64).reshape(rows, -1)


def _u64_parity(x: np.ndarray) -> np.ndarray:
    """Return boolean odd-parity mask for each uint64 element in x."""
    x = x ^ (x >> np.uint64(32))
    x = x ^ (x >> np.uint64(16))
    x = x ^ (x >> np.uint64(8))
    x = x ^ (x >> np.uint64(4))
    x = x ^ (x >> np.uint64(2))
    x = x ^ (x >> np.uint64(1))
    return (x & np.uint64(1)).astype(bool)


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
        L = len(self.observables)
        n = len(self.observables[0])
        if n < 1:
            raise ValidationError("Observables must act on at least 1 qubit.")
        if any(len(o) != n for o in self.observables):
            raise ValidationError("All Pauli observables must have identical length.")

        try:
            raw_bytes = "".join(self.observables).encode("ascii")
        except UnicodeEncodeError as exc:
            for o in self.observables:
                if set(o) - _PAULI_CODE.keys():
                    raise ValidationError(
                        f"Invalid Pauli observable {o!r}; expected characters in I, X, Y, Z."
                    ) from exc
            raise ValidationError(
                "Invalid Pauli observable; expected characters in I, X, Y, Z."
            ) from exc

        codes = _ASCII_TO_PAULI[np.frombuffer(raw_bytes, dtype=np.uint8)].reshape(L, n)
        if np.any(codes == 255):
            bad_idx = int(np.flatnonzero(np.any(codes == 255, axis=1))[0])
            raise ValidationError(
                f"Invalid Pauli observable {self.observables[bad_idx]!r}; "
                "expected characters in I, X, Y, Z."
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

        # Encode observables as contiguous uint8 array (L, n) in {0:I, 1:X, 2:Y, 3:Z}
        self._obs_codes = np.ascontiguousarray(codes, dtype=np.uint8)
        self._obs_weights = np.count_nonzero(self._obs_codes, axis=1).astype(np.int64)
        self._supp_packed: np.ndarray | None = None
        self._hit_obs_idx: np.ndarray | None = None
        self._hit_shot_idx: np.ndarray | None = None
        self._hit_offsets: np.ndarray | None = None
        self._schedule, self._hits = self._build_schedule_and_hits()
        self._hit_counts = np.count_nonzero(self._hits, axis=0).astype(np.int64)

    @property
    def schedule(self) -> np.ndarray:
        return self._schedule.copy()

    @property
    def hit_counts(self) -> np.ndarray:
        return self._hit_counts.copy()

    def _ensure_sparse_hit_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lazily build bit-packed observable supports and CSR-ordered hit index pairs."""
        if self._supp_packed is None:
            self._supp_packed = _pack_bits_u64(self._obs_codes != 0)
        if (
            self._hit_obs_idx is None
            or self._hit_shot_idx is None
            or self._hit_offsets is None
        ):
            # Ordered by observable i, then shot m (contiguous slices per observable)
            obs_idx, shot_idx = np.nonzero(self._hits.T)
            self._hit_obs_idx = obs_idx.astype(np.intp, copy=False)
            self._hit_shot_idx = shot_idx.astype(np.intp, copy=False)
            offsets = np.empty(len(self.observables) + 1, dtype=np.intp)
            offsets[0] = 0
            np.cumsum(self._hit_counts, out=offsets[1:])
            self._hit_offsets = offsets
        return self._supp_packed, self._hit_obs_idx, self._hit_shot_idx, self._hit_offsets

    def _compute_hit_matrix(self, sched: np.ndarray) -> np.ndarray:
        """Compute boolean compatibility matrix of shape (M, L).

        hits[m, i] is True iff sched[m, q] == obs[i, q] for every qubit q where obs[i, q] != 0.
        """
        M, n = sched.shape
        L = self._obs_codes.shape[0]
        if M == 0 or L == 0:
            return np.zeros((M, L), dtype=bool)

        # One-hot encode non-identity Paulis into float32 for BLAS sgemm (exact for n < 2^24).
        obs_oh = np.empty((L, 3 * n), dtype=np.float32)
        obs_oh[:, 0:n] = self._obs_codes == 1
        obs_oh[:, n : 2 * n] = self._obs_codes == 2
        obs_oh[:, 2 * n : 3 * n] = self._obs_codes == 3

        sched_oh = np.empty((M, 3 * n), dtype=np.float32)
        sched_oh[:, 0:n] = sched == 1
        sched_oh[:, n : 2 * n] = sched == 2
        sched_oh[:, 2 * n : 3 * n] = sched == 3

        matches = sched_oh @ obs_oh.T
        return matches == self._obs_weights.astype(np.float32)[None, :]

    def _build_schedule_and_hits(self) -> tuple[np.ndarray, np.ndarray]:
        """Build the (M, n) schedule and corresponding (M, L) hit matrix."""
        M, n = self.n_measurements, self.num_qubits
        L = len(self.observables)
        if self.mode == "randomized_mom":
            rng = np.random.default_rng(self.seed)
            sched = rng.integers(1, 4, size=(M, n), dtype=np.uint8)
            return sched, self._compute_hit_matrix(sched)

        # HKP (2021) derandomized greedy schedule minimizing log-space Hoeffding potential
        nu = 0.5 * self.epsilon * self.epsilon
        eta = -math.expm1(-nu)
        sched = np.empty((M, n), dtype=np.uint8)
        hits_mat = np.zeros((M, L), dtype=bool)
        hits_done = np.zeros(L, dtype=np.float64)

        obs_T = np.ascontiguousarray(self._obs_codes.T)  # (n, L) uint8
        non_id_T = obs_T != 0
        # rem_after[q, i] = number of non-identity qubits of obs i strictly after qubit q
        rem_after = self._obs_weights[None, :].astype(np.int32) - np.cumsum(
            non_id_T, axis=0, dtype=np.int32
        )

        pow3_lut = 3.0 ** (-np.arange(n + 1, dtype=np.float64))
        log_step_lut = np.empty(n + 1, dtype=np.float64)
        log_step_lut[0] = -nu
        if n > 0:
            log_step_lut[1:] = np.log1p(-eta * pow3_lut[1:])
        log_unassigned_step = log_step_lut[self._obs_weights]  # (L,)

        if nu <= 30.0:
            # Linearized shifted-exponential form:
            # Minimizing log(sum_i exp(base_log[i]) * (1 - eta * p_cur[i, w])) over w in {1, 2, 3}
            # is equivalent to maximizing sum_{i in active, obs[i, q] == w} w_base[i] * 3^{-rem_after[q, i]}.
            pow3_after = pow3_lut[rem_after]  # (n, L) float64
            all_idx = np.arange(L, dtype=np.intp)

            for m in range(M):
                rem_rows = M - m - 1
                if rem_rows > 0:
                    base_log = -nu * hits_done + rem_rows * log_unassigned_step
                else:
                    base_log = -nu * hits_done
                base_shift = float(np.max(base_log))
                w_base = np.exp(base_log - base_shift)

                active = all_idx
                w_act = w_base

                for q in range(n):
                    if active.size == 0:
                        sched[m, q:] = 1
                        break
                    obs_q = obs_T[q, active]
                    nz_mask = obs_q != 0
                    if not np.any(nz_mask):
                        sched[m, q] = 1
                        continue
                    obs_nz = obs_q[nz_mask]
                    idx_nz = active[nz_mask]
                    weights_nz = w_act[nz_mask] * pow3_after[q, idx_nz]
                    scores = np.bincount(obs_nz, weights=weights_nz, minlength=4)
                    s1 = float(scores[1])
                    s2 = float(scores[2])
                    s3 = float(scores[3])
                    if s2 > s1:
                        best_w = 3 if s3 > s2 else 2
                    else:
                        best_w = 3 if s3 > s1 else 1
                    sched[m, q] = best_w
                    keep = (~nz_mask) | (obs_q == best_w)
                    active = active[keep]
                    w_act = w_act[keep]

                if active.size > 0:
                    hits_done[active] += 1.0
                    hits_mat[m, active] = True
        else:
            # High-nu log-space path (preserves full precision when exp(-nu) underflows float64)
            step_after = log_step_lut[rem_after]  # (n, L) float64
            for m in range(M):
                rem_rows = M - m - 1
                if rem_rows > 0:
                    base_log = -nu * hits_done + rem_rows * log_unassigned_step
                else:
                    base_log = -nu * hits_done
                compatible = np.ones(L, dtype=bool)
                for q in range(n):
                    obs_q = obs_T[q]
                    step_q = step_after[q]
                    best_w = 1
                    best_pot = float("inf")
                    for w in (1, 2, 3):
                        comp_w = compatible & ((obs_q == 0) | (obs_q == w))
                        log_terms = base_log + np.where(comp_w, step_q, 0.0)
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
                hits_done += compatible.astype(np.float64)
                hits_mat[m] = compatible

        return sched, hits_mat

    def build_schedule(self) -> np.ndarray:
        """Build the (M, n) Pauli measurement schedule in {1:X, 2:Y, 3:Z}."""
        sched, _ = self._build_schedule_and_hits()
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
        if np.issubdtype(raw_bits.dtype, np.integer):
            if raw_bits.size > 0 and (int(raw_bits.min()) < 0 or int(raw_bits.max()) > 1):
                raise ValidationError("bitstrings must contain only 0 and 1.")
        else:
            if not np.all(np.isfinite(raw_bits)) or np.any((raw_bits != 0) & (raw_bits != 1)):
                raise ValidationError("bitstrings must contain only 0 and 1.")

        L = len(self.observables)
        hits = self._hit_counts
        supp_packed, hit_obs_idx, hit_shot_idx, hit_offsets = self._ensure_sparse_hit_index()

        # Bit-pack measurement bitstrings into uint64 words and compute exact odd-parity
        # solely on hitting (shot, observable) pairs.
        bits_packed = _pack_bits_u64(raw_bits.astype(np.uint8, copy=False))
        if hit_obs_idx.size > 0:
            if bits_packed.shape[1] == 1:
                hit_and = bits_packed[hit_shot_idx, 0] & supp_packed[hit_obs_idx, 0]
            else:
                hit_and = np.bitwise_xor.reduce(
                    bits_packed[hit_shot_idx] & supp_packed[hit_obs_idx], axis=1
                )
            hit_parity_odd = _u64_parity(hit_and)
        else:
            hit_parity_odd = np.empty(0, dtype=bool)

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
                has_hits = hits > 0
                k_arr = np.minimum(K, np.maximum(1, hits // 2))
                safe_k = np.maximum(k_arr, 1)
                b_arr = np.where(has_hits, hits // safe_k, 1)
                safe_h = np.where(has_hits, hits.astype(np.float64), 1.0)
                safe_kf = safe_k.astype(np.float64)
                safe_bf = np.maximum(b_arr, 1).astype(np.float64)

                log_2l_d = math.log(2.0 * L / self.delta)
                log_l_d = math.log(L / self.delta)
                log_8 = math.log(8.0)

                r_k1 = np.sqrt(2.0 * log_2l_d / safe_h)
                r_kgt1 = np.sqrt((2.0 / safe_bf) * (log_8 + 2.0 * log_l_d / safe_kf))
                radii = np.where(has_hits, np.where(k_arr == 1, r_k1, r_kgt1), np.inf)

                values = np.full(L, np.nan, dtype=np.float64)
                k1_mask = has_hits & (k_arr == 1)
                if np.any(k1_mask):
                    n_neg_all = np.bincount(hit_obs_idx[hit_parity_odd], minlength=L)
                    h_k1 = hits[k1_mask].astype(np.float64)
                    values[k1_mask] = np.clip(
                        (h_k1 - 2.0 * n_neg_all[k1_mask]) / h_k1, -1.0, 1.0
                    )

                multi_idx = np.flatnonzero(has_hits & (k_arr > 1))
                for i in multi_idx:
                    h_i = int(hits[i])
                    k_i = int(k_arr[i])
                    b_i = int(b_arr[i])
                    rem = h_i - k_i * b_i
                    neg_bits = hit_parity_odd[int(hit_offsets[i]) : int(hit_offsets[i + 1])]
                    if rem == 0:
                        neg_counts = neg_bits.reshape(k_i, b_i).sum(axis=1)
                        block_means = 1.0 - (2.0 / b_i) * neg_counts
                    else:
                        split = rem * (b_i + 1)
                        bm_hi = 1.0 - (2.0 / (b_i + 1)) * neg_bits[:split].reshape(
                            rem, b_i + 1
                        ).sum(axis=1)
                        bm_lo = 1.0 - (2.0 / b_i) * neg_bits[split:].reshape(
                            k_i - rem, b_i
                        ).sum(axis=1)
                        block_means = np.concatenate((bm_hi, bm_lo))
                    values[i] = float(np.clip(np.median(block_means), -1.0, 1.0))
            else:
                B = self.n_measurements // K
                used = K * B
                # Single-shot unbiased randomized shadow estimator: 3^{w_i} * I(hit) * parity
                if used < self.n_measurements:
                    use_mask = hit_shot_idx < used
                    u_shots = hit_shot_idx[use_mask]
                    u_obs = hit_obs_idx[use_mask]
                    u_odd = hit_parity_odd[use_mask]
                else:
                    u_shots = hit_shot_idx
                    u_obs = hit_obs_idx
                    u_odd = hit_parity_odd

                flat_idx = (u_shots // B) * L + u_obs
                total_hits_blk = np.bincount(flat_idx, minlength=K * L)
                neg_hits_blk = np.bincount(flat_idx[u_odd], minlength=K * L)
                block_sums = (total_hits_blk - 2 * neg_hits_blk).reshape(K, L).astype(np.float64)
                with np.errstate(over="ignore", invalid="ignore"):
                    scales = np.power(3.0, self._obs_weights, dtype=np.float64)
                    scale_per_block = scales / B
                    block_means = np.where(
                        block_sums == 0.0,
                        0.0,
                        block_sums * scale_per_block[None, :],
                    )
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
                with np.errstate(over="ignore"):
                    radii = np.sqrt(scales * delta_factor / max(B, 1))
            used_bound: Literal["hoeffding", "empirical_bernstein", "mom", "auto"] = "mom"
        else:
            hits_f = hits.astype(np.float64)
            n_neg = np.bincount(hit_obs_idx[hit_parity_odd], minlength=L)
            has_hits = hits > 0
            safe_h = np.where(has_hits, hits_f, 1.0)
            means = np.where(has_hits, (hits_f - 2.0 * n_neg) / safe_h, np.nan)
            values = np.where(has_hits, np.clip(means, -1.0, 1.0), np.nan)

            log_h = math.log(2.0 * L / self.delta)
            log_b = math.log(4.0 * L / self.delta)
            ge2 = hits >= 2
            safe_hm1 = np.where(ge2, hits_f - 1.0, 1.0)
            # For +/-1 outcomes, sample variance s^2 = (h / (h - 1)) * (1 - mean^2) exactly.
            s2 = np.where(ge2, np.maximum((safe_h / safe_hm1) * (1.0 - means * means), 0.0), 0.0)

            if bound == "hoeffding":
                radii = np.where(has_hits, np.sqrt(2.0 * log_h / safe_h), np.inf)
            elif bound == "empirical_bernstein":
                r_bern = np.sqrt(2.0 * s2 * log_b / safe_h) + (14.0 * log_b) / (3.0 * safe_hm1)
                radii = np.where(ge2, r_bern, np.inf)
            else:
                # Auto: split union bound delta/2 to pick tightest certified radius
                log_h2 = math.log(4.0 * L / self.delta)
                log_b2 = math.log(8.0 * L / self.delta)
                rh = np.sqrt(2.0 * log_h2 / safe_h)
                rb = np.where(
                    ge2,
                    np.sqrt(2.0 * s2 * log_b2 / safe_h) + (14.0 * log_b2) / (3.0 * safe_hm1),
                    np.inf,
                )
                radii = np.where(has_hits, np.minimum(rh, rb), np.inf)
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
            hit_counts=hits.copy(),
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

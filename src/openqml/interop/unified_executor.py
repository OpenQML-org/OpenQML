"""Cross-framework unified execution session, endianness normalization, and multi-dialect
cross-validation.

Pure NumPy + OpenQML native IR/Sim implementation with zero top-level external
quantum framework dependencies.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .._random import resolve_seed
from ..errors import ValidationError, _require_choice, _require_mapping
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
)
from ..sim.dense import execute as _dense_execute
from ..sim.dense import expectation as _dense_expectation
from .universal_ir import UniversalConverter, _normalize_dialect, universal_convert

EndiannessOrder = Literal["little", "big"]
ExecutionMode = Literal["statevector", "sampler", "estimator"]

_ENDIANNESS_ORDERS: tuple[str, ...] = ("little", "big")
_EXECUTION_MODES: tuple[str, ...] = ("statevector", "sampler", "estimator")
_NON_UNITARY_OPS = (
    set(CHANNEL_GATES)
    | set(LOOP_OPERATIONS)
    | {"measure", "reset", "if_else", "classical_set", "index_error"}
)
_PAULI_TERM_RE = re.compile(
    r"^\s*([+-])?\s*(?:((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\*?\s*)?([IXYZ]+)\s*$"
)


def _validate_order(order: Any, *, name: str = "order") -> EndiannessOrder:
    if not isinstance(order, str):
        raise ValidationError(f"{name} must be a string; got {type(order).__name__}.")
    norm = order.strip().lower()
    if norm not in _ENDIANNESS_ORDERS:
        raise ValidationError(f"{name} must be one of {_ENDIANNESS_ORDERS}; got {order!r}.")
    return norm  # type: ignore[return-value]


def _validate_n_qubits(n_qubits: Any, *, name: str = "n_qubits") -> int:
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer >= 1; got {type(n_qubits).__name__}.")
    val = int(n_qubits)
    if val < 1:
        raise ValidationError(f"{name} must be >= 1; got {val}.")
    return val


def _validate_shots(shots: Any, *, name: str = "shots") -> int:
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer >= 1; got {type(shots).__name__}.")
    val = int(shots)
    if val < 1:
        raise ValidationError(f"{name} must be >= 1; got {val}.")
    return val


def _validate_real_coeff(value: Any, *, name: str = "coefficient") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationError(f"{name} must be a real number; got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValidationError(f"{name} must be finite; got {value!r}.")
    return val


def _validate_pauli_word(word: Any, n_qubits: int) -> str:
    if not isinstance(word, str) or len(word) != n_qubits or set(word) - set("IXYZ"):
        raise ValidationError(
            f"Pauli string must be a length-{n_qubits} string over I, X, Y, Z; got {word!r}."
        )
    return word


def _is_unitary_circuit(circuit: Circuit) -> bool:
    for _, op in circuit.walk_operations():
        if op.name in _NON_UNITARY_OPS:
            return False
    return True


def _tvd_from_counts(
    counts_a: Mapping[str, int],
    counts_b: Mapping[str, int],
) -> float:
    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())
    if total_a <= 0 or total_b <= 0:
        raise ValidationError("Cannot compute TVD from empty shot counts.")
    keys = set(counts_a.keys()) | set(counts_b.keys())
    return 0.5 * sum(abs(counts_a.get(k, 0) / total_a - counts_b.get(k, 0) / total_b) for k in keys)


@dataclass(frozen=True)
class NormalizedExecutionResult:
    """Unified execution result with explicit endianness metadata."""

    mode: ExecutionMode
    source_dialect: str
    endianness: EndiannessOrder
    num_qubits: int
    statevector: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    counts: dict[str, int] | None = None
    expectation: float | None = None
    shots: int | None = None
    ir_circuit: Circuit | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CrossValidationReport:
    """Multi-dialect execution consistency report."""

    source_dialect: str
    dialects: tuple[str, ...]
    num_qubits: int
    statevector_fidelities: dict[str, float]
    min_statevector_fidelity: float
    expectation_errors: dict[str, float]
    max_expectation_error: float | None
    tvd_by_dialect: dict[str, float]
    max_tvd: float
    reference_expectation: float | None = None
    dialect_expectations: dict[str, float] = field(default_factory=dict)
    passed: bool = True
    atol: float = 1e-10
    notes: tuple[str, ...] = ()


class EndiannessNormalizer:
    """Bit-order normalizer across 'little' (LSB-first) and 'big' (MSB-first) conventions."""

    @staticmethod
    def normalize_bitstrings(
        counts: Mapping[str, int] | Mapping[int, int],
        source_order: EndiannessOrder = "little",
        target_order: EndiannessOrder = "big",
        *,
        n_qubits: int | None = None,
    ) -> dict[Any, int]:
        """Convert sampling counts between 'little' (LSB-first) and 'big' (MSB-first)."""
        _require_mapping(counts, "counts")
        src = _validate_order(source_order, name="source_order")
        tgt = _validate_order(target_order, name="target_order")
        width = _validate_n_qubits(n_qubits, name="n_qubits") if n_qubits is not None else None

        if not counts:
            return {}

        keys = list(counts.keys())
        is_str = all(isinstance(k, str) for k in keys)
        is_int = all(not isinstance(k, bool) and isinstance(k, (int, np.integer)) for k in keys)
        if not (is_str or is_int):
            raise ValidationError(
                "counts keys must be uniformly bitstring str or non-negative int."
            )

        for v in counts.values():
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0:
                raise ValidationError(f"Count values must be non-negative integers; got {v!r}.")

        if is_str:
            lengths = {len(k) for k in keys}
            if len(lengths) != 1:
                raise ValidationError("All bitstring keys in counts must have the same length.")
            bit_len = next(iter(lengths))
            if bit_len == 0:
                raise ValidationError("Bitstring keys in counts must be non-empty.")
            if width is not None and bit_len != width:
                raise ValidationError(
                    f"Bitstring length {bit_len} does not match n_qubits={width}."
                )
            for k in keys:
                if set(k) - {"0", "1"}:
                    raise ValidationError(f"Invalid bitstring key {k!r}; expected '0'/'1' only.")
            out_str: dict[str, int] = {}
            flip = src != tgt
            for k, v in counts.items():
                nk = k[::-1] if flip else k
                out_str[nk] = out_str.get(nk, 0) + int(v)
            return out_str

        int_keys = [int(k) for k in keys]
        if any(k < 0 for k in int_keys):
            raise ValidationError("Integer bitstring keys must be non-negative.")
        if width is None:
            max_k = max(int_keys)
            width = max(1, max_k.bit_length())
        elif any(k >= (1 << width) for k in int_keys):
            raise ValidationError(f"Integer key exceeds n_qubits={width} range.")

        out_int: dict[int, int] = {}
        flip = src != tgt
        for k, v in counts.items():
            ik = int(k)
            if flip:
                nk = int(format(ik, f"0{width}b")[::-1], 2)
            else:
                nk = ik
            out_int[nk] = out_int.get(nk, 0) + int(v)
        return out_int

    @staticmethod
    def normalize_statevector(
        psi: Sequence[complex] | np.ndarray,
        n_qubits: int,
        source_order: EndiannessOrder = "little",
        target_order: EndiannessOrder = "big",
    ) -> np.ndarray:
        """Permute a 2^n statevector between 'little' and 'big' qubit bit-orderings."""
        nq = _validate_n_qubits(n_qubits, name="n_qubits")
        src = _validate_order(source_order, name="source_order")
        tgt = _validate_order(target_order, name="target_order")

        try:
            arr = np.asarray(psi, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise ValidationError("psi must be a 1D complex-valued array.") from exc

        if arr.ndim != 1 or arr.size != (1 << nq):
            raise ValidationError(
                f"psi must be a 1D vector of length {1 << nq}; got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValidationError("psi contains non-finite entries.")

        if src == tgt:
            return arr.copy()

        return arr.reshape((2,) * nq).transpose(tuple(reversed(range(nq)))).reshape(-1).copy()

    @staticmethod
    def _parse_observable_terms(obs: Any, n_qubits: int) -> list[tuple[str, float]]:
        if isinstance(obs, PauliString):
            return [(_validate_pauli_word(obs.paulis, n_qubits), float(obs.coefficient))]
        if isinstance(obs, Hamiltonian):
            return [
                (_validate_pauli_word(t.paulis, n_qubits), float(t.coefficient)) for t in obs.terms
            ]
        if isinstance(obs, SparsePauliString):
            if obs.num_qubits != n_qubits:
                raise ValidationError(
                    f"SparsePauliString width {obs.num_qubits} != n_qubits={n_qubits}."
                )
            return [(_dense_word(obs), float(obs.coefficient))]
        if isinstance(obs, SparseHamiltonian):
            if obs.num_qubits != n_qubits:
                raise ValidationError(
                    f"SparseHamiltonian width {obs.num_qubits} != n_qubits={n_qubits}."
                )
            return [(_dense_word(t), float(t.coefficient)) for t in obs.terms]
        if isinstance(obs, Mapping):
            if not obs:
                raise ValidationError("Observable mapping must be non-empty.")
            terms: list[tuple[str, float]] = []
            for word, coeff in obs.items():
                terms.append(
                    (
                        _validate_pauli_word(word, n_qubits),
                        _validate_real_coeff(coeff, name="observable coefficient"),
                    )
                )
            return terms
        if isinstance(obs, str):
            text = obs.strip()
            if not text:
                raise ValidationError("Observable string must be non-empty.")
            if len(text) == n_qubits and not (set(text) - set("IXYZ")):
                return [(text, 1.0)]
            # Support linear combination like "0.5*ZI - 0.3*IZ" or "1e-5*ZI - IZ"
            raw_parts = re.split(r"(?<![eE])(?=[+-])", text)
            if raw_parts and raw_parts[0] == "":
                raw_parts = raw_parts[1:]
            terms = []
            for raw_part in raw_parts:
                part = raw_part.strip()
                if not part:
                    raise ValidationError(f"Invalid empty Pauli term in observable {obs!r}.")
                m = _PAULI_TERM_RE.match(part)
                if not m:
                    raise ValidationError(f"Cannot parse Pauli term {part!r}.")
                sign_str, mag_str, word = m.group(1), m.group(2), m.group(3)
                mag = 1.0 if mag_str is None else float(mag_str)
                coeff = -mag if sign_str == "-" else mag
                terms.append(
                    (
                        _validate_pauli_word(word, n_qubits),
                        _validate_real_coeff(coeff, name="observable coefficient"),
                    )
                )
            return terms
        if isinstance(obs, (list, tuple)):
            if not obs:
                raise ValidationError("Observable sequence must be non-empty.")
            terms = []
            for item in obs:
                if isinstance(item, str):
                    m = _PAULI_TERM_RE.match(item)
                    if not m:
                        raise ValidationError(f"Cannot parse Pauli term {item!r}.")
                    sign_str, mag_str, word = m.group(1), m.group(2), m.group(3)
                    mag = 1.0 if mag_str is None else float(mag_str)
                    coeff = -mag if sign_str == "-" else mag
                    terms.append(
                        (
                            _validate_pauli_word(word, n_qubits),
                            _validate_real_coeff(coeff, name="observable coefficient"),
                        )
                    )
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    word, coeff = item
                    terms.append(
                        (
                            _validate_pauli_word(word, n_qubits),
                            _validate_real_coeff(coeff, name="observable coefficient"),
                        )
                    )
                else:
                    raise ValidationError(
                        "Observable sequence items must be Pauli strings or (word, coeff) pairs."
                    )
            return terms
        raise ValidationError(f"Unsupported observable type {type(obs).__name__}.")

    @classmethod
    def convert_observable(
        cls,
        obs: Any,
        n_qubits: int,
        *,
        source_order: EndiannessOrder = "little",
        target_order: EndiannessOrder = "little",
        target_format: str = "openqml",
    ) -> Any:
        """Convert an observable across OpenQML, dict, and list representations with bit-order
        reversal.
        """
        nq = _validate_n_qubits(n_qubits, name="n_qubits")
        src = _validate_order(source_order, name="source_order")
        tgt = _validate_order(target_order, name="target_order")
        if not isinstance(target_format, str):
            raise ValidationError(
                f"target_format must be a string; got {type(target_format).__name__}."
            )
        fmt = target_format.strip().lower()
        allowed_formats = {
            "openqml",
            "pauli",
            "pauli_string",
            "hamiltonian",
            "dict",
            "openqasm",
            "mapping",
            "list",
            "str_list",
            "pauli_list",
            "str",
            "openqasm_str",
        }
        if fmt not in allowed_formats:
            raise ValidationError(
                f"Unsupported target_format {target_format!r}. "
                f"Expected one of {sorted(allowed_formats)}."
            )

        if fmt == "openqml" and isinstance(obs, (SparsePauliString, SparseHamiltonian)):
            if obs.num_qubits != nq:
                raise ValidationError("Sparse observable width differs from the program.")
            terms = (obs,) if isinstance(obs, SparsePauliString) else obs.terms
            groups = {}
            for term in terms:
                sites = tuple(
                    sorted(
                        (nq - 1 - q, axis) if src != tgt else (q, axis) for q, axis in term.sites
                    )
                )
                groups.setdefault(sites, []).append(term.coefficient)
            combined = [
                SparsePauliString(nq, sites, value)
                for sites, coeffs in groups.items()
                if (value := math.fsum(coeffs)) != 0.0
            ] or [SparsePauliString(nq, (), 0.0)]
            return combined[0] if len(combined) == 1 else SparseHamiltonian(tuple(combined))

        raw_terms = cls._parse_observable_terms(obs, nq)
        flip = src != tgt
        grouped: dict[str, list[float]] = {}
        for word, coeff in raw_terms:
            mapped_word = word[::-1] if flip else word
            grouped.setdefault(mapped_word, []).append(coeff)

        combined: list[tuple[str, float]] = []
        for word, coeffs in grouped.items():
            total = math.fsum(coeffs)
            if total != 0.0:
                combined.append((word, total))
        if not combined:
            combined = [("I" * nq, 0.0)]

        if fmt == "openqml":
            if len(combined) == 1:
                return PauliString(combined[0][0], combined[0][1])
            return Hamiltonian(tuple(PauliString(w, c) for w, c in combined))
        if fmt == "hamiltonian":
            return Hamiltonian(tuple(PauliString(w, c) for w, c in combined))
        if fmt in {"pauli", "pauli_string"}:
            if len(combined) != 1:
                raise ValidationError(
                    f"target_format={target_format!r} requires a single-term observable; "
                    f"got {len(combined)} terms."
                )
            return PauliString(combined[0][0], combined[0][1])
        if fmt in {"dict", "openqasm", "mapping"}:
            return {w: float(c) for w, c in combined}
        if fmt in {"list", "str_list", "pauli_list"}:
            return [w if c == 1.0 else f"{c}*{w}" for w, c in combined]
        parts = []
        for idx, (w, c) in enumerate(combined):
            if idx == 0:
                if c == 1.0:
                    parts.append(w)
                elif c == -1.0:
                    parts.append(f"-{w}")
                else:
                    parts.append(f"{c}*{w}")
            elif c < 0.0:
                mag = -c
                parts.append(f" - {w}" if mag == 1.0 else f" - {mag}*{w}")
            else:
                parts.append(f" + {w}" if c == 1.0 else f" + {c}*{w}")
        return "".join(parts)


class UnifiedExecutionSession:
    """Unified execution session accepting any IR/QASM/JSON-IR dialect with cross-validation."""

    def __init__(
        self,
        *,
        backend: str | Any = "numpy",
        output_order: EndiannessOrder = "big",
        observable_order: EndiannessOrder = "big",
        shots: int = 4096,
        seed: int | None = None,
        atol: float = 1e-10,
    ) -> None:
        self.output_order: EndiannessOrder = _validate_order(output_order, name="output_order")
        self.observable_order: EndiannessOrder = _validate_order(
            observable_order, name="observable_order"
        )
        self.shots: int = _validate_shots(shots, name="shots")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
            raise ValidationError(f"seed must be an integer or None; got {type(seed).__name__}.")
        self.seed: int | None = None if seed is None else int(seed)
        self.atol: float = _validate_real_coeff(atol, name="atol")
        if self.atol <= 0.0:
            raise ValidationError(f"atol must be > 0; got {self.atol}.")
        self.backend: str | Any = "numpy"
        self.set_backend(backend)
        self._converter = UniversalConverter(atol=self.atol, allow_fallback=True)

    @staticmethod
    def _resolve_backend_info(backend: str | Any) -> tuple[str | Any, str, str]:
        if isinstance(backend, str) and backend in {"torch", "jax"}:
            return backend, backend, "CPU"
        from ..runtime.backends import get_backend

        device = get_backend(backend)
        return backend, device.name, device.capabilities.device_type

    def set_backend(self, backend: str | Any) -> None:
        """Validate and switch the active execution backend for subsequent calls."""
        self._resolve_backend_info(backend)
        self.backend = backend

    def _to_bound_ir(
        self,
        program: Any,
        *,
        source_dialect: str | None = None,
        bindings: Mapping[str, float] | None = None,
    ) -> tuple[Circuit, str]:
        circuit, detected_dialect, _ = self._converter.to_ir(
            program, source=source_dialect, bindings=bindings
        )
        if circuit.parameters:
            raise ValidationError(
                f"Circuit has unbound parameters {circuit.parameters}; provide bindings."
            )
        return circuit, detected_dialect

    def execute(
        self,
        program: Any,
        *,
        mode: ExecutionMode = "statevector",
        observable: Any = None,
        source_dialect: str | None = None,
        observable_order: EndiannessOrder | None = None,
        output_order: EndiannessOrder | None = None,
        bindings: Mapping[str, float] | None = None,
        shots: int | None = None,
        seed: int | None = None,
        backend: str | Any | None = None,
    ) -> NormalizedExecutionResult:
        "Execute any supported quantum program in 'statevector', 'sampler', or 'estimator' mode."
        chosen_mode: ExecutionMode = _require_choice(mode, _EXECUTION_MODES, "mode")  # type: ignore[assignment]
        out_order = (
            self.output_order
            if output_order is None
            else _validate_order(output_order, name="output_order")
        )
        obs_order = (
            self.observable_order
            if observable_order is None
            else _validate_order(observable_order, name="observable_order")
        )
        active_backend, backend_name, device_type = self._resolve_backend_info(
            self.backend if backend is None else backend
        )

        circuit, src_dialect = self._to_bound_ir(
            program, source_dialect=source_dialect, bindings=bindings
        )
        n_qubits = circuit.num_qubits
        base_meta: dict[str, Any] = {
            "backend": backend_name,
            "device_type": device_type,
            "source_dialect": src_dialect,
            "endianness": out_order,
            "mode": chosen_mode,
        }

        if chosen_mode == "statevector":
            if not _is_unitary_circuit(circuit):
                raise ValidationError(
                    "mode='statevector' requires a pure unitary circuit without noise channels, "
                    "reset, or mid-circuit measurements; use mode='sampler' or mode='estimator'."
                )
            dense_backend = "numpy" if active_backend in ("torch", "jax") else active_backend
            if active_backend in ("torch", "jax"):
                base_meta["requested_backend"] = backend_name
                base_meta["backend"] = "numpy"
            sim_res = _dense_execute(circuit, backend=dense_backend)
            if sim_res.statevector is None:
                raise ValidationError(
                    "mode='statevector' requires a pure unitary circuit without noise channels, "
                    "reset, or mid-circuit measurements; use mode='sampler' or mode='estimator'."
                )
            sv_big = np.asarray(sim_res.statevector, dtype=np.complex128)
            sv = EndiannessNormalizer.normalize_statevector(sv_big, n_qubits, "big", out_order)
            probs = np.abs(sv) ** 2
            return NormalizedExecutionResult(
                mode="statevector",
                source_dialect=src_dialect,
                endianness=out_order,
                num_qubits=n_qubits,
                statevector=sv,
                probabilities=probs,
                ir_circuit=circuit,
                metadata=base_meta,
            )

        if chosen_mode == "sampler":
            n_shots = self.shots if shots is None else _validate_shots(shots, name="shots")
            run_seed = self.seed if seed is None else seed
            if run_seed is not None and (
                isinstance(run_seed, bool) or not isinstance(run_seed, (int, np.integer))
            ):
                raise ValidationError(
                    f"seed must be an integer or None; got {type(run_seed).__name__}."
                )
            dense_backend = "numpy" if active_backend in ("torch", "jax") else active_backend
            if active_backend in ("torch", "jax"):
                base_meta["requested_backend"] = backend_name
                base_meta["backend"] = "numpy"
            sim_res = _dense_execute(circuit, backend=dense_backend, shots=n_shots, seed=run_seed)
            if sim_res.backend != base_meta["backend"]:
                base_meta.setdefault("requested_backend", backend_name)
                base_meta["backend"] = sim_res.backend
            raw_counts = dict(sim_res.counts)
            bit_len = (
                len(next(iter(raw_counts)))
                if raw_counts
                else (circuit.num_clbits if circuit.num_clbits > 0 else n_qubits)
            )
            counts = EndiannessNormalizer.normalize_bitstrings(
                raw_counts, "big", out_order, n_qubits=bit_len
            )
            if bit_len <= 20:
                probs: np.ndarray | None = np.zeros(1 << bit_len, dtype=np.float64)
                for bitstr, count in counts.items():
                    probs[int(bitstr, 2)] = count / float(n_shots)
            else:
                probs = None
            base_meta["shots"] = n_shots
            return NormalizedExecutionResult(
                mode="sampler",
                source_dialect=src_dialect,
                endianness=out_order,
                num_qubits=n_qubits,
                probabilities=probs,
                counts=counts,
                shots=n_shots,
                ir_circuit=circuit,
                metadata=base_meta,
            )

        # Estimator mode
        if observable is None:
            raise ValidationError("observable must be provided when mode='estimator'.")
        n_shots: int | None = None
        if shots is not None:
            n_shots = _validate_shots(shots, name="shots")
        run_seed = self.seed if seed is None else seed
        if run_seed is not None and (
            isinstance(run_seed, bool) or not isinstance(run_seed, (int, np.integer))
        ):
            raise ValidationError(
                f"seed must be an integer or None; got {type(run_seed).__name__}."
            )
        obs_openqml = EndiannessNormalizer.convert_observable(
            observable,
            n_qubits,
            source_order=obs_order,
            target_order="big",
            target_format="openqml",
        )
        backend_caps = getattr(active_backend, "capabilities", None)
        is_native_sampled_or_qpu = backend_caps is not None and (
            getattr(backend_caps, "device_type", None) == "QPU"
            or not getattr(backend_caps, "exact_expectations", True)
        )
        if n_shots is None:
            exp_val = float(_dense_expectation(circuit, obs_openqml, backend=active_backend))
        elif is_native_sampled_or_qpu:
            shot_backend = (
                active_backend.with_shots(n_shots)
                if hasattr(active_backend, "with_shots")
                else active_backend
            )
            exp_val = float(_dense_expectation(circuit, obs_openqml, backend=shot_backend))
            base_meta["shots"] = n_shots
        else:
            rng = np.random.default_rng(None if run_seed is None else int(run_seed))
            terms = (
                (obs_openqml,)
                if isinstance(obs_openqml, (PauliString, SparsePauliString))
                else obs_openqml.terms
            )
            exp_val = 0.0
            for term in terms:
                if isinstance(term, SparsePauliString):
                    identity = not term.sites
                    unit = SparsePauliString(n_qubits, term.sites, 1.0)
                else:
                    identity = set(term.paulis) <= {"I"}
                    unit = PauliString(term.paulis, 1.0)
                if identity:
                    est_term = 1.0
                else:
                    exact_mu = float(
                        np.clip(
                            _dense_expectation(circuit, unit, backend=active_backend),
                            -1.0,
                            1.0,
                        )
                    )
                    p_plus = 0.5 * (1.0 + exact_mu)
                    k_plus = int(rng.binomial(n_shots, p_plus))
                    est_term = (2.0 * k_plus - n_shots) / float(n_shots)
                exp_val += float(term.coefficient) * est_term
            base_meta["shots"] = n_shots
        base_meta["observable_order"] = obs_order
        return NormalizedExecutionResult(
            mode="estimator",
            source_dialect=src_dialect,
            endianness=out_order,
            num_qubits=n_qubits,
            expectation=exp_val,
            shots=n_shots,
            ir_circuit=circuit,
            metadata=base_meta,
        )

    run = execute

    def cross_validate_backends(
        self,
        program: Any,
        observable: Any = None,
        *,
        dialects: Sequence[str] = ("openqml", "openqasm2", "openqasm3", "json_ir"),
        bindings: Mapping[str, float] | None = None,
        shots: int = 4096,
        seed: int | None = None,
        observable_order: EndiannessOrder | None = None,
    ) -> CrossValidationReport:
        """Convert program to target dialects, execute each, and compare fidelity, expectation,
        and TVD.
        """
        seed = resolve_seed(seed)
        if isinstance(dialects, (str, bytes)) or not isinstance(dialects, Sequence) or not dialects:
            raise ValidationError("dialects must be a non-empty sequence of dialect names.")
        norm_dialects = tuple(_normalize_dialect(d, label="dialect") for d in dialects)
        n_shots = _validate_shots(shots, name="shots")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValidationError(f"seed must be an integer; got {type(seed).__name__}.")
        run_seed = int(seed)
        obs_order = (
            self.observable_order
            if observable_order is None
            else _validate_order(observable_order, name="observable_order")
        )

        ref_ir, src_dialect = self._to_bound_ir(program, bindings=bindings)
        n_qubits = ref_ir.num_qubits
        unitary = _is_unitary_circuit(ref_ir)

        cv_backend = "numpy" if self.backend in ("torch", "jax") else self.backend
        ref_sv: np.ndarray | None = None
        if unitary:
            ref_sv = np.asarray(
                _dense_execute(ref_ir, backend=cv_backend).statevector, dtype=np.complex128
            )

        ref_counts = dict(
            _dense_execute(ref_ir, backend=cv_backend, shots=n_shots, seed=run_seed).counts
        )

        obs_openqml = None
        ref_exp: float | None = None
        if observable is not None:
            obs_openqml = EndiannessNormalizer.convert_observable(
                observable,
                n_qubits,
                source_order=obs_order,
                target_order="big",
                target_format="openqml",
            )
            if unitary:
                ref_exp = float(_dense_expectation(ref_ir, obs_openqml, backend=cv_backend))

        sv_fidelities: dict[str, float] = {}
        exp_errors: dict[str, float] = {}
        dialect_exps: dict[str, float] = {}
        tvd_by_dialect: dict[str, float] = {}
        notes: list[str] = []

        for tgt_dialect in norm_dialects:
            conv_res = universal_convert(ref_ir, tgt_dialect, atol=self.atol)
            if tgt_dialect == "openqml":
                tgt_ir = conv_res.output
            else:
                tgt_ir, _ = self._to_bound_ir(conv_res.output, source_dialect=tgt_dialect)

            if unitary and ref_sv is not None and _is_unitary_circuit(tgt_ir):
                tgt_sv = np.asarray(
                    _dense_execute(tgt_ir, backend=cv_backend).statevector, dtype=np.complex128
                )
                fid = float(min(1.0, abs(np.vdot(ref_sv, tgt_sv)) ** 2))
                sv_fidelities[tgt_dialect] = fid

            tgt_counts = dict(
                _dense_execute(tgt_ir, backend=cv_backend, shots=n_shots, seed=run_seed).counts
            )
            tvd_by_dialect[tgt_dialect] = _tvd_from_counts(ref_counts, tgt_counts)

            if obs_openqml is not None and ref_exp is not None and _is_unitary_circuit(tgt_ir):
                tgt_exp = float(_dense_expectation(tgt_ir, obs_openqml, backend=cv_backend))
                dialect_exps[tgt_dialect] = tgt_exp
                exp_errors[tgt_dialect] = abs(tgt_exp - ref_exp)

        if not unitary:
            notes.append(
                "Source circuit contains non-unitary operations; skipped "
                "statevector/estimator comparison."
            )

        min_fid = min(sv_fidelities.values()) if sv_fidelities else 1.0
        max_err = max(exp_errors.values()) if exp_errors else None
        max_tvd = max(tvd_by_dialect.values()) if tvd_by_dialect else 0.0
        if unitary:
            passed = (min_fid >= 1.0 - self.atol) and (max_err is None or max_err <= self.atol)
        else:
            tvd_tol = max(0.05, 5.0 / math.sqrt(n_shots))
            passed = max_tvd <= tvd_tol

        return CrossValidationReport(
            source_dialect=src_dialect,
            dialects=norm_dialects,
            num_qubits=n_qubits,
            statevector_fidelities=sv_fidelities,
            min_statevector_fidelity=min_fid,
            expectation_errors=exp_errors,
            max_expectation_error=max_err,
            tvd_by_dialect=tvd_by_dialect,
            max_tvd=max_tvd,
            reference_expectation=ref_exp,
            dialect_expectations=dialect_exps,
            passed=passed,
            atol=self.atol,
            notes=tuple(notes),
        )


__all__ = [
    "CrossValidationReport",
    "EndiannessNormalizer",
    "EndiannessOrder",
    "ExecutionMode",
    "NormalizedExecutionResult",
    "UnifiedExecutionSession",
]

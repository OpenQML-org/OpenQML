"""Quantum Fourier Expressivity Analysis & Data Re-Uploading Hybrid Layers.

Grounded in Schuld, Sweke & Meyer (Phys. Rev. A 103, 032430, 2021):
parameterized quantum circuits with data re-uploading evaluate exact truncated
Fourier series

    f_theta(x) = sum_{omega in Omega} c_omega(theta) exp(i * omega * x),

whose accessible frequency spectrum Omega grows with the number of re-uploading
encoding layers and parallel encoding qubits. This module provides:

- `accessible_frequencies`: exact Minkowski-sum frequency spectrum from
  encoding generator eigenvalues.
- `quantum_fourier_spectrum`: exact Nyquist-grid DFT extraction of Fourier
  coefficients c_omega(theta), Parseval energy, effective bandwidth, spectral
  entropy, and reconstruction error.
- `build_reuploading_circuit`: hardware-friendly data re-uploading ansatz with
  optional per-layer trainable frequency scaling and entangling blocks.
- `DataReuploadingLayer`: native PyTorch hybrid layer (`nn.Module`) with
  trainable frequency scaling, barren-plateau-aware initialization, exact
  end-to-end autograd, and on-demand Fourier spectrum diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import MissingDependencyError, ValidationError
from ..ir.core import Circuit
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Parameter
from ..sim.dense import expectation
from .init_strategies import gaussian_small_angle_init, identity_block_init


@dataclass(frozen=True)
class FourierSpectrumReport:
    """Exact Fourier decomposition of a univariate slice of a quantum model."""

    frequencies: np.ndarray
    coefficients: np.ndarray
    amplitudes: np.ndarray
    parseval_energy: float
    effective_bandwidth: float
    spectral_entropy: float
    dominant_frequencies: tuple[int | float, ...]
    reconstruction_error: float

    def to_dict(self) -> dict[str, Any]:
        is_int = np.issubdtype(self.frequencies.dtype, np.integer)
        return {
            "frequencies": [int(f) if is_int else float(f) for f in self.frequencies],
            "amplitudes": [float(a) for a in self.amplitudes],
            "parseval_energy": float(self.parseval_energy),
            "effective_bandwidth": float(self.effective_bandwidth),
            "spectral_entropy": float(self.spectral_entropy),
            "dominant_frequencies": list(self.dominant_frequencies),
            "reconstruction_error": float(self.reconstruction_error),
        }


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValidationError(f"{name} must be a positive integer.")
    ival = int(val)
    if ival < 1:
        raise ValidationError(f"{name} must be >= 1.")
    return ival


def accessible_frequencies(
    num_encodings: int,
    generator_eigenvalues: Sequence[float] = (-0.5, 0.5),
    *,
    tol: float = 1e-9,
) -> np.ndarray:
    """Compute the exact accessible frequency set Omega of a data re-uploading circuit.

    For R encoding gates exp(-i x G_r) with generator spectrum Lambda = {lambda_j},
    the accessible frequencies are all pairwise differences of R-fold sums of
    eigenvalues: Omega = { sum_r (lambda_{j_r} - lambda_{k_r}) }.
    For standard Pauli rotation generators (eigenvalues {-1/2, +1/2}),
    Omega = {-R, -R+1, ..., 0, ..., R-1, R} (2R + 1 integer harmonics).
    """
    r = _validate_positive_int(num_encodings, "num_encodings")
    if (
        isinstance(tol, (bool, np.bool_))
        or not isinstance(tol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(tol))
        or float(tol) <= 0.0
    ):
        raise ValidationError("tol must be a finite positive float.")
    tol = float(tol)
    eigs = np.asarray(generator_eigenvalues, dtype=np.float64).reshape(-1)
    if eigs.size < 2 or not np.all(np.isfinite(eigs)):
        raise ValidationError("generator_eigenvalues must contain at least 2 finite real values.")
    # Pairwise differences for a single encoding gate
    single_diffs = np.unique(np.round((eigs[:, None] - eigs[None, :]).reshape(-1) / tol) * tol)
    current = single_diffs.copy()
    for _ in range(r - 1):
        combined = (current[:, None] + single_diffs[None, :]).reshape(-1)
        current = np.unique(np.round(combined / tol) * tol)
    # Snap near-integers cleanly
    nearest = np.round(current)
    current = np.where(np.abs(current - nearest) < 1e-9, nearest, current)
    return np.sort(current)


def _extract_frequency_scales(
    circuit: Circuit,
    param_name: str,
    base_bindings: Mapping[str, float],
) -> list[tuple[float, str]]:
    scales: list[tuple[float, str]] = []
    b0 = dict(base_bindings)
    b0[param_name] = 0.0
    b1 = dict(base_bindings)
    b1[param_name] = 1.0
    for op in circuit.operations:
        op_name = op.name.lower()
        for expr in op.params:
            if param_name in getattr(expr, "parameters", ()):
                if hasattr(expr, "evaluate"):
                    v0 = float(expr.evaluate(b0))
                    v1 = float(expr.evaluate(b1))
                    if not (math.isfinite(v0) and math.isfinite(v1)):
                        raise ValidationError("Bindings must produce finite parameter values.")
                    scales.append((abs(v1 - v0), op_name))
                else:
                    scales.append((1.0, op_name))
    return scales


def _effective_frequency_bound(
    circuit: Circuit,
    param_name: str,
    base_bindings: Mapping[str, float],
) -> int:
    scales = _extract_frequency_scales(circuit, param_name, base_bindings)
    total_scale = sum(s for s, _ in scales)
    return max(1, int(math.ceil(total_scale - 1e-12)))


def _deduplicate_frequencies(vals: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    sorted_vals = np.sort(np.asarray(vals, dtype=np.float64).reshape(-1))
    if sorted_vals.size == 0:
        return np.array([0.0], dtype=np.float64)
    merged: list[float] = []
    cluster_sum = float(sorted_vals[0])
    cluster_cnt = 1
    cluster_ref = float(sorted_vals[0])
    for v in sorted_vals[1:]:
        vf = float(v)
        if abs(vf - cluster_ref) <= tol:
            cluster_sum += vf
            cluster_cnt += 1
        else:
            mean_v = cluster_sum / float(cluster_cnt)
            merged.append(0.0 if abs(mean_v) <= tol else mean_v)
            cluster_sum = vf
            cluster_cnt = 1
            cluster_ref = vf
    mean_v = cluster_sum / float(cluster_cnt)
    merged.append(0.0 if abs(mean_v) <= tol else mean_v)
    return np.asarray(merged, dtype=np.float64)


def _noninteger_accessible_frequencies(
    scales: Sequence[tuple[float, str]],
    tol: float = 1e-9,
) -> np.ndarray:
    current = np.array([0.0], dtype=np.float64)
    for s, op_name in scales:
        if s <= 1e-12:
            continue
        if op_name in {"crx", "cry", "crz"}:
            diffs = np.array([-s, -0.5 * s, 0.0, 0.5 * s, s], dtype=np.float64)
        else:
            diffs = np.array([-s, 0.0, s], dtype=np.float64)
        combined = (current[:, None] + diffs[None, :]).reshape(-1)
        current = _deduplicate_frequencies(combined, tol=tol)
    return current


def quantum_fourier_spectrum(
    circuit: Circuit,
    input_param: str,
    observable: PauliString | Hamiltonian,
    bindings: Mapping[str, float] | None = None,
    *,
    max_frequency: int | None = None,
    verify_samples: int = 5,
) -> FourierSpectrumReport:
    """Extract Fourier coefficients using a DFT or a Vandermonde solve.

    For integer frequency scales, evaluates f(x) = <0|U^dag(x, theta) O U(x, theta)|0> on
    M = 2*K + 1 equally spaced points in [0, 2*pi) and applies an exact centered DFT.
    For non-integer trainable frequency scales, constructs the exact Minkowski-sum frequency
    set Omega and solves the oversampled Vandermonde least-squares system.
    """
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    pname = str(input_param)
    if pname not in circuit.parameters:
        raise ValidationError(f"input_param {pname!r} is not a parameter of circuit.")
    base_bindings = {str(k): float(v) for k, v in (bindings or {}).items()}
    missing = [p for p in circuit.parameters if p != pname and p not in base_bindings]
    if missing:
        raise ValidationError(f"Missing bindings for non-input parameters: {missing}.")

    scales = _extract_frequency_scales(circuit, pname, base_bindings)
    all_integer_scales = True
    for s, op_name in scales:
        if s <= 1e-12:
            continue
        unit_step = 0.5 * s if op_name in {"crx", "cry", "crz"} else s
        if abs(unit_step - round(unit_step)) > 1e-9:
            all_integer_scales = False
            break

    if all_integer_scales:
        if max_frequency is None:
            k_max = max(1, int(math.ceil(sum(s for s, _ in scales) - 1e-12)))
        else:
            k_max = _validate_positive_int(max_frequency, "max_frequency")

        m_grid = 2 * k_max + 1
        xs = np.linspace(0.0, 2.0 * math.pi, m_grid, endpoint=False, dtype=np.float64)
        ys = np.empty(m_grid, dtype=np.float64)
        for idx, x_val in enumerate(xs):
            b = dict(base_bindings)
            b[pname] = float(x_val)
            ys[idx] = float(np.real(expectation(circuit, observable, b)))

        # Exact centered DFT: c_omega = (1/M) sum_m f(x_m) exp(-i omega x_m)
        raw_fft = np.fft.fft(ys) / float(m_grid)
        freqs_raw = np.fft.fftfreq(m_grid, d=1.0 / float(m_grid))
        order = np.argsort(freqs_raw)
        frequencies: np.ndarray = np.round(freqs_raw[order]).astype(np.int64)
        coefficients = raw_fft[order].astype(np.complex128)
    else:
        omega = _noninteger_accessible_frequencies(scales, tol=1e-9)
        if max_frequency is not None:
            k_max = _validate_positive_int(max_frequency, "max_frequency")
            filtered = omega[np.abs(omega) <= float(k_max) + 1e-9]
            omega = filtered if filtered.size > 0 else np.array([0.0], dtype=np.float64)

        n_freq = int(omega.size)
        diffs = np.diff(omega)
        min_gap = float(np.min(diffs)) if diffs.size > 0 else 1.0
        span = min(max(2.0 * math.pi, 2.0 * math.pi / max(min_gap, 0.05)), 200.0 * math.pi)
        m_grid = max(2 * n_freq + 5, 25)
        rng_grid = np.random.default_rng(12345)
        step_x = span / float(m_grid)
        xs = (
            np.arange(m_grid, dtype=np.float64) + rng_grid.uniform(0.1, 0.9, size=m_grid)
        ) * step_x
        ys = np.empty(m_grid, dtype=np.float64)
        for idx, x_val in enumerate(xs):
            b = dict(base_bindings)
            b[pname] = float(x_val)
            ys[idx] = float(np.real(expectation(circuit, observable, b)))

        vand = np.exp(1j * np.outer(xs, omega))
        coeffs_ls, _, _, _ = np.linalg.lstsq(vand, ys, rcond=None)
        frequencies = omega.astype(np.float64)
        coefficients = coeffs_ls.astype(np.complex128)

    amplitudes = np.abs(coefficients)

    power = amplitudes**2
    parseval_energy = float(np.sum(power))
    if parseval_energy > 1e-30:
        probs = power / parseval_energy
        nonzero = probs[probs > 1e-30]
        spectral_entropy = float(-np.sum(nonzero * np.log(nonzero)))
        effective_bandwidth = float(np.sum(probs * np.abs(frequencies)))
    else:
        spectral_entropy = 0.0
        effective_bandwidth = 0.0

    # Top non-negative dominant frequencies by amplitude (combining +omega and -omega)
    nonneg_mask = frequencies >= 0
    nonneg_freqs = frequencies[nonneg_mask]
    nonneg_amps = amplitudes[nonneg_mask]
    dom_order = np.argsort(-nonneg_amps)
    is_int_freq = np.issubdtype(frequencies.dtype, np.integer)
    dominant: tuple[int | float, ...] = tuple(
        int(nonneg_freqs[i]) if is_int_freq else float(nonneg_freqs[i])
        for i in dom_order[: min(5, len(dom_order))]
        if nonneg_amps[i] > 1e-10
    )

    # Independent off-grid reconstruction check
    max_rec_err = 0.0
    if verify_samples > 0:
        rng = np.random.default_rng(0)
        test_xs = rng.uniform(0.0, 2.0 * math.pi, size=int(verify_samples))
        for x_t in test_xs:
            b = dict(base_bindings)
            b[pname] = float(x_t)
            exact_y = float(np.real(expectation(circuit, observable, b)))
            recon_y = float(np.real(np.sum(coefficients * np.exp(1j * frequencies * x_t))))
            max_rec_err = max(max_rec_err, abs(exact_y - recon_y))

    return FourierSpectrumReport(
        frequencies=frequencies,
        coefficients=coefficients,
        amplitudes=amplitudes,
        parseval_energy=parseval_energy,
        effective_bandwidth=effective_bandwidth,
        spectral_entropy=spectral_entropy,
        dominant_frequencies=dominant,
        reconstruction_error=max_rec_err,
    )


def build_reuploading_circuit(
    num_qubits: int,
    num_layers: int,
    input_dim: int,
    *,
    entangler: str = "rzz",
    trainable_frequencies: bool = True,
) -> tuple[Circuit, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Construct a data re-uploading ansatz with optional trainable frequency scaling.

    Returns ``(circuit, input_params, weight_params, frequency_params)`` where:
    - Each layer l in [0, num_layers) encodes input feature
      ``x_{(l * num_qubits + q) % input_dim}`` via
      ``RY(freq_{l,q} * x_{(l * num_qubits + q) % input_dim}, q)`` (or
      ``RY(x_{(l * num_qubits + q) % input_dim}, q)`` when ``trainable_frequencies=False``),
    - Followed by trainable local ``RY``/``RZ`` rotations and nearest-neighbor
      entangling gates (``rzz`` or ``cz``).
    """
    n_q = _validate_positive_int(num_qubits, "num_qubits")
    n_l = _validate_positive_int(num_layers, "num_layers")
    n_in = _validate_positive_int(input_dim, "input_dim")
    if n_l * n_q < n_in:
        raise ValidationError(
            f"Total encoding slots (num_layers * num_qubits = {n_l * n_q}) must be >= "
            f"input_dim ({n_in})."
        )
    if entangler not in {"rzz", "cz"}:
        raise ValidationError(f"Unsupported entangler {entangler!r}; choose 'rzz' or 'cz'.")

    x_params = tuple(Parameter(f"x_{i}") for i in range(n_in))
    input_names = tuple(p.name for p in x_params)
    weight_names: list[str] = []
    freq_names: list[str] = []

    c = Circuit(n_q)
    for layer in range(n_l):
        # Data re-uploading encoding block
        for q in range(n_q):
            feat = x_params[(layer * n_q + q) % n_in]
            if trainable_frequencies:
                fp = Parameter(f"freq_l{layer}_q{q}")
                freq_names.append(fp.name)
                c = c.ry(fp * feat, q)
            else:
                c = c.ry(feat, q)
        # Variational trainable block
        for q in range(n_q):
            wy = Parameter(f"wy_l{layer}_q{q}")
            wz = Parameter(f"wz_l{layer}_q{q}")
            weight_names.extend((wy.name, wz.name))
            c = c.ry(wy, q).rz(wz, q)
        # Entangling brick-wall / ring layer
        if n_q > 1:
            start = layer % 2
            pairs = [(q, q + 1) for q in range(start, n_q - 1, 2)]
            if not pairs:
                pairs = [(0, 1)]
            for q0, q1 in pairs:
                if entangler == "rzz":
                    we = Parameter(f"wzz_l{layer}_q{q0}_{q1}")
                    weight_names.append(we.name)
                    c = c.rzz(we, q0, q1)
                else:
                    c = c.cz(q0, q1)

    return c, input_names, tuple(weight_names), tuple(freq_names)


def _create_torch_data_reuploading_layer():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise MissingDependencyError("PyTorch is required for DataReuploadingLayer.") from exc
    from .interfaces.torch import QuantumLayer

    class _DataReuploadingLayer(nn.Module):
        """Native PyTorch Data Re-Uploading Quantum Layer with trainable frequency scaling."""

        def __init__(
            self,
            num_qubits: int,
            input_dim: int,
            *,
            num_layers: int = 3,
            observables: Sequence[PauliString | Hamiltonian] | None = None,
            entangler: str = "rzz",
            trainable_frequencies: bool = True,
            init_strategy: str = "gaussian",
            seed: int = 0,
        ) -> None:
            super().__init__()
            circuit, input_names, weight_names, freq_names = build_reuploading_circuit(
                num_qubits,
                num_layers,
                input_dim,
                entangler=entangler,
                trainable_frequencies=trainable_frequencies,
            )
            if observables is None:
                obs_list = tuple(
                    PauliString("".join("Z" if j == q else "I" for j in range(num_qubits)))
                    for q in range(num_qubits)
                )
            else:
                obs_list = tuple(observables)
            self.circuit = circuit
            self.input_params = input_names
            self.weight_params = weight_names
            self.frequency_params = freq_names
            self.observables = obs_list
            self.num_qubits = num_qubits
            self.num_layers = num_layers
            self.input_dim = input_dim

            all_trainable = weight_names + freq_names
            self.quantum = QuantumLayer(
                circuit,
                observables=obs_list,
                input_parameters=input_names,
                weight_parameters=all_trainable,
            )
            # Initialize variational weights with barren-plateau-aware init, frequencies near 1.0
            with torch.no_grad():
                if init_strategy == "identity_block":
                    raw_init = identity_block_init(circuit, seed=seed)
                elif init_strategy == "gaussian":
                    raw_init = gaussian_small_angle_init(circuit, seed=seed)
                else:
                    raise ValidationError("init_strategy must be 'gaussian' or 'identity_block'.")
                name_to_val = dict(zip(circuit.parameters, raw_init, strict=False))
                init_vec = []
                for wn in weight_names:
                    init_vec.append(float(name_to_val.get(wn, 0.0)))
                for _fn in freq_names:
                    init_vec.append(1.0)
                w_tensor = torch.tensor(
                    init_vec, dtype=self.quantum.weights.dtype, device=self.quantum.weights.device
                )
                self.quantum.weights.copy_(w_tensor)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quantum(x)

        def analyze_spectrum(
            self,
            input_index: int = 0,
            observable_index: int = 0,
            *,
            fixed_inputs: Sequence[float] | None = None,
            max_frequency: int | None = None,
        ) -> FourierSpectrumReport:
            """Extract the exact Fourier spectrum of this layer along `input_index`."""
            if not (0 <= input_index < self.input_dim):
                raise ValidationError(f"input_index must be in [0, {self.input_dim}).")
            if not (0 <= observable_index < len(self.observables)):
                raise ValidationError(f"observable_index must be in [0, {len(self.observables)}).")
            weights_np = self.quantum.weights.detach().to(torch.float64).cpu().numpy().reshape(-1)
            all_trainable = self.weight_params + self.frequency_params
            bindings = {
                name: float(val) for name, val in zip(all_trainable, weights_np, strict=False)
            }
            base_x = (
                [0.0] * self.input_dim if fixed_inputs is None else [float(v) for v in fixed_inputs]
            )
            if len(base_x) != self.input_dim:
                raise ValidationError(f"fixed_inputs must have length {self.input_dim}.")
            for i, name in enumerate(self.input_params):
                if i != input_index:
                    bindings[name] = base_x[i]
            return quantum_fourier_spectrum(
                self.circuit,
                self.input_params[input_index],
                self.observables[observable_index],
                bindings,
                max_frequency=max_frequency,
            )

    return _DataReuploadingLayer


def DataReuploadingLayer(
    num_qubits: int,
    input_dim: int,
    *,
    num_layers: int = 3,
    observables: Sequence[PauliString | Hamiltonian] | None = None,
    entangler: str = "rzz",
    trainable_frequencies: bool = True,
    init_strategy: str = "gaussian",
    seed: int = 0,
):
    """Instantiate a native PyTorch Data Re-Uploading Quantum Layer."""
    cls = _create_torch_data_reuploading_layer()
    return cls(
        num_qubits=num_qubits,
        input_dim=input_dim,
        num_layers=num_layers,
        observables=observables,
        entangler=entangler,
        trainable_frequencies=trainable_frequencies,
        init_strategy=init_strategy,
        seed=seed,
    )


def jax_reuploading_layer(
    num_qubits: int,
    input_dim: int,
    *,
    num_layers: int = 3,
    observables: Sequence[PauliString | Hamiltonian] | None = None,
    entangler: str = "rzz",
    trainable_frequencies: bool = True,
    init_strategy: str = "gaussian",
    seed: int = 0,
):
    """Build a native JAX Data Re-Uploading Quantum Layer compatible with jit/grad/vmap/Optax.

    Returns ``(init_weights, apply_fn, metadata)`` where ``apply_fn(inputs, weights)``
    evaluates exact quantum expectations natively in JAX.
    """
    try:
        import jax.numpy as jnp
    except ImportError as exc:
        raise MissingDependencyError("JAX is required for jax_reuploading_layer.") from exc
    from .interfaces.jax import QuantumLayer as JaxQuantumLayer

    circuit, input_names, weight_names, freq_names = build_reuploading_circuit(
        num_qubits,
        num_layers,
        input_dim,
        entangler=entangler,
        trainable_frequencies=trainable_frequencies,
    )
    if observables is None:
        obs_list = tuple(
            PauliString("".join("Z" if j == q else "I" for j in range(num_qubits)))
            for q in range(num_qubits)
        )
    else:
        obs_list = tuple(observables)

    all_trainable = weight_names + freq_names
    q_layer = JaxQuantumLayer(
        circuit,
        observables=obs_list,
        input_parameters=input_names,
        weight_parameters=all_trainable,
    )
    if init_strategy == "identity_block":
        raw_init = identity_block_init(circuit, seed=seed)
    elif init_strategy == "gaussian":
        raw_init = gaussian_small_angle_init(circuit, seed=seed)
    else:
        raise ValidationError("init_strategy must be 'gaussian' or 'identity_block'.")
    name_to_val = dict(zip(circuit.parameters, raw_init, strict=False))
    init_vec = [float(name_to_val.get(wn, 0.0)) for wn in weight_names] + [1.0] * len(freq_names)
    init_weights = jnp.asarray(init_vec, dtype=jnp.float32)

    def apply_fn(inputs, weights):
        return q_layer(weights, inputs)

    meta = {
        "circuit": circuit,
        "input_params": input_names,
        "weight_params": weight_names,
        "frequency_params": freq_names,
        "observables": obs_list,
    }
    return init_weights, apply_fn, meta


__all__ = [
    "DataReuploadingLayer",
    "jax_reuploading_layer",
    "FourierSpectrumReport",
    "accessible_frequencies",
    "build_reuploading_circuit",
    "quantum_fourier_spectrum",
]

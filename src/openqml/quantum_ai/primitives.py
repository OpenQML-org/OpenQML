"""Linear algebra and circuit primitives in OpenQML wire order (wire 0 is the MSB)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..errors import ValidationError
from ..ir import Circuit, CircuitBuilder

I2: np.ndarray = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y: np.ndarray = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z: np.ndarray = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
H: np.ndarray = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


def rx(theta: float) -> np.ndarray:
    """Single-qubit X rotation gate exp(-i theta X / 2)."""
    c = np.cos(0.5 * theta)
    s = np.sin(0.5 * theta)
    return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)


def ry(theta: float) -> np.ndarray:
    """Single-qubit Y rotation gate exp(-i theta Y / 2)."""
    c = np.cos(0.5 * theta)
    s = np.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz(theta: float) -> np.ndarray:
    """Single-qubit Z rotation gate exp(-i theta Z / 2)."""
    e_neg = np.exp(-0.5j * theta)
    e_pos = np.exp(0.5j * theta)
    return np.array([[e_neg, 0.0], [0.0, e_pos]], dtype=np.complex128)


def rot3(phi: float, theta: float, omega: float) -> np.ndarray:
    """Universal SU(2) rotation Rz(omega) @ Ry(theta) @ Rz(phi)."""
    return rz(omega) @ ry(theta) @ rz(phi)


def kron_all(matrices: list[np.ndarray]) -> np.ndarray:
    """Compute Kronecker product M_0 (x) M_1 (x) ... (x) M_{n-1}."""
    out = matrices[0]
    for mat in matrices[1:]:
        out = np.kron(out, mat)
    return out


def zero_state(num_qubits: int) -> np.ndarray:
    """Return |0...0> statevector of dimension 2**num_qubits."""
    psi = np.zeros(1 << num_qubits, dtype=np.complex128)
    psi[0] = 1.0
    return psi


def state_to_density(psi: np.ndarray) -> np.ndarray:
    """Convert pure statevector |psi> to density matrix |psi><psi|."""
    psi_c = np.asarray(psi, dtype=np.complex128).reshape(-1)
    return np.outer(psi_c, np.conj(psi_c))


def normalize_state(psi: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a statevector safely."""
    norm = float(np.linalg.norm(psi))
    if norm < eps:
        out = np.zeros_like(psi, dtype=np.complex128)
        out[0] = 1.0
        return out
    return psi / norm


def state_purity(rho: np.ndarray) -> float:
    """Compute Tr(rho^2) in [1/d, 1]."""
    return float(np.real(np.trace(rho @ rho)))


def apply_single_qubit_gate_to_state(
    psi: np.ndarray,
    gate: np.ndarray,
    wire: int,
    num_qubits: int,
) -> np.ndarray:
    """Apply a 2x2 gate to ``wire`` (big-endian MSB=0) of statevector ``psi``."""
    tensor = psi.reshape((2,) * num_qubits)
    tensor = np.tensordot(gate, tensor, axes=([1], [wire]))
    tensor = np.moveaxis(tensor, 0, wire)
    return tensor.reshape(-1)


def apply_cnot_to_state(
    psi: np.ndarray,
    control: int,
    target: int,
    num_qubits: int,
) -> np.ndarray:
    """Apply CNOT(control -> target) in big-endian wire order."""
    tensor = psi.reshape((2,) * num_qubits).copy()
    idx_c1 = [slice(None)] * num_qubits
    idx_c1[control] = 1
    sub = tensor[tuple(idx_c1)]
    # Target axis index inside sub after removing control axis
    t_axis = target if target < control else target - 1
    sub = np.flip(sub, axis=t_axis)
    tensor[tuple(idx_c1)] = sub
    return tensor.reshape(-1)


def apply_rzz_to_state(
    psi: np.ndarray,
    wire_a: int,
    wire_b: int,
    theta: float,
    num_qubits: int,
) -> np.ndarray:
    """Apply exp(-i theta/2 Z_a Z_b) diagonal entangling gate."""
    dim = 1 << num_qubits
    indices = np.arange(dim, dtype=np.int64)
    bit_a = (indices >> (num_qubits - 1 - wire_a)) & 1
    bit_b = (indices >> (num_qubits - 1 - wire_b)) & 1
    parity = 1.0 - 2.0 * (bit_a ^ bit_b)  # +1 if same, -1 if different
    phases = np.exp(-0.5j * theta * parity)
    return psi * phases


def _ring_cnot_pairs(num_qubits: int) -> Iterator[tuple[int, int]]:
    if num_qubits > 1:
        for control in range(num_qubits):
            yield control, (control + 1) % num_qubits


def build_ring_cnot_unitary(num_qubits: int) -> np.ndarray:
    """Construct the exact 2^n x 2^n ring-entangling CNOT ladder unitary."""
    dim = 1 << num_qubits
    u = np.eye(dim, dtype=np.complex128)
    for col in range(dim):
        vec = u[:, col]
        for control, target in _ring_cnot_pairs(num_qubits):
            vec = apply_cnot_to_state(vec, control, target, num_qubits)
        u[:, col] = vec
    return u


def build_hardware_efficient_unitary(params: np.ndarray, num_qubits: int) -> np.ndarray:
    """Build an L-layer strongly entangling unitary U(params) of shape (2^n, 2^n).

    ``params`` has shape ``(layers, num_qubits, 3)`` corresponding to
    ``rot3(phi, theta, omega)`` per qubit followed by a ring CNOT ladder.
    """
    layers = params.shape[0]
    dim = 1 << num_qubits
    ring_cnot = build_ring_cnot_unitary(num_qubits)
    u = np.eye(dim, dtype=np.complex128)
    for layer in range(layers):
        single_layer = kron_all(
            [
                rot3(
                    float(params[layer, q, 0]),
                    float(params[layer, q, 1]),
                    float(params[layer, q, 2]),
                )
                for q in range(num_qubits)
            ]
        )
        u = ring_cnot @ single_layer @ u
    return u


def apply_hardware_efficient_to_state(
    psi: np.ndarray,
    params: np.ndarray,
    num_qubits: int,
) -> np.ndarray:
    """Apply an L-layer hardware-efficient circuit directly to a statevector in O(L n 2^n)."""
    state = np.asarray(psi, dtype=np.complex128).copy()
    layers = params.shape[0]
    for layer in range(layers):
        for q in range(num_qubits):
            gate = rot3(
                float(params[layer, q, 0]),
                float(params[layer, q, 1]),
                float(params[layer, q, 2]),
            )
            state = apply_single_qubit_gate_to_state(state, gate, q, num_qubits)
        for control, target in _ring_cnot_pairs(num_qubits):
            state = apply_cnot_to_state(state, control, target, num_qubits)
    return state


def partial_trace(
    rho: np.ndarray,
    keep_wires: list[int],
    num_qubits: int,
) -> np.ndarray:
    """Compute exact partial trace Tr_{complement(keep_wires)}(rho) in big-endian order."""
    keep = sorted(keep_wires)
    trace_out = [w for w in range(num_qubits) if w not in keep]
    reshaped = rho.reshape((2,) * (2 * num_qubits))

    # Build einsum index list: bra indices 0..n-1, ket indices n..2n-1
    # Contract traced-out bra & ket pairs together.
    bra_idx = list(range(num_qubits))
    ket_idx = list(range(num_qubits, 2 * num_qubits))
    for w in trace_out:
        ket_idx[w] = bra_idx[w]

    out_idx = [bra_idx[w] for w in keep] + [ket_idx[w] for w in keep]
    reduced = np.einsum(reshaped, bra_idx + ket_idx, out_idx)
    out_dim = 1 << len(keep)
    return reduced.reshape((out_dim, out_dim))


def single_qubit_bloch_vectors(
    state: np.ndarray,
    num_qubits: int,
) -> tuple[tuple[float, float, float], ...]:
    """Return (<X>, <Y>, <Z>) Bloch vectors for every qubit from a statevector or density matrix."""
    if state.ndim == 1:
        rho = state_to_density(state)
    else:
        rho = state
    vectors: list[tuple[float, float, float]] = []
    for q in range(num_qubits):
        rho_q = partial_trace(rho, [q], num_qubits)
        bx = float(np.real(np.trace(rho_q @ X)))
        by = float(np.real(np.trace(rho_q @ Y)))
        bz = float(np.real(np.trace(rho_q @ Z)))
        vectors.append((bx, by, bz))
    return tuple(vectors)


def _append_ansatz(builder: CircuitBuilder, layers, *, byte_phase: float | None = None) -> None:
    """Emit the same gate sequence for numeric snapshots and trainable parameters."""
    for layer in layers:
        for wire, (phi, theta, omega) in enumerate(layer):
            if byte_phase is not None:
                phi = phi + byte_phase * (wire + 1)
            builder.rz(phi, wire).ry(theta, wire).rz(omega, wire)
        for control, target in _ring_cnot_pairs(builder.num_qubits):
            if byte_phase is not None:
                builder.rzz(byte_phase * 0.5, control, target)
            builder.cx(control, target)


def export_to_openqml_circuit(params: np.ndarray, num_qubits: int) -> Circuit:
    """Build an OpenQML circuit from an array of shape ``(layers, num_qubits, 3)``."""
    builder = CircuitBuilder(num_qubits)
    try:
        angles = np.asarray(params)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Expected a rectangular array of rotation angles.") from exc
    if angles.ndim != 3 or angles.shape[1:] != (builder.num_qubits, 3):
        raise ValidationError("Expected angles of shape (layers, num_qubits, 3).")
    if angles.dtype.kind not in "iuf" or not np.isfinite(angles).all():
        raise ValidationError("Rotation angles must be finite real numbers.")
    _append_ansatz(builder, angles)
    return builder.build()

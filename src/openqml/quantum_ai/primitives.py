"""Linear algebra and circuit primitives in OpenQML wire order (wire 0 is the MSB)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..errors import ValidationError
from ..ir import Circuit, CircuitBuilder

try:
    from ..sim import _cpu_kernels as _ck
except ImportError:
    _ck = None

_CNOT_MAT: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.complex128,
)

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
    c = np.cos(0.5 * theta)
    s = np.sin(0.5 * theta)
    e_sum = np.exp(0.5j * (phi + omega))
    e_diff = np.exp(0.5j * (phi - omega))
    return np.array(
        [
            [c * np.conj(e_sum), -s * e_diff],
            [s * np.conj(e_diff), c * e_sum],
        ],
        dtype=np.complex128,
    )


def _rot3_batch(params: np.ndarray) -> np.ndarray:
    """Vectorized batch SU(2) rotations Rz(omega) @ Ry(theta) @ Rz(phi) for shape (..., 3)."""
    phi = params[..., 0]
    theta = params[..., 1]
    omega = params[..., 2]
    c = np.cos(0.5 * theta)
    s = np.sin(0.5 * theta)
    e_sum = np.exp(0.5j * (phi + omega))
    e_diff = np.exp(0.5j * (phi - omega))
    out = np.empty(params.shape[:-1] + (2, 2), dtype=np.complex128)
    out[..., 0, 0] = c * np.conj(e_sum)
    out[..., 0, 1] = -s * e_diff
    out[..., 1, 0] = s * np.conj(e_diff)
    out[..., 1, 1] = c * e_sum
    return out


def kron_all(matrices: list[np.ndarray]) -> np.ndarray:
    """Compute Kronecker product M_0 (x) M_1 (x) ... (x) M_{n-1}."""
    if not matrices:
        raise ValueError("matrices must be non-empty.")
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
    arr = np.asarray(psi, dtype=np.complex128)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Quantum state must be non-empty and finite.")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < eps:
        out = np.zeros_like(arr, dtype=np.complex128)
        out.flat[0] = 1.0
        return out
    return arr / norm


def state_purity(rho: np.ndarray) -> float:
    """Compute Tr(rho^2) in [1/d, 1] in O(d^2) time without dense matrix multiplication."""
    arr = np.asarray(rho, dtype=np.complex128)
    return float(np.real(np.einsum("ij,ji->", arr, arr)))


def apply_single_qubit_gate_to_state(
    psi: np.ndarray,
    gate: np.ndarray,
    wire: int,
    num_qubits: int,
) -> np.ndarray:
    """Apply a 2x2 gate to ``wire`` (big-endian MSB=0) of statevector ``psi``."""
    if _ck is not None and num_qubits >= 1:
        state_c = np.ascontiguousarray(psi, dtype=np.complex128)
        gate_c = np.ascontiguousarray(gate, dtype=np.complex128)
        out = np.empty_like(state_c)
        _ck.apply(state_c, gate_c, out, 1 << (num_qubits - 1 - wire), 0, True)
        return out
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
    if _ck is not None and num_qubits >= 2 and wire_a != wire_b:
        out = np.array(psi, dtype=np.complex128, copy=True, order="C")
        mask_a = 1 << (num_qubits - 1 - wire_a)
        mask_b = 1 << (num_qubits - 1 - wire_b)
        _ck.apply_rzz(out, mask_a, mask_b, float(theta), True)
        return out
    dim = 1 << num_qubits
    indices = np.arange(dim, dtype=np.int64)
    bit_a = (indices >> (num_qubits - 1 - wire_a)) & 1
    bit_b = (indices >> (num_qubits - 1 - wire_b)) & 1
    parity = 1.0 - 2.0 * (bit_a ^ bit_b)
    phases = np.exp(-0.5j * theta * parity)
    return psi * phases


def _ring_cnot_pairs(num_qubits: int) -> Iterator[tuple[int, int]]:
    if num_qubits > 1:
        for control in range(num_qubits):
            yield control, (control + 1) % num_qubits


def build_ring_cnot_unitary(num_qubits: int) -> np.ndarray:
    """Construct the exact 2^n x 2^n ring-entangling CNOT ladder unitary in O(n 2^n)."""
    dim = 1 << num_qubits
    cols = np.arange(dim, dtype=np.int64)
    rows = cols.copy()
    for control, target in _ring_cnot_pairs(num_qubits):
        c_shift = num_qubits - 1 - control
        t_mask = 1 << (num_qubits - 1 - target)
        rows ^= ((rows >> c_shift) & 1) * t_mask
    u = np.zeros((dim, dim), dtype=np.complex128)
    u[rows, cols] = 1.0
    return u


def build_hardware_efficient_unitary(params: np.ndarray, num_qubits: int) -> np.ndarray:
    """Build an L-layer strongly entangling unitary U(params) of shape (2^n, 2^n).

    ``params`` has shape ``(layers, num_qubits, 3)`` corresponding to
    ``rot3(phi, theta, omega)`` per qubit followed by a ring CNOT ladder.
    """
    layers = params.shape[0]
    dim = 1 << num_qubits
    ring_cnot = build_ring_cnot_unitary(num_qubits)
    rot_mats = _rot3_batch(np.asarray(params, dtype=np.float64))
    u = np.eye(dim, dtype=np.complex128)
    for layer in range(layers):
        single_layer = kron_all([rot_mats[layer, q] for q in range(num_qubits)])
        u = ring_cnot @ single_layer @ u
    return u


def apply_hardware_efficient_to_state(
    psi: np.ndarray,
    params: np.ndarray,
    num_qubits: int,
) -> np.ndarray:
    """Apply an L-layer hardware-efficient circuit directly to a statevector in O(L n 2^n)."""
    state = np.array(psi, dtype=np.complex128, copy=True, order="C")
    layers = int(params.shape[0])
    if layers == 0 or num_qubits == 0:
        return state
    rot_mats = _rot3_batch(np.asarray(params, dtype=np.float64))
    if _ck is not None and hasattr(_ck, "execute_gate_tape"):
        ring_pairs = list(_ring_cnot_pairs(num_qubits))
        n_ring = len(ring_pairs)
        gates_per_layer = num_qubits + n_ring
        n_gates = layers * gates_per_layer
        arities = np.empty(n_gates, dtype=np.int32)
        qubits = np.zeros((n_gates, 4), dtype=np.int32)
        offsets = np.empty(n_gates, dtype=np.int64)
        total_elems = layers * (num_qubits * 4 + n_ring * 16)
        matrices = np.empty(total_elems, dtype=np.complex128)
        cnot_flat = _CNOT_MAT.ravel()
        g_idx = 0
        m_off = 0
        for layer in range(layers):
            layer_mats = rot_mats[layer].reshape(num_qubits * 4)
            arities[g_idx : g_idx + num_qubits] = 1
            qubits[g_idx : g_idx + num_qubits, 0] = np.arange(num_qubits, dtype=np.int32)
            offsets[g_idx : g_idx + num_qubits] = m_off + 4 * np.arange(num_qubits, dtype=np.int64)
            matrices[m_off : m_off + num_qubits * 4] = layer_mats
            m_off += num_qubits * 4
            g_idx += num_qubits
            for control, target in ring_pairs:
                arities[g_idx] = 2
                qubits[g_idx, 0] = control
                qubits[g_idx, 1] = target
                offsets[g_idx] = m_off
                matrices[m_off : m_off + 16] = cnot_flat
                m_off += 16
                g_idx += 1
        _ck.execute_gate_tape(state, arities, qubits, matrices, offsets, True)
        return state
    for layer in range(layers):
        for q in range(num_qubits):
            state = apply_single_qubit_gate_to_state(state, rot_mats[layer, q], q, num_qubits)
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
    arr = np.asarray(state, dtype=np.complex128)
    vectors: list[tuple[float, float, float]] = []
    if arr.ndim == 1:
        for q in range(num_qubits):
            psi_view = arr.reshape(1 << q, 2, 1 << (num_qubits - 1 - q))
            a0 = psi_view[:, 0, :]
            a1 = psi_view[:, 1, :]
            rho01 = np.vdot(a1, a0)
            p0 = float(np.real(np.vdot(a0, a0)))
            p1 = float(np.real(np.vdot(a1, a1)))
            vectors.append((float(2.0 * np.real(rho01)), float(-2.0 * np.imag(rho01)), p0 - p1))
        return tuple(vectors)

    # Direct O(n * 2^n) diagonal/off-diagonal slice contraction for density matrices
    diag = np.real(np.diag(arr))
    for q in range(num_qubits):
        left = 1 << q
        right = 1 << (num_qubits - 1 - q)
        diag_view = diag.reshape(left, 2, right)
        bz = float(np.sum(diag_view[:, 0, :]) - np.sum(diag_view[:, 1, :]))
        rho_view = arr.reshape(left, 2, right, left, 2, right)
        rho01 = np.einsum("ijij->", rho_view[:, 0, :, :, 1, :])
        vectors.append((float(2.0 * np.real(rho01)), float(-2.0 * np.imag(rho01)), bz))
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

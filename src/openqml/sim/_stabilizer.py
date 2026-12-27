"""Exact Clifford readouts, bit-packed stabilizer tableau, and terminal sampling."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from .._math import _popcount_uint
from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir._clifford import CLIFFORD_GATES
from ..ir.observables import Hamiltonian
from ..runtime._validation import validate_classical_bits, validate_shots
from ..runtime.backends import BackendCapabilities

_U64_ONE = np.uint64(1)
_U64_THREE = np.uint64(3)
_U64_ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
_ONE_WIRE_ACTIVE = frozenset(("x", "y", "z", "h", "s", "sdg", "sx", "sxdg"))
_TWO_WIRE_ACTIVE = frozenset(("cx", "cy", "cz", "swap", "iswap"))


class LayoutTooLarge(ResourceError):
    """A preflight rejection before sampling begins."""


def supported(circuit, *, sampling=False):
    measured = False
    for op in circuit.operations:
        if op.condition or op.blocks:
            return False
        if op.name == "measure" and sampling:
            measured = True
        elif op.name != "barrier" and (measured or op.name not in CLIFFORD_GATES):
            return False
    return True


def readout_workspace(width, terms):
    # Two 64-bit word-packed uint64 arrays (X, Z) per wire plus sign/output buffers.
    return 1024 + width * (32 + 16 * ((terms + 63) // 64)) + 32 * terms


def _rowsum_phase_delta(x1, z1, x2, z2):
    """Exact bitwise phase exponent sum (mod 4) for Pauli product P(x1,z1) * P(x2,z2).

    Each word packs 64 qubits in uint64. For each qubit, P(x1,z1)*P(x2,z2) = i^g P(x1^x2, z1^z2)
    with g in {-1, 0, +1}. Bits in `low` contribute +1 and bits in `neg` contribute +2 (mod 4).
    """
    u = x1 & z2
    v = z1 & x2
    low = u ^ v
    neg = (v & (x1 ^ z2)) | (u & ~(z1 | x2))
    c_low = _popcount_uint(low).sum(axis=-1, dtype=np.uint64)
    c_neg = _popcount_uint(neg).sum(axis=-1, dtype=np.uint64)
    return (c_low + (c_neg << _U64_ONE)) & _U64_THREE


def _pack_bool_matrix_to_u64(bits_2d: np.ndarray) -> np.ndarray:
    """Pack a 2D boolean/uint8 array of shape (rows, cols) into (rows, ceil(cols/64)) uint64."""
    rows, cols = bits_2d.shape
    n_u64 = max(1, (cols + 63) // 64)
    if rows == 0 or cols == 0:
        return np.zeros((rows, n_u64), dtype=np.uint64)
    packed = np.packbits(bits_2d, axis=1, bitorder="little")
    pad = n_u64 * 8 - packed.shape[1]
    if pad:
        packed = np.pad(packed, ((0, 0), (0, pad)))
    return np.ascontiguousarray(packed).view(np.uint64)


def _transpose_u64_bits(mat: np.ndarray, num_cols: int) -> np.ndarray:
    """Transpose a bit-packed uint64 matrix (R, ceil(C/64)) -> (C, ceil(R/64))."""
    num_rows = mat.shape[0]
    if num_rows == 0 or num_cols == 0:
        return np.zeros((num_cols, max(1, (num_rows + 63) // 64)), dtype=np.uint64)
    out = np.empty((num_cols, (num_rows + 63) // 64), dtype=np.uint64)
    for start in range(0, num_cols, 256):
        size = min(256, num_cols - start)
        words = mat[:, start // 64 : start // 64 + 4]
        bits = np.unpackbits(words.view(np.uint8), axis=1, count=size, bitorder="little")
        out[start : start + size] = _pack_bool_matrix_to_u64(bits.T)
    return out


class BitPackedPauliTableau:
    """64-bit word-packed Heisenberg-picture Pauli tableau for parallel conjugation.

    Stores `num_words` Hermitian Pauli operators packed 64 per `uint64` word along axis 1:
    - `x`: shape `(num_wires, n_u64)`, dtype `np.uint64`
    - `z`: shape `(num_wires, n_u64)`, dtype `np.uint64`
    - `sign`: shape `(n_u64,)`, dtype `np.uint64`
    """

    __slots__ = ("num_wires", "num_words", "n_u64", "x", "z", "sign")

    def __init__(self, num_wires: int, num_words: int):
        self.num_wires = int(num_wires)
        self.num_words = int(num_words)
        self.n_u64 = max(1, (self.num_words + 63) // 64)
        self.x = np.zeros((self.num_wires, self.n_u64), dtype=np.uint64)
        self.z = np.zeros((self.num_wires, self.n_u64), dtype=np.uint64)
        self.sign = np.zeros(self.n_u64, dtype=np.uint64)

    def propagate(self, operations, *, wire_map=None, inverse: bool = True):
        """Conjugate all packed Pauli words through Clifford operations using layer batching."""
        n_act = self.num_wires
        if n_act == 0 or self.num_words == 0:
            return
        x_arr = self.x
        z_arr = self.z
        s_arr = self.sign
        busy = bytearray(n_act)
        dirty = []
        batches = {}
        x_sign_qs = []
        z_sign_qs = []

        # Canonicalize inverse-sensitive gates once so inner flush has zero inverse branches.
        s_gate = "sdg" if inverse else "s"
        sdg_gate = "s" if inverse else "sdg"
        sx_gate = "sxdg" if inverse else "sx"
        sxdg_gate = "sx" if inverse else "sxdg"

        def _flush():
            if x_sign_qs:
                if len(x_sign_qs) == 1:
                    s_arr[:] ^= x_arr[x_sign_qs[0]]
                else:
                    s_arr[:] ^= np.bitwise_xor.reduce(
                        x_arr[np.asarray(x_sign_qs, dtype=np.intp)], axis=0
                    )
                x_sign_qs.clear()
            if z_sign_qs:
                if len(z_sign_qs) == 1:
                    s_arr[:] ^= z_arr[z_sign_qs[0]]
                else:
                    s_arr[:] ^= np.bitwise_xor.reduce(
                        z_arr[np.asarray(z_sign_qs, dtype=np.intp)], axis=0
                    )
                z_sign_qs.clear()

            for name, items in batches.items():
                if name in _ONE_WIRE_ACTIVE:
                    if len(items) == 1:
                        q = items[0]
                        xq = x_arr[q]
                        zq = z_arr[q]
                        if name == "h":
                            s_arr[:] ^= xq & zq
                            tmp = xq.copy()
                            x_arr[q] = zq
                            z_arr[q] = tmp
                        elif name == "s":
                            s_arr[:] ^= xq & zq
                            z_arr[q] = zq ^ xq
                        elif name == "sdg":
                            s_arr[:] ^= xq & ~zq
                            z_arr[q] = zq ^ xq
                        elif name == "sx":
                            s_arr[:] ^= zq & ~xq
                            x_arr[q] = xq ^ zq
                        elif name == "sxdg":
                            s_arr[:] ^= zq & xq
                            x_arr[q] = xq ^ zq
                    else:
                        idx = np.asarray(items, dtype=np.intp)
                        xq = x_arr[idx]
                        zq = z_arr[idx]
                        if name == "h":
                            s_arr[:] ^= np.bitwise_xor.reduce(xq & zq, axis=0)
                            x_arr[idx] = zq
                            z_arr[idx] = xq
                        elif name == "s":
                            s_arr[:] ^= np.bitwise_xor.reduce(xq & zq, axis=0)
                            z_arr[idx] = zq ^ xq
                        elif name == "sdg":
                            s_arr[:] ^= np.bitwise_xor.reduce(xq & ~zq, axis=0)
                            z_arr[idx] = zq ^ xq
                        elif name == "sx":
                            s_arr[:] ^= np.bitwise_xor.reduce(zq & ~xq, axis=0)
                            x_arr[idx] = xq ^ zq
                        elif name == "sxdg":
                            s_arr[:] ^= np.bitwise_xor.reduce(zq & xq, axis=0)
                            x_arr[idx] = xq ^ zq
                else:
                    a_list, b_list = items
                    if len(a_list) == 1:
                        a, b = a_list[0], b_list[0]
                        xa, za = x_arr[a], z_arr[a]
                        xb, zb = x_arr[b], z_arr[b]
                        if name == "cx":
                            s_arr[:] ^= xa & zb & ~(xb ^ za)
                            z_arr[a] = za ^ zb
                            x_arr[b] = xb ^ xa
                        elif name == "cz":
                            s_arr[:] ^= xa & xb & (za ^ zb)
                            z_arr[a] = za ^ xb
                            z_arr[b] = zb ^ xa
                        elif name == "cy":
                            s_arr[:] ^= xa & (zb ^ xb) & (xb ^ za)
                            z_arr[a] = za ^ xb ^ zb
                            x_arr[b] = xb ^ xa
                            z_arr[b] = zb ^ xa
                        elif name == "swap":
                            tx, tz = xa.copy(), za.copy()
                            x_arr[a], z_arr[a] = xb, zb
                            x_arr[b], z_arr[b] = tx, tz
                        elif name == "iswap":
                            tx, tz = xa.copy(), za.copy()
                            xa_n, za_n = xb.copy(), zb.copy()
                            xb_n, zb_n = tx, tz
                            if inverse:
                                s_arr[:] ^= xa_n & ~za_n
                                za_n ^= xa_n
                                s_arr[:] ^= xb_n & ~zb_n
                                zb_n ^= xb_n
                            else:
                                s_arr[:] ^= xa_n & za_n
                                za_n ^= xa_n
                                s_arr[:] ^= xb_n & zb_n
                                zb_n ^= xb_n
                            s_arr[:] ^= xa_n & xb_n & (za_n ^ zb_n)
                            x_arr[a], z_arr[a] = xa_n, za_n ^ xb_n
                            x_arr[b], z_arr[b] = xb_n, zb_n ^ xa_n
                    else:
                        ia = np.asarray(a_list, dtype=np.intp)
                        ib = np.asarray(b_list, dtype=np.intp)
                        xa, za = x_arr[ia], z_arr[ia]
                        xb, zb = x_arr[ib], z_arr[ib]
                        if name == "cx":
                            s_arr[:] ^= np.bitwise_xor.reduce(xa & zb & ~(xb ^ za), axis=0)
                            z_arr[ia] = za ^ zb
                            x_arr[ib] = xb ^ xa
                        elif name == "cz":
                            s_arr[:] ^= np.bitwise_xor.reduce(xa & xb & (za ^ zb), axis=0)
                            z_arr[ia] = za ^ xb
                            z_arr[ib] = zb ^ xa
                        elif name == "cy":
                            s_arr[:] ^= np.bitwise_xor.reduce(xa & (zb ^ xb) & (xb ^ za), axis=0)
                            z_arr[ia] = za ^ xb ^ zb
                            x_arr[ib] = xb ^ xa
                            z_arr[ib] = zb ^ xa
                        elif name == "swap":
                            x_arr[ia], z_arr[ia] = xb, zb
                            x_arr[ib], z_arr[ib] = xa, za
                        elif name == "iswap":
                            xa_n, za_n = xb, zb
                            xb_n, zb_n = xa, za
                            if inverse:
                                ds = (xa_n & ~za_n) ^ (xb_n & ~zb_n)
                            else:
                                ds = (xa_n & za_n) ^ (xb_n & zb_n)
                            za_n = za_n ^ xa_n
                            zb_n = zb_n ^ xb_n
                            ds ^= xa_n & xb_n & (za_n ^ zb_n)
                            s_arr[:] ^= np.bitwise_xor.reduce(ds, axis=0)
                            x_arr[ia], z_arr[ia] = xa_n, za_n ^ xb_n
                            x_arr[ib], z_arr[ib] = xb_n, zb_n ^ xa_n
            batches.clear()
            if len(dirty) > (n_act >> 2):
                busy[:] = bytes(n_act)
            else:
                for q in dirty:
                    busy[q] = 0
            dirty.clear()

        seen_measure = False
        for op in operations:
            if op.name == "measure":
                seen_measure = True
            elif seen_measure and op.name not in ("id", "barrier"):
                raise ValidationError(
                    "Mid-circuit measurement is not supported in stabilizer tableau propagation."
                )

        seq = reversed(operations) if inverse else operations
        if wire_map is None:
            for op in seq:
                nm = op.name
                if nm == "id" or nm == "barrier" or nm == "measure":
                    continue
                qs = op.qubits
                if len(qs) == 1:
                    if nm not in ("x", "y", "z", "h", "s", "sdg", "sx", "sxdg"):
                        raise ValidationError(
                            f"Unsupported non-Clifford gate {nm!r} in stabilizer tableau."
                        )
                    q = qs[0]
                    if busy[q]:
                        _flush()
                    busy[q] = 1
                    dirty.append(q)
                    if nm == "x":
                        z_sign_qs.append(q)
                    elif nm == "z":
                        x_sign_qs.append(q)
                    elif nm == "y":
                        x_sign_qs.append(q)
                        z_sign_qs.append(q)
                    else:
                        if nm == "s":
                            nm = s_gate
                        elif nm == "sdg":
                            nm = sdg_gate
                        elif nm == "sx":
                            nm = sx_gate
                        elif nm == "sxdg":
                            nm = sxdg_gate
                        lst = batches.get(nm)
                        if lst is None:
                            batches[nm] = [q]
                        else:
                            lst.append(q)
                elif len(qs) == 2 and nm in ("cx", "cz", "cy", "swap", "iswap"):
                    a, b = qs[0], qs[1]
                    if busy[a] or busy[b]:
                        _flush()
                    busy[a] = 1
                    busy[b] = 1
                    dirty.append(a)
                    dirty.append(b)
                    pair = batches.get(nm)
                    if pair is None:
                        batches[nm] = ([a], [b])
                    else:
                        pair[0].append(a)
                        pair[1].append(b)
                else:
                    raise ValidationError(
                        f"Unsupported non-Clifford gate {nm!r} in stabilizer tableau."
                    )
        else:
            w_get = wire_map.get
            for op in seq:
                nm = op.name
                if nm == "id" or nm == "barrier" or nm == "measure":
                    continue
                qs = op.qubits
                if len(qs) == 1:
                    if nm not in ("x", "y", "z", "h", "s", "sdg", "sx", "sxdg"):
                        raise ValidationError(
                            f"Unsupported non-Clifford gate {nm!r} in stabilizer tableau."
                        )
                    q = w_get(qs[0], -1)
                    if q < 0:
                        continue
                    if busy[q]:
                        _flush()
                    busy[q] = 1
                    dirty.append(q)
                    if nm == "x":
                        z_sign_qs.append(q)
                    elif nm == "z":
                        x_sign_qs.append(q)
                    elif nm == "y":
                        x_sign_qs.append(q)
                        z_sign_qs.append(q)
                    else:
                        if nm == "s":
                            nm = s_gate
                        elif nm == "sdg":
                            nm = sdg_gate
                        elif nm == "sx":
                            nm = sx_gate
                        elif nm == "sxdg":
                            nm = sxdg_gate
                        lst = batches.get(nm)
                        if lst is None:
                            batches[nm] = [q]
                        else:
                            lst.append(q)
                elif len(qs) == 2 and nm in ("cx", "cz", "cy", "swap", "iswap"):
                    a = w_get(qs[0], -1)
                    b = w_get(qs[1], -1)
                    if a < 0 or b < 0:
                        continue
                    if busy[a] or busy[b]:
                        _flush()
                    busy[a] = 1
                    busy[b] = 1
                    dirty.append(a)
                    dirty.append(b)
                    pair = batches.get(nm)
                    if pair is None:
                        batches[nm] = ([a], [b])
                    else:
                        pair[0].append(a)
                        pair[1].append(b)
                else:
                    raise ValidationError(
                        f"Unsupported non-Clifford gate {nm!r} in stabilizer tableau."
                    )
        if batches or x_sign_qs or z_sign_qs:
            _flush()


class BitPackedStabilizerTableau:
    """64-bit word-packed Aaronson-Gottesman stabilizer-destabilizer tableau.

    Rows `0..n-1` store destabilizers and rows `n..2n-1` store stabilizers.
    Qubits are packed 64 per `uint64` word along axis 1 of `x` and `z`.
    """

    __slots__ = ("num_qubits", "n_u64", "x", "z", "r")

    def __init__(self, num_qubits: int):
        n = int(num_qubits)
        if n < 0:
            raise ValidationError(f"num_qubits must be non-negative, got {n}.")
        self.num_qubits = n
        self.n_u64 = max(1, (n + 63) // 64)
        self.x = np.zeros((2 * n, self.n_u64), dtype=np.uint64)
        self.z = np.zeros((2 * n, self.n_u64), dtype=np.uint64)
        self.r = np.zeros(2 * n, dtype=np.uint8)
        if n > 0:
            idx = np.arange(n, dtype=np.intp)
            words = idx >> 6
            masks = _U64_ONE << (idx & 63).astype(np.uint64)
            self.x[idx, words] = masks
            self.z[n + idx, words] = masks

    def copy(self) -> "BitPackedStabilizerTableau":
        out = BitPackedStabilizerTableau.__new__(BitPackedStabilizerTableau)
        out.num_qubits = self.num_qubits
        out.n_u64 = self.n_u64
        out.x = self.x.copy()
        out.z = self.z.copy()
        out.r = self.r.copy()
        return out

    def rowsum(self, target_rows, source_row: int) -> None:
        """Left-multiply `source_row` into `target_rows` in place via bitwise phase tracking."""
        xs = self.x[source_row]
        zs = self.z[source_row]
        rs = int(self.r[source_row])
        xt = self.x[target_rows]
        zt = self.z[target_rows]
        delta = _rowsum_phase_delta(xt, zt, xs, zs)
        total = (
            (self.r[target_rows].astype(np.uint64) << _U64_ONE) + np.uint64(2 * rs) + delta
        ) & _U64_THREE
        self.r[target_rows] = (total >> _U64_ONE).astype(np.uint8)
        self.x[target_rows] = xt ^ xs
        self.z[target_rows] = zt ^ zs

    def apply_gate(self, name: str, qubits) -> None:
        """Apply a single Clifford gate to all 2n tableau rows via vectorized uint64 ops."""
        if name == "id" or name == "barrier":
            return
        x = self.x
        z = self.z
        r = self.r
        if len(qubits) == 1:
            q = int(qubits[0])
            if q < 0 or q >= self.num_qubits:
                raise ValidationError(
                    f"Qubit index {q} out of range for {self.num_qubits}-qubit tableau."
                )
            w = q >> 6
            m = _U64_ONE << np.uint64(q & 63)
            xw = x[:, w]
            zw = z[:, w]
            xm = xw & m
            zm = zw & m
            if name == "h":
                r ^= ((xm & zm) != 0).astype(np.uint8)
                diff = xm ^ zm
                x[:, w] = xw ^ diff
                z[:, w] = zw ^ diff
            elif name == "s":
                r ^= ((xm & zm) != 0).astype(np.uint8)
                z[:, w] = zw ^ xm
            elif name == "sdg":
                r ^= ((xm & (zm ^ m)) != 0).astype(np.uint8)
                z[:, w] = zw ^ xm
            elif name == "sx":
                r ^= ((zm & (xm ^ m)) != 0).astype(np.uint8)
                x[:, w] = xw ^ zm
            elif name == "sxdg":
                r ^= ((xm & zm) != 0).astype(np.uint8)
                x[:, w] = xw ^ zm
            elif name == "x":
                r ^= (zm != 0).astype(np.uint8)
            elif name == "z":
                r ^= (xm != 0).astype(np.uint8)
            elif name == "y":
                r ^= ((xm ^ zm) != 0).astype(np.uint8)
            else:
                raise ValidationError(f"Unsupported single-qubit Clifford gate {name!r}.")
            return
        if len(qubits) == 2:
            a, b = int(qubits[0]), int(qubits[1])
            if a < 0 or a >= self.num_qubits or b < 0 or b >= self.num_qubits:
                raise ValidationError(
                    f"Qubit indices ({a}, {b}) out of range for {self.num_qubits}-qubit tableau."
                )
            if a == b:
                raise ValidationError(f"Two-qubit Clifford gate {name!r} requires distinct qubits.")
            wa, ba = a >> 6, np.uint64(a & 63)
            wb, bb = b >> 6, np.uint64(b & 63)
            xa = (x[:, wa] >> ba) & _U64_ONE
            za = (z[:, wa] >> ba) & _U64_ONE
            xb = (x[:, wb] >> bb) & _U64_ONE
            zb = (z[:, wb] >> bb) & _U64_ONE
            if name == "cx":
                r ^= (xa & zb & (xb ^ za ^ _U64_ONE)).astype(np.uint8)
                z[:, wa] ^= zb << ba
                x[:, wb] ^= xa << bb
            elif name == "cz":
                r ^= (xa & xb & (za ^ zb)).astype(np.uint8)
                z[:, wa] ^= xb << ba
                z[:, wb] ^= xa << bb
            elif name == "cy":
                r ^= (xa & (zb ^ xb) & (xb ^ za)).astype(np.uint8)
                z[:, wa] ^= (xb ^ zb) << ba
                x[:, wb] ^= xa << bb
                z[:, wb] ^= xa << bb
            elif name == "swap":
                dx = xa ^ xb
                dz = za ^ zb
                x[:, wa] ^= dx << ba
                x[:, wb] ^= dx << bb
                z[:, wa] ^= dz << ba
                z[:, wb] ^= dz << bb
            elif name == "iswap":
                self.apply_gate("swap", (a, b))
                self.apply_gate("s", (a,))
                self.apply_gate("s", (b,))
                self.apply_gate("cz", (a, b))
            else:
                raise ValidationError(f"Unsupported two-qubit Clifford gate {name!r}.")
            return
        raise ValidationError(f"Unsupported Clifford gate {name!r} on {len(qubits)} qubits.")

    def apply_circuit(self, circuit) -> "BitPackedStabilizerTableau":
        """Apply all Clifford gates in `circuit` via column-packed layer-batched uint64 SIMD."""
        ops = circuit.operations
        n = self.num_qubits
        if n == 0 or not ops:
            return self
        seen_measure = False
        for op in ops:
            if op.name == "measure":
                seen_measure = True
            elif seen_measure and op.name not in {"barrier", "id"}:
                raise ValidationError(
                    "Mid-circuit measurement is not supported in "
                    "BitPackedStabilizerTableau.apply_circuit."
                )
        if len(ops) < max(32, n // 2):
            for op in ops:
                if op.name not in {"barrier", "measure", "id"}:
                    self.apply_gate(op.name, op.qubits)
            return self
        col = BitPackedPauliTableau(n, 2 * n)
        col.x[:] = _transpose_u64_bits(self.x, n)
        col.z[:] = _transpose_u64_bits(self.z, n)
        r_bytes = np.packbits(self.r, bitorder="little")
        pad = col.n_u64 * 8 - r_bytes.size
        if pad:
            r_bytes = np.pad(r_bytes, (0, pad))
        col.sign[:] = r_bytes.view(np.uint64)
        col.propagate(ops, wire_map=None, inverse=False)
        self.x[:] = _transpose_u64_bits(col.x, 2 * n)
        self.z[:] = _transpose_u64_bits(col.z, 2 * n)
        self.r[:] = np.unpackbits(col.sign.view(np.uint8), count=2 * n, bitorder="little")
        return self

    def measure_z(self, qubit: int, rng=None) -> int:
        """Perform a destructive Z-basis measurement on `qubit`, updating the tableau in place."""
        n = self.num_qubits
        q = int(qubit)
        if q < 0 or q >= n:
            raise ValidationError(f"Qubit index {q} out of range for {n}-qubit tableau.")
        w = q >> 6
        m = _U64_ONE << np.uint64(q & 63)
        anti_stab = np.flatnonzero(self.x[n:, w] & m)
        if anti_stab.size > 0:
            p = n + int(anti_stab[0])
            other = np.flatnonzero(self.x[:, w] & m)
            other = other[other != p]
            if other.size > 0:
                self.rowsum(other, p)
            self.x[p - n] = self.x[p]
            self.z[p - n] = self.z[p]
            self.r[p - n] = self.r[p]
            self.x[p] = 0
            self.z[p] = 0
            self.z[p, w] = m
            outcome = (
                int(rng.integers(0, 2))
                if rng is not None
                else int(np.random.default_rng().integers(0, 2))
            )
            self.r[p] = outcome
            return outcome
        destab_hits = np.flatnonzero(self.x[:n, w] & m)
        if destab_hits.size == 0:
            return 0
        acc_x = np.zeros(self.n_u64, dtype=np.uint64)
        acc_z = np.zeros(self.n_u64, dtype=np.uint64)
        acc_phase = np.uint64(0)
        for d in destab_hits:
            s_row = n + int(d)
            xs = self.x[s_row]
            zs = self.z[s_row]
            delta = _rowsum_phase_delta(acc_x, acc_z, xs, zs)
            acc_phase = (acc_phase + np.uint64(2 * int(self.r[s_row])) + delta) & _U64_THREE
            acc_x ^= xs
            acc_z ^= zs
        return int((acc_phase >> _U64_ONE) & _U64_ONE)

    def expectation_pauli(self, pauli) -> float:
        """Return exact <psi|P|psi> in {-1.0, 0.0, +1.0} for a Pauli string or PauliString."""
        n = self.num_qubits
        if isinstance(pauli, str):
            letters = pauli
            coeff = 1.0
        else:
            letters = pauli.paulis
            coeff = float(pauli.coefficient)
        if len(letters) != n:
            raise ValidationError(
                f"Pauli observable width {len(letters)} does not match tableau width {n}."
            )
        raw = np.frombuffer(letters.encode("ascii"), dtype=np.uint8)
        px_bytes = np.packbits((raw == 88) | (raw == 89), bitorder="little")
        pz_bytes = np.packbits((raw == 90) | (raw == 89), bitorder="little")
        pad = self.n_u64 * 8 - px_bytes.size
        if pad:
            px_bytes = np.pad(px_bytes, (0, pad))
            pz_bytes = np.pad(pz_bytes, (0, pad))
        px = px_bytes.view(np.uint64)
        pz = pz_bytes.view(np.uint64)
        anti_s = _popcount_uint((self.x[n:] & pz) ^ (self.z[n:] & px)).sum(axis=1) & 1
        if np.any(anti_s):
            return 0.0
        anti_d = _popcount_uint((self.x[:n] & pz) ^ (self.z[:n] & px)).sum(axis=1) & 1
        hits = np.flatnonzero(anti_d)
        if hits.size == 0:
            return coeff
        acc_x = np.zeros(self.n_u64, dtype=np.uint64)
        acc_z = np.zeros(self.n_u64, dtype=np.uint64)
        acc_phase = np.uint64(0)
        for d in hits:
            s_row = n + int(d)
            xs = self.x[s_row]
            zs = self.z[s_row]
            delta = _rowsum_phase_delta(acc_x, acc_z, xs, zs)
            acc_phase = (acc_phase + np.uint64(2 * int(self.r[s_row])) + delta) & _U64_THREE
            acc_x ^= xs
            acc_z ^= zs
        sign = -1.0 if ((acc_phase >> _U64_ONE) & _U64_ONE) else 1.0
        return coeff * sign


def readouts(circuit, observables):
    ends = []
    all_terms = []
    coefficients = []
    for observable in observables:
        terms = observable.terms if isinstance(observable, Hamiltonian) else (observable,)
        for term in terms:
            all_terms.append(term)
            coefficients.append(term.coefficient)
        ends.append(len(coefficients))
    m_terms = len(all_terms)
    if m_terms == 0:
        return tuple(0.0 for _ in ends)

    n_qubits = circuit.num_qubits
    ops = circuit.operations

    if n_qubits <= 4096 and m_terms * n_qubits <= 16_000_000:
        tableau = BitPackedPauliTableau(n_qubits, m_terms)
        buf = "".join(t.paulis for t in all_terms).encode("ascii")
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(m_terms, n_qubits)
        x_bool = ((arr == 88) | (arr == 89)).T
        z_bool = ((arr == 90) | (arr == 89)).T
        tableau.x[:] = _pack_bool_matrix_to_u64(x_bool)
        tableau.z[:] = _pack_bool_matrix_to_u64(z_bool)
        tableau.propagate(ops, wire_map=None, inverse=True)
    else:
        active_set = set()
        for t in all_terms:
            for q, letter in enumerate(t.paulis):
                if letter != "I":
                    active_set.add(q)
        for op in ops:
            if op.name not in {"id", "barrier", "measure"}:
                active_set.update(op.qubits)
        if not active_set:
            result, start = [], 0
            for end in ends:
                result.append(float(sum(coefficients[start:end])))
                start = end
            return tuple(result)
        active_wires = sorted(active_set)
        wire_map = {q: idx for idx, q in enumerate(active_wires)}
        tableau = BitPackedPauliTableau(len(active_wires), m_terms)
        for i, t in enumerate(all_terms):
            w = i >> 6
            bit = _U64_ONE << np.uint64(i & 63)
            for q, letter in enumerate(t.paulis):
                if letter != "I":
                    idx = wire_map[q]
                    if letter in ("X", "Y"):
                        tableau.x[idx, w] |= bit
                    if letter in ("Z", "Y"):
                        tableau.z[idx, w] |= bit
        tableau.propagate(ops, wire_map=wire_map, inverse=True)

    # |0> has zero expectation for any Pauli that flips an input bit.
    flips = np.bitwise_or.reduce(tableau.x, axis=0)
    flip_bits = np.unpackbits(flips.view(np.uint8), count=m_terms, bitorder="little")
    sign_bits = np.unpackbits(tableau.sign.view(np.uint8), count=m_terms, bitorder="little")
    coeff_arr = np.asarray(coefficients, dtype=np.float64)
    term_vals = np.where(flip_bits == 0, np.where(sign_bits == 0, coeff_arr, -coeff_arr), 0.0)

    if len(ends) == m_terms:
        return tuple(term_vals.tolist())
    result, start = [], 0
    for end in ends:
        result.append(float(term_vals[start:end].sum()))
        start = end
    return tuple(result)


def _affine_support_packed(circuit, wires, active_wires=None):
    """Return bit-packed (M_rows, offsets, rank) describing Z_w outcomes on uniform free bits."""
    n_lanes = len(wires)
    if n_lanes == 0:
        return np.zeros((0, 1), dtype=np.uint64), np.zeros(0, dtype=np.uint8), 0

    ops = circuit.operations
    if active_wires is None:
        n_qubits = circuit.num_qubits
        if n_qubits <= 4096:
            n_act = n_qubits
            wire_map = None
            wire_indices = np.asarray(wires, dtype=np.intp)
        else:
            act_set = set(wires)
            for op in ops:
                if op.name not in {"id", "barrier", "measure"}:
                    act_set.update(op.qubits)
            act_list = sorted(act_set)
            n_act = len(act_list)
            wire_map = {q: i for i, q in enumerate(act_list)}
            wire_indices = np.asarray([wire_map[q] for q in wires], dtype=np.intp)
    else:
        act_list = sorted(active_wires)
        n_act = len(act_list)
        if n_act == circuit.num_qubits and act_list[0] == 0 and act_list[-1] == n_act - 1:
            wire_map = None
            wire_indices = np.asarray(wires, dtype=np.intp)
        else:
            wire_map = {q: i for i, q in enumerate(act_list)}
            wire_indices = np.asarray([wire_map[q] for q in wires], dtype=np.intp)

    tableau = BitPackedPauliTableau(n_act, n_lanes)
    lane_idx = np.arange(n_lanes, dtype=np.intp)
    tableau.z[wire_indices, lane_idx >> 6] |= _U64_ONE << (lane_idx & 63).astype(np.uint64)
    tableau.propagate(ops, wire_map=wire_map, inverse=True)

    # Transpose to row-packed (n_lanes, n_q_u64) for vectorized Gaussian elimination.
    x_rows = _transpose_u64_bits(tableau.x, n_lanes)
    z_rows = _transpose_u64_bits(tableau.z, n_lanes)
    s_bits = np.unpackbits(tableau.sign.view(np.uint8), count=n_lanes, bitorder="little")
    if n_lanes >= 32:
        from ._rust import affine_reduce, affine_reduction_kernel

        native = affine_reduction_kernel()
        if native is not None:
            return affine_reduce(native, x_rows, z_rows, s_bits)
    y_counts = _popcount_uint(x_rows & z_rows).sum(axis=1, dtype=np.uint64)
    phases = ((s_bits.astype(np.uint64) << _U64_ONE) + y_counts) & _U64_THREE

    n_q_u64 = x_rows.shape[1]
    n_m_u64 = max(1, (n_lanes + 63) // 64)
    m_rows = np.zeros((n_lanes, n_m_u64), dtype=np.uint64)
    offsets = np.zeros(n_lanes, dtype=np.uint8)
    rank = 0

    for i in range(n_lanes):
        xi = x_rows[i]
        lead_w = -1
        word_val = 0
        for w in range(n_q_u64):
            wv = int(xi[w])
            if wv:
                lead_w = w
                word_val = wv
                break
        if lead_w < 0:
            offsets[i] = int(phases[i] >> _U64_ONE)
            continue
        lead_mask = np.uint64(word_val & -word_val)

        r_w = rank >> 6
        r_bit = _U64_ONE << np.uint64(rank & 63)
        m_rows[i, r_w] ^= r_bit
        offsets[i] = 0
        rank += 1

        if i + 1 < n_lanes:
            tail_x = x_rows[i + 1 :]
            hits = np.flatnonzero(tail_x[:, lead_w] & lead_mask)
            if hits.size > 0:
                tail_z = z_rows[i + 1 :]
                tail_p = phases[i + 1 :]
                tail_m = m_rows[i + 1 :, r_w]
                zi = z_rows[i]
                pp = phases[i]
                cross = _popcount_uint(tail_z[hits] & xi).sum(axis=1, dtype=np.uint64) & _U64_ONE
                tail_p[hits] = (tail_p[hits] + pp + (cross << _U64_ONE)) & _U64_THREE
                tail_x[hits] ^= xi
                tail_z[hits] ^= zi
                tail_m[hits] ^= r_bit

    n_r_u64 = max(1, (rank + 63) // 64)
    return np.ascontiguousarray(m_rows[:, :n_r_u64]), offsets, rank


def _affine_support(circuit, wires):
    """Return each measured bit as (parity mask, offset) on uniform free bits."""
    m_rows, offsets, rank = _affine_support_packed(circuit, wires)
    raw_bytes = m_rows.tobytes()
    row_stride = m_rows.shape[1] * 8
    expressions = {}
    for i, wire in enumerate(wires):
        off = i * row_stride
        mask_int = int.from_bytes(raw_bytes[off : off + row_stride], "little") if rank else 0
        expressions[wire] = (mask_int, int(offsets[i]))
    return expressions, rank


def _draw_packed(
    m_out: np.ndarray, offsets_out: np.ndarray, rank: int, shots: int, seed, budget: int
):
    width = offsets_out.shape[0]
    if rank == 0:
        return {bytes(offsets_out + 48).decode("ascii"): shots}
    rng = np.random.default_rng(seed)

    # Draw a histogram directly when the support is small relative to shots.
    if rank < min(shots.bit_length(), 17) and (32 << rank) + width < budget:
        size = 1 << rank
        frequencies = rng.multinomial(shots, np.full(size, 1.0 / size))
        nz = np.flatnonzero(frequencies)
        if nz.size * (128 + width) + 32 * size > budget:
            raise ResourceError("Stabilizer count strings exceed max_memory_mb.")
        masks = m_out[:, 0]
        parities = (_popcount_uint(nz[:, None].astype(np.uint64) & masks[None, :]) & 1).astype(
            np.uint8
        ) ^ offsets_out[None, :]
        raw = (parities + 48).tobytes()
        counts = {}
        for idx_pos, state_idx in enumerate(nz):
            off = idx_pos * width
            counts[raw[off : off + width].decode("ascii")] = int(frequencies[state_idx])
        return counts

    from ._rust import affine_draw, affine_draw_kernel

    native = affine_draw_kernel()
    # Method of Four Russians (8-bit block lookup) over 64-bit word-packed shots.
    n_bytes_r = (rank + 7) // 8
    m_bytes = offset_words = None

    counts = {}
    remaining = shots
    while remaining:
        free_bytes = budget - len(counts) * (128 + width)
        chunk = min(4096, remaining, free_bytes // (160 + 5 * width + rank))
        if chunk < 1:
            raise ResourceError("Stabilizer sampling workspace exceeds max_memory_mb.")
        n_sw = (chunk + 63) // 64
        random = np.frombuffer(rng.bytes(rank * n_sw * 8), dtype=np.uint64).reshape(rank, n_sw)
        if native is not None and width * chunk >= 4096 and chunk >= 64:
            raw = affine_draw(native, m_out, offsets_out, random, rank, chunk).tobytes()
            chunk_keys = [raw[i : i + width].decode("ascii") for i in range(0, len(raw), width)]
        else:
            if m_bytes is None:
                m_bytes = np.ascontiguousarray(m_out.view(np.uint8)[:, :n_bytes_r])
                offset_words = np.where(offsets_out != 0, _U64_ALL, np.uint64(0))
            out_u64 = np.broadcast_to(offset_words[:, None], (width, n_sw)).copy()
            table = np.zeros((256, n_sw), dtype=np.uint64)
            for b in range(n_bytes_r):
                base = b * 8
                table[0] = 0
                for k in range(min(8, rank - base)):
                    step = 1 << k
                    table[step : step << 1] = table[:step] ^ random[base + k]
                out_u64 ^= table[m_bytes[:, b]]

            # Extract ASCII bitstrings in strips of 64 shots.
            out_u8 = out_u64.view(np.uint8)
            chunk_keys = []
            for start in range(0, chunk, 64):
                size = min(64, chunk - start)
                strip = out_u8[:, start >> 3 : (start + size + 7) >> 3]
                bits = np.unpackbits(strip, axis=1, count=size, bitorder="little")
                bits += 48
                raw = np.ascontiguousarray(bits.T).tobytes()
                chunk_keys.extend(
                    raw[off : off + width].decode("ascii") for off in range(0, len(raw), width)
                )

        chunk_counts = Counter(chunk_keys)
        new_unique = sum(1 for k in chunk_counts if k not in counts)
        if (len(counts) + new_unique) * (128 + width) + chunk * (32 + 4 * width + rank) > budget:
            for key in chunk_keys:
                if (
                    key not in counts
                    and (len(counts) + 1) * (128 + width) + chunk * (32 + 4 * width + rank) > budget
                ):
                    raise ResourceError("Stabilizer count strings exceed max_memory_mb.")
                counts[key] = counts.get(key, 0) + 1
        else:
            for key, cnt in chunk_counts.items():
                counts[key] = counts.get(key, 0) + cnt
        remaining -= chunk
    return counts


def _draw(expressions, rank, shots, seed, budget):
    width = len(expressions)
    if rank == 0:
        return {"".join(str(offset) for _, offset in expressions): shots}
    n_r_u64 = max(1, (rank + 63) // 64)
    stride = n_r_u64 * 8
    m_out = np.zeros((width, n_r_u64), dtype=np.uint64)
    offsets_out = np.empty(width, dtype=np.uint8)
    for i, (mask, offset) in enumerate(expressions):
        if mask:
            m_out[i] = np.frombuffer(mask.to_bytes(stride, "little"), dtype=np.uint64)
        offsets_out[i] = offset
    return _draw_packed(m_out, offsets_out, rank, shots, seed, budget)


def _branch_rank(operations, num_qubits):
    """Certify that each basis-changing gate splits disjoint computational paths.

    A known basis bit can be replaced by a fresh fair bit. Diagonal phases
    are immaterial until paths can interfere. A possible collision requires
    the general tableau, even when particular draws happen to agree.
    """
    varying = bytearray(num_qubits)
    rank = 0
    for op in operations:
        name, wires = op.name, op.qubits
        if name in ("h", "sx", "sxdg"):
            q = wires[0]
            if varying[q]:
                return None
            varying[q] = 1
            rank += 1
        elif name in ("cx", "cy"):
            varying[wires[1]] |= varying[wires[0]]
        elif name in ("swap", "iswap"):
            a, b = wires
            varying[a], varying[b] = varying[b], varying[a]
        elif name not in ("id", "barrier", "measure", "x", "y", "z", "s", "sdg", "cz"):
            return None
    return rank


def _sample_disjoint_paths(circuit, width, shots, seed, budget, measured):
    """Propagate up to 64 simultaneous Z samples per word with linear wire storage."""
    n = circuit.num_qubits
    wire_count = n + (width if measured else 0)
    workspace = 4096 + 3 * width
    available = budget - workspace - 2 * width - 128
    if wire_count > available or n > max(4 * width, 2 * len(circuit.operations)):
        return None
    rank = _branch_rank(circuit.operations, n)
    if rank is None or wire_count + rank > available or (measured and rank > max(width, 16)):
        return None

    rng = np.random.default_rng(seed)
    frequencies = None
    remaining = shots if rank else 1
    if 0 < rank < min(shots.bit_length(), 17) and (32 << rank) <= available - wire_count - rank:
        remaining = 1 << rank
        frequencies = rng.multinomial(shots, np.full(remaining, 1.0 / remaining))
        workspace += frequencies.nbytes
        available -= frequencies.nbytes

    small = remaining <= 8 or 8 * (wire_count + rank) > available
    word = np.uint8 if small else np.uint64
    ones = np.uint8(255) if small else _U64_ALL
    state = np.zeros(n, dtype=word)
    out = np.zeros(width, dtype=word) if measured else state
    workspace += state.itemsize * (wire_count + rank)
    counts = {}
    while remaining:
        available = budget - workspace - len(counts) * (128 + width)
        chunk = min(8 * state.itemsize, remaining, max(1, available // (2 * width + 128)))
        if frequencies is None:
            coins = rng.integers(0, ones, size=rank, dtype=word, endpoint=True)
        else:
            start = len(frequencies) - remaining
            coins = [
                word(sum((((start + j) >> bit) & 1) << j for j in range(chunk)))
                for bit in range(rank)
            ]
        state.fill(0)
        fresh = iter(coins)
        for op in circuit.operations:
            name, wires = op.name, op.qubits
            if name in ("h", "sx", "sxdg"):
                state[wires[0]] = next(fresh)
            elif name in ("x", "y"):
                state[wires[0]] ^= ones
            elif name in ("cx", "cy"):
                state[wires[1]] ^= state[wires[0]]
            elif name in ("swap", "iswap"):
                a, b = wires
                state[a], state[b] = state[b], state[a]
            elif name == "measure":
                out[op.clbits[0]] = state[wires[0]]
        bits = np.unpackbits(
            out.view(np.uint8).reshape(width, -1), axis=1, count=chunk, bitorder="little"
        )
        bits += 48
        for j in range(chunk):
            count = 1 if rank else shots
            if frequencies is not None:
                count = int(frequencies[start + j])
                if not count:
                    continue
            key = bits[:, j].tobytes().decode("ascii")
            if (
                key not in counts
                and workspace + (len(counts) + 1) * (128 + width) + chunk * width > budget
            ):
                raise ResourceError("Stabilizer count strings exceed max_memory_mb.")
            counts[key] = counts.get(key, 0) + count
        del bits, fresh, coins
        remaining -= chunk
    return counts


def sample_counts(circuit, shots, options, classical_bits):
    """Inputs have been bound and validated before dispatch."""
    if options.max_qubits is not None and circuit.num_qubits > options.max_qubits:
        raise ResourceError("Circuit exceeds the requested qubit limit.")
    classical_bits = validate_classical_bits(circuit, classical_bits)
    budget = get_compute_kernel()._prepare_budget(options.max_memory_mb).max_bytes
    if classical_bits == ():
        return {"": shots}

    ops = circuit.operations
    measured = False
    for op in reversed(ops):
        if op.name == "measure":
            measured = True
            break
    width = (
        (circuit.num_clbits if measured else circuit.num_qubits)
        if classical_bits is None
        else len(classical_bits)
    )
    if classical_bits is None:
        counts = _sample_disjoint_paths(circuit, width, shots, options.seed, budget, measured)
        if counts is not None:
            return counts
    if 1024 + 128 * width > budget:
        raise LayoutTooLarge("Stabilizer output layout exceeds max_memory_mb.")
    if measured:
        selected = None if classical_bits is None else set(classical_bits)
        writes = {
            op.clbits[0]: op.qubits[0]
            for op in ops
            if op.name == "measure" and (selected is None or op.clbits[0] in selected)
        }
        outputs = tuple(
            writes.get(c) for c in (range(width) if selected is None else classical_bits)
        )
    else:
        outputs = range(width)

    # Idle wires start in |0>. For a projection, expand backwards only through
    # gates touching the requested measurement cone before sizing its tableau.
    needed = set(writes.values()) if measured else None
    active_wires = set()
    budget_limit = (budget - 1024 - 128 * width) // 256
    for op in reversed(ops):
        nm = op.name
        if nm == "id" or nm == "barrier" or nm == "measure" or nm not in CLIFFORD_GATES:
            continue
        qs = op.qubits
        if needed is not None:
            if len(qs) == 1:
                if qs[0] not in needed:
                    continue
                active_wires.add(qs[0])
            else:
                a, b = qs[0], qs[1]
                if a not in needed and b not in needed:
                    continue
                needed.add(a)
                needed.add(b)
                active_wires.add(a)
                active_wires.add(b)
        else:
            if len(qs) == 1:
                active_wires.add(qs[0])
            else:
                active_wires.add(qs[0])
                active_wires.add(qs[1])
        if len(active_wires) > budget_limit:
            raise LayoutTooLarge("Stabilizer wire bookkeeping exceeds max_memory_mb.")
    if not active_wires:
        return {"0" * width: shots}
    wires = (
        tuple(dict.fromkeys(q for q in outputs if q in active_wires))
        if measured
        else tuple(sorted(active_wires))
    )
    lanes, active = len(wires), len(active_wires)
    workspace = (
        1024
        + 128 * width
        + 256 * lanes
        + 256 * active
        + (active + lanes) * (16 + (lanes + 1) // 2)
        + 2 * min(256, lanes) * active
    )
    if workspace >= budget:
        raise LayoutTooLarge("Packed stabilizer workspace exceeds max_memory_mb.")

    m_rows, offsets, rank = _affine_support_packed(circuit, wires, active_wires=active_wires)
    n_r_u64 = m_rows.shape[1]
    if not measured and lanes == width and wires[0] == 0 and wires[-1] == width - 1:
        m_out = m_rows
        offsets_out = offsets
    else:
        wire_to_lane = {q: i for i, q in enumerate(wires)}
        m_out = np.zeros((width, n_r_u64), dtype=np.uint64)
        offsets_out = np.zeros(width, dtype=np.uint8)
        for out_i, q in enumerate(outputs):
            lane = wire_to_lane.get(q)
            if lane is not None:
                m_out[out_i] = m_rows[lane]
                offsets_out[out_i] = offsets[lane]
    return _draw_packed(m_out, offsets_out, rank, shots, options.seed, budget - workspace)


@dataclass(frozen=True)
class StabilizerBackend:
    name: str = "stabilizer"
    capabilities = BackendCapabilities(
        gates=CLIFFORD_GATES,
        native_expectations=True,
        deterministic_expectations=True,
        exact_expectations=True,
        native_sampling=True,
    )

    def expectations_batch(self, circuits, observables, *, options):
        from .adaptive import plan_execution
        from .batch import _observables

        observables = _observables(observables, circuits)
        if not circuits:
            return np.empty((0, len(observables)))
        return np.asarray(
            [
                plan_execution(
                    c,
                    observables,
                    method="stabilizer",
                    max_qubits=options.max_qubits,
                    max_memory_mb=options.max_memory_mb,
                ).evaluate()
                for c in circuits
            ]
        )

    def sample_batch(self, circuits, shots, *, options):
        shots = validate_shots(shots)
        counts = []
        for i, circuit in enumerate(circuits):
            if not supported(circuit, sampling=True):
                raise ValidationError(
                    "Stabilizer sampling requires Clifford gates and terminal measurements."
                )
            local = options if options.seed is None else replace(options, seed=options.seed + i)
            counts.append(sample_counts(circuit, shots, local, None))
        return counts

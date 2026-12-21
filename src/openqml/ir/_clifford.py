"""Conjugate independent Hermitian Pauli words in parallel, one bit per word."""

from numbers import Integral

import numpy as np

_ONE_WIRE_GATES = frozenset("id x y z h s sdg sx sxdg".split())
_TWO_WIRE_GATES = frozenset("cx cy cz swap iswap".split())
CLIFFORD_GATES = _ONE_WIRE_GATES | _TWO_WIRE_GATES


def packed_rows(columns, count):
    """Transpose little-endian bit columns in strips, preserving wire order."""
    if count <= 0:
        return
    if not columns:
        yield from (0 for _ in range(count))
        return
    stride = (count + 7) // 8
    packed = np.frombuffer(b"".join(col.to_bytes(stride, "little") for col in columns), np.uint8)
    packed = packed.reshape(len(columns), stride)
    for start in range(0, count, 256):
        size = min(256, count - start)
        strip = packed[:, start // 8 : (start + size + 7) // 8]
        bits = np.unpackbits(strip, axis=1, count=size, bitorder="little")
        rows = np.packbits(bits, axis=0, bitorder="little").T.copy()
        for row in rows:
            yield int.from_bytes(row, "little")


class PackedPaulis:
    """Each column holds X and Z bits on a wire. Each sign bit negates one word."""

    def __init__(self):
        self.columns = {}
        self.sign = 0

    def apply(self, name, wires, *, inverse=False):
        arity = len(wires)
        if arity == 1:
            if name not in _ONE_WIRE_GATES:
                raise ValueError(f"Unknown one-wire Clifford gate {name!r}.")
            if name == "id":
                return
            a = wires[0]
            x, z = self.columns.get(a, (0, 0))
            if not (x or z):
                return
            if name == "h":
                self.sign ^= x & z
                self.columns[a] = z, x
            elif name in {"s", "sdg"}:
                self.sign ^= x & (~z if (name == "sdg") ^ inverse else z)
                self.columns[a] = x, z ^ x
            elif name in {"sx", "sxdg"}:
                # H S H (or its inverse), with the Hermitian Y sign included.
                self.sign ^= z & (x if (name == "sxdg") ^ inverse else ~x)
                self.columns[a] = x ^ z, z
            elif name == "x":
                self.sign ^= z
            elif name == "z":
                self.sign ^= x
            elif name == "y":
                self.sign ^= x ^ z
            return
        if arity == 2:
            if name not in _TWO_WIRE_GATES:
                raise ValueError(f"Unknown two-wire Clifford gate {name!r}.")
            a, b = wires
            if a == b:
                raise ValueError(f"Two-wire Clifford gate {name!r} requires distinct wires.")
            x, z = self.columns.get(a, (0, 0))
            u, v = self.columns.get(b, (0, 0))
            if not (x or z or u or v):
                return
            if name == "cx":
                self.sign ^= x & v & ~(u ^ z)
                self.columns[a], self.columns[b] = (x, z ^ v), (u ^ x, v)
            elif name == "swap":
                self.columns[a], self.columns[b] = (u, v), (x, z)
            elif name == "cy":
                self.apply("sdg", (b,))
                self.apply("cx", wires)
                self.apply("s", (b,))
            elif name == "cz":
                self.apply("h", (b,))
                self.apply("cx", wires)
                self.apply("h", (b,))
            elif name == "iswap":
                # SWAP, S x S and CZ commute.
                self.apply("swap", wires)
                self.apply("s", (a,), inverse=inverse)
                self.apply("s", (b,), inverse=inverse)
                self.apply("cz", wires)
            return
        raise ValueError(f"Unsupported Clifford gate {name!r} on {arity} wires.")

    def propagate(self, operations, *, inverse=False):
        try:
            from ..sim import _cpu_kernels as _ck

            c_fn = getattr(_ck, "clifford_propagate_tape", None)
        except ImportError:
            c_fn = None

        if c_fn is not None and self.columns and len(operations) >= max(64, 4 * len(self.columns)):
            _CODES = {
                "id": 0,
                "x": 1,
                "y": 2,
                "z": 3,
                "h": 4,
                "s": 5,
                "sdg": 6,
                "sx": 7,
                "sxdg": 8,
                "cx": 9,
                "cy": 10,
                "cz": 11,
                "swap": 12,
                "iswap": 13,
            }
            active_ops = [op for op in operations if op.name not in {"barrier", "measure"}]
            if active_ops and all(op.name in _CODES for op in active_ops):
                max_q = max(self.columns.keys())
                for op in active_ops:
                    for q in op.qubits:
                        if q > max_q:
                            max_q = q
                n_q = max_q + 1
                max_bits = max(
                    [self.sign.bit_length()]
                    + [max(x.bit_length(), z.bit_length()) for x, z in self.columns.values()]
                )
                n_c = max(1, (max_bits + 63) // 64)
                n_bytes = n_c * 8
                x_arr = np.zeros((n_q, n_c), dtype=np.uint64)
                z_arr = np.zeros((n_q, n_c), dtype=np.uint64)
                for q, (xv, zv) in self.columns.items():
                    if xv:
                        x_arr[q] = np.frombuffer(xv.to_bytes(n_bytes, "little"), dtype=np.uint64)
                    if zv:
                        z_arr[q] = np.frombuffer(zv.to_bytes(n_bytes, "little"), dtype=np.uint64)
                s_arr = np.zeros(n_c, dtype=np.uint64)
                if self.sign:
                    s_arr[:] = np.frombuffer(self.sign.to_bytes(n_bytes, "little"), dtype=np.uint64)
                g_codes = np.array([_CODES[op.name] for op in active_ops], dtype=np.int32)
                q0_arr = np.array([op.qubits[0] for op in active_ops], dtype=np.int32)
                q1_arr = np.array(
                    [op.qubits[1] if len(op.qubits) > 1 else -1 for op in active_ops],
                    dtype=np.int32,
                )
                c_fn(x_arr, z_arr, s_arr, g_codes, q0_arr, q1_arr, bool(inverse))
                self.sign = int.from_bytes(s_arr.tobytes(), "little")
                x_raw = x_arr.tobytes()
                z_raw = z_arr.tobytes()
                nonzero_qs = np.flatnonzero(np.any(x_arr | z_arr, axis=1))
                new_cols = {}
                for q_np in nonzero_qs:
                    q = int(q_np)
                    off = q * n_bytes
                    new_cols[q] = (
                        int.from_bytes(x_raw[off : off + n_bytes], "little"),
                        int.from_bytes(z_raw[off : off + n_bytes], "little"),
                    )
                self.columns = new_cols
                return

        for op in reversed(operations) if inverse else operations:
            if op.name not in {"barrier", "measure"}:
                self.apply(op.name, op.qubits, inverse=inverse)

    def rows(self, wires, count):
        columns = [self.columns.get(q, (0, 0)) for q in wires]
        xs = packed_rows([x for x, _ in columns], count)
        zs = packed_rows([z for _, z in columns], count)
        for i, (x, z) in enumerate(zip(xs, zs, strict=True)):
            # Convert (-1)^sign i^#Y X^x Z^z to i^phase X^x Z^z.
            yield x, z, (2 * ((self.sign >> i) & 1) + (x & z).bit_count()) % 4


def sample_clifford_circuit(
    circuit,
    *,
    shots: int = 1024,
    measure_qubits: list[int] | tuple[int, ...] | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Sample Z-basis bitstrings from an arbitrary-N-qubit Clifford circuit via C99 CHP tableau.

    Uses the 64-bit word-packed GIL-free C99 kernel ``clifford_measure_tableau_z`` (scales to
    1,000+ qubits in milliseconds) with an exact pure-Python CHP tableau fallback.
    Returns a ``uint8`` array of shape ``(shots, len(measure_qubits))``.
    """
    if isinstance(shots, bool) or not isinstance(shots, Integral) or int(shots) <= 0:
        raise ValueError(f"shots must be a positive integer, got {shots!r}.")
    n = int(circuit.num_qubits)
    if measure_qubits is None:
        clbit_to_qubit: dict[int, int] = {}
        for op in circuit.operations:
            if op.name.lower() == "measure" and op.qubits:
                c_idx = int(op.clbits[0]) if op.clbits else len(clbit_to_qubit)
                clbit_to_qubit[c_idx] = int(op.qubits[0])
        if clbit_to_qubit:
            mq = np.array([clbit_to_qubit[c] for c in sorted(clbit_to_qubit)], dtype=np.int32)
        else:
            mq = np.arange(n, dtype=np.int32)
    else:
        mq = np.asarray(measure_qubits, dtype=np.int32)
    if mq.ndim != 1 or not np.all((mq >= 0) & (mq < n)):
        raise ValueError(
            f"measure_qubits must be a 1D sequence of qubit indices in [0, {n}), "
            f"got {measure_qubits!r}."
        )
    gate_map = {"h": 0, "s": 1, "sdg": 2, "x": 3, "y": 4, "z": 5, "cx": 6, "cz": 7, "swap": 8}
    g_codes: list[int] = []
    q0s: list[int] = []
    q1s: list[int] = []

    def _emit(code: int, a: int, b: int = 0) -> None:
        g_codes.append(code)
        q0s.append(a)
        q1s.append(b)

    seen_measure = False
    for op in circuit.operations:
        nm = op.name.lower()
        if nm in {"id", "i", "barrier"}:
            continue
        if nm == "measure":
            seen_measure = True
            continue
        if seen_measure:
            raise ValueError(
                f"Mid-circuit measurement followed by {op.name!r} is not supported in "
                "sample_clifford_circuit."
            )
        if nm in gate_map:
            _emit(gate_map[nm], int(op.qubits[0]), int(op.qubits[1]) if len(op.qubits) > 1 else 0)
        elif nm == "sx":
            a = int(op.qubits[0])
            _emit(0, a)
            _emit(1, a)
            _emit(0, a)
        elif nm == "sxdg":
            a = int(op.qubits[0])
            _emit(0, a)
            _emit(2, a)
            _emit(0, a)
        elif nm == "cy":
            a, b = int(op.qubits[0]), int(op.qubits[1])
            _emit(2, b)
            _emit(6, a, b)
            _emit(1, b)
        elif nm == "iswap":
            a, b = int(op.qubits[0]), int(op.qubits[1])
            _emit(8, a, b)
            _emit(1, a)
            _emit(1, b)
            _emit(7, a, b)
        else:
            raise ValueError(f"Non-Clifford gate {op.name!r} in sample_clifford_circuit.")

    g_arr = np.asarray(g_codes, dtype=np.int32)
    q0_arr = np.asarray(q0s, dtype=np.int32)
    q1_arr = np.asarray(q1s, dtype=np.int32)
    rng = np.random.default_rng(seed)
    samples = np.zeros((int(shots), int(mq.shape[0])), dtype=np.uint8)

    try:
        from ..sim import _cpu_kernels as _ck

        c_fn = getattr(_ck, "clifford_measure_tableau_z", None)
    except ImportError:
        c_fn = None

    if c_fn is not None:
        out_row = np.zeros(mq.shape[0], dtype=np.uint8)
        for s_idx in range(int(shots)):
            rb = rng.integers(0, 2, size=mq.shape[0], dtype=np.uint8)
            c_fn(n, g_arr, q0_arr, q1_arr, mq, rb, out_row)
            samples[s_idx] = out_row
        return samples

    # Exact pure-Python CHP fallback
    def _rowsum_py(xh, zh, rh, xi, zi, ri):
        g = np.zeros(n, dtype=np.int32)
        m11 = (xi == 1) & (zi == 1)
        m10 = (xi == 1) & (zi == 0)
        m01 = (xi == 0) & (zi == 1)
        g[m11] = zi[m11] * 0 + zh[m11] - xh[m11]
        g[m10] = zh[m10] * (2 * xh[m10] - 1)
        g[m01] = xh[m01] * (1 - 2 * zh[m01])
        total = int(2 * rh + 2 * ri + int(np.sum(g)))
        new_r = 1 if (total % 4) == 2 else 0
        return xh ^ xi, zh ^ zi, new_r

    for s_idx in range(int(shots)):
        x_tab = np.zeros((2 * n, n), dtype=np.int8)
        z_tab = np.zeros((2 * n, n), dtype=np.int8)
        r_tab = np.zeros(2 * n, dtype=np.int8)
        for i in range(n):
            x_tab[i, i] = 1
            z_tab[n + i, i] = 1
        for code, a, b in zip(g_codes, q0s, q1s, strict=False):
            if code == 0:
                r_tab ^= x_tab[:, a] & z_tab[:, a]
                tmp = x_tab[:, a].copy()
                x_tab[:, a] = z_tab[:, a]
                z_tab[:, a] = tmp
            elif code == 1:
                r_tab ^= x_tab[:, a] & z_tab[:, a]
                z_tab[:, a] ^= x_tab[:, a]
            elif code == 2:
                r_tab ^= x_tab[:, a] & (z_tab[:, a] ^ 1)
                z_tab[:, a] ^= x_tab[:, a]
            elif code == 3:
                r_tab ^= z_tab[:, a]
            elif code == 4:
                r_tab ^= x_tab[:, a] ^ z_tab[:, a]
            elif code == 5:
                r_tab ^= x_tab[:, a]
            elif code == 6:
                r_tab ^= x_tab[:, a] & z_tab[:, b] & (x_tab[:, b] ^ z_tab[:, a] ^ 1)
                x_tab[:, b] ^= x_tab[:, a]
                z_tab[:, a] ^= z_tab[:, b]
            elif code == 7:
                r_tab ^= x_tab[:, a] & x_tab[:, b] & (z_tab[:, a] ^ z_tab[:, b])
                z_tab[:, a] ^= x_tab[:, b]
                z_tab[:, b] ^= x_tab[:, a]
            elif code == 8:
                tx = x_tab[:, a].copy()
                x_tab[:, a] = x_tab[:, b]
                x_tab[:, b] = tx
                tz = z_tab[:, a].copy()
                z_tab[:, a] = z_tab[:, b]
                z_tab[:, b] = tz

        rb = rng.integers(0, 2, size=mq.shape[0], dtype=np.uint8)
        for mi, q in enumerate(mq):
            q = int(q)
            p = -1
            for row in range(n, 2 * n):
                if x_tab[row, q]:
                    p = row
                    break
            if p >= 0:
                for row in range(2 * n):
                    if row != p and x_tab[row, q]:
                        x_tab[row], z_tab[row], r_tab[row] = _rowsum_py(
                            x_tab[row],
                            z_tab[row],
                            int(r_tab[row]),
                            x_tab[p],
                            z_tab[p],
                            int(r_tab[p]),
                        )
                x_tab[p - n] = x_tab[p]
                z_tab[p - n] = z_tab[p]
                r_tab[p - n] = r_tab[p]
                x_tab[p] = 0
                z_tab[p] = 0
                z_tab[p, q] = 1
                bit = int(rb[mi])
                r_tab[p] = bit
                samples[s_idx, mi] = bit
            else:
                acc_x = np.zeros(n, dtype=np.int8)
                acc_z = np.zeros(n, dtype=np.int8)
                acc_r = 0
                for row in range(n):
                    if x_tab[row, q]:
                        acc_x, acc_z, acc_r = _rowsum_py(
                            acc_x, acc_z, acc_r, x_tab[row + n], z_tab[row + n], int(r_tab[row + n])
                        )
                samples[s_idx, mi] = acc_r
    return samples

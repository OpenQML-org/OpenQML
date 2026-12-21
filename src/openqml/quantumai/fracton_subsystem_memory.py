"""3D X-Cube Fracton Topological Order & Subsystem Cognitive Memory.

Pure-quantum-physics-native topological memory where core semantic axioms are
pinned as strictly immobile fracton excitations protected by exact planar parity
conservation laws (P H_X === 0 mod 2), while mobile inference queries propagate as
zero-barrier planon dipole loops and collapse via unitary Hadamard interference + Born rule.

Theoretical anchors (2025-2026):
- Subsystem SPT from 2-foliated exotic tensor gauge theory: https://arxiv.org/abs/2505.22261
- Gauging nexus between topological and fracton phases: https://arxiv.org/abs/2509.19440
- Error resilience of 3D fracton codes: https://arxiv.org/abs/2512.22888
- Fingerprinting fractons with pump-probe spectroscopy: https://arxiv.org/abs/2603.05594
- Fracton topological holography: https://arxiv.org/abs/2606.03582
- Finite-temperature mixing of Haah's 3D cubic code: https://arxiv.org/abs/2609.39959
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _gf2_rank(mat: np.ndarray) -> int:
    """Exact GF(2) rank via bit-packed uint64 Gaussian elimination in pure NumPy."""
    rows, cols = mat.shape
    n_words = (cols + 63) // 64
    padded = np.zeros((rows, n_words * 64), dtype=np.uint8)
    padded[:, :cols] = mat
    weights = np.uint64(1) << np.arange(64, dtype=np.uint64)
    a_mat = (padded.reshape(rows, n_words, 64).astype(np.uint64) * weights).sum(axis=2)

    rank = 0
    for c in range(cols):
        w_idx, bit = c >> 6, np.uint64(1) << np.uint64(c & 63)
        piv = np.flatnonzero(a_mat[rank:, w_idx] & bit)
        if piv.size == 0:
            continue
        p = rank + int(piv[0])
        if p != rank:
            a_mat[[rank, p]] = a_mat[[p, rank]]
        elim = np.flatnonzero(a_mat[rank + 1 :, w_idx] & bit) + (rank + 1)
        if elim.size:
            a_mat[elim] ^= a_mat[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def _hadamard_transform(psi: np.ndarray) -> np.ndarray:
    r"""Exact m-qubit unitary Hadamard transform H^{\otimes m} in O(K log K)."""
    m = int(np.log2(psi.size))
    out = psi.astype(np.complex128).copy()
    step = 1
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for _ in range(m):
        out = out.reshape(-1, 2, step)
        a, b = out[:, 0, :].copy(), out[:, 1, :].copy()
        out[:, 0, :] = (a + b) * inv_sqrt2
        out[:, 1, :] = (a - b) * inv_sqrt2
        out = out.reshape(-1)
        step <<= 1
    return out


@dataclass
class FractonMemoryReport:
    """Exact verification metrics for X-Cube fracton stabilizer algebra and axiom readout."""

    gsd_logical_qubits_by_L: dict[int, int]
    gsd_exact_6L_minus_3: bool
    stabilizer_commutation_violations: int
    single_z_quadrupole_weight: int
    planar_parity_leak: int
    isolated_fracton_min_1step_weight: int
    planon_zero_barrier_hops: int
    encoded_axiom_bits: tuple[int, ...]
    recovered_axiom_bits: tuple[int, ...]
    readout_born_probability: float
    born_probs: np.ndarray


class FractonSubsystemMemoryEngine:
    """3D X-Cube fracton topological memory with immobile fracton axioms and mobile planon
    queries.
    """

    @staticmethod
    def build_xcube_css(L: int):
        """Construct exact GF(2) CSS matrices H_X (cubes) and H_Z (vertex crosses) on T^3."""
        n_edges = 3 * (L**3)

        def eidx(x: int, y: int, z: int, d: int) -> int:
            return (((x % L) * L + (y % L)) * L + (z % L)) * 3 + d

        def cidx(x: int, y: int, z: int) -> int:
            return ((x % L) * L + (y % L)) * L + (z % L)

        h_x = np.zeros((L**3, n_edges), dtype=np.uint8)
        h_z = np.zeros((3 * (L**3), n_edges), dtype=np.uint8)

        z_row = 0
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    r = cidx(x, y, z)
                    h_x[
                        r,
                        [
                            eidx(x, y, z, 0),
                            eidx(x, y + 1, z, 0),
                            eidx(x, y, z + 1, 0),
                            eidx(x, y + 1, z + 1, 0),
                            eidx(x, y, z, 1),
                            eidx(x + 1, y, z, 1),
                            eidx(x, y, z + 1, 1),
                            eidx(x + 1, y, z + 1, 1),
                            eidx(x, y, z, 2),
                            eidx(x + 1, y, z, 2),
                            eidx(x, y + 1, z, 2),
                            eidx(x + 1, y + 1, z, 2),
                        ],
                    ] = 1
                    h_z[
                        z_row,
                        [
                            eidx(x, y, z, 0),
                            eidx(x - 1, y, z, 0),
                            eidx(x, y, z, 1),
                            eidx(x, y - 1, z, 1),
                        ],
                    ] = 1
                    h_z[
                        z_row + 1,
                        [
                            eidx(x, y, z, 1),
                            eidx(x, y - 1, z, 1),
                            eidx(x, y, z, 2),
                            eidx(x, y, z - 1, 2),
                        ],
                    ] = 1
                    h_z[
                        z_row + 2,
                        [
                            eidx(x, y, z, 0),
                            eidx(x - 1, y, z, 0),
                            eidx(x, y, z, 2),
                            eidx(x, y, z - 1, 2),
                        ],
                    ] = 1
                    z_row += 3

        return h_x, h_z, eidx, cidx

    def run_fracton_memory(self, axiom_bits: Sequence[int]) -> FractonMemoryReport:
        """Verify GSD k = 6L - 3 for L=2,3,4, fracton immobility, planon hopping, and Born
        readout.
        """
        gsd_map: dict[int, int] = {}
        comm_violations = 0
        for size_l in (2, 3, 4):
            hx, hz, _, _ = self.build_xcube_css(size_l)
            comm_violations += int(
                np.count_nonzero((hx.astype(np.int32) @ hz.astype(np.int32).T) & 1)
            )
            rx, rz = _gf2_rank(hx), _gf2_rank(hz)
            gsd_map[size_l] = 3 * (size_l**3) - rx - rz

        gsd_exact = all(gsd_map[s] == 6 * s - 3 for s in (2, 3, 4))

        # Detailed immobility & cognitive readout on L = 4
        size_l = 4
        h_x, h_z, eidx, cidx = self.build_xcube_css(size_l)
        n_edges = 3 * (size_l**3)

        quad_weight = int(h_x[:, eidx(1, 1, 1, 2)].sum())

        p_mat = np.zeros((3 * size_l, size_l**3), dtype=np.uint8)
        for x in range(size_l):
            for y in range(size_l):
                for z in range(size_l):
                    c = cidx(x, y, z)
                    p_mat[x, c] = p_mat[size_l + y, c] = p_mat[2 * size_l + z, c] = 1
        parity_leak = int(np.count_nonzero((p_mat.astype(np.int32) @ h_x.astype(np.int32)) & 1))

        # Isolated fracton barrier
        s_iso = np.zeros(size_l**3, dtype=np.uint8)
        s_iso[cidx(1, 1, 1)] = 1
        min_iso = int((s_iso[:, None] ^ h_x).sum(axis=0).min())

        # z-dipole (planon) zero-barrier hopping
        s_dip = np.zeros(size_l**3, dtype=np.uint8)
        s_dip[cidx(1, 1, 1)] = 1
        s_dip[cidx(1, 1, 2)] = 1
        dip_w = (s_dip[:, None] ^ h_x).sum(axis=0)
        free_hops = int(np.count_nonzero(dip_w == 2))

        # Encode L-bit axiom into immobile fracton Z-membranes & query with mobile planon X-loops
        if len(axiom_bits) != size_l or any(b not in (0, 1) for b in axiom_bits):
            raise ValueError(f"Supply {size_l} binary values for this lattice.")
        ax = np.asarray(axiom_bits, dtype=np.uint8)

        m_axiom = np.zeros(n_edges, dtype=np.uint8)
        for r in range(size_l):
            if ax[r]:
                for z in (1, 2):
                    m_axiom[eidx(r, 1, z, 1)] ^= 1

        w_planon = np.zeros((size_l, n_edges), dtype=np.uint8)
        for r in range(size_l):
            for y in range(size_l):
                w_planon[r, eidx(r, y, 1, 1)] = 1
                w_planon[r, eidx(r, y, 3, 1)] = 1

        k_states = 1 << size_l
        query_bits = (
            np.arange(k_states, dtype=np.uint8)[:, None] >> np.arange(size_l - 1, -1, -1)
        ) & 1
        braid_parity = (
            query_bits.astype(np.int32) @ w_planon.astype(np.int32) @ m_axiom.astype(np.int32)
        ) & 1
        u_braid_diag = np.where(braid_parity == 0, 1.0, -1.0)

        psi_0 = np.full(k_states, 1.0 / np.sqrt(k_states), dtype=np.complex128)
        psi_out = _hadamard_transform(u_braid_diag * psi_0)
        born_probs = np.abs(psi_out) ** 2
        born_probs = born_probs / max(float(np.sum(born_probs)), 1e-15)

        best_idx = int(np.argmax(born_probs))
        recovered = tuple(int(v) for v in query_bits[best_idx])

        return FractonMemoryReport(
            gsd_logical_qubits_by_L=gsd_map,
            gsd_exact_6L_minus_3=gsd_exact,
            stabilizer_commutation_violations=comm_violations,
            single_z_quadrupole_weight=quad_weight,
            planar_parity_leak=parity_leak,
            isolated_fracton_min_1step_weight=min_iso,
            planon_zero_barrier_hops=free_hops,
            encoded_axiom_bits=tuple(int(v) for v in ax),
            recovered_axiom_bits=recovered,
            readout_born_probability=float(born_probs[best_idx]),
            born_probs=born_probs,
        )

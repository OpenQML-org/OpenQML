"""Distributed sharded statevector simulator with explicit pairwise shard-block exchange."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from .dense import _apply_matrix, _gate_matrix, _pauli_expectation, _TensorOps
from .subspace_sim import _normalize_scalar_bindings


@dataclass(frozen=True)
class DistributedStateConfig:
    """Configuration for DistributedStateSimulator."""

    rank_bits: int = 2
    dtype: str = "complex128"
    max_qubits: int | None = None
    max_memory_mb: float | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.rank_bits, int)
            or isinstance(self.rank_bits, bool)
            or self.rank_bits < 0
        ):
            raise ValidationError("rank_bits must be a non-negative integer.")
        try:
            dt = np.dtype(self.dtype)
        except (TypeError, ValueError) as exc:
            raise ValidationError("dtype must be 'complex64' or 'complex128'.") from exc
        if dt not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValidationError("dtype must be 'complex64' or 'complex128'.")
        if self.max_qubits is not None and (
            not isinstance(self.max_qubits, int)
            or isinstance(self.max_qubits, bool)
            or self.max_qubits < 1
        ):
            raise ValidationError("max_qubits must be >= 1 or None.")


@dataclass(frozen=True)
class DistributedSimReport:
    """Execution and communication statistics for distributed sharded simulation."""

    num_qubits: int
    rank_bits: int
    num_ranks: int
    local_qubits: int
    local_dim: int
    comm_rounds: int
    bytes_transferred: int
    local_gates: int
    remote_gates: int
    elapsed_ms: float


def _require_unitary_circuit(circuit: Circuit) -> None:
    if not isinstance(circuit, Circuit):
        raise ValidationError("Expected an openqml.ir.Circuit instance.")
    if circuit.has_effects:
        raise ValidationError(
            "DistributedStateSimulator requires a unitary circuit without effects."
        )


def _apply_pauli_local(shard: np.ndarray, pauli_word: str) -> np.ndarray:
    """Apply a local Pauli tensor product string to a local shard without mutating shard."""
    local_n = len(pauli_word)
    if local_n == 0:
        return shard.copy()
    if set(pauli_word) == {"I"}:
        return shard.copy()
    # Build vectorized index permutation + phase for the local Pauli word.
    dim = 1 << local_n
    idx = np.arange(dim, dtype=np.int64)
    flip = 0
    phase = np.ones(dim, dtype=shard.dtype)
    y_count = 0
    for q, p in enumerate(pauli_word):
        bit_mask = 1 << (local_n - 1 - q)
        if p in ("X", "Y"):
            flip |= bit_mask
        if p in ("Y", "Z"):
            # On ket |b>, Z|b> = (-1)^b |b>, Y|b> = i * (-1)^b |b^1>
            bit_val = (idx >> (local_n - 1 - q)) & 1
            phase *= np.where(bit_val == 1, -1.0, 1.0)
        if p == "Y":
            y_count += 1
    if y_count:
        phase *= (1j) ** y_count
    # Note: for idx_out = idx_in ^ flip, out[idx_out] = phase[idx_in] * shard[idx_in]
    # Equivalently out[j] = phase[j ^ flip] * shard[j ^ flip]
    src = idx ^ flip
    return phase[src] * shard[src]


class DistributedStateSimulator:
    """Distributed statevector simulator partitioning 2^n amplitudes across 2^rank_bits shards."""

    def __init__(self, config: DistributedStateConfig | None = None) -> None:
        if config is not None and not isinstance(config, DistributedStateConfig):
            raise ValidationError("config must be a DistributedStateConfig instance.")
        self.config = config or DistributedStateConfig()
        self.last_report: DistributedSimReport | None = None

    def _validate_circuit_width(self, num_qubits: int) -> tuple[int, int, int]:
        from ..compute.kernel import check_qubit_memory_budget

        itemsize = np.dtype(self.config.dtype).itemsize
        check_qubit_memory_budget(
            num_qubits,
            exponent_scale=1,
            itemsize=itemsize,
            copies=2,
            max_memory_mb=self.config.max_memory_mb,
            max_qubits=self.config.max_qubits,
            label="DistributedStateSimulator statevector",
        )
        r = self.config.rank_bits
        if r > num_qubits:
            raise ValidationError(f"rank_bits={r} cannot exceed circuit num_qubits={num_qubits}.")
        from ..compute.kernel import get_compute_kernel

        kernel = get_compute_kernel()
        if kernel.policy.max_memory_mb is not None:
            kernel.admit(
                1 << num_qubits,
                kernel.policy.max_memory_mb,
                itemsize=np.dtype(self.config.dtype).itemsize,
            )
        return r, 1 << r, num_qubits - r

    def _init_shards(self, num_ranks: int, local_dim: int) -> list[np.ndarray]:
        dt = np.dtype(self.config.dtype)
        shards = [np.zeros((local_dim,), dtype=dt) for _ in range(num_ranks)]
        shards[0][0] = 1.0
        return shards

    def _exchange_and_apply_remote_gate(
        self,
        shards: list[np.ndarray],
        matrix: np.ndarray,
        op_qubits: tuple[int, ...],
        rank_bits: int,
        local_qubits: int,
        ops: _TensorOps,
    ) -> tuple[int, int]:
        """Execute a cross-rank gate via explicit pairwise/group shard-block exchange."""
        num_ranks = 1 << rank_bits
        rank_wires = sorted(q for q in op_qubits if q < rank_bits)
        k_r = len(rank_wires)
        # Map global qubits to local group buffer qubits: rank_wires (0..k_r-1) + local_wires
        # (k_r..k_r+local_qubits-1)
        mapped_qubits = tuple(
            rank_wires.index(q) if q < rank_bits else k_r + (q - rank_bits) for q in op_qubits
        )
        group_n = k_r + local_qubits
        local_dim = 1 << local_qubits

        # Bitmasks in rank index space (rank qubit q corresponds to bit (rank_bits - 1 - q)).
        rank_bit_positions = [rank_bits - 1 - q for q in rank_wires]
        free_rank_positions = [pos for pos in range(rank_bits) if pos not in rank_bit_positions]

        # Iterate over all assignments of non-participating rank bits.
        num_groups = 1 << len(free_rank_positions)
        group_size = 1 << k_r
        bytes_per_shard = shards[0].nbytes

        for g in range(num_groups):
            base_rank = 0
            for bit_idx, pos in enumerate(free_rank_positions):
                if (g >> bit_idx) & 1:
                    base_rank |= 1 << pos

            # Collect the 2^k_r ranks in this communication group.
            group_ranks = []
            for sub in range(group_size):
                r_idx = base_rank
                # sub is ordered with rank_wires[0] as MSB of sub, matching big-endian
                # mapped_qubits.
                for w_idx, pos in enumerate(rank_bit_positions):
                    if (sub >> (k_r - 1 - w_idx)) & 1:
                        r_idx |= 1 << pos
                group_ranks.append(r_idx)

            # Gather shard blocks into contiguous group buffer, evolve, and scatter back.
            buf = np.empty((group_size, local_dim), dtype=shards[0].dtype)
            for i, r_idx in enumerate(group_ranks):
                buf[i] = shards[r_idx]

            out_flat = _apply_matrix(buf.reshape(-1), matrix, mapped_qubits, group_n, ops)
            out_buf = out_flat.reshape(group_size, local_dim)
            for i, r_idx in enumerate(group_ranks):
                shards[r_idx] = out_buf[i].copy()

        # Pairwise / group exchange communication cost:
        # For 1 participating rank bit (k_r == 1), every rank exchanges its shard with 1 partner ->
        # 1 round, P * shard_bytes.
        # For k_r > 1, each group of size 2^k_r exchanges (2^k_r - 1) remote blocks per rank.
        comm_rounds = 1
        bytes_transferred = num_ranks * (group_size - 1) * bytes_per_shard
        return comm_rounds, bytes_transferred

    def run_shards(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> tuple[list[np.ndarray], DistributedSimReport]:
        """Simulate the circuit across distributed shards and return (shards, report)."""
        t0 = time.perf_counter()
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        rank_bits, num_ranks, local_qubits = self._validate_circuit_width(n)
        local_dim = 1 << local_qubits

        resolved = _normalize_scalar_bindings(circuit, bindings)
        ops = _TensorOps()
        shards = self._init_shards(num_ranks, local_dim)

        comm_rounds = 0
        bytes_transferred = 0
        local_gates = 0
        remote_gates = 0

        for op in circuit.operations:
            if op.name == "barrier":
                continue
            matrix = _gate_matrix(
                op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
            ).astype(shards[0].dtype, copy=False)

            if all(q >= rank_bits for q in op.qubits):
                local_wires = tuple(q - rank_bits for q in op.qubits)
                for p in range(num_ranks):
                    shards[p] = _apply_matrix(shards[p], matrix, local_wires, local_qubits, ops)
                local_gates += 1
            else:
                rounds, nbytes = self._exchange_and_apply_remote_gate(
                    shards, matrix, op.qubits, rank_bits, local_qubits, ops
                )
                comm_rounds += rounds
                bytes_transferred += nbytes
                remote_gates += 1

        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            phase = np.exp(1j * gp)
            for p in range(num_ranks):
                shards[p] *= phase

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = DistributedSimReport(
            num_qubits=n,
            rank_bits=rank_bits,
            num_ranks=num_ranks,
            local_qubits=local_qubits,
            local_dim=local_dim,
            comm_rounds=comm_rounds,
            bytes_transferred=bytes_transferred,
            local_gates=local_gates,
            remote_gates=remote_gates,
            elapsed_ms=elapsed_ms,
        )
        self.last_report = report
        return shards, report

    def reconstruct_statevector(self, shards: Sequence[np.ndarray]) -> np.ndarray:
        """Reconstruct full 2^n statevector from ordered rank shards."""
        shard_list = list(shards)
        if not shard_list:
            raise ValidationError("shards must be a non-empty sequence of rank state arrays.")
        return np.concatenate(shard_list, axis=0)

    def statevector(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Simulate circuit in distributed shards and reconstruct full statevector."""
        shards, _ = self.run_shards(circuit, bindings)
        return self.reconstruct_statevector(shards)

    def expectation_from_shards(
        self,
        shards: Sequence[np.ndarray],
        observable,
        num_qubits: int,
    ) -> tuple[float, int, int]:
        """Compute <psi|O|psi> via distributed inner products across shards.

        Returns (expectation_value, comm_rounds, bytes_transferred).
        """
        rank_bits, num_ranks, local_qubits = self._validate_circuit_width(num_qubits)
        local_dim = 1 << local_qubits
        if len(shards) != num_ranks:
            raise ValidationError(
                f"Expected {num_ranks} shards for rank_bits={rank_bits}, got {len(shards)}."
            )
        for idx, shard in enumerate(shards):
            if getattr(shard, "shape", None) != (local_dim,):
                raise ValidationError(
                    f"Shard {idx} must have shape ({local_dim},), got "
                    f"{getattr(shard, 'shape', None)}."
                )
        if isinstance(observable, str):
            observable = PauliString(observable)
        if not isinstance(
            observable, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        ):
            raise ValidationError(
                "observable must be a PauliString, SparsePauliString, Hamiltonian, or "
                "SparseHamiltonian."
            )

        ops = _TensorOps()
        total = 0.0
        comm_rounds = 0
        bytes_transferred = 0
        bytes_per_shard = shards[0].nbytes

        for term in _pauli_terms(observable):
            word = _dense_word(term)
            if len(word) != num_qubits:
                raise ValidationError(
                    f"Observable width {len(word)} does not match num_qubits {num_qubits}."
                )
            rank_pauli = word[:rank_bits]
            local_pauli = word[rank_bits:]
            coeff = float(term.coefficient)

            rank_flip = 0
            for q, p in enumerate(rank_pauli):
                if p in ("X", "Y"):
                    rank_flip |= 1 << (rank_bits - 1 - q)

            if rank_flip == 0:
                # Purely diagonal on rank bits: no inter-rank shard transfer needed.
                term_sum = 0.0 + 0.0j
                for r in range(num_ranks):
                    rank_phase = 1.0 + 0.0j
                    for q, p in enumerate(rank_pauli):
                        if p == "Z" and ((r >> (rank_bits - 1 - q)) & 1):
                            rank_phase *= -1.0
                    local_exp = (
                        _pauli_expectation(shards[r], local_pauli, local_qubits, ops)
                        if local_qubits > 0
                        else float(np.real(np.vdot(shards[r], shards[r])))
                    )
                    term_sum += rank_phase * complex(local_exp)
                total += coeff * float(np.real(term_sum))
            else:
                # Off-diagonal on rank bits: each rank r pairs with r ^ rank_flip.
                comm_rounds += 1
                bytes_transferred += num_ranks * bytes_per_shard
                term_sum = 0.0 + 0.0j
                for r in range(num_ranks):
                    r_partner = r ^ rank_flip
                    rank_phase = 1.0 + 0.0j
                    for q, p in enumerate(rank_pauli):
                        b_ket = (r_partner >> (rank_bits - 1 - q)) & 1
                        if p == "Z" and b_ket:
                            rank_phase *= -1.0
                        elif p == "Y":
                            rank_phase *= 1.0j * (-1.0 if b_ket else 1.0)
                    ket_local = _apply_pauli_local(shards[r_partner], local_pauli)
                    local_dot = complex(np.vdot(shards[r], ket_local))
                    term_sum += rank_phase * local_dot
                total += coeff * float(np.real(term_sum))

        return float(total), comm_rounds, bytes_transferred

    def expectation(
        self,
        circuit: Circuit,
        observable,
        bindings: Mapping[str, object] | None = None,
    ) -> float:
        """Simulate circuit in distributed shards and compute expectation via distributed dot
        product.
        """
        shards, report = self.run_shards(circuit, bindings)
        val, exp_rounds, exp_bytes = self.expectation_from_shards(
            shards, observable, circuit.num_qubits
        )
        self.last_report = DistributedSimReport(
            num_qubits=report.num_qubits,
            rank_bits=report.rank_bits,
            num_ranks=report.num_ranks,
            local_qubits=report.local_qubits,
            local_dim=report.local_dim,
            comm_rounds=report.comm_rounds + exp_rounds,
            bytes_transferred=report.bytes_transferred + exp_bytes,
            local_gates=report.local_gates,
            remote_gates=report.remote_gates,
            elapsed_ms=report.elapsed_ms,
        )
        return val

    def expectations(
        self,
        circuit: Circuit,
        observables: Sequence,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Compute expectations for multiple observables from one distributed statevector run."""
        shards, report = self.run_shards(circuit, bindings)
        results = []
        extra_rounds = 0
        extra_bytes = 0
        for ob in observables:
            val, r, b = self.expectation_from_shards(shards, ob, circuit.num_qubits)
            results.append(val)
            extra_rounds += r
            extra_bytes += b
        self.last_report = DistributedSimReport(
            num_qubits=report.num_qubits,
            rank_bits=report.rank_bits,
            num_ranks=report.num_ranks,
            local_qubits=report.local_qubits,
            local_dim=report.local_dim,
            comm_rounds=report.comm_rounds + extra_rounds,
            bytes_transferred=report.bytes_transferred + extra_bytes,
            local_gates=report.local_gates,
            remote_gates=report.remote_gates,
            elapsed_ms=report.elapsed_ms,
        )
        return np.array(results, dtype=np.float64)

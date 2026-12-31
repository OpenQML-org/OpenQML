"""One model program and parameter layout for deep quantum-classical networks.

The architecture owns composition, parameter identity and resource planning.
Framework adapters own tensors and autodiff; execution adapters own hardware.
Increasing active depth changes execution, never the allocated parameter tree.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType

import numpy as np

from ..compute._tensor_train import TensorTrainPlan
from ..compute.kernel import memory_budget
from ..errors import ResourceError, ValidationError
from ..ir._serialization import resolve_operation_limit, resolve_serialization_limit
from ..ir.core import _ZERO_PHASE, Operation, OperationBuffer, _spawn_circuit, integer
from ..ir.observables import PauliString
from ..ir.parameters import Expression, _make_param_expr, real
from ..sim.dense import _TensorOps
from .cells import CustomCircuitPlan, FeatureCircuitPlan
from .deep import DeepQuantumPlan
from .layers import LayerSpec
from .multiscale import MultiscalePlan
from .operators import OperatorContext, OperatorSpec, input_metadata

_obj_setattr = object.__setattr__
_op_new = Operation.__new__
_expr_new = Expression.__new__
_pauli_new = PauliString.__new__
_layer_spec_new = LayerSpec.__new__

_VALID_CELL_KINDS = frozenset(
    {
        "multiscale",
        "residual-channel",
        "qcnn",
        "hardware-efficient",
        "custom",
        "activation",
        "memory",
        "born",
    }
)
_ENCODING_V2_KINDS = frozenset({"qcnn", "multiscale"})
_PROJECTION_POLICIES = frozenset({"auto", "dense", "tensor-train"})
_NATIVE_EXECUTION_MODES = frozenset(
    {"auto", "pauli", "pauli-transfer", "planned", "tensor-network"}
)
_READOUT_POOLING_MODES = frozenset({"none", "mean", "sum", "first", "pair-invariant"})
_INPUT_LIFT_MODES = frozenset({"none", "graph-pairs"})
_INITIALIZERS = frozenset({"normal", "zeros", "ones", "quantum"})


def _make_op(name: str, qubits: tuple[int, ...], params: tuple) -> Operation:
    op = _op_new(Operation)
    _obj_setattr(op, "name", name)
    _obj_setattr(op, "qubits", qubits)
    _obj_setattr(op, "params", params)
    _obj_setattr(op, "clbits", ())
    _obj_setattr(op, "matrix", None)
    _obj_setattr(op, "kraus", None)
    _obj_setattr(op, "condition", None)
    _obj_setattr(op, "blocks", ())
    return op


def _make_neg_param_expr(name: str) -> Expression:
    obj = _expr_new(Expression)
    _obj_setattr(obj, "terms", ((name, -1.0),))
    _obj_setattr(obj, "constant", -0.0)
    _obj_setattr(obj, "op", None)
    _obj_setattr(obj, "args", ())
    _obj_setattr(obj, "_parameters_cache", frozenset((name,)))
    _obj_setattr(obj, "_parameter_free", False)
    _obj_setattr(obj, "_raw_constants", False)
    return obj


def _make_pauli(paulis: str) -> PauliString:
    obj = _pauli_new(PauliString)
    _obj_setattr(obj, "paulis", paulis)
    _obj_setattr(obj, "coefficient", 1.0)
    return obj


def _make_circuit_fast(num_qubits: int, ops: list, param_names: tuple[str, ...]):
    circuit = _spawn_circuit(num_qubits, OperationBuffer.from_tuple(tuple(ops)), 0, _ZERO_PHASE)
    _obj_setattr(circuit, "_parameter_names", param_names)
    return circuit


def _make_layer_spec_fast(
    circuit, inputs: tuple[str, ...], weights: tuple[str, ...], observables: tuple
):
    spec = _layer_spec_new(LayerSpec)
    _obj_setattr(spec, "circuit", circuit)
    _obj_setattr(spec, "input_parameters", inputs)
    _obj_setattr(spec, "weight_parameters", weights)
    _obj_setattr(spec, "observables", observables)
    return spec


def _build_feature_circuit_plan(
    num_qubits: int,
    depth: int,
    num_outputs: int,
    reupload: bool,
    max_operations: int,
    pooling: bool,
    retained_qubits: int,
    initial_reupload: bool,
) -> FeatureCircuitPlan:
    n = num_qubits
    limit = max_operations
    retained = min(retained_qubits, n)
    if (pooling and num_outputs.bit_length() > 2 * retained) or (
        not pooling and num_outputs > 3 * n
    ):
        raise ValidationError("Requested readouts exceed the retained Pauli basis.")
    if n > limit:
        raise ResourceError("Feature encoding exceeds max_operations.")

    inputs = tuple(f"feature_{q}" for q in range(n))
    input_params = tuple((_make_param_expr(name),) for name in inputs)
    make_op = _make_op
    make_expr = _make_param_expr
    ops = [make_op("ry", (q,), input_params[q]) for q in range(n)]
    ops_append = ops.append
    ops_extend = ops.extend
    weights: list[str] = []
    weights_extend = weights.extend
    w_idx = 0

    active = list(range(n))
    first_stage = True
    while True:
        active_len = len(active)
        for layer in range(depth):
            if reupload and (layer or not first_stage or initial_reupload):
                if len(ops) + active_len > limit:
                    raise ResourceError("Feature circuit exceeds max_operations.")
                ops_extend(make_op("ry", (q,), input_params[q]) for q in active)
            if pooling:
                if active_len == 1:
                    if len(ops) + 3 > limit:
                        raise ResourceError("Feature circuit exceeds max_operations.")
                    q0 = (active[0],)
                    n0, n1, n2 = f"cell_{w_idx}", f"cell_{w_idx + 1}", f"cell_{w_idx + 2}"
                    w_idx += 3
                    weights_extend((n0, n1, n2))
                    ops_append(make_op("rz", q0, (make_expr(n0),)))
                    ops_append(make_op("ry", q0, (make_expr(n1),)))
                    ops_append(make_op("rz", q0, (make_expr(n2),)))
                for parity in (0, 1):
                    pair_count = (active_len - parity) // 2
                    if pair_count > 0:
                        if len(ops) + 15 * pair_count > limit:
                            raise ResourceError("Feature circuit exceeds max_operations.")
                        names = tuple(f"cell_{w_idx + i}" for i in range(15))
                        w_idx += 15
                        weights_extend(names)
                        p = tuple((make_expr(name),) for name in names)
                        p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14 = p
                        for idx in range(parity, active_len - 1, 2):
                            a = active[idx]
                            c = active[idx + 1]
                            qa = (a,)
                            qc = (c,)
                            qac = (a, c)
                            ops_extend(
                                (
                                    make_op("rz", qa, p0),
                                    make_op("ry", qa, p1),
                                    make_op("rz", qa, p2),
                                    make_op("rz", qc, p3),
                                    make_op("ry", qc, p4),
                                    make_op("rz", qc, p5),
                                    make_op("rxx", qac, p6),
                                    make_op("ryy", qac, p7),
                                    make_op("rzz", qac, p8),
                                    make_op("rz", qa, p9),
                                    make_op("ry", qa, p10),
                                    make_op("rz", qa, p11),
                                    make_op("rz", qc, p12),
                                    make_op("ry", qc, p13),
                                    make_op("rz", qc, p14),
                                )
                            )
            else:
                ent_count = active_len if active_len > 1 else 0
                if len(ops) + 3 * active_len + ent_count > limit:
                    raise ResourceError("Feature circuit exceeds max_operations.")
                for q in active:
                    qq = (q,)
                    n0, n1, n2 = f"cell_{w_idx}", f"cell_{w_idx + 1}", f"cell_{w_idx + 2}"
                    w_idx += 3
                    weights_extend((n0, n1, n2))
                    ops_append(make_op("rx", qq, (make_expr(n0),)))
                    ops_append(make_op("ry", qq, (make_expr(n1),)))
                    ops_append(make_op("rz", qq, (make_expr(n2),)))
                if active_len > 1:
                    for idx in range(active_len):
                        a = active[idx]
                        c = active[idx + 1] if idx + 1 < active_len else active[0]
                        nm = f"cell_{w_idx}"
                        w_idx += 1
                        weights.append(nm)
                        ops_append(make_op("rzz", (a, c), (make_expr(nm),)))
        if not pooling or active_len <= retained:
            break
        removed = min(active_len // 2, active_len - retained)
        if len(ops) + 3 * removed > limit:
            raise ResourceError("Feature circuit exceeds max_operations.")
        n0, n1, n2 = f"cell_{w_idx}", f"cell_{w_idx + 1}", f"cell_{w_idx + 2}"
        w_idx += 3
        weights_extend((n0, n1, n2))
        s0 = (make_expr(n0),)
        s1 = (make_expr(n1),)
        s2 = (make_expr(n2),)
        limit_idx = 2 * removed
        for idx in range(0, limit_idx, 2):
            a = active[idx]
            c = active[idx + 1]
            qac = (a, c)
            ops_append(make_op("ry", (a,), s0))
            ops_append(make_op("cry", qac, s1))
            ops_append(make_op("crz", qac, s2))
        active = active[1:limit_idx:2] + active[limit_idx:]
        first_stage = False

    if pooling:
        readouts = []
        base_word = ["I"] * n
        for i in range(num_outputs):
            value = i + 1
            for q in active:
                base_word[q] = "IXYZ"[value & 3]
                value >>= 2
            readouts.append(_make_pauli("".join(base_word)))
        observables = tuple(readouts)
    else:
        observables = tuple(
            _make_pauli("I" * (i % n) + "XYZ"[i // n] + "I" * (n - (i % n) - 1))
            for i in range(num_outputs)
        )

    weights_tuple = tuple(weights)
    param_names = tuple(sorted(inputs + weights_tuple))
    circuit = _make_circuit_fast(n, ops, param_names)
    spec = _make_layer_spec_fast(circuit, inputs, weights_tuple, observables)

    plan = object.__new__(FeatureCircuitPlan)
    _obj_setattr(plan, "num_qubits", n)
    _obj_setattr(plan, "depth", depth)
    _obj_setattr(plan, "num_outputs", num_outputs)
    _obj_setattr(plan, "reupload", reupload)
    _obj_setattr(plan, "max_operations", limit)
    _obj_setattr(plan, "pooling", pooling)
    _obj_setattr(plan, "retained_qubits", retained_qubits)
    _obj_setattr(plan, "_initial_reupload", initial_reupload)
    _obj_setattr(plan, "retained_wires", tuple(active))
    _obj_setattr(plan, "spec", spec)
    return plan


def _build_multiscale_plan(
    num_qubits: int,
    bond_qubits: int,
    depth: int,
    num_outputs: int,
    reupload: bool,
    max_operations: int,
    initial_reupload: bool,
    preserve_old_pooling: bool,
) -> MultiscalePlan:
    n = num_qubits
    k = min(bond_qubits, n)
    limit = max_operations
    if num_outputs.bit_length() > 2 * k:
        raise ValidationError("num_outputs exceeds the nonidentity retained Pauli basis.")
    if n > limit:
        raise ResourceError("Input encoding exceeds max_operations.")

    inputs = tuple(f"ms_x_{q}" for q in range(n))
    input_params = tuple((_make_param_expr(name),) for name in inputs)
    make_op = _make_op
    make_expr = _make_param_expr
    ops = [make_op("ry", (q,), input_params[q]) for q in range(n)]
    ops_append = ops.append
    weights: list[str] = []
    weights_extend = weights.extend
    w_idx = 0

    def retain(block):
        if len(block) <= k:
            return block
        kept = block[::2][:k]
        if preserve_old_pooling or len(kept) == k:
            return kept
        return tuple(sorted(kept + block[1::2][: k - len(kept)]))

    blocks = [tuple(range(q, min(q + k, n))) for q in range(0, n, k)]
    scale = 0
    while True:
        num_blocks = len(blocks)
        merged = [
            blocks[i] + (blocks[i + 1] if i + 1 < num_blocks else ())
            for i in range(0, num_blocks, 2)
        ]
        n_active = sum(len(b) for b in blocks)
        disentangle_pairs = max(0, (num_blocks - 1) // 2)
        merge_pairs = sum(max(0, len(b) - 1) for b in merged)
        for layer in range(depth):
            do_reupload = reupload and (scale or layer or initial_reupload)
            layer_ops = n_active * (4 if do_reupload else 3) + 3 * (disentangle_pairs + merge_pairs)
            if len(ops) + layer_ops > limit:
                raise ResourceError("Multiscale construction exceeds max_operations.")
            for block in blocks:
                for q in block:
                    qq = (q,)
                    if do_reupload:
                        ops_append(make_op("ry", qq, input_params[q]))
                    n0, n1, n2 = f"ms_w_{w_idx}", f"ms_w_{w_idx + 1}", f"ms_w_{w_idx + 2}"
                    w_idx += 3
                    weights_extend((n0, n1, n2))
                    ops_append(make_op("rz", qq, (make_expr(n0),)))
                    ops_append(make_op("ry", qq, (make_expr(n1),)))
                    ops_append(make_op("rz", qq, (make_expr(n2),)))
            for i in range(1, num_blocks - 1, 2):
                qab = (blocks[i][-1], blocks[i + 1][0])
                n0, n1, n2 = f"ms_w_{w_idx}", f"ms_w_{w_idx + 1}", f"ms_w_{w_idx + 2}"
                w_idx += 3
                weights_extend((n0, n1, n2))
                ops_append(make_op("rxx", qab, (make_expr(n0),)))
                ops_append(make_op("ryy", qab, (make_expr(n1),)))
                ops_append(make_op("rzz", qab, (make_expr(n2),)))
            for block in merged:
                blen = len(block) - 1
                for offset in (0, 1):
                    for i in range(offset, blen, 2):
                        qab = (block[i], block[i + 1])
                        n0, n1, n2 = f"ms_w_{w_idx}", f"ms_w_{w_idx + 1}", f"ms_w_{w_idx + 2}"
                        w_idx += 3
                        weights_extend((n0, n1, n2))
                        ops_append(make_op("rxx", qab, (make_expr(n0),)))
                        ops_append(make_op("ryy", qab, (make_expr(n1),)))
                        ops_append(make_op("rzz", qab, (make_expr(n2),)))
        scale += 1
        if num_blocks == 1:
            roots = blocks[0]
            break
        blocks = [retain(block) for block in merged]

    if num_outputs.bit_length() > 2 * len(roots):
        raise ValidationError("num_outputs exceeds the nonidentity retained Pauli basis.")

    observables = []
    base_word = ["I"] * n
    for value in range(1, num_outputs + 1):
        v = value
        for q in roots:
            base_word[q] = "IXYZ"[v & 3]
            v >>= 2
        observables.append(_make_pauli("".join(base_word)))

    weights_tuple = tuple(weights)
    param_names = tuple(sorted(inputs + weights_tuple))
    circuit = _make_circuit_fast(n, ops, param_names)
    spec = _make_layer_spec_fast(circuit, inputs, weights_tuple, tuple(observables))

    plan = object.__new__(MultiscalePlan)
    _obj_setattr(plan, "num_qubits", n)
    _obj_setattr(plan, "bond_qubits", bond_qubits)
    _obj_setattr(plan, "depth", depth)
    _obj_setattr(plan, "num_outputs", num_outputs)
    _obj_setattr(plan, "disentangle", True)
    _obj_setattr(plan, "reupload", reupload)
    _obj_setattr(plan, "max_operations", limit)
    _obj_setattr(plan, "_initial_reupload", initial_reupload)
    _obj_setattr(plan, "_preserve_old_pooling", preserve_old_pooling)
    _obj_setattr(plan, "retained_wires", tuple(roots))
    _obj_setattr(plan, "scales", scale)
    _obj_setattr(plan, "spec", spec)
    return plan


def _build_deep_quantum_plan(
    num_qubits: int,
    depth: int,
    reupload: bool,
    initial_mixing: float,
    max_operations: int,
) -> DeepQuantumPlan:
    n = num_qubits
    per_block = 4 * n + 6 * (n - 1) + 2 + (2 * n if reupload else 0)
    if n + depth * per_block > max_operations:
        raise ResourceError("Deep quantum construction exceeds max_operations.")

    inputs = tuple(f"deep_x_{i}" for i in range(n))
    input_params = tuple((_make_param_expr(name),) for name in inputs)
    neg_input_params = tuple((_make_neg_param_expr(name),) for name in inputs) if reupload else ()
    make_op = _make_op
    make_expr = _make_param_expr

    ops = [make_op("ry", (i + 1,), input_params[i]) for i in range(n)]
    ops_append = ops.append
    cx_ops = tuple(make_op("cx", (i, i + 1), ()) for i in range(1, n))
    reset_op = make_op("reset", (0,), ())
    mix_angle = 2.0 * math.asin(math.sqrt(initial_mixing))
    n_single = 2 * n
    n_pairs = n - 1
    n_gates = n_single + n_pairs

    weights: list[str] = []
    weights_append = weights.append
    pairs: list[tuple[int, int]] = []
    pairs_append = pairs.append
    constants: list[tuple[int, float]] = []

    for layer in range(depth):
        if reupload:
            for i in range(n):
                ops_append(make_op("rz", (i + 1,), input_params[i]))
        mix_idx = len(weights)
        constants.append((mix_idx, mix_angle))
        mix_name = f"deep_{layer}_mix"
        weights_append(mix_name)
        ops_append(make_op("ry", (0,), (make_expr(mix_name),)))

        f_start = len(weights)
        f_prefix = f"deep_{layer}_f_"
        g_idx = 0
        for q in range(1, n + 1):
            q0q = (0, q)
            name_y = f"{f_prefix}{g_idx}"
            weights_append(name_y)
            ops_append(make_op("cry", q0q, (make_expr(name_y),)))
            g_idx += 1
            name_z = f"{f_prefix}{g_idx}"
            weights_append(name_z)
            ops_append(make_op("crz", q0q, (make_expr(name_z),)))
            g_idx += 1
        for j in range(n_pairs):
            name_zz = f"{f_prefix}{g_idx}"
            weights_append(name_zz)
            cx = cx_ops[j]
            ops_append(cx)
            ops_append(make_op("crz", (0, j + 2), (make_expr(name_zz),)))
            ops_append(cx)
            g_idx += 1

        r_prefix = f"deep_{layer}_r_"
        g_idx = n_gates - 1
        for j in range(n_pairs - 1, -1, -1):
            r_idx = len(weights)
            pairs_append((f_start + g_idx, r_idx))
            name_zz = f"{r_prefix}{g_idx}"
            weights_append(name_zz)
            cx = cx_ops[j]
            ops_append(cx)
            ops_append(make_op("crz", (0, j + 2), (make_expr(name_zz),)))
            ops_append(cx)
            g_idx -= 1
        for q in range(n, 0, -1):
            q0q = (0, q)
            r_idx = len(weights)
            pairs_append((f_start + g_idx, r_idx))
            name_z = f"{r_prefix}{g_idx}"
            weights_append(name_z)
            ops_append(make_op("crz", q0q, (make_expr(name_z),)))
            g_idx -= 1
            r_idx = len(weights)
            pairs_append((f_start + g_idx, r_idx))
            name_y = f"{r_prefix}{g_idx}"
            weights_append(name_y)
            ops_append(make_op("cry", q0q, (make_expr(name_y),)))
            g_idx -= 1

        ops_append(reset_op)
        if reupload:
            for i in range(n - 1, -1, -1):
                ops_append(make_op("rz", (i + 1,), neg_input_params[i]))

    observables = tuple(_make_pauli("I" * i + "Z" + "I" * (n - i)) for i in range(1, n + 1))
    weights_tuple = tuple(weights)
    param_names = tuple(sorted(inputs + weights_tuple))
    circuit = _make_circuit_fast(n + 1, ops, param_names)
    spec = _make_layer_spec_fast(circuit, inputs, weights_tuple, observables)

    plan = object.__new__(DeepQuantumPlan)
    _obj_setattr(plan, "num_qubits", n)
    _obj_setattr(plan, "depth", depth)
    _obj_setattr(plan, "reupload", reupload)
    _obj_setattr(plan, "initial_mixing", initial_mixing)
    _obj_setattr(plan, "max_operations", max_operations)
    _obj_setattr(plan, "spec", spec)
    _obj_setattr(plan, "initialization_pairs", tuple(pairs))
    _obj_setattr(plan, "initialization_values", tuple(constants))
    return plan


@lru_cache(maxsize=256)
def _compile_cell_cached(spec: "QuantumCellSpec", effective_max_memory_mb):
    kind = spec.kind
    limit = resolve_operation_limit(spec.max_operations)
    if kind == "activation":
        from .activations import QuantumActivationPlan

        return QuantumActivationPlan(
            spec.depth,
            spec.num_outputs,
            limit,
            num_qubits=spec.num_qubits,
            max_memory_mb=effective_max_memory_mb,
        )
    if kind == "memory":
        from .channels import QuantumChannelPlan

        return QuantumChannelPlan(
            spec.memory_qubits,
            spec.num_qubits - spec.memory_qubits,
            spec.depth,
            spec.num_outputs,
            spec.reupload,
            limit,
            effective_max_memory_mb,
            spec.visible_qubits,
        )
    if kind == "born":
        from .generative import BornCircuitPlan

        return BornCircuitPlan(
            spec.num_qubits,
            spec.visible_qubits,
            spec.depth,
            spec.reupload,
            limit,
            effective_max_memory_mb,
        )
    if kind in {"qcnn", "hardware-efficient"}:
        return _build_feature_circuit_plan(
            spec.num_qubits,
            spec.depth,
            spec.num_outputs,
            spec.reupload,
            limit,
            kind == "qcnn",
            spec.bond_qubits,
            spec.encoding_version == 1,
        )
    if kind == "residual-channel":
        return _build_deep_quantum_plan(
            spec.num_qubits,
            spec.depth,
            spec.reupload,
            spec.initial_mixing,
            limit,
        )
    return _build_multiscale_plan(
        spec.num_qubits,
        spec.bond_qubits,
        spec.depth,
        spec.num_outputs,
        spec.reupload,
        limit,
        spec.encoding_version == 1,
        spec.pooling_version == 1,
    )


@lru_cache(maxsize=512)
def _resolve_projection_plan(
    a: int, b: int, bond_dimension: int, max_memory_mb: float, projection_policy: str
):
    # Choose the model's parameter layout from its mathematical structure.
    # Hardware memory may reject that layout, but never silently changes it.
    if projection_policy == "dense" or (
        projection_policy == "auto"
        and TensorTrainPlan.parameter_count_for_features(a, b, bond_dimension) >= a * b
    ):
        return None, ()
    plan = TensorTrainPlan.from_features(
        a, b, bond_dimension=bond_dimension, max_memory_mb=max_memory_mb
    )
    power = math.prod(plan.ranks[1:-1]) ** (-1 / (2 * len(plan.core_shapes)))
    core_scales = tuple(power / math.sqrt(shape[1]) for shape in plan.core_shapes)
    return plan, core_scales


def _build_cell_init_plan(cell):
    pairs = getattr(cell, "initialization_pairs", ())
    values = getattr(cell, "initialization_values", ())
    if not pairs and not values:
        return None
    if pairs:
        src = np.fromiter((a for a, _ in pairs), dtype=np.intp, count=len(pairs))
        dst = np.fromiter((b for _, b in pairs), dtype=np.intp, count=len(pairs))
        dst_set = set(dst.tolist())
        vectorized_ok = len(dst_set) == len(dst) and dst_set.isdisjoint(src.tolist())
    else:
        src = None
        dst = None
        vectorized_ok = True
    if values:
        v_idx = np.fromiter((idx for idx, _ in values), dtype=np.intp, count=len(values))
        v_val = np.fromiter((val for _, val in values), dtype=np.float64, count=len(values))
    else:
        v_idx = None
        v_val = None
    return (src, dst, v_idx, v_val, vectorized_ok)


def _parameter_admission_limit(max_parameters, max_memory_mb):
    capacity = max(1, int(max_memory_mb * 2**20) // 8)
    return (
        capacity
        if max_parameters is None
        else min(capacity, integer(max_parameters, "max_parameters", 1))
    )


def _constructor_admission(depth, visible_qubits, options):
    limit = _parameter_admission_limit(
        options.get("max_parameters"), memory_budget(options.get("max_memory_mb"))
    )
    hidden = integer(options.get("hidden_features", 32), "hidden_features", 1)
    if depth * (2 * hidden + 2) > limit or visible_qubits >= limit.bit_length():
        raise ResourceError("Requested model exceeds the parameter admission budget.")


@dataclass(frozen=True)
class QuantumCellSpec:
    kind: str = "multiscale"
    num_qubits: int = 4
    depth: int = 1
    bond_qubits: int = 1
    num_outputs: int = 3
    reupload: bool = True
    initial_mixing: float = 0.1
    max_operations: int | None = None
    program_json: str | None = None
    memory_qubits: int = 0
    visible_qubits: int = 0
    encoding_version: int = field(default=2, kw_only=True, repr=False)
    pooling_version: int = field(default=2, kw_only=True, repr=False)
    _custom_spec: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        kind = self.kind
        if kind not in _VALID_CELL_KINDS:
            raise ValidationError("Unknown quantum cell kind.")
        nq = integer(self.num_qubits, "num_qubits", 1)
        dp = integer(self.depth, "depth", 1)
        bq = integer(self.bond_qubits, "bond_qubits", 1)
        no = integer(self.num_outputs, "num_outputs", 1)
        mo = None if self.max_operations is None else resolve_operation_limit(self.max_operations)
        mq = integer(self.memory_qubits, "memory_qubits", 0)
        vq = integer(self.visible_qubits, "visible_qubits", 0)
        _obj_setattr(self, "num_qubits", nq)
        _obj_setattr(self, "depth", dp)
        _obj_setattr(self, "bond_qubits", bq)
        _obj_setattr(self, "num_outputs", no)
        _obj_setattr(self, "max_operations", mo)
        _obj_setattr(self, "memory_qubits", mq)
        _obj_setattr(self, "visible_qubits", vq)
        if kind == "activation" and no.bit_length() > 2 * nq:
            raise ValidationError("Activation readouts exceed the nonidentity Pauli basis.")
        if kind == "memory" and not 0 < mq < nq:
            raise ValidationError(
                "Quantum memory requires a memory and fresh environment register."
            )
        if kind == "born" and not 0 < vq <= nq:
            raise ValidationError("Born cells need a visible register within their circuit.")
        if kind == "memory" and vq > mq:
            raise ValidationError("Visible register exceeds the memory width.")
        if type(self.reupload) is not bool:
            raise ValidationError("reupload must be a boolean.")
        version = integer(self.encoding_version, "encoding_version", 1)
        if version not in (1, 2):
            raise ValidationError("Unsupported quantum cell encoding version.")
        if kind not in _ENCODING_V2_KINDS or not self.reupload:
            version = 2
        _obj_setattr(self, "encoding_version", version)
        pooling = integer(self.pooling_version, "pooling_version", 1)
        if pooling not in (1, 2):
            raise ValidationError("Unsupported quantum cell pooling version.")
        if kind != "multiscale" or nq <= bq or not (0 < nq % bq < bq - 1):
            pooling = 1
        _obj_setattr(self, "pooling_version", pooling)
        mixing = real(self.initial_mixing)
        if not 0 < mixing < 1:
            raise ValidationError("initial_mixing must lie strictly between zero and one.")
        _obj_setattr(self, "initial_mixing", mixing)
        if kind == "custom":
            from ..ir._serialization import load_json

            if not isinstance(self.program_json, str):
                raise ValidationError("Custom cells require a portable LayerSpec JSON document.")
            payload = load_json(
                self.program_json, resolve_serialization_limit(), label="Custom quantum cell"
            )
            spec = LayerSpec.from_dict(payload, max_operations=mo)
            if not spec.input_parameters:
                raise ValidationError("A custom hybrid cell needs input parameters.")
            _obj_setattr(self, "_custom_spec", spec)
            _obj_setattr(self, "num_qubits", spec.circuit.num_qubits)
            _obj_setattr(self, "num_outputs", len(spec.observables))
            _obj_setattr(
                self,
                "program_json",
                spec.to_json(indent=None, max_bytes=resolve_serialization_limit()),
            )
        elif self.program_json is not None:
            raise ValidationError("program_json is only valid for custom quantum cells.")

    def to_dict(self):
        value = {
            "kind": self.kind,
            "num_qubits": self.num_qubits,
            "depth": self.depth,
            "bond_qubits": self.bond_qubits,
            "num_outputs": self.num_outputs,
            "reupload": self.reupload,
            "initial_mixing": self.initial_mixing,
            "max_operations": self.max_operations,
        }
        if self.program_json is not None:
            value["program_json"] = self.program_json
        if self.reupload and self.kind in _ENCODING_V2_KINDS and self.encoding_version == 2:
            value["encoding_version"] = 2
        if self.pooling_version == 2:
            value["pooling_version"] = 2
        if self.memory_qubits:
            value["memory_qubits"] = self.memory_qubits
        if self.visible_qubits:
            value["visible_qubits"] = self.visible_qubits
        return value

    @classmethod
    def from_spec(cls, spec, *, max_operations=None):
        if not isinstance(spec, LayerSpec):
            raise ValidationError("Provide a portable LayerSpec.")
        return cls(kind="custom", program_json=spec.to_json(), max_operations=max_operations)

    def compile(self, *, max_memory_mb=256):
        if self.kind == "custom":
            return CustomCircuitPlan(self._custom_spec)

        def checked(plan):
            if (
                self.max_operations is None
                and len(plan.spec.circuit.operations) > resolve_operation_limit()
            ):
                raise ResourceError(
                    "Cached cell construction exceeds the current operation budget."
                )
            return plan

        if self.kind in {"memory", "born"}:
            try:
                return checked(_compile_cell_cached(self, max_memory_mb))
            except TypeError:
                if self.kind == "memory":
                    from .channels import QuantumChannelPlan

                    return QuantumChannelPlan(
                        self.memory_qubits,
                        self.num_qubits - self.memory_qubits,
                        self.depth,
                        self.num_outputs,
                        self.reupload,
                        self.max_operations,
                        max_memory_mb,
                        self.visible_qubits,
                    )
                from .generative import BornCircuitPlan

                return BornCircuitPlan(
                    self.num_qubits,
                    self.visible_qubits,
                    self.depth,
                    self.reupload,
                    self.max_operations,
                    max_memory_mb,
                )
        return checked(_compile_cell_cached(self, None))


@dataclass(frozen=True)
class NetworkParameter:
    name: str
    shape: tuple
    role: str
    group: str
    initialization: str = "normal"
    scale: float = 0.1


@dataclass(frozen=True, eq=False)
class HybridArchitecture:
    input_features: int
    output_features: int
    hidden_features: int = 32
    depth: int = 6
    quantum: object = field(default_factory=QuantumCellSpec)
    expansion: int = 2
    bond_dimension: int = 4
    projection_policy: str = "auto"
    max_parameters: int | None = None
    max_memory_mb: float | None = None
    rematerialize: bool = True
    norm_epsilon: float = 1e-5
    operators: object = field(default_factory=OperatorSpec)
    readout_pooling: str = "none"
    input_lift: str = "none"
    native_execution: str = "auto"
    block_inputs: tuple | None = None
    block_merges: tuple | None = None
    parameters: tuple = field(init=False, repr=False)
    cells: tuple = field(init=False, repr=False)
    operator_specs: tuple = field(init=False, repr=False)
    projections: object = field(init=False, repr=False)
    projection_shapes: object = field(init=False, repr=False)
    _by_name: object = field(init=False, repr=False)
    _projection_plans: dict = field(init=False, repr=False)
    _has_terminal: bool = field(init=False, repr=False)
    _stateful_blocks: frozenset = field(init=False, repr=False)
    _expected_shapes: tuple = field(init=False, repr=False)
    _role_counts: MappingProxyType = field(init=False, repr=False)
    _total_parameters: int = field(init=False, repr=False)
    _proj_parameters: int = field(init=False, repr=False)
    _dense_proj_parameters: int = field(init=False, repr=False)
    _proj_reprs: MappingProxyType = field(init=False, repr=False)
    _automatic_memory: bool = field(init=False, repr=False, compare=False)
    _probability_output: bool = field(init=False, repr=False)
    _topology: tuple = field(init=False, repr=False)
    _merges: tuple = field(init=False, repr=False)
    _fingerprint_cache: str | None = field(default=None, init=False, repr=False)
    _cell_init_plans: dict = field(init=False, repr=False)

    def __post_init__(self):
        in_f = integer(self.input_features, "input_features", 1)
        out_f = integer(self.output_features, "output_features", 1)
        h = integer(self.hidden_features, "hidden_features", 1)
        depth = integer(self.depth, "depth", 1)
        expansion = integer(self.expansion, "expansion", 1)
        bond_dim = integer(self.bond_dimension, "bond_dimension", 1)
        max_mem = memory_budget(self.max_memory_mb)
        _obj_setattr(self, "_automatic_memory", self.max_memory_mb is None)
        max_params = _parameter_admission_limit(self.max_parameters, max_mem)
        _obj_setattr(self, "input_features", in_f)
        _obj_setattr(self, "output_features", out_f)
        _obj_setattr(self, "hidden_features", h)
        _obj_setattr(self, "depth", depth)
        _obj_setattr(self, "expansion", expansion)
        _obj_setattr(self, "bond_dimension", bond_dim)
        if self.max_parameters is not None:
            _obj_setattr(self, "max_parameters", integer(self.max_parameters, "max_parameters", 1))
        norm_eps = real(self.norm_epsilon)
        if max_mem <= 0 or norm_eps <= 0:
            raise ValidationError("Memory and normalization epsilon must be positive.")
        _obj_setattr(self, "max_memory_mb", max_mem)
        _obj_setattr(self, "norm_epsilon", norm_eps)
        if type(self.rematerialize) is not bool:
            raise ValidationError("rematerialize must be a boolean.")
        if self.projection_policy not in _PROJECTION_POLICIES:
            raise ValidationError("projection_policy must be auto, dense or tensor-train.")
        if self.native_execution not in _NATIVE_EXECUTION_MODES:
            raise ValidationError("Unknown native execution method.")
        if self.readout_pooling not in _READOUT_POOLING_MODES:
            raise ValidationError("Unknown readout pooling.")
        if self.input_lift not in _INPUT_LIFT_MODES:
            raise ValidationError("input_lift must be none or graph-pairs.")
        if self.readout_pooling == "pair-invariant" and self.input_lift != "graph-pairs":
            raise ValidationError("pair-invariant readout requires graph-pairs input lifting.")
        if depth * (2 * h + 2) > max_params:
            raise ResourceError("Architecture depth exceeds the parameter admission budget.")

        if self.block_inputs is None:
            topology = tuple((i - 1,) for i in range(depth))
        else:
            try:
                topology = tuple(tuple(row) for row in self.block_inputs)
            except TypeError as exc:
                raise ValidationError(
                    "block_inputs must list each block's source indices."
                ) from exc
            if len(topology) != depth:
                raise ValidationError("Provide one source-index tuple per block.")
            checked = []
            for i, row in enumerate(topology):
                sources = tuple(integer(j, "block source", -1) for j in row)
                if not sources or len(set(sources)) != len(sources) or any(j >= i for j in sources):
                    raise ValidationError(
                        "Block sources must be unique preceding blocks or -1 for the stem."
                    )
                checked.append(sources)
            topology = tuple(checked)
            _obj_setattr(self, "block_inputs", topology)
        if self.block_merges is None:
            merges = ("sum",) * depth
        else:
            merges = tuple(self.block_merges)
            if len(merges) != depth or any(m not in {"sum", "mean", "concat"} for m in merges):
                raise ValidationError("Provide a sum, mean or concat merge per block.")
            _obj_setattr(self, "block_merges", merges)
        _obj_setattr(self, "_topology", topology)
        _obj_setattr(self, "_merges", merges)

        if isinstance(self.operators, OperatorSpec):
            operators = (self.operators,) * depth
            if self.operators.implementation.terminal and depth > 1:
                raise ValidationError("A probability readout must be the final network operator.")
        else:
            operators = tuple(self.operators)
            if len(operators) != depth or any(not isinstance(o, OperatorSpec) for o in operators):
                raise ValidationError("Provide one OperatorSpec or one operator per block.")
            last_idx = depth - 1
            for index, op in enumerate(operators):
                if op.implementation.terminal and index != last_idx:
                    raise ValidationError(
                        "A probability readout must be the final network operator."
                    )

        for i, op in enumerate(operators):
            if not op.implementation.supports_input_lift(
                self.input_lift, entry=(-1 in topology[i] and i == 0)
            ):
                raise ValidationError(
                    f"Operator {op.kind!r} does not support input lift "
                    f"{self.input_lift!r} at block {i}."
                )
        _obj_setattr(self, "operators", operators)
        _obj_setattr(self, "operator_specs", operators)
        has_terminal = bool(operators[-1].implementation.terminal)
        if has_terminal:
            operators[-1].implementation.validate_output(
                out_f, self.readout_pooling, operators[-1].config
            )

        if isinstance(self.quantum, QuantumCellSpec):
            compiled = self.quantum.compile(max_memory_mb=max_mem)
            cells = (compiled,) * depth
        else:
            configurations = tuple(self.quantum)
            if len(configurations) != depth or any(
                not isinstance(c, QuantumCellSpec) for c in configurations
            ):
                raise ValidationError("Provide one QuantumCellSpec or one spec per hybrid block.")
            cell_cache = {}
            for configuration in configurations:
                if configuration not in cell_cache:
                    cell_cache[configuration] = configuration.compile(max_memory_mb=max_mem)
            cells = tuple(cell_cache[c] for c in configurations)
            _obj_setattr(self, "quantum", configurations)

        descriptors = []
        desc_append = descriptors.append
        projections = {}
        projection_shapes = {}
        proj_reprs = {}
        by_name = {}
        role_counts: dict[str, int] = {}
        count = 0
        proj_params = 0
        dense_proj_params = 0
        max_param_bytes = max_mem * (1 << 20)
        policy = self.projection_policy
        proj_plan_cache: dict[tuple[int, int], tuple] = {}
        net_param_cls = NetworkParameter

        def parameter(name, shape, role, group, initialization="normal", scale=0.1):
            nonlocal count
            if name in by_name:
                raise ValidationError(f"Duplicate network parameter {name!r}.")
            min_dim = 0 if role == "quantum" else 1
            if type(shape) is tuple:
                n_dims = len(shape)
                if n_dims == 0:
                    norm_shape = ()
                    n_el = 1
                elif n_dims == 1:
                    d0 = shape[0]
                    if type(d0) is not int or d0 < min_dim:
                        d0 = integer(d0, "parameter dimension", min_dim)
                    norm_shape = (d0,)
                    n_el = d0
                elif n_dims == 2:
                    d0, d1 = shape
                    if type(d0) is not int or d0 < min_dim:
                        d0 = integer(d0, "parameter dimension", min_dim)
                    if type(d1) is not int or d1 < min_dim:
                        d1 = integer(d1, "parameter dimension", min_dim)
                    norm_shape = (d0, d1)
                    n_el = d0 * d1
                else:
                    norm_shape = tuple(
                        v
                        if type(v) is int and v >= min_dim
                        else integer(v, "parameter dimension", min_dim)
                        for v in shape
                    )
                    n_el = math.prod(norm_shape)
            else:
                norm_shape = tuple(
                    v
                    if type(v) is int and v >= min_dim
                    else integer(v, "parameter dimension", min_dim)
                    for v in shape
                )
                n_el = math.prod(norm_shape)
            if initialization not in _INITIALIZERS:
                raise ValidationError("Unknown network parameter initializer.")
            if type(scale) is float and math.isfinite(scale):
                norm_scale = scale
            else:
                norm_scale = real(scale)
            count += n_el
            if count > max_params or 8 * count > max_param_bytes:
                raise ResourceError("Hybrid model parameters exceed the requested budget.")
            role_counts[role] = role_counts.get(role, 0) + n_el
            param = net_param_cls(name, norm_shape, role, group, initialization, norm_scale)
            by_name[name] = param
            desc_append(param)

        def projection(name, a, b, group):
            nonlocal proj_params, dense_proj_params
            if name in projections:
                raise ValidationError(f"Duplicate network projection {name!r}.")
            if type(a) is not int or a < 1:
                a = integer(a, "in_features", 1)
            if type(b) is not int or b < 1:
                b = integer(b, "out_features", 1)
            key = (a, b)
            cached = proj_plan_cache.get(key)
            if cached is None:
                cached = _resolve_projection_plan(a, b, bond_dim, max_mem, policy)
                proj_plan_cache[key] = cached
            plan, core_scales = cached
            projections[name] = plan
            projection_shapes[name] = key
            dense_count = a * b
            dense_proj_params += dense_count
            if plan is None:
                proj_params += dense_count
                proj_reprs[name] = "dense"
                parameter(f"{name}_weight", key, "projection", group, scale=1.0 / math.sqrt(a))
            else:
                proj_params += plan.num_parameters
                proj_reprs[name] = "tensor-train"
                for i, (core_shape, core_scale) in enumerate(
                    zip(plan.core_shapes, core_scales, strict=True)
                ):
                    parameter(
                        f"{name}_core_{i}",
                        core_shape,
                        "projection",
                        group,
                        scale=core_scale,
                    )
            parameter(f"{name}_bias", (b,), "bias", group, "zeros")

        stem_width = in_f
        if self.input_lift == "graph-pairs":
            config = operators[0].config
            stem_width = 2 * stem_width + 2 + config["edge_features"] + int(config["geometric"])
        parameter(
            "stem_weight",
            (stem_width, h),
            "classical",
            "shared",
            scale=1.0 / math.sqrt(stem_width),
        )
        parameter("stem_bias", (h,), "bias", "shared", "zeros")

        pair_cache: dict[tuple[int, int], tuple] = {}
        h_exp = h * expansion
        stateful_list = []

        for i in range(depth):
            cell = cells[i]
            operator = operators[i]
            impl = operator.implementation
            group = f"block_{i}"
            if impl.stateful:
                stateful_list.append(group)
            terminal = impl.terminal
            owner = "shared" if terminal else group
            if merges[i] == "concat" and len(topology[i]) > 1:
                projection(f"{group}_merge", len(topology[i]) * h, h, owner)
            parameter(f"{group}_norm_q", (h,), "norm", owner, "ones")
            if not terminal:
                parameter(f"{group}_norm_ff", (h,), "norm", owner, "ones")
                parameter(f"{group}_gain_q", (), "gate", owner, "zeros")
                parameter(f"{group}_gain_ff", (), "gate", owner, "zeros")

            pair_key = (id(cell), id(operator))
            pair_info = pair_cache.get(pair_key)
            if pair_info is None:
                spec = cell.to_spec()
                impl.validate_compiled_cell(cell, operator.config)
                kernel_width = integer(
                    impl.input_width(h, operator.config), "kernel input width", 1
                )
                roles = tuple(impl.roles(operator.config))
                if (
                    not roles
                    or roles[0] != ""
                    or len(set(roles)) != len(roles)
                    or any(
                        not isinstance(role, str) or (role and not role.isidentifier())
                        for role in roles
                    )
                ):
                    raise ValidationError(
                        "Operator quantum roles start with '' and use unique identifiers."
                    )
                role_suffixes = tuple("" if not r else f"_{r}" for r in roles)
                pair_info = (
                    len(spec.input_parameters),
                    len(spec.weight_parameters),
                    len(spec.observables),
                    kernel_width,
                    role_suffixes,
                )
                pair_cache[pair_key] = pair_info

            n_inputs, n_weights, n_obs, kernel_width, role_suffixes = pair_info
            for suffix in role_suffixes:
                projection(f"{group}_encode{suffix}", kernel_width, n_inputs, owner)
                parameter(f"{group}_quantum{suffix}", (n_weights,), "quantum", owner, "quantum")
            if impl.uses_decode:
                projection(f"{group}_decode", n_obs, h, owner)

            def declare_extra(
                name,
                shape,
                role="classical",
                initialization="normal",
                scale=0.1,
                group=group,
                owner=owner,
            ):
                parameter(f"{group}_{name}", shape, role, owner, initialization, scale)

            impl.declare_with_resources(
                h,
                n_obs,
                operator.config,
                lambda name, a, b, group=group, owner=owner: projection(
                    f"{group}_{name}", a, b, owner
                ),
                declare_extra,
                max_memory_mb=max_mem,
            )
            if terminal:
                continue
            projection(f"{group}_ff_gate", h, h_exp, group)
            projection(f"{group}_ff_up", h, h_exp, group)
            projection(f"{group}_ff_down", h_exp, h, group)

        if not has_terminal:
            parameter(
                "readout_weight",
                (h * (2 if self.readout_pooling == "pair-invariant" else 1), out_f),
                "classical",
                "shared",
                scale=1.0 / math.sqrt(h),
            )
            parameter("readout_bias", (out_f,), "bias", "shared", "zeros")

        params_tuple = tuple(descriptors)
        expected_shapes = tuple((p.name, p.shape) for p in params_tuple)
        _obj_setattr(self, "parameters", params_tuple)
        _obj_setattr(self, "cells", cells)
        _obj_setattr(self, "projections", MappingProxyType(projections))
        _obj_setattr(self, "_projection_plans", projections)
        _obj_setattr(self, "projection_shapes", MappingProxyType(projection_shapes))
        _obj_setattr(self, "_by_name", MappingProxyType(by_name))
        _obj_setattr(self, "_has_terminal", has_terminal)
        _obj_setattr(
            self,
            "_probability_output",
            has_terminal and operators[-1].implementation.probability_output,
        )
        _obj_setattr(self, "_stateful_blocks", frozenset(stateful_list))
        _obj_setattr(self, "_expected_shapes", expected_shapes)
        _obj_setattr(self, "_role_counts", MappingProxyType(role_counts))
        _obj_setattr(self, "_total_parameters", count)
        _obj_setattr(self, "_proj_parameters", proj_params)
        _obj_setattr(self, "_dense_proj_parameters", dense_proj_params)
        _obj_setattr(self, "_proj_reprs", MappingProxyType(proj_reprs))
        _obj_setattr(self, "_fingerprint_cache", None)
        _obj_setattr(self, "_cell_init_plans", {})

    def active(self, depth):
        depth = self.depth if depth is None else integer(depth, "active_depth", 0)
        if depth > self.depth:
            raise ValidationError("Active depth exceeds the allocated architecture.")
        return depth

    @property
    def has_terminal(self):
        return self._has_terminal

    def execution_indices(self, depth=None):
        depth = self.active(depth)
        indices = (
            tuple(range(min(depth, self.depth - 1))) + (self.depth - 1,)
            if self._has_terminal
            else tuple(range(depth))
        )
        if self.block_inputs is not None:
            selected = {-1, *indices}
            if any(source not in selected for index in indices for source in self._topology[index]):
                raise ValidationError("Active depth omits a required topology dependency.")
        return indices

    @property
    def fingerprint(self):
        cached = self._fingerprint_cache
        if cached is not None:
            return cached
        digest = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()
        _obj_setattr(self, "_fingerprint_cache", digest)
        return digest

    def to_dict(self):
        if isinstance(self.quantum, QuantumCellSpec):
            cell_dict = self.quantum.to_dict()
            quantum_list = [dict(cell_dict) for _ in range(self.depth)]
        else:
            cell_dicts = {}
            quantum_list = []
            for c in self.quantum:
                cd = cell_dicts.get(c)
                if cd is None:
                    cd = c.to_dict()
                    cell_dicts[c] = cd
                quantum_list.append(dict(cd))
        value = {
            "format": "openqml.hybrid.v1",
            "input_features": self.input_features,
            "output_features": self.output_features,
            "hidden_features": self.hidden_features,
            "depth": self.depth,
            "expansion": self.expansion,
            "bond_dimension": self.bond_dimension,
            "projection_policy": self.projection_policy,
            "max_parameters": self.max_parameters,
            "max_memory_mb": None if self._automatic_memory else self.max_memory_mb,
            "rematerialize": self.rematerialize,
            "norm_epsilon": self.norm_epsilon,
            "quantum": quantum_list,
        }
        # Default networks preserve the 0.9 serialization/fingerprint and can
        # resume their existing optimizer trees without migration.
        if any(o.kind != "pointwise" or o.config for o in self.operator_specs):
            op_dicts = {}
            op_list = []
            for o in self.operator_specs:
                oid = id(o)
                od = op_dicts.get(oid)
                if od is None:
                    od = o.to_dict()
                    op_dicts[oid] = od
                op_list.append(dict(od))
            value["operators"] = op_list
        if self.readout_pooling != "none":
            value["readout_pooling"] = self.readout_pooling
        if self.input_lift != "none":
            value["input_lift"] = self.input_lift
        if self.native_execution != "auto":
            value["native_execution"] = self.native_execution
        if self.block_inputs is not None:
            value["block_inputs"] = [list(row) for row in self.block_inputs]
        if self.block_merges is not None:
            value["block_merges"] = list(self.block_merges)
        return value

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping):
            raise ValidationError("Hybrid architecture must be a mapping.")
        data = dict(value)
        if data.pop("format", None) != "openqml.hybrid.v1":
            raise ValidationError("Unsupported hybrid architecture format.")
        try:
            cell_cache = {}
            cells = []
            for c in data["quantum"]:
                c_dict = dict(c)
                try:
                    key = tuple(sorted(c_dict.items()))
                    spec = cell_cache.get(key)
                    if spec is None:
                        spec = QuantumCellSpec(
                            **({"encoding_version": 1, "pooling_version": 1} | c_dict)
                        )
                        cell_cache[key] = spec
                except TypeError:
                    spec = QuantumCellSpec(
                        **({"encoding_version": 1, "pooling_version": 1} | c_dict)
                    )
                cells.append(spec)
            data["quantum"] = tuple(cells)
            if "operators" in data:
                op_cache = {}
                ops = []
                for o in data["operators"]:
                    o_dict = dict(o)
                    try:
                        key = json.dumps(o_dict, sort_keys=True)
                        op_spec = op_cache.get(key)
                        if op_spec is None:
                            op_spec = OperatorSpec(**o_dict)
                            op_cache[key] = op_spec
                    except TypeError:
                        op_spec = OperatorSpec(**o_dict)
                    ops.append(op_spec)
                data["operators"] = tuple(ops)
            return cls(**data)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValidationError("Malformed hybrid architecture.") from exc

    def __reduce__(self):
        return type(self).from_dict, (self.to_dict(),)

    def _get_init_plan(self, cell):
        plans = self._cell_init_plans
        cid = id(cell)
        if cid not in plans:
            plans[cid] = _build_cell_init_plan(cell)
        return plans[cid]

    def initialize_one(self, name, normal, full, *, backend="numpy"):
        p = self._by_name[name]
        if p.initialization in {"zeros", "ones"}:
            return full(p.shape, int(p.initialization == "ones"))
        value = normal(p.shape) * p.scale
        if p.role == "quantum":
            cell = self.cells[int(p.name.split("_")[1])]
            if backend == "numpy" and isinstance(value, np.ndarray):
                init_plan = self._get_init_plan(cell)
                if init_plan is not None:
                    src, dst, v_idx, v_val, vectorized_ok = init_plan
                    if vectorized_ok:
                        if src is not None:
                            value[dst] = -value[src]
                        if v_idx is not None:
                            value[v_idx] = v_val
                        return value
            for a, b in getattr(cell, "initialization_pairs", ()):
                if backend == "jax":
                    value = value.at[b].set(-value[a])
                else:
                    value[b] = -value[a]
            for index, constant in getattr(cell, "initialization_values", ()):
                if backend == "jax":
                    value = value.at[index].set(constant)
                else:
                    value[index] = constant
        return value

    def initial_parameters(self, seed=None, *, dtype="float64"):
        if np.dtype(dtype) not in {np.dtype("float32"), np.dtype("float64")}:
            raise ValidationError("Hybrid parameters require float32 or float64.")
        if seed is not None:
            seed = integer(seed, "seed", 0)
        rng = np.random.default_rng(seed)

        def _normal(s):
            return rng.normal(size=s).astype(dtype)

        def _full(s, v):
            return np.full(s, v, dtype=dtype)

        init_one = self.initialize_one
        return {p.name: init_one(p.name, _normal, _full) for p in self.parameters}

    def validate_parameters(self, parameters):
        expected = self._expected_shapes
        if len(parameters) != len(expected):
            raise ValidationError(
                "Parameters must match the architecture's complete stable layout."
            )
        get = parameters.get
        for name, shape in expected:
            value = get(name)
            if value is None or tuple(value.shape) != shape:
                raise ValidationError(
                    "Parameters must match the architecture's complete stable layout."
                )

    def _linear(self, name, parameters, inputs, backend):
        plan = self._projection_plans[name]
        if plan is None:
            weight = parameters[f"{name}_weight"]
            ops = _TensorOps(backend, weight)
            if backend == "torch":
                inputs = inputs.to(weight.dtype)
            return ops.matmul(inputs, weight) + parameters[f"{name}_bias"]
        cores = tuple(parameters[f"{name}_core_{i}"] for i in range(len(plan.core_shapes)))
        shape = inputs.shape[:-1]
        flat = inputs.reshape((-1, plan.in_features))
        size = plan.batch_capacity
        if size == 0 or len(flat) <= size:
            value = plan.apply(cores, inputs, backend=backend)
        else:
            values = [
                plan.apply(cores, flat[i : i + size], backend=backend)
                for i in range(0, len(flat), size)
            ]
            ops = _TensorOps(backend, cores[0])
            value = (
                ops.xp.cat(values, dim=0)
                if backend == "torch"
                else ops.xp.concatenate(values, axis=0)
            ).reshape(shape + (plan.out_features,))
        bias = parameters[f"{name}_bias"]
        if backend == "torch":
            value = value.to(bias.dtype)
        elif backend == "jax":
            value = value.astype(bias.dtype)
        return value + bias

    def block(
        self, index, parameters, inputs, *, backend="numpy", quantum_evaluator=None, context=None
    ):
        ops = _TensorOps(backend, parameters[f"block_{index}_quantum"])
        group = f"block_{index}"
        ctx_map = {} if context is None else context

        def norm(value, name):
            if backend == "torch":
                work = value.to(ops.real_dtype)
                mean = work.square().mean(dim=-1, keepdim=True)
                normalized = work / ops.xp.sqrt(mean + self.norm_epsilon)
                return normalized.to(value.dtype) * parameters[name]
            work = (
                value.astype(ops.xp.float32)
                if str(value.dtype) in {"float16", "bfloat16"}
                else value
            )
            mean = ops.xp.mean(work**2, axis=-1, keepdims=True)
            normalized = work / ops.xp.sqrt(mean + self.norm_epsilon)
            return normalized.astype(value.dtype) * parameters[name]

        normalized = norm(inputs, f"{group}_norm_q")
        ctx = OperatorContext(
            self, index, parameters, normalized, ctx_map, backend, quantum_evaluator
        )
        implementation = self.operator_specs[index].implementation
        quantum = implementation.apply(ctx)
        next_state = None
        if implementation.stateful:
            quantum, next_state = quantum
        if implementation.terminal:
            if quantum.shape != inputs.shape[:-1] + (self.output_features,):
                raise ValidationError("Terminal operator returned an invalid shape.")
            return (quantum, next_state) if implementation.stateful else quantum
        if tuple(quantum.shape) != tuple(inputs.shape):
            raise ValidationError("A network operator must preserve its hidden feature shape.")
        value = inputs + ops.xp.tanh(parameters[f"{group}_gain_q"]) * quantum
        value = self._masked(value, ctx_map, backend)
        normalized = norm(value, f"{group}_norm_ff")
        gate = self._linear(f"{group}_ff_gate", parameters, normalized, backend)
        up = self._linear(f"{group}_ff_up", parameters, normalized, backend)
        silu = gate * (1 + ops.xp.tanh(gate * 0.5)) * 0.5
        output = self._masked(
            value
            + ops.xp.tanh(parameters[f"{group}_gain_ff"])
            * self._linear(f"{group}_ff_down", parameters, silu * up, backend),
            ctx_map,
            backend,
        )
        return (output, next_state) if implementation.stateful else output

    @staticmethod
    def _masked(value, context, backend):
        mask = context.get("node_mask", context.get("mask"))
        if mask is None:
            return value
        ops = _TensorOps(backend, value)
        mask = (
            ops.kernel.asarray(
                mask, xp=ops.xp, backend=backend, device=value.device, dtype=ops.xp.bool
            )
            if backend == "torch"
            else ops.xp.asarray(mask, dtype=bool)
        )
        return ops.xp.where(mask[..., None], value, 0)

    def input_metadata(self, inputs):
        meta = input_metadata(inputs, self.input_features)[2]
        if self.input_lift == "graph-pairs":
            if "edges" not in meta:
                raise ValidationError("Pair graphs require edge_index and nodes[B,N,F].")
            meta = {**meta, "pair_nodes": meta["sites"], "sites": meta["sites"] ** 2}
        return meta

    def execution_batches(self, metadata, microbatch_samples, index):
        samples = metadata["samples"]
        operator = self.operator_specs[index]
        chunks = operator.implementation.row_chunks(
            dict(metadata, hidden_features=self.hidden_features), operator.config
        )
        roles = tuple(operator.implementation.roles(operator.config))
        return tuple(
            min(microbatch_samples, samples - start) * rows
            for start in range(0, samples, microbatch_samples)
            for _ in roles
            for rows in chunks
        )

    def evaluate(
        self,
        parameters,
        inputs,
        *,
        backend="numpy",
        active_depth=None,
        block_runner=None,
        state=None,
        return_state=False,
    ):
        self.validate_parameters(parameters)
        depth = self.active(active_depth)
        state = {} if state is None else state
        if not isinstance(state, Mapping) or (
            state and not self._stateful_blocks.issuperset(state)
        ):
            raise ValidationError("State must map stateful block names to density carries.")
        next_states = dict(state)
        inputs, context, metadata = input_metadata(inputs, self.input_features)
        inputs = self._masked(inputs, context, backend)
        ops = _TensorOps(backend, parameters["stem_weight"])
        if self.input_lift == "graph-pairs":
            from ._graph import lift_graph_pairs

            metadata = self.input_metadata(context)
            ctx = OperatorContext(self, 0, parameters, inputs, context, backend, None)
            inputs, context = lift_graph_pairs(ctx)
        stem = parameters["stem_weight"]
        if backend == "torch":
            inputs = inputs.to(stem.dtype)
        value = ops.matmul(inputs, stem) + parameters["stem_bias"]
        value = self._masked(value, context, backend)
        indices = self.execution_indices(depth)
        explicit = self.block_inputs is not None
        if explicit:
            uses = dict.fromkeys((-1, *indices), 0)
            for index in indices:
                for source in self._topology[index]:
                    uses[source] += 1
            live = {-1: value}
        for index in indices:
            if explicit:
                sources = self._topology[index]
                rows = tuple(live[j] for j in sources)
                if len(rows) == 1:
                    value = rows[0]
                elif self._merges[index] == "concat":
                    ops = _TensorOps(backend, rows[0])
                    joined = (
                        ops.xp.cat(rows, dim=-1)
                        if backend == "torch"
                        else ops.xp.concatenate(rows, axis=-1)
                    )
                    value = self._linear(f"block_{index}_merge", parameters, joined, backend)
                else:
                    value = rows[0]
                    for row in rows[1:]:
                        value = value + row
                    if self._merges[index] == "mean":
                        value = value / len(rows)
                for source in sources:
                    uses[source] -= 1
                    if uses[source] == 0:
                        del live[source]
            op_spec = self.operator_specs[index]
            op_spec.implementation.validate_metadata(metadata, op_spec.config)
            local_context = {**context, "_state": state.get(f"block_{index}")}
            value = (
                self.block(index, parameters, value, backend=backend, context=local_context)
                if block_runner is None
                else block_runner(index, parameters, value, local_context)
            )
            if op_spec.implementation.stateful:
                value, next_states[f"block_{index}"] = value
            if explicit and uses[index]:
                live[index] = value
        pooled = self.readout_pooling != "none" and value.ndim > 2
        if pooled:
            ops = _TensorOps(backend, value)
            axes = tuple(range(1, value.ndim - 1))
            if self.readout_pooling == "pair-invariant":
                from ._graph import invariant_pair_readout

                value = invariant_pair_readout(value, context, backend)
            elif self.readout_pooling == "first":
                flat = value.reshape((value.shape[0], -1, value.shape[-1]))
                if context.get("node_mask", context.get("mask")) is not None:
                    active = self._masked(ops.xp.ones_like(value[..., :1]), context, backend)
                    active = active.reshape(flat.shape[:2])
                    first = ops.xp.argmax(active, axis=1)
                    rows = (
                        ops.xp.arange(flat.shape[0], device=ops.device)
                        if backend == "torch"
                        else ops.xp.arange(flat.shape[0])
                    )
                    has_active = active.any(dim=1) if backend == "torch" else active.any(axis=1)
                    fallback = (1 / flat.shape[-1]) if self._probability_output else 0.0
                    value = ops.xp.where(has_active[..., None], flat[rows, first], fallback)
                else:
                    value = flat[:, 0]
            else:
                summed = value.sum(dim=axes) if backend == "torch" else ops.xp.sum(value, axis=axes)
                if self.readout_pooling == "mean":
                    ones = ops.xp.ones_like(value[..., :1])
                    ones = self._masked(ones, context, backend)
                    denominator = (
                        ones.sum(dim=axes) if backend == "torch" else ops.xp.sum(ones, axis=axes)
                    )
                    active = denominator > 0
                    summed = summed / ops.xp.where(active, denominator, 1)
                    if self._probability_output:
                        summed = ops.xp.where(active, summed, 1 / value.shape[-1])
                value = summed
        if not self._has_terminal:
            readout = parameters["readout_weight"]
            if backend == "torch":
                value = value.to(readout.dtype)
            value = ops.matmul(value, readout) + parameters["readout_bias"]
            if not pooled:
                value = self._masked(value, context, backend)
        return (value, next_states) if return_state else value

    def resource_profile(
        self, *, batch_size=1, active_depth=None, dtype_bytes=4, optimizer_slots=2
    ):
        integer(batch_size, "batch_size", 1)
        integer(dtype_bytes, "dtype_bytes", 1)
        integer(optimizer_slots, "optimizer_slots", 0)
        depth = self.active(active_depth)
        indices = self.execution_indices(depth)
        total = self._total_parameters
        cell_dicts = {}
        op_dicts = {}
        role_lists = {}
        quantum_cells = []
        operators = []
        quantum_roles = []
        for i in indices:
            cell = self.cells[i]
            cid = id(cell)
            cd = cell_dicts.get(cid)
            if cd is None:
                cd = cell.to_dict()
                cell_dicts[cid] = cd
            quantum_cells.append(dict(cd))

            op = self.operator_specs[i]
            oid = id(op)
            od = op_dicts.get(oid)
            if od is None:
                od = op.to_dict()
                op_dicts[oid] = od
                role_lists[oid] = list(op.implementation.roles(op.config))
            operators.append(dict(od))
            quantum_roles.append(list(role_lists[oid]))

        return {
            "architecture": "gated_quantum_classical_residual_network",
            "depth": self.depth,
            "active_depth": depth,
            "parameters": total,
            "parameters_by_role": dict(self._role_counts),
            "parameter_gradient_optimizer_bytes": total * dtype_bytes * (2 + optimizer_slots),
            "memory_scope": "excludes_activations_communication_and_allocator_reserves",
            "projection_parameters": self._proj_parameters,
            "dense_projection_parameters": self._dense_proj_parameters,
            "projection_representations": dict(self._proj_reprs),
            "quantum_cells": quantum_cells,
            "operators": operators,
            "quantum_roles": quantum_roles,
            "batch_size": batch_size,
        }

    def build(self, framework="torch", **options):
        if framework == "torch":
            from .interfaces._torch_network import HybridNetwork
        elif framework == "jax":
            from .interfaces._jax_network import HybridNetwork
        elif framework == "flax":
            from .interfaces._flax_network import HybridNetwork
        else:
            raise ValidationError("Architecture framework must be torch, jax or flax.")
        return HybridNetwork(self, **options)

    @classmethod
    def convolutional(
        cls,
        input_features,
        output_features,
        *,
        spatial_dims=2,
        kernel_size=3,
        dilation=1,
        padding="same",
        quantum=None,
        **options,
    ):
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="qcnn") if quantum is None else quantum,
            operators=OperatorSpec.convolution(
                kernel_size, spatial_dims=spatial_dims, dilation=dilation, padding=padding
            ),
            readout_pooling=options.pop("readout_pooling", "mean"),
            **options,
        )

    @classmethod
    def transformer(
        cls,
        input_features,
        output_features,
        *,
        heads=1,
        key_features=8,
        attention="gaussian",
        causal=False,
        positional=True,
        quantum=None,
        **options,
    ):
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="qcnn" if attention == "state" else "hardware-efficient")
            if quantum is None
            else quantum,
            operators=OperatorSpec.state_attention(
                heads=heads, causal=causal, positional=positional
            )
            if attention == "state"
            else OperatorSpec.attention(
                heads=heads,
                key_features=key_features,
                mode=attention,
                causal=causal,
                positional=positional,
            ),
            **options,
        )

    @classmethod
    def graph_network(
        cls,
        input_features,
        output_features,
        *,
        edge_features=0,
        geometric=False,
        aggregation="mean",
        order=1,
        quantum=None,
        **options,
    ):
        if integer(order, "order", 1) not in (1, 2):
            raise ValidationError("Graph order must be 1 (sparse messages) or 2 (ordered pairs).")
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="hardware-efficient") if quantum is None else quantum,
            operators=OperatorSpec.pair_graph(edge_features=edge_features, geometric=geometric)
            if order == 2
            else OperatorSpec.graph(
                edge_features=edge_features, geometric=geometric, aggregation=aggregation
            ),
            readout_pooling=options.pop(
                "readout_pooling", "pair-invariant" if order == 2 else "mean"
            ),
            input_lift="graph-pairs" if order == 2 else "none",
            **options,
        )

    @classmethod
    def kan(cls, input_features, output_features, *, quantum=None, **options):
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="activation", num_qubits=1, depth=3)
            if quantum is None
            else quantum,
            operators=OperatorSpec.quantum_kan(),
            **options,
        )

    @classmethod
    def recurrent(
        cls,
        input_features,
        output_features,
        *,
        memory_qubits=1,
        environment_qubits=1,
        quantum_depth=1,
        quantum=None,
        gated=True,
        scan="sequential",
        max_work=1_000_000_000,
        **options,
    ):
        memory_qubits = integer(memory_qubits, "memory_qubits", 1)
        environment_qubits = integer(environment_qubits, "environment_qubits", 1)
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(
                kind="memory",
                num_qubits=memory_qubits + environment_qubits,
                memory_qubits=memory_qubits,
                depth=quantum_depth,
            )
            if quantum is None
            else quantum,
            operators=OperatorSpec.memory(gated=gated, scan=scan, max_work=max_work),
            **options,
        )

    @classmethod
    def generative(
        cls,
        input_features,
        visible_qubits=1,
        *,
        depth=3,
        quantum=None,
        operators=None,
        readout_qubits=None,
        readout_depth=2,
        depolarization=0.001,
        **options,
    ):
        depth = integer(depth, "depth", 0)
        k = integer(visible_qubits, "visible_qubits", 1)
        _constructor_admission(depth + 1, k, options)
        prefix = (
            QuantumCellSpec(kind="hardware-efficient", num_qubits=2) if quantum is None else quantum
        )
        cells = (prefix,) * depth if isinstance(prefix, QuantumCellSpec) else tuple(prefix)
        ops = OperatorSpec() if operators is None else operators
        ops = (ops,) * depth if isinstance(ops, OperatorSpec) else tuple(ops)
        head = QuantumCellSpec(
            kind="born",
            num_qubits=k if readout_qubits is None else readout_qubits,
            visible_qubits=k,
            depth=readout_depth,
        )
        return cls(
            input_features,
            1 << k,
            depth=depth + 1,
            quantum=cells + (head,),
            operators=ops + (OperatorSpec.born_readout(k, depolarization=depolarization),),
            **options,
        )

    @classmethod
    def language_model(
        cls,
        vocab_qubits=1,
        *,
        memory_qubits=1,
        environment_qubits=1,
        depth=2,
        quantum_depth=1,
        gated=True,
        depolarization=0.001,
        measurement="povm",
        povm_regularization=0.01,
        scan="sequential",
        max_work=1_000_000_000,
        **options,
    ):
        depth = integer(depth, "depth", 0)
        k = integer(vocab_qubits, "vocab_qubits", 1)
        _constructor_admission(depth + 1, k, options)
        m = integer(memory_qubits, "memory_qubits", 1)
        e = integer(environment_qubits, "environment_qubits", 1)
        cell = QuantumCellSpec(
            kind="memory", num_qubits=m + e, memory_qubits=m, depth=quantum_depth
        )
        head = QuantumCellSpec(
            kind="memory",
            num_qubits=m + e,
            memory_qubits=m,
            visible_qubits=k if measurement == "basis" else 0,
            depth=quantum_depth,
        )
        return cls(
            1 << k,
            1 << k,
            depth=depth + 1,
            quantum=(cell,) * depth + (head,),
            operators=(OperatorSpec.memory(gated=gated, scan=scan, max_work=max_work),) * depth
            + (
                OperatorSpec.born_readout(
                    k,
                    memory=True,
                    gated=gated,
                    depolarization=depolarization,
                    measurement=measurement,
                    memory_qubits=m,
                    povm_regularization=povm_regularization,
                    scan=scan,
                    max_work=max_work,
                ),
            ),
            **options,
        )

    def validate_streaming_born(self):
        head = self.operator_specs[-1].implementation
        if not (head.streaming_head and head.terminal and head.probability_output) or any(
            not op.implementation.streaming_prefix for op in self.operator_specs[:-1]
        ):
            raise ValidationError(
                "Streaming generation requires a compatible probabilistic head "
                "and stream-safe prefix operators."
            )

    @classmethod
    def deep(
        cls,
        input_features,
        output_features,
        *,
        num_qubits=4,
        depth=4,
        hidden_features=32,
        quantum_depth=2,
        reupload=True,
        initial_mixing=0.1,
        max_memory_mb=None,
        **options,
    ):
        return cls(
            input_features,
            output_features,
            hidden_features=hidden_features,
            depth=depth,
            quantum=QuantumCellSpec(
                kind="residual-channel",
                num_qubits=num_qubits,
                depth=quantum_depth,
                reupload=reupload,
                initial_mixing=initial_mixing,
            ),
            max_memory_mb=max_memory_mb,
            **options,
        )

    def schedule(self, **options):
        from .execution import schedule_network

        return schedule_network(self, **options)

    def gradient_metrics(self, gradients, *, backend="jax"):
        from ..compute._norms import global_norm

        ops = _TensorOps(backend, gradients["stem_weight"])
        values = {"quantum_grad_norm": [], "classical_grad_norm": []}
        for descriptor in self.parameters:
            key = "quantum_grad_norm" if descriptor.role == "quantum" else "classical_grad_norm"
            value = gradients[descriptor.name]
            values[key].append(value)
        return {key: global_norm(rows, ops.xp, backend) for key, rows in values.items()}

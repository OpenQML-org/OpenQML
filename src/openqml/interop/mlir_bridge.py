"""Pure-Python/NumPy hybrid SSA IR bridge and OpenQASM 3.0 / MLIR lowering."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..autodiff.adjoint import adjoint_vjp
from ..errors import ValidationError, conversion_error
from ..ir.core import CHANNEL_GATES, UNITARY_GATES, Circuit
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Expression
from ..sim.dense import (
    _apply_matrix,
    _expectation_from_state,
    _gate_matrix,
    _TensorOps,
)

_CLASSICAL_OPS = frozenset({"const", "matmul", "tanh", "add", "scale"})
_QUANTUM_OPS = frozenset(
    {"q_init", "q_gate", "q_global_phase", "q_expectation", "q_statevector", "q_vjp"}
)
_SUPPORTED_SSA_OPS = _CLASSICAL_OPS | _QUANTUM_OPS
_DYNAMIC_CONTROL_OPS = frozenset(
    {"if_else", "while_loop", "break_loop", "continue_loop", "classical_set", "index_error"}
)
_NON_UNITARY_QASM3_OPS = frozenset(CHANNEL_GATES) | frozenset({"measure", "reset"})
_QSTATE_TRANSFORM_OPS = frozenset({"q_gate", "q_global_phase"})
_MLIR_SKIP_ATTRS = frozenset({"matrix", "circuit", "param_exprs", "phase_expr"})
_COMMON_DTYPES = frozenset({"float64", "qstate", "complex128", "int64", "bool"})

# Standard q_gate attribute key layouts produced by lower_to_ssa.
_Q_GATE_ATTR_KEYS_5 = ("gate", "qubits", "num_qubits", "param_exprs", "params")
_Q_GATE_ATTR_KEYS_6 = ("gate", "qubits", "num_qubits", "param_exprs", "params", "matrix")

# Types that are immutable and safe to share across deep copies of SSANode.attrs.
_IMMUTABLE_ATTR_TYPES = (
    str,
    int,
    float,
    bool,
    bytes,
    type(None),
    Expression,
    PauliString,
    Hamiltonian,
    Circuit,
)

# Precompiled regex for OpenQASM 3.0 identifier validation.
_QASM3_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QASM3_RESERVED_IDENTS = frozenset(
    {
        "gate",
        "qubit",
        "bit",
        "angle",
        "input",
        "output",
        "for",
        "while",
        "if",
        "else",
        "switch",
        "case",
        "default",
        "return",
        "break",
        "continue",
        "const",
        "let",
        "def",
        "cal",
        "defcal",
        "extern",
        "include",
        "measure",
        "reset",
        "barrier",
        "delay",
        "box",
        "gphase",
        "ctrl",
        "negctrl",
        "inv",
        "pow",
        "int",
        "uint",
        "float",
        "bool",
        "complex",
        "array",
        "duration",
        "stretch",
        "creg",
        "qreg",
        "void",
        "true",
        "false",
        "in",
        "end",
        "pragma",
        "OPENQASM",
        "pi",
        "tau",
        "euler",
    }
)

# Cached NumPy tensor ops singleton for SSA evaluation.
_NUMPY_OPS = _TensorOps("numpy")

# Pre-allocated expression formatting dispatch table.
_QASM3_EXPR_OPS: dict[str, Any] = {
    "add": lambda a, b: f"({a} + {b})",
    "sub": lambda a, b: f"({a} - {b})",
    "mul": lambda a, b: f"({a} * {b})",
    "div": lambda a, b: f"({a} / {b})",
    "neg": lambda a: f"(-{a})",
    "sin": lambda a: f"sin({a})",
    "cos": lambda a: f"cos({a})",
    "tan": lambda a: f"tan({a})",
    "exp": lambda a: f"exp({a})",
    "log": lambda a: f"log({a})",
    "sqrt": lambda a: f"sqrt({a})",
}

_QASM3_DIRECT_GATES = frozenset(
    {
        "h",
        "x",
        "y",
        "z",
        "s",
        "sdg",
        "t",
        "tdg",
        "sx",
        "id",
        "rx",
        "ry",
        "rz",
        "p",
        "u",
        "cx",
        "cy",
        "cz",
        "ch",
        "cp",
        "crx",
        "cry",
        "crz",
        "swap",
        "ccx",
        "cswap",
        "barrier",
    }
)
_QASM3_GATE_NAME_MAP: dict[str, str] = {
    g: ("U" if g == "u" else g) for g in _QASM3_DIRECT_GATES
}

_OBJECT_NEW = object.__new__


def _expr_sorted_params(expr: Expression, cache: dict[int, tuple[str, ...]]) -> tuple[str, ...]:
    """Return sorted parameter names of an Expression with O(1) fast paths."""
    if expr.op is None:
        terms = expr.terms
        if not terms:
            return ()
        if len(terms) == 1:
            return (terms[0][0],)
    eid = id(expr)
    cached = cache.get(eid)
    if cached is not None:
        return cached
    if expr.op is None:
        res = tuple(sorted(k for k, _ in expr.terms))
    else:
        params = expr.parameters
        res = tuple(sorted(params)) if params else ()
    cache[eid] = res
    return res


def _copy_attr_value(val: Any, memo: dict[int, Any]) -> Any:
    """Fast deep-copy helper for SSANode.attrs values."""
    if isinstance(val, _IMMUTABLE_ATTR_TYPES):
        return val
    t = type(val)
    if t is tuple:
        for item in val:
            if not isinstance(item, _IMMUTABLE_ATTR_TYPES):
                return tuple(_copy_attr_value(x, memo) for x in val)
        return val
    if t is np.ndarray:
        return val.copy()
    return copy.deepcopy(val, memo)


@dataclass(slots=True)
class SSANode:
    """Single Static Assignment node for hybrid quantum-classical graphs."""

    op: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    dtype: str = "float64"

    def __post_init__(self) -> None:
        op = self.op
        if type(op) is not str or op not in _SUPPORTED_SSA_OPS:
            if not isinstance(op, str) or not op.strip():
                raise ValidationError(f"SSANode.op must be a non-empty string; got {op!r}.")
            if op not in _SUPPORTED_SSA_OPS:
                raise ValidationError(
                    f"Unsupported SSANode op {op!r}; expected one of {sorted(_SUPPORTED_SSA_OPS)}."
                )
        inps = self.inputs
        if type(inps) is tuple:
            n_in = len(inps)
            if n_in == 1:
                if type(inps[0]) is not str:
                    self.inputs = (str(inps[0]),)
            elif n_in == 2:
                if type(inps[0]) is not str or type(inps[1]) is not str:
                    self.inputs = (
                        inps[0] if type(inps[0]) is str else str(inps[0]),
                        inps[1] if type(inps[1]) is str else str(inps[1]),
                    )
            elif n_in > 2:
                for x in inps:
                    if type(x) is not str:
                        self.inputs = tuple(y if type(y) is str else str(y) for y in inps)
                        break
        elif isinstance(inps, (str, bytes)):
            raise ValidationError("SSANode.inputs must be a sequence of SSA value names.")
        else:
            self.inputs = tuple(x if type(x) is str else str(x) for x in inps)

        outs = self.outputs
        if type(outs) is tuple:
            n_out = len(outs)
            if n_out == 1:
                if type(outs[0]) is not str:
                    self.outputs = (str(outs[0]),)
            elif n_out == 0:
                raise ValidationError(f"SSANode {op!r} must produce at least one output.")
            else:
                for x in outs:
                    if type(x) is not str:
                        self.outputs = tuple(y if type(y) is str else str(y) for y in outs)
                        break
        elif isinstance(outs, (str, bytes)):
            raise ValidationError("SSANode.outputs must be a sequence of SSA value names.")
        else:
            self.outputs = tuple(x if type(x) is str else str(x) for x in outs)
            if not self.outputs:
                raise ValidationError(f"SSANode {op!r} must produce at least one output.")

        attrs = self.attrs
        if type(attrs) is dict:
            self.attrs = attrs.copy()
        elif attrs is None:
            self.attrs = {}
        elif isinstance(attrs, Mapping):
            self.attrs = dict(attrs)
        else:
            raise ValidationError("SSANode.attrs must be a mapping.")

        dtype = self.dtype
        if dtype not in _COMMON_DTYPES:
            if not isinstance(dtype, str) or not dtype.strip():
                raise ValidationError("SSANode.dtype must be a non-empty string.")

    def __deepcopy__(self, memo: dict[int, Any]) -> SSANode:
        node = _OBJECT_NEW(SSANode)
        memo[id(self)] = node
        node.op = self.op
        node.inputs = self.inputs
        node.outputs = self.outputs
        node.attrs = {k: _copy_attr_value(v, memo) for k, v in self.attrs.items()}
        node.dtype = self.dtype
        return node


def _make_ssa_node(
    op: str,
    inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    attrs: dict[str, Any],
    dtype: str,
) -> SSANode:
    """Fast internal SSANode constructor for already-validated fields."""
    node = _OBJECT_NEW(SSANode)
    node.op = op
    node.inputs = inputs
    node.outputs = outputs
    node.attrs = attrs
    node.dtype = dtype
    return node


class HybridSSAGraph:
    """Typed hybrid quantum-classical SSA computation graph."""

    def __init__(
        self,
        name: str = "hybrid_kernel",
        *,
        inputs: Sequence[str] = (),
        input_types: Mapping[str, str] | None = None,
        nodes: Sequence[SSANode] = (),
        outputs: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("HybridSSAGraph.name must be a non-empty string.")
        self.name = name
        inp_list: list[str] = [x if type(x) is str else str(x) for x in inputs]
        input_set = set(inp_list)
        if len(input_set) != len(inp_list):
            raise ValidationError(f"Duplicate SSA input names in HybridSSAGraph: {inp_list!r}.")
        self.inputs: list[str] = inp_list
        vtypes: dict[str, str] = {}
        if input_types is not None:
            for inp in inp_list:
                vtypes[inp] = str(input_types[inp]) if inp in input_types else "float64"
        else:
            for inp in inp_list:
                vtypes[inp] = "float64"
        self.value_types: dict[str, str] = vtypes
        self.outputs: tuple[str, ...] = tuple(x if type(x) is str else str(x) for x in outputs)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        defined = input_set.copy()
        self._defined: set[str] = defined
        self._input_set: set[str] = input_set
        producer: dict[str, int] = {}
        self._producer: dict[str, int] = producer
        node_list: list[SSANode] = []
        self.nodes: list[SSANode] = node_list
        if nodes:
            ssa_cls = SSANode
            add_def = defined.add
            append_node = node_list.append
            idx = 0
            for node in nodes:
                if type(node) is not ssa_cls and not isinstance(node, ssa_cls):
                    raise ValidationError(
                        f"node must be an SSANode instance; got {type(node).__name__}."
                    )
                inps = node.inputs
                n_in = len(inps)
                if n_in == 1:
                    if inps[0] not in defined:
                        raise ValidationError(
                            f"SSA use-before-def violation in op {node.op!r}: input "
                            f"{inps[0]!r} is undefined."
                        )
                elif n_in:
                    for inp in inps:
                        if inp not in defined:
                            raise ValidationError(
                                f"SSA use-before-def violation in op {node.op!r}: input "
                                f"{inp!r} is undefined."
                            )
                outs = node.outputs
                dtype = node.dtype
                if len(outs) == 1:
                    out0 = outs[0]
                    if out0 in defined:
                        raise ValidationError(
                            f"SSA single-assignment violation in op {node.op!r}: output "
                            f"{out0!r} already defined."
                        )
                    append_node(node)
                    add_def(out0)
                    vtypes[out0] = dtype
                    producer[out0] = idx
                else:
                    for out in outs:
                        if out in defined:
                            raise ValidationError(
                                f"SSA single-assignment violation in op {node.op!r}: output "
                                f"{out!r} already defined."
                            )
                    append_node(node)
                    for out in outs:
                        add_def(out)
                        vtypes[out] = dtype
                        producer[out] = idx
                idx += 1

    @classmethod
    def _from_trusted(
        cls,
        name: str,
        inputs: list[str],
        value_types: dict[str, str],
        nodes: list[SSANode],
        outputs: tuple[str, ...],
        metadata: dict[str, Any],
        defined: set[str],
        input_set: set[str],
        producer: dict[str, int],
    ) -> HybridSSAGraph:
        """Internal constructor for already-validated graph structures."""
        graph = _OBJECT_NEW(cls)
        graph.name = name
        graph.inputs = inputs
        graph.value_types = value_types
        graph.nodes = nodes
        graph.outputs = outputs
        graph.metadata = metadata
        graph._defined = defined
        graph._input_set = input_set
        graph._producer = producer
        return graph

    def __deepcopy__(self, memo: dict[int, Any]) -> HybridSSAGraph:
        graph = _OBJECT_NEW(HybridSSAGraph)
        memo[id(self)] = graph
        graph.name = self.name
        graph.inputs = self.inputs.copy()
        graph.value_types = self.value_types.copy()
        graph.nodes = [node.__deepcopy__(memo) for node in self.nodes]
        graph.outputs = self.outputs
        graph.metadata = {k: _copy_attr_value(v, memo) for k, v in self.metadata.items()}
        graph._defined = self._defined.copy()
        graph._input_set = self._input_set.copy()
        graph._producer = self._producer.copy()
        return graph

    def add_input(self, name: str, dtype: str = "float64") -> str:
        """Register a typed graph input SSA value."""
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("Input name must be a non-empty string.")
        if name in self._defined:
            raise ValidationError(f"Duplicate SSA input/value definition: {name!r}.")
        self.inputs.append(name)
        self.value_types[name] = dtype
        self._defined.add(name)
        self._input_set.add(name)
        return name

    def add_node(self, node: SSANode) -> SSANode:
        """Append an SSANode while enforcing SSA single-assignment and def-before-use."""
        if type(node) is not SSANode and not isinstance(node, SSANode):
            raise ValidationError(f"node must be an SSANode instance; got {type(node).__name__}.")
        defined = self._defined
        inps = node.inputs
        n_in = len(inps)
        if n_in == 1:
            if inps[0] not in defined:
                raise ValidationError(
                    f"SSA use-before-def violation in op {node.op!r}: input {inps[0]!r} is undefined."
                )
        elif n_in:
            for inp in inps:
                if inp not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: input {inp!r} is undefined."
                    )
        outs = node.outputs
        idx = len(self.nodes)
        dtype = node.dtype
        vtypes = self.value_types
        producer = self._producer
        if len(outs) == 1:
            out0 = outs[0]
            if out0 in defined:
                raise ValidationError(
                    f"SSA single-assignment violation in op {node.op!r}: output "
                    f"{out0!r} already defined."
                )
            self.nodes.append(node)
            defined.add(out0)
            vtypes[out0] = dtype
            producer[out0] = idx
        else:
            for out in outs:
                if out in defined:
                    raise ValidationError(
                        f"SSA single-assignment violation in op {node.op!r}: output "
                        f"{out!r} already defined."
                    )
            self.nodes.append(node)
            for out in outs:
                defined.add(out)
                vtypes[out] = dtype
                producer[out] = idx
        return node

    def set_outputs(self, outputs: Sequence[str]) -> None:
        """Set graph return values, validating that every output is defined."""
        if isinstance(outputs, (str, bytes)):
            raise ValidationError("outputs must be a sequence of SSA value names.")
        outs = tuple(x if type(x) is str else str(x) for x in outputs)
        defined = self._defined
        for out in outs:
            if out not in defined:
                raise ValidationError(f"Graph output {out!r} is not defined in this graph.")
        self.outputs = outs

    def validate(self) -> None:
        """Validate SSA invariants across inputs, nodes, and outputs in O(I + N + O)."""
        defined: set[str] = set(self.inputs)
        add_def = defined.add
        ssa_cls = SSANode
        for node in self.nodes:
            if type(node) is not ssa_cls and not isinstance(node, ssa_cls):
                raise ValidationError(f"Invalid node type {type(node).__name__}.")
            inps = node.inputs
            n_in = len(inps)
            if n_in == 1:
                if inps[0] not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: {inps[0]!r} is undefined."
                    )
            elif n_in:
                for inp in inps:
                    if inp not in defined:
                        raise ValidationError(
                            f"SSA use-before-def violation in op {node.op!r}: {inp!r} is undefined."
                        )
            outs = node.outputs
            if len(outs) == 1:
                out0 = outs[0]
                if out0 in defined:
                    raise ValidationError(
                        f"SSA duplicate definition for {out0!r} in op {node.op!r}."
                    )
                add_def(out0)
            else:
                for out in outs:
                    if out in defined:
                        raise ValidationError(
                            f"SSA duplicate definition for {out!r} in op {node.op!r}."
                        )
                    add_def(out)
        for out in self.outputs:
            if out not in defined:
                raise ValidationError(f"Graph output {out!r} is undefined.")

    def evaluate_all(self, bindings: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Execute all nodes in topological order and return the SSA value environment."""
        self.validate()
        if bindings is not None and not isinstance(bindings, Mapping):
            raise ValidationError(
                f"bindings must be a mapping or None; got {type(bindings).__name__}."
            )
        env: dict[str, Any] = {}
        bound = {} if bindings is None else bindings
        for inp in self.inputs:
            if inp not in bound:
                raise ValidationError(f"Missing input binding for {inp!r}.")
            val = bound[inp]
            if isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, bool):
                env[inp] = float(val)
            else:
                env[inp] = np.asarray(val)

        ops = _NUMPY_OPS
        expr_param_cache: dict[int, tuple[str, ...]] = {}
        for node in self.nodes:
            op = node.op
            out0 = node.outputs[0]
            if op == "const":
                env[out0] = np.asarray(node.attrs["value"], dtype=np.float64)
            elif op == "matmul":
                n_in = len(node.inputs)
                if n_in == 2:
                    env[out0] = np.matmul(env[node.inputs[0]], env[node.inputs[1]])
                elif n_in == 1 and "weight" in node.attrs:
                    env[out0] = np.matmul(
                        env[node.inputs[0]], np.asarray(node.attrs["weight"], dtype=np.float64)
                    )
                else:
                    raise ValidationError("matmul requires 2 inputs or 1 input with 'weight' attr.")
            elif op == "tanh":
                if len(node.inputs) != 1:
                    raise ValidationError("tanh requires exactly 1 input.")
                env[out0] = np.tanh(env[node.inputs[0]])
            elif op == "add":
                n_in = len(node.inputs)
                if n_in == 2:
                    env[out0] = np.add(env[node.inputs[0]], env[node.inputs[1]])
                elif n_in == 1 and "bias" in node.attrs:
                    env[out0] = np.add(
                        env[node.inputs[0]], np.asarray(node.attrs["bias"], dtype=np.float64)
                    )
                else:
                    raise ValidationError("add requires 2 inputs or 1 input with 'bias' attr.")
            elif op == "scale":
                n_in = len(node.inputs)
                if n_in == 2:
                    env[out0] = np.multiply(env[node.inputs[0]], env[node.inputs[1]])
                elif n_in == 1 and "factor" in node.attrs:
                    env[out0] = np.multiply(env[node.inputs[0]], float(node.attrs["factor"]))
                else:
                    raise ValidationError("scale requires 2 inputs or 1 input with 'factor' attr.")
            elif op == "q_init":
                num_qubits = int(node.attrs["num_qubits"])
                state = np.zeros((1 << num_qubits,), dtype=np.complex128)
                state[0] = 1.0
                env[out0] = state
            elif op == "q_gate":
                state = env[node.inputs[0]]
                attrs = node.attrs
                gate_name = attrs["gate"]
                if gate_name == "barrier":
                    env[out0] = state
                    continue
                raw_qubits = attrs["qubits"]
                qubits = raw_qubits if type(raw_qubits) is tuple else tuple(raw_qubits)
                num_qubits = int(attrs["num_qubits"])
                param_exprs = attrs.get("param_exprs", ())
                if param_exprs:
                    params: list[Any] = []
                    for expr in param_exprs:
                        if type(expr) is Expression or isinstance(expr, Expression):
                            if expr.op is None and not expr.terms:
                                params.append(float(expr.constant))
                            else:
                                ep = _expr_sorted_params(expr, expr_param_cache)
                                params.append(
                                    expr.evaluate({k: env[k] for k in ep})
                                    if ep
                                    else expr.evaluate({})
                                )
                        else:
                            params.append(float(expr))
                else:
                    params = []
                raw_mat = attrs.get("matrix")
                matrix = _gate_matrix(gate_name, params, ops, raw_mat)
                env[out0] = _apply_matrix(state, matrix, qubits, num_qubits, ops)
            elif op == "q_global_phase":
                state = env[node.inputs[0]]
                gp_expr = node.attrs["phase_expr"]
                if type(gp_expr) is Expression or isinstance(gp_expr, Expression):
                    if gp_expr.op is None and not gp_expr.terms:
                        phase: Any = float(gp_expr.constant)
                    else:
                        ep = _expr_sorted_params(gp_expr, expr_param_cache)
                        phase = (
                            gp_expr.evaluate({k: env[k] for k in ep})
                            if ep
                            else gp_expr.evaluate({})
                        )
                else:
                    phase = float(gp_expr)
                env[out0] = state * np.exp(1.0j * np.asarray(phase))
            elif op == "q_statevector":
                if len(node.inputs) == 1 and node.inputs[0] in env:
                    env[out0] = np.asarray(env[node.inputs[0]], dtype=np.complex128)
                else:
                    raise ValidationError("q_statevector requires a valid qstate input.")
            elif op == "q_expectation":
                state = env[node.inputs[0]]
                obs = node.attrs["observable"]
                num_qubits = int(node.attrs["num_qubits"])
                val = _expectation_from_state(state, obs, num_qubits, ops)
                arr = np.asarray(np.real(val), dtype=np.float64)
                env[out0] = float(arr) if arr.ndim == 0 else arr
            elif op == "q_vjp":
                circuit = node.attrs["circuit"]
                observables = node.attrs["observables"]
                cotangents = (
                    env[node.inputs[0]]
                    if node.inputs
                    else np.asarray(node.attrs["cotangents"], dtype=np.float64)
                )
                param_bindings = {p: env[p] for p in circuit.parameters if p in env}
                env[out0] = adjoint_vjp(circuit, observables, param_bindings, cotangents)
            else:
                raise ValidationError(f"Unsupported SSA op {op!r} during evaluation.")
        return env

    def evaluate(self, bindings: Mapping[str, Any] | None = None) -> Any:
        """Evaluate the graph and return its output value (or tuple of outputs)."""
        if not self.outputs:
            raise ValidationError("HybridSSAGraph has no outputs to evaluate.")
        env = self.evaluate_all(bindings)
        if len(self.outputs) == 1:
            return env[self.outputs[0]]
        return tuple(env[out] for out in self.outputs)

    def to_mlir_text(self) -> str:
        """Format the hybrid SSA graph as readable MLIR-dialect SSA text."""
        get_type = self.value_types.get
        defined: set[str] = set(self.inputs)
        add_def = defined.add
        ssa_cls = SSANode
        skip_attrs = _MLIR_SKIP_ATTRS
        q_keys_5 = _Q_GATE_ATTR_KEYS_5
        q_keys_6 = _Q_GATE_ATTR_KEYS_6

        sig_args = ", ".join(f"%{inp}: {get_type(inp, 'float64')}" for inp in self.inputs)
        ret_types = ", ".join(get_type(out, "float64") for out in self.outputs)
        lines: list[str] = [
            f"module @{self.name} {{",
            f"  func.func @{self.name}({sig_args}) -> ({ret_types}) {{",
        ]
        append_line = lines.append

        for node in self.nodes:
            if type(node) is not ssa_cls and not isinstance(node, ssa_cls):
                raise ValidationError(f"Invalid node type {type(node).__name__}.")
            inps = node.inputs
            n_in = len(inps)
            if n_in == 1:
                i0 = inps[0]
                if i0 not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: {i0!r} is undefined."
                    )
                in_str = f"%{i0}"
                in_types = get_type(i0, "float64")
            elif n_in == 2:
                i0, i1 = inps[0], inps[1]
                if i0 not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: {i0!r} is undefined."
                    )
                if i1 not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: {i1!r} is undefined."
                    )
                in_str = f"%{i0}, %{i1}"
                in_types = f"{get_type(i0, 'float64')}, {get_type(i1, 'float64')}"
            elif n_in == 0:
                in_str = ""
                in_types = ""
            else:
                for inp in inps:
                    if inp not in defined:
                        raise ValidationError(
                            f"SSA use-before-def violation in op {node.op!r}: {inp!r} is undefined."
                        )
                in_str = ", ".join(f"%{x}" for x in inps)
                in_types = ", ".join(get_type(x, "float64") for x in inps)

            outs = node.outputs
            dtype = node.dtype
            if len(outs) == 1:
                out0 = outs[0]
                if out0 in defined:
                    raise ValidationError(
                        f"SSA duplicate definition for {out0!r} in op {node.op!r}."
                    )
                add_def(out0)
                out_str = f"%{out0}"
                out_types = dtype
            else:
                for out in outs:
                    if out in defined:
                        raise ValidationError(
                            f"SSA duplicate definition for {out!r} in op {node.op!r}."
                        )
                    add_def(out)
                out_str = ", ".join(f"%{x}" for x in outs)
                out_types = ", ".join(dtype for _ in outs)

            op = node.op
            attrs = node.attrs
            if op == "q_gate" and (
                (len(attrs) == 5 and tuple(attrs) == q_keys_5)
                or (len(attrs) == 6 and tuple(attrs) == q_keys_6)
            ):
                q = attrs["qubits"]
                if type(q) is tuple:
                    nq_len = len(q)
                    if nq_len == 1 and type(q[0]) is int:
                        q_repr = f"({q[0]},)"
                    elif nq_len == 2 and type(q[0]) is int and type(q[1]) is int:
                        q_repr = f"({q[0]}, {q[1]})"
                    else:
                        q_repr = repr(q)
                else:
                    q_repr = repr(q)
                p = attrs["params"]
                if type(p) is tuple:
                    np_len = len(p)
                    if np_len == 0:
                        p_repr = "()"
                    elif np_len == 1:
                        p_repr = f"({p[0]!r},)"
                    else:
                        p_repr = repr(p)
                else:
                    p_repr = repr(p)
                append_line(
                    f'    {out_str} = "openqml.q_gate"({in_str}) '
                    f"{{gate = {attrs['gate']!r}, qubits = {q_repr}, "
                    f"num_qubits = {attrs['num_qubits']!r}, params = {p_repr}}} : "
                    f"({in_types}) -> ({out_types})"
                )
            else:
                attr_parts = [f"{k} = {v!r}" for k, v in attrs.items() if k not in skip_attrs]
                attr_str = f" {{{', '.join(attr_parts)}}}" if attr_parts else ""
                append_line(
                    f'    {out_str} = "openqml.{op}"({in_str}){attr_str} : ('
                    f"{in_types}) -> ({out_types})"
                )

        for out in self.outputs:
            if out not in defined:
                raise ValidationError(f"Graph output {out!r} is undefined.")

        ret_vals = ", ".join(f"%{out}" for out in self.outputs)
        append_line(f"    func.return {ret_vals} : {ret_types}")
        append_line("  }")
        append_line("}")
        return "\n".join(lines) + "\n"


def _validate_circuit_for_ssa(circuit: Circuit) -> None:
    if not isinstance(circuit, Circuit):
        raise ValidationError(
            f"circuit must be an openqml.ir.Circuit; got {type(circuit).__name__}."
        )
    for op in circuit.operations:
        name = op.name
        if name in _DYNAMIC_CONTROL_OPS or op.condition is not None or op.blocks:
            raise ValidationError(
                f"Dynamic control flow operation {name!r} cannot be lowered to static SSA."
            )
        if op.kraus is not None:
            raise ValidationError(
                f"Non-unitary Kraus operation {name!r} cannot be lowered to static SSA."
            )
        if name in _NON_UNITARY_QASM3_OPS:
            raise ValidationError(
                "lower_to_ssa only supports unitary circuits (measurements, resets, "
                "and channels are not supported)."
            )
        if name not in UNITARY_GATES and name != "barrier":
            raise conversion_error(
                "UNKNOWN_GATE",
                f"Unknown or unsupported gate {name!r} cannot be lowered to SSA.",
            )


def _fresh_ssa_name(base: str, defined: set[str]) -> str:
    if base not in defined:
        return base
    suffix = 0
    while f"_{base}_{suffix}" in defined:
        suffix += 1
    return f"_{base}_{suffix}"


def lower_to_ssa(
    circuit: Circuit,
    *,
    observables: PauliString
    | Hamiltonian
    | str
    | Sequence[PauliString | Hamiltonian | str]
    | None = None,
    name: str = "hybrid_kernel",
) -> HybridSSAGraph:
    """Lower an openqml.ir.Circuit into a typed HybridSSAGraph with explicit SSA nodes."""
    if not isinstance(circuit, Circuit):
        raise ValidationError(
            f"circuit must be an openqml.ir.Circuit; got {type(circuit).__name__}."
        )
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("HybridSSAGraph.name must be a non-empty string.")

    n_qubits = circuit.num_qubits
    dyn_ops = _DYNAMIC_CONTROL_OPS
    non_unitary = _NON_UNITARY_QASM3_OPS
    unitary_gates = UNITARY_GATES

    # Single pass: validate operations, discover parameters, and build SSA nodes.
    expr_param_cache: dict[int, tuple[str, ...]] = {}
    expr_str_cache: dict[int, str] = {}
    all_params: set[str] = set()

    gp = circuit.global_phase
    gp_params = _expr_sorted_params(gp, expr_param_cache)
    if gp_params:
        all_params.update(gp_params)

    nodes: list[SSANode] = []
    append_node = nodes.append
    value_types: dict[str, str] = {"q0": "qstate"}
    defined: set[str] = {"q0"}
    add_def = defined.add
    producer: dict[str, int] = {"q0": 0}

    append_node(_make_ssa_node("q_init", (), ("q0",), {"num_qubits": n_qubits}, "qstate"))
    current_q = "q0"
    q_counter = 0

    for op in circuit.operations:
        gname = op.name
        if gname in dyn_ops or op.condition is not None or op.blocks:
            raise ValidationError(
                f"Dynamic control flow operation {gname!r} cannot be lowered to static SSA."
            )
        if op.kraus is not None:
            raise ValidationError(
                f"Non-unitary Kraus operation {gname!r} cannot be lowered to static SSA."
            )
        if gname in non_unitary:
            raise ValidationError(
                "lower_to_ssa only supports unitary circuits (measurements, resets, "
                "and channels are not supported)."
            )
        if gname not in unitary_gates and gname != "barrier":
            raise conversion_error(
                "UNKNOWN_GATE",
                f"Unknown or unsupported gate {gname!r} cannot be lowered to SSA.",
            )

        q_counter += 1
        next_q = f"q{q_counter}"
        op_params = op.params
        if op_params:
            if len(op_params) == 1:
                p0 = op_params[0]
                if p0.op is None and not p0.terms:
                    node_inputs: tuple[str, ...] = (current_q,)
                    params_tuple: tuple[Any, ...] = (float(p0.constant),)
                else:
                    p0_names = _expr_sorted_params(p0, expr_param_cache)
                    if p0_names:
                        all_params.update(p0_names)
                        node_inputs = (current_q, *p0_names)
                        pid = id(p0)
                        p0_str = expr_str_cache.get(pid)
                        if p0_str is None:
                            p0_str = str(p0)
                            expr_str_cache[pid] = p0_str
                        params_tuple = (p0_str,)
                    else:
                        node_inputs = (current_q,)
                        params_tuple = (float(p0.evaluate({})),)
            else:
                p_set: set[str] | None = None
                param_vals: list[float | str] = []
                for p in op_params:
                    if p.op is None and not p.terms:
                        param_vals.append(float(p.constant))
                    else:
                        p_names = _expr_sorted_params(p, expr_param_cache)
                        if p_names:
                            if p_set is None:
                                p_set = set(p_names)
                            else:
                                p_set.update(p_names)
                            all_params.update(p_names)
                            pid = id(p)
                            p_str = expr_str_cache.get(pid)
                            if p_str is None:
                                p_str = str(p)
                                expr_str_cache[pid] = p_str
                            param_vals.append(p_str)
                        else:
                            param_vals.append(float(p.evaluate({})))
                node_inputs = (current_q, *sorted(p_set)) if p_set else (current_q,)
                params_tuple = tuple(param_vals)
        else:
            node_inputs = (current_q,)
            params_tuple = ()

        attrs: dict[str, Any] = {
            "gate": gname,
            "qubits": op.qubits,
            "num_qubits": n_qubits,
            "param_exprs": op_params,
            "params": params_tuple,
        }
        if op.matrix is not None:
            attrs["matrix"] = op.matrix

        append_node(_make_ssa_node("q_gate", node_inputs, (next_q,), attrs, "qstate"))
        add_def(next_q)
        value_types[next_q] = "qstate"
        producer[next_q] = q_counter
        current_q = next_q

    if gp_params or abs(float(gp.constant if (gp.op is None and not gp.terms) else gp.evaluate({}))) > 0.0:
        q_counter += 1
        next_q = f"q{q_counter}"
        append_node(
            _make_ssa_node(
                "q_global_phase",
                (current_q, *gp_params),
                (next_q,),
                {"phase_expr": gp, "num_qubits": n_qubits},
                "qstate",
            )
        )
        add_def(next_q)
        value_types[next_q] = "qstate"
        producer[next_q] = q_counter
        current_q = next_q

    c_params = tuple(sorted(all_params)) if all_params else ()
    input_list = list(c_params)
    input_set = set(c_params)

    # Resolve rare collisions where a circuit parameter is named q0, q1, ..., etc.
    if input_set and not input_set.isdisjoint(defined):
        defined = input_set.copy()
        value_types = {p: "float64" for p in c_params}
        producer = {}
        rename_map: dict[str, str] = {}
        for idx, node in enumerate(nodes):
            old_out = node.outputs[0]
            new_out = _fresh_ssa_name(old_out, defined)
            if new_out != old_out:
                rename_map[old_out] = new_out
                node.outputs = (new_out,)
            if node.inputs:
                i0 = node.inputs[0]
                mapped = rename_map.get(i0)
                if mapped is not None:
                    node.inputs = (mapped, *node.inputs[1:])
            defined.add(new_out)
            value_types[new_out] = node.dtype
            producer[new_out] = idx
        current_q = rename_map.get(current_q, current_q)
    elif c_params:
        for p in c_params:
            defined.add(p)
            value_types[p] = "float64"

    if observables is None:
        sv_name = _fresh_ssa_name("sv", defined)
        idx = len(nodes)
        append_node(
            _make_ssa_node(
                "q_statevector",
                (current_q,),
                (sv_name,),
                {"num_qubits": n_qubits},
                "complex128",
            )
        )
        defined.add(sv_name)
        value_types[sv_name] = "complex128"
        producer[sv_name] = idx
        outputs: tuple[str, ...] = (sv_name,)
    else:
        from ..ir.observables import SparseHamiltonian, SparsePauliString

        if isinstance(
            observables, (str, PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            obs_list = [observables]
        elif isinstance(observables, Sequence):
            obs_list = list(observables)
        else:
            raise ValidationError(
                f"observables must be a PauliString, Hamiltonian, SparsePauliString, "
                f"SparseHamiltonian, str, or sequence; got "
                f"{type(observables).__name__}."
            )
        if not obs_list:
            raise ValidationError("observables sequence cannot be empty.")
        out_names: list[str] = []
        for idx, raw_obs in enumerate(obs_list):
            if isinstance(raw_obs, str):
                obs: PauliString | Hamiltonian = PauliString(raw_obs)
            elif isinstance(raw_obs, SparsePauliString):
                chars = ["I"] * raw_obs.num_qubits
                for wire, pauli in raw_obs.sites:
                    chars[wire] = pauli
                obs = PauliString("".join(chars), coefficient=raw_obs.coefficient)
            elif isinstance(raw_obs, SparseHamiltonian):
                dense_terms = []
                for st in raw_obs.terms:
                    chars = ["I"] * st.num_qubits
                    for wire, pauli in st.sites:
                        chars[wire] = pauli
                    dense_terms.append(PauliString("".join(chars), coefficient=st.coefficient))
                obs = Hamiltonian(tuple(dense_terms))
            else:
                obs = raw_obs
            if not isinstance(obs, (PauliString, Hamiltonian)):
                raise ValidationError(
                    f"Invalid observable type {type(raw_obs).__name__} at index {idx}."
                )
            obs_width = (
                len(obs.paulis)
                if isinstance(obs, PauliString)
                else (len(obs.terms[0].paulis) if obs.terms else n_qubits)
            )
            if obs_width != n_qubits:
                raise ValidationError(
                    f"Observable qubit width {obs_width} does not match "
                    f"circuit.num_qubits={n_qubits}."
                )
            out_name = _fresh_ssa_name(f"exp_{idx}", defined)
            node_idx = len(nodes)
            append_node(
                _make_ssa_node(
                    "q_expectation",
                    (current_q,),
                    (out_name,),
                    {"observable": obs, "num_qubits": n_qubits},
                    "float64",
                )
            )
            defined.add(out_name)
            value_types[out_name] = "float64"
            producer[out_name] = node_idx
            out_names.append(out_name)
        outputs = tuple(out_names)

    return HybridSSAGraph._from_trusted(
        name=name,
        inputs=input_list,
        value_types=value_types,
        nodes=nodes,
        outputs=outputs,
        metadata={"num_qubits": n_qubits, "parameters": c_params},
        defined=defined,
        input_set=input_set,
        producer=producer,
    )


def ssa_dead_code_eliminate(graph: HybridSSAGraph) -> HybridSSAGraph:
    """Eliminate dead SSA nodes not reachable from graph.outputs in O(N + E)."""
    if not isinstance(graph, HybridSSAGraph):
        raise ValidationError(f"graph must be a HybridSSAGraph; got {type(graph).__name__}.")

    # Single-pass SSA validation + producer index construction.
    nodes = graph.nodes
    n_nodes = len(nodes)
    defined: set[str] = set(graph.inputs)
    add_def = defined.add
    producer: dict[str, int] = {}
    ssa_cls = SSANode

    for idx, node in enumerate(nodes):
        if type(node) is not ssa_cls and not isinstance(node, ssa_cls):
            raise ValidationError(f"Invalid node type {type(node).__name__}.")
        inps = node.inputs
        n_in = len(inps)
        if n_in == 1:
            if inps[0] not in defined:
                raise ValidationError(
                    f"SSA use-before-def violation in op {node.op!r}: {inps[0]!r} is undefined."
                )
        elif n_in:
            for inp in inps:
                if inp not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: {inp!r} is undefined."
                    )
        outs = node.outputs
        if len(outs) == 1:
            out0 = outs[0]
            if out0 in defined:
                raise ValidationError(
                    f"SSA duplicate definition for {out0!r} in op {node.op!r}."
                )
            add_def(out0)
            producer[out0] = idx
        else:
            for out in outs:
                if out in defined:
                    raise ValidationError(
                        f"SSA duplicate definition for {out!r} in op {node.op!r}."
                    )
                add_def(out)
                producer[out] = idx

    for out in graph.outputs:
        if out not in defined:
            raise ValidationError(f"Graph output {out!r} is undefined.")

    # Backward reachability using a flat bytearray and integer node stack.
    live = bytearray(n_nodes)
    node_stack: list[int] = []
    push_node = node_stack.append
    pop_node = node_stack.pop
    get_prod = producer.get
    live_count = 0

    for out in graph.outputs:
        pidx = get_prod(out)
        if pidx is not None and not live[pidx]:
            live[pidx] = 1
            live_count += 1
            push_node(pidx)

    expr_param_cache: dict[int, tuple[str, ...]] = {}
    while node_stack:
        node = nodes[pop_node()]
        inps = node.inputs
        if len(inps) == 1:
            pidx = get_prod(inps[0])
            if pidx is not None and not live[pidx]:
                live[pidx] = 1
                live_count += 1
                push_node(pidx)
        elif inps:
            for inp in inps:
                pidx = get_prod(inp)
                if pidx is not None and not live[pidx]:
                    live[pidx] = 1
                    live_count += 1
                    push_node(pidx)

        attrs = node.attrs
        param_exprs = attrs.get("param_exprs")
        if param_exprs:
            for expr in param_exprs:
                if type(expr) is Expression or isinstance(expr, Expression):
                    if expr.op is not None or expr.terms:
                        for pname in _expr_sorted_params(expr, expr_param_cache):
                            pidx = get_prod(pname)
                            if pidx is not None and not live[pidx]:
                                live[pidx] = 1
                                live_count += 1
                                push_node(pidx)
        phase_expr = attrs.get("phase_expr")
        if phase_expr is not None and (
            type(phase_expr) is Expression or isinstance(phase_expr, Expression)
        ):
            if phase_expr.op is not None or phase_expr.terms:
                for pname in _expr_sorted_params(phase_expr, expr_param_cache):
                    pidx = get_prod(pname)
                    if pidx is not None and not live[pidx]:
                        live[pidx] = 1
                        live_count += 1
                        push_node(pidx)
        if node.op == "q_vjp" and "circuit" in attrs:
            for pname in attrs["circuit"].parameters:
                pidx = get_prod(pname)
                if pidx is not None and not live[pidx]:
                    live[pidx] = 1
                    live_count += 1
                    push_node(pidx)

    inp_list = list(graph.inputs)
    input_set = set(inp_list)
    old_vtypes = graph.value_types

    if live_count == n_nodes:
        new_vtypes = {inp: old_vtypes.get(inp, "float64") for inp in inp_list}
        for node in nodes:
            dtype = node.dtype
            for out in node.outputs:
                new_vtypes[out] = dtype
        return HybridSSAGraph._from_trusted(
            name=graph.name,
            inputs=inp_list,
            value_types=new_vtypes,
            nodes=list(nodes),
            outputs=graph.outputs,
            metadata=dict(graph.metadata),
            defined=defined,
            input_set=input_set,
            producer=producer,
        )

    live_nodes: list[SSANode] = []
    append_live = live_nodes.append
    new_vtypes = {inp: old_vtypes.get(inp, "float64") for inp in inp_list}
    new_defined = input_set.copy()
    add_new_def = new_defined.add
    new_producer: dict[str, int] = {}
    new_idx = 0
    for idx, node in enumerate(nodes):
        if live[idx]:
            append_live(node)
            dtype = node.dtype
            outs = node.outputs
            if len(outs) == 1:
                out0 = outs[0]
                add_new_def(out0)
                new_vtypes[out0] = dtype
                new_producer[out0] = new_idx
            else:
                for out in outs:
                    add_new_def(out)
                    new_vtypes[out] = dtype
                    new_producer[out] = new_idx
            new_idx += 1

    return HybridSSAGraph._from_trusted(
        name=graph.name,
        inputs=inp_list,
        value_types=new_vtypes,
        nodes=live_nodes,
        outputs=graph.outputs,
        metadata=dict(graph.metadata),
        defined=new_defined,
        input_set=input_set,
        producer=new_producer,
    )


def _format_qasm3_expr(expr: Expression, _cache: dict[int, str] | None = None) -> str:
    if expr.op is None:
        terms = expr.terms
        if not terms:
            return f"{float(expr.constant):.17g}"
        if len(terms) == 1 and not expr.constant:
            name, coeff = terms[0]
            if coeff == 1.0:
                return name
            if coeff == -1.0:
                return f"(-{name})"
            return f"({float(coeff):.17g} * {name})"
        if _cache is not None:
            eid = id(expr)
            cached = _cache.get(eid)
            if cached is not None:
                return cached
        parts: list[str] = []
        for name, coeff in terms:
            if coeff == 1.0:
                parts.append(name)
            elif coeff == -1.0:
                parts.append(f"(-{name})")
            else:
                parts.append(f"({float(coeff):.17g} * {name})")
        if expr.constant:
            parts.append(f"({float(expr.constant):.17g})")
        res = "(" + " + ".join(parts) + ")" if len(parts) > 1 else parts[0]
        if _cache is not None:
            _cache[eid] = res
        return res

    if _cache is not None:
        eid = id(expr)
        cached = _cache.get(eid)
        if cached is not None:
            return cached
    if not expr.parameters:
        res = f"{float(expr.evaluate({})):.17g}"
        if _cache is not None:
            _cache[eid] = res
        return res
    fn = _QASM3_EXPR_OPS.get(expr.op)
    if fn is not None:
        res = fn(*(_format_qasm3_expr(a, _cache) for a in expr.args))
        if _cache is not None:
            _cache[eid] = res
        return res
    raise conversion_error(
        "UNSUPPORTED_EXPRESSION",
        f"Expression operator {expr.op!r} cannot be exported to OpenQASM 3.0.",
    )


def ssa_to_openqasm3(graph: HybridSSAGraph) -> str:
    """Export quantum circuit nodes in a HybridSSAGraph losslessly to OpenQASM 3.0."""
    if not isinstance(graph, HybridSSAGraph):
        raise ValidationError(f"graph must be a HybridSSAGraph; got {type(graph).__name__}.")

    # Single pass over graph.nodes: validate SSA invariants, verify qstate chain,
    # count gates, resolve num_qubits, collect quantum ops, and gather used parameters.
    graph_input_set = set(graph.inputs)
    defined: set[str] = graph_input_set.copy()
    add_def = defined.add
    ssa_cls = SSANode

    defined_qstates: set[str] = set()
    add_qstate = defined_qstates.add
    used_params: list[str] = []
    seen_params: set[str] = set()
    q_ops: list[SSANode] = []
    append_qop = q_ops.append
    has_init = False
    first_init_nq = 0
    gate_count = 0
    first_conv_err: Exception | None = None
    expr_param_cache: dict[int, tuple[str, ...]] = {}

    for n in graph.nodes:
        if type(n) is not ssa_cls and not isinstance(n, ssa_cls):
            raise ValidationError(f"Invalid node type {type(n).__name__}.")
        inps = n.inputs
        n_in = len(inps)
        if n_in == 1:
            if inps[0] not in defined:
                raise ValidationError(
                    f"SSA use-before-def violation in op {n.op!r}: {inps[0]!r} is undefined."
                )
        elif n_in:
            for inp in inps:
                if inp not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {n.op!r}: {inp!r} is undefined."
                    )
        outs = n.outputs
        if len(outs) == 1:
            out0 = outs[0]
            if out0 in defined:
                raise ValidationError(
                    f"SSA duplicate definition for {out0!r} in op {n.op!r}."
                )
            add_def(out0)
        else:
            for out in outs:
                if out in defined:
                    raise ValidationError(
                        f"SSA duplicate definition for {out!r} in op {n.op!r}."
                    )
                add_def(out)

        op = n.op
        if op == "q_init":
            if not has_init:
                has_init = True
                first_init_nq = int(n.attrs.get("num_qubits") or 0)
            add_qstate(outs[0])
        elif op in _QSTATE_TRANSFORM_OPS:
            if not inps or inps[0] not in defined_qstates:
                if first_conv_err is None:
                    first_conv_err = conversion_error(
                        "BROKEN_QSTATE_CHAIN",
                        f"Quantum node {op!r} does not consume a valid quantum state.",
                    )
                continue
            add_qstate(outs[0])
            append_qop(n)
            if op == "q_gate":
                gate_count += 1
            if n_in > 1:
                for p in inps[1:]:
                    if p not in graph_input_set:
                        if first_conv_err is None:
                            first_conv_err = conversion_error(
                                "UNBOUND_SSA_PARAM",
                                f"Quantum parameter {p!r} is not a declared graph input.",
                            )
                    elif p not in seen_params:
                        seen_params.add(p)
                        used_params.append(p)
            attrs = n.attrs
            param_exprs = attrs.get("param_exprs")
            if param_exprs:
                for expr in param_exprs:
                    if type(expr) is Expression or isinstance(expr, Expression):
                        if expr.op is not None or expr.terms:
                            for pname in _expr_sorted_params(expr, expr_param_cache):
                                if pname not in graph_input_set:
                                    if first_conv_err is None:
                                        first_conv_err = conversion_error(
                                            "UNBOUND_SSA_PARAM",
                                            f"Quantum parameter {pname!r} is not a declared graph input.",
                                        )
                                elif pname not in seen_params:
                                    seen_params.add(pname)
                                    used_params.append(pname)
            phase_expr = attrs.get("phase_expr")
            if phase_expr is not None and (
                type(phase_expr) is Expression or isinstance(phase_expr, Expression)
            ):
                if phase_expr.op is not None or phase_expr.terms:
                    for pname in _expr_sorted_params(phase_expr, expr_param_cache):
                        if pname not in graph_input_set:
                            if first_conv_err is None:
                                first_conv_err = conversion_error(
                                    "UNBOUND_SSA_PARAM",
                                    f"Quantum parameter {pname!r} is not a declared graph input.",
                                )
                        elif pname not in seen_params:
                            seen_params.add(pname)
                            used_params.append(pname)

    for out in graph.outputs:
        if out not in defined:
            raise ValidationError(f"Graph output {out!r} is undefined.")

    if first_conv_err is not None:
        raise first_conv_err

    if not has_init and gate_count == 0:
        raise conversion_error(
            "NO_QUANTUM_CIRCUIT",
            "HybridSSAGraph contains no quantum circuit nodes to export to OpenQASM 3.0.",
        )

    num_qubits = first_init_nq or int(graph.metadata.get("num_qubits") or 0)
    if num_qubits <= 0:
        raise conversion_error(
            "INVALID_QUBIT_COUNT",
            "Cannot export OpenQASM 3.0 without a positive qubit count.",
        )

    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
    ]
    append_line = lines.append
    extend_lines = lines.extend

    for p in used_params:
        if not _QASM3_IDENT_RE.match(p) or p in _QASM3_RESERVED_IDENTS:
            raise conversion_error(
                "INVALID_PARAM_NAME",
                f"Parameter name {p!r} is not a valid OpenQASM 3.0 identifier.",
            )
        append_line(f"input float[64] {p};")

    used_param_set = seen_params
    if "q" not in used_param_set:
        qreg = "q"
    elif "q_reg" not in used_param_set:
        qreg = "q_reg"
    else:
        reg_idx = 0
        while f"q_reg_{reg_idx}" in used_param_set:
            reg_idx += 1
        qreg = f"q_reg_{reg_idx}"
    append_line(f"qubit[{num_qubits}] {qreg};")

    # Pre-allocate flat qubit wire labels when register reuse amortizes allocation.
    q_wires: list[str] | None = (
        [f"{qreg}[{i}]" for i in range(num_qubits)]
        if (gate_count >= (num_qubits >> 1) or num_qubits <= 2048)
        else None
    )
    direct_map = _QASM3_GATE_NAME_MAP
    expr_str_cache: dict[int, str] = {}

    emitted_gates = 0
    for n in q_ops:
        if n.op == "q_gate":
            attrs = n.attrs
            gname = attrs.get("gate")
            raw_qubits = attrs.get("qubits", ())
            qubits = raw_qubits if type(raw_qubits) is tuple else tuple(raw_qubits)
            n_q = len(qubits)
            if n_q == 1:
                q0 = qubits[0]
                if q0 < 0 or q0 >= num_qubits:
                    raise conversion_error(
                        "QUBIT_OUT_OF_RANGE",
                        (
                            f"Gate {gname!r} targets out-of-range qubits {qubits} for "
                            f"{num_qubits} qubits."
                        ),
                    )
            elif n_q == 2:
                q0, q1 = qubits[0], qubits[1]
                if q0 < 0 or q0 >= num_qubits or q1 < 0 or q1 >= num_qubits:
                    raise conversion_error(
                        "QUBIT_OUT_OF_RANGE",
                        (
                            f"Gate {gname!r} targets out-of-range qubits {qubits} for "
                            f"{num_qubits} qubits."
                        ),
                    )
            else:
                for q in qubits:
                    if q < 0 or q >= num_qubits:
                        raise conversion_error(
                            "QUBIT_OUT_OF_RANGE",
                            (
                                f"Gate {gname!r} targets out-of-range qubits {qubits} for "
                                f"{num_qubits} qubits."
                            ),
                        )

            param_exprs = attrs.get("param_exprs", ())
            qasm_gname = direct_map.get(gname)
            if qasm_gname is not None:
                if q_wires is not None:
                    if n_q == 1:
                        q_args = q_wires[qubits[0]]
                    elif n_q == 2:
                        q_args = f"{q_wires[qubits[0]]}, {q_wires[qubits[1]]}"
                    else:
                        q_args = ", ".join(q_wires[q] for q in qubits)
                else:
                    if n_q == 1:
                        q_args = f"{qreg}[{qubits[0]}]"
                    elif n_q == 2:
                        q_args = f"{qreg}[{qubits[0]}], {qreg}[{qubits[1]}]"
                    else:
                        q_args = ", ".join(f"{qreg}[{q}]" for q in qubits)

                if gname == "barrier":
                    append_line(f"barrier {q_args};")
                elif param_exprs:
                    if len(param_exprs) == 1:
                        p0 = param_exprs[0]
                        p_str = (
                            _format_qasm3_expr(p0, expr_str_cache)
                            if (type(p0) is Expression or isinstance(p0, Expression))
                            else f"{float(p0):.17g}"
                        )
                    else:
                        p_str = ", ".join(
                            _format_qasm3_expr(p, expr_str_cache)
                            if (type(p) is Expression or isinstance(p, Expression))
                            else f"{float(p):.17g}"
                            for p in param_exprs
                        )
                    append_line(f"{qasm_gname}({p_str}) {q_args};")
                else:
                    append_line(f"{qasm_gname} {q_args};")
                emitted_gates += 1
            elif gname == "rzz":
                p0 = param_exprs[0]
                p_str = (
                    _format_qasm3_expr(p0, expr_str_cache)
                    if (type(p0) is Expression or isinstance(p0, Expression))
                    else f"{float(p0):.17g}"
                )
                w0 = q_wires[qubits[0]] if q_wires is not None else f"{qreg}[{qubits[0]}]"
                w1 = q_wires[qubits[1]] if q_wires is not None else f"{qreg}[{qubits[1]}]"
                extend_lines(
                    (
                        f"cx {w0}, {w1};",
                        f"rz({p_str}) {w1};",
                        f"cx {w0}, {w1};",
                    )
                )
                emitted_gates += 1
            elif gname == "iswap":
                w0 = q_wires[qubits[0]] if q_wires is not None else f"{qreg}[{qubits[0]}]"
                w1 = q_wires[qubits[1]] if q_wires is not None else f"{qreg}[{qubits[1]}]"
                extend_lines(
                    (
                        f"s {w0};",
                        f"s {w1};",
                        f"h {w0};",
                        f"cx {w0}, {w1};",
                        f"cx {w1}, {w0};",
                        f"h {w1};",
                    )
                )
                emitted_gates += 1
            elif gname == "rxx":
                p0 = param_exprs[0]
                p_str = (
                    _format_qasm3_expr(p0, expr_str_cache)
                    if (type(p0) is Expression or isinstance(p0, Expression))
                    else f"{float(p0):.17g}"
                )
                w0 = q_wires[qubits[0]] if q_wires is not None else f"{qreg}[{qubits[0]}]"
                w1 = q_wires[qubits[1]] if q_wires is not None else f"{qreg}[{qubits[1]}]"
                extend_lines(
                    (
                        f"h {w0};",
                        f"h {w1};",
                        f"cx {w0}, {w1};",
                        f"rz({p_str}) {w1};",
                        f"cx {w0}, {w1};",
                        f"h {w0};",
                        f"h {w1};",
                    )
                )
                emitted_gates += 1
            elif gname == "ryy":
                p0 = param_exprs[0]
                p_str = (
                    _format_qasm3_expr(p0, expr_str_cache)
                    if (type(p0) is Expression or isinstance(p0, Expression))
                    else f"{float(p0):.17g}"
                )
                w0 = q_wires[qubits[0]] if q_wires is not None else f"{qreg}[{qubits[0]}]"
                w1 = q_wires[qubits[1]] if q_wires is not None else f"{qreg}[{qubits[1]}]"
                extend_lines(
                    (
                        f"rx(1.5707963267948966) {w0};",
                        f"rx(1.5707963267948966) {w1};",
                        f"cx {w0}, {w1};",
                        f"rz({p_str}) {w1};",
                        f"cx {w0}, {w1};",
                        f"rx(-1.5707963267948966) {w0};",
                        f"rx(-1.5707963267948966) {w1};",
                    )
                )
                emitted_gates += 1
            elif gname == "sxdg":
                w0 = q_wires[qubits[0]] if q_wires is not None else f"{qreg}[{qubits[0]}]"
                extend_lines(
                    (
                        f"h {w0};",
                        f"sdg {w0};",
                        f"h {w0};",
                    )
                )
                emitted_gates += 1
            elif gname == "unitary" and n_q == 1 and attrs.get("matrix") is not None:
                from .qasm31 import zyz_decompose

                u_mat = np.asarray(attrs["matrix"], dtype=np.complex128)
                phi, beta, gamma, delta = zyz_decompose(u_mat)
                w0 = q_wires[qubits[0]] if q_wires is not None else f"{qreg}[{qubits[0]}]"
                if abs(delta) > 1e-12:
                    append_line(f"rz({delta:.17g}) {w0};")
                if abs(gamma) > 1e-12:
                    append_line(f"ry({gamma:.17g}) {w0};")
                if abs(beta) > 1e-12:
                    append_line(f"rz({beta:.17g}) {w0};")
                if abs(phi) > 1e-12:
                    append_line(f"gphase({phi:.17g});")
                emitted_gates += 1
            elif gname in _DYNAMIC_CONTROL_OPS:
                raise ValidationError(
                    f"Dynamic control flow operation {gname!r} cannot be exported to OpenQASM 3.0."
                )
            elif gname in _NON_UNITARY_QASM3_OPS:
                raise ValidationError(
                    f"Non-unitary operation {gname!r} cannot be exported to OpenQASM 3.0."
                )
            else:
                raise conversion_error(
                    "UNSUPPORTED_GATE_FOR_QASM3",
                    f"Gate {gname!r} cannot be losslessly exported to OpenQASM 3.0.",
                )
        elif n.op == "q_global_phase":
            gp_expr = n.attrs["phase_expr"]
            p_str = (
                _format_qasm3_expr(gp_expr, expr_str_cache)
                if (type(gp_expr) is Expression or isinstance(gp_expr, Expression))
                else f"{float(gp_expr):.17g}"
            )
            append_line(f"gphase({p_str});")

    if emitted_gates != gate_count:
        raise conversion_error(
            "INCOMPLETE_EXPORT",
            f"Semantic completeness check failed: emitted {emitted_gates} of {gate_count} gates.",
        )

    return "\n".join(lines) + "\n"


__all__ = [
    "HybridSSAGraph",
    "SSANode",
    "lower_to_ssa",
    "ssa_dead_code_eliminate",
    "ssa_to_openqasm3",
]

"""Pure-Python/NumPy hybrid SSA IR bridge and OpenQASM 3.0 / MLIR lowering."""

from __future__ import annotations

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


@dataclass
class SSANode:
    """Single Static Assignment node for hybrid quantum-classical graphs."""

    op: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    attrs: dict[str, Any] = field(default_factory=dict)
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or not self.op.strip():
            raise ValidationError(f"SSANode.op must be a non-empty string; got {self.op!r}.")
        if self.op not in _SUPPORTED_SSA_OPS:
            raise ValidationError(
                f"Unsupported SSANode op {self.op!r}; expected one of {sorted(_SUPPORTED_SSA_OPS)}."
            )
        if isinstance(self.inputs, (str, bytes)):
            raise ValidationError("SSANode.inputs must be a sequence of SSA value names.")
        if isinstance(self.outputs, (str, bytes)):
            raise ValidationError("SSANode.outputs must be a sequence of SSA value names.")
        self.inputs = tuple(x if type(x) is str else str(x) for x in self.inputs)
        self.outputs = tuple(x if type(x) is str else str(x) for x in self.outputs)
        if not self.outputs:
            raise ValidationError(f"SSANode {self.op!r} must produce at least one output.")
        if self.attrs is None:
            self.attrs = {}
        elif not isinstance(self.attrs, Mapping):
            raise ValidationError("SSANode.attrs must be a mapping.")
        elif type(self.attrs) is not dict:
            self.attrs = dict(self.attrs)
        else:
            self.attrs = self.attrs.copy()
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValidationError("SSANode.dtype must be a non-empty string.")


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
        self.inputs: list[str] = [x if type(x) is str else str(x) for x in inputs]
        if len(set(self.inputs)) != len(self.inputs):
            raise ValidationError(f"Duplicate SSA input names in HybridSSAGraph: {self.inputs!r}.")
        self.value_types: dict[str, str] = {}
        if input_types is not None:
            for inp in self.inputs:
                self.value_types[inp] = str(input_types[inp]) if inp in input_types else "float64"
        else:
            for inp in self.inputs:
                self.value_types[inp] = "float64"
        self.nodes: list[SSANode] = []
        self.outputs: tuple[str, ...] = tuple(x if type(x) is str else str(x) for x in outputs)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self._defined: set[str] = set(self.inputs)
        self._input_set: set[str] = set(self.inputs)
        self._producer: dict[str, int] = {}
        for node in nodes:
            self.add_node(node)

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
        if not isinstance(node, SSANode):
            raise ValidationError(f"node must be an SSANode instance; got {type(node).__name__}.")
        defined = self._defined
        for inp in node.inputs:
            if inp not in defined:
                raise ValidationError(
                    f"SSA use-before-def violation in op {node.op!r}: input {inp!r} is undefined."
                )
        for out in node.outputs:
            if out in defined:
                raise ValidationError(
                    f"SSA single-assignment violation in op {node.op!r}: output "
                    f"{out!r} already defined."
                )
        idx = len(self.nodes)
        self.nodes.append(node)
        dtype = node.dtype
        vtypes = self.value_types
        producer = self._producer
        for out in node.outputs:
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
        for node in self.nodes:
            if not isinstance(node, SSANode):
                raise ValidationError(f"Invalid node type {type(node).__name__}.")
            for inp in node.inputs:
                if inp not in defined:
                    raise ValidationError(
                        f"SSA use-before-def violation in op {node.op!r}: {inp!r} is undefined."
                    )
            for out in node.outputs:
                if out in defined:
                    raise ValidationError(
                        f"SSA duplicate definition for {out!r} in op {node.op!r}."
                    )
                defined.add(out)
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
                    params = [
                        (
                            expr.evaluate({k: env[k] for k in expr.parameters})
                            if expr.parameters
                            else expr.evaluate({})
                        )
                        if isinstance(expr, Expression)
                        else float(expr)
                        for expr in param_exprs
                    ]
                else:
                    params = []
                raw_mat = attrs.get("matrix")
                matrix = _gate_matrix(gate_name, params, ops, raw_mat)
                env[out0] = _apply_matrix(state, matrix, qubits, num_qubits, ops)
            elif op == "q_global_phase":
                state = env[node.inputs[0]]
                gp_expr = node.attrs["phase_expr"]
                if isinstance(gp_expr, Expression):
                    phase = (
                        gp_expr.evaluate({k: env[k] for k in gp_expr.parameters})
                        if gp_expr.parameters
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
        self.validate()
        get_type = self.value_types.get
        sig_args = ", ".join(f"%{inp}: {get_type(inp, 'float64')}" for inp in self.inputs)
        ret_types = ", ".join(get_type(out, "float64") for out in self.outputs)
        lines = [
            f"module @{self.name} {{",
            f"  func.func @{self.name}({sig_args}) -> ({ret_types}) {{",
        ]
        skip_attrs = _MLIR_SKIP_ATTRS
        for node in self.nodes:
            in_str = ", ".join(f"%{x}" for x in node.inputs)
            out_str = ", ".join(f"%{x}" for x in node.outputs)
            in_types = ", ".join(get_type(x, "float64") for x in node.inputs)
            out_types = ", ".join(node.dtype for _ in node.outputs)
            attr_parts = [f"{k} = {v!r}" for k, v in node.attrs.items() if k not in skip_attrs]
            attr_str = f" {{{', '.join(attr_parts)}}}" if attr_parts else ""
            lines.append(
                f'    {out_str} = "openqml.{node.op}"({in_str}){attr_str} : ('
                f"{in_types}) -> ({out_types})"
            )
        ret_vals = ", ".join(f"%{out}" for out in self.outputs)
        lines.append(f"    func.return {ret_vals} : {ret_types}")
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines) + "\n"


def _validate_circuit_for_ssa(circuit: Circuit) -> None:
    if not isinstance(circuit, Circuit):
        raise ValidationError(
            f"circuit must be an openqml.ir.Circuit; got {type(circuit).__name__}."
        )
    # Single-pass validation replacing separate has_runtime_control / has_effects scans.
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
    _validate_circuit_for_ssa(circuit)

    c_params = circuit.parameters
    n_qubits = circuit.num_qubits
    graph = HybridSSAGraph(
        name=name,
        inputs=c_params,
        input_types={p: "float64" for p in c_params},
        metadata={
            "num_qubits": n_qubits,
            "parameters": tuple(c_params),
        },
    )

    def _fresh_name(base: str) -> str:
        if base not in graph._defined:
            return base
        suffix = 0
        while f"_{base}_{suffix}" in graph._defined:
            suffix += 1
        return f"_{base}_{suffix}"

    q_counter = 0
    current_q = _fresh_name("q0")
    graph.add_node(
        SSANode(
            op="q_init",
            inputs=(),
            outputs=(current_q,),
            attrs={"num_qubits": n_qubits},
            dtype="qstate",
        )
    )

    for op in circuit.operations:
        q_counter += 1
        next_q = _fresh_name(f"q{q_counter}")
        op_params = op.params
        if op_params:
            p_set: set[str] = set()
            param_vals: list[float | str] = []
            for p in op_params:
                if p.parameters:
                    p_set.update(p.parameters)
                    param_vals.append(str(p))
                else:
                    param_vals.append(float(p.evaluate({})))
            node_inputs = (current_q, *sorted(p_set)) if p_set else (current_q,)
            params_tuple: tuple[Any, ...] = tuple(param_vals)
        else:
            node_inputs = (current_q,)
            params_tuple = ()
        attrs: dict[str, Any] = {
            "gate": op.name,
            "qubits": op.qubits,
            "num_qubits": n_qubits,
            "param_exprs": op_params,
            "params": params_tuple,
        }
        if op.matrix is not None:
            attrs["matrix"] = op.matrix
        graph.add_node(
            SSANode(
                op="q_gate",
                inputs=node_inputs,
                outputs=(next_q,),
                attrs=attrs,
                dtype="qstate",
            )
        )
        current_q = next_q

    gp = circuit.global_phase
    if gp.parameters or abs(float(gp.evaluate({}))) > 0.0:
        q_counter += 1
        next_q = _fresh_name(f"q{q_counter}")
        gp_params = sorted(gp.parameters) if gp.parameters else ()
        graph.add_node(
            SSANode(
                op="q_global_phase",
                inputs=(current_q, *gp_params),
                outputs=(next_q,),
                attrs={"phase_expr": gp, "num_qubits": n_qubits},
                dtype="qstate",
            )
        )
        current_q = next_q

    if observables is None:
        sv_name = _fresh_name("sv")
        graph.add_node(
            SSANode(
                op="q_statevector",
                inputs=(current_q,),
                outputs=(sv_name,),
                attrs={"num_qubits": n_qubits},
                dtype="complex128",
            )
        )
        graph.set_outputs((sv_name,))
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
            out_name = _fresh_name(f"exp_{idx}")
            graph.add_node(
                SSANode(
                    op="q_expectation",
                    inputs=(current_q,),
                    outputs=(out_name,),
                    attrs={"observable": obs, "num_qubits": n_qubits},
                    dtype="float64",
                )
            )
            out_names.append(out_name)
        graph.set_outputs(tuple(out_names))

    return graph


def ssa_dead_code_eliminate(graph: HybridSSAGraph) -> HybridSSAGraph:
    """Eliminate dead SSA nodes not reachable from graph.outputs in O(N + E)."""
    if not isinstance(graph, HybridSSAGraph):
        raise ValidationError(f"graph must be a HybridSSAGraph; got {type(graph).__name__}.")
    graph.validate()

    nodes = graph.nodes
    producer: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.outputs:
            producer[out] = idx

    live_indices: set[int] = set()
    visited_vals: set[str] = set()
    worklist: list[str] = list(graph.outputs)
    while worklist:
        val = worklist.pop()
        if val in visited_vals:
            continue
        visited_vals.add(val)
        idx = producer.get(val)
        if idx is not None and idx not in live_indices:
            live_indices.add(idx)
            node = nodes[idx]
            for inp in node.inputs:
                if inp not in visited_vals:
                    worklist.append(inp)
            attrs = node.attrs
            param_exprs = attrs.get("param_exprs")
            if param_exprs:
                for expr in param_exprs:
                    if isinstance(expr, Expression) and expr.parameters:
                        for pname in expr.parameters:
                            if pname not in visited_vals and pname in producer:
                                worklist.append(pname)
            phase_expr = attrs.get("phase_expr")
            if isinstance(phase_expr, Expression) and phase_expr.parameters:
                for pname in phase_expr.parameters:
                    if pname not in visited_vals and pname in producer:
                        worklist.append(pname)
            if node.op == "q_vjp" and "circuit" in attrs:
                for pname in attrs["circuit"].parameters:
                    if pname not in visited_vals and pname in producer:
                        worklist.append(pname)

    live_nodes = [node for idx, node in enumerate(nodes) if idx in live_indices]
    return HybridSSAGraph(
        name=graph.name,
        inputs=graph.inputs,
        input_types={inp: graph.value_types.get(inp, "float64") for inp in graph.inputs},
        nodes=live_nodes,
        outputs=graph.outputs,
        metadata=graph.metadata,
    )


def _format_qasm3_expr(expr: Expression) -> str:
    if not expr.parameters:
        return f"{float(expr.evaluate({})):.17g}"
    if expr.op is None:
        parts: list[str] = []
        for name, coeff in expr.terms:
            if coeff == 1.0:
                parts.append(name)
            elif coeff == -1.0:
                parts.append(f"(-{name})")
            else:
                parts.append(f"({float(coeff):.17g} * {name})")
        if expr.constant:
            parts.append(f"({float(expr.constant):.17g})")
        return "(" + " + ".join(parts) + ")" if len(parts) > 1 else parts[0]
    fn = _QASM3_EXPR_OPS.get(expr.op)
    if fn is not None:
        return fn(*(_format_qasm3_expr(a) for a in expr.args))
    raise conversion_error(
        "UNSUPPORTED_EXPRESSION",
        f"Expression operator {expr.op!r} cannot be exported to OpenQASM 3.0.",
    )


def ssa_to_openqasm3(graph: HybridSSAGraph) -> str:
    """Export quantum circuit nodes in a HybridSSAGraph losslessly to OpenQASM 3.0."""
    if not isinstance(graph, HybridSSAGraph):
        raise ValidationError(f"graph must be a HybridSSAGraph; got {type(graph).__name__}.")
    graph.validate()

    # Single pass over graph.nodes: verify qstate chain, count gates, resolve num_qubits,
    # collect quantum ops, and gather used parameters with O(1) set lookups.
    graph_input_set = set(graph.inputs)
    defined_qstates: set[str] = set()
    used_params: list[str] = []
    seen_params: set[str] = set()
    q_ops: list[SSANode] = []
    has_init = False
    first_init_nq: int = 0
    gate_count = 0

    for n in graph.nodes:
        op = n.op
        if op == "q_init":
            if not has_init:
                has_init = True
                first_init_nq = int(n.attrs.get("num_qubits") or 0)
            defined_qstates.add(n.outputs[0])
        elif op in _QSTATE_TRANSFORM_OPS:
            if not n.inputs or n.inputs[0] not in defined_qstates:
                raise conversion_error(
                    "BROKEN_QSTATE_CHAIN",
                    f"Quantum node {op!r} does not consume a valid quantum state.",
                )
            defined_qstates.add(n.outputs[0])
            q_ops.append(n)
            if op == "q_gate":
                gate_count += 1
            # Collect parameters referenced by this quantum op in deterministic order.
            for p in n.inputs[1:]:
                if p not in graph_input_set:
                    raise conversion_error(
                        "UNBOUND_SSA_PARAM",
                        f"Quantum parameter {p!r} is not a declared graph input.",
                    )
                if p not in seen_params:
                    seen_params.add(p)
                    used_params.append(p)
            attrs = n.attrs
            param_exprs = attrs.get("param_exprs")
            if param_exprs:
                for expr in param_exprs:
                    if isinstance(expr, Expression) and expr.parameters:
                        for pname in sorted(expr.parameters):
                            if pname not in graph_input_set:
                                raise conversion_error(
                                    "UNBOUND_SSA_PARAM",
                                    f"Quantum parameter {pname!r} is not a declared graph input.",
                                )
                            if pname not in seen_params:
                                seen_params.add(pname)
                                used_params.append(pname)
            phase_expr = attrs.get("phase_expr")
            if isinstance(phase_expr, Expression) and phase_expr.parameters:
                for pname in sorted(phase_expr.parameters):
                    if pname not in graph_input_set:
                        raise conversion_error(
                            "UNBOUND_SSA_PARAM",
                            f"Quantum parameter {pname!r} is not a declared graph input.",
                        )
                    if pname not in seen_params:
                        seen_params.add(pname)
                        used_params.append(pname)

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
    for p in used_params:
        if not _QASM3_IDENT_RE.match(p) or p in _QASM3_RESERVED_IDENTS:
            raise conversion_error(
                "INVALID_PARAM_NAME",
                f"Parameter name {p!r} is not a valid OpenQASM 3.0 identifier.",
            )
        lines.append(f"input float[64] {p};")
    used_param_set = set(used_params)
    if "q" not in used_param_set:
        qreg = "q"
    elif "q_reg" not in used_param_set:
        qreg = "q_reg"
    else:
        reg_idx = 0
        while f"q_reg_{reg_idx}" in used_param_set:
            reg_idx += 1
        qreg = f"q_reg_{reg_idx}"
    lines.append(f"qubit[{num_qubits}] {qreg};")

    emitted_gates = 0
    for n in q_ops:
        if n.op == "q_gate":
            attrs = n.attrs
            gname = attrs.get("gate")
            raw_qubits = attrs.get("qubits", ())
            qubits = raw_qubits if type(raw_qubits) is tuple else tuple(raw_qubits)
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
            if gname in _QASM3_DIRECT_GATES:
                qasm_gname = "U" if gname == "u" else gname
                q_args = (
                    f"{qreg}[{qubits[0]}]"
                    if len(qubits) == 1
                    else (
                        f"{qreg}[{qubits[0]}], {qreg}[{qubits[1]}]"
                        if len(qubits) == 2
                        else ", ".join(f"{qreg}[{q}]" for q in qubits)
                    )
                )
                if gname == "barrier":
                    lines.append(f"barrier {q_args};")
                elif param_exprs:
                    if len(param_exprs) == 1:
                        p0 = param_exprs[0]
                        p_str = (
                            _format_qasm3_expr(p0)
                            if isinstance(p0, Expression)
                            else f"{float(p0):.17g}"
                        )
                    else:
                        p_str = ", ".join(
                            _format_qasm3_expr(p)
                            if isinstance(p, Expression)
                            else f"{float(p):.17g}"
                            for p in param_exprs
                        )
                    lines.append(f"{qasm_gname}({p_str}) {q_args};")
                else:
                    lines.append(f"{qasm_gname} {q_args};")
                emitted_gates += 1
            elif gname == "rzz":
                p0 = param_exprs[0]
                p_str = (
                    _format_qasm3_expr(p0) if isinstance(p0, Expression) else f"{float(p0):.17g}"
                )
                q0, q1 = qubits[0], qubits[1]
                lines.extend(
                    (
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                        f"rz({p_str}) {qreg}[{q1}];",
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                    )
                )
                emitted_gates += 1
            elif gname == "iswap":
                q0, q1 = qubits[0], qubits[1]
                lines.extend(
                    (
                        f"s {qreg}[{q0}];",
                        f"s {qreg}[{q1}];",
                        f"h {qreg}[{q0}];",
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                        f"cx {qreg}[{q1}], {qreg}[{q0}];",
                        f"h {qreg}[{q1}];",
                    )
                )
                emitted_gates += 1
            elif gname == "rxx":
                p0 = param_exprs[0]
                p_str = (
                    _format_qasm3_expr(p0) if isinstance(p0, Expression) else f"{float(p0):.17g}"
                )
                q0, q1 = qubits[0], qubits[1]
                lines.extend(
                    (
                        f"h {qreg}[{q0}];",
                        f"h {qreg}[{q1}];",
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                        f"rz({p_str}) {qreg}[{q1}];",
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                        f"h {qreg}[{q0}];",
                        f"h {qreg}[{q1}];",
                    )
                )
                emitted_gates += 1
            elif gname == "ryy":
                p0 = param_exprs[0]
                p_str = (
                    _format_qasm3_expr(p0) if isinstance(p0, Expression) else f"{float(p0):.17g}"
                )
                q0, q1 = qubits[0], qubits[1]
                lines.extend(
                    (
                        f"rx(1.5707963267948966) {qreg}[{q0}];",
                        f"rx(1.5707963267948966) {qreg}[{q1}];",
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                        f"rz({p_str}) {qreg}[{q1}];",
                        f"cx {qreg}[{q0}], {qreg}[{q1}];",
                        f"rx(-1.5707963267948966) {qreg}[{q0}];",
                        f"rx(-1.5707963267948966) {qreg}[{q1}];",
                    )
                )
                emitted_gates += 1
            elif gname == "sxdg":
                q0 = qubits[0]
                lines.extend(
                    (
                        f"h {qreg}[{q0}];",
                        f"sdg {qreg}[{q0}];",
                        f"h {qreg}[{q0}];",
                    )
                )
                emitted_gates += 1
            elif gname == "unitary" and len(qubits) == 1 and attrs.get("matrix") is not None:
                from .qasm31 import zyz_decompose

                u_mat = np.asarray(attrs["matrix"], dtype=np.complex128)
                phi, beta, gamma, delta = zyz_decompose(u_mat)
                q0 = qubits[0]
                if abs(delta) > 1e-12:
                    lines.append(f"rz({delta:.17g}) {qreg}[{q0}];")
                if abs(gamma) > 1e-12:
                    lines.append(f"ry({gamma:.17g}) {qreg}[{q0}];")
                if abs(beta) > 1e-12:
                    lines.append(f"rz({beta:.17g}) {qreg}[{q0}];")
                if abs(phi) > 1e-12:
                    lines.append(f"gphase({phi:.17g});")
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
                _format_qasm3_expr(gp_expr)
                if isinstance(gp_expr, Expression)
                else f"{float(gp_expr):.17g}"
            )
            lines.append(f"gphase({p_str});")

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

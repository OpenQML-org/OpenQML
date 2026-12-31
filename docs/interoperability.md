# Cross-framework quantum programming

OpenQML uses a shared circuit intermediate representation (IR) to move supported quantum programs across external quantum SDKs and OpenQASM. Import once to inspect gates and symbolic parameters alongside measurements and classical control flow; export to any target capable of preserving those semantics.

Use a reusable conversion plan whenever the same circuit must be exported across many parameter values. Inspect diagnostics and target capabilities before converting programs with classical feedback or noise because SDKs differ in what they represent.

| Task | Entry point |
| --- | --- |
| Convert an SDK object or OpenQASM source or OpenQML circuit | `convert(source, target="openqasm3")` |
| Check an OpenQML circuit against a target | `diagnose(circuit, target="openqasm3")` |
| Prepare an imported circuit for repeated parameter exports | `plan_conversion(source, target="openqasm3")` |
| Inspect target support for measurements and classical control | `interop_capabilities("openqasm3")` |

## Installation

| Integration | Install command |
| --- | --- |
| Built-in IR and JSON plus built-in OpenQASM | `python -m pip install openqml` |
| Qiskit | `python -m pip install 'openqml[qiskit]'` |
| Cirq | `python -m pip install 'openqml[cirq]'` |
| PennyLane | `python -m pip install 'openqml[pennylane]'` |
| Optional OpenQASM parser and SDK integration | `python -m pip install 'openqml[qasm]'` |

### Framework-specific import notes

- **Qiskit**: circuits with a transpiler layout import in logical wire order and drop unused idle wires. Pass `source_options={"layout": "physical"}` when you need to keep the full routed register.
- **OpenFermion**: `from_openfermion(operator, num_qubits=4)` imports a `QubitOperator` as a sparse Hamiltonian (pass `num_qubits` when trailing wires carry only identity terms). `to_openfermion(observable)` exports Pauli terms back.
- **Cirq**: symbolic FSim gates import as commuting XX and YY plus conditional phase rotations. Fractional iSWAP and phased-X powers preserve parameters and global phase. Controlled Y rotations accept both `cirq.ControlledGate(cirq.YPowGate(exponent=0.5))` and `cirq.CYPowGate(exponent=0.5)` while accounting for control-wire phase. Every emitted operation counts toward the expansion limit.

## Conversion pipeline

Circuit conversion is a semantic translation rather than a text-level gate rename. Source SDKs differ in wire ordering and symbolic parameter ownership as well as global phase and measurement layout. Importing into OpenQML IR normalizes these objects in three stages:

1. **Import**: parse the SDK object or OpenQASM program into a structured OpenQML circuit or dynamic program while keeping parameter expressions and supported control flow.
2. **Analyze**: validate parameter ownership and wire maps alongside classical storage and channel data against the target's capabilities.
3. **Export**: emit native target operations (using equivalent decompositions when no direct gate exists) or report structured target diagnostics.

Separating topology analysis from parameter binding lets sweeps and training loops reuse the same program structure without re-importing on every point. Static unitary circuits and circuits with mid-circuit measurements plus dynamic feedback programs have distinct semantics so compatibility on one class does not imply support for the others on every SDK.

## Budgeted gate synthesis and pulse waveforms

`openqml.interop.gate_synthesis.solovay_kitaev_decompose` and
`synthesize_rz_clifford_t` use the shared compute cache for their basis tables
and reusable gate sequences. Setting `epsilon` requests a floating-point,
global-phase-insensitive Frobenius error bound on the emitted word; if
refinement exhausts its configured depth without meeting the target, the
functions raise `ConvergenceError` rather than returning an uncertified
approximation. Automatic refinement defaults to `max_depth=5`, which can be
changed by the caller. Explicit `depth` selects one level. Basis construction
and recursive gate-word expansion also enforce the active compute memory
budget using conservative host workspace estimates.

`PulseSchedule.synthesize_waveforms(dt_ns=..., max_memory_mb=...)` and
`synthesize_instruction_waveform` admit their complex IQ output and temporary
envelope arrays before allocating samples. The per-call memory limit is
subject to the configured compute ceiling; if omitted, available host memory
determines the workspace allowance. When a rounded pulse extends one sample
past the rounded schedule end, the original envelope is truncated rather
than rescaled. Pulse templates share the compute cache and can be cleared
independently through `clear_waveform_cache()`.

## Readouts in source measurement order

`program.certified_readout(absolute_error=1e-3)` returns expectation values and Schmidt truncation bounds for each terminal classical bit in ascending IR bit order. Pass `classical_bits=[0, 1]` to select and order marginal probabilities of bit value `1`. Unwritten bits start at `0` and the last measurement or unconditional assignment wins. Explicitly supplied quantum observables read the post-measurement state including dephasing from measurements whose classical bits were later overwritten.

- **Qiskit and OpenQASM**: use the imported classical register map.
- **Cirq**: pass `source_options={"measurement_map": {"key": (2, 0)}}` to map a multi-wire measurement key's native order to explicit bit indices. `invert_mask` preserves both the reported bit and the physical state seen by later gates; stochastic `confusion_map` imports raise a diagnostic.
- **PennyLane**: analytic tapes supply Pauli expectations and real linear combinations directly while preserving return order and measurement-only wires. Sampled tape returns and mid-circuit feedback or noise require separate execution paths.

## Classical variables and assignments

IR v5 introduces `Circuit.classical_set(bit, 0)` (or `1`) as a classical bit write with no quantum operand while readers retain full compatibility with IR v1 through v4. `has_measurements` still tracks physical measurements; `has_classical_outputs` includes classical assignments as well. NumPy sampling and native density execution preserve overwritten final storage and merge branches after dead writes.

Qiskit `Bool` and `Uint` variables lower to classical bits and bounded decision structures:

- Indexed stores read both the target index and stored value from the same pre-write state.
- Whole-register stores snapshot overlapping operands before writing any destination bit.
- Every variable read requires a definite assignment (initialize variables before entering a loop if the first iteration can read them).
- Original SDK classical bits keep their indices; standalone variables and loop flow flags allocate extra classical bits (two reusable flow flags per loop depth) with zero extra qubits. `CLASSICAL_STORAGE_LOWERED` reports added storage; pass `classical_bits` when sampling to select original outputs.
- Input variables require `source_options={"classical_inputs": {"x": 1}}`; unbound or out-of-range or undeclared inputs are rejected.

Qiskit and OpenQASM 3 along with JSON and IR preserve lowered stores. The built-in OpenQASM 3 reader accepts constant stores and bit copies plus fixed-width unsigned counter updates. Cirq and operation-only PennyLane tapes as well as OpenQASM 2 reject unsupported classical assignments.

Assignment-by-copy semantics follow the [OpenQASM specification](https://openqasm.com/language/classical.html). Control-versus-data storage separation follows compiler practice discussed in [QuCtrl-BELL (arXiv:2605.22433)](https://arxiv.org/abs/2605.22433) without targeting its hardware controller.

## Shared native execution

`UnifiedExecutionSession(backend="mps")` samples converted, bound unitary circuits and terminal classical records through the simulator's exact CPU MPS engine. The shared native sampler contracts each realized measurement prefix once and uses multiple CPU threads when the workload warrants it. With automatic local sampling, connected circuit components that exceed dense-state memory can use this engine without an explicit backend selection. Mid-circuit measurements and feedback still use their corresponding dynamic-circuit execution paths.

Sampler results preserve the requested bit order and report the actual simulator backend. Sparse Pauli strings and Hamiltonians remain sparse during OpenQML observable conversion, including when wire order reverses. This avoids constructing full-width Pauli words for sparse estimator workloads.

## Convert a circuit

```python
import openqml as oq

circuit = oq.Circuit(2).h(0).cx(0, 1)
result = oq.convert(circuit, target="openqasm3")
print(result.value)
```

`result.value` holds the exported target object or text; `result.circuit` holds the canonical OpenQML IR. External SDK targets load lazily during export while built-in targets require no extras:

- `ir`
- `json`
- `openqasm2` (multi-qubit matrix synthesis may require Qiskit)
- `openqasm3`

Pass `bindings={"angle": 0.2}` to bind parameters during conversion. With `plan_conversion`, inspect `plan.compatible` and `plan.diagnostics` along with `plan.required_integrations` before exporting.

## Quantum AI circuit export

`export_to_openqml_circuit` exports the rotation and CNOT-ring ansatz from `openqml.quantumai` into standard OpenQML IR:

```python
import numpy as np
import openqml as oq
from openqml.quantumai import export_to_openqml_circuit

angles = np.array([[[0.0, 0.3, 0.0], [0.1, 0.4, 0.2]]])
circuit = export_to_openqml_circuit(angles, num_qubits=2)
print(oq.convert(circuit, target="openqasm3").value)
```

To include character encoding and positional rotations, call `encoder.to_circuit(token_id, position)`. Petz recovery and associative memory blocks use Kraus channels; execute them with `oq.density_matrix` or export to a channel-capable target. See the [quantum AI guide](quantum-ai.md).

## Affine phase folding

Enable phase folding with `optimize=True` and `optimization_options={"phase_folding": True}` on `convert` or `plan_conversion`. The pass tracks XOR parities and bit complements through X and CX plus SWAP gates and merges P and RZ plus RZZ and fixed Z-axis phases acting on identical parities. CZ and CP plus CRZ preserve these parities. Complemented parities keep any resulting global phase inside the original control block. Measurements and barriers or unsupported gates delimit straight-line regions.

`max_phase_work` bounds parity analysis across blocks. `result.optimization.folded_phases` reports the merged gate count. Logical guard folding tracks explicit classical assignments and invalidates known bit values on measurement. This pass implements straight-line affine phase folding from [Amy and Lunderville, POPL (2025)](https://doi.org/10.1145/3704873).

## Dynamic control and compilation reuse

| Source feature | Lowering and semantic contract |
| --- | --- |
| Qiskit `if_else` | Atomic equality selection over explicit classical bits |
| Qiskit `switch` | Bit/register and typed `Bool`/`Uint` selectors with grouped labels and a default branch |
| Qiskit finite `for` | Bounded static unrolling with explicit parameter binding |
| Qiskit and OpenQASM 3 `while` | Loop header reevaluates its condition on every iteration |
| `break` and `continue` | Exits or restarts the nearest enclosing loop including inside a `switch` |
| Repeated Qiskit definitions | Imported once per source object and option set with fresh wire remapping |
| Qiskit symbolic angles | Per-import expression reuse with iterative DAG export |
| OpenQASM 3 guards | Compact equality and compound unsigned expressions including indexed reads |

### Switch lowering and compact OpenQASM 3 guards

Switch statements lower to nested equality decision chains so a matched body runs once and writes to the selector never fall through to another case. Grouped labels share one imported body and the default arm runs only when every label fails. OpenQASM 3.1 grouped cases export to portable OpenQASM 3 conditionals.

OpenQASM 3 emission writes compact register or ordered index-set equalities such as `if (c[{2, 0}] == 2)` with one copy of each branch body (compatible with Qiskit's OpenQASM 3 importer). Wide classical words use hexadecimal literals when necessary. If a value exceeds the source parser's literal budget, the exporter emits a conjunction of smaller equalities without duplicating or reevaluating the branch body. The built-in parser supports this form; external SDKs may have additional expression restrictions. The built-in parser also accepts compound unsigned arithmetic and bitwise shifts plus short-circuit `&&` and `||`, combines repeated bits, and diagnoses contradictory guards. `max_output_statements` and `max_output_bytes` limit emission. Sparse guards inspect only their referenced bits even on wide classical registers.

Cirq import lowers equality against a measured word, and conjunctions of compatible word equalities, directly into atomic IR conditions. Ordered comparisons of an unsigned measured word with an integer use lexicographic decisions over runs of equal threshold bits, without a truth table. Other supported predicates use an iterative, bounded decision expansion. Set `max_condition_bits` or `max_condition_work` in `source_options` to tighten predicate width or traversal/evaluation work; the defaults respect the active memory and operation budgets.

### Output and expression budgets

- `max_output_bytes` (default `2_000_000`) bounds UTF-8 OpenQASM and JSON output across `convert` and `plan_conversion` as well as `--max-output-bytes` in the CLI.
- `Circuit.to_json(max_bytes=2_000_000)` admits expanded expression trees before constructing dictionaries.
- Serialized expressions enforce a 4,096-node and 64-level budget; OpenQASM angles also enforce the parser's 16,384-character and AST limits.
- Shared symbolic imports use memoized iterative traversal with compensated affine sums and balanced nonlinear reduction trees. Caches are scoped to a single conversion call so repeated calls always reflect the current source object.

## Deferred quantum modifiers

The Qiskit frontend expands `AnnotatedOperation` with ordered inverse and control plus numeric power modifiers while preserving open controls and controlled global phases. Integer powers use bounded repetition and inversion; fractional powers use the SDK's concrete gate operation under matrix-width admission. Symbolic rotation parameters remain symbolic whenever supported.

`max_operations` and `max_depth` bound expansion. Dense fallback reserves `128 * 4**width` bytes per gate matrix (eight `complex128` arrays per entry) under the active memory budget. `max_matrix_qubits` tightens per-gate width; `max_matrix_entries` caps total matrix entries when loading serialized IR. Unresolved or nonunitary modifiers emit structured diagnostics. See [Qiskit's AnnotatedOperation API](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.AnnotatedOperation).

## Typed classical predicates

The Qiskit frontend supports `Bool` and `Uint` classical expressions over declared bits and registers:

- **Logical and bitwise operators**: `logic_not` / `logic_and` / `logic_or` and `bit_not` / `bit_and` / `bit_or` / `bit_xor` plus unsigned comparisons.
- **Casts and arithmetic**: nonzero truth conversion and unsigned truncation or zero extension plus modular `2**width` addition and subtraction or multiplication.
- **Shifts and dynamic indexing**: constant selectors or dynamic selectors whose correlated bit-vector range is provably inside the operand width (lowered via barrel-select networks without enumerating valuations).
- **Unsigned division**: lowers to bounded restoring bit-vector division when the compiler symbolically proves the divisor nonzero for every input (otherwise raises `CLASSICAL_DIVISOR_DOMAIN`). Constant powers of two lower to logical shifts.

A bit-vector compiler lowers predicates into reduced ordered binary decision diagrams (BDDs) and emits immutable equality decisions with shared branch bodies and zero scratch bits. Each predicate finishes evaluating before its selected body runs even if the body overwrites measured bits. `max_operations` and `max_depth` bound Boolean work and guard nesting before expansion. Signed and floating-point classical arithmetic require additional frontend support.

The built-in OpenQASM reader and writer traverse nested control blocks, register
width normalization, dynamic index dispatch and conversion diagnostics using
explicit stacks. With no `max_depth` supplied, the built-in reader derives
admission from the operation budget; export is bounded by operation, statement
and byte budgets. Supply `max_depth` to impose a narrower application-specific
constraint. Optional SDK frontends retain their own representability and import
policies. `QuantumProgram.convert` uses the same optional resource limits as
the direct conversion API, and `QuantumProgram.from_qasm` preserves explicitly
supplied depth limits without imposing a new depth during SDK capture.
`compile_program` likewise resolves operation and text budgets from the
shared workspace policy when omitted. Its native Qiskit gate-definition
lowering keeps an explicit continuation stack rather than relying on
Python recursion; external SDK importers and exporters still have their own
syntax and representability constraints.

Supported nodes follow [Qiskit's typed classical-expression API](https://quantum.cloud.ibm.com/docs/en/api/qiskit/circuit_classical). Retaining structured control flow aligns with [structured quantum programs (September 2026)](https://arxiv.org/abs/2609.16171).

## Runtime loops and addressed wires

Qiskit and OpenQASM 3 exchange runtime `while` loops directly through OpenQML IR and JSON. Cirq exports supported measurement-controlled loops as `CircuitOperation` repeat-until blocks and verifies that exit conditions read the current iteration's measurements. PennyLane tapes and OpenQASM 2 accept loops once resolved to a finite sequence.

For broader runtime control, pass `portable=True` to `plan_conversion` or `convert` to obtain an executable `PortableProgram`. Serialize and reload it via `PortableProgram.from_json` and execute it through `.execute()` (or call `.to_native()` when the target supports all operations).

```python
import openqml as oq

source = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] out;
uint[2] i = 0;
while (i < 2) {
    x q[i];
    i += 1;
}
out = measure q;
"""
plan = oq.plan_conversion(source, target="openqasm3")
print(oq.sample(plan.circuit, shots=32, classical_bits=(0, 1)))  # {'11': 32}
print(plan.verify().matched)  # True
```

### Dynamic wire addressing and loop execution

Dynamic quantum and classical addresses lower to conditional operations over concrete indices and accept computed unsigned indices such as `q[(i + 1) & 3]`. Operands in a single statement read from the same pre-statement state. When static range proof is unavailable, IR v7 retains a runtime check that raises `CLASSICAL_INDEX_RANGE` on out-of-range execution.

- **NumPy sampling**: runs measurement-controlled loops until all shots exit within `max_loop_steps`. When omitted, native execution uses its safety budget; an explicitly supplied budget is not silently ignored by an external backend.
- **Density execution**: for probability-one loops with unbounded iteration counts, `density_matrix` evaluates the limit of the quantum instrument on the finite control graph. `plan.verify()` checks termination and compares the instrument on a complete operator basis; nonzero nontermination probability raises a diagnostic.
- **Tensor backends**: set `backend="torch"` or `backend="jax"` for runtime density evaluation and sampling (keep parameters as native tensors to differentiate density outputs).

For numeric parameter sweeps, `execute_batch(template, rows, backend="torch", shots=..., like=device_tensor)` or the JAX equivalent evaluates one shared exact instrument with batched parameter values. If a group exceeds the workspace budget, it is split into smaller groups. Results remain individual `ExecutionResult` objects with row-specific seeds (`seed + row_index`). The tensor path also accepts effectful circuits without loops, including channels, resets and mid-circuit measurement. It is an exact density/instrument method, not a sparse GPU trajectory simulator; GPU availability and memory still determine feasible widths. For differentiable tensor output use `density_matrix` or `expectations`, not the numeric result objects. NumPy expectation batches also share compatible dynamic density evolution.

Aer caches symbolic topology separately for expectations, pure statevector batches and terminal-measurement sampling batches when `parameter_batching=True`. Numeric rows can be supplied through `execute_batch` or `expectations_batch`. Statevector output restores each binding's global phase; samples remain independent even for repeated parameter rows. Dynamic or otherwise incompatible circuits keep the existing per-circuit path.

### Compiler fusion and graph lowering

`JITCompileConfig(max_fused_qubits=...)` accepts any positive integer. Blocks up to four wires use specialized index tables; larger blocks use general memory-checked fusion. The limit is optional fusion width, not a circuit width limit. `QuantumJITCompiler` still requires a unitary circuit.

`ZXGraph.from_circuit` accepts bound unitary circuits in the general built-in gate set, including one- and two-qubit custom unitary matrices (the latter via KAK synthesis). It lowers to the numeric ZX basis using the shared decomposition rules. Set `max_operations` to bound expansion. The graph represents unitary action up to global phase; unresolved symbolic angles, non-unitary effects and larger opaque matrices are not silently approximated.


## Import Python circuit builders

Pass `source="python"` to statically compile a bounded circuit-building Python function without executing arbitrary imports or host statements. Supply `source_options={"entrypoint": "build", "arguments": {"n": 2}}` to choose the function and concrete arguments. Supported constructs include explicit circuit constructors and scalar arithmetic plus finite `range` loops and Qiskit control contexts.

Qiskit gate and measurement operands support scalar indices and negative indexing plus slices and finite ranges of `qc.qubits` and `qc.clbits`. `qc.measure_all()` appends one classical bit per qubit. Pass `source_options={"max_register_bits": 1024}` on JSON IR or OpenQASM imports to cap declared register width (SDK imports derive their default cap from the active memory budget at 512 bytes per bit). You can also pass a trusted Python callable directly with `source="python"` to capture the circuit it returns while host I/O stays in your application.

## Finite loops with early exits

Finite Qiskit loops support nested `break_loop` and `continue_loop` nodes including exits inside typed predicates and grouped switch cases. Continuation lowering binds each exit to its nearest lexical loop while preserving loop parameters and global phases plus post-loop operations. Portable output emits atomic IR branches with zero scratch bits bounded by `max_operations` and `max_depth`. Runtime `while` loops retain a back edge in IR v6. Qiskit and OpenQASM 3 preserve nested measurements and feedback; Cirq exports atomic payloads when representable and emits diagnostics otherwise.

## Prepare once and bind many

```python
import openqml as oq

angle = oq.Parameter("angle")
circuit = oq.Circuit(2).h(0).ry(angle, 1).cx(0, 1)
plan = oq.plan_conversion(circuit, target="openqasm3")

for artifact in plan.iter_exports([{"angle": 0.1}, {"angle": 0.4}]):
    print(artifact.value)
```

`iter_exports` imports the source once and streams independent artifacts in input order; `export_many` collects them into a tuple. Both accept `max_bindings` (default `1024`). Every row must bind all remaining parameters to finite real scalars. Symbolic targets reuse prepared topology across rows while concrete-angle targets (such as OpenQASM 2 and PennyLane tapes) prepare from the bound source IR.

## Partial binding and parameter ownership

```python
import openqml as oq

a, b = oq.Parameter("input"), oq.Parameter("second angle")
circuit = oq.Circuit(1).ry(a + b, 0)
plan = oq.plan_conversion(circuit, target="openqasm3")
part = plan.bind({"input": 0.2}, partial=True)
result = part.bind({"second angle": 0.3}).export()
print(result.value)
```

Bindings always use source parameter names; internal OpenQASM aliases are exposed through `parameter_map`. Calling `.bind` returns a new immutable plan while leaving the original circuit and plan unchanged.

## Compatibility and verification

`plan.to_dict()` reports compatibility diagnostics and estimated circuit resources alongside required optional integrations. Incompatible exports raise `ConversionError` with locations and hints.

- `plan.verify(bindings, mode="roundtrip")` compares the source circuit against the exported artifact re-imported into OpenQML.
- `plan.verify(bindings, mode="native")` executes supported native artifacts directly.
- `plan.certify()` runs exact algebraic verification within configured resource limits.

Exact algebraic proofs derive their coefficient-size limit from the work,
term and memory budgets rather than a fixed integer bit width. Pass
`max_coefficient_bits` to impose a tighter limit and `max_memory_mb` to
bound the estimated algebra workspace. These options are available on
`prove_equivalence`, `plan.certify` and `compile_verified`.
A proof records the admitted coefficient width so that subsequent checks
can use the same policy. Very large integers use an exact hexadecimal
representation when decimal conversion is unavailable. The memory estimate
is an admission bound for the algebra, not an operating-system RSS limit.

Parameter-free expression subgraphs fold automatically at conversion boundaries while preserving source parameter names and global phase. See [compute policies](compute.md) and [runtime dispatch](runtime.md) for verification limits.

`semantic_diff` uses Pauli generator bounds for full-unitary equivalence,
including a bound on the combined error rather than checking each generator
against the unitary tolerance independently. Explicit Pauli observables retain
their coefficients. If the Pauli propagation cannot resolve the result,
the numerical comparison separates disconnected interaction components and
compares their normalized overlaps, including relative and global phase.
Idle wires require no dense operator storage. Set `max_memory_mb` and
`max_dense_work` to control the numerical fallback; insufficient resources
produce an inconclusive report rather than a fixed qubit-count rejection.

Call `openqml.interop_capabilities(target)` to inspect target support for mid-circuit measurements and dynamic control flow. Static deferred-measurement conversion requires a program without runtime classical bit writes. Unsupported host callbacks or control constructs raise `ConversionError` or `ValidationError`.

The gate-modifier and deferred-measurement lowerers support controlled
multi-qubit unitary operations, including custom matrices. Specialized
gate decompositions remain available; the generic path stores the exact
controlled local matrix in the IR, subject to the active memory budget.
A target without arbitrary-unitary support still requires decomposition into
its supported gate set. Dynamic matrix operands are validated and stored as
immutable unitary matrices. In the dynamic interpreter and deferred lowering,
classical bits begin at zero until measured or assigned.

## Hardware targets and canonicalization

Specify native gate sets explicitly when targeting hardware topologies:

- `BackendTarget.line(num_qubits, basis_gates=gates)`
- `BackendTarget.grid(rows, cols, basis_gates=gates)`
- `BackendTarget(name, num_qubits, coupling_edges, basis_gates)`
- `bridge.transpile_for_target(gates)`

The symbolic bridge requires `rz` together with either `sx` or both `rx` and `ry` (plus `cx` or `cz` for two-qubit circuits). Pass `basis_gates=gates` to `transpile_and_verify_across_frameworks` and pass an explicit `basis` sequence to `transpile_to_basis` and `canonicalize_circuit` as well as `verify_cross_framework_roundtrip`. Bind symbolic parameters with `circuit.bind(values)` before roundtrip verification.

Process fidelity factors across connected circuit components so idle wires and identical components skip dense matrices. If a component exceeds the memory budget, canonicalization still returns a circuit with `process_fidelity` unset while explicit verification raises `ResourceError`.

For numerical circuit equivalence, `CircuitEquivalenceChecker(max_memory_mb=...,
max_dense_work=..., n_probes=..., max_lightcone_work=..., max_lightcone_probes=...)`
controls dense SVD, randomized statevector screening, and local lightcone disproof.
Dense work is estimated as the cube of the component Hilbert-space dimension;
matrix, probe, and witness storage are checked separately. Lowering a budget can
select a different numerical method or raise `ResourceError`. Randomized screening
does not constitute an exact symbolic certificate; use `prove_equivalence` when
an algebraic proof is required.

Construct `BivariateBicycleCode(ell, m, a_terms, b_terms)` with explicit polynomial terms and pass measured assumptions to `estimate_eftqc_resources` through `EarlyFTQCProfile`.

## Approximate unitary verification

Use a process-infidelity tolerance when an optimization intentionally introduces
a small unitary error. This is separate from the exact algebraic
`compile_verified` contract.

```python
from openqml import Circuit
from openqml.interop import verify_approximate

original = Circuit(128).h(0).cx(0, 127).rz(0.2, 127)
candidate = Circuit(128).h(0).cx(0, 127).rz(0.201, 127)
report = verify_approximate(original, candidate, tolerance=1e-6)
print(report.status, report.lower_infidelity, report.upper_infidelity)
```

The verifier cancels common circuit ends, forms a unitary miter, and uses the
existing native 64-bit and multi-word Pauli kernels to obtain the generator
self-overlaps. Pure Clifford miters defer all generator actions to one packed
tableau pass. The maximum and sum of generator anticommutation masses bound
process infidelity, including the accumulated Hilbert-Schmidt truncation
allowance. An early lower-bound violation rejects the candidate. A completed
upper bound within tolerance accepts it; otherwise the result is inconclusive.
The procedure uses numerical arithmetic with a roundoff margin, not a formal
interval-arithmetic proof. It is not a bound on worst-case diamond distance.

Only bound, supported unitary gates are accepted. Circuits must use the same
logical wire ordering; undo routing permutations before comparing physical
circuits. Global phase is ignored. This implements the generator-bound idea
from [Tremba et al. (2026)](https://arxiv.org/abs/2612.13462).

## Keep repeated Trotter steps structured

`InverseCircuitDesigner.plan_trotter` stores one bound evolution step and its
repeat count. `plan.to_openqasm3()` writes a counted loop with the step's
global phase. The cost of emitting the program scales with the step size.
Use `plan.materialize(max_operations=...)` for a backend that requires flat
IR, or keep using `compile_trotter` for a circuit with adjacent second-order
rotations fused. The structured design follows the same separation of
control flow and gate bodies used in
[QuEra's structured circuit exchange](https://bloqade.quera.com/blog/bloqade-speaks-jeff/).
It exports OpenQASM 3.

### Exact circuit cutting

`UniversalHybridBridge.cut_and_evaluate` streams exact bipartition contractions
for scalar or batched parameter bindings and multiple Pauli observables. CX,
CZ and RZZ use the common six-term gate-cut decomposition. Other crossing
unitaries use an operator-Schmidt decomposition on the ordered local wire
groups. The latter contracts Hermitian linear maps, which need not be physical
quantum subcircuits: `sampling_overhead_gamma` is then `None` for that
parameter point. The separate `expansion_coefficient_l1` is a numerical
coefficient norm, not a hardware shot-overhead estimate.

Set `max_subcircuit_pairs` to bound the total exponential enumeration across
the batch, and `max_memory_mb` to bound partition workspace and matrix
factorizations. The number of cut terms depends on each local operator's
Schmidt rank; no singular-value threshold silently discards weak interactions.
Local readouts are reused across observables. Use `verify=False` to avoid
full-system verification. The exact reference and absolute error fields then
return `None`. The number of cuts is not capped separately. For hardware
subcircuit export and sampling, use `CircuitCutter` with its physical
decomposition support.

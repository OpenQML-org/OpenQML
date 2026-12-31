# Runtime dispatch

OpenQML's runtime connects circuits to local simulators and external hardware through one unified interface. Dispatch inspects circuit structure and available hardware so the same entry point selects the best eligible execution path.

Dense statevectors scale as `2^n` complex amplitudes and dense density matrices scale as `4^n` entries. For local readouts or structured circuits, sparse observables and tensor networks avoid allocating full dense states.

| Goal | Entry point |
| --- | --- |
| Pure-state complex amplitudes | `statevector(circuit, bindings=None)` |
| Density matrix after channels or measurements | `density_matrix(circuit, bindings=None)` |
| Measurement counts on full or selected wires | `sample(circuit, shots=1024, qubits=(0, 1))` |
| Expectation values of observables | `expectation` or `expectations` |

Run `python -m openqml doctor` to inspect local runtimes. Hardware reporting checks loaded PyTorch CUDA/ROCm, XPU and Metal interfaces in that order, without importing a framework solely to probe it. A verified presence report is not a capability guarantee for an individual kernel. For HQ-QID backend selection, see [Quantum AI backend options](quantum-ai.md#choose-a-backend).

## Sparse readouts on large registers

Specify only the wires you need when most of a register is idle. This example acts on two wires inside a `10^30`-qubit register without allocating a dense statevector:

```python
import openqml as oq

n = 10**30
circuit = oq.Circuit(n).ry(0.73, 0).cx(0, n - 1)
z = oq.SparsePauliString(n, {n - 1: "Z"})

print(oq.expectation(circuit, z))
print(oq.sample(circuit, shots=4096, qubits=(n - 1, 0), seed=42))
```

The expectation is approximately `0.74517` and sampling returns only `00` and `11` (the first character corresponds to the first wire in `qubits`). Pass `classical_bits` instead of `qubits` when a circuit already writes classical bits.

- **`oq.plan_readout(circuit, [z])`**: lists active source wires and gates in the backward light cone. For zero-initialized unitary circuits, adjoint differentiation handles disconnected components separately.
- **`oq.CrossFrameworkQNode`**: accepts sparse Pauli strings or sparse Hamiltonians. For parameter shape `(*batch, P)` and `M` readouts, `node(theta)` returns `(*batch, M)` and `node.vjp(theta, gradient)` returns `(*batch, P)` without materializing the Jacobian. Pass `param_names=qc.parameters` to preserve Qiskit parameter order. Construct the node before calling `torch.compile(node.torch_apply)`.
- **Certified MPS readouts**: call `oq.sim.certified_readout(circuit, [z], absolute_error=1e-10)` on low-entanglement circuits and inspect `values` and `absolute_error_bounds`. Strict mode raises `ResourceError` if a bound is missed.
- **Checkpoints**: `LayerSpec` stores sparse terms directly. Set `max_register_bits` when loading trusted checkpoints with large registers.

Actual cost scales with gates inside the causal cone and entanglement width. Returning a full statevector or full bitstring still scales with register size.

## CUDA simulator and Triton kernels

Install `openqml[gpu]` on Linux x86-64 with CUDA-enabled PyTorch and an NVIDIA GPU of compute capability 8.0 or newer.

- `execute(circuit, backend="gpu")` returns host results.
- `statevector(circuit, bindings, backend="torch")` with CUDA tensors (or a CUDA `like` tensor) keeps states and gradients on device.
- `CUDABackend(device="cuda:0", precision="float32")` pins a GPU and stores amplitudes in `complex64` (default is `float64`).

### Triton 3.4+ kernels

OpenQML implements core GPU kernels in Triton 3.4 or later supporting both `complex64` and `complex128`:

- **Statevector gates**: applies 1-wire to 3-wire matrices in one load/store pass per amplitude group using native strides and conjugation flags.
- **Gate-matrix backward**: reduces cotangent-amplitude products across spectator configurations and batch axes with deterministic two-stage device reduction for both eager backward and reversible sweeps.
- **Short-bond contractions**: contracts up to 3 shared binary indices directly from operand strides for output blocks of at least 128 elements (up to 24 open indices).
- **Diagonal phase fusion**: merges up to 16 consecutive phase gates into one state pass with tiled device-side angle gradient reduction.
- **Grouped Pauli readouts**: shares amplitude loads across up to 8 Pauli words with identical bit-flip masks and uses the Walsh transform for dense diagonal spectra.

The device kernels use signed 64-bit address arithmetic before multiplying program indices, tensor strides, or sparse offsets. Sparse inputs are checked for valid pointer ranges and matching dimensions. Diagonal phase coefficients with a singleton wire axis are broadcast in the kernel without a state-sized staging allocation; overlapping read/write buffers are copied before in-place updates. Single-qubit Kraus execution accepts arbitrary nonempty operator lists using a bounded-code loop. Offline CUDA compilation and interpreter-based numerical tests complement, but do not replace, physical accelerator testing.

Wider gates and higher-order derivatives fall back to native PyTorch tensor kernels (JAX uses XLA). Inspect active kernel candidates with `CUDABackend.execution_info()`. See [Triton supported devices](https://github.com/triton-lang/triton#compatibility).

### Batched GPU transfers and cuStateVec

Readout and sampling sweeps pack occurrence parameters into one contiguous buffer per GPU chunk rather than transferring rotations individually. Validation tolerances never silently relax in `float32`; configure task tolerances explicitly via `ComputePolicy`.

For [NVIDIA cuStateVec](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/index.html), pass `backend="cuquantum"` or a `CuQuantumBackend` instance:

- CUDA 12: `pip install 'openqml[cuquantum]'`
- CUDA 13: `pip install 'openqml[cuquantum-cu13]'`

Statevector batches share in-place SDK calls on the active PyTorch CUDA stream. Density circuits use OpenQML's native tensor path. Use `backend="torch"` with CUDA tensors when you need differentiable execution.

### Compiled CUDA readouts

`CUDABackend(compile_mode="reduce-overhead", device="cuda:0")` compiles admitted Pauli readout plans through TorchInductor with CUDA Graphs (`compile_mode="default"` uses Inductor without CUDA Graphs; omitting it runs eager GPU code).

Each backend instance caches up to 8 compiled callables keyed by plan and compute policy with per-entry locking so concurrent readers never observe overwritten graph buffers. Call `clear_cache()` to release cached plans. CUDA Graph allocator pools belong to PyTorch outside OpenQML's primal admission cap. See [Torch compiler modes](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) and [CUDA Graph constraints](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs).

## Shared dispatch and device selection

Local engines share `ComputeKernel` for arrays and workspace admission; configure global policies with `configure_compute` before building models. See [Shared compute kernel](compute.md).

Numeric dispatch defaults to `CostAwareBackend`:

1. Filter backends by circuit capabilities and memory admission.
2. Rank remaining candidates on a Pareto frontier across three metrics:
   - Predicted wall-clock runtime
   - Quoted execution price
   - Estimated readout error
3. Break exact ties in hardware order (`QPU` -> `GPU` -> `CPU`).

Without explicit profiles, unconstrained local runs pick GPU then CPU while excluding unquoted QPUs. Inspect the planned route without running any job via `get_backend("auto").plan(circuit)`. Use `PriorityBackend()` for strict first-compatible `QPU` -> `GPU` -> `CPU` selection.

## Cost-aware training

`configure_runtime(policy=policy, workload=workload, profiles=profiles, ledger=ledger)` installs a process-local scheduling policy and returns a scheduler usable as an explicit `backend`. Profiles map backend names to `ExecutionProfile` objects or callbacks receiving a `SchedulingRequest` so quotes can reflect transpiled depth and live calibration.

| Configuration field | Purpose |
| --- | --- |
| `TrainingWorkload.batch_size` and `steps` | Circuit rows per sequential optimizer step and total step count |
| `gradient_evaluations` | Shifted circuits per row (`parameter_shift(circuit, observables)` counts occurrences) |
| `native_gradient_evaluations` | Native forward/backward cost forecast for framework layers |
| `native_devices` | Devices with native autodiff (other devices incur parameter-shift work) |
| `submission_batch_size` | Client row-chunking cap combined with provider batch limits |
| `microbatch_size` and `gradient_chunk_size` | Sequential microbatch count and shifted-row submission chunks |
| `joint_primal_gradient` | Packs primal and shifted rows into one phase for eager linearization |
| `classical_seconds_per_step` and `classical_cost_per_step` | Classical encoder and optimizer overhead per step |
| `ExecutionProfile` | Backend queue latency and pricing with shot timing and noise parameters |
| `SchedulingPolicy` | Hard limits and objective weights for scheduling decisions |

Key scheduling contracts:

- **Sequential dependencies**: optimizer steps and microbatches remain sequential. Forward and backward phases run sequentially unless `joint_primal_gradient=True` (see [hybrid training](hybrid-training.md)).
- **Shot and error model**: normalized readout error uses `RMSE^2 = bias^2 + variance / shots` scaled by observable norms. When a provider supports `with_shots`, the scheduler selects the smallest admissible shot count and rejects noise floors that shots cannot repair.
- **Calibration heuristic**: `CalibrationModel` estimates gate/readout success and optional T1/T2 decay from a compiled physical circuit as a ranking heuristic (missing calibrations fail explicitly).
- **Adaptive wall-time tracking**: recent completed numeric calls refine future wall-time forecasts within the same topology class without submitting extra calibration jobs.
- **Budget reservations**: `BudgetLedger` atomically reserves quoted spend before numeric submissions (failed runs keep their reservation and never auto-resubmit). These are forecast reservations rather than reconciled cloud invoices.

Whole-network scheduling retains the nondominated partial schedules after
each stage, merging identical time, cost and error forecasts. It uses the
active memory budget rather than a fixed beam width. Pass `max_states` to
require a smaller frontier; exceeding it raises a resource error rather
than returning a potentially infeasible schedule.

Scheduling draws on [Qonductor](https://arxiv.org/abs/2408.04312) and [Qurator](https://arxiv.org/abs/2604.05505) using direct finite Pareto enumeration with augmented Chebyshev scoring.

## Backend registration and memory limits

`register_qpu_backend` wraps a caller-initialized provider with an explicit availability flag or zero-argument callback. Registration never discovers credentials or contacts hardware. QPU samplers serve counts; estimators serve expectations; neither returns dense statevectors or density matrices.

- Pass `CostAwareBackend(require_exact=True)` to require explicit `exact_expectations` support.
- Pin `backend="numpy"` or `backend="cpu"` for exact local floating-point readouts.
- Selection completes before submission; errors from a chosen provider propagate without silently retrying on another device.

| Target | Primary execution paths |
| --- | --- |
| QPU | Qiskit V2 parameter-vectorized Estimator and Sampler PUBs with layout-aware observables |
| GPU | Lazy PyTorch CUDA backend with symbolic Pauli plans and native dense or terminal sampling |
| CPU | Packed Clifford stabilizer simulator with MPS and fused statevector engines |

### Stabilizer sampling and memory admission

On CPU, `sample(circuit)` automatically uses the core stabilizer simulator for Clifford circuits (select it explicitly via `backend="stabilizer"`, or use optional Qiskit Aer via `aer-stabilizer`). It packs up to 64 shots per machine word and evaluates Pauli expectations directly. When a Clifford circuit exceeds dense memory limits in `execute(circuit, shots=1024)`, it returns stabilizer counts with `probabilities=None`.

For large terminal measurements, Rust reduces packed Pauli rows to an affine
outcome map. It samples that map in parallel 64-shot tiles using eight-bit
parity tables. The random stream and bitstring order match the NumPy path for
the same seed and memory budget.

There is no fixed 24-qubit cap. A `complex128` statevector needs `16 * 2**n` bytes and dense admission reserves four buffers (`64 * 2**n` bytes per batch row):

- 24 qubits: 1 GiB working budget
- 25 qubits: 2 GiB working budget
- 30 qubits: 64 GiB working budget

Use `ExecutionOptions.for_statevector(budget)` to derive the width cap for a given memory limit. Provider batching follows the [Qiskit V2 primitives contract](https://quantum.cloud.ibm.com/docs/en/api/qiskit/primitives) and [BitArray semantics](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.primitives.BitArray).

### qLDPC decoding

`BPOSDDecoder` uses Rust for belief propagation when the native library is
available. The decoder streams check-to-variable and variable-to-check
messages over a CSR Tanner graph and reuses scratch space for each worker.
`decode_batch` distributes independent syndromes across available CPU workers.
Both `bp_method="min_sum"` and `bp_method="sum_product"` support irregular
check degrees. The NumPy fallback groups actual Tanner incidences by node degree without padding, and tiles syndromes by the available workspace. CSS syndrome evaluation uses the same degree-grouped layout when its gather cost is smaller than a packed GF(2) sweep. The decoder runs ordered statistics decoding upon BP failure.
Set `workers=1` to cap the Rust sweeps at one worker, or select
`backend="python"` to use the NumPy implementation.

To use memory-assisted relay sweeps, supply `relay_memory` as either a
sequence of per-leg strengths or an array of shape `(legs, faults)`.
`relay_iterations` sets each leg's iteration budget (each defaults to
`max_iter` when omitted); `relay_solutions` sets the number of syndrome-valid candidates to
collect before stopping. Each leg resets Tanner edge messages to the channel
prior while passing the previous marginal vector to the memory-bias update.
The decoder selects the valid candidate of least original prior cost; if
none is found, ordered statistics decoding remains available. The update
follows the memory-assisted BP construction in
[Relay-BP](https://arxiv.org/abs/2506.01779). Strength schedules and stopping
budgets belong to the caller, not to a particular code family. The default
without a schedule retains ordinary BP.

For an order-zero localized fallback, set `osd_method="lsd_0"` with
`osd_order=0`. After BP or relay sweeps fail, the decoder grows detector
clusters in posterior-reliability order, merges intersecting regions and
maintains a sparse GF(2) column basis with fault witnesses. This serial
variant of [localized statistics decoding](https://arxiv.org/abs/2406.18655)
uses the Rust implementation when available, with a Python fallback for
portable installations. The decoder independently checks the returned
syndrome; `used_lsd` distinguishes this path from `used_osd`. The memory
policy admits graph storage and elimination fill. It is not a minimum-weight
guarantee or the parallel on-the-fly factorization implementation in the paper.

For independent binary faults with known logical effects, supply
`logical_observables=L` alongside the detector matrix `H`. Both matrices
must have one column per fault (for a CSS X-error decoder, use `code.hz`
and `code.lz`, respectively). The decoder merges columns only when both
their detector and logical effects are identical (and, in relay mode,
when their memory schedules agree). The parity prior is
computed from the original independent fault probabilities, and the
reduced Tanner graph is passed to the same Rust or NumPy BP kernel.
Results retain the original fault dimension; the correction is a
conditional maximum-likelihood representative of the selected parities,
and BP posterior LLRs are mapped back to individual fault marginals.
Without the observable matrix, no such merging is performed. This is an
exact reduction of the fault distribution, not an exact logical-class
decoder, nor does it apply to correlated faults.


## Physical noise and error mitigation

OpenQML IR supports built-in noise channels alongside resets and classical feedback:

- `amplitude_damping(p, q)` and `phase_damping(p, q)`
- `depolarizing(p, q)`
- `bit_flip(p, q)` and `phase_flip(p, q)`
- `channel(kraus, *qubits)` (must be completely positive and trace preserving)

Density execution propagates these channels directly. The default classical record capacity follows the memory budget, including separate admission for quantum state buffers and sparse record keys. Set `max_branches` to impose an explicit record-count limit. Aer and Cirq integrations also accept their native noise models.

### Readout mitigation and zero-noise extrapolation

- **`ReadoutMitigation(assignment)`**: accepts `(n, 2, 2)` assignment matrices in `A[wire, measured, prepared]` order (or build via `ReadoutMitigation.from_counts(prepared_zero, prepared_one)`). `.estimate(counts, observables)` corrects I/Z Pauli strings and Hamiltonians directly without forming a `2**n` inverse matrix. Calibration assumes independent readout and trusted state preparation.
- **`zero_noise_extrapolate(scales, values, order=1, standard_errors=None, covariance=None)`**: fits a scaled Chebyshev polynomial to caller-supplied observations and extrapolates to zero noise following [Temme, Bravyi and Gambetta](https://arxiv.org/abs/1612.02058). It neither folds gates nor submits extra jobs and reports `sampling_overhead` as the squared L1 weight norm.

For a variational template, `mitigate_zne_batch(template, observable, executor, rows, batch_size=32)` folds symbolic unitary operations once. Each group sends bound circuits to the executor and extrapolates each row independently, retaining effective scales, uncertainty and unmitigated values. A shared local-random folding seed keeps the selected gate positions fixed across parameter rows. Reset and mid-circuit measurement remain excluded from unitary folding because their inverse is not a unitary operation.

Grouped measurement samples only the support of each basis by default.
Use `trim_measurements=False` for a full-register measurement. Pass
`measured_qubits=(129, 3)` to `ReadoutMitigation.estimate` when the two
positions in each count key follow that order. The calibration and observable
continue to refer to the original wires. M3 selects its reduced system or
matrix-free tiles using `max_memory_mb`.

### Shaded lightcone PEC

Pass `bias_tolerance` to `mitigate_pec` to spend an absolute bias budget on
partial cancellation of calibrated Pauli noise. With
`SparsePauliLindbladModel(operation_rates=...)`, keys are zero-based
operation indices. Each value is a sequence of `SparsePauliString`
generators with nonnegative rates as coefficients. The executor must
implement those channels on the original gates and apply sampled recovery
Paulis without additional noise. Unlisted operations have zero modeled
rate when an explicit map is supplied.

```python
import math

from openqml import (
    Circuit,
    NoisyDensityExecutor,
    PauliString,
    SparsePauliLindbladModel,
    mitigate_pec,
)

circuit = Circuit(2).h(0).cx(0, 1)
single, pair = 0.002, 0.010
executor = NoisyDensityExecutor(single_qubit_error=single, two_qubit_error=pair)
model = SparsePauliLindbladModel(
    single_qubit_rates=(-math.log1p(-single) / 4,) * 3,
    two_qubit_rate=-math.log1p(-pair) / 4,
)
result = mitigate_pec(circuit, PauliString("ZZ"), executor, model, bias_tolerance=0.01, seed=17)
print(result.diagnostics["bias_bound"], result.sampling_overhead)
```

The implementation uses the ideal suffix commutator bound from
[Eddins, Tran and Rall](https://arxiv.org/abs/2409.04401). Terms dropped
to satisfy `slc_max_terms` contribute to the bound. If a gate or
`slc_max_work` prevents further propagation, earlier channels use a
conservative causal support bound. The reported bias applies to the
supplied noise model. The Monte Carlo standard error is reported separately.

### Grouped zero-noise extrapolation

`mitigate_zne_grouped` accepts a mapping of names to Pauli observables or
Hamiltonians. Use a single `folding` strategy or specify one for each group.
The result reports each estimate separately. `aggregate_weights` selects
the components of a total while retaining the other observables as
diagnostics. With `reference_values`, it reports signed bias and the sum of
absolute component biases, so opposing errors in the total are visible.
Shots are per folded circuit per group, and the reported aggregate standard
error is conservative when correlations are unknown. See
[Shen and Zhao](https://arxiv.org/abs/2612.41114).

### IBM Runtime primitives

Initialize your Qiskit Runtime primitive and ISA pass manager with your own credentials (`pip install 'openqml[qiskit]' qiskit-ibm-runtime`):

```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService
import openqml as oq

service = QiskitRuntimeService()  # Uses your saved account configuration.
hardware = service.backend("YOUR_BACKEND_NAME")
primitive = EstimatorV2(mode=hardware, options={"resilience_level": 2})
backend = oq.QiskitEstimatorBackend(
    primitive,
    pass_manager=generate_preset_pass_manager(backend=hardware, optimization_level=1),
    mitigated=True,
)
```

IBM's [noise-management guide](https://quantum.cloud.ibm.com/docs/en/guides/estimator-noise-management) documents resilience level 2 (TREX readout mitigation with ZNE and gate twirling). Setting `mitigated=True` permits finite statistical estimates outside physical spectral bounds while preserving dtype and shape validation.

## Async submission and job recovery

- `QiskitEstimatorBackend.submit_expectations(bound_circuits, observables)` and `QiskitSamplerBackend.submit_samples(bound_circuits, shots)` return a pending handle immediately after one V2 submission.
- Call `handle.to_dict()` to persist the job receipt before polling and `handle.result()` to block and validate results. Concurrent readers share one decoded result without re-submitting.
- Use `runtime_context(backend=backend)` or `runtime_context(policy=policy, profiles=profiles)` to scope automatic scheduling inside a thread or async task without mutating global state.
- `RecoveryPolicy` bounds retrieval retries with backoff on transient wait timeouts without re-submitting existing jobs (terminal errors never auto-retry).
- Call `BackendJobError.resume()` to retry a retained job or `recover_job(receipt, loader)` to recover by job ID. Chunked failures retain completed chunks so resumption finishes only the missing chunks.
- Registered QPUs use a concurrent circuit breaker that pauses new submissions after repeated transient failures and admits one probe after cooldown.

## Platform note: PyTorch on Intel macOS

On Intel macOS, `openqml[torch]` pins available PyTorch 2.2 wheels with NumPy 1.x while other platforms use PyTorch 2.4.1 or later. The core `openqml` package supports NumPy 2 on Intel macOS. Verify your bridge with:

```sh
python -m openqml doctor --extra torch --check-imports
```

## Exact IQP expectations

`auto_simulate` recognizes bound Hadamard and parity-phase circuits and can
evaluate them with `EngineKind.IQP_FWHT`. CNOT ladders reduce to parity masks.
Equal masks share one phase coefficient, including masks spanning several
wires. A final linear CNOT frame is absorbed into the Pauli readouts.

The simulator finds independent parity coordinates over GF(2). When the
phase polynomial has rank `r` below its active width, it evaluates Pauli
correlations using Walsh–Hadamard transforms on `2**r` entries instead of a
full statevector. Each correlation requires at most `O(r 2**r)` arithmetic,
plus the sparse parity and readout metadata. Full-rank polynomials retain
the full Walsh state path. The router checks the actual parity workspace and
metadata against the configured memory budget, and reports the active width
and phase rank separately. The native Rust library builds complex phases
in parallel on large workspaces.
The transform is exact up to floating-point roundoff and has no MPS truncation
error. See the [IQP contraction study](https://arxiv.org/abs/2612.32103).

## Adaptive simulator routing and batches

The unified simulator considers all compatible engines and ranks feasible
non-tableau routes by their estimated work. A statevector route is not discarded
at a fixed register width; the effective compute-policy memory budget and any
explicit `sv_max_qubits` constraint govern admission.

For the fused CPU route, `RouterConfig(fusion_max_qubits=...)` requests a maximum
block width. The actual width is reduced when the circuit or local matrix
workspace is smaller. MPS can route nonadjacent unitary gates of arbitrary arity subject to local matrix and bond workspace, and Pauli
propagation can traverse deeper circuits and higher-weight Pauli words. The
`mps_max_bandwidth`, `mps_max_bond_dim`, `pp_max_2q_depth`, and
`pp_max_weight` options are optional limits when a workload requires them.
With a circuit and observables, the router estimates the actual routed tensor
shapes, including sparse readout cones and multi-wire gates. Without the circuit,
the profile uses a conservative shape bound. The router prefers an exact MPS
plan if it fits and considers a memory-admitted truncated plan only when a
nonzero error target permits it. Bond and term budgets still bound the
approximation, and the report includes its error estimate.

The CPU `HPCBatchSimulator` also accepts any positive
`HPCBatchConfig.max_fused_qubits`. Native specialized kernels handle small
blocks, with the general local-matrix contraction used for larger blocks.
Execution chunks are sized against the modeled state, matrix, result and
readout workspace, and an explicit `chunk_size` is an additional upper bound.
When a returned dense array cannot fit, the simulator raises `ResourceError`
rather than attempting an oversized allocation.

## Extended-stabilizer execution

The extended-stabilizer route uses the estimated Pauli branch workspace and
active gate wires instead of preset minimum circuit width or maximum
non-Clifford count. Explicit `ext_stab_min_qubits` and
`ext_stab_max_non_clifford` remain optional policy limits. The branch
bound is conservative; actual merged branch counts depend on the circuit
and observable.

`ExtendedStabilizerPlan.sample` draws independent computational-basis samples
using a mixture of shifted stabilizer supports and rejection correction for
interference. It does not require chain warmup or thinning. Existing
`burn_in` and `thin` arguments are deprecated; use `max_proposals` to bound
sampling work. If that budget is exhausted, the call raises an error rather
than returning partial or biased counts. As with other numerical simulators,
results are subject to floating-point arithmetic and resource limits.

## Shape-only route admission

When a workload is described by gate names and multiplicities rather than
concrete circuit objects, the router can preflight the decomposition and dense
memory budget directly. No parameters, state vectors, or gates need to be
materialized.

```python
from openqml.sim import RouterConfig, UnifiedSimRouter

router = UnifiedSimRouter(RouterConfig(max_memory_mb=256))
estimate = router.preflight_abstract(
    128,
    {"swap": 100_000, "rzz": 800},
    target_costs={"cx": 4, "cz": 1, "h": 1, "rz": 1},
    max_operations=1_000_000,
)
print(estimate.gate_counts, estimate.weighted_cost)
print(estimate.statevector_fits, estimate.density_fits)
```

The graph selects the least weighted local decomposition among known identities.
The estimate does not infer circuit depth, connectivity, parameter-dependent
simplifications, or a suitable sparse execution route from counts alone.
The memory checks reserve four complex128 state buffers per batch row and exclude
actual backend workspace and differentiation. The implementation is independent
of the [PennyLane 2.0 abstract decomposition design](https://pennylane.ai/blog/2026/12/pennylane2-release-2.0.0b1).

## Temporally correlated Pauli noise

A quasistatic source is a binary latent variable drawn once for the complete
circuit. Conditional on activation, each matching gate is followed by its
sparse Pauli-Lindblad channels. One- and two-wire sources can be combined without
constructing a superoperator for the entire register.

```python
from openqml import Circuit, PauliString
from openqml.sim import PauliFluctuator, QuasistaticPauliModel

noise = QuasistaticPauliModel(
    [
        PauliFluctuator((0,), (("X", 0.02), ("Z", 0.01)), 0.15),
        PauliFluctuator((0, 1), (("ZZ", 0.03),), 0.08),
    ]
)
circuit = Circuit(2).h(0).cx(0, 1).cx(0, 1).h(0)
rho = noise.density(circuit)
result = noise.mitigate_expectation(circuit, PauliString("ZI"), seed=17)
print(result.value, result.std_error, result.sampling_overhead)
```

Density execution averages over the independent latent configurations; use
`density(circuit, samples=128, seed=17)` for sampled configurations if the exact
mixture exceeds its configuration budget. Set `backend` and `like` to use the
existing native tensor density path. Each source applies to gates
containing its wires, not a hardware timing layer.

History-level probabilistic error cancellation draws one geometric Neumann
order per source and shares that order across its entire correction history.
Always-active sources use ordinary factorized Pauli cancellation. Nontrivial
fluctuators require activation probability below one half; sampling overhead
is bounded before any correction is drawn. This implements the positive-rate
gate-local specialization of [Brillant et al. (2026)](https://arxiv.org/abs/2612.25327).
It does not learn hardware parameters or implement importance-weight averaging
over histories. The density evaluator uses exact conditional readout; the
reported standard error is from sampled correction histories, not physical shots.

## Sparse Pauli dynamics and sampling

`PauliLindbladPlan` estimates a Pauli observable for a supplied Pauli
Hamiltonian with local Pauli jump channels. Wire and axis rates are the
coefficients of `P rho P - rho`. It propagates signed Pauli words using
continuous-time jumps and keeps no density matrix. The plan checks the local
diagonal-dominance criterion before sampling. When the criterion holds,
trajectory weights have magnitude one. Other runs have an explicit weight
bound and can raise if the requested budget is too small. The plan uses
the same optimized parity-frame rates on each row. It can tighten the
global bound by inspecting the observable's reachable orbit, up to
an optional `max_orbit_states` limit or the available memory. Sparse models
and readouts use compact active wire coordinates, regardless of declared
register width. Orbit and sensitivity graph sizes are governed by the compute
memory policy, with optional user-provided orbit, memory, and work limits.
The result reports the Monte Carlo standard error and the number of jumps. A caller can supply an
initial Pauli expectation function for an initial state other than all-zero.

```python
from openqml import Hamiltonian, PauliString
from openqml.sim import PauliLindbladPlan

plan = PauliLindbladPlan(Hamiltonian((PauliString("X", 0.3),)), {(0, "X"): 0.5})
estimate = plan.estimate(PauliString("Y"), 0.7, samples=12000, seed=19)
print(estimate.value, estimate.standard_error, estimate.backend, estimate.workers)
```

OpenQML wheels include a Rust kernel for the trajectory loop. The default
`backend="auto"` can select it when the complete reachable orbit fits the
orbit and memory budgets. Use `backend="python"` to sample on demand or
`backend="rust"` to require the compiled kernel for a nontrivial evolution.
Rust builds and retains the most recently used closed orbit for each plan.
Repeated runs may change the seed, time, or initial expectation without
rebuilding that orbit. Wide branching rows use constant-time alias sampling.
CPU workers take independent shards as they become available. Pass `workers`
to limit concurrency. The seed and reduction order are independent of the
number of workers. For large sample counts, select `backend="triton"` or pass
a CUDA device such as `device="cuda:0"` with `openqml[gpu]`. Triton uploads
the CSR graph from the same cached Rust orbit when available; otherwise it
uses the Python graph builder. Both compiled backends evaluate a supplied
initial expectation once per reachable word.
Pin the release, backend, and seed when comparing individual sample streams.

The scope is the local Pauli jump specialization of
[Slezak et al.](https://arxiv.org/abs/2612.30780).
Amplitude damping and general nonunital generators require other solvers.

Use `PauliLindbladPlan.value_and_jvp` for a deterministic directional derivative
when the reachable Pauli graph fits the memory and work budgets. Pass a Pauli
Hamiltonian direction, signed local jump rate tangents, an evolution-time
tangent, or any combination of the three. The planner closes the primal orbit
and the orbit after one tangent insertion. Rust builds the packed graph when
available, and a sparse exponential action yields the expectation and derivative.

```python
from openqml import Hamiltonian, PauliString
from openqml.sim import PauliLindbladPlan

plan = PauliLindbladPlan(Hamiltonian((PauliString("X", 0.3),)), {(0, "X"): 0.5})
direction = Hamiltonian((PauliString("X"),))
result = plan.value_and_jvp(PauliString("Y"), 0.7, hamiltonian_tangent=direction)
print(result.value, result.jvp, result.orbit_states)
```

## Symmetry-aware matrix product states

Pass `initial_basis` in original wire order to `symmetry_mps_readout`.
With `symmetry="u1"` the circuit conserves the number of ones. With
`symmetry="z2"` it conserves parity. The simulator stores only allowed charge
blocks, retains the largest Schmidt weights across all blocks at each split,
and reports trace-distance and observable error bounds. The returned sector
dimensions follow `simulated_wires` after routing.

```python
from openqml import Circuit, PauliString, symmetry_mps_readout

circuit = Circuit(3).iswap(0, 2).rz(0.41, 2)
result = symmetry_mps_readout(circuit, PauliString("IIZ"), initial_basis="100")
print(result.values, result.bond_sectors)
```

`MPSBackend(device="cuda")` accepts the same bound circuits and Pauli
observables as the CPU backend. Compatible circuits share batched contraction,
canonical QR sweeps, and bounded-rank SVD on the device. Readout returns the
Schmidt loss and trace-distance bounds alongside expectation values. The
batched device path retains the maximum allowed rank at each split to keep
tensor shapes independent of individual states.

Set `cuda_truncation="randomized"` to use a batched range finder on eligible
truncated splits. It factorizes a smaller matrix and computes the Frobenius
residual of the retained approximation directly. The residual enters the
trace-distance bound. `cuda_truncation="svd"` remains the default.

## Sparse Z-basis sampling

`PauliZSamplingPlan` prepares conditional tables from diagonal Pauli moments
using OpenQML's propagation and Walsh–Hadamard kernels. Pass a bound unitary
circuit and optional ordered readout wires. With full contexts, independent
circuit components factor exactly. With `context_size`, the plan conditions
on at most that many earlier measured wires in each component. A context can
be too short even when every moment is computed exactly. Inspect
`discarded_context` and `truncation_tv_bound`: the latter bounds propagation
truncation relative to the same exact contexts, excluding the effect of
shortening them. `draw(shots, seed=...)` returns a two-dimensional bit array.
The Rust backend prepares many moments per compiled circuit and distributes
independent draws over the CPUs available to the process. Use
`draw(shots, seed=..., workers=1)` to run the same Rust sample stream on one
worker. Seeded streams are specific to each backend.
See [Minervini et al.](https://arxiv.org/abs/2612.06260).

`PauliPropagationPlan` compacts active wires for every backend without
allocating masks indexed by the declared register width. Its default
execution is exact up to floating-point precision: support capacity follows
the circuit, observable and memory budget rather than a fixed term or
Pauli-weight ceiling. Exact execution raises a resource error if that
capacity is exhausted. Pass `tau`, `w_max` or `max_terms` explicitly to
allow truncation; both operator and Hilbert–Schmidt error bounds are reported.
Use `max_memory_mb` to control workspace and `backend="rust"`,
`backend="c99"` or `backend="python"` to select a CPU implementation.

## Sparse bitstring subspaces

Call `openqml.sim.select_bitstring_subspace` with a Pauli `Hamiltonian` or
`SparseHamiltonian`, an iterable of computational-basis seed integers,
`imaginary_time`, and `max_basis_states`. The solver ranks reachable
neighbors using two-state imaginary-time transition weights, as in
[Rosanowski et al.](https://arxiv.org/abs/2612.37793). It diagonalizes the
resulting sparse projected Hamiltonian and reports the Ritz energy,
coefficients, and residual against the unprojected operator. The highest bit
of each integer represents qubit zero. A diagonal Hamiltonian has no
off-diagonal edges to explore, so the seed list determines its search space.
The Rust backend keeps reachable bitstrings and frontier entries in packed
storage, and SciPy solves the projected eigenproblem. Set `backend="rust"`
or `backend="python"` to select a specific projection implementation.

## Fixed particle-number simulation

`SymmetrySubspaceSimulator` evolves a circuit in its fixed Hamming-weight
sector of dimension `C(n, k)`, where `k` is the number of initially occupied
qubits. It accepts bound unitary gates of any local width if their matrices
preserve particle number within the configured numerical tolerance. Common
diagonal and two-wire gates use specialized paths; other gates act on
particle-number blocks in their original wire order. The basis uses packed
words for wide registers and ranks holes instead of particles near full
occupation.

`SubspaceSimConfig(max_memory_mb=...)` bounds the modeled numerical
workspace, including the sector basis, gate matrices and readout. Larger
Hamiltonians can be evaluated term by term when the fused readout would
exceed that budget. Set `max_subspace_dim` or `max_qubits` only if an additional
explicit limit is needed. The full dimension is an exact Python integer;
the floating-point compression ratio is infinite when it cannot be represented.

`CheckpointStatevectorSimulator.adjoint_vjp_checkpointed` similarly sizes
batch chunks using the configured memory budget and the checkpoint segment
length. It preserves the gradient's original row order and rejects requests
that cannot fit even one row of working state.

Local-Hamiltonian MPS evolution accepts a sequence of adjacent-bond matrices
or a mapping from ordered wire tuples to Hermitian matrices. For example,
`mps_tebd_evolve(sites, {(3, 0, 2): h_three, (1,): h_one}, dt=0.1)`
uses the actual local dimensions and symmetric disjoint Trotter layers,
routing nonadjacent wires and restoring logical order. No bond dimension is
imposed by default. Truncation follows the requested discarded-weight
tolerance; explicit bond and memory limits remain available. Imaginary-time
evolution normalizes the state, and the returned loss accounts for routed
splits, not the Trotter discretization error.

### Noisy trajectories

`NoiseModel(default_by_arity={...})` configures quantum channels by positive gate arity, including gates on three or more wires. Explicit gate overrides take precedence, followed by the arity mapping and the existing one- and two-wire defaults. Single-wire channels are applied to each wire of a multi-wire gate; a joint custom Kraus channel must match that gate's full dimension. Kraus operators are copied and validated for completeness when creating the channel.

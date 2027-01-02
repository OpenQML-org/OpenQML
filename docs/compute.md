# Shared compute kernel

`ComputeKernel` is OpenQML's shared numerical execution layer. Circuit simulation and hybrid training use it alongside quantitative finance and interoperability checks so each module relies on one consistent set of primitives rather than maintaining separate stacks.

When inputs are PyTorch or JAX tensors, supported operations preserve device placement and autograd context. Native C99 CPU extensions and optional CUDA kernels accelerate dense workloads while portable NumPy and SciPy paths remain available everywhere.

| Workload | Shared services |
| --- | --- |
| Statevectors and quantum channels | Native arrays with local GEMMs plus finite-domain and memory checks |
| Tensor networks and tensor trains | Shape-specialized GEMMs with cached NumPy contraction paths and SVD |
| Hybrid neural networks | Native contractions and projections with workspace admission |
| Quantitative finance | Native factor contractions and linear solves with memory admission |
| Cross-framework interoperability | Unitary and Kraus checks backed by the same simulation primitives |
| Runtime providers | Shared workspace options with state and expectation validation |

## Execution principles

The internal representation follows the requested output:

- **Dense unitary statevectors**: apply each local gate directly to the target tensor axes of a `2^n` amplitude vector without materializing a full `2^n x 2^n` matrix.
- **Density matrices**: represent mixed states with `4^n` entries and apply channels through local Kraus operations. General dense representations still scale exponentially in qubit count.
- **Causal cones and sparse Pauli propagation**: restrict execution to gates inside the causal cone of requested observables or evolve observables backward through adjoint operations. Cost scales with the number of generated Pauli terms.
- **Matrix-product states (MPS)**: represent pure states with local tensors and bond indices. Memory scales with bond ranks governed by entanglement.

No single representation guarantees efficient simulation for every circuit. The compute planner tracks intermediate arrays and workspace limits while selecting the differentiation path for the active state representation and framework.

## Dense quantum AI kernels

HQ-QID dispatches batches of small `complex128` matrices to OpenQML's C99 CPU extension or Triton CUDA kernel. These matrix-product kernels accelerate:

- Kraus-channel evolution
- Polar factors in Stiefel updates
- SU(4) encoding
- Matrix square roots and Bures-Wasserstein distances

Dedicated overlap kernels assemble Gram matrices for active learning and pure-state SLD-QFIM. SVD and eigendecompositions run through NumPy on CPU and PyTorch on CUDA. The CPU also prepares seeded studies and runs SU(8) training sweeps. The portable NumPy backend remains available through the same API. See [Quantum AI backend options](quantum-ai.md#choose-a-backend).

## Circuit construction and execution lowering

`Circuit.append` validates each new operation and shares immutable prefix chunks so appending performs bounded work independent of total circuit length. The public `.operations` tuple materializes on first read. Forks and serialization (JSON and pickle) preserve value semantics. Cache accounting visits shared expression nodes once without recursive expansion on deep parameter graphs.

### Eager gate fusion

The eager fusion planner tracks wire dependencies inside 64-gate windows:

- Ready gates that fit the current one-wire or two-wire operator merge while preserving relative order on shared wires.
- Barriers and wider gates close the current window.
- Interleaved independent gate sequences share statevector traversals.
- Fixed matrix products cache once in the bounded metadata cache without storing tensors or parameter values.
- Parameter-dependent products run as native differentiable matrix operations on the active device.

PyTorch graph capture uses source-order grouping and builds immutable instructions without cache locks or NumPy calls so TorchInductor handles constant folding. JAX stages the same operations through XLA. Registers below three qubits (and larger registers where local matrix work outweighs state size) stay on the unfused path. This is a conservative structural heuristic rather than a hardware autotuner.

Fusion falls back to individual gates whenever temporary matrices exceed the workspace limit. Checkpointed backward recomputes the same native fused segments while preserving framework JVP and VJP semantics. Pass `fusion=False` to `statevector(circuit, fusion=False)` to disable fusion on every local backend. External providers keep their own optimization passes.

The gate dependency schedule draws on [Li, Wang and Fan, IEEE Transactions on Quantum Engineering (2026)](https://doi.org/10.1109/TQE.2026.3705783).

## Reversible automatic differentiation

Pass `checkpoint_interval="adjoint"` to enable inverse-gate reconstruction for pure statevectors and dense quantum layers. During the reverse pass, each input state is reconstructed with the conjugate-transposed gate and contracted with the incoming cotangent to form the local matrix derivative. The surrounding framework differentiates gate parameter expressions and accumulates reused symbols and broadcast axes. Global phase participates in complex state derivatives.

Full-register activation memory stays independent of circuit depth (while gate metadata and framework workspaces still occupy memory). See [Jones and Gacon](https://arxiv.org/abs/2009.02823).

- **PyTorch**: eager backward runs the inverse sweep. Higher-order derivatives rebuild the framework graph. Forward AD and Torch graph capture use standard native evolution.
- **JAX**: inverse sweeps work under `jit` and `vjp` as well as reverse-mode `grad`. Use the default mode or integer checkpoint intervals for forward-mode products.

Inverse reconstruction accumulates floating-point roundoff with depth.

## Matrix-product readouts

`mps_encode_amplitudes` normalizes a real or complex feature vector and
splits it into qubit tensors with TT-SVD. Non-power-of-two lengths are padded
on the right. A wider register adds leading product-state wires. The
result retains the discarded amplitude norm in `truncation_error` before
the final normalization.

```python
from openqml import Circuit, SparsePauliString, mps_encode_amplitudes
from openqml.sim import MPSBackend

state = mps_encode_amplitudes([1, 0, 0, 1j], num_qubits=128, max_bond_dimension=2)
observable = SparsePauliString(128, {126: "X", 127: "Y"})
result = MPSBackend().readout(Circuit(128), observable, initial_state=state)
```

Use `max_bond_dimension`, `cutoff`, and the work and memory budgets to control
the decomposition. Readout contracts the resulting tensors directly. The
readout's own truncation report covers gate execution after preparation.

`openqml.sim.MPSBackend().readout(circuit, observables)` evaluates bound local unitaries of any arity from the all-zero product state. A multi-wire gate is routed into a contiguous interval, applied to its contracted local tensor and split back into MPS tensors. The matrix size, spectator bonds and factorization workspace determine admission, not a gate-arity ceiling. Exact mode keeps the full bond rank at each split using an identity reshape when the left side fits or a reduced QR factorization when taller (no SVD required). Nonadjacent gates route via nearest-neighbor SWAPs while tracking logical wire order through measurement. Logical SWAPs update only the wire map. Workspace admission includes routing cost. The resident CUDA path applies the same variable-length decomposition to batched tensors; the one- and two-site kernels remain specialized fast paths.

### Automatic wire layout

`MPSBackend(layout="auto")` compares source wire order against a chain ordered by frequent two-wire interactions. It prefers an admitted layout and compares estimated contraction work against routed swap count and peak workspace. The low-level backend defaults to source order while certified readout and gradient entry points enable automatic placement by default. Observables always keep their original logical wire order.

### Shared Pauli-word transfers

For multiple Pauli words, the simulator compares independent full sweeps against a forward sweep with reusable right identity environments. The shared path stores only needed boundaries and contracts each interior exactly. Gate and observable scans are admitted as separate work phases, with shared resident-memory accounting. `MPSReadout.readout_transfers` reports the exact count of one-site transfers executed. For all single-wire `Z` readouts on an `n`-site chain (`n > 2`), the shared path uses `3n - 2` transfers.

### Schmidt truncation and error bounds

Set `max_discarded_weight` to enable Schmidt truncation. A thin QR moves the orthogonality center to the active bond before splitting. Each split retains enough singular values to satisfy the local discarded-weight target subject to `max_bond_dimension`. A tight bond cap can discard more weight than the target.

The reported bound uses the actual discarded squared weights `w_j` across every split including routing SWAPs:

- Trace-distance bound: `D = sin(min(pi / 2, sum_j arcsin(sqrt(w_j))))`
- Observable error bound: `2 * D` times the sum of absolute coefficients of nonidentity Pauli terms

`openqml.sim.MPSReadout.absolute_error_bounds` reports these truncation-only bounds per observable (floating-point roundoff is separate). See [Zhou, Stoudenmire and Waintal, Physical Review X](https://doi.org/10.1103/PhysRevX.10.041038).

### Certified bond-rank selection

`openqml.sim.certified_readout(program, observables, absolute_error=1e-3)` accepts a single absolute tolerance or one tolerance per output. `plan_readout(circuit, observables).evaluate(bindings, absolute_error=1e-3)` reuses the unitary causal cone across parameter bindings. `simulated_wires` maps the compact register back to the source circuit.

At a split with discarded squared Schmidt weight `w`, each one-side reduced density matrix has trace distance `w` from its normalized retained component while the full pure state has trace distance `sqrt(w)`. OpenQML propagates each Pauli term backward through downstream gates and routed SWAPs using the same Clifford tables as the Pauli compiler. See [Rudolph et al., PRX Quantum](https://doi.org/10.1103/6vd7-l9bn).

For an observable at split `j`, let `A_j` be the sum of absolute coefficients of nonidentity terms staying on one side and `B_j` be the sum for terms crossing the cut. Telescoping gives:

```text
|Delta <O>| <= 2 * sum_j (A_j * w_j + B_j * sqrt(w_j))
```

The simulator distributes the remaining error allowance across remaining splits and picks each bond rank from the measured singular spectrum. It reports the tighter of this observable bound and the state-distance bound. If a hard bond cap exhausts the requested tolerance, the default raises `ResourceError` (pass `strict=False` to return the achieved bounds). Setting tolerance to zero requests zero discarded contribution to declared outputs. These deterministic bounds cover Schmidt truncation in exact arithmetic. See [Schollwöck, Reviews of Modern Physics](https://doi.org/10.1103/RevModPhys.77.259).

## Sparse native CPU kernels

The Rust Pauli propagation, reverse sweep, bitstring Krylov and Lindblad
orbit kernels share a contiguous multiword mask arena. Local rotations update
only the fingerprint contributions of the affected words; wide mask copies
and exact equality checks still depend on mask width. General XOR transitions
compute their fingerprints in the same traversal that writes the partner mask.
Hash collisions are resolved by comparing complete masks. AVX2 on x86-64 and
NEON on AArch64 accelerate symplectic parity when supported by the CPU, with
a portable scalar fallback. Arena growth and the associated work buffers in
these paths return resource failures when allocation cannot be reserved.

## Tensor contraction planning

In the `portfolio` planner, each binary contraction tree has two child evaluation orders at every join. OpenQML tracks peak live elements and net storage change for each subtree. A bottom-up pass picks the depth-first child order with minimum estimated peak memory without changing arithmetic count. Tree search remains bounded by `search_trials` and `max_work`.

Under memory pressure, the planner scores candidate binary slices against the full live schedule. Among candidates that fit the memory limit, it selects the lowest arithmetic cost; if none fit, it selects the lowest estimated peak. All slice assignments contribute to the final result. See [Pfeifer, Haegeman and Verstraete, Physical Review E](https://doi.org/10.1103/PhysRevE.90.033315).

### Graph PEPS states

`PEPSState` stores a pure state on an arbitrary undirected bond graph.
The physical axis comes first in each core, followed by virtual axes in
increasing neighbor order. It accepts heterogeneous local dimensions and
supports one- and two-site operators; a nonlocal gate may create a new
virtual edge rather than move qubits along a chain. A rectangular lattice
is available as a convenience constructor.

```python
from openqml import Circuit, PEPSState

state = PEPSState.rectangular(2, 3, [1, 0], max_memory_mb=64)
circuit = Circuit(6).h(0).cx(0, 3).cx(3, 5)
state = state.evolve(circuit)
value = state.expectation("ZIIZIZ")
```

`amplitude`, `norm_squared`, `expectation_product` and `expectation`
contract the graph through the tensor-network path optimizer and memory
slicing. Exact contraction remains potentially exponential on loopy,
high-entanglement graphs. An optional bond cap truncates each local SVD;
the reported discarded squared singular norm is gauge-dependent, not a
global fidelity bound. Decompose gates of arity greater than two before
circuit evolution. NumPy remains the default; pass `device="cuda"` (or
`"cuda:1"`) to the constructor for device-resident PyTorch cores, or
`state.to("cuda")` to transfer an existing state. Local gate matrices,
two-site contractions and SVD splits, exact readout contractions and
memory-slicing accumulators remain on that device. Use `return_tensor=True`
on either reduced-density method to retain the result on-device; the
default returns NumPy for compatibility. Scalar numerical checks and
scalar observables may synchronize. The device path is complex128 and
does not imply a custom PEPS GPU kernel or an autograd guarantee.

### Belief-propagation environments

`state.belief_propagation(tolerance=1e-10, max_iterations=200, damping=0.1)`
builds reusable trace-normalized double-layer cavity messages on directed
virtual bonds. The message update applies incoming matrices to one
local tensor at a time; it never constructs the full double-layer
site tensor. Message storage is proportional to the sum of squared bond
dimensions. Each update uses the local core and matrix workspaces.

```python
from openqml import Circuit, PEPSState

state = PEPSState.rectangular(2, 3, [1, 0], max_memory_mb=64)
state = state.evolve(Circuit(6).h(0).cx(0, 3))
environment = state.belief_propagation()
local_rho = environment.reduced_density([0, 3])
local_energy = environment.expectation("ZIIZII")
exact_rho = state.reduced_density([0, 3])
```

The default region includes connecting paths between requested sites.
Pass `region=` with a larger set of sites to contract those internal bonds
exactly instead of closing them with cavity messages. A forest uses a two-pass dependency walk, computing each directed
message once (independent of the iterative limit). Connected tree regions
are exact up to numerical roundoff;
loop environments are approximate and the undamped message residual is
not a bound on observable error. A nonconverged environment raises an
error by default; inspection is possible with `require_convergence=False`.
Rebuild the environment after changing the PEPS. Both message and
readout allocations are subject to memory admission and use the state
device, including the synchronous BP sweeps.

For graphs with localized loops, opt into exact loop-core contraction
with `state.belief_propagation(loop_correction=True)`. It peels
acyclic fringes, solves their cavity messages once, and includes the
cyclic 2-core of each queried component together with connecting paths.
Every omitted branch then has a single tree boundary, so normalized
readout is exact up to numerical roundoff, without waiting for loopy
BP convergence. This is not a boundary-MPS or CTMRG approximation:
on a dense 2D lattice the cyclic core can encompass nearly the entire
graph, and exact readout may exceed the memory/work capacity.
The default loopy BP approximation remains available. For large graphs
with local correlations, `environment.reduced_density(sites, region_radius=2)`
and `environment.expectation(observable, region_radius=2)` expand the
exactly contracted region by two graph shells before applying the cached
boundary messages. Increasing the radius often reduces boundary bias,
but neither successive differences nor BP residuals certify convergence
for arbitrary PEPS. The theoretical conditions for cluster corrections
are studied in [Midha et al.](https://arxiv.org/abs/2604.03228).
This graph-shell contraction is not the linked-cluster series itself.

The learned `QuantumChannelReadout.measure` accepts either the exact
PEPS state or its converged BP environment and the ordered measured
sites. Only those local dimensions must match the compiled POVM; the
total graph width is independent of that dimension.

## CPU statevector kernels and compilation

One-wire and adjacent two-wire gates execute through tensor views and batched GEMMs. Separated two-wire pairs use four input views and one reusable quarter-state product buffer without gathering indexed state copies. Larger local matrices use a bounded tiled path. Precomputed byte limits remove repeated MiB conversions from the hot admission path while keeping validation active.

### Memory-adaptive readout and Monte Carlo trajectories

NumPy expectation plans compare shared-state union work against separate batches
and admit the union only when its estimated workspace fits. Pauli readout tables
are cached subject to `ComputePolicy.cache_bytes` and `cache_entries`; larger
tables use tiled contractions. Contiguous complex128 states can instead use the
native matrix-free C99 batch without precomputing sign tables.

`TrajectoryConfig(max_memory_mb=None)` uses the active compute policy or automatic
host workspace budget. A caller can tighten this budget or `max_batch_size`. Batch
selection reserves state, scratch and probability buffers, numeric schedule storage,
noise samples and readout workspace. Observation tables are optional and tiled when
they cannot fit. Seed streams are generated per batch in a stable sequence, including
when antithetic partners must be evaluated serially. These are modeled numerical
workspace limits, not guarantees of total process memory usage.

### Compiling full circuits (`compile_circuit`)

`compile_circuit` traces a native circuit together with its declared readouts and an optional differentiation transform. Python gate dispatch runs once during tracing so warm calls execute the compiled graph on new parameter arrays:

- PyTorch compiles through [TorchInductor](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).
- JAX compiles through [XLA `jit`](https://docs.jax.dev/en/latest/jit-compilation.html).

Pass `transform=jax.jacrev` or `transform=torch.func.jacrev` inside `compile_circuit` so the returned callable checks admission and finite-result errors at the host boundary. Classical branch bookkeeping for density execution lowers to a static register program before tracing. Input shape or dtype or device changes can trigger recompilation under the native compiler's specialization rules.

PyTorch compatibility notes:

- Compiled PyTorch transforms require PyTorch 2.4 or later. Standard autograd on compiled circuit outputs works on earlier supported versions without modifying process-global compiler settings.
- PyTorch 2.2 Dynamo requires Python 3.10 or 3.11; use a newer PyTorch release on Python 3.12.
- On older TorchDynamo builds, import lazy symbols such as `expectations` from `openqml` before defining the compiled callback so namespace lookup stays outside graph capture.

### Platform C++ compiler requirements for TorchInductor

TorchInductor requires a working C++ toolchain for generated CPU kernels:

- **Windows**: install Visual Studio Build Tools with **Desktop development with C++** and launch Python from an **x64 Native Tools Command Prompt** where `cl` is on `PATH`. See [PyTorch's Windows setup](https://docs.pytorch.org/tutorials/unstable/inductor_windows.html).
- **macOS**: install `libomp` and set `OMP_PREFIX` to its prefix (such as the output of `brew --prefix libomp`).

Missing `cl` or `omp.h` raises an actionable `ResourceError` while unrelated compiler failures propagate their original exceptions. OpenQML never silently switches compiler backends. Pass `compiler="aot_eager"` to `compile_compute` or `compile_circuit` for graph execution without C++ codegen, or pass `compiler="eager"` to debug Dynamo capture. `environment_report()["cxx_compiler"]` checks executable discovery only rather than certifying a working toolchain.

Compilation carries startup overhead so small circuits can run faster eagerly. TorchInductor may delegate unsupported complex ops to native kernels. Fusion gains depend on gate locality and reuse rather than providing a fixed speedup factor.

## Readout working storage

In dense NumPy statevectors, a non-diagonal Pauli word pairs basis indices differing by its X mask. Above 12 qubits, the readout takes one member per pair and accumulates real contributions in tiles. The NumPy adjoint also groups Hamiltonian terms sharing an X mask so each group reads source amplitudes once per tile before applying Z-dependent signs. See [Grouped bit-flip representations in BinSim](https://arxiv.org/abs/2606.28952).

For multi-angle gates, the adjoint contracts state and costate over spectator wires once and pairs that compact matrix with each angle derivative. Forward directional products combine local derivative matrices before applying them to the state.

Real-arithmetic readout graphs follow immutable last-use schedules and recycle register slots after their last consumer by replacing Python references without overwriting tensor buffers. Shared inputs and requested roots stay live for all consumers. Pauli and factored expectation plans charge primal workspaces against live-register counts. Framework autograd tapes and allocator reserves remain outside this primal model.

TorchInductor and XLA fuse this native arithmetic when the surrounding model or circuit is compiled. Numeric CUDA readouts also expose an instance-local compiled path described in [runtime dispatch](runtime.md).

## Configuration

```python
import openqml as oq

kernel = oq.configure_compute(
    policy=oq.ComputePolicy(
        max_memory_mb=512,
        cache_entries=256,
        cache_bytes=8 * 2**20,
        validation_atol=1e-6,
        validation_rtol=1e-7,
    )
)
print(kernel.cache_info())
```

- `get_compute_kernel()` returns the active shared service.
- `configure_compute()` atomically installs a new read-only policy with an empty cache for subsequent operations while existing operations keep their kernel snapshot.
- `compute_context(policy=policy)` or `compute_context(kernel=kernel)` isolates overrides within a thread or async task and restores the previous scope even after exceptions. Worker submissions propagate the active scope.

### Checked compilation (`compile_compute`)

- `compile_compute(function, backend="jax")` uses `checkify` to propagate numerical checks through the compiled graph and raises typed exceptions at the host boundary.
- `compile_compute(function, backend="torch")` inspects validation status alongside returned values at the call boundary (raw Torch graphs mark invalid numeric values as NaN). Pass `compiler="eager"` for Dynamo debugging.

Place gradient and batching transforms inside `function`. Each compiled callable pins its kernel and exposes `.graph` for lower-level execution. Raw `torch.compile` calls specialize on the current policy and follow Dynamo recompilation rules; raw JAX `jit` calls must be retraced after a policy change.

### Memory ceiling composition

`max_memory_mb=None` (default) preserves each caller's operation-specific budget. When a global ceiling is configured, OpenQML applies the smaller of the global ceiling and the per-call budget (for example, a 512 MiB ceiling keeps a 64 MiB request at 64 MiB and caps a 1024 MiB request at 512 MiB). Primitive output admission accounts for broadcast shapes so small inputs cannot bypass the ceiling through large outer products.

### Shape-dependent routing

Adaptive circuit profiling and causal-cone wire indexing choose dense or sparse connectivity storage
from active-wire density and the current budget. The same policy
controls whether to allocate an activity bitmap and a cutwidth array.
Adjoint gate blocking estimates the fused matrix, state workspace, and
arithmetic cost using the actual gate widths and state shape.
MPS orthogonality-center movement selects the native QR path by estimated
factorization work rather than bond dimension alone.
These choices select execution paths; they do not impose fixed model widths. Trajectory readout tiles use the actual state shape, batched lane count and available workspace rather than one fixed tile size. Distributed rank and Pauli tables share the host cache budget and are not retained when their size exceeds it.

## Numerical contracts

| Check | Default behavior |
| --- | --- |
| Provider state normalization | L2 norm within `validation_atol / 2` of 1 using overflow-resistant scaled sum-of-squares |
| Provider density matrices | Hermitian and unit trace within `validation_atol` with minimum eigenvalue at least `-validation_atol` |
| Provider expectation values | Magnitude at most `bound + validation_atol + validation_rtol * bound` |
| Linear solves and SVD | Finite inputs and outputs; eager factorization failures raise `NumericalError` (a `BackendError` subclass) |
| Financial and channel domains | Eager and checked compiled calls raise typed validation errors |
| Resource admission | Invalid budgets raise `ValidationError`; rejected estimates raise `ResourceError` before allocation |

These checks enforce validation tolerances. Solver convergence criteria and truncation budgets keep their own contracts. `max_memory_mb` bounds modeled primal workspaces only; process RSS and autodiff tapes plus allocator pools and vendor workspaces carry separate memory overhead.

Distributed plans account for workspace per rank and check inputs collectively across the mesh before contraction. All mesh ranks must invoke operations in the same order and participate in backward passes.

Selected provider failures propagate directly. Each quantum job submits once after the runtime selects an eligible device under the active cost and capability policy.

Native CPU geometry selects dense Gram assembly or matrix-free adjoint products from estimated gate, Gram and solve work under the active memory budget, without a fixed parameter-count cutoff. Iterative factor and natural-gradient solvers recompute the true system residual. Missing a tolerance raises `ConvergenceError` including across checked compiled boundaries. Native metric solves can return nonconvergence diagnostics via `require_convergence=False`. Converged iterations stop issuing extra metric products.

## Bounded reuse and metadata caching

### Batched NumPy expectations

`expectations_batch(circuit, observables, rows, backend="numpy")` prepares one circuit topology across all scalar binding rows. Shared symbolic angles bind once per row with the same constant-folding semantics as `Circuit.bind` and execute in admitted chunks. Fixed gates stay fused across rows while the cache stores symbolic metadata only. External providers and heterogeneous circuit lists retain their standard execution paths. Automatic batches consult the same representation planner as scalar expectations. The dense vectorized path is selected only for a statevector plan; stabilizer, Pauli, MPS and tensor-network plans retain their structured execution paths regardless of register width.

### PyTorch Gaussian attention

PyTorch Gaussian attention prepares augmented keys and padded values along with the empty-mask sentinel once per forward pass. Query chunks share those tensors and their gradient graph while native SDPA selects available kernels. Exact Gaussian attention remains quadratic in token count while positive-feature attention keeps linear sufficient-statistic complexity.

### Shared LRU metadata cache

The shared LRU cache defaults to 256 entries and 8 MiB of conservatively counted metadata and immutable host execution tables, further limited by the configured memory ceiling:

- NumPy `einsum` paths key on equation and shapes plus memory policy. Equation parsing and NumPy `tensordot` descriptors use the same cache.
- Shape-specialized contraction descriptors and distributed layout candidates are interned across plans.
- Clifford+T search tables and gate words, Gray-code schedules, pulse templates and fixed gate descriptors, digest-keyed native quantum AI token rotations, and Pauli action tables used in training and inverse design share the same entry and byte ceiling. Pauli table admission depends on the actual exponential storage estimate rather than a fixed register width. Raw token strings are not retained in this cache.
- Binary NumPy contractions lower to batched GEMMs with broadcast-copy admission (falling back to strided direct contraction if copies exceed budget).
- Per-key futures prevent duplicate compilation while unrelated keys compile concurrently under lock-protected updates.
- Oversized entries bypass the cache; setting entries or bytes to zero disables caching. Call `clear_cache()` to release stored metadata and reset counters.

The cache stores immutable metadata and explicitly admitted read-only host index, phase and fixed-gate tables. Adaptive execution plans and MPS runners share these entry and byte ceilings, including the structural source IR they retain. Adaptive circuit profiles use weak circuit keys. Plans containing unrecognized or mutable numerical buffers are executed without retention. Cached plans do not hold live activations, runtime parameter arrays, device tensors or autograd graphs. When an adaptive call specifies a memory budget but no operation-count limit, the default operation metadata allowance derives from that budget. Cache accounting estimates retained host structures, not total process memory. Tensor networks can separately reuse intermediate tensors within one forward pass under their local reuse budget.

Pulse envelope statistics are available through `waveform_cache_info()`. Its per-envelope `currsize` and `bytes` describe resident templates; `maxsize` and `max_bytes` describe the shared ceiling, not a separate allowance per envelope. `clear_waveform_cache()` clears those scopes in the current compute context, leaves unrelated cached plans intact, and prevents in-flight pre-clear template builds from repopulating them.

Native PyTorch and JAX contractions bypass the Python path cache so TorchInductor and XLA keep full control over fusion and gradients.

## Validation and references

`tests/test_compute_kernel.py` verifies shared dispatch and cross-module ceilings alongside allocation rejection and concurrent cache updates as well as native gradients and compiled Torch/JAX execution. Domain test suites verify independent reference results and distributed execution.

Implementation references:

- [NumPy contraction planning](https://numpy.org/doc/stable/reference/generated/numpy.einsum_path.html)
- [PyTorch tensor contractions](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html)
- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
- [JAX functional error checks](https://docs.jax.dev/en/latest/debugging/checkify_guide.html)


## Distributed statevector execution

`MultiNodeStateSimulator` supports a local NumPy shard execution path and a
PyTorch distributed rank path. For multi-host jobs, initialize a PyTorch process
group on every participating process using your cluster launcher. Use the same
circuit, bindings and execution options on every rank. Save the following as
example.py and launch it with `torchrun --nproc-per-node=2 example.py` for a
two-rank CPU run.

```python
import torch.distributed as dist
from openqml import Circuit
from openqml.sim.multi_node import MultiNodeStateSimulator, NodeTopologyConfig


def main():
    # The launcher supplies rendezvous and rank information.
    dist.init_process_group(backend="gloo")
    try:
        topology = NodeTopologyConfig.from_process_group()
        simulator = MultiNodeStateSimulator(topology)
        circuit = Circuit(topology.total_rank_bits + 2).h(0)
        shard, report, logical_to_physical = simulator.run_distributed_rank(circuit)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

Without an explicit topology the simulator uses one node and one rank; it does
not invent a cluster. For uniform, node-contiguous world groups the discovery method uses
`LOCAL_WORLD_SIZE` (as supplied by torchrun). For nonuniform nodes, subgroups
or launchers with noncontiguous ranks, supply the actual physical membership in
process-group rank order. For example, an eight-rank group with three nodes
of sizes 3, 3 and 2 can use:

```python
from openqml.sim.multi_node import NodeTopologyConfig

topology = NodeTopologyConfig(
    rank_nodes=(0, 1, 0, 2, 1, 2, 0, 1),
    dtype="complex64",
)
```

The labels identify physical nodes, not devices; arbitrary nonnegative integer
labels are normalized by first occurrence. All ranks must supply the same membership. With an initialized process
group, pass the membership to `NodeTopologyConfig.from_process_group` to
validate the group size. Physical node and rank counts need not be powers of two.
For unequal node sizes, `ranks_per_node` is `None` and
`node_rank_counts` reports the actual counts; the node-prefix
`node_bits` and `local_rank_bits` are `None` when the rank layout
cannot be represented by a uniform contiguous prefix. Membership is supplied
by the launcher or caller, not discovered by hostname.

The distributed rank executor separates binary state indices from the physical
process count. A non-power-of-two group defaults to the next power of two in
logical tiles, balanced across ranks. For unequal memory capacities, supply
positive integer tile counts with a power-of-two sum:

```python
from openqml.sim.multi_node import NodeTopologyConfig

topology = NodeTopologyConfig(
    rank_nodes=(0, 1, 1),
    rank_tiles=(1, 2, 5),
    dtype="complex64",
)
```

This assigns 1/8, 2/8 and 5/8 of the state to ranks 0, 1 and 2 respectively.
Inside an initialized three-rank process group, pass the same arguments to
`NodeTopologyConfig.from_process_group` to validate the membership against the group.
The caller selects these proportions; the library does not infer capacity
weights from device names. The circuit must have at least `tile_bits` qubits.
`tile_offsets` gives each rank's half-open logical tile interval; multiply by
`2 ** (num_qubits - tile_bits)` to obtain its statevector element interval.
`total_rank_bits` is `None` for tiled layouts. Equal binary layouts retain the
original one-shard-per-rank path. `rank_state_bytes` reports the state allocation
across ranks, while `memory_per_rank_bytes` describes the calling rank (rank
zero in the local convenience launcher or the in-process simulator).
`run_shards` also supports unequal physical shards in one process, returning
contiguous rank-owned slices in rank order. Statevector, expectation, sampling,
Trotter, fidelity, entropy and adjoint VJP calculations use equal logical
tiles internally. Communication estimates exclude transfers between tiles
owned by the same process. Real rank-local execution remains available via
`run_distributed_rank`, `expectation_distributed_rank` and `run_distributed`.
These interfaces require an intact process group; they do not implement
fault-tolerant job recovery.

Enable `overlap_communication=True` in the topology on every rank to
pipeline rank-local gate contraction. The default remains serial.
The executor posts one next XOR exchange before contracting the current
matrix block, for both equal and unequal state shards. Two receive slots
are admitted when needed; the byte counts and order of numerical accumulation
are unchanged. The serial schedule uses a smaller workspace. This is a transport-independent
request pipeline; actual overlap depends on the process-group backend,
hardware, and gate structure. It does not require NVSHMEM and does not
imply a measured multi-GPU speedup. Layout permutations and Pauli readout
still use their existing communication schedules.

Equal binary shards use local execution and rank/local permutations; wide gates
use block contractions with XOR peer exchanges. Unequal shards use dyadic
interval routing of logical tiles and batched matrix-block contractions; the
total received tensor payload in one XOR round is at most the local shard.
Pauli readout uses the same routing with factored phases. The unequal path keeps
logical wire order rather than performing SWAP coalescing. Neither rank-local
path gathers the full state. Communication grows with the number of sharded
axes in a gate; explicitly dense gate matrices still require exponential
matrix storage. Both the gate matrix
and shard workspace are checked against the resource budget.

The optional `max_qubits` limits the global circuit width. `max_memory_mb` is
a modeled workspace limit: for local NumPy execution it applies to the complete
state, while distributed ranks admit their local state, gate matrices and communication
buffers. This is not a bound on total process RSS or accelerator allocator
overhead. Communication reports classify directed shard and Pauli readout
transfers using the configured physical membership. Scalar collective
communication is modeled as hierarchical reductions (and broadcasts for
all-reduce); protocol overhead and admission traffic are excluded.
Bandwidth-based latency is an estimate, not measured network time. Supply
calibrated `bandwidth_intra_gbps` and `bandwidth_inter_gbps` to enable
it; `estimated_comm_ms` is `None` if a used fabric has no supplied rate.
With an uneven topology one exchange can use both fabrics.

The rank-local path binds to the process group's actual registered device
transport, using a bound device when present and selecting a visible accelerator
via `LOCAL_RANK` or its current device. An unindexed accelerator such as `cuda` follows the same rank-local rule; an explicit index or a process-group binding takes precedence. An explicit `device` can select a
transport in a multi-backend group. Free memory is queried when the device module
provides it; otherwise an explicit `max_memory_mb` is required for accelerators.
All ranks must select devices compatible with the same communication path and
support the required complex tensor and collective operations. CPU/Gloo and
CUDA/NCCL are established execution paths; other registered accelerator
transports are not hardware-qualified by this interface.

Rank admission checks and input agreement can reject invalid jobs collectively,
but do not provide recovery after process, network or hardware failures.
The convenience launcher starts processes on a single machine and is not a
cluster scheduler; real multi-host jobs must be launched externally.
Its communication report uses the supplied topology as a model, not measured
physical node placement.

Automatic capacity-based tile allocation, production cluster orchestration,
mixed accelerator transports within one job, fault recovery and broad hardware
qualification remain future engineering work. The unequal-shard path supports
unitary circuits and exact Pauli readout, not distributed statevector
differentiation.

## Distributed tensor-network execution

The distributed contraction engine supports two exact execution strategies:

- **Tensor-mode distribution:** a binary DeviceMesh with a power-of-two rank
  count distributes intermediate tensor modes and uses placement-aware GEMMs.
- **Slice distribution:** any participating rank count (at least two) and
  rectangular DeviceMesh shape can distribute independent contraction tasks.
  The planner partitions the complete set of graph/index assignments without
  materializing a task list. It uses existing exact index slicing, adding
  slices toward the available parallelism when allowed by the work, memory,
  and slice limits. No slice is truncated or discarded.

For a PyTorch hybrid network, the actual mesh shape selects the strategy:
binary axes use mode distribution; other shapes use slice distribution.
Optional `tensor_rank_weights` (one positive relative throughput per rank
in row-major mesh-coordinate order) select weighted slice distribution even
on binary meshes. Work is allocated using estimated contraction FLOPs.
For example, a three-rank mesh may use weights `(1.0, 2.0, 1.5)` when
calibrated measurements support those ratios. The weights are scheduling
inputs, not hardware detection or performance guarantees. Work is reported by
rank; a job with insufficient independent tasks may legitimately leave
some ranks without contractions.

When constructing `DistributedTensorPlan` directly, set
`slices_per_rank` above one to ask for finer independent tasks before
weighted partitioning. The memory, work and maximum-slice budgets still
apply. On binary tensor meshes, `overlap_communication=True` submits the
two operand layout requests asynchronously before local matrix preparation
in inference under `torch.no_grad()`. Data-dependent operations wait for
their inputs. Gradient-enabled execution retains synchronous layout
exchanges. Both options enter the rank-agreement fingerprint. This opt-in scheduling is not an NVSHMEM
implementation and does not guarantee concurrent device execution.
NVIDIA CUDA/NCCL remains the primary accelerator path. Other registered
device/transport pairs are supplementary and must support the operations
used by the selected strategy.

Slices are evaluated with rank-local tensors and combined with one
readout reduction across the mesh axes. For replicated training inputs and
identical losses, each rank receives the full first-order gradient: output
cotangents are not summed twice, and input gradients are reduced once across
slice workers. Slice mode also supports second derivatives, including
Hessians and Hessian-vector products: the two adjoint collective
operations are themselves differentiable. The identical replicated loss
and derivative seeds must be used on every participating rank, including
ranks with no contraction tasks. Non-reentrant checkpointing preserves the
same contract. DTensor mode remains first-order because its placement
transitions do not preserve a higher-order graph. Nonreplicated losses
are not supported. Use a separate data-parallel group for data-parallel
training.

The distributed contraction engine and statevector simulator share device
binding to the process group's registered real transports. DeviceMesh
placement determines where hybrid model parameters are initialized. For
memory admission, the active compute policy or available host memory
(including inherited limits from the actual mounted Linux cgroup hierarchies)
supplies the default; explicit per-rank limits remain available. Accelerator
free memory is checked when the device module exposes it. On devices
without that query, supply an explicit workspace budget. These checks
model forward workspaces, not allocator reserves or backward tapes.

Slice distribution does not shard an individual intermediate tensor across
slice workers; every assigned slice must fit its local rank's budget.
Current multi-vendor transports require hardware qualification. Initialization,
launch, topology consistency, and failure recovery are the caller's or
cluster scheduler's responsibility.


For variational Monte Carlo, the exact RBM workspace is sized from the spin width, hidden-unit count, parameter count and selected SR metric dimension. `QuantumVMCSolver(..., max_memory_mb=...)` can tighten admission for exact evaluation and the dense exact-reference calculation. Metropolis construction no longer enumerates the full spin basis on small registers; call `exact_energy()` or request `exact_reference=True` to opt into exact evaluation. These limits are estimates for the exact workspace, not a process-wide memory guarantee.

## Localized qLDPC decoding

BPOSDDecoder supports localized GF(2) cluster growth with
`osd_method="lsd_0"` and order-controlled refinement with
`osd_method="lsd_cs"`:

```python
from openqml.interop.qldpc import BPOSDDecoder

decoder = BPOSDDecoder(
    [[1, 0, 1], [0, 1, 1], [1, 1, 0]],
    osd_method="lsd_cs",
    osd_order=2,
    lsd_max_trials=10000,
)
result = decoder.decode([1, 1, 0])
```

After belief propagation fails, localized elimination solves disjoint
check clusters. Refinement reduces dependent incident columns against
each solved cluster's sparse GF(2) basis to construct null-space
generators, then checks combinations of up to the requested order.
Every candidate preserves the syndrome; the independent channel cost
cannot increase relative to the order-zero correction. Columns that
would expand or link solved clusters are excluded. The search therefore
does not certify a global maximum-likelihood solution. Higher orders
can require combinatorially many trials; the optional per-syndrome
trial limit and the shared memory budget raise a resource error if
exhausted, rather than silently approximating the requested order.
The Rust C-ABI implements the same local search; automatic mode uses
the Python reference if a compatible native symbol is unavailable.
Native batch decoding builds the transposed Tanner adjacency once per
batch and processes independent failed BP syndromes on scoped Rust
workers, including higher-order refinement. The `workers` option limits
concurrency; the decoder automatically reduces parallelism if any
syndrome needs more of the shared memory budget. Older native builds
retain the serial native entry point. Per-syndrome refinement itself
remains serial, and its trial limit is unchanged.
The localized decoder is based on the reliability-guided local
elimination approach in [Hillmann et al., Nature Communications 16, 8214 (2025)](https://doi.org/10.1038/s41467-025-63214-7).
Recent work on independent stochastic decoding attempts
([Cai et al.](https://arxiv.org/abs/2612.06457)) motivates parallel
scheduling; OpenQML's batch kernel remains deterministic LSD, not the
stochastic decoder described in that paper.


## Lindblad finite-step readout extrapolation

`LindbladPlan.extrapolate_readout` evaluates the same piecewise-constant
CPTP evolution at distinct symmetric-splitting substep counts, and
combines only the observable readouts using Lagrange weights at zero
squared step size. It shares the original plan's compiled Pauli tables,
checks the combined forward work and workspace, and reports the
coefficient amplification and conservative splitting-error bounds.

```python
import numpy as np
from openqml import LindbladPlan

plan = LindbladPlan(1, hamiltonians=("X",), damping_qubits=(0,), observables=("Z",))
report = plan.extrapolate_readout(
    np.array([[0.73]]), np.array([[0.4]]), 2.0, substeps=(2, 4, 8)
)
estimate = report.outputs
```

The method is motivated by finite-step interpolation for open-system
simulation ([Garg et al., December 2026](https://arxiv.org/abs/2612.47783)).
It uses OpenQML's symmetric CPTP splitting rather than the paper's
ancilla collision circuits. For finite-step collision-circuit readouts,
`LindbladPlan.extrapolation_weights(step_counts, order=1)` returns the
corresponding coefficients and their L1 amplification. The extrapolated
linear combination need not be a physical state or a bounded
expectation. The reported bound does not assume cancellation of
higher-order errors, and the optional `max_amplification` admits a
caller-specified stability limit.

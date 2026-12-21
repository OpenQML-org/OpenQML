# Python API

The main `openqml` namespace exposes the model, finance, circuit and
execution APIs used throughout the library. The `openqml.quantumai` namespace
also contains the research-specific state encoders, measurements, channel
recovery and learning components. Optional training frameworks and quantum
SDKs are loaded when their integrations are requested, so you can use the
core library without installing every supported framework.

Use this reference to locate public interfaces and their arguments. For
installation and workflow examples, see [Getting started](TEN_MINUTE_GUIDE.md).

## High-Level ML and Finance APIs

### Neural Network Layers and Quickstart Helpers

| Symbol | Signature / Purpose |
| --- | --- |
| `QuantumLinear` / `HybridLinear` | `HybridLinear(in_features, out_features, *, hidden_dim=None, circuit_shape=None, residual=True, bias=True, seed=None)`: linear layer (`HybridLinear` aliases `QuantumLinear`) with `.forward(x)`, `.to_torch()`, `.as_jax()`, `.as_flax()`, `.summary()` |
| `QuantumResidualBlock` / `HybridResidualBlock` | `HybridResidualBlock(dim, *, hidden_dim=None, circuit_shape=None, residual_scale=0.2, seed=None)`: pre-LayerNorm residual block (`HybridResidualBlock` aliases `QuantumResidualBlock`) with `.forward(x)`, `.to_torch()`, `.as_jax()`, `.as_flax()`, `.summary()` |
| `HybridMLP` | `HybridMLP(in_features, hidden_dim, out_features, *, num_layers=2, circuit_shape=None, residual=True, bias=True, dropout=0.0, seed=None)`: multi-layer hybrid network usable in NumPy or via `.to_torch()` |
| `QuantumFeatureMap` | `QuantumFeatureMap(in_features, out_features=None, *, circuit_shape=None, seed=None)`: `.fit(X)`, `.transform(X)`, `.fit_transform(X)`, `.kernel_matrix(X1, X2=None)` |
| `DropInConfig` | Frozen dataclass describing `(in_features, out_features, circuit_shape, residual, bias, hidden_dim)` |
| `LayerSummary` | Layer summary returned by `.summary()` |
| `suggest_config` | `suggest_config(in_features, out_features, *, circuit_shape=None) -> AutoConfig` derives or validates circuit dimensions |
| `embed_quantum_layer` | Replace an `nn.Linear` layer in a PyTorch model. Common options include `target_layer`, `circuit_shape`, `residual`, and `seed`. |

When `circuit_shape` is omitted, the width is the number of bits needed to
index the input features and one reference state. The depth follows a binary
reduction of that width. Pass `(width, depth)` to override both values.

`BuresWassersteinOTLayer.barycenter(operators)` minimizes the unconstrained
Bures objective. For density operators, pass `preserve_trace=True` to retain
the weighted input trace.

### Tabular Estimators

| Symbol | Signature / Purpose |
| --- | --- |
| `QuantumClassifier` / `HybridClassifier` | `.fit(X, y)`, `.predict(X)`, `.predict_proba(X)`, and `.score(X, y)`. The estimator infers `in_features` and `n_classes` on fit if omitted. |
| `QuantumRegressor` / `HybridRegressor` | `.fit(X, y)`, `.predict(X)`, and `.score(X, y)`. The estimator infers `in_features` on fit if omitted. |
| `create_model` / `list_models` | Use `list_models()` to see available architecture names and `create_model(architecture, **kwargs)` to instantiate one. |
| `Model` | Array-based PyTorch, JAX, or Flax trainer with built-in `regression` and `classification` tasks. |

The NumPy classifier and regressor record one loss per epoch in `loss_history_`.
The classifier reports mean cross-entropy and the regressor reports mean square
error on standardized targets. Both process rows in chunks and update the
weights once per epoch. For the classifier, column `i` of `predict_proba(X)`
corresponds to `classes_[i]`, even when the labels are nonconsecutive.

### Quantitative Finance Interfaces

| Symbol | Signature / Purpose |
| --- | --- |
| `QuantPortfolioOptimizer` | `.optimize(returns, ...)` returns portfolio weights and solver details. `.backtest(returns, ...)` evaluates rolling allocations with weight drift, transaction costs, and slippage. |
| `QuantRiskEstimator` | `.estimate(returns, ...)` returns VaR, CVaR, volatility, and the execution path. Set `method="iqae_simulation"` to include the simulated IQAE estimate. |
| `QuantAlphaSignal` | `.fit(features, forward_returns)`, `.predict(features)`, `.information_coefficient(features, forward_returns)`, and `.to_torch()`. |
| `optimize_cardinality_portfolio` | Solve for portfolio weights with a fixed number of assets. The result includes `weights`, `selected_assets`, `expected_return`, and `volatility`. |

See [portfolio allocation, pricing, and risk](finance.md) for input shapes,
solver selection, and specialist pricing interfaces.

## Quantum AI research APIs

The standard installation includes SciPy. Access the following interfaces
through `openqml.quantumai`.

| Symbol | Input and result |
| --- | --- |
| `NativeQuantumAIConfig(num_qubits, max_bond_dim=None, max_memory_mb=None, factorization_device="cpu")` | Configure the shared MPS input encoder, optional rank cap and memory budget. |
| `QuantumStateTransducer(QuantumTransducerConfig(bond_dim=...))` | Learn shared amplitudes with `.fit(inputs, targets)`. Use `.condition_state(sites)` for entangled inputs, `.generate(query)` for whole-register measurements and `.fidelity(query, target)` for exact probabilities. Set `joint=True` on `.fit` and `.log_fidelity` to include projection success. |
| `QuantumStateSequenceAI(config)` | Fit input/target text pairs with `.fit(inputs, targets)` or `.train_step(query, target)`. `.condition(query)` returns the normalized output MPS and log projection probability; `.generate(query, seed=...)` samples a whole output sequence. Save/load normalized joint-state checkpoints with `.save_quantum_weights(path)` and `.load_quantum_weights(path)`. |
| `NativeQuantumStateAI(config)` | Fit normalized class-prototype quantum states with `.fit(inputs, labels)`, score with `.predict(input)`, and inspect or save the learned MPS tensors. |
| `QuantumTransducerConfig(bond_dim=..., trace_preserving=True)` | Train a causal quantum memory channel with a complete instrument per input. Select answer bits with `output.output_wires`. The first blank terminates the answer. |
| `QuantumChannelReadout(classifier, *, unitaries, kraus)` | Compile a fitted classifier's measurement through ordered evolution and Petz recovery. Use `.measure(output, wires=...)` for a conditional MPS or `.probabilities(state)` for a vector or density matrix. |
| `QuantumSequenceOutput.reduced_density(wires, *, max_memory_mb=None)` | Trace out other sites in the MPS and return a density matrix in the requested wire order. |
| `QuantumStateClassifier(circuit=None, *, wires=None, backend="auto", max_memory_mb=256)` | Fit states or parameter rows with `.fit(X, y)`. Use `.predict(X)` for labels, `.score(X, y)` for accuracy and `.transform(X)` for squared Bures distances in `classes_` order. |
| `hardware_efficient_layer_spec(num_qubits, layers=1, *, input_layers=0, observables=None, max_operations=100_000)` | Return a `LayerSpec` for the same angle order as `export_to_openqml_circuit`. The first `input_layers` take features and the rest take weights. |
| `build_stabilizer_isometry(generators)`, `HolographicIsometryCode(matrix, local_dim=...)` | Supply signed Pauli checks or an orthonormal encoding matrix. See [code inputs](quantum-ai.md#supply-an-error-correcting-code). |
| `FloquetHoneycombDynamicalQECEngine(matchings, x_site=..., z_site=...)` | Evaluate X, Y and Z pair checks and the selected fault probes. |
| `QAMReadout(p_flip, p_depolarize, readout_std, trials_per_class)` | Configure the noise channel, readout deviation and sample count. The labels determine the register width. |
| `PureQuantumIntelligence(optical)`, `ApexAutonomousQuantumIntelligence(optical, cooling)` | Supply a code matrix and explicit physical parameters. See [optical studies](quantum-ai.md#optical-and-continual-studies). |
| `FullSLDQFIMContinualLearner(d)` | Compare updates on caller-supplied density matrices with `.run_continual_benchmark(tasks, task_steps=steps)`. |
| `QuantumOmegaClosedLoop(backend="auto")` | `.backend` reports the selected execution path. `.run_full_closedloop_benchmark(data, readout=readout, seed=seed)` returns an `OmegaClosedLoopReport` with recovery, continual-learning, transfer, and readout metrics. |
| `AdaptiveMirroredPetzAndKLSeesaw`, `ZeroForgettingSU8ContinualEngine`, `ClosedLoopQuantumSSLAndActiveEngine`, `ClosedLoopQAMDenoisedPipeline` | Each accepts `backend=`. The text pipeline takes `.run(data, readout=readout, seed=seed)`. The numerical studies take `.run(seed=seed)`. The combined engine exposes them as `petz_kl`, `qcl_su8`, `ssl_active`, and `qam_oov`. |
| `CharacterQuantumEncoder` | Accepts a vocabulary, `QuantumEncodingConfig`, and optional seed. `.encode_text(text)` returns one `CharacterQuantumState` per encoded character. |
| `BornRulePOVMDecoder` | Takes a qubit count, vocabulary size, and `BornDecoderConfig`. `.born_probabilities(state)` returns one probability per outcome. |
| `export_to_openqml_circuit` | Accepts an array of shape `(layers, num_qubits, 3)` and a qubit count. Returns an `ir.Circuit` in OpenQML wire order. |

The HQ-QID backend names are `auto`, `cpu`, `numpy`, and `cuda`. The first
chooses the C99 extension if present and NumPy otherwise. Explicit `cpu` and
`cuda` require their corresponding runtime. The report fields are Python
scalars on every backend. See the [quantum AI guide](quantum-ai.md) for the
CUDA installation and the meaning of each field group.

## Common options

| Option | Meaning |
| --- | --- |
| `framework` | `torch`, `jax` or `flax`; model training integration |
| `backend` | Circuit execution selects a backend name or instance. Circuit `auto` uses the runtime policies. HQ-QID uses its own backend selection above. |
| `device` | Native tensor placement; defaults to the framework's available GPU/CPU policy |
| `method` | Algorithm choice. For example, `QuantRiskEstimator` accepts `classical` or `iqae_simulation`. |
| `max_memory_mb` | Estimated working-memory admission in MiB; excludes framework reserves and tapes |

A QPU executes compatible circuits. Classical projections, portfolio solvers
and optimizer state remain native tensor calculations. Recurrent density carries
require native execution; see the stateful-model guide for exporting unrolls.

`LindbladPlan`, `LindbladResult` and `LindbladUncertainty` are available from the
root namespace. Native `LindbladLayer` classes live in `openqml.interfaces.torch`
and `openqml.interfaces.flax`. See [controlled open-system layers](models.md#controlled-open-system-layers).
`Circuit.classical_set` and `CircuitBuilder.classical_set` assign a constant bit
and extend classical storage as needed. IR v5 serializes this operation.
`Circuit.while_loop(condition, body)` and its builder counterpart preserve
runtime control in IR v6. Its body can call `break_loop()` and `continue_loop()`.
[Runtime loops and addressed wires](interoperability.md#runtime-loops-and-addressed-wires)

## Input and failure contracts

Circuit entry points validate `Circuit` instances before backend dispatch.
Bindings require mappings; batch bindings require an iterable of mappings.
Model task/framework and conversion-format names require strings. Invalid
container types raise `ValidationError` rather than incidental attribute or
unhashable-container errors. Tensor subclasses retain their framework; a
framework's non-tensor Python objects are not treated as arrays.

| Failure | Exception |
| --- | --- |
| Invalid types, shapes, values or option names | `ValidationError` |
| Unsupported conversion semantics or format string | `ConversionError` with diagnostics |
| Optional SDK/framework import failure | `MissingDependencyError` with the integration and install command |
| Explicit HQ-QID backend unavailable on this machine | `BackendError` if the native CPU extension or compatible CUDA device is unavailable |
| Working-memory, qubit or arithmetic admission exceeded | `ResourceError` |
| Singular factorization or non-finite numerical primitive | `NumericalError` |
| Solver residual, allocation KKT or projection funding tolerance not met | `ConvergenceError`, a `NumericalError` subclass |

Checked `compile_compute` boundaries retain typed numerical failures. Raw native
JIT calls retain framework error behavior and may expose the internal NaN/error
status used by training checks. See [compute contracts](compute.md#numerical-contracts).

`QuantumMetricPlan.native_matvec`, `native_natural_gradient` and `spectral_step`
operate on native Torch/JAX parameter vectors. Their result types are
`NativeMetricResult` and `SpectralStepResult`. See [native quantum geometry](native-geometry.md)
for the metric convention, spectral block order, residual certificates and scope.

`quantum_fisher` returns `QuantumFisherPlan`, with the same native interfaces
for factorwise regularized SLD geometry of final density matrices. Set
`state_damping` separately from the natural-gradient solve's `damping`.

`DistanceAwareQNM` returns `DistanceAwareResult(step, state, natural, radius,
alignment, restarted)`. `DistanceAwareState` is an explicit native tensor tree.
`hybrid_qnm(model, ...)` creates a Torch optimizer for native unitary
`QuantumLayer` weights and classical parameters. It is also available from
`openqml.autodiff`; importing its factory does not load Torch.

`ShiftPlan.linearize` returns `ShiftLinearization` with forward values, an
explicit Jacobian and submission counts. External Torch/JAX layers opt in with
`gradient_method="batched-shift"`; see [hybrid training](hybrid-training.md) and [runtime](runtime.md).

## Circuit conversion

```python
import openqml as oq

result = oq.convert(oq.Circuit(2).h(0).cx(0, 1), target="openqasm3")
print(result.value)
```

`convert(value, target=..., bindings=None)` returns a `ConversionResult`.
`.value` contains the target object or text and `.circuit` exposes the circuit
used for conversion. Core targets are `ir`, `json`, `openqasm2`, and
`openqasm3`. Install the matching extra for SDK targets. Use `diagnose` on an
OpenQML `Circuit` to inspect a target's constraints, or `plan_conversion` to
import a source object once for repeated or partially bound exports.
[Interoperability](interoperability.md)

## Input validation

Expression `evaluate`, `bind` and `substitute` methods require mappings, including
for constant expressions. Derivatives require a valid parameter name. Malformed
expression fields and incompatible automatic-readout batch shapes raise
`ValidationError`; broadcast failures retain their original NumPy exception as
the cause.

Referenced expression bindings must contain real numeric scalars or NumPy,
Torch or JAX arrays. Boolean, complex, object and text values are rejected
before arithmetic. Native dtype/shape checks preserve tensors and gradients;
errors raised by a caller's mapping implementation remain caller errors.

For a native or automatic backend, `expectation` and `expectations` broadcast
`batch_shape` together with the shapes of the parameter bindings.

## Package organization

The implementation is grouped by responsibility. The root API remains the
shortest entry point; published module import paths resolve lazily to the same
canonical implementations.

| Package | Responsibility |
| --- | --- |
| `ir` | Circuit construction, expressions, observables and compiler passes |
| `compute` | Shared native primitives, contractions, admission and metadata caches |
| `sim` | Dense/structured simulation, measurement, mitigation and execution plans |
| `autodiff` | Differentiation, checked compilation, geometry and optimization |
| `qml` | Neural layers, hybrid architectures, supervised training and framework interfaces |
| `quantumai` | Research on state encoding, measurements, quantum learning, and channel recovery |
| `interop` | Conversion, semantics, SDK adapters and provider primitives |
| `runtime` | Scheduling, backend capabilities, costs, configuration and job recovery |
| `finance` | Portfolio allocation, backtests, risk estimation, pricing, and scenario generation |

For example, `openqml.simulator` and `openqml.sim.dense` identify the same
module. Compatibility does not create a second set of registries or classes.

## Application scope

Hybrid training, finance, and circuit execution use shared compute services for
supported contractions and compressed projections. HQ-QID also uses native
dense kernels for local state and channel studies. `openqml.sim.MPSBackend`
configures matrix-product readouts and exposes Schmidt truncation bounds.
Install `openqml[compute]` for optional contraction-path search.
[Shared compute kernel](compute.md)

## Compiled circuits

`compile_circuit(circuit,observables=None,backend="jax",...)` returns a callable
accepting a parameter mapping. With observables it returns native expectation
arrays; otherwise it returns a pure statevector. Use `backend="torch"` for
TorchInductor or `backend="jax"` for XLA. Gate dispatch, evolution and readout
are traced together. Compilation is explicit and the first invocation includes
tracing/code generation.

Pass `transform=jax.jacrev` or `transform=torch.func.jacrev` to compile a
derivative before the checked result boundary. The returned mapping uses the
input parameter names. The callable captures its compute policy, validates
batch admission before conversion, and raises finite-result failures at the
host boundary. Shapes are specialized by default; shape/dtype/device changes
can trigger additional compilation under the native compiler's rules.
Compiling a Torch transform requires PyTorch 2.4 or later. On PyTorch 2.2/2.3,
compiled circuit values still support ordinary autograd; supplying `transform`
raises `ValidationError` without changing global compiler settings.
See [execution lowering](compute.md#circuit-construction-and-execution-lowering).

## Supervised models

`oq.Model(...)` constructs a configuration without importing a training framework.
`fit(x,y,epochs=...,batch_size=...)` builds and trains a native hybrid network,
returning the same object. `predict(x)` returns NumPy results. Dimensions can be
inferred on first fit or supplied as `input_features` and `output_features`.
Pass Python lists, NumPy arrays, or tensors belonging to the selected framework.
NumPy memory-mapped inputs are validated in bounded chunks. Use
`iter_predict(x,batch_size=256,output="prediction")` to consume NumPy prediction
batches without collecting the complete output in memory. For a classifier,
set `output="probabilities"` to yield class probabilities.

| Task | Targets | Prediction |
| --- | --- | --- |
| `regression` | One scalar per sample position or an array with a trailing output axis | Scalar/vector predictions |
| `classification` | Integer class IDs on non-class output axes | Class IDs; `predict_proba` returns normalized probabilities |

Specify `output_features=1` for scalar sequence regression with targets `[B, T]`.
For custom tasks, register a plan factory with `openqml.qml.register_model_task`
before constructing a model or loading one of its checkpoints.

Supply observations and Hamiltonians from sources appropriate to the task;
datasets and molecular operators are external to the package. Large-workload
coverage and accuracy require validation on that workload. See
[external data](hybrid-training.md#external-data-and-bounded-prediction).

`num_qubits` and `quantum_depth` set each quantum cell's width and depth.
Available memory and the selected backend determine the executable size.

`framework="torch"` is the default. Install `openqml[torch]` for it;
`openqml[jax]` includes JAX and Optax, and `openqml[flax]` adds Flax. Input data
are converted in batches on the selected device. Training uses float32; use the
native interfaces for other precision policies. Prediction materializes NumPy
output; call the native module for differentiable inference.

Repeated `fit` calls preserve the native parameter tree and optimizer state.
`history` records each epoch's mean loss and accepted updates. The same
`microbatch_size` option works across all frameworks; changing it invalidates
only the relevant compiled update. Shuffling is off by default.

`fit(...,validation_data=(x_val,y_val),patience=5,min_delta=1e-5)` evaluates
held-out loss after each epoch. `patience` counts epochs without a reduction
greater than `min_delta`. With `restore_best=True` (the default), early stopping
restores parameters, optimizer, update counters and shuffle/framework RNG to
the best validation epoch, including when the epoch budget ends first.
`restore_best=False` retains the final training state. With validation data and
`patience=None`, training runs every requested epoch and records validation loss.
`history` retains all attempted epochs with optional `val_loss`; `best_epoch`
and `stopped_epoch` identify 1-based positions in that history for the latest fit.
Each fit starts a new monitoring window while preserving optimizer ownership.

`model.evaluate(x,y,batch_size=256)` returns the mean task loss in bounded batches.
It preserves the Torch module's training/evaluation mode and optimizer state.
Early stopping keeps one full training snapshot on the model's native device;
include that additional state in the training memory budget.

`model.save("model.oqm")` writes one atomic archive. Restore it with
`oq.Model.load("model.oqm",device="cpu",backend="auto")`; prediction works
immediately, and subsequent `fit` resumes the optimizer and shuffle sequence.
The archive includes the task, architecture, training state and history. Torch
state is stored as a JSON tree plus NumPy tensors; JAX/Flax retain their native
NPZ format. Loading uses no pickle object deserialization.
`max_bytes` bounds the uncompressed archive size on load (256 MiB by default).
Loading checks unique NPZ member names, bounded NPY headers, object-free dtypes
and declared tensor sizes before constructing the model or allocating tensor
payloads. Loading a registered task validates the saved architecture before
building the model. The JSON reader rejects duplicate fields and oversized input.
The training framework is retained; device and execution backend can be selected
again. Runtime/provider objects and credentials are not serialized. Custom
optimizers and distributed meshes should use their native checkpoint interfaces.

Supply `architecture=oq.HybridArchitecture(...)` for custom array-based
regression/classification. `model.module` and `model.trainer` expose native
forward calls, custom objectives, checkpointing and stateful execution. There
is no second optimizer or copied trainable parameter owner. Native APIs remain
appropriate for graph input dictionaries, explicit carries and specialized
training procedures.

## Serialization and conversion limits

`Circuit.to_json(indent=2,max_bytes=2_000_000)` bounds the serialized UTF-8
artifact. Expression expansion is checked before nested dictionaries are built.
`plan_conversion(...,max_output_bytes=2_000_000)` applies the same output
budget to JSON and OpenQASM targets, retaining it through bindings and sweeps.
The CLI exposes this control as `--max-output-bytes`.

## Parameter-sweep conversion

`plan.bind(mapping,partial=False)` returns a plan with bound source parameters.
`plan.iter_exports(rows,max_bindings=1024)` streams checked artifacts;
`plan.export_many(rows,...)` returns a tuple. Compatible symbolic targets reuse
prepared topology. See [interoperability](interoperability.md).

Native JAX/Flax network trainers accept
`trainer.load(path,max_bytes=256*2**20)`. Tensor archive headers and expanded sizes
are admitted before NumPy loading; duplicate JSON metadata fields are rejected.
`Model.load(...,max_bytes=...)` forwards the selected budget to its native loader.

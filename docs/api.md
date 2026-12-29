# Python API

The root `openqml` namespace exposes the public interfaces for hybrid models and circuit execution as well as quantitative finance. The `openqml.quantumai` namespace exposes native quantum state learning and channel recovery components. Optional training frameworks and quantum SDKs load lazily when requested so you can run the core library without installing every integration.

Use this page as a symbol reference. For installation and runnable walkthroughs, see [Getting started](TEN_MINUTE_GUIDE.md).

## Quantum AI APIs (`openqml.quantumai`)

The standard installation includes SciPy. Import these interfaces from `openqml.quantumai`.

### Native quantum state models

The study interfaces take explicit preparation and optimization settings. `MagnusSettings` controls the subword width, word fraction, initialization scale and spectral limit. `LudersProbe` accepts a density and two unit vectors. `FisherSchedule` specifies continual learning rates, damping, penalties and bounds. When no effects are given, the continual learner partitions the basis across contiguous class indices. Supply a complete POVM for other readouts. `MIPTStudy` and `ZenoStudy` hold measurement and feedback schedules.

| Symbol | Purpose |
| --- | --- |
| `QuantumChannelLearner` | Fits complete inputs with `fit` or `fit_records`. See [training on your data](quantum-ai.md#train-on-your-own-data). |
| `NativeQuantumAIConfig` | Configures the shared MPS input encoder with `num_qubits`, `born_order` and `encoding_layers` plus optional `max_bond_dim` or `max_memory_mb` limits on a chosen `factorization_device`. |
| `NativeQuantumStateAI` | Fits normalized class-prototype quantum states via `.fit(inputs, labels, epochs=epochs, learning_rate=lr, repulsion_scale=repulsion, lr_decay=decay)` and scores inputs via `.predict(item)`. Supports inspecting and saving learned MPS tensors. |
| `QuantumStateSequenceAI` | Fits input-target text pairs via `.fit(inputs, targets, epochs=epochs, learning_rate=lr)` or `.train_step(query, target, learning_rate=lr)`. Exposes `.condition(query)` for normalized output MPS states and `.generate(query, seed=seed)` for whole-sequence sampling. Checkpoints via `.save_quantum_weights(path)` and `.load_quantum_weights(path)`. |
| `QuantumSequenceOutput.reduced_density` | Traces out unselected sites in the output MPS and returns a density matrix in the requested wire order (`wires` with optional `max_memory_mb`). |
| `QuantumTransducerConfig` | Configures a state transducer (`bond_dim=8`). Setting `trace_preserving=True` trains a causal quantum memory channel with a complete instrument per input and terminates output at the first blank on `output.output_wires`. |
| `QuantumStateTransducer` | Learns shared amplitudes via `.fit(inputs, targets, iterations=steps)`. Supports `.condition_state(sites)` for entangled inputs and `.generate(query)` for whole-register measurements along with `.fidelity(query, target)` for exact probabilities. Pass `joint=True` on `.fit` and `.log_fidelity` to include projection success. |
| `QuantumChannelProgram`, `QuantumChannelStep` | Compose and train caller-defined local CPTP networks with named registers, rectangular Kraus operators, and optional shared weights. See [custom quantum process learning](quantum-ai.md#custom-quantum-process-learning). |
| `QuantumChannelReadout` | Compiles a fitted classifier's measurement through ordered `unitaries` and `kraus` evolution with Petz recovery. Call `.measure(output, wires=wires)` on a conditional MPS or `.probabilities(state)` on a statevector or density matrix. |
| `QuantumStateClassifier` | Fits states or parameter rows via `.fit(X, y)`. Exposes `.predict(X)` for class labels and `.score(X, y)` for accuracy along with `.transform(X)` for squared Bures distances in `classes_` order. |

### Encoders and closed-loop studies

| Symbol | Purpose |
| --- | --- |
| `CharacterQuantumEncoder` | Encodes text into one `CharacterQuantumState` per character via `.encode_text(text)` using a vocabulary and `QuantumEncodingConfig` with explicit `encoding_layers`. |
| `BornRulePOVMDecoder` | Takes a qubit count with vocabulary size and `BornDecoderConfig(readout_layers=layers)`. `.born_probabilities(state)` returns one probability per outcome. |
| `hardware_efficient_layer_spec` | Returns a `LayerSpec` matching the angle layout of `export_to_openqml_circuit`. The first `input_layers` take features and the remaining layers take trainable weights. |
| `export_to_openqml_circuit` | Converts an array of shape `(layers, num_qubits, 3)` and a qubit count into an `ir.Circuit` in OpenQML wire order. |
| `build_stabilizer_isometry` | Constructs a stabilizer encoding isometry from signed Pauli checks. See [code inputs](quantum-ai.md#supply-an-error-correcting-code). |
| `HolographicIsometryCode` | Wraps an orthonormal encoding matrix with explicit `local_dim`. See [code inputs](quantum-ai.md#supply-an-error-correcting-code). |
| `FloquetHoneycombDynamicalQECEngine` | Evaluates X/Y/Z pair checks and fault probes given `matchings` with `x_site` and `z_site`. |
| `QAMReadout` | Configures channel noise (`p_flip` and `p_depolarize`) with `readout_std` and `trials_per_class`. Set `subword_width`, `angle` and `decay` for the input rotations. Labels determine the register width. |
| `PureQuantumIntelligence` | Runs optical quantum intelligence studies from a supplied `optical` specification. See [optical studies](quantum-ai.md#optical-and-continual-studies). |
| `ApexAutonomousQuantumIntelligence` | Extends optical studies with an explicit `cooling` specification. See [optical studies](quantum-ai.md#optical-and-continual-studies). |
| `FullSLDQFIMContinualLearner` | Compares continual-learning updates on caller-supplied density matrices via `.run_continual_benchmark(tasks, task_steps=steps, schedule=schedule, effects=effects)`. |
| `QuantumOmegaClosedLoop` | Runs the full closed-loop suite via `.run_full_closedloop_benchmark(data, readout=readout, seed=seed, recovery=recovery, continual=continual, transfer=transfer)` and returns an `OmegaClosedLoopReport`. `.backend` reports the selected execution path. |
| `AdaptiveMirroredPetzAndKLSeesaw` | Standalone Petz recovery and KL-seesaw engine (`petz_kl` on `QuantumOmegaClosedLoop`). Executes via `.run(recovery)`. |
| `ZeroForgettingSU8ContinualEngine` | Standalone SU(8) continual-learning engine (`qcl_su8` on `QuantumOmegaClosedLoop`). Executes via `.run(continual)`. |
| `ClosedLoopQuantumSSLAndActiveEngine` | Standalone self-supervised and active-learning engine (`ssl_active` on `QuantumOmegaClosedLoop`). Executes via `.run(transfer)`. |
| `ClosedLoopQAMDenoisedPipeline` | Standalone QAM-denoised text readout pipeline (`qam_oov` on `QuantumOmegaClosedLoop`). Executes via `.run(data, readout=readout, seed=seed)`. |

### HQ-QID execution backends

Each closed-loop engine accepts a `backend` argument:

- `"auto"` selects the compiled C99 CPU extension when present and falls back to NumPy otherwise.
- `"cpu"` requires the native C99 CPU extension.
- `"numpy"` runs the pure NumPy reference path.
- `"cuda"` requires a compatible CUDA runtime.

All report fields return plain Python scalars on every backend. See the [quantum AI guide](quantum-ai.md) for CUDA installation details and metric definitions.

## High-level ML and finance APIs (`openqml`)

### Neural network layers and helpers

| Symbol | Purpose |
| --- | --- |
| `QuantumLinear` | Hybrid linear layer (`HybridLinear` is an alias) mapping `in_features` to `out_features` with optional residual shortcut and bias. |
| `QuantumResidualBlock` | Pre-LayerNorm residual block (`HybridResidualBlock` is an alias) preserving `dim` and scaling the trainable branch by `residual_scale`. |
| `HybridMLP` | Multi-layer hybrid network usable directly in NumPy or exported to PyTorch via `.to_torch()`. |
| `QuantumFeatureMap` | Feature map exposing `.fit(X)` and `.transform(X)` along with `.fit_transform(X)` and `.kernel_matrix(X1, X2=None)`. |
| `DropInConfig` | Frozen dataclass describing layer dimensions and circuit shape along with residual and bias settings. |
| `LayerSummary` | Structured summary object returned by `.summary()`. |
| `suggest_config` | `suggest_config(in_features, out_features, circuit_shape=None)` derives or validates circuit dimensions and returns an `AutoConfig`. |
| `embed_quantum_layer` | Replaces an `nn.Linear` layer in a PyTorch model in place while preserving input and output dimensions. Accepts `target_layer` and `circuit_shape` along with `residual` and `seed`. |

`QuantumLinear` and `QuantumResidualBlock` share the same export methods:

- `.forward(x)` runs NumPy inference.
- `.summary()` returns a `LayerSummary`.
- `.to_torch(dtype=None)` converts the layer into a PyTorch `nn.Module`.
- `.as_jax()` returns `(params, apply_fn)` for functional JAX.
- `.as_flax()` returns a Flax Linen module.

When `circuit_shape` is omitted, the width is the bit length needed to index the input features plus one reference state. The depth follows a binary reduction of that width. Pass `(width, depth)` explicitly to override both values.

`BuresWassersteinOTLayer.barycenter(operators)` minimizes the unconstrained Bures objective. For density operators, pass `preserve_trace=True` to preserve the weighted input trace.

### Tabular estimators

| Symbol | Purpose |
| --- | --- |
| `QuantumClassifier` | NumPy classifier (`HybridClassifier` is an alias) exposing `.fit(X, y)` and `.predict(X)` along with `.predict_proba(X)` and `.score(X, y)`. Infers `in_features` and `n_classes` on fit when omitted. |
| `QuantumRegressor` | NumPy regressor (`HybridRegressor` is an alias) exposing `.fit(X, y)` and `.predict(X)` along with `.score(X, y)`. Infers `in_features` on fit when omitted. |
| `list_models` | Lists available architecture names for `create_model`. |
| `create_model` | `create_model(architecture, **kwargs)` instantiates a named model architecture. |
| `Model` | High-level array trainer for PyTorch or JAX and Flax with built-in `regression` and `classification` tasks. |

`QuantumClassifier` and `QuantumRegressor` record one loss per epoch in `loss_history_`. The classifier tracks mean cross-entropy. The regressor tracks mean squared error on standardized targets. Both process rows in chunks and update weights once per epoch. In `predict_proba(X)`, column `i` corresponds to `classes_[i]` even when class labels are nonconsecutive.

### Quantitative finance interfaces

| Symbol | Purpose |
| --- | --- |
| `QuantPortfolioOptimizer` | `.optimize(returns)` returns portfolio weights and solver details. `.backtest(returns)` evaluates rolling allocations with weight drift and trading frictions (transaction costs and slippage). |
| `QuantRiskEstimator` | `.estimate(returns)` computes VaR and CVaR along with volatility and the execution path. Set `method="iqae_simulation"` to include simulated IQAE estimation. |
| `QuantAlphaSignal` | Predictive signal model exposing `.fit(features, forward_returns)` and `.predict(features)` along with `.information_coefficient(features, forward_returns)` and `.to_torch()`. |
| `optimize_cardinality_portfolio` | Solves portfolio weights under a fixed asset-count constraint. Returns `weights` and `selected_assets` along with `expected_return` and `volatility`. |

See the [Finance guide](finance.md) for input shapes and specialist pricing APIs.

## Common options

| Option | Meaning |
| --- | --- |
| `framework` | Selects the training integration (`"torch"` / `"jax"` / `"flax"`). |
| `backend` | Selects a circuit backend name or instance. `"auto"` applies runtime routing policies. HQ-QID uses its own backend selector described above. |
| `device` | Controls native tensor placement. Defaults to the framework's GPU/CPU policy. |
| `method` | Selects the algorithm variant (such as `"classical"` or `"iqae_simulation"` in `QuantRiskEstimator`). |
| `max_memory_mb` | Sets the working-memory admission ceiling in MiB (excluding framework reserves and autograd tapes). |

A QPU executes compatible circuits. Classical projections and optimizer state remain native tensor calculations. Recurrent density carries require native execution; see the stateful-model guide for exporting unrolls.

### Open systems and runtime control flow

- `LindbladPlan` and `LindbladResult` along with `LindbladUncertainty` are exported from the root namespace. Native `LindbladLayer` implementations live in `openqml.interfaces.torch` and `openqml.interfaces.flax`. See [controlled open-system layers](models.md#controlled-open-system-layers).
- `Circuit.classical_set` and `CircuitBuilder.classical_set` assign a constant classical bit and extend classical storage as needed. IR v5 serializes this operation.
- `Circuit.while_loop(condition, body)` and its builder counterpart preserve runtime control flow in IR v6. The loop body supports `break_loop()` and `continue_loop()`. See [Runtime loops and addressed wires](interoperability.md#runtime-loops-and-addressed-wires).

## Input validation and exceptions

Circuit entry points validate `Circuit` instances before backend dispatch. Parameter bindings require mappings. Batch bindings require an iterable of mappings. Model task names and conversion format names require strings. Invalid container types raise `ValidationError` rather than incidental attribute or unhashable-container errors. Tensor subclasses retain their framework. Non-tensor Python objects from a framework are not coerced into arrays.

| Failure condition | Exception |
| --- | --- |
| Invalid types or shapes or option names | `ValidationError` |
| Unsupported conversion semantics or format | `ConversionError` (includes diagnostics) |
| Missing optional SDK or training framework | `MissingDependencyError` (includes integration and install command) |
| Explicit HQ-QID backend unavailable locally | `BackendError` |
| Working-memory or qubit or arithmetic admission exceeded | `ResourceError` |
| Singular factorization or non-finite numerical primitive | `NumericalError` |
| Solver residual or KKT or funding tolerance not met | `ConvergenceError` (subclass of `NumericalError`) |

Checked `compile_compute` boundaries retain typed numerical failures. Raw native JIT calls follow framework error behavior and may surface the internal NaN/error status used by training checks. See [compute contracts](compute.md#numerical-contracts).

### Expressions and batch broadcasting

Expression `.evaluate` and `.bind` as well as `.substitute` require mappings even for constant expressions. Derivatives require a valid parameter name. Malformed expression fields and incompatible readout batch shapes raise `ValidationError`. Broadcast failures preserve the original NumPy exception as the cause.

Referenced expression bindings must be real numeric scalars or native arrays from supported frameworks:

- NumPy arrays
- PyTorch tensors
- JAX arrays

Non-numeric values are rejected before arithmetic:

- Booleans
- Complex numbers
- Python objects
- Text strings

Native dtype and shape checks preserve tensors and gradients. Errors raised by a caller's custom mapping implementation remain caller errors.

On native or automatic backends, `expectation` and `expectations` broadcast `batch_shape` together with parameter binding shapes.

## Native geometry and optimization

- `QuantumMetricPlan` provides `.native_matvec` and `.native_natural_gradient` along with `.spectral_step` on native PyTorch and JAX parameter vectors. Results return `NativeMetricResult` or `SpectralStepResult`. See [native quantum geometry](native-geometry.md) for metric conventions and residual certificates.
- `quantum_fisher` returns a `QuantumFisherPlan` with the same native interfaces for factorwise regularized SLD geometry on final density matrices. Configure `state_damping` separately from the natural-gradient solver's `damping`.
- `DistanceAwareQNM` returns `DistanceAwareResult` containing step state and alignment diagnostics. `DistanceAwareState` is an explicit native tensor tree.
- `hybrid_qnm(model)` builds a PyTorch optimizer for native unitary `QuantumLayer` weights and classical parameters. It is also exported from `openqml.autodiff` without importing PyTorch at import time.
- `ShiftPlan.linearize` returns `ShiftLinearization` with forward values and an explicit Jacobian plus submission counts. External PyTorch and JAX layers opt in via `gradient_method="batched-shift"`. See [hybrid training](hybrid-training.md) and [runtime](runtime.md).

## Circuit conversion and serialization

```python
import openqml as oq

result = oq.convert(oq.Circuit(2).h(0).cx(0, 1), target="openqasm3")
print(result.value)
```

`convert(value, target="openqasm3", bindings=None)` returns a `ConversionResult`. `.value` holds the converted object or text and `.circuit` holds the canonical circuit.

Built-in conversion targets:

- `ir`
- `json`
- `openqasm2`
- `openqasm3`

Install the matching optional extra for external SDK targets. Use `diagnose` on an OpenQML `Circuit` to inspect target constraints. Use `plan_conversion` to import a source circuit once for repeated or partially bound exports. See [Interoperability](interoperability.md).

### Output size limits

- `Circuit.to_json(indent=2, max_bytes=2_000_000)` bounds the serialized UTF-8 output and checks expression expansion before building nested dictionaries.
- `plan_conversion(source, target="openqasm3", max_output_bytes=2_000_000)` enforces the same byte budget across JSON and OpenQASM exports including bound sweeps. The CLI exposes this limit as `--max-output-bytes`.

### Parameter-sweep conversion

- `plan.bind(mapping, partial=False)` returns a new plan with bound source parameters.
- `plan.iter_exports(rows, max_bindings=1024)` streams checked export artifacts.
- `plan.export_many(rows)` returns all exports as a tuple.

Compatible symbolic targets reuse the prepared circuit topology across sweep rows.

## Compiled circuits

`compile_circuit(circuit, observables=None, backend="jax")` returns a callable that accepts a parameter mapping. With observables it returns native expectation arrays. Without observables it returns a pure statevector. Set `backend="torch"` for TorchInductor or `backend="jax"` for XLA. Gate dispatch and evolution trace together with readout. Compilation is explicit so the first call includes tracing and code generation.

Pass `transform=jax.jacrev` or `transform=torch.func.jacrev` to compile derivatives before the checked host boundary. The returned mapping uses the input parameter names. The compiled callable captures its compute policy and validates batch admission before conversion while raising finite-result errors at the host boundary. Input shapes are specialized by default so changing shape or dtype or device can trigger recompilation.

Compiling a PyTorch transform requires PyTorch 2.4 or later. On PyTorch 2.2 and 2.3, compiled circuit values still work with standard autograd while passing `transform` raises `ValidationError` without modifying global compiler settings. See [execution lowering](compute.md#circuit-construction-and-execution-lowering).

## Supervised models (`openqml.Model`)

`oq.Model(task="regression", framework="torch")` constructs a configuration without importing a training framework. Calling `.fit(x, y, epochs=20, batch_size=32)` builds and trains the native hybrid network and returns the model instance. Calling `.predict(x)` returns NumPy arrays.

Input and output widths are inferred on first fit or passed explicitly via `input_features` and `output_features`. Inputs can be Python lists or NumPy arrays or native tensors for the chosen framework. Memory-mapped NumPy arrays are validated in bounded chunks.

Use `.iter_predict(x, batch_size=256, output="prediction")` to stream NumPy prediction batches without materializing the full output in memory. For classifiers, set `output="probabilities"` to stream class probabilities.

| Task | Targets | Prediction |
| --- | --- | --- |
| `regression` | One scalar per sample position or an array with a trailing output axis | Scalar or vector predictions |
| `classification` | Integer class IDs on non-class output axes | Class IDs (`.predict_proba` returns normalized probabilities) |

Set `output_features=1` for scalar sequence regression with target shape `[B, T]`. For custom tasks, register a plan factory with `openqml.qml.register_model_task` before constructing a model or loading a checkpoint.

Datasets and molecular operators are external to OpenQML. Validate large-workload coverage and accuracy directly on your target workload. See [external data](hybrid-training.md#external-data-and-bounded-prediction).

### Frameworks and precision

- `framework="torch"` is the default (install `openqml[torch]`).
- `framework="jax"` requires `openqml[jax]` (includes JAX and Optax).
- `framework="flax"` requires `openqml[flax]`.

`num_qubits` and `quantum_depth` set each quantum cell's width and depth within available memory and backend limits. Input batches convert on the selected device. Training runs in `float32`; use the native layer interfaces for other precision policies. Prediction returns NumPy outputs; call the underlying native module for differentiable inference.

Repeated `.fit` calls preserve the native parameter tree and optimizer state. `.history` records each epoch's mean loss and accepted updates. `microbatch_size` works uniformly across frameworks and changing it invalidates only the affected compiled update. Shuffling is disabled by default.

### Early stopping and evaluation

Pass `validation_data=(x_val, y_val)` with `patience=5` and `min_delta=1e-5` to `.fit` to evaluate held-out loss after each epoch. `patience` counts epochs without an improvement greater than `min_delta`.

With `restore_best=True` (default), early stopping restores the full best-epoch state even when the epoch budget ends first:

- Model parameters
- Optimizer state
- Update counters
- Shuffle and framework RNG state

With `restore_best=False`, training keeps the final state. When `validation_data` is supplied with `patience=None`, training runs every requested epoch while recording validation loss. `.history` retains all attempted epochs with optional `val_loss`. `.best_epoch` and `.stopped_epoch` give 1-based positions for the latest fit. Each fit starts a fresh monitoring window while preserving optimizer ownership.

`model.evaluate(x, y, batch_size=256)` computes the mean task loss in bounded batches while preserving PyTorch train/eval mode and optimizer state. Early stopping keeps one full training snapshot on the model's native device so include that snapshot in your memory budget.

### Checkpointing (`Model.save` and `Model.load`)

`model.save("model.oqm")` writes a single atomic archive. Restore it with `oq.Model.load("model.oqm", device="cpu", backend="auto")`. Prediction works immediately and a follow-up `.fit` resumes the optimizer and shuffle sequence.

Each archive stores:

- Task configuration
- Model architecture
- Training and optimizer state
- Training history

PyTorch state saves as a JSON tree plus NumPy tensors. JAX and Flax retain their native NPZ format. Loading never uses pickle deserialization.

`max_bytes` bounds the uncompressed archive size on load (256 MiB by default). Before constructing the model or allocating tensor payloads, loading verifies:

- Unique NPZ member names
- Bounded NPY headers
- Object-free dtypes
- Declared tensor sizes

Loading a registered task validates the saved architecture before building the model. The JSON reader rejects duplicate fields and oversized payloads. Native JAX and Flax trainers also accept `trainer.load(path, max_bytes=256 * 2**20)` with the same admission checks, and `Model.load` forwards its `max_bytes` budget to the native loader.

The training framework is preserved on reload while `device` and `backend` can be reassigned. Runtime provider objects and credentials are never serialized. Custom optimizers and distributed meshes should use their native checkpoint interfaces.

### Custom hybrid architectures inside `Model`

Pass `architecture=oq.HybridArchitecture(depth=2)` to run custom array-based regression or classification inside `Model`. `model.module` and `model.trainer` expose the underlying native module and trainer directly without creating a second optimizer or copying trainable parameters. For graph dictionary inputs or explicit recurrent carries, use the native `HybridArchitecture` API directly.

## Package organization

The codebase is organized by responsibility. The root `openqml` namespace remains the shortest entry point while submodule paths resolve lazily to the same canonical implementations.

| Subpackage | Responsibility |
| --- | --- |
| `openqml.quantumai` | Native quantum state learning and channel recovery |
| `openqml.qml` | Hybrid neural layers and supervised training integrations |
| `openqml.autodiff` | Differentiation and quantum natural gradient geometry |
| `openqml.finance` | Portfolio optimization and risk estimation plus pricing |
| `openqml.ir` | Circuit IR and symbolic expressions plus compiler passes |
| `openqml.interop` | Circuit conversion and external quantum SDK adapters |
| `openqml.sim` | Dense and tensor-network simulation plus error mitigation |
| `openqml.compute` | Shared tensor contractions and memory admission caches |
| `openqml.runtime` | Multi-device scheduling and cost budgeting plus job recovery |

Compatibility aliases resolve to the exact same module objects (for example, `openqml.simulator` and `openqml.sim.dense` point to one canonical module) without duplicating registries or classes.

## Shared compute scope

Hybrid training and quantitative finance share the same compute kernels as circuit execution for supported contractions and compressed projections. HQ-QID also uses native dense kernels for local state and channel studies. `openqml.sim.MPSBackend` configures matrix-product readouts and exposes Schmidt truncation bounds. Install `openqml[compute]` for optional contraction-path search. See [Shared compute kernel](compute.md).

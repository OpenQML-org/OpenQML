# OpenQML

[Website](https://openqml.org/) · [Getting started](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [PyPI](https://pypi.org/project/openqml/)

OpenQML (Open Quantum Machine Learning) is an open-source Python library for research and development at the intersection of quantum computing, artificial intelligence and financial computation. It brings four areas into a common programming and execution environment: native quantum AI, quantum-classical hybrid AI, quantum-classical quantitative finance, and cross-framework quantum programming.

We want quantum computation to become a resource that developers can use without having to design a circuit for every problem. Models can be trained through familiar array and tensor interfaces; financial calculations can start with market data; and quantum programs can be imported from existing SDKs. When a task needs lower-level control, the same library exposes circuit operations, observables, state representations, gradients, and execution plans.

## Native quantum AI

We are designing a native quantum AI model distinct from the Transformer and autoregressive architectures of conventional AI. Rather than starting with a classical attention network and adding a quantum layer, this research starts with the mathematical objects of quantum information: states for representation, quantum channels for evolution, and measurements for inference.

[Read the HQ-QID research paper (PDF)](https://github.com/OpenQML-org/openqml/blob/main/docs/papers/OpenQMLHQQIDarXivEN.pdf)

### Representation, evolution and readout

A pure quantum state is a normalized complex vector; a mixed state is a positive semidefinite density matrix with unit trace. The research components use these objects to represent inputs, intermediate information and class prototypes. Character encoders map discrete symbols into parameterized state preparations. Position and character order can also contribute to the preparation, so the state depends on the encoded sequence rather than only its unordered contents.

A quantum channel transforms a density matrix by a sum of terms of the form `K[i] @ rho @ K[i].conj().T`, where the Kraus operators describe the operation. For a trace-preserving channel their adjoint products sum to the identity. This provides a common representation of reversible transformations, dissipation, noise and recovery. Measurements use positive operators whose probabilities follow the Born rule, `p[k] = Tr(E[k] @ rho)`. The current state-classification and readout methods operate on these probabilities or distances between quantum states.

### Learning, transfer and memory

HQ-QID v21 organizes the current research into four simulation studies. They share state, channel and geometry primitives but address different learning problems.

| Research area | Principle and implementation |
| --- | --- |
| Channel recovery and coding | Petz-type recovery maps use the channel and a reference state to recover information lost under noise. Polar projections help enforce isometry constraints, and the photon-loss study alternates recovery updates with a code-isometry update guided by the Knill-Laflamme condition. |
| Continual learning | A parameterized SU(8) evolution learns successive tasks. The symmetric logarithmic derivative quantum Fisher information matrix (SLD-QFIM) identifies parameter directions that substantially change earlier states. A spectral update attenuates those directions, while replay contributes gradients from selected previous examples. |
| Few-shot transfer and active learning | A regularized Hilbert-Schmidt eigenproblem learns a subspace from unlabeled state pairs. Class prototypes are Bures-Wasserstein barycenters of density matrices, and classification uses their state distances. Active-learning scores use leverage, marginal Holevo information and quantum Fisher information to select informative states. |
| Associative memory and subword readout | A Kraus map is applied to noisy states before measurement. The character-group encoder composes SU(4) transformations in order; prototype distances and Born-rule readouts determine the predicted classes. |

`QuantumStateClassifier` accepts labeled normalized statevectors, density matrices or the outputs of a parameterized circuit. `CharacterQuantumEncoder`, `BornRulePOVMDecoder` and recovery components can be used independently. `QuantumOmegaClosedLoopV21` provides the four studies and their numerical reports. Several encoders and channels can also return OpenQML circuits for simulation or supported cross-framework export.

The same research API uses OpenQML's C99 native CPU kernels when available, portable NumPy otherwise, and optional Triton CUDA kernels for eligible batched complex matrix products, channel evolution, state distances and derivative overlaps. SVD and eigendecomposition are delegated to NumPy on CPU or PyTorch on CUDA. Data preparation and the SU(8) training sweeps currently run on the CPU.

This is an active research program, not a completed general-purpose language model. The available studies concern small state spaces and specified simulated tasks; their results do not establish a general quantum advantage or large-scale language generation capability.

[Quantum AI architecture, mathematical interfaces and research components](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md)

## Quantum-classical hybrid AI

The hybrid AI interface treats quantum computation as one part of a trainable model. Instead of requiring the user to work directly with gates, OpenQML offers layers, feature maps and architecture specifications that can be used from PyTorch, JAX, Flax and NumPy. The classical and quantum parts are trained through the same loss function.

### How the hybrid computation works

A structured quantum cell transforms input features into circuit parameters. Parameterized gates prepare and evolve a state, and selected observable expectations produce real-valued features. A classical projection, residual connection or task head combines these features with the rest of the model. In a unitary cell, a readout takes the form `f(x, theta) = <psi(x, theta)|O|psi(x, theta)>`, where the encoded input and trainable parameters determine the state and O determines what is measured.

Gradients propagate through the input features, gate parameters and classical branches. On supported local paths OpenQML uses native PyTorch or JAX tensor differentiation; pure-state paths also support reversible adjoint differentiation and checkpointing. Parameter-shift or explicitly budgeted numerical readouts serve applicable external circuit executors. Quantum geometric optimization uses state sensitivities or Fisher information to account for the geometry of parameterized states rather than only Euclidean parameter coordinates.

The high-level `QuantumLinear` and `QuantumResidualBlock` interfaces expose trainable nonlinear feature transformations and optional classical residual paths. `QuantumClassifier`, `QuantumRegressor` and `QuantumFeatureMap` provide array-based estimation. The more flexible `HybridArchitecture` describes reusable quantum cells, projections, parameter layout, operators, and resource policies independently of the training framework.

### Model families and their computational structure

| Model family | Principle |
| --- | --- |
| Convolution | A shared quantum filter processes spatial or temporal windows. QCNN cells alternate shared SU(4) gates and pooling that removes inactive wires from later gates and readouts, representing the reduced state without postselection. |
| Attention | Quantum query, key and value branches produce features for Gaussian or linear attention. In the shared-state variant, a learned Pauli channel acts on local reduced states; their Hilbert-Schmidt overlaps define a positive kernel. Sufficient statistics compute normalized linear/state attention without constructing the entire pairwise score matrix. |
| Graph models | A shared circuit evaluates node/edge features and optional geometric distances. Sparse scatter aggregation preserves node-permutation equivariance. An optional higher-order pair-state model uses factorized classical contractions instead of evaluating a circuit for every node triple. |
| Stateful and generative models | A density matrix can carry information over recurrent steps through input-conditioned CPTP evolution. Conditional Born generators produce outcome distributions. Separate hybrid sequence and diffusion models expose explicit readouts or channels. |
| Controlled open systems | Lindblad-based models project input features into Hamiltonian controls and nonnegative dissipation rates. Local CPTP propagators and symmetric splitting evolve the density carry, with bounds for declared splitting or parameter uncertainty. |

A hybrid model is not inherently faster or more accurate than a classical model. The relevance of a quantum feature map, circuit operation or representation depends on the task, available hardware, data encoding cost, required accuracy and training budget.

[Model architectures](https://github.com/OpenQML-org/OpenQML/blob/main/docs/models.md) · [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) · [Differentiable hybrid training](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md) · [Quantum geometry](https://github.com/OpenQML-org/OpenQML/blob/main/docs/native-geometry.md) · [Stateful and generative models](https://github.com/OpenQML-org/OpenQML/blob/main/docs/frontier-models.md)

## Quantum-classical quantitative finance

The finance module focuses on constrained optimization and probabilistic estimation in portfolio allocation, market risk and derivatives pricing. It combines conventional statistical models and numerical optimization with circuit-based algorithms where the problem admits a suitable encoding.

### Allocation under constraints

Portfolio optimization starts with expected returns, a covariance matrix, and constraints on holdings or weights. The mean-variance objective balances expected return against a quadratic risk penalty of the form `w.T @ covariance @ w`, with turnover penalties and constraints available in the appropriate solver. When the number of selected assets is fixed, the subset selection becomes a discrete optimization problem.

`CardinalityProblem` and `CardinalityQAOAPlan` encode supported fixed-cardinality objectives using binary variables and quantum circuits. With the Ising representation, each binary variable maps to a Pauli-Z term. The QAOA circuit alternates phase evolution under the cost objective with mixing evolution, while a classical optimizer adjusts circuit angles using expectation values or sampled candidates. A cardinality-preserving mixer can restrict the search to the feasible number of assets. A selected subset can then be passed to continuous weight optimization.

`QuantPortfolioOptimizer` also provides classical allocation methods, position constraints and rolling backtests. It estimates weights using past data only, evaluates subsequent returns, and applies configured turnover, transaction costs and slippage. The result reports the chosen execution method rather than treating every allocation as quantum.

### Probability estimation, tail risk and pricing

For a finite set of market scenarios, let `p[i]` be their probabilities and `f[i]` a normalized payoff in the interval from zero to one. A state preparation encodes the scenario distribution; a controlled rotation on an objective qubit encodes the payoff. Measuring that qubit yields a success probability equal to the weighted mean `sum(p[i] * f[i])`. Iterative quantum amplitude estimation (IQAE) estimates that probability using repeated amplification circuits and a statistical interval, without requiring quantum phase estimation.

A related construction estimates the cumulative distribution of losses by encoding a threshold indicator. Value at risk (VaR) is obtained from the relevant quantile, and conditional value at risk (CVaR), or expected shortfall, uses the excess loss beyond that threshold. The payoff oracle can instead estimate a discounted derivative payoff. `QuantumTailRiskEstimator`, `PayoffOraclePlan` and `QuantRiskEstimator` expose these interfaces and report the actual estimation path.

Other financial plans address stochastic-volatility pricing, option sensitivities, credit losses, dependence modeling and decision-focused distributionally robust allocation. Refer to their individual documentation for inputs, assumptions and supported execution methods.

The ideal oracle-query properties of amplitude estimation do not include the full cost of loading market data, constructing a payoff oracle, executing circuits or performing classical optimization. Classical simulation is not evidence of end-to-end quantum speedup, and the library retains classical paths where appropriate.

[Portfolio optimization, risk, pricing and finance modules](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md)

## Cross-framework quantum programming

Different quantum SDKs represent circuits, symbolic parameters, wire order, measurements and classical control differently. OpenQML uses a common intermediate representation (IR) to separate the meaning of a quantum program from its source and target SDK.

### Conversion and compilation

The importer maps supported source operations into OpenQML's circuit representation, preserving the parameter expressions, gate data, wire mapping, measurement order and supported control information. That representation is then analyzed and lowered to the target framework. This reduces the need to maintain a different direct converter for every pair of SDKs.

The same IR is used for local execution and numerical readouts. In particular, a circuit's symbolic parameters can remain unbound while its topology and conversion plan are prepared. `plan_conversion` reuses that preparation across parameter assignments instead of importing the program anew for every value.

| Interface | Purpose |
| --- | --- |
| `convert(source, target=...)` | Import or export supported circuits and OpenQASM programs. |
| `plan_conversion(source, target=...)` | Prepare a reusable conversion, then bind or export different parameter values. |
| `diagnose(circuit, target)` | Identify unsupported operations and semantic restrictions before conversion. |
| `interop_capabilities(target)` | Inspect target support for measurements, classical branches, loops and other features. |

OpenQML connects Qiskit, PennyLane, Cirq and OpenQASM, including supported symbolic gate forms, deferred modifiers and classical assignments. Its dynamic program representation can express certain runtime loops and addressed wires. Whether those semantics can be exported depends on the target SDK. Unsupported host-language expressions, callbacks or control constructs are rejected with diagnostics rather than silently changing their meaning.

[Intermediate representation, supported operations and conversion semantics](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md)

## Shared computing and execution engine

The research, machine learning, finance and interoperability interfaces build on the same numerical and circuit execution foundation. OpenQML provides a native C99 CPU extension, optional CUDA execution with Triton and supported NVIDIA integrations, portable NumPy implementations, and native tensor paths for differentiable computation.

### Execution methods

| Method | Computing principle and use |
| --- | --- |
| Dense statevector | Maintains the complex amplitudes of a pure state. Local gates act by small matrix products over selected axes rather than constructing a full-register gate matrix. Dense storage is proportional to 2 raised to the number of qubits. |
| Density matrix | Maintains a mixed state, enabling explicit channel, reset and measurement evolution. Kraus maps combine local matrix operations; the dense representation requires 4 raised to the number of qubits. |
| Matrix-product states and tensor networks | Factor the quantum state into tensors joined by bonds. Local operations update adjacent tensors, with routing for nonadjacent wires. Exact execution keeps the necessary ranks; optional Schmidt truncation uses discarded singular-value weights to bound declared readout errors. Complexity depends on entanglement and contraction structure. |
| Sparse Pauli propagation | Evolves observable terms backwards through the adjoint operations rather than always evolving a full state forwards. Clifford operations transform Pauli words exactly; non-Clifford gates and channels can expand the set of terms. Sparse execution is efficient only while the frontier remains manageable. |
| Compiled native tensor paths | Capture circuit evolution and selected readouts through PyTorch or JAX compilation. Reuse topology across parameter batches, maintain supported device placement and differentiation, and choose available precision and workspace policies. |

The runtime considers the requested output, circuit structure, backend capabilities and memory budget. A local expectation or reduced state may have very different computational requirements from returning the entire quantum state. Causal-cone reduction can exclude gates that cannot affect a declared readout, while shared contraction environments and structural plans can reduce repeated work.

For pure unitary evolution, the reversible adjoint path reconstructs prior states using inverse gates during the backward sweep, reducing the need to store every forward activation. Other paths use checkpointing, framework autodiff or explicit gradient estimation according to the operation and backend. These are distinct execution contracts with their own numerical and resource limits.

[Compute kernels and contraction planning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/compute.md) · [Runtime dispatch, GPU execution and readouts](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) · [Training and gradients](https://github.com/OpenQML-org/OpenQML/blob/main/docs/hybrid-training.md)

## Installation

Python 3.10 or later is required. NumPy and SciPy are standard dependencies, and the core installation does not require an external quantum SDK or a machine learning framework.

```bash
python -m pip install -U openqml
```

```python
import openqml as oq
```

Install additional integrations for the workflow you need.

| Workflow | Installation |
| --- | --- |
| PyTorch | `python -m pip install "openqml[torch]"` |
| JAX | `python -m pip install "openqml[jax]"` |
| Flax | `python -m pip install "openqml[flax]"` |
| Qiskit | `python -m pip install "openqml[qiskit]"` |
| PennyLane | `python -m pip install "openqml[pennylane]"` |
| Cirq | `python -m pip install "openqml[cirq]"` |
| OpenQASM parsing and SDK integration | `python -m pip install "openqml[qasm]"` |
| Supported NVIDIA CUDA devices on Linux x86-64 | `python -m pip install "openqml[gpu]"` |
| Tensor contraction path search | `python -m pip install "openqml[compute]"` |

Use `python -m openqml doctor --table` to inspect the environment and available execution paths.

## Where to start

| Your task | Public API | Documentation |
| --- | --- | --- |
| Encode characters or classify quantum states | `CharacterQuantumEncoder`, `QuantumStateClassifier` | [Quantum AI](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md) |
| Explore native quantum AI components and studies | `QuantumOmegaClosedLoopV21` | [HQ-QID v21](https://github.com/OpenQML-org/OpenQML/blob/main/docs/quantum-ai.md#hq-qid-v21) |
| Train a feature layer or structured model | `QuantumLinear`, `HybridArchitecture` | [Deep learning](https://github.com/OpenQML-org/OpenQML/blob/main/docs/deep-learning.md) |
| Estimate asset allocation or risk | `QuantPortfolioOptimizer`, `QuantRiskEstimator` | [Finance](https://github.com/OpenQML-org/OpenQML/blob/main/docs/finance.md) |
| Convert or execute circuit programs | `convert`, `plan_conversion`, `statevector`, `expectation` | [Programming](https://github.com/OpenQML-org/OpenQML/blob/main/docs/interoperability.md) · [Runtime](https://github.com/OpenQML-org/OpenQML/blob/main/docs/runtime.md) |

[Getting started](https://github.com/OpenQML-org/OpenQML/blob/main/docs/TEN_MINUTE_GUIDE.md) · [Python API](https://github.com/OpenQML-org/OpenQML/blob/main/docs/api.md) · [Examples](https://github.com/OpenQML-org/OpenQML/tree/main/examples) · [Apache 2.0 License](https://github.com/OpenQML-org/OpenQML/blob/main/LICENSE)

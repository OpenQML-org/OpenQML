# Quantum AI research

We are designing a native quantum AI model distinct from the Transformer
and autoregressive architectures of conventional AI. The direction explores
how information can be encoded in quantum states, transformed by quantum
channels and read through measurement, rather than relying on conventional
attention or token-by-token generation.

The current implementation is a collection of research components and
simulation studies, not a finished general-purpose quantum language model.
HQ-QID combines channel recovery, continual learning, few-shot
transfer and associative memory. The individual `openqml.quantum_ai`
interfaces also support character-state encoding, quantum-state
classification, and measurement. Selected numerical operations can run on
OpenQML's native CPU or optional CUDA kernels, and components with circuit
exports can be used directly in its common execution and conversion layer.

[Python API](api.md#quantum-ai-research-apis)

## Trainable quantum-state sequence model

`QuantumStateSequenceAI` learns a pure joint state $|W\rangle$ on an input
register and an independently sized output register. Its only learned
parameter is the set of complex MPS site tensors of $|W\rangle$. The
input encoder converts text or numerical vectors directly to $|x\rangle$;
there is no trained classical embedding. The encoder is a feature map,
not an injective representation of arbitrary inputs.

The unnormalized conditional output is
$|v_x\rangle=(\langle x|\otimes I)|W\rangle$. Its squared norm is the
success probability of that projection. After normalization, measuring
the output register gives a joint distribution over framed UTF-8
bitstrings. A simulator can sample that single joint distribution by
conditional measurements; it does not invoke an autoregressive model
or feed generated text back into the model.

Training uses the conditional fidelity
$F=|\langle y|v_x/\|v_x\|\rangle|^2$. A phase-aligned tangent update
moves the joint state toward the target output, then compresses the
result with QR/SVD and restores its unit norm. Checkpoints store the
complex amplitudes and the configuration, not the training answers.

```python
from openqml import (
    NativeQuantumAIConfig,
    QuantumSequenceConfig,
    QuantumStateSequenceAI,
)

model = QuantumStateSequenceAI(
    QuantumSequenceConfig(
        input=NativeQuantumAIConfig(
            num_qubits=128,
            max_memory_mb=256,
            max_bond_dim=None,
        ),
        output_qubits=73,
    )
)
report = model.fit(
    ["quantum entanglement", "portfolio risk"],
    ["quantum", "finance"],
    epochs=12,
    learning_rate=0.5,
)
answer = model.generate("quantum entanglement", seed=7)
conditional = model.condition("quantum entanglement")
print(answer, conditional.log_success_probability)
print(report.loss_history)
model.save_quantum_weights("joint-state.npz")
```

The output register uses nine bits per UTF-8 byte and one termination
bit, so configure its width for the desired answer length. Invalid
measured frames raise a validation error. The model does not yet provide
general reasoning, unconstrained text generation, or a physically
prepared QPU state. Very low projection success probabilities also
make direct hardware postselection impractical.

**Resources and performance.** Both register widths accept positive
integers. `max_bond_dim=None` permits rank growth subject to the memory
policy; an explicit value caps MPS bond rank, not qubit count. Dense
states still require exponential storage and highly entangled MPS can
also grow exponentially. Memory admission estimates tensor and local
factorization storage rather than enforcing an operating-system RSS
limit. By default, the available-memory policy is used, unless
`max_memory_mb` is set. CPU kernels handle small bonds, while larger
contractions use BLAS and LAPACK; set `factorization_device="cuda"` to
offload sufficiently large local QR/SVD factorizations through the
shared Torch compute kernel (the MPS itself remains host-resident).
The default `openqml.sim.MPSBackend()` uses memory-derived limits rather than
fixed rank, operation-count or work-count ceilings. Callers may set explicit
limits for bounded execution.

`FullQuantumAIConfig` no longer silently subsamples input text or limits
the knowledge subspace to 64 entries. Its exact dense knowledge retrieval
requires quadratic workspace in the number of entries and raises a resource
error if that workspace does not fit. The vector path applies the diagonal
Gibbs operator directly, without constructing an identity or Gram matrix.
The standalone Magnus and Riemannian semantic learners accept a configurable
Hilbert dimension; their dense Lie basis and QFIM remain memory-intensive.

The earlier `NativeQuantumStateAI` API provides a separate supervised
prototype model with normalized fidelity scores and label-associated
responses. It now supports streamed text, bounded training caches,
stable logarithmic overlaps, and pickle-free checkpoints. It does not
produce novel answer text. Older object-metadata checkpoints can be
loaded with `trusted_legacy=True` only when their origin is trusted.
An explicitly configured token limit now raises an error rather than
silently dropping the suffix; the improved Unicode encoder may change
predictions from older checkpoints.

Related methods: Stoudenmire and Schwab,
[Supervised Learning with Tensor Networks](https://arxiv.org/abs/1605.05775)
(2016); Han et al.,
[Unsupervised Generative Modeling Using Matrix Product States](https://doi.org/10.1103/PhysRevX.8.031012)
(2018). The conditional state update above is OpenQML's implementation;
these papers describe the broader tensor-network learning approach.

## Architectural principles

The proposed research architecture separates four roles: state preparation,
state evolution, a learning rule, and measurement. These components share
quantum information objects rather than a conventional token-attention stack.
The available APIs do not yet form a general-purpose non-autoregressive
generative model.

**State preparation.** A pure input is represented by a normalized vector
$|\psi\rangle$; mixed-state inputs use a density operator
$\rho \succeq 0$, $\operatorname{Tr}\rho=1$. The character encoder prepares
states using trainable rotations and a position-dependent representation.
The subword study instead combines SU(4) transformations associated with
character groups in their input order. Multiplication order matters because
the transformations need not commute.

**Channels and recovery.** A completely positive trace-preserving (CPTP) map
$\mathcal N(\rho)=\sum_i K_i\rho K_i^\dagger$ models both reversible evolution
and information loss. For a reference state $\sigma$, the unrotated Petz map
has the form

$
\mathcal R_{\sigma,\mathcal N}(X)
=\sigma^{1/2}\,\mathcal N^\dagger\!\left(
\mathcal N(\sigma)^{-1/2}X\mathcal N(\sigma)^{-1/2}
\right)\sigma^{1/2},
$

with inverses understood on the supported subspace. The HQ-QID recovery study
also evaluates rotations and polar-projected recovery updates; the bosonic
study optimizes a truncated code isometry together with its recovery. The
Knill-Laflamme residual quantifies how close the modeled error operators are
to satisfying the code condition. Neither a recovery map nor the residual
implies that an arbitrary unknown state can be recovered from arbitrary noise.

**Learning and classification.** Fisher geometry quantifies how a state
changes when its model parameters change. In the continual-learning study,
an eigendecomposition of the accumulated SLD-QFIM identifies parameter
directions associated with changes to previously learned states. The
spectral attenuation and replay terms implement the update described below.
For transfer and classification, the squared Bures-Wasserstein distance
between trace-one density matrices is

$
d_{\mathrm{BW}}^2(\rho,\sigma)
=2-2\operatorname{Tr}\sqrt{\sqrt{\rho}\,\sigma\,\sqrt{\rho}}.
$

A Bures barycenter is a prototype minimizing the sum of these squared
distances to the training states of a class. The classifier evaluates the
distance to each prototype and chooses the nearest. Active-learning scores
consider information about the candidate state ensemble and its features.

**Measurement.** A positive operator-valued measure (POVM) consists of
positive operators $E_k$ that sum to the identity. The Born probability
$p_k=\operatorname{Tr}(E_k\rho)$ supplies an outcome distribution. The
measurement interface can return these probabilities directly. In the
associative-memory study, a channel acts before the readout; the reported
fidelity and classification accuracy describe the simulated task rather
than an established general memory capacity.

The implementation exposes these mechanisms separately so that new
state preparations, measurements and circuit exports can be investigated
without coupling every experiment to one complete model.

## Install and run

The standard installation includes SciPy and the CPU implementations.

```bash
python -m pip install -U openqml
```

Use `python -m openqml doctor --check-imports --report` to check the
installation. The
[HQ-QID example script](../examples/demo_quantum_omega_closedloop.py) can be
run from the root of a source checkout.

## Classify your own data

`QuantumStateClassifier` uses the Bures barycenter method from the HQ-QID
transfer study. Each class has one prototype. Prediction selects the closest
prototype, and `transform` returns the squared distances in `classes_` order.
The example below fits four labeled inputs and predicts two new ones.

```python
import openqml as oq

circuit = oq.Circuit(2).ry(oq.Parameter("theta"), 0).cx(0, 1)
model = oq.QuantumStateClassifier(circuit, wires=(1,))
model.fit([[0.0], [0.1], [3.0], [3.1]], ["low", "low", "high", "high"])
print(model.predict([[0.3], [2.9]]).tolist())  # ['low', 'high']
```

With a circuit, each row supplies one value per parameter in
`model.circuit.parameters` order. OpenQML converts supported external circuits
to its IR once. Without a circuit, pass an array of normalized statevectors
of shape `(samples, dimension)`, a batch of density matrices of shape
`(samples, dimension, dimension)`, or the results of `encoder.encode_text`.
Wrap a single density matrix in a list to keep the sample axis.

By default, the classifier uses the whole state. To read a small subsystem,
pass `wires` in the order you want, most significant first. The local planner
evaluates the Pauli terms needed to reconstruct that subsystem. For `k`
selected wires there are `4**k` terms. Cost also depends on the gates that
influence those wires. The memory budget applies to the modeled work arrays.

## HQ-QID closed-loop studies

`QuantumOmegaClosedLoop` runs four studies on inputs it constructs with the
specified seed. The combined run returns an `OmegaClosedLoopReport`. Call
`.run(seed=…)` on an individual study to get just that study's metrics.
[Source](../src/openqml/quantum_ai/quantum_omega_closedloop.py)

| Study | Model and task | Report fields to inspect |
| --- | --- | --- |
| Channel recovery (`petz_kl`) | Fit a rotated Petz map for a two-qubit channel with coherent drift, biased amplitude damping, and dephasing. The fit uses a fixed prior and projects the recovery operators with a polar decomposition. The photon-loss study alternates recovery and code-isometry updates in an 11-level Fock space. | `blind_polar_petz_fid` for mean fidelity on separately sampled input states, `bosonic_kl_after` for the Knill–Laflamme residual, and `bosonic_cptp_err` for trace preservation. |
| Continual learning (`qcl_su8`) | Train a three-qubit SU(8) model with 99 parameters on four binary tasks in sequence. The update uses a spectral projection of the symmetric logarithmic derivative quantum Fisher information matrix (SLD-QFIM) and replay anchored to earlier states and readouts. | `su8_hybrid_qfish_acc` for final mean accuracy and `su8_hybrid_qfish_bwt` for backward transfer. |
| Few-shot transfer and active learning (`ssl_active`) | Learn a subspace from unlabeled state pairs with a regularized Hilbert–Schmidt eigenproblem. Classify new states using Bures–Wasserstein distances to class barycenters with two labels per class. The separate active-learning study scores its pool using leverage, marginal Holevo information, and quantum Fisher information. | `ssl_ood_pretrained_acc` for transfer accuracy and `active_final_acc` for accuracy after five active queries in the simulated pool. |
| Associative memory and subword readout (`qam_oov`) | Apply a fixed Kraus channel before reading out noisy states. The subword encoder multiplies SU(4) transformations in character-group order, and compares held-out word variants with class prototypes by Bures–Wasserstein distance. | `qam_denoised_fid` and `qam_denoised_acc` for the readout study. `subword_oov_acc` measures held-out words, and `subword_order_dist` measures the Frobenius distance between two orderings. |

```python
from openqml.quantum_ai import QuantumOmegaClosedLoop

engine = QuantumOmegaClosedLoop()
report = engine.run_full_closedloop_benchmark(seed=21)
print(engine.backend)
print(report.bosonic_kl_after, report.bosonic_cptp_err)
print(report.su8_hybrid_qfish_acc, report.su8_hybrid_qfish_bwt)
print(report.ssl_ood_pretrained_acc, report.active_final_acc)
print(report.qam_denoised_fid, report.subword_order_dist)
```

Use `report.to_dict()` for JSON output. To fit your own data with the same
backend, create the classifier with `engine.ssl_active.classifier(circuit, wires=(1,))`.
The studies use generated samples and do not modify your fitted classifier.

Accuracy fields are fractions. Backward transfer is the mean change in
earlier-task accuracy between learning each task and finishing the sequence.
A negative value indicates a drop. Report values describe the generated
states, tasks, and noise for the chosen seed.

## Choose a backend

| Option | Execution |
| --- | --- |
| `auto` | Selects the OpenQML C99 CPU extension when installed, otherwise NumPy. |
| `cpu` | Requires the compiled C99 extension. |
| `numpy` | Uses the portable NumPy path. |
| `cuda` | Uses the current NVIDIA device. Requires a CUDA-enabled PyTorch build, Triton 3.4 or later, and compute capability 8.0 or newer. |

Install `openqml[gpu]` for the packaged CUDA dependencies on Linux
x86-64, then construct `QuantumOmegaClosedLoop(backend="cuda")`. The
individual study constructors accept the same option. Read `engine.backend`
to confirm the selected path.

The C99 and Triton kernels handle batched matrix products for Kraus channels,
Stiefel updates, Bures–Wasserstein calculations, and SU(4) encoding. They also
assemble state and derivative overlaps for active learning and the SLD-QFIM.
NumPy handles SVD and eigendecompositions on the CPU. On the CUDA path,
PyTorch handles those decompositions on the device. The numerical work uses
double precision. Data generation and the SU(8) training sweeps run on the CPU.
[Compute kernels](compute.md#dense-quantum-ai-kernels)

## Mathematical interfaces

Kraus operators $K_i$ evolve a density matrix as
$\rho' = \sum_i K_i\rho K_i^\dagger$. The reported trace-preservation error is
$\lVert\sum_i K_i^\dagger K_i - I\rVert_F$. The bosonic code also measures how
far the operators $V^\dagger K_i^\dagger K_j V$ deviate from scalar multiples of
the logical identity for the first three loss operators in the truncated model.
The code isometry $V$ is projected so that $V^\dagger V$ stays close to identity.
The recovery update uses a small proximal term anchored to the previous
isometry to stabilize directions with zero singular values.

For the continual-learning update, an eigenvalue $\lambda_i$ of the accumulated
Fisher matrix receives a weight $\gamma/(\lambda_i+\gamma)$. This reduces the
new-task step in directions that strongly change previous states. The replay
term adds gradients based on fidelity and readout probabilities of selected
examples from past tasks.

The Born readout evaluates $p_k = \operatorname{Tr}(E_k\rho')$ for measurement
operators $E_k$. The optical study adds simulated detector noise to the readout
scores before comparing the predicted labels with the generated labels. The
subword study uses nearest class prototypes and measures the change from
reversing token order on the full complex density matrices.

## Use individual components

| Task | API |
| --- | --- |
| Turn Unicode characters into statevectors or density matrices | `CharacterQuantumVocabulary`, `CharacterQuantumEncoder`, `QuantumEncodingConfig` |
| Get outcome probabilities for a state | `BornRulePOVMDecoder.born_probabilities`, `pretty_good_measurement_povm` |
| Align source and target state ensembles | `fit_unitary_domain_adapter`, `fit_kraus_domain_adapter` |
| Build a Fisher subspace or choose an informative state | `qfim_pure_state`, `build_qfim_subspace`, `select_epistemic_query` |
| Inspect noise, recovery, or state representations | `petz_recovery_map`, `PetzBayesianRetrodictionEngine`, `LPDOState` |
| Return a circuit for the layered rotation and CNOT-ring ansatz | `export_to_openqml_circuit(params, num_qubits)` |

### Connect encoders and channels to a circuit

```python
import numpy as np
import openqml as oq

vocab = oq.CharacterQuantumVocabulary().fit_texts(["quantum"])
encoder = oq.CharacterQuantumEncoder(vocab, oq.QuantumEncodingConfig(num_qubits=2))
token = vocab.encode_chars("q")[0]
prepared = encoder.to_circuit(token, position=0)
engine = oq.QuantumOmegaClosedLoop()
channel = engine.petz_kl.to_circuit(sigma=np.eye(4) / 4)
rho = oq.density_matrix(prepared.compose(channel))
print(rho.trace().real)
```

The encoder includes the position and current angles in the circuit. Call
`to_circuit` again after changing the parameters. Omit `sigma` for the
two-wire noise channel alone. Set `t` with `sigma` for a rotated Petz map.
`engine.qam_oov.to_circuit()` returns the three-wire associative memory
channel. Use `compose(block, qubits=(3, 0, 2))` to place it on chosen wires
of a larger circuit. Both channels use Kraus operators and yield density
matrices.

### Train the rotation layers

The export helper takes a real array shaped `(layers, num_qubits, 3)` in
`RZ–RY–RZ` gate order and returns an `openqml.ir.Circuit`. With at least two wires,
each layer ends with a CNOT ring. The circuit can be simulated using
`openqml.statevector` or exported using `openqml.convert`. See the [conversion guide](interoperability.md#quantum-ai-circuit-export).

For trainable angles, use `oq.hardware_efficient_layer_spec(num_qubits, layers)`.
Pass the flattened angles to `oq.LayerCheckpoint(spec, angles.ravel())`. With
`input_layers=1`, the first layer instead takes the features
`angles[0].ravel()` and the remaining angles are weights. The default readout
returns one Z expectation per wire. The same specification works with the
[PyTorch, JAX and Flax interfaces](hybrid-training.md).

HQ-QID covers two- and three-qubit states along with the 11-level photon-loss
model and the 12-dimensional transfer task. A dense statevector stores $2^n$
amplitudes, and a dense density matrix stores $4^n$ entries for $n$ qubits.
For trainable PyTorch, JAX, and Flax layers and their gradient options, see
[hybrid training](hybrid-training.md).

## Technical reading

- Knill and Laflamme derive the error-correction condition used to define the bosonic code residual. [A Theory of Quantum Error-Correcting Codes](https://arxiv.org/abs/quant-ph/9604034)
- Junge et al. describe recovery maps derived from a channel and a reference state. [Universal Recovery Maps and Approximate Sufficiency of Quantum Relative Entropy](https://doi.org/10.1007/s00023-018-0716-0)
- Stokes et al. explain how to use quantum-state geometry in parameter updates. [Quantum Natural Gradient](https://quantum-journal.org/papers/q-2020-05-25-269/)
- Chen and Zhang examine plasticity in continual quantum learning. [Intrinsic Preservation of Plasticity in Continual Quantum Learning](https://arxiv.org/abs/2511.17228)
- Bhatia, Jain, and Lim develop the matrix distance and barycenter used in the transfer study. [On the Bures–Wasserstein Distance Between Positive Definite Matrices](https://doi.org/10.1016/j.exmath.2018.01.002)
- Ding et al. study which quantum states to label when the number of labels is limited. [Quantum Active Learning](https://arxiv.org/abs/2405.18230)

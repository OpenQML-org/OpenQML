# Quantum AI research

[Python API](api.md#quantum-ai-research-apis)

`openqml.quantum_ai` models learning and inference with statevectors, density
matrices, quantum channels, and measurements. Use its component APIs to encode
text, construct a readout, align ensembles of quantum states, or study recovery
from a noise channel. HQ-QID v21 runs four simulation studies and collects their
metrics. The studies support the OpenQML C99 CPU extension, CUDA with Triton,
and NumPy. Other components also use SciPy.

## Install and run

From a checkout of OpenQML, install the quantum AI extra and run the example.

```bash
python -m pip install -e ".[quantum-ai]"
python examples/demo_hqqid_v21_omega_closedloop.py
```

Use `python -m openqml doctor --extra quantum-ai --check-imports --report` to
check the optional dependencies. Import the public namespace as
`from openqml import quantum_ai` to discover its entry points without loading
all of the numerical modules.

## HQ-QID v21

`QuantumOmegaClosedLoopV21` runs each study with the supplied random seed and
returns an `OmegaClosedLoopV21Report`. For an individual study, call `.run(seed=…)`
on `engine.petz_kl`, `engine.qcl_su8`, `engine.ssl_active`, or `engine.qam_oov`.
The studies construct their own input data. A call to the full suite returns
one report with the measurements from all four. [Source](../src/openqml/quantum_ai/quantum_omega_closedloop_v21.py)

| Study | Inputs and numerical method | Report fields to inspect |
| --- | --- | --- |
| Channel recovery | A two-qubit channel combines coherent drift, biased amplitude damping, and dephasing, with a fixed prior for fitting a rotated Petz map. The solver projects stacked recovery operators with a polar decomposition. A separate bosonic photon-loss model alternates recovery and code isometry updates in an 11-level truncated Fock space. | `blind_polar_petz_fid` for mean fidelity on separately sampled input states, `bosonic_kl_after` for the Knill–Laflamme residual, and `bosonic_cptp_err` for trace preservation. |
| Continual learning | A three-qubit SU(8) model learns four binary tasks in sequence. The spectral update uses the symmetric logarithmic derivative quantum Fisher information matrix (SLD-QFIM) and a replay term anchored to stored states and readout probabilities. | `su8_hybrid_qfish_acc` for final mean task accuracy and `su8_hybrid_qfish_bwt` for backward transfer. |
| Few-shot transfer and active learning | Unlabeled state pairs determine a subspace through a regularized Hilbert–Schmidt generalized eigenproblem. The transfer study classifies new states using Bures–Wasserstein distances to class barycenters with two labels per class. In the active-learning study a separate pool is scored using leverage, marginal Holevo information and quantum Fisher information. | `ssl_ood_pretrained_acc` and `active_final_acc`. The latter records accuracy after five label queries in the simulated pool. |
| Associative memory and subword readout | A fixed Kraus channel maps simulated noisy states into four memory basins before measurement. The subword encoder multiplies SU(4) transformations for ordered character groups and assigns small held-out word variants by Bures–Wasserstein distance. | `qam_denoised_fid` for state fidelity, `qam_denoised_acc` for classification under the modeled readout noise, `subword_oov_acc` for held-out words, and `subword_order_dist` for the Frobenius distance between two orderings. |

```python
from openqml.quantum_ai import QuantumOmegaClosedLoopV21

engine = QuantumOmegaClosedLoopV21()
report = engine.run_full_closedloop_benchmark(seed=21)
print(report.bosonic_kl_after, report.bosonic_cptp_err)
print(report.su8_hybrid_qfish_acc, report.su8_hybrid_qfish_bwt)
print(report.ssl_ood_pretrained_acc, report.active_final_acc)
print(report.qam_denoised_fid, report.subword_order_dist)
```

Pass `backend="cuda"` to run the dense kernels on your current NVIDIA device.
Install the GPU dependencies with `python -m pip install 'openqml[quantum-ai,gpu]'`.
This path requires an SM80 or newer NVIDIA GPU and Triton 3.4 or later.

The default `backend="auto"` uses the OpenQML C99 extension when present and
NumPy on portable wheels. Use `backend="cpu"` to require the extension or
`backend="numpy"` to select the portable path explicitly. The individual study
constructors accept the same option. The `backend` property reports which
backend is selected.

The native kernels multiply the matrices used for Kraus channels, Stiefel polar
updates, Bures–Wasserstein barycenters, and SU(4) encoding, and assemble the
overlap matrices for SLD-QFIM and active learning. CUDA keeps these batches on
the device and uses the CUDA linear algebra library for eigendecompositions and
SVD. The CPU path uses NumPy's linear algebra for those decompositions. The
seeded data generation and SU(8) training sweeps run on the host. Both paths use
double precision.

Accuracy fields are fractions. Backward transfer averages the change in earlier
task accuracy between the point when each task was learned and the end of the
sequence. A negative value records loss on those tasks. The reported accuracies
and fidelities describe the specified channel, state ensemble, noise and data
for the study. The code evaluates these on classical hardware.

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
operators $E_k$. In the v21 numerical study, classical selection is used to
score class predictions after measurement. The subword study uses nearest
class prototypes and reports the state change when token order is reversed.

The distance between token orderings uses the complete complex density
matrices, including their phases.

## Use individual components

| Task | API |
| --- | --- |
| Turn Unicode characters into statevectors or density matrices | `CharacterQuantumVocabulary`, `CharacterQuantumEncoder`, `QuantumEncodingConfig` |
| Get outcome probabilities for a state | `BornRulePOVMDecoder.born_probabilities`, `pretty_good_measurement_povm` |
| Align source and target state ensembles | `fit_unitary_domain_adapter`, `fit_kraus_domain_adapter` |
| Build a Fisher subspace or choose an informative state | `qfim_pure_state`, `build_qfim_subspace`, `select_epistemic_query` |
| Inspect noise, recovery, or state representations | `petz_recovery_map`, `PetzBayesianRetrodictionEngine`, `LPDOState` |
| Return a circuit for the layered rotation and CNOT-ring ansatz | `export_to_openqml_circuit(params, num_qubits)` |

The export helper takes a real array shaped `(layers, num_qubits, 3)` in
`RZ–RY–RZ` gate order and returns an `openqml.ir.Circuit`. With at least two wires,
each layer ends with a CNOT ring. The circuit can be simulated using
`openqml.statevector` or exported using `openqml.convert`. See the [conversion guide](interoperability.md#quantum-ai-circuit-export).

Dense statevectors store $2^n$ amplitudes and dense density matrices store
$4^n$ entries for $n$ qubits. Choose small dimensions for these research studies.
For model layers with automatic differentiation on PyTorch, JAX, or Flax, see
[hybrid training](hybrid-training.md).

## Technical reading

- Knill and Laflamme derive the error-correction condition used to define the bosonic code residual. [A Theory of Quantum Error-Correcting Codes](https://arxiv.org/abs/quant-ph/9604034)
- Junge et al. describe recovery maps derived from a channel and a reference state. [Universal Recovery Maps and Approximate Sufficiency of Quantum Relative Entropy](https://doi.org/10.1007/s00023-018-0716-0)
- Stokes et al. explain how to use quantum-state geometry in parameter updates. [Quantum Natural Gradient](https://quantum-journal.org/papers/q-2020-05-25-269/)
- Chen and Zhang examine plasticity in continual quantum learning. [Intrinsic Preservation of Plasticity in Continual Quantum Learning](https://arxiv.org/abs/2511.17228)
- Bhatia, Jain, and Lim develop the matrix distance and barycenter used in the transfer study. [On the Bures–Wasserstein Distance Between Positive Definite Matrices](https://doi.org/10.1016/j.exmath.2018.01.002)
- Ding et al. study which quantum states to label when the number of labels is limited. [Quantum Active Learning](https://arxiv.org/abs/2405.18230)

"""HQ-QID channels in the circuit IR and density simulator."""

import numpy as np
import pytest

import openqml as oq
from openqml.quantumai import QuantumOmegaClosedLoop


@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_petz_circuit_matches_the_channel_and_rotated_recovery(backend):
    if backend == "cpu":
        pytest.importorskip("openqml.sim._cpu_kernels")
    study = QuantumOmegaClosedLoop(backend=backend).petz_kl
    prefix = oq.Circuit(2).h(1).cx(1, 0).rz(0.47, 0)
    sigma = 0.8 * oq.density_matrix(prefix) + 0.05 * np.eye(4)
    options = dict(gamma_ad=0.43, p_z=0.12)
    noise = study.build_biased_2qubit_channel(**options)
    rho = oq.density_matrix(prefix)
    noisy = sum(k @ rho @ k.conj().T for k in noise)
    np.testing.assert_allclose(
        oq.density_matrix(prefix.compose(study.to_circuit(**options))), noisy, atol=1e-13
    )
    rec = study.rotated_petz_kraus(noise, sigma, t=0.71, backend="numpy")
    block = study.to_circuit(sigma=sigma, t=0.71, **options)
    assert oq.Circuit.from_json(block.to_json()) == block
    np.testing.assert_allclose(
        oq.density_matrix(prefix.compose(block)),
        sum(r @ noisy @ r.conj().T for r in rec),
        atol=1e-12,
        rtol=0,
    )
    fixed = study.to_circuit(sigma=np.diag([1, 0, 0, 0]), gamma_ad=1, p_z=0)
    np.testing.assert_allclose(oq.density_matrix(fixed), np.diag([1, 0, 0, 0]), atol=1e-12)


def test_petz_circuit_preserves_a_prior_with_ill_conditioned_channel_output():
    study = QuantumOmegaClosedLoop().petz_kl
    prefix = oq.Circuit(2).ry(0.01, 0).cx(0, 1)
    prior = oq.density_matrix(prefix)
    restored = prefix.compose(study.to_circuit(sigma=prior, p_z=0, gamma_ad=0.25))
    np.testing.assert_allclose(oq.density_matrix(restored), prior, atol=1e-10, rtol=0)


def test_qam_circuit_keeps_only_the_coherence_of_undisturbed_basins():
    block = QuantumOmegaClosedLoop().qam_oov.to_circuit(4)
    prefix = oq.Circuit(4).h(3).x(1).ry(oq.Parameter("theta"), 2)
    circuit = prefix.compose(block, qubits=(3, 0, 2))
    densities = oq.density_matrix(circuit, {"theta": np.array([0.0, np.pi])})
    coherent = oq.density_matrix(oq.Circuit(4).h(3).x(1))
    np.testing.assert_allclose(densities[0], coherent, atol=1e-14)
    np.testing.assert_allclose(densities[1], np.diag(coherent.diagonal()), atol=1e-14)


@pytest.mark.parametrize(
    "options",
    [
        {"gamma_ad": -0.01},
        {"p_z": 1.1},
        {"t": 0.1},
        {"sigma": np.eye(2) / 2},
        {"sigma": np.diag([1, 1, -1, 0])},
        {"sigma": np.eye(4)},
    ],
)
def test_petz_circuit_rejects_invalid_channel_settings(options):
    with pytest.raises(oq.ValidationError):
        QuantumOmegaClosedLoop().petz_kl.to_circuit(**(dict(gamma_ad=0.25, p_z=0.15) | options))

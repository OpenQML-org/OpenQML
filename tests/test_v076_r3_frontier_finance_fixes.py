"""Round-3 regression tests for Frontier QML & Credit Risk / Heston COS fixes (OpenQML v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.credit_risk import (
    HestonCOSParams,
    HestonCOSPricer,
    Obligor,
    QuantumCreditRiskEstimator,
    QuantumCVAEngine,
    build_vasicek_credit_circuit,
)
from openqml.ir.core import CircuitBuilder
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.ir.parameters import Parameter
from openqml.qml import effective_dimension, generative, training


# ---------------------------------------------------------------------------
# Defect 1: HestonCOSPricer.price() no-arbitrage bounds & put-call parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("spot", "strike", "maturity", "q_div"),
    [
        (200.0, 10.0, 0.05, 0.0),  # deep ITM call (a >= 0)
        (10.0, 200.0, 0.05, 0.0),  # deep OTM call (b <= 0)
        (200.0, 10.0, 0.05, 0.02),  # deep ITM call with dividend yield
        (10.0, 200.0, 0.05, 0.02),  # deep OTM call with dividend yield
        (100.0, 100.0, 1.0, 0.01),  # ATM 1Y
        (500.0, 20.0, 1.0, 0.0),  # deep ITM 1Y
        (20.0, 500.0, 1.0, 0.0),  # deep OTM 1Y
    ],
)
def test_heston_cos_no_arbitrage_and_put_call_parity(
    spot: float, strike: float, maturity: float, q_div: float
) -> None:
    params = HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=q_div)
    pricer = HestonCOSPricer(params, n_terms=128)
    call_q = pricer.price(spot, strike, maturity, "call")
    put_q = pricer.price(spot, strike, maturity, "put")

    disc_r = math.exp(-params.r * maturity)
    disc_q = math.exp(-params.q * maturity)

    assert 0.0 <= call_q.price <= spot * disc_q + 1e-12
    assert 0.0 <= put_q.price <= strike * disc_r + 1e-12
    assert 0.0 <= call_q.delta <= 1.0
    assert -1.0 <= put_q.delta <= 0.0
    assert math.isclose(
        call_q.price - put_q.price,
        spot * disc_q - strike * disc_r,
        rel_tol=1e-11,
        abs_tol=1e-11,
    )
    assert math.isclose(call_q.delta - put_q.delta, disc_q, rel_tol=1e-11, abs_tol=1e-11)


# ---------------------------------------------------------------------------
# Defect 2: HestonCOSPricer parameter & pricing input validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"v0": float("nan")},
        {"kappa": float("inf")},
        {"theta": float("-inf")},
        {"sigma_v": float("nan")},
        {"rho": float("nan")},
        {"r": float("nan")},
        {"q": float("inf")},
    ],
)
def test_heston_cos_rejects_nonfinite_params(bad_kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        HestonCOSPricer(
            HestonCOSParams(
                **(
                    dict(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0)
                    | bad_kwargs
                )
            )
        )


@pytest.mark.parametrize("bad_l", [0.0, -5.0, float("nan"), float("inf"), True])
def test_heston_cos_rejects_invalid_truncation_l(bad_l: object) -> None:
    with pytest.raises(ValidationError):
        HestonCOSPricer(
            HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0),
            truncation_l=bad_l,
        )  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("spot", "strike", "maturity"),
    [
        (float("nan"), 100.0, 1.0),
        (100.0, float("inf"), 1.0),
        (100.0, 100.0, float("nan")),
        (0.0, 100.0, 1.0),
        (100.0, -10.0, 1.0),
        (100.0, 100.0, 0.0),
    ],
)
def test_heston_cos_price_rejects_invalid_inputs(
    spot: float, strike: float, maturity: float
) -> None:
    pricer = HestonCOSPricer(
        HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0)
    )
    with pytest.raises(ValidationError):
        pricer.price(spot, strike, maturity, "call")


# ---------------------------------------------------------------------------
# Defect 3: QuantumCVAEngine validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"counterparty_hazard": -0.5},
        {"counterparty_hazard": float("nan")},
        {"counterparty_hazard": float("inf")},
        {"own_hazard": -0.1},
        {"own_hazard": float("nan")},
        {"lgd": float("nan")},
        {"wwr_rho": float("nan")},
    ],
)
def test_quantum_cva_engine_init_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        QuantumCVAEngine(
            HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0),
            **(dict(counterparty_hazard=0.025, own_hazard=0.01, lgd=0.6, wwr_rho=0.35) | kwargs),
        )


@pytest.mark.parametrize(
    ("spot", "strike", "maturity"),
    [
        (100.0, 100.0, 0.0),
        (100.0, 100.0, -1.0),
        (100.0, 100.0, float("nan")),
        (float("nan"), 100.0, 1.0),
        (0.0, 100.0, 1.0),
        (100.0, -5.0, 1.0),
        (100.0, float("inf"), 1.0),
    ],
)
def test_quantum_cva_engine_compute_cva_validation(
    spot: float, strike: float, maturity: float
) -> None:
    engine = QuantumCVAEngine(
        HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0),
        counterparty_hazard=0.025,
        own_hazard=0.01,
        lgd=0.6,
        wwr_rho=0.35,
    )
    with pytest.raises(ValidationError):
        engine.compute_cva(spot, strike, maturity, n_steps=4, n_paths=100)


def test_quantum_cva_engine_zero_hazard_valid() -> None:
    engine = QuantumCVAEngine(
        HestonCOSParams(v0=0.04, kappa=1.5, theta=0.04, sigma_v=0.3, rho=-0.7, r=0.03, q=0.0),
        counterparty_hazard=0.0,
        own_hazard=0.0,
        lgd=0.6,
        wwr_rho=0.35,
    )
    res = engine.compute_cva(100.0, 100.0, 1.0, n_steps=4, n_paths=100, seed=7)
    assert res.unilateral_cva == 0.0
    assert res.dva == 0.0


# ---------------------------------------------------------------------------
# Defect 4: build_vasicek_credit_circuit z_max & duplicate obligor names
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_z", [float("nan"), float("inf"), 0.0, -3.0, True])
def test_build_vasicek_credit_circuit_rejects_invalid_z_max(bad_z: object) -> None:
    obs = [Obligor("A", 0.05, 10.0, 0.2), Obligor("B", 0.10, 20.0, 0.3)]
    with pytest.raises(ValidationError):
        build_vasicek_credit_circuit(obs, factor_qubits=2, z_max=bad_z)  # type: ignore[arg-type]


def test_credit_risk_estimator_rejects_duplicate_obligor_names() -> None:
    dup_obs = [Obligor("CorpA", 0.15, 10.0, 0.2), Obligor("CorpA", 0.20, 20.0, 0.3)]
    est = QuantumCreditRiskEstimator(
        factor_qubits=2, epsilon=0.05, shots_per_round=16, seed=42, z_max=3.0, confidence_alpha=0.05
    )
    with pytest.raises(ValidationError, match="Duplicate obligor name"):
        est.estimate(dup_obs, alpha=0.8)


# ---------------------------------------------------------------------------
# Defect 5: effective_dimension.born_fisher_matrix eps & prob_floor validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("eps", "prob_floor"),
    [
        (0.0, 1e-12),
        (-1e-5, 1e-12),
        (float("nan"), 1e-12),
        (float("inf"), 1e-12),
        (1e-5, 0.0),
        (1e-5, -1e-12),
        (1e-5, float("nan")),
        (1e-5, float("inf")),
    ],
)
def test_born_fisher_matrix_validates_eps_and_prob_floor(eps: float, prob_floor: float) -> None:
    b = CircuitBuilder(2)
    for q in range(2):
        b.ry(Parameter(f"x{q}"), q)
        b.rz(Parameter(f"w{q}"), q)
    circ = b.build()
    with pytest.raises(ValidationError):
        effective_dimension.born_fisher_matrix(
            circ,
            np.ones((2, 2)),
            [0.1, 0.2],
            input_parameters=("x0", "x1"),
            weight_parameters=("w0", "w1"),
            eps=eps,
            prob_floor=prob_floor,
        )


# ---------------------------------------------------------------------------
# Defect 6: MPSBornMachine.fit sample & lr validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("data", "lr"),
    [
        (np.zeros((0, 3), dtype=np.int64), 0.05),
        (np.array([[0, 2, 0], [1, 0, 1]], dtype=np.int64), 0.05),
        (np.array([[-1, 0, 1], [1, 0, 1]], dtype=np.int64), 0.05),
        (np.array([[0.5, 0.0, 1.0]], dtype=np.float64), 0.05),
        (np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64), 0.0),
        (np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64), -0.1),
        (np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64), float("nan")),
        (np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64), float("inf")),
    ],
)
def test_mps_born_machine_fit_validation(data: np.ndarray, lr: float) -> None:
    bm = generative.MPSBornMachine(num_qubits=3, bond_dim=4, seed=0)
    with pytest.raises(ValidationError):
        bm.fit(data, epochs=1, lr=lr)


# ---------------------------------------------------------------------------
# Defect 7: QuantumSubspaceExpansion.solve finite & norm validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_state",
    [
        np.array([float("nan"), 0.0, 0.0, 0.0], dtype=complex),
        np.array([float("inf"), 0.0, 0.0, 0.0], dtype=complex),
        np.zeros(4, dtype=complex),
        np.full((4, 4), float("nan"), dtype=complex),
        np.zeros((4, 4), dtype=complex),
    ],
)
def test_qse_solve_rejects_nonfinite_and_zero_states(bad_state: np.ndarray) -> None:
    h_2q = Hamiltonian((PauliString("ZZ", 1.0), PauliString("XI", 0.5), PauliString("IX", 0.5)))
    qse = training.QuantumSubspaceExpansion(h_2q)
    with pytest.raises(ValidationError):
        qse.solve(bad_state)


# ---------------------------------------------------------------------------
# Defect 8: QuantumSingularValueTransformation.block_encoding finite validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_mat",
    [
        np.array([[float("nan"), 0.0], [0.0, 0.5]], dtype=complex),
        np.array([[float("inf"), 0.0], [0.0, 0.5]], dtype=complex),
    ],
)
def test_qsvt_block_encoding_rejects_nonfinite(bad_mat: np.ndarray) -> None:
    qsvt = training.QuantumSingularValueTransformation(degree=3)
    with pytest.raises(ValidationError):
        qsvt.block_encoding(bad_mat)


# ---------------------------------------------------------------------------
# Defect 9: VariationalQuantumLinearSolver.solve singular / rank-deficient A
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "singular_a",
    [
        np.zeros((2, 2), dtype=complex),
        np.array([[1.0, 2.0], [2.0, 4.0]], dtype=complex),
        np.array([[1.0, 0.0], [0.0, 1e-15]], dtype=complex),
    ],
)
def test_vqls_solve_rejects_singular_matrix(singular_a: np.ndarray) -> None:
    b1 = CircuitBuilder(1)
    b1.ry(Parameter("t0"), 0)
    vqls = training.VariationalQuantumLinearSolver(b1.build(), steps=2, lr=0.08)
    with pytest.raises(ValidationError):
        vqls.solve(singular_a, np.array([1.0, 0.0]))


# ---------------------------------------------------------------------------
# Defect 10: QuantumKrylovSubspaceSolver.solve_dense validation
# ---------------------------------------------------------------------------
def test_qkss_solve_dense_validation() -> None:
    h_ok = np.diag([1.0, -1.0, -1.0, 1.0]).astype(complex)
    psi_ok = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    kss = training.QuantumKrylovSubspaceSolver(krylov_dim=3)

    with pytest.raises(ValidationError):
        kss.solve_dense(h_ok, np.zeros(4, dtype=complex))
    with pytest.raises(ValidationError):
        kss.solve_dense(h_ok, np.array([float("nan"), 0.0, 0.0, 0.0], dtype=complex))
    with pytest.raises(ValidationError):
        kss.solve_dense(h_ok, np.array([float("inf"), 0.0, 0.0, 0.0], dtype=complex))
    with pytest.raises(ValidationError):
        kss.solve_dense(np.full((4, 4), float("nan"), dtype=complex), psi_ok)
    with pytest.raises(ValidationError):
        kss.solve_dense(np.full((4, 4), float("inf"), dtype=complex), psi_ok)


# ---------------------------------------------------------------------------
# Defect 11: IterativeQuantumPhaseEstimator.estimate validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("u_mat", "psi"),
    [
        (np.array([[2.0, 0.0], [0.0, 2.0]], dtype=complex), np.array([1.0, 0.0], dtype=complex)),
        (np.array([[1.0, 1.0], [0.0, 1.0]], dtype=complex), np.array([1.0, 0.0], dtype=complex)),
        (
            np.array([[float("nan"), 0.0], [0.0, 1.0]], dtype=complex),
            np.array([1.0, 0.0], dtype=complex),
        ),
        (np.eye(2, dtype=complex), np.array([float("nan"), 0.0], dtype=complex)),
        (np.eye(2, dtype=complex), np.zeros(2, dtype=complex)),
    ],
)
def test_iqpe_estimate_rejects_nonunitary_and_nonfinite(u_mat: np.ndarray, psi: np.ndarray) -> None:
    iqpe = training.IterativeQuantumPhaseEstimator(num_bits=3)
    with pytest.raises(ValidationError):
        iqpe.estimate(u_mat, psi)


def test_iqpe_estimate_valid_unitary() -> None:
    u_mat = np.diag([1.0, np.exp(2.0j * math.pi * 0.25)])
    res = training.IterativeQuantumPhaseEstimator(num_bits=4).estimate(
        u_mat, np.array([0.0, 1.0], dtype=complex)
    )
    assert math.isclose(res.phase, 0.25, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Defect 12: KroneckerQuantumNaturalGradient validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"damping": 0.0},
        {"damping": -1.0},
        {"damping": float("nan")},
        {"damping": float("inf")},
        {"ema_decay": -0.1},
        {"ema_decay": 1.0},
        {"ema_decay": float("nan")},
        {"kl_clip": 0.0},
        {"kl_clip": -0.5},
        {"kl_clip": float("nan")},
    ],
)
def test_kqng_init_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        training.KroneckerQuantumNaturalGradient(**kwargs)


def test_kqng_update_and_precondition_validation() -> None:
    kfac = training.KroneckerQuantumNaturalGradient()
    with pytest.raises(ValidationError):
        kfac.precondition_gradient(np.ones((2, 2)))

    with pytest.raises(ValidationError):
        kfac.update_factors(np.zeros((0, 2)), np.zeros((0, 2)))
    with pytest.raises(ValidationError):
        kfac.update_factors(np.zeros((2, 0)), np.ones((2, 2)))
    with pytest.raises(ValidationError):
        kfac.update_factors(np.array([[float("nan"), 1.0]]), np.array([[1.0, 1.0]]))
    with pytest.raises(ValidationError):
        kfac.update_factors(np.array([[1.0, 1.0]]), np.array([[float("inf"), 1.0]]))

    kfac.update_factors(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, -1.0], [0.5, 0.5]]))
    with pytest.raises(ValidationError):
        kfac.precondition_gradient(np.array([[float("nan"), 1.0], [1.0, 1.0]]))
    with pytest.raises(ValidationError):
        kfac.precondition_gradient(np.ones(4))
    with pytest.raises(ValidationError):
        kfac.precondition_gradient(np.ones((3, 2)))
    with pytest.raises(ValidationError):
        kfac.precondition_gradient(np.ones((2, 2)), lr=float("nan"))

    ng, fnorm = kfac.precondition_gradient(np.ones((2, 2)))
    assert ng.shape == (2, 2)
    assert np.all(np.isfinite(ng))
    assert math.isfinite(fnorm) and fnorm >= 0.0

"""Check variable observation counts, register sizes and independently supplied studies."""

import numpy as np
import pytest

from openqml import _random
from openqml.errors import ValidationError
from openqml.finance.copula import QuantumCopulaConfig, _grid_action
from openqml.finance.dropin import HybridQuantumClassicalPricer
from openqml.quantumai import FullQuantumAI, FullQuantumAIConfig
from openqml.quantumai.quantum_omega_closedloop import (
    ClosedLoopQuantumSSLAndActiveEngine,
    ContinualStudy,
    TransferStudy,
    ZeroForgettingSU8ContinualEngine,
)


def test_only_omitted_streams_draw_entropy(monkeypatch):
    draws = iter((4, 19))
    monkeypatch.setattr(_random.secrets, "randbits", lambda bits: next(draws))
    assert _random.resolve_seed(None) == 4
    assert _random.resolve_seed(0) == 0
    assert _random.resolve_seed(None) == 19


@pytest.mark.parametrize(("dim", "bins"), [(2, 2), (3, 3), (5, 2)])
def test_grid_product_agrees_with_pairwise_gaussian(dim, bins):
    scales = (0.27, 0.52, 1.21)
    axis = (np.arange(bins) + 0.5) / bins
    grid = np.stack(np.meshgrid(*([axis] * dim), indexing="ij"), axis=-1).reshape(-1, dim)
    dist = np.sum((grid[:, None] - grid[None, :]) ** 2, axis=-1)
    dense = np.mean([np.exp(-0.5 * dist / s**2) for s in scales], axis=0)
    factors = tuple(np.exp(-0.5 * (axis[:, None] - axis[None, :]) ** 2 / s**2) for s in scales)
    p = np.random.default_rng(7).random(bins**dim)
    p /= p.sum()
    np.testing.assert_allclose(_grid_action(p, factors, dim), dense @ p, rtol=1e-13)


def test_tail_risk_uses_every_asset_with_a_bounded_workspace():
    rng = np.random.default_rng(9)
    n = 12
    cfg = QuantumCopulaConfig(n, 1, 1, (0.7, 1.2), 0.1, 0.1, 2, seed=23, max_memory_mb=6)
    pricer = HybridQuantumClassicalPricer(num_paths=100, iqae_epsilon=0.02, seed=7)
    returns = rng.normal(size=(26, n)) / 100
    options = dict(confidence=0.91, copula_config=cfg)
    out = pricer.estimate_portfolio_tail_risk(returns, rng.normal(size=n), **options)
    assert len(out["assets"]) == n
    assert np.isfinite(out["copula_mmd2"])
    with pytest.raises(ValidationError, match="asset count"):
        pricer.estimate_portfolio_tail_risk(returns[:, :-1], np.ones(n - 1), **options)


def test_vector_loss_visits_every_record_and_accepts_object_labels(monkeypatch):
    model = FullQuantumAI(FullQuantumAIConfig(num_qubits=2, gibbs_beta=1.3, p_body=2))
    x = np.random.default_rng(23).normal(size=(19, 5))
    y = np.array([str(i % 3) for i in range(len(x))], dtype=object)
    seen = set()
    predict = model.predict_vector

    def record(v, *, _exclude_index=None):
        seen.add(_exclude_index)
        return predict(v, _exclude_index=_exclude_index)

    monkeypatch.setattr(model, "predict_vector", record)
    loss = model.fit_vectors(
        x, y, task="classification", epochs=1, learning_rate=0.1, perturbation=0.05, seed=0
    )
    assert np.isfinite(loss).all()
    assert seen == set(range(len(x)))
    assert set(predict(x[0])["class_probabilities"]) == set(y)


def test_one_supplied_task_has_no_backward_transfer():
    engine = ZeroForgettingSU8ContinualEngine(backend="cpu")
    x = np.eye(8, dtype=complex)
    y = np.arange(len(x)) % 2
    study = ContinualStudy(
        [(x, y, x, y)], np.zeros(engine.n_params), 1, 0.1, 1.0, 0.0, 0.2, 0.3, 0.1, 0.5, 0.6
    )
    report = engine.run(study)
    assert report["su8_hybrid_qfish_bwt"] == 0
    assert all(np.isfinite(v) for v in report.values())


def test_transfer_from_three_dimensional_density_ensembles():
    vectors = np.eye(3)
    states = np.stack([np.outer(v, v) for v in vectors])
    labels = np.array([chr(97 + i) for i in range(len(states))])
    pool = np.concatenate((states, states))
    study = TransferStudy(
        states,
        states,
        3,
        states,
        labels,
        states,
        labels,
        pool,
        np.tile(labels, 2),
        states,
        labels,
        np.diag(np.arange(3)),
        range(3),
        2,
        0.05,
        0.9,
        (71,),
    )
    out = ClosedLoopQuantumSSLAndActiveEngine(backend="cpu").run(study)
    assert out["ssl_ood_pretrained_acc"] == pytest.approx(1.0)
    assert all(np.isfinite(v) for v in out.values())


def test_sequential_measurements_match_direct_luders_products():
    from openqml.quantumai import LudersProbe, MagnusSettings, MultiscaleMagnusSU4Encoder

    settings = MagnusSettings(
        init_scale=0.3, word_fraction=0.65, subword_width=2, spectral_limit=1.9
    )
    encoder = MultiscaleMagnusSU4Encoder(3, 17, 11, 0.4, seed=43, settings=settings)
    text = " ".join(map(str, range(4)))
    rho = np.diag([0.53, 0.31, 0.16])
    x, y = np.eye(3, dtype=complex)[:2]
    y = (x + 1j * y) / np.sqrt(2)
    px, py = (np.outer(v, v.conj()) for v in (x, y))
    result = encoder.polysemy_and_bch_witness(text, context=LudersProbe(rho, x, y))
    delta = np.trace(py @ px @ rho @ px @ py - px @ py @ rho @ py @ px)
    assert result["luders_order_witness"] == pytest.approx(abs(delta))
    assert result["magnus_spectral_budget"] <= settings.spectral_limit
    assert (
        encoder.polysemy_and_bch_witness(text, context=LudersProbe(rho, x, x))[
            "luders_order_witness"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="unit vectors"):
        LudersProbe(rho, x, 2 * y).measure(3)
    with pytest.raises(ValueError, match="nonempty"):
        encoder.encode_unitary(" ")


def test_continual_learning_accepts_more_effects_than_register_dimensions():
    from openqml.quantumai import FullSLDQFIMContinualLearner
    from tests._study_inputs import fisher_schedule

    phases = 2 * np.pi * np.arange(3) / 3
    states = np.stack(
        [
            np.outer(v, v.conj())
            for v in np.column_stack((np.ones(3), np.exp(1j * phases))) / np.sqrt(2)
        ]
    )
    effects = states * (2 / 3)
    task = [(state, i) for i, state in enumerate(states)]
    engine = FullSLDQFIMContinualLearner(d=2, seed=16)
    options = dict(task_steps=[1], schedule=fisher_schedule())
    result = engine.run_continual_benchmark([task], effects=effects, **options)
    assert all(row["ACC"] == 1 and row["BWT"] == 0 for row in result.values())
    with pytest.raises(ValueError, match="POVM"):
        engine.run_continual_benchmark([task], effects=states, **options)
    with pytest.raises(ValueError, match="POVM"):
        engine.run_continual_benchmark([task], **options)

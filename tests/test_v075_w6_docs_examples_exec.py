"""W6-A5: Executable audit tests for README.md, docs/*.md, and examples/*.py."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import openqml as oq

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
DOC_FILES = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
EXAMPLE_FILES = sorted((REPO_ROOT / "examples").glob("*.py"))


def _extract_python_blocks(path: Path) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    in_block = False
    lang = ""
    start_line = 0
    buf: list[str] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(keepends=True), 1):
        m = re.match(r"^```(\S*)\s*$", line)
        if m and not in_block:
            in_block = True
            lang = m.group(1)
            start_line = idx
            buf = []
        elif line.strip() == "```" and in_block:
            in_block = False
            if lang == "python":
                blocks.append((start_line, "".join(buf)))
        elif in_block:
            buf.append(line)
    return blocks


def _iter_doc_python_blocks() -> list[tuple[str, int, str]]:
    items: list[tuple[str, int, str]] = []
    for doc in DOC_FILES:
        rel = doc.relative_to(REPO_ROOT).as_posix()
        for line_no, code in _extract_python_blocks(doc):
            items.append((rel, line_no, code))
    return items


@pytest.mark.parametrize(
    ("rel_path", "line_no", "code"),
    _iter_doc_python_blocks(),
    ids=lambda val: str(val) if isinstance(val, (str, int)) else "code",
)
def test_doc_python_code_block_executes(
    rel_path: str, line_no: int, code: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if "qiskit_ibm_runtime" in code and importlib.util.find_spec("qiskit_ibm_runtime") is None:
        sig = inspect.signature(oq.QiskitEstimatorBackend)
        assert "pass_manager" in sig.parameters
        assert "mitigated" in sig.parameters
        return

    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, f"{rel_path}:{line_no}", "exec"), {})


@pytest.mark.parametrize(
    "example_path",
    EXAMPLE_FILES,
    ids=[p.name for p in EXAMPLE_FILES],
)
def test_example_script_runs_cleanly(example_path: Path, tmp_path: Path) -> None:
    from dataclasses import asdict

    from tests._example_inputs import example_args
    from tests._study_inputs import closedloop, closedloop_readout

    args = example_args(example_path.name, tmp_path)
    if example_path.name == "demo_quantum_omega_closedloop.py":
        path = tmp_path / "study.json"
        path.write_text(
            json.dumps(dict(**asdict(closedloop()), readout=asdict(closedloop_readout()))),
            encoding="utf-8",
        )
        from tests._closedloop_inputs import write_studies

        states = tmp_path / "study.npz"
        write_studies(states)
        args = [str(path), "--states", str(states), "--seed", "21"]
    elif example_path.name == "state_transducer.py":
        path = tmp_path / "training.jsonl"
        path.write_text(
            "".join(json.dumps({"input": str(k), "target": str(k)}) + "\n" for k in range(3)),
            encoding="utf-8",
        )
        checkpoint = tmp_path / "w.npz"
        args = [
            "train",
            str(path),
            str(checkpoint),
            "--iterations",
            "60",
            "--bond-dim",
            "1",
            "--seed",
            "23",
        ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    proc = subprocess.run(
        [sys.executable, str(example_path), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{example_path.name} failed:\n{proc.stderr}"
    assert proc.stdout.strip() != ""
    if example_path.name == "state_transducer.py":
        query = str(120)
        measured = subprocess.check_output(
            [sys.executable, str(example_path), "measure", str(checkpoint), query, "--seed", "41"],
            text=True,
            env=env,
        )
        assert measured.strip() == query


@pytest.mark.parametrize(
    "cli_args",
    [
        ["info", "--json"],
        ["doctor", "--json"],
        ["quickstart", "--json"],
        [
            "benchmark",
            "--qubits",
            "3",
            "--depth",
            "2",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--trajectories",
            "10",
            "--bond-dim",
            "4",
            "--truncation",
            "0.0001",
            "--memory-mb",
            "128",
            "--json",
        ],
        ["doctor", "--extra", "torch", "--check-imports"],
    ],
    ids=["info", "doctor", "quickstart", "benchmark", "doctor-torch"],
)
def test_documented_cli_commands_succeed(cli_args: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    proc = subprocess.run(
        [sys.executable, "-m", "openqml", *cli_args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI {cli_args} failed:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert isinstance(payload, dict)


def test_zero_physics_api_contracts_and_fields() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(
        [0.0004, 0.0011, 0.0014, -0.0001],
        [0.014, 0.011, 0.012, 0.015],
        size=(120, 4),
    )

    opt = oq.QuantPortfolioOptimizer(
        risk_aversion=1.0,
        max_weight=0.6,
        cardinality=2,
        seed=42,
        min_weight=0.0,
        turnover_penalty=0.01,
    )
    alloc = opt.optimize(returns)
    for attr in (
        "weights",
        "expected_return",
        "volatility",
        "sharpe",
        "cvar_95",
        "effective_n",
        "summary",
    ):
        assert hasattr(alloc, attr)

    bt = opt.backtest(
        returns,
        rebalance_every=20,
        lookback=60,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    for attr in ("cumulative_return", "sharpe", "max_drawdown", "avg_turnover"):
        assert hasattr(bt, attr)

    risk = oq.QuantRiskEstimator(confidence=0.95, n_paths=512, seed=42).estimate(
        returns @ alloc.weights
    )
    for attr in ("var", "cvar", "volatility", "tail_ratio", "qmc_std_error", "confidence"):
        assert hasattr(risk, attr)

    card = oq.optimize_cardinality_portfolio(
        returns, cardinality=2, max_weight=0.6, seed=42, risk_aversion=1.0
    )
    for attr in (
        "weights",
        "selected_assets",
        "expected_return",
        "volatility",
        "sharpe",
        "cvar_95",
        "effective_n",
        "summary",
    ):
        assert hasattr(card, attr)

    mlp = oq.HybridMLP(4, 4, 2, num_layers=2, circuit_shape=(4, 1), seed=42)
    x = rng.normal(size=(5, 4))
    assert mlp.forward(x).shape == (5, 2)
    assert mlp(x).shape == (5, 2)
    assert hasattr(mlp.to_torch(), "forward")
    assert "topological" in set(oq.list_models())


def test_docs_and_examples_have_no_residual_terms_or_broken_links() -> None:
    banned_re = re.compile(r"reproduc|复现|重现|repro_|submission-training", re.IGNORECASE)
    for path in [*DOC_FILES, *EXAMPLE_FILES]:
        text = path.read_text(encoding="utf-8")
        assert not banned_re.search(text), f"Found residual term in {path}"

    for doc in DOC_FILES:
        base = doc.parent
        for line in doc.read_text(encoding="utf-8").splitlines():
            for m in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", line):
                target = m.group(2)
                if target.startswith(("http://", "https://", "#")):
                    continue
                resolved = (base / target.split("#")[0]).resolve()
                assert resolved.exists(), f"Broken relative link in {doc.name}: {target}"

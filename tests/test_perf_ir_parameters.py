"""Correctness and performance tests for symbolic parameter expression evaluation and binding."""

from __future__ import annotations

import math
import pickle
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.parameters import (
    Expression,
    Parameter,
    _evaluate_graph,
    expression,
    node,
)


def _build_deep_dag(depth: int = 36) -> Expression:
    x, y, z = Parameter("x"), Parameter("y"), Parameter("z")
    expr = x * 0.7 + y * 0.3 + 0.1
    for i in range(depth):
        if i % 3 == 0:
            expr = (expr + z * 0.2).sin() + 0.5 * expr.cos()
        elif i % 3 == 1:
            expr = (expr * 0.8 + x * 0.1).exp() / (1.0 + expr * expr)
        else:
            expr = (expr * expr + 1.0).sqrt() + (y * 0.4).sin()
    return expr


def _build_vqe_ansatz_expressions(n_params: int = 16, n_exprs: int = 32) -> list[Expression]:
    params = [Parameter(f"theta_{i}") for i in range(n_params)]
    exprs: list[Expression] = []
    for j in range(n_exprs):
        p0 = params[j % n_params]
        p1 = params[(j + 1) % n_params]
        p2 = params[(j + 3) % n_params]
        exprs.append((p0 * 0.5 + p1 * 0.3).sin() * (p2 * 0.7 - 0.2).cos() + 0.25 * (p0 + p2))
    return exprs


def test_lazy_imports_exclude_heavy_ml_frameworks():
    script = (
        "import sys\n"
        "import openqml\n"
        "import openqml.ir\n"
        "import openqml.ir.parameters as p\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
        "x, y = p.Parameter('x'), p.Parameter('y')\n"
        "e = (x.sin() + y.cos()).exp()\n"
        "assert abs(e.evaluate({'x': 0.2, 'y': 0.4}) - float(__import__('math').exp("
        "__import__('math').sin(0.2) + __import__('math').cos(0.4)))) < 1e-15\n"
        "loaded_after = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded_after, f'Imported during eval: {loaded_after}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}\n{proc.stdout}"


def test_compiled_evaluator_exact_equivalence_all_ops():
    x, y = Parameter("x"), Parameter("y")
    a = x.sin() + 1.5
    b = y.cos() + 1.3
    cases = [
        a + b,
        a - b,
        a * b,
        a / b,
        a**b,
        a.sin(),
        a.cos(),
        (x * 0.4).tan(),
        (a * 0.5).exp(),
        a.log(),
        a.sqrt(),
        (a.sin() * b.cos() + (a / b).sqrt()).log(),
    ]
    rng = np.random.default_rng(123)
    scalar_points = [
        {"x": float(rng.uniform(-0.8, 0.8)), "y": float(rng.uniform(-0.8, 0.8))}
        for _ in range(10)
    ]
    for expr in cases:
        for pt in scalar_points:
            ref = float(_evaluate_graph(expr, pt))
            actual = float(expr.evaluate(pt))
            bound = expr.bind(pt).constant
            assert abs(actual - ref) < 1e-14
            assert abs(bound - ref) < 1e-14

    vec_pt = {
        "x": rng.uniform(-0.8, 0.8, 256),
        "y": rng.uniform(-0.8, 0.8, 256),
    }
    for expr in cases:
        ref_vec = np.asarray(_evaluate_graph(expr, vec_pt))
        act_vec = np.asarray(expr.evaluate(vec_pt))
        assert np.max(np.abs(act_vec - ref_vec)) < 1e-14


def test_deep_dag_scalar_vector_bind_and_derivative_equivalence():
    expr = _build_deep_dag(36)
    pt = {"x": 0.31, "y": -0.47, "z": 0.82}

    ref_val = float(_evaluate_graph(expr, pt))
    assert abs(float(expr.evaluate(pt)) - ref_val) < 1e-14
    assert abs(expr.bind(pt).constant - ref_val) < 1e-14

    rng = np.random.default_rng(7)
    vec = {k: rng.uniform(-0.5, 0.5, 512) for k in ("x", "y", "z")}
    ref_vec = np.asarray(_evaluate_graph(expr, vec))
    act_vec = np.asarray(expr.evaluate(vec))
    assert np.max(np.abs(act_vec - ref_vec)) < 1e-14

    for name in ("x", "y", "z"):
        deriv = expr.derivative(name)
        ref_d = float(_evaluate_graph(deriv, pt))
        act_d = float(deriv.evaluate(pt))
        assert abs(act_d - ref_d) < 1e-14

        eps = 1e-7
        p_plus = pt | {name: pt[name] + eps}
        p_minus = pt | {name: pt[name] - eps}
        fd = (float(expr.evaluate(p_plus)) - float(expr.evaluate(p_minus))) / (2.0 * eps)
        assert abs(act_d - fd) < 1e-7


def test_evaluate_batch_modes_and_validation():
    x, y, z = Parameter("x"), Parameter("y"), Parameter("z")
    expr = (x * 0.6 + y * 0.4).sin() + (z * z + 1.0).sqrt()

    rng = np.random.default_rng(99)
    n = 200
    xs = rng.uniform(-1.0, 1.0, n)
    ys = rng.uniform(-1.0, 1.0, n)
    zs = rng.uniform(-1.0, 1.0, n)

    expected = np.array(
        [float(expr.evaluate({"x": float(xs[i]), "y": float(ys[i]), "z": float(zs[i])})) for i in range(n)]
    )

    out_dict = expr.evaluate_batch({"x": xs, "y": ys, "z": zs})
    assert np.max(np.abs(out_dict - expected)) < 1e-14

    mat = np.column_stack([xs, ys, zs])
    out_arr = expr.evaluate_batch(mat)
    assert np.max(np.abs(out_arr - expected)) < 1e-14

    mat_reordered = np.column_stack([zs, xs, ys])
    out_named = expr.evaluate_batch(mat_reordered, names=("z", "x", "y"))
    assert np.max(np.abs(out_named - expected)) < 1e-14

    rows = [{"x": float(xs[i]), "y": float(ys[i]), "z": float(zs[i])} for i in range(n)]
    out_rows = expr.evaluate_batch(rows)
    assert np.max(np.abs(out_rows - expected)) < 1e-14

    # Empty batch handling
    assert expr.evaluate_batch([]).shape == (0,)
    assert expr.evaluate_batch(np.empty((0, 3))).shape == (0,)

    # Constant expression batch handling
    const_expr = expression(2.5)
    assert np.allclose(const_expr.evaluate_batch(rows), 2.5)

    # Error handling
    with pytest.raises(ValidationError):
        expr.evaluate_batch(np.ones((4, 2)))
    with pytest.raises(ValidationError):
        expr.evaluate_batch(np.ones(4))
    with pytest.raises(ValidationError):
        expr.evaluate_batch([{"x": 0.1, "y": 0.2}])
    with pytest.raises(ValidationError):
        expr.evaluate_batch("invalid")


def test_algebraic_simplification_and_domain_preservation():
    x = Parameter("x")
    ex = expression(x)
    s = x.sin()

    assert (0 + ex) is ex
    assert (ex + 0) is ex
    assert (0 + s) is s
    assert (s + 0) is s
    assert (1 * ex) is ex
    assert (ex * 1) is ex
    assert (1 * s) is s
    assert (s * 1) is s
    assert (0 * (2 * x + 3)).constant == 0.0
    assert (0 * (2 * x + 3)).terms == ()
    assert (s / 1) is s
    assert ((2 * x + 1) ** 0).constant == 1.0
    assert (s**1) is s
    assert (1 ** (2 * x + 1)).constant == 1.0
    assert (ex - 0) is ex
    assert (ex - ex).constant == 0.0

    # Nonlinear domain restrictions must not be folded away by * 0 or ** 0
    bad_mul = node("mul", expression(0), x.log())
    bad_pow = node("pow", x.log(), expression(0))
    for bad in (bad_mul, bad_pow):
        with np.errstate(all="ignore"), pytest.raises(ValidationError):
            bad.evaluate({"x": -1.0})


def test_caching_invariants_and_pickle_roundtrip():
    expr = _build_deep_dag(24)

    # Free symbols cached by identity
    p1 = expr.parameters
    p2 = expr.parameters
    assert p1 is p2
    assert p1 == frozenset({"x", "y", "z"})

    # Hash cached and consistent
    h1 = hash(expr)
    h2 = hash(expr)
    assert h1 == h2

    # Derivative cached by identity; unused parameter short-circuits to zero
    dx1 = expr.derivative("x")
    dx2 = expr.derivative("x")
    assert dx1 is dx2
    d_unused = expr.derivative("not_present")
    assert d_unused.is_affine and not d_unused.terms and d_unused.constant == 0.0

    # Compiled evaluation plan cached once on Expression
    pt = {"x": 0.2, "y": -0.3, "z": 0.4}
    v1 = expr.evaluate(pt)
    plan1 = getattr(expr, "_eval_plan")
    v2 = expr.evaluate({"x": 0.5, "y": 0.1, "z": -0.2})
    plan2 = getattr(expr, "_eval_plan")
    assert plan1 is plan2
    assert math.isfinite(v1) and math.isfinite(v2)

    # Pickle round-trip excludes transient caches and preserves semantics
    restored = pickle.loads(pickle.dumps(expr))
    assert "_eval_plan" not in restored.__dict__
    assert "_deriv_cache" not in restored.__dict__
    assert restored == expr
    assert hash(restored) == hash(expr)
    assert abs(float(restored.evaluate(pt)) - float(v1)) < 1e-15


def test_benchmark_compiled_eval_and_vectorized_batch_speedups():
    deep_expr = _build_deep_dag(40)
    pt = {"x": 0.31, "y": -0.47, "z": 0.82}

    # Warmup
    deep_expr.evaluate(pt)
    _evaluate_graph(deep_expr, pt)

    def median_ms(fn, runs: int = 5) -> float:
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times)

    t_ref = median_ms(lambda: [_evaluate_graph(deep_expr, pt) for _ in range(150)])
    t_opt = median_ms(lambda: [deep_expr.evaluate(pt) for _ in range(150)])
    assert t_opt * 5.0 < t_ref, f"Expected >=5x scalar speedup, got ref={t_ref:.2f}ms opt={t_opt:.2f}ms"

    # Vectorized batch sweep vs Python scalar loop
    rng = np.random.default_rng(7)
    n_sweep = 2000
    sweep = {
        "x": rng.uniform(-0.5, 0.5, n_sweep),
        "y": rng.uniform(-0.5, 0.5, n_sweep),
        "z": rng.uniform(-0.5, 0.5, n_sweep),
    }
    rows = [
        {"x": float(sweep["x"][i]), "y": float(sweep["y"][i]), "z": float(sweep["z"][i])}
        for i in range(n_sweep)
    ]
    t_loop = median_ms(lambda: [deep_expr.evaluate(r) for r in rows])
    t_vec = median_ms(lambda: deep_expr.evaluate_batch(sweep))
    assert t_vec * 3.0 < t_loop, f"Expected >=3x batch speedup, got loop={t_loop:.2f}ms vec={t_vec:.2f}ms"

    # VQE repeated binding loop sanity + cache reuse
    vqe_exprs = _build_vqe_ansatz_expressions(16, 32)
    step = {f"theta_{i}": 0.1 * (i + 1) for i in range(16)}
    total_eval = sum(float(e.evaluate(step)) for e in vqe_exprs)
    total_bind = sum(e.bind(step).constant for e in vqe_exprs)
    assert abs(total_eval - total_bind) < 1e-13

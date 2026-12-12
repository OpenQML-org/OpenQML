"""Correctness and performance tests for openqml.qml.operators."""

import itertools
import json
import math
import pickle
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping

import numpy as np
import pytest

import openqml as q
from openqml.compute.kernel import _array_backend
from openqml.errors import ValidationError
from openqml.qml.operators import (
    NetworkOperator,
    OperatorContext,
    OperatorSpec,
    _Born,
    _Convolution,
    _QuantumKAN,
    _chunk_sizes,
    _freeze,
    _validate_json_config,
    input_metadata,
)


def _reference_conv_apply(ctx):
    x, c = ctx.inputs, ctx.config
    spatial = x.shape[1:-1]
    n, width = math.prod(spatial), x.shape[-1]
    flat = x.reshape((x.shape[0], n, width))
    center = c["kernel_size"] - 1 if c["padding"] == "causal" else (c["kernel_size"] - 1) // 2
    shifts = tuple((i - center) * c["dilation"] for i in range(c["kernel_size"]))
    offsets = ctx.array(tuple(itertools.product(shifts, repeat=len(spatial))), integer=True)
    results = []
    for start in range(0, n, c["chunk_size"]):
        stop = min(n, start + c["chunk_size"])
        sites = ctx.xp.arange(start, stop)
        indices, valid = 0, True
        for axis, extent in enumerate(spatial):
            stride = math.prod(spatial[axis + 1 :])
            neighbor = (sites // stride % extent)[:, None] + offsets[None, :, axis]
            indices = indices + (neighbor % extent) * stride
            if c["padding"] != "circular":
                valid = valid & ((neighbor >= 0) & (neighbor < extent))
        patches = flat[:, indices, :]
        if c["padding"] != "circular":
            patches = patches * valid[None, ..., None]
        patches = patches.reshape((x.shape[0], stop - start, -1))
        results.append(ctx.project("decode", ctx.kernel(patches)))
    return ctx.cat(results, axis=1).reshape(x.shape)


def _reference_born_validate_cell(spec, c):
    k, n = c["visible_qubits"], spec.circuit.num_qubits
    if k > n or len(spec.observables).bit_length() != k or len(spec.observables) != (1 << k) - 1:
        raise ValidationError("Born readout requires the complete ordered visible Z basis.")
    for i, ob in enumerate(spec.observables, 1):
        expected = "".join("Z" if i & (1 << (k - q - 1)) else "I" for q in range(k)) + "I" * (
            n - k
        )
        if not hasattr(ob, "paulis") or ob.paulis != expected or ob.coefficient != 1:
            raise ValidationError("Born readout requires the complete ordered visible Z basis.")


def _reference_input_metadata(inputs, input_features):
    context = inputs if isinstance(inputs, Mapping) else {}
    x = context.get("nodes", context.get("x")) if context else inputs
    if x is None or x.ndim < 1 or x.shape[-1] != input_features:
        raise ValidationError("Batched input feature width differs from the architecture.")
    if _array_backend(x) == "torch":
        import torch

        boolean_features = x.dtype == torch.bool
    else:
        boolean_features = str(getattr(x, "dtype", None)) == "bool"
    if boolean_features:
        raise ValidationError("Input features must be numeric, not boolean.")
    if any(size < 1 for size in x.shape):
        raise ValidationError("Input batch and feature/site dimensions must be nonempty.")
    meta = {
        "samples": x.shape[0] if x.ndim > 1 else 1,
        "sites": math.prod(x.shape[1:-1]),
        "shape": tuple(x.shape),
    }
    if "edge_index" in context:
        edge = context["edge_index"]
        if x.ndim != 3 or edge.ndim != 3 or edge.shape[0] != x.shape[0] or edge.shape[-1] != 2:
            raise ValidationError("Graph inputs require nodes[B,N,F] and edge_index[B,E,2].")
        meta["edges"] = edge.shape[1]
    mask = context.get("node_mask", context.get("mask"))
    if mask is not None and tuple(mask.shape) != tuple(x.shape[:-1]):
        raise ValidationError("Input mask shape must match batch and site dimensions.")
    return x, context, meta


class _LinearMockContext:
    """Minimal context isolating operator patch extraction and chunking."""

    def __init__(self, x, config, weight):
        self.inputs = x
        self.config = config
        self.backend = "numpy"
        self.xp = np
        self._weight = weight

    def check_workspace(self, elements):
        pass

    def array(self, value, *, integer=False, boolean=False):
        return np.asarray(
            value, dtype="int64" if integer else "bool" if boolean else self.inputs.dtype
        )

    def cat(self, values, axis=-1):
        return np.concatenate(values, axis=axis)

    def kernel(self, patches):
        return np.matmul(patches, self._weight)

    def project(self, name, value):
        return value


class _DummyObservable:
    def __init__(self, paulis, coefficient=1):
        self.paulis = paulis
        self.coefficient = coefficient


class _DummyCircuit:
    def __init__(self, num_qubits):
        self.num_qubits = num_qubits


class _DummyCellSpec:
    def __init__(self, num_qubits, observables):
        self.circuit = _DummyCircuit(num_qubits)
        self.observables = observables


def test_lazy_imports_clean_subprocess():
    code = (
        "import sys; "
        "import openqml, openqml.qml, openqml.qml.operators; "
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("shape", [(2, 1, 3), (2, 2, 4), (3, 11, 5)])
@pytest.mark.parametrize("kernel_size", [1, 2, 3, 5])
@pytest.mark.parametrize("dilation", [1, 2, 3])
@pytest.mark.parametrize("padding", ["same", "causal", "circular"])
@pytest.mark.parametrize("chunk_size", [1, 4, 64])
def test_convolution_1d_matches_reference(shape, kernel_size, dilation, padding, chunk_size):
    rng = np.random.default_rng(101)
    x = rng.normal(size=shape)
    in_width = kernel_size * shape[-1]
    weight = rng.normal(size=(in_width, shape[-1]))
    cfg = dict(
        kernel_size=kernel_size,
        spatial_dims=1,
        dilation=dilation,
        padding=padding,
        chunk_size=chunk_size,
    )
    ctx = _LinearMockContext(x, cfg, weight)
    expected = _reference_conv_apply(ctx)
    got = _Convolution().apply(ctx)
    assert got.shape == expected.shape
    assert np.max(np.abs(got - expected)) < 1e-13


@pytest.mark.parametrize("shape", [(2, 1, 1, 3), (2, 2, 3, 4), (2, 7, 9, 3)])
@pytest.mark.parametrize("kernel_size", [1, 2, 3, 5])
@pytest.mark.parametrize("dilation", [1, 2])
@pytest.mark.parametrize("padding", ["same", "circular"])
@pytest.mark.parametrize("chunk_size", [1, 5, 16, 128])
def test_convolution_2d_matches_reference(shape, kernel_size, dilation, padding, chunk_size):
    rng = np.random.default_rng(202)
    x = rng.normal(size=shape)
    in_width = (kernel_size * kernel_size) * shape[-1]
    weight = rng.normal(size=(in_width, shape[-1]))
    cfg = dict(
        kernel_size=kernel_size,
        spatial_dims=2,
        dilation=dilation,
        padding=padding,
        chunk_size=chunk_size,
    )
    ctx = _LinearMockContext(x, cfg, weight)
    expected = _reference_conv_apply(ctx)
    got = _Convolution().apply(ctx)
    assert got.shape == expected.shape
    assert np.max(np.abs(got - expected)) < 1e-13


def test_quantum_kan_single_and_multi_chunk_match():
    rng = np.random.default_rng(303)
    x = rng.normal(size=(3, 5, 4))
    arch_multi = q.HybridArchitecture(
        input_features=4,
        output_features=4,
        hidden_features=4,
        depth=1,
        quantum=q.QuantumCellSpec(kind="hardware-efficient", num_qubits=2),
        operators=OperatorSpec.quantum_kan(chunk_size=7),
    )
    arch_single = q.HybridArchitecture(
        input_features=4,
        output_features=4,
        hidden_features=4,
        depth=1,
        quantum=q.QuantumCellSpec(kind="hardware-efficient", num_qubits=2),
        operators=OperatorSpec.quantum_kan(chunk_size=256),
    )
    params = arch_multi.initial_parameters(5, dtype="float64")
    out_multi = arch_multi.evaluate(params, x)
    out_single = arch_single.evaluate(params, x)
    assert np.max(np.abs(out_multi - out_single)) < 1e-13


def test_operator_context_cached_spec_and_bindings_match_single_chunk():
    rng = np.random.default_rng(404)
    x = rng.normal(size=(2, 16, 4))
    arch_chunked = q.HybridArchitecture(
        input_features=4,
        output_features=4,
        hidden_features=4,
        depth=1,
        quantum=q.QuantumCellSpec(kind="hardware-efficient", num_qubits=2),
        operators=OperatorSpec.convolution(kernel_size=3, spatial_dims=1, chunk_size=3),
    )
    arch_whole = q.HybridArchitecture(
        input_features=4,
        output_features=4,
        hidden_features=4,
        depth=1,
        quantum=q.QuantumCellSpec(kind="hardware-efficient", num_qubits=2),
        operators=OperatorSpec.convolution(kernel_size=3, spatial_dims=1, chunk_size=64),
    )
    params = arch_chunked.initial_parameters(11, dtype="float64")
    y_chunked = arch_chunked.evaluate(params, x)
    y_whole = arch_whole.evaluate(params, x)
    assert np.max(np.abs(y_chunked - y_whole)) < 1e-13


@pytest.mark.parametrize("k,n", [(1, 1), (3, 5), (8, 10), (13, 14)])
def test_born_validate_cell_valid_and_invalid(k, n):
    born = _Born()
    cfg = OperatorSpec.born_readout(visible_qubits=k).config
    tail = "I" * (n - k)
    obs = tuple(
        _DummyObservable(f"{i:0{k}b}".replace("0", "I").replace("1", "Z") + tail, 1)
        for i in range(1, 1 << k)
    )
    born.validate_cell(_DummyCellSpec(n, obs), cfg)

    bad_obs = list(obs)
    bad_obs[-1] = _DummyObservable("X" * n, 1)
    with pytest.raises(ValidationError):
        born.validate_cell(_DummyCellSpec(n, tuple(bad_obs)), cfg)

    bad_coeff = list(obs)
    bad_coeff[0] = _DummyObservable(obs[0].paulis, 2)
    with pytest.raises(ValidationError):
        born.validate_cell(_DummyCellSpec(n, tuple(bad_coeff)), cfg)

    with pytest.raises(ValidationError):
        born.validate_cell(_DummyCellSpec(n, obs[:-1]), cfg)


def test_operator_spec_validation_serialization_and_errors():
    spec = OperatorSpec.convolution(3, spatial_dims=2, dilation=2, padding="circular", chunk_size=32)
    assert spec == pickle.loads(pickle.dumps(spec))
    assert OperatorSpec(**spec.to_dict()) == spec

    with pytest.raises(ValidationError):
        OperatorSpec("convolution", {"kernel_size": float("nan")})
    with pytest.raises(ValidationError):
        OperatorSpec("convolution", {"kernel_size": float("inf")})
    with pytest.raises(ValidationError):
        OperatorSpec("convolution", {"kernel_size": object()})
    with pytest.raises(ValidationError):
        OperatorSpec("unknown-operator", {})


def test_input_metadata_matches_reference_and_validates():
    rng = np.random.default_rng(505)
    x = rng.normal(size=(4, 12, 6)).astype("float32")
    x_got, ctx_got, meta_got = input_metadata(x, 6)
    x_ref, ctx_ref, meta_ref = _reference_input_metadata(x, 6)
    assert np.array_equal(x_got, x_ref)
    assert ctx_got == ctx_ref
    assert meta_got == meta_ref

    graph_in = {
        "nodes": x,
        "edge_index": np.zeros((4, 10, 2), dtype=np.int32),
        "node_mask": np.ones((4, 12), dtype=bool),
    }
    _, _, g_got = input_metadata(graph_in, 6)
    _, _, g_ref = _reference_input_metadata(graph_in, 6)
    assert g_got == g_ref

    with pytest.raises(ValidationError):
        input_metadata(np.ones((2, 3, 6), dtype=bool), 6)
    with pytest.raises(ValidationError):
        input_metadata(np.ones((2, 0, 6), dtype=np.float32), 6)
    with pytest.raises(ValidationError):
        input_metadata(np.ones((2, 3, 5), dtype=np.float32), 6)


def test_chunk_sizes_exact_equivalence():
    for n in (0, 1, 7, 64, 65, 1000):
        for cs in (1, 8, 64, 128):
            expected = tuple(min(cs, n - i) for i in range(0, n, cs))
            assert _chunk_sizes(n, cs) == expected


def _median_ms(fn, iters=5):
    fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def test_benchmark_operator_hot_paths():
    rng = np.random.default_rng(777)

    # 1. Conv2D K=3 and K=5
    x2d = rng.normal(size=(4, 32, 32, 8)).astype("float32")
    conv_op = _Convolution()
    cfg2d_k3 = dict(kernel_size=3, spatial_dims=2, dilation=1, padding="same", chunk_size=64)
    w_k3 = rng.normal(size=(9 * 8, 8)).astype("float32")
    ctx_k3 = _LinearMockContext(x2d, cfg2d_k3, w_k3)
    assert np.max(np.abs(_reference_conv_apply(ctx_k3) - conv_op.apply(ctx_k3))) < 1e-13
    t_old_k3 = _median_ms(lambda: _reference_conv_apply(ctx_k3))
    t_new_k3 = _median_ms(lambda: conv_op.apply(ctx_k3))
    assert t_new_k3 < t_old_k3

    # 2. _Born.validate_cell (k=10, n=12)
    born_op = _Born()
    born_cfg = OperatorSpec.born_readout(visible_qubits=10).config
    born_spec = _DummyCellSpec(
        12,
        tuple(
            _DummyObservable(f"{i:010b}".replace("0", "I").replace("1", "Z") + "II", 1)
            for i in range(1, 1024)
        ),
    )
    t_old_born = _median_ms(lambda: [_reference_born_validate_cell(born_spec, born_cfg) for _ in range(5)])
    t_new_born = _median_ms(lambda: [born_op.validate_cell(born_spec, born_cfg) for _ in range(5)])
    assert t_new_born < t_old_born

    # 3. Config validation + freezing
    cfg_raw = dict(kernel_size=3, spatial_dims=2, dilation=1, padding="same", chunk_size=64)
    t_old_cfg = _median_ms(
        lambda: [_freeze(json.loads(json.dumps(dict(cfg_raw), allow_nan=False))) for _ in range(1000)]
    )
    t_new_cfg = _median_ms(lambda: [_validate_json_config(cfg_raw) for _ in range(1000)])
    assert t_new_cfg < t_old_cfg

    # 4. input_metadata
    x1d = rng.normal(size=(8, 256, 8)).astype("float32")
    t_old_meta = _median_ms(lambda: [_reference_input_metadata(x1d, 8) for _ in range(2000)])
    t_new_meta = _median_ms(lambda: [input_metadata(x1d, 8) for _ in range(2000)])
    assert t_new_meta < t_old_meta

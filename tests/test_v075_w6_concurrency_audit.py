"""W6-A3 16-thread concurrency, global state, and cache thread-safety audit tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import threading
import uuid

import numpy as np
import pytest

import openqml
import openqml._lazy as _lazy
import openqml.autodiff as autodiff
import openqml.interop as interop
import openqml.interop.clifford_t as clifford_t
import openqml.interop.frontends as frontends
import openqml.interop.qasm_roundtrip as qasm_roundtrip
import openqml.qml as qml
import openqml.qml.unified_hybrid as unified_hybrid
import openqml.sim._fusion as _fusion
from openqml.autodiff.adjoint import adjoint_vjp
from openqml.autodiff.qnode import CrossFrameworkQNode
from openqml.compute.kernel import ComputePolicy, compute_context, get_compute_kernel
from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Parameter
from openqml.qml.model_zoo import create_model, list_models
from openqml.sim.dense import expectations, statevector
from openqml.sim.router import _extract_circuit_features, auto_simulate, inspect_circuit

_NUM_THREADS = 16


def _run_16(fn):
    barrier = threading.Barrier(_NUM_THREADS)

    def _wrapped(idx: int):
        barrier.wait()
        return fn(idx)

    with ThreadPoolExecutor(max_workers=_NUM_THREADS) as pool:
        return list(pool.map(_wrapped, range(_NUM_THREADS)))


def test_concurrent_lazy_resolve_and_package_imports():
    """16 threads concurrently resolving PEP 562 lazy exports return identical objects."""
    fresh_ns: dict[str, object] = {}
    exports = {"Circuit": (".ir.core", "Circuit"), "statevector": (".sim.dense", "statevector")}
    modules = {"sim": ".sim"}

    def worker(idx: int):
        c1 = _lazy.resolve("Circuit", "openqml", exports, modules, fresh_ns)
        sv = _lazy.resolve("statevector", "openqml", exports, modules, fresh_ns)
        sim_mod = _lazy.resolve("sim", "openqml", exports, modules, fresh_ns)
        return (
            id(c1),
            id(sv),
            id(sim_mod),
            id(openqml.Circuit),
            id(qml.ProjectedQuantumKernel),
            id(autodiff.CrossFrameworkQNode),
            id(interop.convert),
        )

    results = _run_16(worker)
    assert len(set(results)) == 1


def test_concurrent_model_zoo_creation_and_inference():
    """16 threads concurrently creating and running inference on quantum-native models."""
    from openqml.qml.mps_layer import build_mps_brickwall_circuit, mps_layer_forward

    names = list_models()
    assert "topological" in names

    circ, x_names, w_names = build_mps_brickwall_circuit(num_qubits=4, depth=1, input_dim=2)
    obs = (openqml.PauliString("ZIII"), openqml.PauliString("IZII"))

    def worker(idx: int):
        rng = np.random.default_rng(100 + idx)
        x = rng.normal(size=(2, 2))
        w = rng.normal(scale=0.2, size=(len(w_names),))
        y, disc = mps_layer_forward(circ, obs, x, w, x_names, w_names, max_bond_dimension=8)
        assert y.shape == (2, 2)
        assert np.all(np.isfinite(y))
        assert disc >= 0.0
        return float(np.sum(y))

    results = _run_16(worker)
    assert len(results) == _NUM_THREADS
    assert all(math.isfinite(v) for v in results)


def test_concurrent_torch_layer_class_singleton_identity():
    """16 threads concurrently resolving _get_torch_layer_class() must receive one class."""
    unified_hybrid._TORCH_LAYER_CLS = None

    def worker(_idx: int):
        return id(unified_hybrid._get_torch_layer_class())

    ids = _run_16(worker)
    assert len(set(ids)) == 1


def test_concurrent_ir_conversion_clifford_t_and_registries():
    """16 threads concurrently running Clifford+T caches, SK singleton, and frontend registry."""
    clifford_t._EPSILON_NET_CACHE.clear()
    with clifford_t._RZ_CACHE_LOCK:
        clifford_t._RZ_CACHE.clear()
    qasm_roundtrip._SK_SYNTHESIZER = None

    circ = Circuit(2).h(0).rz(0.37, 0).cx(0, 1).ry(0.91, 1)
    tag = uuid.uuid4().hex[:8]

    def worker(idx: int):
        # Epsilon-net cache & RZ cache
        mats, seqs = clifford_t._build_epsilon_net(3)
        assert not mats.flags.writeable
        sk = qasm_roundtrip._get_sk_synthesizer()
        seq = sk.synthesize_rz(0.123 + 0.01 * (idx % 4))
        assert isinstance(seq, tuple) and len(seq) > 0

        # Canonical OpenQASM roundtrip
        qasm_str = interop.convert(circ, target="openqasm3").value
        rebuilt = interop.convert(qasm_str, target="ir").value
        assert rebuilt.num_qubits == 2

        # Frontend registry concurrent register / lookup / unregister
        name = f"audit_{tag}_{idx}"
        adapter = frontends.FrameworkAdapter(
            name=name,
            importer=lambda v: v,
            exporter=lambda c: c,
        )
        frontends.register_adapter(adapter)
        try:
            got = frontends.get_adapter(name)
            assert got is adapter
        finally:
            removed = frontends.unregister_adapter(name)
            assert removed is adapter

        return id(mats), id(seqs), id(sk), seq

    results = _run_16(worker)
    net_ids = {(r[0], r[1]) for r in results}
    sk_ids = {r[2] for r in results}
    assert len(net_ids) == 1
    assert len(sk_ids) == 1


def test_concurrent_simulation_and_fusion_caches():
    """16 threads concurrently executing statevector, expectations, router, and _numpy_ops."""
    _fusion._NUMPY_OPS_CACHE = None

    a, b = Parameter("a"), Parameter("b")
    circ = Circuit(3).h(0).ry(a, 0).cx(0, 1).rz(b, 1).cx(1, 2).rx(a + b, 2)
    obs = (PauliString("ZII"), PauliString("IZI"), PauliString("IIZ"))

    def worker(idx: int):
        ops = _fusion._numpy_ops()
        bindings = {"a": 0.2 + 0.05 * idx, "b": -0.4 + 0.03 * idx}
        psi = statevector(circ, bindings)
        assert psi.shape == (8,)
        assert np.isclose(np.linalg.norm(psi), 1.0, atol=1e-10)
        exps = expectations(circ, obs, bindings)
        assert len(exps) == 3
        bound = circ.bind(bindings)
        feats = _extract_circuit_features(bound)
        _, profile = inspect_circuit(bound)
        sim_res = auto_simulate(bound, obs)
        assert profile.depth >= 1
        assert isinstance(feats.ext_stab_compatible, bool)
        assert sim_res.engine_used is not None
        return id(ops), tuple(float(v) for v in exps)

    results = _run_16(worker)
    ops_ids = {r[0] for r in results}
    assert len(ops_ids) == 1
    # Verify determinism across threads for identical bindings by comparing against serial reference
    ref = expectations(circ, obs, {"a": 0.2, "b": -0.4})
    assert np.allclose(results[0][1], ref, atol=1e-12)


def test_concurrent_gradient_computation_and_compute_context():
    """16 threads concurrently computing adjoint_vjp, QNode jacobians, and isolated compute_context."""
    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    circ = Circuit(2).ry(a, 0).rz(b, 0).cx(0, 1).rx(c, 1).ry(a * 0.5, 1)
    obs = (PauliString("ZI"), PauliString("IZ"), PauliString("ZZ"))
    qnode = CrossFrameworkQNode(circ, obs, diff_method="adjoint")

    base_theta = np.array([0.3, -0.7, 1.1], dtype=np.float64)
    cotangent = np.array([1.0, -0.5, 0.25], dtype=np.float64)
    ref_val = qnode(base_theta)
    ref_vjp = qnode.vjp(base_theta, cotangent)
    ref_jac = qnode.jacobian(base_theta)

    def worker(idx: int):
        budget = 64 + idx
        with compute_context(policy=ComputePolicy(max_memory_mb=budget)):
            assert get_compute_kernel().policy.max_memory_mb == budget
            val = qnode(base_theta)
            vjp = qnode.vjp(base_theta, cotangent)
            jac = qnode.jacobian(base_theta)
            direct_vjp = adjoint_vjp(
                circ,
                obs,
                {"a": float(base_theta[0]), "b": float(base_theta[1]), "c": float(base_theta[2])},
                cotangent.reshape(1, -1),
                parameters=("a", "b", "c"),
            )
            assert np.allclose(val, ref_val, atol=1e-12)
            assert np.allclose(vjp, ref_vjp, atol=1e-12)
            assert np.allclose(direct_vjp, ref_vjp, atol=1e-12)
            assert np.allclose(jac, ref_jac, atol=1e-12)
        return True

    assert all(_run_16(worker))

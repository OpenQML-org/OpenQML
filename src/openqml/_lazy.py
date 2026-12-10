"""Shared PEP 562 resolution without importing optional frameworks."""

from importlib import import_module

_DEPENDENCIES = {
    "torch": {"torch"},
    "triton": {"triton"},
    "jax": {"jax", "jaxlib"},
    "flax": {"flax", "jax", "jaxlib", "optax"},
    "optax": {"optax", "jax", "jaxlib"},
    "numpy": {"numpy"},
    "qiskit": {"qiskit"},
    "qiskit_aer": {"qiskit_aer", "qiskit"},
    "pennylane": {"pennylane"},
    "cirq": {"cirq"},
    "openqasm3": {"openqasm3"},
    "sympy": {"sympy"},
    "cotengra": {"cotengra"},
}

_OPTIONAL_ROOT_TO_EXTRA = {
    "torch": "torch",
    "triton": "triton",
    "jax": "jax",
    "jaxlib": "jax",
    "flax": "flax",
    "optax": "optax",
    "qiskit": "qiskit",
    "qiskit_aer": "qiskit_aer",
    "pennylane": "pennylane",
    "cirq": "cirq",
    "openqasm3": "openqasm3",
    "sympy": "sympy",
    "cotengra": "cotengra",
}


def resolve(name, package, exports, modules, namespace):
    if name in exports:
        module, symbol = exports[name]
    elif name in modules:
        module, symbol = modules[name], None
    else:
        raise AttributeError(f"module {package!r} has no attribute {name!r}")
    try:
        loaded = import_module(module, package)
    except ModuleNotFoundError as exc:
        missing_root = exc.name.split(".")[0] if exc.name else None
        expected = _DEPENDENCIES.get(name, ())
        if expected:
            if missing_root is not None and missing_root not in expected:
                raise
            extra = name
        else:
            extra = _OPTIONAL_ROOT_TO_EXTRA.get(missing_root) if missing_root else None
            if extra is None:
                raise
        from .errors import MissingDependencyError
        from .runtime._dependencies import install_hint

        raise MissingDependencyError(f"Cannot load {name}. Run: {install_hint(extra)}.") from exc
    value = loaded if symbol is None else getattr(loaded, symbol)
    namespace[name] = value
    return value

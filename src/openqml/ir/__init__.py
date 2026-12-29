"""Lazy ir namespace with one canonical implementation."""

from .._compat import install_namespace as _install_namespace

_install_namespace(
    __name__,
    "core",
    [
        "_buffer",
        "_clifford",
        "_control",
        "_serialization",
        "_structure",
        "_traversal",
        "compiler",
        "core",
        "dla",
        "observables",
        "parameters",
        "pauli_fusion",
        "phase_folding",
        "qinverse_design",
        "qsvt",
        "self_healing_ansatz",
        "templates",
        "zx_opt",
    ],
)

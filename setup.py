import os
import sys

from setuptools import Extension, setup

build_native = sys.implementation.name == "cpython" and os.environ.get("OPENQML_PURE_PYTHON") != "1"
stable_abi = sys.version_info >= (3, 11)
extensions = (
    [
        Extension(
            "openqml.sim._cpu_kernels",
            ["src/openqml/sim/_cpu_kernels.c"],
            define_macros=[("Py_LIMITED_API", "0x030B0000")] if stable_abi else [],
            py_limited_api=stable_abi,
            optional=True,
        )
    ]
    if build_native
    else []
)

setup(
    ext_modules=extensions,
    options={"bdist_wheel": {"py_limited_api": "cp311"}} if build_native and stable_abi else {},
)

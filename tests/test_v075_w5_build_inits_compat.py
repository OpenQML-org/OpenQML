"""Wave 5 audit tests for build config, workflows, _compat, finance._exports, and subpackages."""

from __future__ import annotations

import ast
import importlib
import os
import pathlib
import re
import subprocess
import sys
import types
import warnings

import pytest
from setuptools import Distribution, Extension
from setuptools.errors import CCompilerError, PlatformError

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "openqml"

ALL_SUBPACKAGES = (
    "openqml.autodiff",
    "openqml.compute",
    "openqml.finance",
    "openqml.interop",
    "openqml.interop.adapters",
    "openqml.ir",
    "openqml.qml",
    "openqml.qml.interfaces",
    "openqml.runtime",
    "openqml.sim",
)

LAZY_EXPORT_SUBPACKAGES = (
    "openqml.autodiff",
    "openqml.finance",
    "openqml.interop",
    "openqml.qml",
    "openqml.sim",
)

NAMESPACE_SUBPACKAGES = ("compute", "ir", "runtime")


def test_subpackage_inits_are_lazy_and_do_not_load_optional_frameworks():
    code = """
import importlib
import sys

subpackages = [
    "openqml.autodiff",
    "openqml.compute",
    "openqml.finance",
    "openqml.interop",
    "openqml.interop.adapters",
    "openqml.ir",
    "openqml.qml",
    "openqml.qml.interfaces",
    "openqml.runtime",
    "openqml.sim",
]
for name in subpackages:
    importlib.import_module(name)

heavy = {"torch", "jax", "flax", "qiskit", "cirq", "pennylane"}
loaded = heavy.intersection(sys.modules)
if loaded:
    raise RuntimeError(f"Eagerly loaded optional frameworks: {sorted(loaded)}")
"""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30, env=env)


@pytest.mark.parametrize("subpackage_name", LAZY_EXPORT_SUBPACKAGES)
def test_subpackage_lazy_exports_resolve_without_duplicates(subpackage_name: str):
    mod = importlib.import_module(subpackage_name)
    exports = mod._EXPORTS
    public = list(mod.__all__)
    assert len(public) == len(set(public)), f"Duplicate entries in {subpackage_name}.__all__"
    assert set(public) == set(exports), f"__all__ and _EXPORTS mismatch in {subpackage_name}"
    for name in public:
        value = getattr(mod, name)
        assert value is not None, f"{subpackage_name}.{name} resolved to None"
        assert name in dir(mod)


@pytest.mark.parametrize("subpkg", NAMESPACE_SUBPACKAGES)
def test_namespace_subpackages_cover_all_disk_modules_and_expose_dir(subpkg: str):
    mod = importlib.import_module(f"openqml.{subpkg}")
    children = set(mod.__dict__["_namespace_children"])
    disk_mods = {p.stem for p in (SRC_ROOT / subpkg).glob("*.py") if p.stem != "__init__"}
    assert disk_mods == children, (
        f"openqml.{subpkg} _namespace_children mismatch: "
        f"missing={sorted(disk_mods - children)}, extra={sorted(children - disk_mods)}"
    )
    listed = set(dir(mod))
    assert children.issubset(listed)
    for child in sorted(children):
        loaded = getattr(mod, child)
        assert isinstance(loaded, types.ModuleType)
        assert loaded.__name__ == f"openqml.{subpkg}.{child}"


def test_finance_exports_has_no_duplicates_and_covers_all_modules():
    exports_path = SRC_ROOT / "finance" / "_exports.py"
    tree = ast.parse(exports_path.read_text(encoding="utf-8"), filename=str(exports_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [
                k.value
                for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            ]
            assert len(keys) == len(set(keys)), f"Duplicate key in {exports_path}:{node.lineno}"
        elif isinstance(node, ast.List):
            vals = [
                e.value
                for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            assert len(vals) == len(set(vals)), f"Duplicate item in {exports_path}:{node.lineno}"

    import openqml._exports as root_exports
    import openqml.finance as finance
    import openqml.finance._exports as fin_exports

    assert set(fin_exports.EXPORTS) == set(fin_exports.PUBLIC)
    assert len(fin_exports.PUBLIC) == len(set(fin_exports.PUBLIC))

    disk_public_mods = {
        p.stem for p in (SRC_ROOT / "finance").glob("*.py") if not p.stem.startswith("_")
    }
    assert set(fin_exports.MODULES) == disk_public_mods

    for mod_name in sorted(fin_exports.MODULES):
        submod = getattr(finance, mod_name)
        assert isinstance(submod, types.ModuleType)

    for sym, (rel_mod, _attr) in root_exports.EXPORTS.items():
        if rel_mod.startswith(".finance."):
            assert sym in fin_exports.EXPORTS, f"{sym} missing from finance._exports"
            assert sym in finance.__all__, f"{sym} missing from finance.__all__"


def test_compat_aliases_resolve_cleanly_to_canonical_modules():
    import openqml._compat as compat

    assert len(compat._ALIASES) > 0
    for alias, target in compat._ALIASES.items():
        target_parts = target.split(".")
        target_py = REPO_ROOT / "src" / pathlib.Path(*target_parts).with_suffix(".py")
        target_dir = REPO_ROOT / "src" / pathlib.Path(*target_parts)
        is_pkg = target_dir.is_dir() and (target_dir / "__init__.py").is_file()
        assert target_py.is_file() or is_pkg, f"Alias target missing: {alias} -> {target}"
        if is_pkg:
            assert alias in compat._PACKAGES, f"Package alias {alias} missing from _PACKAGES"

    sample_aliases = (
        "openqml.simulator",
        "openqml.models",
        "openqml.gradients",
        "openqml.compiler",
        "openqml.backends",
        "openqml.adapters",
        "openqml.interfaces",
        "openqml.observables",
        "openqml.parameters",
    )
    for alias in sample_aliases:
        target = compat._ALIASES[alias]
        assert importlib.import_module(alias) is importlib.import_module(target)


def test_setup_py_syntax_metadata_and_optional_build_ext():
    setup_path = REPO_ROOT / "setup.py"
    source = setup_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(setup_path))
    has_cmd = any(
        isinstance(node, ast.ClassDef) and node.name == "_OptionalBuildExt"
        for node in tree.body
    )
    assert has_cmd

    for extra_env in ({}, {"OPENQML_PURE_PYTHON": "1"}):
        env = dict(os.environ, **extra_env)
        res = subprocess.run(
            [sys.executable, str(setup_path), "--name"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
            env=env,
        )
        assert res.stdout.strip() == "openqml"

    body_no_setup = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and getattr(n.value.func, "id", None) == "setup"
        )
    ]
    ns: dict[str, object] = {}
    exec(
        compile(ast.Module(body=body_no_setup, type_ignores=[]), str(setup_path), "exec"),
        ns,
    )
    opt_cls = ns["_OptionalBuildExt"]

    dist = Distribution()
    cmd = opt_cls(dist)
    ext_unix = Extension(
        "openqml.sim._cpu_kernels", ["src/openqml/sim/_cpu_kernels.c"], optional=True
    )
    cmd.extensions = [ext_unix]
    cmd.compiler = types.SimpleNamespace(compiler_type="unix")
    called = []
    cmd.build_extension = lambda ext: called.append(ext)
    cmd.build_extensions()
    assert "-std=c99" in ext_unix.extra_compile_args
    assert called == [ext_unix]

    ext_msvc = Extension(
        "openqml.sim._cpu_kernels", ["src/openqml/sim/_cpu_kernels.c"], optional=True
    )
    cmd_msvc = opt_cls(dist)
    cmd_msvc.extensions = [ext_msvc]
    cmd_msvc.compiler = types.SimpleNamespace(compiler_type="msvc")
    cmd_msvc.build_extension = lambda ext: None
    cmd_msvc.build_extensions()
    assert "-std=c99" not in (ext_msvc.extra_compile_args or [])

    cmd_fail = opt_cls(dist)
    cmd_fail.extensions = [ext_unix]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from setuptools.command.build_ext import build_ext as _base_build_ext

        orig_build_ext = _base_build_ext.build_extension
        orig_run = _base_build_ext.run
        try:
            _base_build_ext.build_extension = lambda self, ext: (_ for _ in ()).throw(
                CCompilerError("gcc not found")
            )
            cmd_fail.build_extension(ext_unix)
            _base_build_ext.run = lambda self: (_ for _ in ()).throw(
                PlatformError("MSVC not installed")
            )
            cmd_fail.run()
        finally:
            _base_build_ext.build_extension = orig_build_ext
            _base_build_ext.run = orig_run

    assert len(caught) == 2


def test_github_workflows_have_valid_test_paths_and_no_forbidden_strings():
    tokens = ("repro" + "duc", "\u590d\u73b0", "\u91cd\u73b0", "repro" + "_")
    forbidden = re.compile("|".join(tokens), re.IGNORECASE)
    workflows = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
    assert len(workflows) >= 3
    for wf in workflows:
        text = wf.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden string found in {wf}"
        for test_ref in set(re.findall(r"tests/[A-Za-z0-9_./-]+\.py", text)):
            assert (REPO_ROOT / test_ref).is_file(), f"Missing test in {wf}: {test_ref}"

    audited_py_files = [
        REPO_ROOT / "setup.py",
        SRC_ROOT / "_compat.py",
        SRC_ROOT / "finance" / "_exports.py",
        *(SRC_ROOT / pathlib.Path(*pkg.split(".")[1:]) / "__init__.py" for pkg in ALL_SUBPACKAGES),
    ]
    for path in audited_py_files:
        assert not forbidden.search(path.read_text(encoding="utf-8")), f"Forbidden string in {path}"

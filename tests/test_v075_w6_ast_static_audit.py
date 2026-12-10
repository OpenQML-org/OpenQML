"""W6-A2: Full-repository AST static defect, dead code, and internal reference consistency audit."""

from __future__ import annotations

import ast
import builtins
import importlib
from pathlib import Path

import openqml
from openqml._compat import _ALIASES
from openqml._exports import EXPORTS, MODULES, PUBLIC
from openqml.finance._exports import (
    EXPORTS as FIN_EXPORTS,
    MODULES as FIN_MODULES,
    PUBLIC as FIN_PUBLIC,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "openqml"
PY_FILES = sorted(PKG_ROOT.rglob("*.py"))

BUILTIN_NAMES = set(dir(builtins)) | {
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__spec__",
    "__builtins__",
    "__all__",
    "__path__",
    "__cached__",
    "__loader__",
    "__annotations__",
}

# Verified W6-A2 findings (read-only audit; source files intentionally unmodified):
_KNOWN_EXPORTS_NOT_IN_PUBLIC = frozenset(
    {
        "BenchmarkCase",
        "BenchmarkResult",
        "BenchmarkSuite",
        "ChannelKind",
        "ChannelSpec",
        "CircuitProfile",
        "ContinualEvalReport",
        "CutEntanglement",
        "EngineKind",
        "ExtendedStabilizerPlan",
        "FusedGateBlock",
        "MPSEntanglementReport",
        "MemoryBudgetExceededError",
        "MoEGradients",
        "MoERoutingReport",
        "NoiseModel",
        "PauliTerm",
        "QBMTrainingResult",
        "QNGResult",
        "QuantumBoltzmannMachine",
        "QuantumEWCConsolidator",
        "QuantumLoRAAdapter",
        "QuantumMoELayer",
        "QuantumNaturalGradientOptimizer",
        "QuantumStressTestPlan",
        "QuantumTrajectoryPlan",
        "RouterConfig",
        "SimulationReport",
        "StabilizerBranch",
        "StressScenario",
        "StressTestReport",
        "TrajectoryConfig",
        "TrajectoryResult",
        "UnifiedSimRouter",
        "auto_simulate",
        "build_torch_quantum_moe",
        "diagnose_barren_plateau",
        "fuse_circuit_gates",
        "gaussian_small_angle_init",
        "identity_block_init",
        "inspect_circuit",
        "mps_entanglement_report",
        "quantum_score_matching_loss",
        "run_simulator_benchmark",
    }
)


def _build_module_map() -> dict[str, Path]:
    mod_map: dict[str, Path] = {}
    for p in PY_FILES:
        rel_src = p.relative_to(SRC_ROOT)
        parts = list(rel_src.parts)
        if parts[-1] == "__init__.py":
            mod_name = ".".join(parts[:-1])
        else:
            parts[-1] = parts[-1][:-3]
            mod_name = ".".join(parts)
        mod_map[mod_name] = p
    return mod_map


def _parse_all() -> dict[Path, ast.Module]:
    return {p: ast.parse(p.read_text(encoding="utf-8"), filename=str(p)) for p in PY_FILES}


class _ScopeAnalyzer(ast.NodeVisitor):
    def __init__(self, has_future_annotations: bool) -> None:
        self.has_future_annotations = has_future_annotations
        self.scopes: list[set[str]] = [set()]
        self.globals_declared: list[set[str]] = [set()]
        self.nonlocals_declared: list[set[str]] = [set()]
        self.undefined: list[tuple[int, str]] = []

    def push_scope(self, initial: set[str] | None = None) -> None:
        self.scopes.append(set(initial or ()))
        self.globals_declared.append(set())
        self.nonlocals_declared.append(set())

    def pop_scope(self) -> None:
        self.scopes.pop()
        self.globals_declared.pop()
        self.nonlocals_declared.pop()

    def bind(self, name: str) -> None:
        if name in self.globals_declared[-1]:
            self.scopes[0].add(name)
        else:
            self.scopes[-1].add(name)

    def bind_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.bind(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for e in target.elts:
                self.bind_target(e)
        elif isinstance(target, ast.Starred):
            self.bind_target(target.value)
        elif isinstance(target, ast.Attribute):
            self.visit(target.value)
        elif isinstance(target, ast.Subscript):
            self.visit(target.value)
            self.visit(target.slice)

    def _collect_target_names(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.scopes[-1].add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for e in target.elts:
                self._collect_target_names(e)
        elif isinstance(target, ast.Starred):
            self._collect_target_names(target.value)

    def _collect_pattern_names(self, pat: ast.AST) -> None:
        if hasattr(ast, "MatchAs") and isinstance(pat, ast.MatchAs):
            if pat.name:
                self.scopes[-1].add(pat.name)
            if pat.pattern:
                self._collect_pattern_names(pat.pattern)
        elif hasattr(ast, "MatchStar") and isinstance(pat, ast.MatchStar):
            if pat.name:
                self.scopes[-1].add(pat.name)
        elif hasattr(ast, "MatchMapping") and isinstance(pat, ast.MatchMapping):
            if pat.rest:
                self.scopes[-1].add(pat.rest)
            for p in pat.patterns:
                self._collect_pattern_names(p)
        else:
            for child in ast.iter_child_nodes(pat):
                self._collect_pattern_names(child)

    def _collect_walrus(self, node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.NamedExpr):
                self.scopes[-1].add(child.target.id)
            self._collect_walrus(child)

    def prebind_block(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.scopes[-1].add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    self._collect_target_names(t)
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(stmt.target, ast.Name):
                    self.scopes[-1].add(stmt.target.id)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                self._collect_target_names(stmt.target)
                self.prebind_block(stmt.body)
                self.prebind_block(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars:
                        self._collect_target_names(item.optional_vars)
                self.prebind_block(stmt.body)
            elif isinstance(stmt, (ast.If, ast.While)):
                self.prebind_block(stmt.body)
                self.prebind_block(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                self.prebind_block(stmt.body)
                for h in stmt.handlers:
                    if h.name:
                        self.scopes[-1].add(h.name)
                    self.prebind_block(h.body)
                self.prebind_block(stmt.orelse)
                self.prebind_block(stmt.finalbody)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                for c in stmt.cases:
                    self._collect_pattern_names(c.pattern)
                    self.prebind_block(c.body)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    self.scopes[-1].add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        self.scopes[-1].add(alias.asname or alias.name)
            elif isinstance(stmt, ast.Global):
                self.globals_declared[-1].update(stmt.names)
            elif isinstance(stmt, ast.Nonlocal):
                self.nonlocals_declared[-1].update(stmt.names)
            self._collect_walrus(stmt)

    def is_bound(self, name: str) -> bool:
        if name in BUILTIN_NAMES:
            return True
        return any(name in s for s in reversed(self.scopes))

    def visit_Module(self, node: ast.Module) -> None:
        for n in ast.walk(node):
            if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
                return
        self.prebind_block(node.body)
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for d in node.args.defaults:
            self.visit(d)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        if not self.has_future_annotations:
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                if arg.annotation:
                    self.visit(arg.annotation)
            if node.args.vararg and node.args.vararg.annotation:
                self.visit(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation:
                self.visit(node.args.kwarg.annotation)
            if node.returns:
                self.visit(node.returns)

        arg_names = {
            a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        }
        if node.args.vararg:
            arg_names.add(node.args.vararg.arg)
        if node.args.kwarg:
            arg_names.add(node.args.kwarg.arg)
        for tp in getattr(node, "type_params", ()):
            arg_names.add(tp.name)

        self.push_scope(arg_names)
        self.prebind_block(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.pop_scope()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for b in node.bases:
            self.visit(b)
        for kw in node.keywords:
            self.visit(kw.value)
        tp_names = {tp.name for tp in getattr(node, "type_params", ())}
        self.push_scope(tp_names)
        self.prebind_block(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.pop_scope()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for d in node.args.defaults:
            self.visit(d)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        arg_names = {
            a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        }
        if node.args.vararg:
            arg_names.add(node.args.vararg.arg)
        if node.args.kwarg:
            arg_names.add(node.args.kwarg.arg)
        self.push_scope(arg_names)
        self.visit(node.body)
        self.pop_scope()

    def _visit_comp(self, node: ast.AST, elt_nodes: list[ast.AST]) -> None:
        self.push_scope()
        for i, gen in enumerate(node.generators):  # type: ignore[attr-defined]
            if i == 0:
                outer = self.scopes.pop()
                self.visit(gen.iter)
                self.scopes.append(outer)
            else:
                self.visit(gen.iter)
            self._collect_target_names(gen.target)
            for if_cond in gen.ifs:
                self.visit(if_cond)
        for e in elt_nodes:
            self.visit(e)
        self.pop_scope()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node, [node.key, node.value])

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not self.has_future_annotations:
            self.visit(node.annotation)
        if node.value:
            self.visit(node.value)
        self.bind_target(node.target)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for t in node.targets:
            self.bind_target(t)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            if not self.is_bound(node.target.id):
                self.undefined.append((node.lineno, node.target.id))
        else:
            self.visit(node.target)
        self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self.is_bound(node.id):
            self.undefined.append((node.lineno, node.id))


def test_all_source_files_parse_and_have_no_undefined_names() -> None:
    trees = _parse_all()
    assert len(trees) == 256
    undefined_findings: list[str] = []
    for p, tree in trees.items():
        has_future = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        )
        analyzer = _ScopeAnalyzer(has_future)
        analyzer.visit(tree)
        for lineno, name in analyzer.undefined:
            undefined_findings.append(f"{p.relative_to(REPO_ROOT)}:{lineno}:{name}")
    assert not undefined_findings, f"Undefined names found: {undefined_findings}"


def test_no_duplicate_definitions_or_dict_keys() -> None:
    trees = _parse_all()
    duplicates: list[str] = []

    def is_overload_or_prop(node: ast.AST) -> bool:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name) and dec.id in ("overload", "property"):
                return True
            if isinstance(dec, ast.Attribute) and dec.attr in (
                "setter",
                "deleter",
                "getter",
                "overload",
            ):
                return True
        return False

    def check_block(stmts: list[ast.stmt], path: Path) -> None:
        seen: dict[str, int] = {}
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if is_overload_or_prop(stmt):
                    continue
                if stmt.name in seen:
                    duplicates.append(
                        f"{path.relative_to(REPO_ROOT)}:{stmt.lineno}:{stmt.name}"
                    )
                else:
                    seen[stmt.name] = stmt.lineno
                check_block(stmt.body, path)

    def const_key(k: ast.AST):
        if isinstance(k, ast.Constant):
            return (type(k.value), k.value)
        if isinstance(k, ast.Tuple):
            elts = [const_key(e) for e in k.elts]
            if all(x is not None for x in elts):
                return tuple(elts)
        return None

    for p, tree in trees.items():
        check_block(tree.body, p)
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                seen_keys: set[object] = set()
                for k in node.keys:
                    if k is None:
                        continue
                    ck = const_key(k)
                    if ck is not None:
                        if ck in seen_keys:
                            duplicates.append(
                                f"{p.relative_to(REPO_ROOT)}:{k.lineno}:dict_key={ck[1]!r}"
                            )
                        seen_keys.add(ck)

    assert not duplicates, f"Duplicate definitions/keys found: {duplicates}"


def test_no_unreachable_code_or_shadowed_except() -> None:
    trees = _parse_all()
    issues: list[str] = []

    def check_stmts(stmts: list[ast.stmt], path: Path) -> None:
        terminated = False
        for stmt in stmts:
            if terminated:
                issues.append(f"{path.relative_to(REPO_ROOT)}:{stmt.lineno}:unreachable")
                break
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                terminated = True
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list) and sub:
                    check_stmts(sub, path)
            if isinstance(stmt, ast.Try):
                seen_broad = False
                for h in stmt.handlers:
                    if seen_broad:
                        issues.append(
                            f"{path.relative_to(REPO_ROOT)}:{h.lineno}:shadowed_except"
                        )
                    if h.type is None or (
                        isinstance(h.type, ast.Name)
                        and h.type.id in ("BaseException", "Exception")
                    ):
                        seen_broad = True
                    check_stmts(h.body, path)
            if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                for c in stmt.cases:
                    check_stmts(c.body, path)
            if isinstance(stmt, ast.If):
                if isinstance(stmt.test, ast.Constant):
                    if not stmt.test.value and stmt.body:
                        issues.append(
                            f"{path.relative_to(REPO_ROOT)}:{stmt.lineno}:dead_if_false"
                        )
                    if stmt.test.value and stmt.orelse:
                        issues.append(
                            f"{path.relative_to(REPO_ROOT)}:{stmt.orelse[0].lineno}:dead_else"
                        )

    for p, tree in trees.items():
        check_stmts(tree.body, p)

    assert not issues, f"Unreachable branches found: {issues}"


def test_internal_imports_resolve_cleanly() -> None:
    mod_map = _build_module_map()
    trees = _parse_all()
    broken: list[str] = []

    def resolve_relative(current_mod: str, is_init: bool, level: int, module: str | None) -> str | None:
        parts = current_mod.split(".")
        if not is_init:
            parts = parts[:-1]
        if level > len(parts):
            return None
        base = parts[: len(parts) - level + 1] if level > 1 else parts
        return ".".join(base + module.split(".")) if module else ".".join(base)

    for p, tree in trees.items():
        rel_src = p.relative_to(SRC_ROOT)
        parts = list(rel_src.parts)
        is_init = parts[-1] == "__init__.py"
        mod_name = ".".join(parts[:-1]) if is_init else ".".join(parts[:-1] + [parts[-1][:-3]])
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "openqml" or alias.name.startswith("openqml."):
                        if _ALIASES.get(alias.name, alias.name) not in mod_map:
                            broken.append(f"{p.relative_to(REPO_ROOT)}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                target_mod: str | None = None
                if node.level > 0:
                    target_mod = resolve_relative(mod_name, is_init, node.level, node.module)
                elif node.module and (node.module == "openqml" or node.module.startswith("openqml.")):
                    target_mod = node.module
                if target_mod is not None:
                    canon = _ALIASES.get(target_mod, target_mod)
                    if canon not in mod_map:
                        broken.append(f"{p.relative_to(REPO_ROOT)}:{node.lineno}:{target_mod}")
                        continue
                    mod_obj = importlib.import_module(canon)
                    for alias in node.names:
                        if alias.name == "*" or alias.name == "_cpu_kernels":
                            continue
                        if not hasattr(mod_obj, alias.name):
                            # Allow submodule imports
                            if f"{canon}.{alias.name}" not in mod_map:
                                broken.append(
                                    f"{p.relative_to(REPO_ROOT)}:{node.lineno}:from {target_mod} import {alias.name}"
                                )

    assert not broken, f"Broken internal imports found: {broken}"


def test_exports_and_eleven_init_files_consistency() -> None:
    init_files = sorted(PKG_ROOT.rglob("__init__.py"))
    assert len(init_files) == 11

    # Root _exports.py resolution
    for sym in EXPORTS:
        assert hasattr(openqml, sym), f"openqml.{sym} failed to resolve"
    mod_map = _build_module_map()
    for sym, mod_path in MODULES.items():
        if mod_path.startswith("."):
            canon = _ALIASES.get("openqml" + mod_path, "openqml" + mod_path)
            assert canon in mod_map, f"MODULES[{sym!r}] -> {mod_path} missing"

    assert set(PUBLIC).issubset(set(EXPORTS) | set(MODULES))
    # Root PUBLIC is intentionally converged to core symbols (<= 60) while EXPORTS keeps lazy compatibility aliases
    assert 1 <= len(PUBLIC) <= 60

    # Finance _exports.py consistency
    assert set(FIN_PUBLIC) == set(FIN_EXPORTS)
    for sym in FIN_EXPORTS:
        assert hasattr(openqml.finance, sym)
    for sym, mod_path in FIN_MODULES.items():
        if mod_path.startswith("."):
            assert f"openqml.finance{mod_path}" in mod_map

    # Lazy _EXPORTS subpackages
    for subpkg in ("openqml.autodiff", "openqml.interop", "openqml.qml", "openqml.sim"):
        mod_obj = importlib.import_module(subpkg)
        for sym in getattr(mod_obj, "__all__", ()):
            assert hasattr(mod_obj, sym), f"{subpkg}.{sym} failed to resolve"

    # Namespace packages (_install_namespace)
    for ns_pkg in ("openqml.compute", "openqml.ir", "openqml.runtime"):
        mod_obj = importlib.import_module(ns_pkg)
        impl_mod = mod_obj.__dict__["_namespace_implementation"]
        children = mod_obj.__dict__["_namespace_children"]
        assert impl_mod in mod_map
        for child in children:
            assert f"{ns_pkg}.{child}" in mod_map
        pkg_dir = PKG_ROOT / ns_pkg.split(".")[1]
        disk_children = {
            item.stem if item.is_file() else item.name
            for item in pkg_dir.iterdir()
            if item.name not in ("__init__.py", "__pycache__")
            and ((item.is_file() and item.suffix == ".py") or (item.is_dir() and (item / "__init__.py").exists()))
        }
        assert disk_children == set(children)

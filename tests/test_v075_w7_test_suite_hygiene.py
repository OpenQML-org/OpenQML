"""W7-A10: Test suite hygiene, anti-toy-test, and version consistency self-audit."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import openqml

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "tests"

REPRO_PATTERN = re.compile(r"reproduc|复现|重现|repro_|submission-training", re.IGNORECASE)
OUTDATED_VERSION_ASSERT_RE = re.compile(
    r"""(?:__version__|version\s*\(\s*['"]openqml['"]\s*\))\s*==\s*['"]0\.(?:[0-6]\d|7[0-4])\.\d+['"]"""
)

ASSERT_LIKE_CALLS = {
    "raises",
    "warns",
    "fail",
    "skip",
    "xfail",
    "exit",
    "approx",
    "compare_unitaries",
    "tree_close",
    "arrays_close",
    "arrays_equal",
    "assert_allclose",
    "assert_almost_equal",
    "assert_array_almost_equal",
    "assert_array_equal",
    "assert_equal",
    "assert_close",
}

KNOWN_REPRO_ALLOWLIST = {
    "test_v075_audit_differential_fuzz.py",
    "test_v075_w6_docs_examples_exec.py",
    "test_v075_w7_test_suite_hygiene.py",
}

KNOWN_ASSERTIONLESS_TESTS = {
    ("test_cost_scheduling.py", "test_numpy_scalar_profiles_are_json_serializable"),
}


def _iter_test_files() -> list[Path]:
    return sorted(TESTS_DIR.rglob("*.py"))


def _has_direct_assertion_like(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, (ast.Assert, ast.Raise)):
            return True
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Attribute):
                if func.attr.startswith(("assert", "_assert")) or func.attr in ASSERT_LIKE_CALLS:
                    return True
                if func.attr == "run" and any(kw.arg == "check" for kw in child.keywords):
                    return True
            elif isinstance(func, ast.Name):
                if func.id.startswith(("assert", "_assert")) or func.id in ASSERT_LIKE_CALLS:
                    return True
    return False


def _has_assertion_like(
    node: ast.AST, local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
) -> bool:
    if _has_direct_assertion_like(node):
        return True
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            helper = local_funcs.get(child.func.id)
            if helper is not None and _has_direct_assertion_like(helper):
                return True
    return False


def _is_empty_body(stmts: list[ast.stmt]) -> bool:
    body = stmts
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return True
    if all(isinstance(s, ast.Pass) for s in body):
        return True
    if all(
        isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is ...
        for s in body
    ):
        return True
    return False


def test_version_consistency_with_pyproject() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert openqml.__version__ == match.group(1) == "0.75.0"


def test_no_outdated_hardcoded_version_assertions() -> None:
    hits: list[str] = []
    for path in _iter_test_files():
        if path.name == "test_v075_w7_test_suite_hygiene.py":
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if OUTDATED_VERSION_ASSERT_RE.search(line):
                hits.append(f"{path.name}:{lineno}")
    assert hits == [], f"Outdated hardcoded version assertions found: {hits}"


def test_no_unallowlisted_repro_terms_in_tests() -> None:
    unexpected: list[str] = []
    for path in _iter_test_files():
        if path.name in KNOWN_REPRO_ALLOWLIST:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if REPRO_PATTERN.search(line):
                unexpected.append(f"{path.name}:{lineno}")
    assert unexpected == [], f"Unexpected repro/submission-training terms: {unexpected}"


def test_no_empty_or_new_assertionless_test_functions() -> None:
    empty_tests: list[str] = []
    unexpected_assertionless: list[tuple[str, str]] = []

    for path in _iter_test_files():
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(path))
        local_funcs = {
            n.name: n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                if _is_empty_body(node.body):
                    empty_tests.append(f"{path.name}:{node.lineno}:{node.name}")
                elif not _has_assertion_like(node, local_funcs):
                    key = (path.name, node.name)
                    if key not in KNOWN_ASSERTIONLESS_TESTS:
                        unexpected_assertionless.append(key)

    assert empty_tests == [], f"Empty test bodies found: {empty_tests}"
    assert unexpected_assertionless == [], (
        f"New assertionless test functions found: {unexpected_assertionless}"
    )


def test_v075_regression_suites_present_and_legacy_cleaned() -> None:
    v075_files = sorted(TESTS_DIR.glob("test_v075_*.py"))
    assert len(v075_files) >= 10
    assert not list(TESTS_DIR.glob("test_v05*_*.py"))
    assert not list(TESTS_DIR.glob("test_v06*_*.py"))

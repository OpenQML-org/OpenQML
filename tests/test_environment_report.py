"""Dependency closure, ABI probes and footprint claims must reflect observed evidence."""

import json
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest

import openqml as oq
import openqml.environment as environment
from openqml.cli import main


def test_compiler_report_distinguishes_executable_discovery_from_execution(monkeypatch):
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(environment.platform, "system", lambda: "Windows")
    monkeypatch.setattr(environment.shutil, "which", lambda command: None)
    report = environment._compiler_report()
    if not (report["command"] == "cl" and report["status"] == "not_found"):
        pytest.fail("Unexpected result.")
    if report["execution_checked"] is not False:
        pytest.fail("Unexpected result.")
    if report["graph_backends_without_cxx"] != ["aot_eager", "eager"]:
        pytest.fail("Unexpected result.")
    monkeypatch.setenv("CXX", "clang-cl")
    monkeypatch.setattr(environment.shutil, "which", lambda command: "/tools/" + command)
    report = environment._compiler_report()
    if not (report["path"] == "/tools/clang-cl" and report["status"] == "located"):
        pytest.fail("Unexpected result.")
    if report["execution_checked"] is not False:
        pytest.fail("Unexpected result.")


def test_extra_markers_cycles_and_conflicts_are_resolved_without_dev_dependencies(monkeypatch):
    packages = {
        "openqml": SimpleNamespace(
            version="1", requires=["alpha[fast]>=1", "devtool; extra == 'dev'"], files=[]
        ),
        "alpha": SimpleNamespace(
            version="1.2", requires=["beta>=2; extra == 'fast'", "openqml>=1"], files=[]
        ),
        "beta": SimpleNamespace(version="1.5", requires=[], files=[]),
    }
    monkeypatch.setattr(environment.metadata, "distribution", lambda name: packages[name])
    monkeypatch.setattr(environment, "_INTEGRATIONS", {})
    report = oq.environment_report()
    if set(report["dependencies"]) != {"openqml", "alpha", "beta"}:
        pytest.fail("Unexpected result.")
    if report["dependencies"]["beta"]["status"] != "incompatible":
        pytest.fail("Unexpected result.")
    if not (
        report["status"] == "error"
        and report["diagnostics"][0]["code"] == "DEPENDENCY_VERSION_CONFLICT"
    ):
        pytest.fail("Unexpected result.")


def test_missing_packages_are_diagnosed(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(environment.metadata, "distribution", missing)
    monkeypatch.setattr(environment, "_INTEGRATIONS", {})
    report = oq.environment_report()
    if not (
        report["status"] == "error" and report["dependencies"]["openqml"]["status"] == "missing"
    ):
        pytest.fail("Unexpected result.")


def test_footprint_counts_dependency_files_once_and_excludes_caches(monkeypatch, tmp_path):
    file = tmp_path / "runtime.bin"
    file.write_bytes(b"1234567")
    package = SimpleNamespace(
        version="1", requires=[], files=[file.name, file.name], locate_file=lambda _: file
    )
    monkeypatch.setattr(environment.metadata, "distribution", lambda _: package)
    monkeypatch.setattr(environment, "_INTEGRATIONS", {})
    report = oq.environment_report(include_sizes=True)
    if report["installed_footprint"]["bytes"] != 7:
        pytest.fail("Unexpected result.")
    if report["installed_footprint"]["file_paths_counted"] != 1:
        pytest.fail("Unexpected result.")
    if "pip_cache" not in report["installed_footprint"]["excludes"]:
        pytest.fail("Unexpected result.")


def test_isolated_probe_contains_import_failure_and_checks_real_numpy_bridge(monkeypatch, tmp_path):
    module = tmp_path / "broken_sdk.py"
    module.write_text("import os\nos._exit(7)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    result = environment._probe_import("broken_sdk", 10)
    if not (result["status"] == "error" and result["returncode"] == 7):
        pytest.fail("Unexpected result.")
    if environment.metadata.packages_distributions().get("torch"):
        if environment._probe_import("torch", 60)["checks"] != ["import", "numpy_array_bridge"]:
            pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"check_imports": 1},
        {"include_sizes": "yes"},
        {"import_timeout": 0},
        {"import_timeout": float("nan")},
    ],
)
def test_environment_options_are_validated(kwargs):
    with pytest.raises(oq.ValidationError):
        oq.environment_report(**kwargs)


def test_observed_environment_and_report_cli_are_machine_readable(tmp_path):
    report = oq.environment_report()
    assert report["status"] == "ok"
    assert report["dependency_count"] == len(report["dependencies"])
    assert report["integrations"]["scipy"]["required"]
    assert report["integrations"]["scipy"]["install_command"] == 'python -m pip install "openqml"'
    aliases = oq.environment_report(extras=("finance", "quantum-ai"))
    assert aliases["dependencies"] == report["dependencies"]
    if report["scope"] != "observed_environment_not_universal_compatibility":
        pytest.fail("Unexpected result.")
    target = tmp_path / "environment.json"
    if main(["doctor", "--report", "--output", str(target)]) != 0:
        pytest.fail("Unexpected result.")
    torch = json.loads(target.read_text())["integrations"]["torch"]
    if torch["required"]:
        pytest.fail("Unexpected result.")
    if "openqml[torch]" not in torch["install_command"]:
        pytest.fail("Unexpected result.")
    if main(["doctor", "--report", "--output", str(target)]) != 2:
        pytest.fail("Unexpected result.")


def test_missing_optional_integrations_are_healthy_and_selected_extras_are_required(monkeypatch):
    packages = {
        "openqml": SimpleNamespace(
            version="1", requires=["numpy", "torch; extra == 'torch'"], files=[]
        ),
        "numpy": SimpleNamespace(version="1", requires=[], files=[]),
    }

    def distribution(name):
        if name not in packages:
            raise PackageNotFoundError(name)
        return packages[name]

    monkeypatch.setattr(environment.metadata, "distribution", distribution)
    monkeypatch.setattr(environment, "_INTEGRATIONS", {"numpy": "numpy", "torch": "torch"})
    core = oq.environment_report()
    if core["status"] != "ok":
        pytest.fail("Unexpected result.")
    if core["integrations"]["torch"]["status"] != "not_installed":
        pytest.fail("Unexpected result.")
    if core["integrations"]["torch"]["required"]:
        pytest.fail("Unexpected result.")
    monkeypatch.setattr(
        environment, "_probe_import", lambda module, timeout: {"status": "ok", "checks": ["import"]}
    )
    if oq.environment_report(check_imports=True)["runtime_probe_coverage"] != ["imports"]:
        pytest.fail("Unexpected result.")
    selected = oq.environment_report(extras=("torch",))
    if selected["status"] != "error":
        pytest.fail("Unexpected result.")
    if not (selected["integrations"]["torch"]["required"]):
        pytest.fail("Unexpected result.")
    if selected["selected_extras"] != ["torch"]:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("extras", ["all", ["unknown"], [False]])
def test_invalid_extra_selections_are_rejected(extras):
    with pytest.raises(oq.ValidationError):
        oq.environment_report(extras=extras)


def test_device_memory_query_uses_selected_device_and_never_guesses():
    from openqml.errors import ValidationError
    from openqml.runtime.environment import _torch_free_device_memory

    devices = []
    module = SimpleNamespace(mem_get_info=lambda device: (devices.append(device) or 17, 32))
    torch = SimpleNamespace(
        device=lambda name: SimpleNamespace(type=name.split(":")[0], name=name),
        get_device_module=lambda kind: module,
    )
    assert _torch_free_device_memory(torch, "xpu:3") == 17
    assert devices[0].name == "xpu:3"
    assert _torch_free_device_memory(torch, "cuda:2") == 17
    assert devices[1].name == "cuda:2"
    assert _torch_free_device_memory(torch, "mps", SimpleNamespace()) is None
    with pytest.raises(ValidationError, match="invalid memory"):
        _torch_free_device_memory(torch, "xpu:3", SimpleNamespace(mem_get_info=lambda _: (33, 32)))


def test_hardware_summary_prefers_nvidia_then_reports_secondary_accelerators(monkeypatch):
    import sys

    # Selection metadata only; no tensors or accelerator execution are mocked.
    cuda = SimpleNamespace(is_available=lambda: True)
    xpu = SimpleNamespace(is_available=lambda: True)
    mps = SimpleNamespace(is_available=lambda: True)
    torch = SimpleNamespace(
        cuda=cuda,
        xpu=xpu,
        backends=SimpleNamespace(mps=mps),
        version=SimpleNamespace(cuda="12", hip=None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(environment, "_package_installed", lambda name: name == "torch")
    for expected, module in (("cuda", cuda), ("xpu", xpu), ("mps", mps)):
        report = environment.hardware_summary()
        assert report["gpu_detection_mode"] == "verified"
        assert report["gpu_device_type"] == expected
        assert report["gpu_detected"]
        module.is_available = lambda: False
    assert not environment.hardware_summary()["gpu_detected"]

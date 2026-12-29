"""Runtime dependency, hardware readiness, isolated import and footprint reports."""

import importlib.metadata as metadata
import math
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion

from ..errors import ValidationError
from ._dependencies import install_hint

_INTEGRATIONS = {
    "numpy": "numpy",
    "scipy": "scipy",
    "torch": "torch",
    "jax": "jax",
    "flax": "flax",
    "optax": "optax",
    "qiskit": "qiskit",
    "qiskit-aer": "qiskit_aer",
    "triton": "triton",
    "pennylane": "pennylane",
    "cirq-core": "cirq",
    "openqasm3": "openqasm3",
    "sympy": "sympy",
    "cotengra": "cotengra",
    "openfermion": "openfermion",
    "stim": "stim",
    "cuquantum-python-cu12": "cuquantum",
    "cuquantum-python-cu13": "cuquantum",
}

_ML_FRAMEWORKS = ("numpy", "torch", "jax", "flax", "optax")


def _compiler_report():
    raw_cxx = (os.environ.get("CXX") or "").strip()
    command = raw_cxx or ("cl" if platform.system() == "Windows" else "c++")
    try:
        tokens = shlex.split(command, posix=(platform.system() != "Windows"))
    except ValueError:
        tokens = [command]
    path = shutil.which(tokens[0]) if tokens else None
    return {
        "command": command,
        "path": path,
        "status": "located" if path else "not_found",
        "execution_checked": False,
        "graph_backends_without_cxx": ["aot_eager", "eager"],
    }


def _c_simd_available() -> bool:
    try:
        from ..sim import _cpu_kernels  # noqa: F401

        return True
    except Exception:
        return False


def _package_installed(name: str) -> bool:
    try:
        metadata.distribution(name)
        return True
    except (metadata.PackageNotFoundError, KeyError):
        return False


def _detect_gpu_hint() -> tuple[bool, str]:
    """Lightweight GPU presence check without eagerly importing torch or jax."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        is_avail = getattr(cuda, "is_available", None)
        if callable(is_avail):
            try:
                return bool(is_avail()), "verified"
            except Exception:
                return False, "verified"
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None and cuda_visible.strip() in {"", "-1", "none", "None"}:
        return False, "hint"
    return shutil.which("nvidia-smi") is not None, "hint"


def hardware_summary() -> dict:
    "Return a fast, lazy-import-safe summary of local compute readiness and auto-backend advice."
    c_simd = _c_simd_available()
    ml_ready = {pkg: _package_installed(pkg) for pkg in _ML_FRAMEWORKS}
    gpu_hint, gpu_mode = _detect_gpu_hint()
    gpu_runtime_ready = (
        ml_ready.get("torch", False)
        or ml_ready.get("jax", False)
        or _package_installed("cuquantum")
        or _package_installed("cuquantum-python-cu12")
        or _package_installed("cuquantum-python-cu13")
    )
    gpu_detected = gpu_hint and gpu_runtime_ready
    if gpu_detected:
        if gpu_mode != "verified":
            resolved_engine = "gpu candidate (unverified)"
        else:
            version = getattr(sys.modules.get("torch"), "version", None)
            if getattr(version, "hip", None):
                resolved_engine = "gpu (PyTorch ROCm)"
            elif getattr(version, "cuda", None):
                resolved_engine = "gpu (CUDA)"
            else:
                resolved_engine = "gpu (PyTorch runtime)"
        fallback_chain = ["gpu", "cpu", "numpy"]
    elif c_simd:
        resolved_engine = "cpu (C/SIMD accelerated)"
        fallback_chain = ["cpu", "numpy"]
    else:
        resolved_engine = "cpu (NumPy fallback)"
        fallback_chain = ["cpu", "numpy"]
    return {
        "cpu_count": os.cpu_count() or 1,
        "c_simd_kernel": c_simd,
        "gpu_detected": gpu_detected,
        "gpu_detection_mode": gpu_mode,
        "ml_frameworks": ml_ready,
        "recommended_backend": "auto",
        "resolved_default_engine": resolved_engine,
        "fallback_chain": fallback_chain,
    }


def _probe_import(module, timeout):
    """A broken binary import cannot terminate or alter the caller's SDK state."""
    code = f"import importlib\nimportlib.import_module({module!r})\n"
    checks = ["import"]
    if module == "torch":
        code += """\
import numpy as np
import torch

x = torch.tensor([1.0], requires_grad=True)
x.square().sum().backward()
if x.detach().cpu().numpy()[0] != 1 or torch.from_numpy(np.ones(1)).shape != (1,):
    raise SystemExit("Torch and NumPy arrays did not interoperate.")
"""
        checks.append("numpy_array_bridge")
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return {"status": "error", "reason": "import_timeout"}
    except OSError:
        return {"status": "error", "reason": "probe_launch_failed"}
    return (
        {"status": "ok", "checks": checks}
        if result.returncode == 0
        else {
            "status": "error",
            "reason": "runtime_probe_failed",
            "requested_checks": checks,
            "returncode": result.returncode,
            "detail": result.stderr[-2000:],
        }
    )


def environment_report(*, check_imports=False, include_sizes=False, import_timeout=60, extras=()):
    """Report core or explicitly selected extras; never install or update anything.

    Import probes run in separate processes. Optional byte counts cover logical
    files in the runtime dependency closure, deduplicated by resolved path;
    pip/build caches and unrelated installed packages are excluded. Metadata
    compatibility and successful imports are not a universal platform guarantee.
    """
    if type(check_imports) is not bool or type(include_sizes) is not bool:
        raise ValidationError("Report flags must be booleans.")
    if type(import_timeout) not in {int, float} or not (0 < import_timeout < math.inf):
        raise ValidationError("import_timeout must be finite and positive.")
    if isinstance(extras, str) or not isinstance(extras, (tuple, list, set, frozenset)):
        raise ValidationError("extras must be a collection of installation extra names.")
    allowed = {
        "all",
        "torch",
        "gpu",
        "jax",
        "flax",
        "qiskit",
        "aer",
        "stim",
        "openfermion",
        "cuquantum",
        "cuquantum-cu13",
        "qasm",
        "pennylane",
        "cirq",
        "symbolic",
        "compute",
        "finance",
        "quantum-ai",
        "dev",
    }
    invalid = [e for e in extras if not isinstance(e, str) or e not in allowed]
    if invalid:
        raise ValidationError(
            f"Unknown installation extra in extras: {invalid[0]!r}.",
            hint=f"Valid extras: {', '.join(sorted(allowed))}.",
        )
    selected_extras = frozenset(extras)
    distributions, requested, dependencies, diagnostics = {}, {}, {}, []
    evaluated = set()
    pending = [("openqml", selected_extras)]
    while pending:
        name, extras = pending.pop()
        key = canonicalize_name(name)
        previous = requested.get(key)
        if previous is not None and extras <= previous:
            continue
        requested[key] = extras | (previous or frozenset())
        if key not in distributions:
            try:
                distributions[key] = metadata.distribution(name)
            except metadata.PackageNotFoundError:
                distributions[key] = None
        distribution = distributions[key]
        if distribution is None:
            dependencies[key] = {"status": "missing"}
            diagnostics.append({"code": "DEPENDENCY_MISSING", "package": key, "severity": "error"})
            continue
        dependencies.setdefault(key, {"status": "installed", "version": distribution.version})
        for text in distribution.requires or ():
            try:
                requirement = Requirement(text)
            except InvalidRequirement:
                diagnostics.append(
                    {"code": "DEPENDENCY_METADATA_INVALID", "package": key, "severity": "error"}
                )
                continue
            if requirement.marker and not any(
                requirement.marker.evaluate({"extra": extra}) for extra in requested[key] | {""}
            ):
                continue
            child = canonicalize_name(requirement.name)
            identity = (
                key,
                child,
                frozenset(requirement.extras),
                requirement.specifier,
                requirement.url,
            )
            if identity in evaluated:
                continue
            evaluated.add(identity)
            if child not in distributions:
                try:
                    distributions[child] = metadata.distribution(requirement.name)
                except metadata.PackageNotFoundError:
                    distributions[child] = None
            installed = distributions[child]
            try:
                compatible = installed is None or requirement.specifier.contains(
                    installed.version, prereleases=True
                )
            except (InvalidVersion, TypeError):
                compatible = False
            if not compatible:
                dependencies[child] = {"status": "incompatible", "version": installed.version}
                diagnostics.append(
                    {
                        "code": "DEPENDENCY_VERSION_CONFLICT",
                        "package": child,
                        "required_by": key,
                        "specifier": str(requirement.specifier),
                        "severity": "error",
                    }
                )
            if requirement.url:
                diagnostics.append(
                    {
                        "code": "DIRECT_DEPENDENCY_URL_UNVERIFIED",
                        "package": child,
                        "severity": "warning",
                    }
                )
            pending.append((requirement.name, frozenset(requirement.extras)))
    integrations = {}
    for package, module in _INTEGRATIONS.items():
        integration = package if package.startswith("cuquantum-python-") else module
        extra = {
            "cuquantum-python-cu12": "cuquantum",
            "cuquantum-python-cu13": "cuquantum-cu13",
        }.get(package, module)
        entry = dependencies.get(package)
        required = entry is not None
        if entry is None:
            try:
                installed = metadata.distribution(package)
                entry = {"status": "installed", "version": installed.version}
            except metadata.PackageNotFoundError:
                entry = {"status": "not_installed"}
        integrations[integration] = {
            **entry,
            "required": required,
            "install_command": install_hint(extra),
        }
        if check_imports and entry["status"] == "installed":
            probe = _probe_import(module, import_timeout)
            integrations[integration]["import"] = probe
            if probe["status"] != "ok":
                diagnostics.append(
                    {
                        "code": "INTEGRATION_RUNTIME_PROBE_FAILED",
                        "integration": integration,
                        "severity": "error" if required else "warning",
                    }
                )
    footprint = None
    if include_sizes:
        seen, total, missing = set(), 0, 0
        for distribution in distributions.values():
            if distribution is None:
                continue
            for file in distribution.files or ():
                path = distribution.locate_file(file)
                if path is None:
                    continue
                key = os.path.normcase(str(path.resolve()))
                if key in seen:
                    continue
                seen.add(key)
                try:
                    info = path.stat()
                    if stat.S_ISREG(info.st_mode):
                        total += info.st_size
                except OSError:
                    missing += 1
        footprint = {
            "scope": "logical_runtime_dependency_files",
            "bytes": total,
            "file_paths_counted": len(seen),
            "missing_recorded_paths": missing,
            "excludes": ["pip_cache", "build_cache", "unrelated_distributions"],
        }
    probes = [entry["import"] for entry in integrations.values() if "import" in entry]
    probe_coverage = ["imports"] if probes else []
    if any("numpy_array_bridge" in p.get("checks", p.get("requested_checks", ())) for p in probes):
        probe_coverage.append("Torch_NumPy_bridge")
    hw = hardware_summary()
    return {
        "schema": "openqml.environment_report",
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "status": "error" if any(d["severity"] == "error" for d in diagnostics) else "ok",
        "scope": "observed_environment_not_universal_compatibility",
        "selected_extras": sorted(selected_extras),
        "isolated_import_checks": check_imports,
        "runtime_probe_coverage": probe_coverage,
        "accelerator_execution_checked": False,
        "hardware": hw,
        "recommended_backend": hw["recommended_backend"],
        "cxx_compiler": _compiler_report(),
        "dependency_count": len(dependencies),
        "dependencies": dict(sorted(dependencies.items())),
        "integrations": integrations,
        "installed_footprint": footprint,
        "diagnostics": diagnostics,
    }

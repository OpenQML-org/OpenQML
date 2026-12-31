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


def _torch_autocast_dtype(torch, device_type: str):
    """Return the active autocast dtype using the installed Torch API."""
    try:
        enabled = torch.is_autocast_enabled(device_type)
    except TypeError:
        # Older Torch releases expose device-specific queries.
        query = (
            torch.is_autocast_enabled
            if device_type == "cuda"
            else getattr(torch, f"is_autocast_{device_type}_enabled", None)
        )
        enabled = query() if query is not None else False
    if not enabled:
        return None
    query_dtype = getattr(torch, "get_autocast_dtype", None)
    if query_dtype is not None:
        return query_dtype(device_type)
    legacy_type = "gpu" if device_type == "cuda" else device_type
    query_dtype = getattr(torch, f"get_autocast_{legacy_type}_dtype", None)
    if query_dtype is None:
        raise RuntimeError(f"Torch cannot query the active autocast dtype for {device_type}.")
    return query_dtype()


def _torch_free_device_memory(torch, device, module=None):
    """Return real device-local free bytes, or None when not exposed."""
    device = torch.device(device)
    if device.type == "cpu":
        return None
    if module is None:
        getter = getattr(torch, "get_device_module", None)
        module = getter(device.type) if getter is not None else getattr(torch, device.type, None)
    query = getattr(module, "mem_get_info", None)
    if not callable(query):
        return None
    free, total = query(device)
    if not 0 <= free <= total:
        raise ValidationError("The device returned invalid memory capacity.")
    return int(free)


def _distributed_transports(dist, group):
    """Device types registered on a real process group, not guessed from packages."""
    backend = str(dist.get_backend(group)).lower()
    if backend == "nccl":
        return {"cuda": backend}
    if backend == "fake":
        return {}
    getter = getattr(dist, "get_backend_config", None)
    if getter is None:
        if backend == "gloo":
            return {"cpu": backend}
        raise ValidationError("This process group does not expose its device transports.")
    config = getter(group)
    return {
        kind: name
        for kind, name in (
            entry.strip().split(":", 1) for entry in config.split(",") if ":" in entry
        )
        if name != "fake"
    }


def _distributed_rank_device(torch, dist, group, requested):
    """Bind to a real device supported by the initialized process group."""
    owner = group if group is not None else dist.group.WORLD
    bound = getattr(owner, "bound_device_id", None)
    explicit = None if requested is None else torch.device(requested)
    # Gloo with a CPU selection is also supported on Torch versions that
    # do not expose a composite backend configuration.
    if str(dist.get_backend(group)).lower() == "gloo" and (
        (explicit is None and (bound is None or bound.type == "cpu"))
        or (explicit is not None and explicit.type == "cpu")
    ):
        backends = {"cpu": "gloo"}
    else:
        backends = _distributed_transports(dist, group)
    if explicit is None:
        if bound is not None:
            device = torch.device(bound)
        elif "cpu" in backends:
            device = torch.device("cpu")
        elif len(backends) == 1:
            device = torch.device(next(iter(backends)))
        else:
            raise ValidationError("Specify a device supported by the initialized process group.")
    else:
        device = explicit
        if device.index is None and bound is not None and bound.type == device.type:
            device = bound
    if device.type not in backends:
        raise ValidationError(f"The process group has no real transport for {device.type!r}.")
    if device.type == "cpu":
        if bound is not None and bound.type != "cpu":
            raise ValidationError(
                "The requested device does not match the process group's bound device."
            )
        return torch.device("cpu"), None

    get_module = getattr(torch, "get_device_module", None)
    try:
        module = (
            get_module(device.type) if get_module is not None else getattr(torch, device.type, None)
        )
    except (RuntimeError, ValueError) as exc:
        raise ValidationError(f"No device module is registered for {device.type!r}.") from exc
    required = ("is_available", "device_count", "current_device", "set_device")
    if module is None or not all(callable(getattr(module, attr, None)) for attr in required):
        raise ValidationError(f"{device.type!r} has no process-local accelerator device interface.")
    if not module.is_available():
        raise ValidationError(f"No actual {device.type!r} accelerator is available.")
    count = module.device_count()
    if device.index is None:
        # An unindexed accelerator request selects its type, not rank
        # zero. Explicit indices and a bound process group still win.
        local_rank = os.environ.get("LOCAL_RANK")
        try:
            index = int(local_rank) if local_rank is not None else module.current_device()
        except ValueError as exc:
            raise ValidationError("LOCAL_RANK must be an integer.") from exc
        if index < 0:
            raise ValidationError("LOCAL_RANK or current device index must be nonnegative.")
        index = 0 if count == 1 and local_rank is not None else index
        device = torch.device(device.type, index)
    if not 0 <= device.index < count:
        raise ValidationError(f"The selected {device.type!r} device is not visible to this rank.")
    if bound is not None and device != bound:
        raise ValidationError(
            "The requested device does not match the process group's bound device."
        )
    module.set_device(device)
    return device, module


def _torch_visible_accelerators(torch):
    """Return available accelerator types in preferred order and probe coverage."""
    available = []
    checked = False
    backends = getattr(torch, "backends", None)
    for kind, module in (
        ("cuda", getattr(torch, "cuda", None)),
        ("xpu", getattr(torch, "xpu", None)),
        ("mps", getattr(backends, "mps", None)),
    ):
        query = getattr(module, "is_available", None)
        if callable(query):
            try:
                ready = bool(query())
            except (RuntimeError, OSError, TypeError, ValueError):
                continue
            checked = True
            if ready:
                available.append(kind)
    return tuple(available), checked


def _detect_gpu_hint() -> tuple[bool, str, str | None]:
    """Lightweight GPU presence check without eagerly importing torch or jax."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        available, checked = _torch_visible_accelerators(torch_mod)
        if available:
            return True, "verified", available[0]
        if checked:
            return False, "verified", None
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible is not None and cuda_visible.strip() in {"", "-1", "none", "None"}:
        return False, "hint", None
    hint = shutil.which("nvidia-smi") is not None
    return hint, "hint", "cuda" if hint else None


def hardware_summary() -> dict:
    "Return a fast, lazy-import-safe summary of local compute readiness and auto-backend advice."
    c_simd = _c_simd_available()
    ml_ready = {pkg: _package_installed(pkg) for pkg in _ML_FRAMEWORKS}
    gpu_hint, gpu_mode, gpu_type = _detect_gpu_hint()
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
            if gpu_type == "cuda" and getattr(version, "hip", None):
                resolved_engine = "gpu (PyTorch ROCm)"
            elif gpu_type == "cuda" and getattr(version, "cuda", None):
                resolved_engine = "gpu (CUDA)"
            elif gpu_type == "xpu":
                resolved_engine = "gpu (PyTorch XPU)"
            elif gpu_type == "mps":
                resolved_engine = "gpu (PyTorch Metal)"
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
        "gpu_device_type": gpu_type if gpu_detected else None,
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

"""Command-line diagnostics, hardware readiness, quickstart, benchmarking, and IR tools."""

import argparse
import json
import platform
import sys
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import (
    OpenQMLError,
    __version__,
    circuit_stats,
    convert,
    decompose,
    environment_report,
    estimate_resources,
    inspect_python,
    list_backends,
    optimize,
    plan_conversion,
)
from .runtime.environment import hardware_summary


def _write_output(path, value, force):
    if force:
        from .qml._archive import atomic_write

        atomic_write(path, lambda stream: stream.write(value.encode("utf-8")))
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(value)


def _read_input_text(path: Path, *, max_bytes: int, label: str = "Input file") -> str:
    if not path.exists():
        raise ValueError(f"{label} not found: {path}")
    if path.is_dir():
        raise ValueError(f"{label} is a directory, expected a file: {path}")
    if max_bytes < 1 or path.stat().st_size > max_bytes:
        raise ValueError(f"{label} exceeds size limit ({max_bytes} bytes).")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8 text: {path}") from exc


def _gpu_detection_label(hw: dict) -> str:
    if hw["gpu_detected"]:
        return "yes" if hw.get("gpu_detection_mode") == "verified" else "unverified candidate"
    return "no" if hw.get("gpu_detection_mode") == "verified" else "not verified"


def _format_doctor_table(packages: dict, hw: dict) -> str:
    ml_keys = ("torch", "jax", "flax", "optax")
    opt_keys = (
        "qiskit",
        "qiskit-aer",
        "pennylane",
        "cirq-core",
        "openqasm3",
        "sympy",
        "cotengra",
        "stim",
        "openfermion",
    )
    lines = [
        "OpenQML Doctor",
        (
            f"  Python:               {platform.python_version()} ({platform.system()} "
            f"{platform.machine()})"
        ),
        f"  CPU Cores:            {hw['cpu_count']}",
        f"  C/SIMD Acceleration:  {'enabled' if hw['c_simd_kernel'] else 'numpy-fallback'}",
        f"  GPU Detected:         {_gpu_detection_label(hw)}",
        f"  Recommended Backend:  {hw['recommended_backend']} -> {hw['resolved_default_engine']}",
        "",
        "Core Dependencies:",
    ]
    for pkg in ("numpy", "scipy", "packaging", "psutil"):
        lines.append(f"  {pkg:<16} {packages.get(pkg, 'missing')}")
    lines.extend(("", "ML Frameworks:"))
    for pkg in ml_keys:
        status = packages.get(pkg, "missing")
        marker = "ready" if status == "installed" else "missing"
        lines.append(f"  {pkg:<16} {marker}")
    lines.append("")
    lines.append("Optional Integrations:")
    for pkg in opt_keys:
        status = packages.get(pkg, "missing")
        lines.append(f"  {pkg:<16} {status}")
    lines.append("")
    lines.append(f"Registered Backends ({len(packages['registered_backends'])}):")
    lines.append(f"  {', '.join(packages['registered_backends'])}")
    return "\n".join(lines) + "\n"


def _format_info_table(payload: dict) -> str:
    hw = payload["hardware"]
    ml_ready = [k for k, v in hw["ml_frameworks"].items() if v]
    lines = [
        f"OpenQML {payload['version']}",
        f"  Python:               {payload['python']} ({payload['platform']})",
        f"  CPU Cores:            {hw['cpu_count']}",
        f"  C/SIMD Acceleration:  {'enabled' if hw['c_simd_kernel'] else 'numpy-fallback'}",
        f"  GPU Detected:         {_gpu_detection_label(hw)}",
        f"  ML Frameworks Ready:  {', '.join(ml_ready) if ml_ready else 'none'}",
        f"  Recommended Backend:  {hw['recommended_backend']} ({hw['resolved_default_engine']})",
        f"  Fallback Chain:       {' -> '.join(hw['fallback_chain'])}",
    ]
    return "\n".join(lines) + "\n"


def _parse_csv_ints(raw: str, name: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one positive integer (e.g. 6,8).")
    values: list[int] = []
    for part in parts:
        try:
            n = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {part!r} in {name}.") from exc
        if n < 1:
            raise ValueError(f"All values in {name} must be positive integers; got {n}.")
        values.append(n)
    return tuple(values)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="openqml",
        description=(
            "Quantum AI research, hybrid ML, quantitative finance, and circuit conversion."
        ),
    )
    parser.add_argument("-V", "--version", action="version", version=f"openqml {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    quantum = commands.add_parser("quantumai", help="Train and measure a quantum memory channel")
    actions = quantum.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="Fit paired records from CSV, JSONL, or NPZ")
    train.add_argument("data", type=Path)
    train.add_argument("weights", type=Path)
    train.add_argument(
        "--task", choices=("classification", "sequence"), help="Required for new weights"
    )
    train.add_argument("--resume", type=Path, help="Continue training a saved quantum channel")
    fields = train.add_mutually_exclusive_group(required=True)
    fields.add_argument("--input", help="Text or vector field")
    fields.add_argument("--features", nargs="+", help="Numeric fields in encoding order")
    train.add_argument("--target", required=True)
    train.add_argument("--memory-dim", type=int, help="Required for new weights")
    train.add_argument(
        "--batch-size", type=int, help="Reread this many rows at a time per evaluation"
    )
    train.add_argument("--iterations", type=int, required=True)
    train.add_argument("--force", action="store_true")
    measure = actions.add_parser("predict", help="Measure a saved channel")
    measure.add_argument("weights", type=Path)
    measure.add_argument("--output-steps", type=int, help="Number of sequence sites to measure")
    query = measure.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--vector", nargs="+", type=float)
    for sub in (train, measure):
        sub.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
        sub.add_argument("--memory-mb", type=float)
        sub.add_argument("--seed", type=int)

    doctor = commands.add_parser(
        "doctor",
        help="Check hardware readiness, ML/optional dependencies, and auto-backend status",
    )
    doctor.add_argument(
        "--report", action="store_true", help="Include full dependency and platform details"
    )
    doctor.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit JSON output (default unless --table is set)",
    )
    doctor.add_argument(
        "--table",
        action="store_true",
        help="Display a human-readable hardware and dependency table",
    )
    doctor.add_argument(
        "--check-imports", action="store_true", help="Probe imports in isolated subprocesses"
    )
    doctor.add_argument(
        "--sizes", action="store_true", help="Measure installed dependency file footprint"
    )
    doctor.add_argument("--output", type=Path, help="Write report output to a file")
    doctor.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    doctor.add_argument(
        "--extra", action="append", default=[], help="Check a selected installation extra"
    )

    info_cmd = commands.add_parser(
        "info",
        help="Show OpenQML version, hardware acceleration, and recommended backend",
    )
    info_cmd.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    quickstart_cmd = commands.add_parser(
        "quickstart",
        help="Run a fast end-to-end auto-backend check and show starter usage",
    )
    quickstart_cmd.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON output"
    )

    bench_cmd = commands.add_parser(
        "benchmark",
        help="Benchmark execution engines, SIMD speedup, and numerical agreement",
    )
    bench_cmd.add_argument("--qubits", required=True, help="Comma-separated problem widths")
    for option in ("depth", "repeats", "warmup", "trajectories", "bond-dim"):
        bench_cmd.add_argument("--" + option, type=int, required=True)
    bench_cmd.add_argument("--truncation", type=float, required=True)
    bench_cmd.add_argument("--memory-mb", type=float, required=True)
    bench_cmd.add_argument("--seed", type=int)
    bench_cmd.add_argument(
        "--engines",
        help="Optional comma-separated engine list (e.g. statevector_c,statevector_numpy)",
    )
    bench_cmd.add_argument(
        "--no-noisy", action="store_true", help="Skip noisy trajectory benchmarks"
    )
    bench_cmd.add_argument(
        "--json", dest="as_json", action="store_true", help="Emit JSON instead of a Markdown table"
    )
    bench_cmd.add_argument("-o", "--output", type=Path, help="Write benchmark output to a file")
    bench_cmd.add_argument("--force", action="store_true", help="Overwrite an existing output file")

    python = commands.add_parser(
        "inspect-python", help="Statically inspect Python source without executing it"
    )
    python.add_argument("input", type=Path)
    python.add_argument("--max-source-bytes", type=int, default=8_000_000)
    python.add_argument("--max-tokens", type=int, default=200_000)
    python.add_argument("--max-nodes", type=int, default=100_000)

    resources = commands.add_parser(
        "resources", help="Estimate memory and compute footprint for a serialized model/circuit"
    )
    resources.add_argument("input", type=Path)
    resources.add_argument(
        "--from", dest="source", choices=("json", "openqasm2", "openqasm3"), required=True
    )
    resources.add_argument("--max-qubits", type=int)
    resources.add_argument("--max-memory-mb", type=float, default=256)
    resources.add_argument("--batch-size", type=int, default=1)
    resources.add_argument("--max-operations", type=int, default=100_000)
    resources.add_argument("--max-depth", type=int, default=64)

    command = commands.add_parser(
        "convert", help="Convert between OpenQML JSON and OpenQASM 2/3 formats"
    )
    command.add_argument("input", type=Path)
    command.add_argument(
        "--from", dest="source", choices=("json", "openqasm2", "openqasm3"), required=True
    )
    command.add_argument(
        "--to", dest="target", choices=("json", "openqasm2", "openqasm3"), required=True
    )
    command.add_argument("-o", "--output", type=Path)
    command.add_argument("--force", action="store_true", help="Replace an existing output file")
    command.add_argument(
        "--diagnostics", action="store_true", help="Write JSON diagnostics to stderr"
    )
    command.add_argument(
        "--check", action="store_true", help="Print a JSON conversion plan without exporting"
    )
    command.add_argument("--max-operations", type=int, default=100_000)
    command.add_argument("--max-depth", type=int, default=64)
    command.add_argument("--max-output-statements", type=int, default=100_000)
    command.add_argument("--max-output-bytes", type=int, default=2_000_000)

    inspection = commands.add_parser(
        "inspect", help="Report width, parameters, and operation counts"
    )
    inspection.add_argument("input", type=Path)
    inspection.add_argument(
        "--from", dest="source", choices=("json", "openqasm2", "openqasm3"), required=True
    )

    optimization = commands.add_parser(
        "optimize", help="Optimize operations and lower to a target gate basis"
    )
    optimization.add_argument("input", type=Path)
    optimization.add_argument(
        "--from", dest="source", choices=("json", "openqasm2", "openqasm3"), required=True
    )
    optimization.add_argument(
        "--to", dest="target", choices=("json", "openqasm2", "openqasm3"), default="json"
    )
    optimization.add_argument("--basis", help="Comma-separated target gates, e.g. p,ry,cx")
    optimization.add_argument("-o", "--output", type=Path)
    optimization.add_argument("--force", action="store_true")
    optimization.add_argument("--diagnostics", action="store_true")
    optimization.add_argument("--max-operations", type=int, default=100_000)
    optimization.add_argument("--max-depth", type=int, default=64)
    optimization.add_argument("--max-passes", type=int, default=4)

    args = parser.parse_args(argv)
    try:
        if args.command == "quantumai":
            from .quantumai import QuantumChannelLearner

            options = dict(backend=args.backend, max_memory_mb=args.memory_mb, seed=args.seed)
            if args.action == "train":
                path = args.weights
                if path.suffix != ".npz":
                    path = Path(str(path) + ".npz")
                if path.resolve() == args.data.resolve() or (
                    path.exists() and path.samefile(args.data)
                ):
                    raise ValueError("The checkpoint must differ from the input file.")
                if path.exists() and not args.force:
                    raise ValueError("Checkpoint exists. Use --force to replace it.")
                if args.resume is None:
                    if args.task is None or args.memory_dim is None:
                        raise ValueError(
                            "Supply --task and --memory-dim for a new channel or use --resume."
                        )
                    learner = QuantumChannelLearner(args.memory_dim, task=args.task, **options)
                else:
                    learner = QuantumChannelLearner.load_quantum_weights(args.resume, **options)
                    if args.task is not None and args.task != learner.task:
                        raise ValueError("--task differs from the saved channel.")
                    if args.memory_dim is not None and args.memory_dim != learner.memory_dim:
                        raise ValueError("--memory-dim differs from the saved channel.")
                report = learner.fit_records(
                    args.data,
                    features=args.input if args.input is not None else args.features,
                    target=args.target,
                    iterations=args.iterations,
                    batch_size=args.batch_size,
                )
                saved = learner.save_quantum_weights(path)
                print(
                    json.dumps(
                        dict(
                            checkpoint=str(saved),
                            backend=report.backend,
                            samples=report.samples,
                            iterations=report.iterations,
                            initial_loss=report.loss_history[0],
                            loss=report.loss_history[-1],
                        )
                    )
                )
            else:
                learner = QuantumChannelLearner.load_quantum_weights(args.weights, **options)
                value = args.vector if args.text is None else args.text
                if args.output_steps is not None:
                    print(learner.generate(value, output_steps=args.output_steps, seed=args.seed))
                else:
                    print(learner.predict(value, seed=args.seed))
            return 0
        if args.command == "doctor":
            if (
                args.report
                or args.check_imports
                or args.sizes
                or args.extra
                or (args.output and not args.table)
            ):
                report = environment_report(
                    check_imports=args.check_imports, include_sizes=args.sizes, extras=args.extra
                )
                text = json.dumps(report, indent=2) + "\n"
                if args.output:
                    _write_output(args.output, text, args.force)
                else:
                    print(text, end="")
                return 0 if report["status"] == "ok" else 2
            packages = {}
            for package in (
                "openqml",
                "numpy",
                "scipy",
                "torch",
                "jax",
                "qiskit",
                "qiskit-aer",
                "pennylane",
                "cirq-core",
                "flax",
                "optax",
                "openqasm3",
                "sympy",
                "packaging",
                "psutil",
                "cotengra",
                "stim",
                "openfermion",
            ):
                try:
                    version(package)
                    packages[package] = "installed"
                except PackageNotFoundError:
                    packages[package] = "missing"
            hw = hardware_summary()
            packages["recommended_backend"] = hw["recommended_backend"]
            packages["hardware"] = {
                "cpu_count": hw["cpu_count"],
                "c_simd_kernel": hw["c_simd_kernel"],
                "gpu_detected": hw["gpu_detected"],
                "resolved_default_engine": hw["resolved_default_engine"],
            }
            packages["registered_backends"] = list(list_backends())
            if args.table:
                text = _format_doctor_table(packages, hw)
                if args.output:
                    _write_output(args.output, text, args.force)
                else:
                    print(text, end="")
            else:
                print(json.dumps(packages, indent=2))
            return 0
        if args.command == "info":
            hw = hardware_summary()
            payload = {
                "version": __version__,
                "python": platform.python_version(),
                "platform": f"{platform.system()} {platform.machine()}",
                "hardware": hw,
                "registered_backends": list(list_backends()),
            }
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(_format_info_table(payload), end="")
            return 0
        if args.command == "quickstart":
            from . import Circuit, execute

            hw = hardware_summary()
            demo = Circuit(2).h(0).cx(0, 1)
            result = execute(demo, backend="auto")
            payload = {
                "status": "ok",
                "version": __version__,
                "backend_used": result.backend,
                "recommended_backend": hw["recommended_backend"],
                "resolved_default_engine": hw["resolved_default_engine"],
                "c_simd_kernel": hw["c_simd_kernel"],
                "smoke_probabilities": [float(p) for p in result.probabilities],
            }
            if args.as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(
                    f"OpenQML {__version__} is ready "
                    f"(auto-backend -> {hw['resolved_default_engine']}, "
                    f"executed on '{result.backend}').\n"
                    "\nStarter snippet:\n"
                    "  import openqml as oq\n"
                    "  model = oq.Circuit(2).ry(0.5, 0).cx(0, 1)\n"
                    "  out = oq.execute(model, backend='auto')\n"
                    "  print(out.probabilities)\n"
                )
            return 0
        if args.command == "benchmark":
            from .benchmarks import run_simulator_benchmark

            qubits = _parse_csv_ints(args.qubits, "--qubits")
            engines = None
            if args.engines is not None:
                parsed = tuple(e.strip() for e in args.engines.split(",") if e.strip())
                if not parsed:
                    raise ValueError("--engines must contain at least one engine name.")
                engines = parsed
            suite = run_simulator_benchmark(
                qubit_counts=qubits,
                depth=args.depth,
                engines=engines,
                n_warmup=args.warmup,
                n_trajectories=args.trajectories,
                mps_max_bond_dim=args.bond_dim,
                pauli_truncation=args.truncation,
                max_memory_mb=args.memory_mb,
                seed=args.seed,
                n_repeats=args.repeats,
                include_noisy=not args.no_noisy,
            )
            text = (suite.to_json() if args.as_json else suite.to_markdown()) + "\n"
            if args.output:
                _write_output(args.output, text, args.force)
            else:
                print(text, end="")
            return 0 if suite.summary()["error"] == 0 else 2
        if args.command == "inspect-python":
            source_text = _read_input_text(
                args.input, max_bytes=args.max_source_bytes, label="Python source"
            )
            report = inspect_python(
                source_text,
                filename=str(args.input),
                max_source_bytes=args.max_source_bytes,
                max_tokens=args.max_tokens,
                max_nodes=args.max_nodes,
            )
            print(report.to_json())
            return 0 if report.static_scan_complete else 2
        text = _read_input_text(args.input, max_bytes=8_000_000, label="Input file")
        if args.command == "resources":
            circuit = plan_conversion(
                text,
                source=args.source,
                target="ir",
                max_operations=args.max_operations,
                max_depth=args.max_depth,
            ).circuit
            report = estimate_resources(
                circuit,
                batch_size=args.batch_size,
                max_qubits=args.max_qubits,
                max_memory_mb=args.max_memory_mb,
                max_operations=args.max_operations,
                max_depth=args.max_depth,
            )
            print(report.to_json())
            return 0
        if args.command == "convert" and args.check:
            if args.output or args.force:
                raise ValueError("--check cannot be combined with --output or --force.")
            plan = plan_conversion(
                text,
                source=args.source,
                target=args.target,
                max_operations=args.max_operations,
                max_depth=args.max_depth,
                max_output_statements=args.max_output_statements,
                max_output_bytes=args.max_output_bytes,
            )
            print(plan.to_json())
            if args.diagnostics:
                print(json.dumps([asdict(d) for d in plan.diagnostics]), file=sys.stderr)
            return 0 if plan.compatible else 2
        if args.command == "inspect":
            circuit = convert(text, source=args.source, target="ir").circuit
            print(json.dumps(asdict(circuit_stats(circuit)), indent=2))
            return 0
        if args.command == "optimize":
            circuit = convert(
                text,
                source=args.source,
                target="ir",
                max_operations=args.max_operations,
                max_depth=args.max_depth,
            ).circuit
            profile = optimize(
                circuit,
                max_operations=args.max_operations,
                max_depth=args.max_depth,
                max_passes=args.max_passes,
            )
            circuit = profile.circuit
            if args.basis is not None:
                basis = tuple(name.strip() for name in args.basis.split(",") if name.strip())
                if not basis:
                    raise ValueError("--basis must specify at least one gate name (e.g. p,ry,cx).")
                circuit = decompose(
                    circuit,
                    basis=basis,
                    max_operations=args.max_operations,
                    max_depth=args.max_depth,
                )
            result = convert(
                circuit,
                source="ir",
                target=args.target,
                max_operations=args.max_operations,
                max_depth=args.max_depth,
            )
            result = replace(
                result,
                optimization=profile,
                diagnostics=profile.diagnostics + result.diagnostics,
            )
        else:
            result = convert(
                text,
                source=args.source,
                target=args.target,
                max_operations=args.max_operations,
                max_depth=args.max_depth,
                max_output_statements=args.max_output_statements,
                max_output_bytes=args.max_output_bytes,
            )
        if args.diagnostics:
            print(
                json.dumps([asdict(diagnostic) for diagnostic in result.diagnostics]),
                file=sys.stderr,
            )
        if args.output:
            _write_output(args.output, result.value, args.force)
        else:
            print(result.value, end="" if result.value.endswith("\n") else "\n")
        return 0
    except KeyboardInterrupt:
        print("openqml: interrupted.", file=sys.stderr)
        return 130
    except (OpenQMLError, OSError, ValueError) as exc:
        print(f"openqml: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

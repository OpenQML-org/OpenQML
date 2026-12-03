import json

import pytest

from openqml.cli import main


def test_doctor_and_cli_conversion(tmp_path, capsys):
    if main(["doctor"]) != 0:
        pytest.fail("Unexpected result.")
    if json.loads(capsys.readouterr().out)["openqml"] != "installed":
        pytest.fail("Unexpected result.")
    source, output = tmp_path / "bell.qasm", tmp_path / "bell.json"
    source.write_text("OPENQASM 3.0; qubit[2] q; h q[0]; cx q[0],q[1];")
    argv = ["convert", str(source), "--from", "openqasm3", "--to", "json", "-o", str(output)]
    if main(argv) != 0:
        pytest.fail("Unexpected result.")
    if json.loads(output.read_text())["num_qubits"] != 2:
        pytest.fail("Unexpected result.")
    if main(argv) != 2:
        pytest.fail("Unexpected result.")
    if main(argv + ["--force"]) != 0:
        pytest.fail("Unexpected result.")


def test_cli_inspection_optimization_and_diagnostics(tmp_path, capsys):
    from openqml import Circuit

    source, destination = tmp_path / "circuit.json", tmp_path / "optimized.json"
    source.write_text(Circuit(2).h(0).x(1).x(1).crx(0.43, 0, 1).to_json())
    if main(["inspect", str(source), "--from", "json"]) != 0:
        pytest.fail("Unexpected result.")
    inspected = json.loads(capsys.readouterr().out)
    if not (inspected["gates"] == 4 and inspected["num_qubits"] == 2):
        pytest.fail("Unexpected result.")
    if not (
        main(
            [
                "optimize",
                str(source),
                "--from",
                "json",
                "--basis",
                "p,ry,cz",
                "-o",
                str(destination),
            ]
        )
        == 0
    ):
        pytest.fail("Unexpected result.")
    optimized = Circuit.from_json(destination.read_text())
    if not ({op.name for op in optimized.operations} <= {"p", "ry", "cz"}):
        pytest.fail("Unexpected result.")
    if main(["convert", str(source), "--from", "json", "--to", "openqasm3", "--diagnostics"]) != 0:
        pytest.fail("Unexpected result.")
    captured = capsys.readouterr()
    if not (captured.out.startswith("OPENQASM 3.0;")):
        pytest.fail("Unexpected result.")
    if json.loads(captured.err)[0]["code"] != "EXACT_GATE_DECOMPOSITION":
        pytest.fail("Unexpected result.")


def test_doctor_reports_availability_without_release_labels(monkeypatch, capsys):
    from importlib.metadata import PackageNotFoundError

    import openqml.cli as cli

    def metadata(package):
        if package == "flax":
            raise PackageNotFoundError(package)
        return "release-marker"

    monkeypatch.setattr(cli, "version", metadata)
    if main(["doctor"]) != 0:
        pytest.fail("Unexpected result.")
    output = capsys.readouterr().out
    data = json.loads(output)
    if not (data["openqml"] == data["torch"] == "installed"):
        pytest.fail("Unexpected result.")
    if not (data["flax"] == "missing" and "release-marker" not in output):
        pytest.fail("Unexpected result.")

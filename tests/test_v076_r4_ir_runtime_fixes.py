"""Regression tests for OpenQML v0.76.2 Round-4 IR, runtime, and CLI fixes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from openqml import Circuit, Hamiltonian, PauliString, cli
from openqml.ir.parameters import Parameter
from openqml.ir.self_healing_ansatz import SelfHealingAnsatzCompiler
from openqml.runtime.environment import _compiler_report


def test_doctor_table_with_output_writes_table_and_respects_force(tmp_path, capsys):
    out_file = tmp_path / "doctor_table.txt"
    rc = cli.main(["doctor", "--table", "--output", str(out_file)])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    text = out_file.read_text(encoding="utf-8")
    assert text.startswith("OpenQML Doctor")
    assert not text.lstrip().startswith("{")

    # Without --force, writing to an existing file should fail with exit code 2.
    rc_existing = cli.main(["doctor", "--table", "--output", str(out_file)])
    assert rc_existing == 2

    # With --force, overwriting succeeds and still writes the table.
    rc_force = cli.main(["doctor", "--table", "--output", str(out_file), "--force"])
    assert rc_force == 0
    assert out_file.read_text(encoding="utf-8").startswith("OpenQML Doctor")


def test_doctor_plain_output_and_report_flags_preserve_json_behavior(tmp_path):
    plain_out = tmp_path / "doctor_plain.json"
    rc_plain = cli.main(["doctor", "--output", str(plain_out)])
    assert rc_plain in (0, 2)
    plain_payload = json.loads(plain_out.read_text(encoding="utf-8"))
    assert plain_payload.get("schema") == "openqml.environment_report"
    assert "status" in plain_payload

    report_out = tmp_path / "doctor_report_table.json"
    rc_report = cli.main(["doctor", "--report", "--table", "--output", str(report_out)])
    assert rc_report in (0, 2)
    report_payload = json.loads(report_out.read_text(encoding="utf-8"))
    assert report_payload.get("schema") == "openqml.environment_report"
    assert "status" in report_payload


def test_compiler_report_handles_cxx_with_flags_and_malformed_quotes(monkeypatch):
    cc = shutil.which("g++") or shutil.which("c++") or shutil.which("cc")
    if cc is None:
        pytest.skip("No C/C++ compiler found on PATH")
    cc_name = Path(cc).name

    # Compiler name with flags.
    monkeypatch.setenv("CXX", f"{cc_name} -O2 -Wall")
    rep = _compiler_report()
    assert rep["command"] == f"{cc_name} -O2 -Wall"
    assert rep["path"] == cc
    assert rep["status"] == "located"

    # Quoted compiler path with flags.
    monkeypatch.setenv("CXX", f'"{cc}" -O3')
    rep_quoted = _compiler_report()
    assert rep_quoted["command"] == f'"{cc}" -O3'
    assert rep_quoted["path"] == cc
    assert rep_quoted["status"] == "located"

    # Nonexistent compiler with flags.
    monkeypatch.setenv("CXX", "nonexistent_compiler_xyz_999 -O2")
    rep_missing = _compiler_report()
    assert rep_missing["command"] == "nonexistent_compiler_xyz_999 -O2"
    assert rep_missing["path"] is None
    assert rep_missing["status"] == "not_found"

    # Unterminated quote falls back cleanly without raising ValueError.
    monkeypatch.setenv("CXX", f'{cc_name} "unterminated')
    rep_malformed = _compiler_report()
    assert rep_malformed["command"] == f'{cc_name} "unterminated'
    assert rep_malformed["path"] is None
    assert rep_malformed["status"] == "not_found"


@pytest.mark.parametrize("seed", [42, 0, 3])
def test_self_healing_ansatz_ghz_extremum_preserves_semantics(seed):
    t0, t1, t2 = Parameter("t0"), Parameter("t1"), Parameter("t2")
    c_ghz = Circuit(3).h(0).cx(0, 1).cx(1, 2).ry(t0, 0).ry(t1, 1).ry(t2, 2)
    h_ghz = Hamiltonian((PauliString("XXX", 1.0), PauliString("ZZI", 1.0), PauliString("IZZ", 1.0)))
    compiler = SelfHealingAnsatzCompiler()
    report = compiler.heal(
        c_ghz,
        h_ghz,
        {"t0": 0.0, "t1": 0.0, "t2": 0.0},
        strategy="identity_block",
        seed=seed,
    )
    assert report.semantics_preserved is True
    assert report.expectation_error < 1e-8

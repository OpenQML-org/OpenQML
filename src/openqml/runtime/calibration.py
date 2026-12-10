"""Layout-aware logarithmic success estimates for scheduling compiled circuits.

This is a ranking heuristic based on independent operation errors and idle-time
coherence. It is not a diamond-norm certificate; correlated noise, leakage and
model double-counting require device-specific measured corrections.
"""

import math
from dataclasses import dataclass
from types import MappingProxyType

from ..errors import ValidationError, _as_tuple
from ..ir.core import Circuit, integer
from ..ir.observables import PauliString, SparsePauliString, _pauli_sites, _pauli_terms
from ..ir.parameters import real
from .costs import ExecutionProfile


@dataclass(frozen=True)
class GateCalibration:
    error: float
    seconds: float

    def __post_init__(self):
        if not 0 <= real(self.error) <= 1 or real(self.seconds) < 0:
            raise ValidationError("Gate errors must lie in [0,1] and durations be nonnegative.")


@dataclass(frozen=True)
class NoiseEstimate:
    success_score: float
    shot_seconds: float
    normalized_bias_estimate: float
    model: str = "independent_log_success_with_coherence; not_a_noise_certificate"

    def profile(self, *, queue_seconds, cost_per_second, **kwargs):
        """Include explicit queue/pricing and all measurement/mitigation overheads."""
        kwargs.setdefault("source", self.model)
        return ExecutionProfile(
            circuit_seconds=0,
            shot_seconds=self.shot_seconds,
            noise_bias=self.normalized_bias_estimate,
            queue_seconds=queue_seconds,
            cost_per_second=cost_per_second,
            **kwargs,
        )


@dataclass(frozen=True)
class CalibrationModel:
    """Physical gate/layout calibration with optional T1/T2 coherence times.

    gates maps (gate_name, physical_wires) to GateCalibration. readout maps wire
    to GateCalibration; coherence maps wire to (T1_seconds, T2_seconds). Pass a
    compiled/routed IR circuit, not an unrouted logical circuit. Missing used
    calibrations fail rather than being assumed noiseless.
    """

    gates: object
    readout: object
    coherence: object = None

    def __post_init__(self):
        try:
            gates, readout, coherence = (
                dict(self.gates),
                dict(self.readout),
                {} if self.coherence is None else dict(self.coherence),
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError("Calibration data must be mappings.") from exc
        for key, value in gates.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not isinstance(key[0], str)
                or not isinstance(key[1], tuple)
                or not key[1]
                or not isinstance(value, GateCalibration)
            ):
                raise ValidationError("gates requires (name, wire_tuple): GateCalibration entries.")
            for wire in key[1]:
                integer(wire, "physical wire", 0)
            if len(set(key[1])) != len(key[1]):
                raise ValidationError("Gate calibration wires must be distinct.")
        for wire, value in readout.items():
            integer(wire, "readout wire", 0)
            if not isinstance(value, GateCalibration):
                raise ValidationError("readout requires GateCalibration values.")
        for wire, times in coherence.items():
            integer(wire, "coherence wire", 0)
            times = tuple(real(t) for t in _as_tuple(times, "coherence times"))
            if len(times) != 2 or any(t <= 0 for t in times):
                raise ValidationError("Coherence requires positive (T1,T2) seconds.")
            if times[1] / 2 > times[0]:
                raise ValidationError("Transverse coherence T2 cannot exceed twice T1.")
            coherence[wire] = times
        for name, value in (("gates", gates), ("readout", readout), ("coherence", coherence)):
            object.__setattr__(self, name, MappingProxyType(value))

    def estimate(self, circuit, observables):
        if not isinstance(circuit, Circuit) or circuit.has_effects:
            raise ValidationError(
                "Noise estimation requires a statically scheduled unitary IR circuit."
            )
        observables = _as_tuple(observables, "observables")
        measured = set()
        for observable in observables:
            for term in _pauli_terms(observable):
                if isinstance(term, PauliString):
                    width = len(term.paulis)
                elif isinstance(term, SparsePauliString):
                    width = term.num_qubits
                else:
                    raise ValidationError("Calibration requires Pauli observables.")
                if width != circuit.num_qubits:
                    raise ValidationError("Observable and physical circuit widths differ.")
                if term.coefficient:
                    measured.update(i for i, _ in _pauli_sites(term))
        from ..sim.readout import _causal_cone

        relevant = (
            frozenset(_causal_cone(circuit, measured)[0])
            if observables
            else range(len(circuit.operations))
        )
        finish, exposure, log_success = {}, {}, 0.0

        def add_error(error):
            nonlocal log_success
            log_success += math.log1p(-error) if error < 1 else -math.inf

        for index, op in enumerate(circuit.operations):
            if op.name == "barrier" or (op.name == "id" and (op.name, op.qubits) not in self.gates):
                if op.name == "barrier" and op.qubits:
                    end = max((finish.get(q, 0) for q in op.qubits), default=0)
                    finish.update(dict.fromkeys(op.qubits, end))
                    if not observables:
                        exposure.update(dict.fromkeys(op.qubits, end))
                continue
            try:
                calibration = self.gates[(op.name, op.qubits)]
            except KeyError as exc:
                raise ValidationError(
                    f"Missing physical gate calibration for {(op.name, op.qubits)}."
                ) from exc
            start = max((finish.get(q, 0) for q in op.qubits), default=0)
            stop = start + calibration.seconds
            finish.update(dict.fromkeys(op.qubits, stop))
            if index in relevant:
                exposure.update(dict.fromkeys(op.qubits, stop))
                add_error(calibration.error)
        readout_start = max((finish.get(wire, 0) for wire in measured), default=0)
        for wire in measured:
            if wire not in self.readout:
                raise ValidationError(f"Missing readout calibration for physical wire {wire}.")
            calibration = self.readout[wire]
            add_error(calibration.error)
            finish[wire] = exposure[wire] = readout_start + calibration.seconds
        if any(not math.isfinite(duration) for duration in finish.values()):
            raise ValidationError("Calibrated circuit duration exceeds finite precision.")
        for wire, duration in exposure.items():
            if duration and wire in self.coherence:
                t1, t2 = self.coherence[wire]
                log_success -= (duration / t1) / 6 + (duration / t2) / 3
        success = math.exp(log_success)
        return NoiseEstimate(success, max(finish.values(), default=0), 2 * (1 - success))

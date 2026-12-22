"""Interop operations over the shared OpenQML representation and compute service."""

import functools as _functools
import sys as _sys
from types import ModuleType as _ModuleType

from .._lazy import resolve as _resolve

_EXPORTS = {
    "verify_approximate": (".pauli_verify", "verify_approximate"),
    "PauliVerificationReport": (".pauli_verify", "PauliVerificationReport"),
    "PortableProgram": (".portable", "PortableProgram"),
    "convert": (".conversion", "convert"),
    "diagnose": (".conversion", "diagnose"),
    "plan_conversion": (".conversion", "plan_conversion"),
    "compile_program": (".program_compilation", "compile_program"),
    "compile_verified": (".semantics", "compile_verified"),
    "prove_equivalence": (".semantics", "prove_equivalence"),
    "inspect_python": (".inspection", "inspect_python"),
    "register_adapter": (".frontends", "register_adapter"),
    "list_formats": (".frontends", "list_formats"),
    "QiskitEstimatorBackend": (".providers", "QiskitEstimatorBackend"),
    "QiskitSamplerBackend": (".providers", "QiskitSamplerBackend"),
    "BackendTarget": (".transpile", "BackendTarget"),
    "KAKDecomposition": (".transpile", "KAKDecomposition"),
    "TranspileResult": (".transpile", "TranspileResult"),
    "kak_decompose": (".transpile", "kak_decompose"),
    "transpile": (".transpile", "transpile"),
    "export_qir": (".qir", "export_qir"),
    "SemanticDiffReport": (".semantic_diff", "SemanticDiffReport"),
    "semantic_diff": (".semantic_diff", "semantic_diff"),
    "ScheduleReport": (".scheduling", "ScheduleReport"),
    "schedule_circuit": (".scheduling", "schedule_circuit"),
    "dynamical_decoupling": (".scheduling", "dynamical_decoupling"),
    "CrossFrameworkPipeline": (".qasm31", "CrossFrameworkPipeline"),
    "GateModifier": (".qasm31", "GateModifier"),
    "GateModifierLowerer": (".qasm31", "GateModifierLowerer"),
    "PipelineConfig": (".qasm31", "PipelineConfig"),
    "PipelineResult": (".qasm31", "PipelineResult"),
    "unitary_power": (".qasm31", "unitary_power"),
    "zyz_decompose": (".qasm31", "zyz_decompose"),
    "LightConeReport": (".tensor_equiv", "LightConeReport"),
    "EquivalenceReport": (".tensor_equiv", "EquivalenceReport"),
    "lightcone_reduce": (".tensor_equiv", "lightcone_reduce"),
    "CircuitEquivalenceChecker": (".tensor_equiv", "CircuitEquivalenceChecker"),
    "SubcircuitSpec": (".circuit_cutting", "SubcircuitSpec"),
    "CutPlan": (".circuit_cutting", "CutPlan"),
    "CircuitCutResult": (".circuit_cutting", "CircuitCutResult"),
    "CircuitCutter": (".circuit_cutting", "CircuitCutter"),
    "HardwareTopology": (".pulse_lowering", "HardwareTopology"),
    "PulseInstruction": (".pulse_lowering", "PulseInstruction"),
    "PulseSchedule": (".pulse_lowering", "PulseSchedule"),
    "PulseCompilationReport": (".pulse_lowering", "PulseCompilationReport"),
    "PulseLoweringCompiler": (".pulse_lowering", "PulseLoweringCompiler"),
    "DialectKind": (".universal_ir", "DialectKind"),
    "SUPPORTED_DIALECTS": (".universal_ir", "SUPPORTED_DIALECTS"),
    "ConversionDiagnostics": (".universal_ir", "ConversionDiagnostics"),
    "UniversalConversionResult": (".universal_ir", "UniversalConversionResult"),
    "UniversalConverter": (".universal_ir", "UniversalConverter"),
    "universal_convert": (".universal_ir", "universal_convert"),
    "to_json_ir": (".universal_ir", "to_json_ir"),
    "from_json_ir": (".universal_ir", "from_json_ir"),
    "circuit_to_unitary": (".gate_synthesis", "circuit_to_unitary"),
    "process_fidelity": (".gate_synthesis", "process_fidelity"),
    "SynthesisReport": (".gate_synthesis", "SynthesisReport"),
    "qsd_decompose": (".gate_synthesis", "qsd_decompose"),
    "decompose_mcx": (".gate_synthesis", "decompose_mcx"),
    "decompose_mcu": (".gate_synthesis", "decompose_mcu"),
    "synthesize_pauli_exponential": (".gate_synthesis", "synthesize_pauli_exponential"),
    "GateMappingSpec": (".gate_synthesis", "GateMappingSpec"),
    "GateTranslation": (".gate_synthesis", "GateTranslation"),
    "GateEquivalenceRegistry": (".gate_synthesis", "GateEquivalenceRegistry"),
    "ParameterNode": (".hybrid_bridge", "ParameterNode"),
    "ParameterGraph": (".hybrid_bridge", "ParameterGraph"),
    "BridgeAuditReport": (".hybrid_bridge", "BridgeAuditReport"),
    "extract_parameter_graph": (".hybrid_bridge", "extract_parameter_graph"),
    "UniversalHybridBridge": (".hybrid_bridge", "UniversalHybridBridge"),
    "audit_conversion": (".hybrid_bridge", "audit_conversion"),
    "DynamicOp": (".dynamic_lowering", "DynamicOp"),
    "IfElseBlock": (".dynamic_lowering", "IfElseBlock"),
    "ForLoopBlock": (".dynamic_lowering", "ForLoopBlock"),
    "DynamicProgramIR": (".dynamic_lowering", "DynamicProgramIR"),
    "DynamicLoweringReport": (".dynamic_lowering", "DynamicLoweringReport"),
    "DynamicControlFlowLowerer": (".dynamic_lowering", "DynamicControlFlowLowerer"),
    "CliffordTReport": (".clifford_t", "CliffordTReport"),
    "SolovayKitaevSynthesizer": (".clifford_t", "SolovayKitaevSynthesizer"),
    "CliffordTCompiler": (".clifford_t", "CliffordTCompiler"),
    "EndiannessOrder": (".unified_executor", "EndiannessOrder"),
    "ExecutionMode": (".unified_executor", "ExecutionMode"),
    "NormalizedExecutionResult": (".unified_executor", "NormalizedExecutionResult"),
    "CrossValidationReport": (".unified_executor", "CrossValidationReport"),
    "EndiannessNormalizer": (".unified_executor", "EndiannessNormalizer"),
    "UnifiedExecutionSession": (".unified_executor", "UnifiedExecutionSession"),
}
_MODULES = {}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    return _resolve(name, __name__, _EXPORTS, _MODULES, globals())


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())


class _CallableSubmoduleExport:
    def __init__(self, module, func):
        self._module = module
        self._func = func
        _functools.update_wrapper(self, func)

    def __call__(self, *args, **kwargs):
        return self._func(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._module, name)

    def __dir__(self):
        return sorted(set(dir(self._func)) | set(dir(self._module)))


class _InteropModule(_ModuleType):
    def __setattr__(self, name, value):
        if isinstance(value, _ModuleType) and name in _EXPORTS and _EXPORTS[name][1] is not None:
            value = _CallableSubmoduleExport(value, getattr(value, _EXPORTS[name][1]))
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _InteropModule

"""Sim operations over the shared OpenQML representation and compute service."""

from typing import TYPE_CHECKING

from .._lazy import resolve as _resolve

if TYPE_CHECKING:
    from ._mps import MPSBackend as MPSBackend
    from ._mps import MPSReadout as MPSReadout

_EXPORTS = {
    "MPSBackend": ("._mps", "MPSBackend"),
    "certified_readout": (".readout", "certified_readout"),
    "MPSReadout": ("._mps", "MPSReadout"),
    "statevector": (".dense", "statevector"),
    "expectation": (".dense", "expectation"),
    "expectations": (".dense", "expectations"),
    "execute": (".dense", "execute"),
    "sample": (".dense", "sample"),
    "density_matrix": (".density", "density_matrix"),
    "execute_batch": (".batch", "execute_batch"),
    "expectations_batch": (".batch", "expectations_batch"),
    "compile_circuit": (".compiled", "compile_circuit"),
    "plan_execution": (".adaptive", "plan_execution"),
    "ReadoutMitigation": (".mitigation", "ReadoutMitigation"),
    "zero_noise_extrapolate": (".mitigation", "zero_noise_extrapolate"),
    "MitigationExecutor": (".error_mitigation", "MitigationExecutor"),
    "MitigationResult": (".error_mitigation", "MitigationResult"),
    "NoisyDensityExecutor": (".error_mitigation", "NoisyDensityExecutor"),
    "SparsePauliLindbladModel": (".error_mitigation", "SparsePauliLindbladModel"),
    "fold_circuit_unitary": (".error_mitigation", "fold_circuit_unitary"),
    "mitigate_zne": (".error_mitigation", "mitigate_zne"),
    "mitigate_pec": (".error_mitigation", "mitigate_pec"),
    "mitigate_cdr": (".error_mitigation", "mitigate_cdr"),
    "DerandomizedShadowEstimate": (".shadow_plan", "DerandomizedShadowEstimate"),
    "ShadowEstimatorPlan": (".shadow_plan", "ShadowEstimatorPlan"),
    "PauliPropagationPlan": (".pauli_prop", "PauliPropagationPlan"),
    "PauliPropagationResult": (".pauli_prop", "PauliPropagationResult"),
    "FusedGateBlock": ("._fusion", "FusedGateBlock"),
    "fuse_circuit_gates": ("._fusion", "fuse_circuit_gates"),
    "ExtendedStabilizerPlan": ("._extended_stabilizer", "ExtendedStabilizerPlan"),
    "StabilizerBranch": ("._extended_stabilizer", "StabilizerBranch"),
    "CutEntanglement": ("._mps", "CutEntanglement"),
    "MPSEntanglementReport": ("._mps", "MPSEntanglementReport"),
    "mps_adjoint_vjp": ("._mps", "mps_adjoint_vjp"),
    "mps_entanglement_report": ("._mps", "mps_entanglement_report"),
    "mps_fubini_study_metric": ("._mps", "mps_fubini_study_metric"),
    "CircuitProfile": (".router", "CircuitProfile"),
    "EngineKind": (".router", "EngineKind"),
    "MemoryBudgetExceededError": (".router", "MemoryBudgetExceededError"),
    "ResourceEstimate": (".router", "ResourceEstimate"),
    "RouterConfig": (".router", "RouterConfig"),
    "SimulationReport": (".router", "SimulationReport"),
    "UnifiedSimRouter": (".router", "UnifiedSimRouter"),
    "auto_simulate": (".router", "auto_simulate"),
    "inspect_circuit": (".router", "inspect_circuit"),
    "ChannelKind": (".trajectories", "ChannelKind"),
    "ChannelSpec": (".trajectories", "ChannelSpec"),
    "NoiseModel": (".trajectories", "NoiseModel"),
    "QuantumTrajectoryPlan": (".trajectories", "QuantumTrajectoryPlan"),
    "TrajectoryConfig": (".trajectories", "TrajectoryConfig"),
    "TrajectoryResult": (".trajectories", "TrajectoryResult"),
    "SubspaceSimConfig": (".subspace_sim", "SubspaceSimConfig"),
    "SubspaceSimReport": (".subspace_sim", "SubspaceSimReport"),
    "SymmetrySubspaceSimulator": (".subspace_sim", "SymmetrySubspaceSimulator"),
    "CheckpointStatevectorSimulator": (".subspace_sim", "CheckpointStatevectorSimulator"),
    "ContractionPlan": (".tensor_net", "ContractionPlan"),
    "TensorNetworkReport": (".tensor_net", "TensorNetworkReport"),
    "TensorNetworkSimulator": (".tensor_net", "TensorNetworkSimulator"),
    "DistributedStateConfig": (".distributed_state", "DistributedStateConfig"),
    "DistributedSimReport": (".distributed_state", "DistributedSimReport"),
    "DistributedStateSimulator": (".distributed_state", "DistributedStateSimulator"),
    "DeviceStateVector": ("._device_ops", "DeviceStateVector"),
    "checkpointed_device_evolve": ("._device_ops", "checkpointed_device_evolve"),
    "NodeTopologyConfig": (".multi_node", "NodeTopologyConfig"),
    "AllToAllExchangeStats": (".multi_node", "AllToAllExchangeStats"),
    "MultiNodeSimReport": (".multi_node", "MultiNodeSimReport"),
    "MultiNodeStateSimulator": (".multi_node", "MultiNodeStateSimulator"),
    "ContractionCostReport": (".tensor_ops", "ContractionCostReport"),
    "TensorContractionOptimizer": (".tensor_ops", "TensorContractionOptimizer"),
    "ncon_contract": (".tensor_ops", "ncon_contract"),
    "mode_n_product": (".tensor_ops", "mode_n_product"),
    "svd_truncate_tensor": (".tensor_ops", "svd_truncate_tensor"),
    "tucker_decompose": (".tensor_ops", "tucker_decompose"),
    "HPCBatchConfig": (".hpc_batch", "HPCBatchConfig"),
    "HPCBenchmarkReport": (".hpc_batch", "HPCBenchmarkReport"),
    "HPCBatchSimulator": (".hpc_batch", "HPCBatchSimulator"),
    "HPCProfileReport": (".hpc_batch", "HPCProfileReport"),
    "batched_tensordot": (".tensor_ops", "batched_tensordot"),
    "cp_als_decompose": (".tensor_ops", "cp_als_decompose"),
    "tensor_norm_and_inner": (".tensor_ops", "tensor_norm_and_inner"),
    "TTReport": (".tensor_train", "TTReport"),
    "TensorTrainState": (".tensor_train", "TensorTrainState"),
    "TensorTrainOperator": (".tensor_train", "TensorTrainOperator"),
    "tt_from_dense": (".tensor_train", "tt_from_dense"),
    "tt_to_dense": (".tensor_train", "tt_to_dense"),
    "tt_inner": (".tensor_train", "tt_inner"),
    "tt_add": (".tensor_train", "tt_add"),
    "tt_compress": (".tensor_train", "tt_compress"),
    "tt_apply_mpo": (".tensor_train", "tt_apply_mpo"),
    "tt_expectation": (".tensor_train", "tt_expectation"),
    "mpo_mps_src_contract": (".tensor_train", "mpo_mps_src_contract"),
}
_MODULES = {}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    return _resolve(name, __name__, _EXPORTS, _MODULES, globals())


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())

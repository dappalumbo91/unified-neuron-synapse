"""Unified Neuron-Synapse Architecture (v1.0 specification)."""

__version__ = "0.7.2"

from .compartments import dendritic_active_current, nmda_mg_block, surrogate_spike
from .config import (
    CANONICAL_UNITS,
    ModulationConfig,
    NetworkConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)
from .modulation import NeuromodulatorState
from .network import DirectedEdge, MicrocircuitNetworkV1, build_vip_sst_pyr_circuit
from .neuron import NeuronStepOutput, UnifiedNeuronV1, solve_neuron_reference
from .plasticity import ThreeFactorSTDP
from .precision import (
    DEFAULT_PRECISION_MODE,
    MIXED_PRECISION_VERIFIED,
    PRECISION_MODES,
    PrecisionPolicy,
    PrecisionPolicyError,
    PrecisionResolution,
    enforce_policy,
    resolve_learning_dtype,
)
from .synapse import DelayedReleaseEvent, DynamicSynapseV1

__all__ = [
    "__version__",
    "CANONICAL_UNITS",
    "NeuronConfig",
    "SynapseConfig",
    "PlasticityConfig",
    "ModulationConfig",
    "NetworkConfig",
    "SolverConfig",
    "PrecisionPolicy",
    "PrecisionPolicyError",
    "PrecisionResolution",
    "PRECISION_MODES",
    "DEFAULT_PRECISION_MODE",
    "MIXED_PRECISION_VERIFIED",
    "resolve_learning_dtype",
    "enforce_policy",
    "UnifiedNeuronV1",
    "NeuronStepOutput",
    "solve_neuron_reference",
    "DynamicSynapseV1",
    "DelayedReleaseEvent",
    "ThreeFactorSTDP",
    "NeuromodulatorState",
    "DirectedEdge",
    "MicrocircuitNetworkV1",
    "build_vip_sst_pyr_circuit",
    "nmda_mg_block",
    "dendritic_active_current",
    "surrogate_spike",
]

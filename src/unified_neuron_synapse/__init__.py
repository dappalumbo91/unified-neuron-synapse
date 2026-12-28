"""Unified Neuron-Synapse Architecture (v1.0 specification)."""

__version__ = "0.2.0"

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
from .neuron import NeuronStepOutput, UnifiedNeuronV1, solve_neuron_reference

__all__ = [
    "__version__",
    "CANONICAL_UNITS",
    "NeuronConfig",
    "SynapseConfig",
    "PlasticityConfig",
    "ModulationConfig",
    "NetworkConfig",
    "SolverConfig",
    "UnifiedNeuronV1",
    "NeuronStepOutput",
    "solve_neuron_reference",
    "nmda_mg_block",
    "dendritic_active_current",
    "surrogate_spike",
]

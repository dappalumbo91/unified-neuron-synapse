"""Unified Neuron-Synapse Architecture (v1.0 specification)."""

__version__ = "0.1.0"

from .config import (
    CANONICAL_UNITS,
    ModulationConfig,
    NetworkConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)

__all__ = [
    "__version__",
    "CANONICAL_UNITS",
    "NeuronConfig",
    "SynapseConfig",
    "PlasticityConfig",
    "ModulationConfig",
    "NetworkConfig",
    "SolverConfig",
]

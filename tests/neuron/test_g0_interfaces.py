import pytest
from unified_neuron_synapse import (
    CANONICAL_UNITS, ModulationConfig, NetworkConfig, NeuronConfig,
    PlasticityConfig, SolverConfig, SynapseConfig,
)

def test_canonical_units():
    assert CANONICAL_UNITS == {"voltage": "mV", "time": "ms", "conductance": "nS", "capacitance": "pF", "current": "pA", "mg_concentration": "mM"}

def test_compartment_configurations():
    assert NeuronConfig(num_dendrites=0, point_neuron=True).compartment_names == ("soma",)
    assert NeuronConfig(num_dendrites=1).compartment_names == ("dend_0", "soma", "ais")
    assert NeuronConfig(num_dendrites=2).num_compartments == 4
    assert NeuronConfig(num_dendrites=4).num_compartments == 6
    with pytest.raises(ValueError):
        NeuronConfig(num_dendrites=3)

def test_synapse_nonnegative_weight():
    with pytest.raises(ValueError):
        SynapseConfig(w_init=-0.1)

def test_modulation_separate_channels():
    m = ModulationConfig(ach_nicotinic=0.5, mglur_group1=1.2)
    assert m.ach_nicotinic != m.mglur_group1
    with pytest.raises(ValueError):
        ModulationConfig(ach_nicotinic=-0.1)

def test_plasticity_and_solver_validation():
    assert PlasticityConfig(enabled=False).w_min == 0.0
    assert SolverConfig(dt_ms=0.1).dt_ms == 0.1
    assert NetworkConfig(num_neurons=3).num_neurons == 3

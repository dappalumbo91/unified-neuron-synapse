"""Stage D / Gate G3 integration tests: sparse routing, OP-4a modulation, OP-4b VIP->SST->Pyr disinhibition, STDP."""
import json
from pathlib import Path

import torch

from unified_neuron_synapse import (
    DirectedEdge,
    MicrocircuitNetworkV1,
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
    build_vip_sst_pyr_circuit,
)


def _run_disinhibition(vip_drive_pA: float, mod: ModulationConfig | None = None, steps: int = 2000):
    net = build_vip_sst_pyr_circuit(solver=SolverConfig(dt_ms=0.1), modulation=mod)
    counts = [0, 0, 0]
    i_ext = {
        0: torch.tensor([[0.0, vip_drive_pA, 0.0]], dtype=torch.float64),
        1: torch.tensor([[0.0, 500.0, 0.0]], dtype=torch.float64),
        2: torch.tensor([[700.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
    }
    for _ in range(steps):
        outs = net.step(i_ext_by_neuron=i_ext)
        for i, o in enumerate(outs):
            if bool(o.spikes[0]):
                counts[i] += 1
    return counts


def test_op4b_vip_sst_pyr_emergent_disinhibition():
    c_off = _run_disinhibition(vip_drive_pA=0.0)
    c_on = _run_disinhibition(vip_drive_pA=750.0)
    # VIP activates -> suppresses SST -> releases Pyr firing!
    assert c_off[0] == 0 and c_on[0] > 10
    assert c_on[1] < c_off[1], f"VIP failed to suppress SST: off={c_off}, on={c_on}"
    assert c_on[2] > c_off[2], f"Disinhibition failed to increase Pyr firing: off={c_off}, on={c_on}"


def test_op4a_separate_ach_and_mglur1_channels():
    # Baseline with SST active, VIP off
    c_base = _run_disinhibition(0.0, ModulationConfig(ach_nicotinic=0.0, mglur_group1=0.0))
    # ACh nicotinic facilitates SST->Pyr inhibitory gain without directly driving SST soma
    c_ach = _run_disinhibition(0.0, ModulationConfig(ach_nicotinic=1.5, mglur_group1=0.0, ach_sst_gain=1.0))
    # Group-I mGluR directly depolarizes SST soma (increasing SST spike count)
    c_mglur = _run_disinhibition(0.0, ModulationConfig(ach_nicotinic=0.0, mglur_group1=1.5, mglur_sst_bias_pA=120.0))
    assert c_ach[1] == c_base[1], "ACh gain should not alter SST soma drive directly"
    assert c_ach[2] <= c_base[2], "ACh facilitation should strengthen SST->Pyr inhibition"
    assert c_mglur[1] > c_base[1], "mGluR1 bias should increase SST firing"


def test_network_determinism_and_pluggable_stdp():
    c1 = _run_disinhibition(750.0, steps=1000)
    c2 = _run_disinhibition(750.0, steps=1000)
    assert c1 == c2

    # 2-neuron excitatory network with pluggable ThreeFactorSTDP
    net = MicrocircuitNetworkV1(
        neuron_configs=[NeuronConfig(num_dendrites=1), NeuronConfig(num_dendrites=2)],
        edges=[
            DirectedEdge(
                pre_id=0, post_id=1, target_compartment="dend_0",
                synapse_config=SynapseConfig(receptor="AMPA", g_bar_nS=15.0, delay_ms=1.0, w_init=1.0),
                plasticity_config=PlasticityConfig(enabled=True, a_plus=0.1, eta=0.5, w_min=0.0, w_max=3.0),
            )
        ],
        solver=SolverConfig(dt_ms=0.1),
    )
    i_ext = {
        0: torch.tensor([[0.0, 600.0, 0.0]], dtype=torch.float64),
        1: torch.tensor([[0.0, 0.0, 500.0, 0.0]], dtype=torch.float64),
    }
    w0 = float(net.synapses[0].w[0])
    for step in range(500):
        delta = 1.0 if step == 499 else 0.0
        net.step(i_ext_by_neuron=i_ext, modulator_delta=delta)
    w1 = float(net.synapses[0].w[0])
    assert w1 != w0, "ThreeFactorSTDP failed to update weight on reward modulator"
    assert 0.0 <= w1 <= 3.0


if __name__ == "__main__":
    c_off = _run_disinhibition(0.0)
    c_on = _run_disinhibition(750.0)
    c_ach = _run_disinhibition(0.0, ModulationConfig(ach_nicotinic=1.5, mglur_group1=0.0, ach_sst_gain=1.0))
    c_mglur = _run_disinhibition(0.0, ModulationConfig(ach_nicotinic=0.0, mglur_group1=1.5, mglur_sst_bias_pA=120.0))
    rep = {
        "stage": "Stage D / Gate G3 - Integrated Microcircuit",
        "version": "v0.5.0",
        "vip_sst_pyr_vip_off": {"VIP": c_off[0], "SST": c_off[1], "Pyr": c_off[2]},
        "vip_sst_pyr_vip_on": {"VIP": c_on[0], "SST": c_on[1], "Pyr": c_on[2]},
        "op4a_ach_only": {"VIP": c_ach[0], "SST": c_ach[1], "Pyr": c_ach[2]},
        "op4a_mglur1_only": {"VIP": c_mglur[0], "SST": c_mglur[1], "Pyr": c_mglur[2]},
        "disinhibition_verified": (c_on[1] < c_off[1]) and (c_on[2] > c_off[2]),
    }
    out = Path(__file__).resolve().parents[2] / "docs" / "validation" / "STAGE_D_NETWORK_REPORT.json"
    out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("STAGE_D_REPORT|", json.dumps(rep))

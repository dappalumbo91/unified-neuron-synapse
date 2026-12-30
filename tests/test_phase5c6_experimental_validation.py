"""Phase 5C.6 WP5: Numerical stability (dt convergence), isolation, and default-path parity tests."""
from __future__ import annotations

import dataclasses
import sys
import numpy as np
import torch

from unified_neuron_synapse.compartments.nonlinearities import nmda_mg_block
from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.experimental.ais_candidates import (
    PARAMETER_PROVENANCE,
    ExperimentalAISNeuron,
)
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1


def test_experimental_module_not_imported_by_default_engine() -> None:
    """Default neuron/synapse/network modules must never import experimental candidates."""
    from pathlib import Path
    root = Path("src/unified_neuron_synapse")
    for p in root.rglob("*.py"):
        if "experimental" in p.parts:
            continue
        import ast
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "experimental" in node.module:
                raise AssertionError(f"Default module {p} imports {node.module}")
            if isinstance(node, ast.Import):
                for a in node.names:
                    if "experimental" in a.name:
                        raise AssertionError(f"Default module {p} imports {a.name}")


def test_adex_control_bitwise_parity_with_unified_neuron() -> None:
    """ExperimentalAISNeuron('adex_control') must match UnifiedNeuronV1 bitwise."""
    torch.set_num_threads(1)
    cfg = NeuronConfig(num_dendrites=4, c_dend_pF=17.5, g_leak_dend_nS=1.0, g_axial_dend_soma_nS=6.0, e_leak_mV=-71.0, dendritic_mode="linear")
    ctrl = ExperimentalAISNeuron("adex_control", cfg, dt_ms=0.25, batch_size=2)
    ref = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.25, adex_substeps=4), batch_size=2)
    ref.reset_state()

    ga_d = np.array([[4.0, 2.0, 0.0, 0.0], [0.0, 0.0, 6.0, 3.0]], dtype=np.float64)
    i_s = np.array([300.0, 150.0], dtype=np.float64)
    ga_t = torch.zeros((2, 6), dtype=torch.float64)
    ga_t[:, :4] = torch.from_numpy(ga_d)
    gz = torch.zeros((2, 6), dtype=torch.float64)
    ie_t = torch.zeros((2, 6), dtype=torch.float64)
    ie_t[:, 4] = torch.from_numpy(i_s)

    for _ in range(80):
        o_c = ctrl.step(g_ampa_dend_nS=ga_d, i_soma_pA=i_s)
        o_r = ref.step(g_ampa_nS=ga_t, g_nmda_nS=gz, g_gaba_a_nS=gz, i_ext_pA=ie_t)
        v_r = o_r.v_mV.detach().cpu().numpy()
        assert np.array_equal(o_c.v_soma_mV, v_r[:, 4])
        assert np.array_equal(o_c.v_ais_mV, v_r[:, 5])
        assert np.array_equal(o_c.spikes, o_r.spikes.detach().cpu().numpy())


def test_ais_candidates_dt_convergence_and_provenance() -> None:
    """All three AIS candidates must show stable spike counts across 5x dt refinement (0.25 vs 0.05 ms)."""
    torch.set_num_threads(1)
    cfg = NeuronConfig(num_dendrites=4, c_dend_pF=17.5, g_leak_dend_nS=1.0, g_axial_dend_soma_nS=6.0, e_leak_mV=-71.0, dendritic_mode="linear")
    for mtype in ("adex_control", "minimal_na_ais", "two_region_ais"):
        counts = []
        for dt, sub in ((0.25, 10), (0.05, 4)):
            n = ExperimentalAISNeuron(mtype, cfg, dt_ms=dt, substeps=sub, batch_size=1)
            sc = 0
            for _ in range(int(round(80.0 / dt))):
                o = n.step(i_soma_pA=np.array([500.0]))
                sc += int(o.spikes[0])
            counts.append(sc)
        assert counts[0] == counts[1], f"{mtype} dt convergence mismatch: {counts}"
        assert counts[0] >= 1, f"{mtype} failed to fire at 500 pA"

    # Provenance tags must be explicit and non-empty
    valid_prefixes = ("direct_human", "animal (", "engineering_assumption")
    for k, meta in PARAMETER_PROVENANCE.items():
        assert any(meta["provenance"].startswith(p) for p in valid_prefixes), f"Bad provenance for {k}: {meta}"

    # NMDA Mg2+ block monotonicity
    b_rest = float(nmda_mg_block(torch.tensor(-71.0), 1.0).item())
    b_dep = float(nmda_mg_block(torch.tensor(-40.0), 1.0).item())
    assert 0.0 < b_rest < 0.1 < b_dep < 0.5

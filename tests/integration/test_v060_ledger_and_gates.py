"""Automated tests for v0.6.0 Scientific Results Ledger, LIF spike_mode, Gate A audit, and Gate B smoke checks."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from unified_neuron_synapse.config import (
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)
from unified_neuron_synapse.network.microcircuit import DirectedEdge, MicrocircuitNetworkV1
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from unified_neuron_synapse.plasticity.three_factor_stdp import ThreeFactorSTDP
from unified_neuron_synapse.validation.ledger import (
    REQUIRED_LEDGER_FIELDS,
    VALID_DECISIONS,
    LedgerRecord,
    append_ledger_record,
    load_ledger,
    render_ledger_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_record(**overrides) -> LedgerRecord:
    base = dict(
        experiment_id="smoke_test_exp",
        architecture_version="v0.6.0",
        mechanisms_enabled=["point_neuron"],
        baseline="chance_0.50",
        dataset_and_version="synthetic_smoke_v1",
        train_validation_test_split="80/20",
        random_seed=42,
        hardware={"device": "cpu"},
        parameters={"n": 1},
        training_budget={"steps": 10},
        accuracy={"acc": 0.75},
        learning_rate=0.01,
        memory={"peak_ram_mb": 10.0},
        compute={"steps": 10},
        training_time=0.1,
        energy="not_measured_cpu",
        failure_conditions="none_observed",
        result="smoke passed",
        decision="Retain",
        artifact_checksums={"README.md": "a" * 64},
    )
    base.update(overrides)
    return LedgerRecord(**base)


def test_ledger_20_fields_schema_and_roundtrip(tmp_path: Path) -> None:
    assert len(REQUIRED_LEDGER_FIELDS) == 20
    rec = _sample_record()
    ledger_file = tmp_path / "ledger.jsonl"
    md_file = tmp_path / "ledger.md"
    append_ledger_record(rec, ledger_file)
    loaded = load_ledger(ledger_file)
    assert len(loaded) == 1
    for field in REQUIRED_LEDGER_FIELDS:
        assert field in loaded[0]
    md = render_ledger_markdown(ledger_file, md_file)
    assert "smoke_test_exp" in md
    assert md_file.exists()


def test_ledger_rejects_invalid_decision_and_local_paths() -> None:
    with pytest.raises(ValueError, match="decision"):
        _sample_record(decision="Approve")
    with pytest.raises(ValueError, match="hygiene"):
        _sample_record(result="path C:\\Users\\example\\secret.txt")
    with pytest.raises(ValueError, match="POSIX relative path"):
        _sample_record(artifact_checksums={"/abs/path.json": "a" * 64})


def test_live_v060_ledger_and_gate_a_single_shot_audit() -> None:
    ledger_path = REPO_ROOT / "manifests" / "SCIENTIFIC_RESULTS_LEDGER.jsonl"
    assert ledger_path.exists()
    records = load_ledger(ledger_path)
    import hashlib
    raw_lines = ledger_path.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= 19
    assert hashlib.sha256(b"".join(raw_lines[:19])).hexdigest() == "7dad263cfceb36cdb587ca8ae8defeeb1939dba718a18ea3f5684de62d5cf891"
    v060_records = [r for r in records if r["architecture_version"] == "v0.6.0"]
    assert len(v060_records) == 19  # 3 Gate A + 16 Gate B (immutable v0.6.0 records)
    for r in records:
        for f in REQUIRED_LEDGER_FIELDS:
            assert f in r
        assert r["decision"] in VALID_DECISIONS

    gate_a_path = REPO_ROOT / "docs" / "validation" / "GATE_A_BIOLOGICAL_CORRESPONDENCE_REPORT.json"
    gate_a = json.loads(gate_a_path.read_text(encoding="utf-8"))
    audit = gate_a["single_shot_audit"]
    assert audit["train_donors_count"] == 55
    assert audit["train_cells_count"] == 207
    assert audit["test_donors_count"] == 12
    assert audit["test_cells_count"] == 52
    assert audit["donor_overlap_count"] == 0
    assert audit["test_evaluations_count"] == 1
    assert "not_measured_no_local_nwb" in gate_a["dataset"]["raw_nwb_voltage_traces_status"]


def test_p0_lif_spike_mode_fires_without_adaptation() -> None:
    cfg = NeuronConfig(point_neuron=True, num_dendrites=0, spike_mode="lif")
    neu = UnifiedNeuronV1(cfg, SolverConfig(dt_ms=0.1, dtype="float64"), batch_size=1)
    i_ext = torch.tensor([[400.0]], dtype=torch.float64)
    spikes = 0
    for _ in range(500):  # 50 ms
        out = neu.step(i_ext_pA=i_ext)
        spikes += int(out.spikes[0].item())
    assert spikes >= 2
    assert float(neu.w_a[0].item()) == 0.0


def test_gate_b_teaching_signal_separated_from_op4a_and_bridges_delay() -> None:
    # Verify ThreeFactorSTDP eligibility trace bridges a 50 ms silent delay
    plast = ThreeFactorSTDP(PlasticityConfig(enabled=True, tau_e_ms=120.0, eta=0.2), num_synapses=1)
    plast.on_pre_spikes(torch.tensor([True]))
    plast.step_decay(5.0)
    plast.on_post_spikes(torch.tensor([True]))
    e_before = float(plast.e[0].item())
    assert e_before > 0.0
    plast.step_decay(50.0)  # 50 ms silent delay
    e_after = float(plast.e[0].item())
    assert e_after > 0.5 * e_before
    w_new = plast.apply_modulator(torch.tensor([0.5], dtype=torch.float64), delta=1.0)
    assert float(w_new[0].item()) > 0.5

    # Verify MicrocircuitNetworkV1 keeps OP-4a neutral during standard teaching-signal updates
    net = MicrocircuitNetworkV1(
        neuron_configs=[NeuronConfig(point_neuron=True, num_dendrites=0, spike_mode="lif"), NeuronConfig(num_dendrites=2)],
        edges=[DirectedEdge(0, 1, "dend_0", SynapseConfig(), PlasticityConfig(enabled=True))],
        modulation=ModulationConfig(),
    )
    assert net.mod.ach_nicotinic == 0.0
    assert net.mod.mglur_group1 == 0.0
    net.step(modulator_delta=1.0)
    assert net.mod.ach_nicotinic == 0.0
    assert net.mod.mglur_group1 == 0.0

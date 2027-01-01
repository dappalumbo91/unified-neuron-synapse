
"""Synthetic worker-to-saved-result checks for BAC activity in both burst arms."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from unified_neuron_synapse.experimental.phase6_shd import bin_shd_spikes, make_synthetic_shd_smoke_dataset
from unified_neuron_synapse.experimental.phase6_shd_v2 import Phase6SHDV2Config, Phase6SHDV2Network
from unified_neuron_synapse.experimental.phase6_shd_v2_credit import build_credit_assignment_arms
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1

# Fresh seeds used only for this synthetic pipeline audit.
AUDIT_SEED = 731904
AUDIT_TEST_SEED = 842917


def _worker():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_v080_phase6_shd_v2_credit_worker.py"
    spec = importlib.util.spec_from_file_location("credit_worker_bac_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _count_events(spike_trace: np.ndarray):
    """Independent classification from solver spikes [T, B, N], dt = 1 ms."""
    _, B, N = spike_trace.shape
    events = bursts = burst_spikes = 0
    for b in range(B):
        for n in range(N):
            times = np.flatnonzero(spike_trace[:, b, n] > 0.5)
            previous = None
            in_burst = False
            for t in times:
                t = int(t)
                if previous is None or t - previous >= 16:
                    events += 1
                    in_burst = False
                else:
                    burst_spikes += 1
                    if not in_burst:
                        bursts += 1
                        in_burst = True
                previous = t
    return events, bursts, burst_spikes


@pytest.mark.parametrize("arm_name", ["Burst_Payeur", "D1_Burst_Combined"])
def test_worker_pipeline_bac_changes_gradients_and_weights(arm_name, tmp_path, monkeypatch):
    tr, _ = make_synthetic_shd_smoke_dataset(
        seed=AUDIT_SEED, n_train=8, n_test=0, num_classes=4, num_channels=70, duration_ms=1000.0
    )
    _, te = make_synthetic_shd_smoke_dataset(
        seed=AUDIT_TEST_SEED, n_train=0, n_test=4, num_classes=4, num_channels=70, duration_ms=1000.0
    )
    shrink = dict(
        num_input_channels=70, raw_input_channels=70, num_classes=4,
        num_neurons=8, num_dendrites=4, fan_in_per_dendrite=8, duration_ms=1000.0,
    )
    full = {c.name: c for c in build_credit_assignment_arms("benchmark_best")}
    results = {}
    original_run = Phase6SHDV2Network.run_batch
    original_fast = UnifiedNeuronV1.step_fast
    original_step = UnifiedNeuronV1.step

    for label, gain in (("on", None), ("off", 0.0)):
        worker = _worker()
        cfg_dict = full[arm_name].to_dict()
        cfg_dict.update(shrink)
        if gain is not None:
            cfg_dict["bac_gain_nS"] = gain
        cfg = Phase6SHDV2Config(**cfg_dict)
        # Keep the real configuration verifier for every non-dimensional field.
        real_assert = worker.assert_credit_arm_config

        def reduced_assert(c, anchor_profile, saved=None, _real=real_assert, _gain=gain):
            actual = dict(c.to_dict() if saved is None else saved)
            restored = dict(actual)
            for k, v in shrink.items():
                assert actual[k] == v, (c.name, k, actual[k])
                restored[k] = full[c.name].to_dict()[k]
            expected_gain = full[c.name].bac_gain_nS
            if c.name == arm_name and _gain is not None:
                expected_gain = _gain
                assert restored["bac_gain_nS"] == expected_gain
                restored["bac_gain_nS"] = full[c.name].bac_gain_nS
            assert actual["bac_gain_nS"] == expected_gain
            _real(full[c.name], anchor_profile, saved=restored)
            return actual

        captured = {"train": [], "test": [], "net": None}
        trace = []

        def record_solver(original):
            def wrapped(self, *args, **kwargs):
                out = original(self, *args, **kwargs)
                trace.append(out.spikes.detach().cpu().numpy().copy())
                return out
            return wrapped

        def record_batch(self, binned_batch, labels=None, learn=False, zero_spikes_for_readout=False, **kwargs):
            trace.clear()
            out = original_run(
                self, binned_batch, labels=labels, learn=learn,
                zero_spikes_for_readout=zero_spikes_for_readout, **kwargs,
            )
            if self.cfg.name == arm_name and not zero_spikes_for_readout:
                B = len(binned_batch)
                spikes = np.stack(trace).reshape(len(trace), B, self.N)
                item = {
                    "counts": _count_events(spikes),
                    "wiring": dict(out.get("bio_wiring", {})),
                }
                if learn:
                    item["grad_in"] = self.last_bio_gradients["w_in"].clone()
                    ge = self.last_bio_gradients["w_ee"]
                    item["grad_ee"] = None if ge is None else ge.clone()
                    captured["train"].append(item)
                else:
                    item["burst_events"] = float(np.sum(out["burst_events"]))
                    item["events"] = float(np.sum(out["event_spikes"]))
                    captured["test"].append(item)
                captured["net"] = self
            return out

        with monkeypatch.context() as m:
            sd = tmp_path / label
            sd.mkdir()
            m.setattr(worker, "find_shd_files", lambda _: ("train", "test"))

            def load(path, max_samples, seed):
                assert seed == AUDIT_SEED
                return list(tr if path == "train" else te)[:max_samples]

            m.setattr(worker, "load_shd_split", load)
            m.setattr(
                worker, "bin_shd_spikes",
                lambda s, **kw: bin_shd_spikes(
                    s, duration_ms=1000.0, dt_ms=1.0, num_channels=70, raw_channels=70
                ),
            )
            m.setattr(worker, "build_arms", lambda anchor_profile="benchmark_best", _cfg=cfg: [_cfg])
            m.setattr(worker, "assert_credit_arm_config", reduced_assert)
            m.setattr(UnifiedNeuronV1, "step_fast", record_solver(original_fast))
            m.setattr(UnifiedNeuronV1, "step", record_solver(original_step))
            m.setattr(Phase6SHDV2Network, "run_batch", record_batch)

            worker.run_seed(
                seed=AUDIT_SEED, anchor_profile="benchmark_best", shd_dir=sd, work_dir=sd,
                n_train=8, n_test=4, epochs=1, batch_size=4, smoke=True,
            )
            saved = json.loads(
                (sd / f"V0_8_0_PHASE6_SHD_V2_CREDIT_SMOKE_SEED_{AUDIT_SEED}.json").read_text(encoding="utf-8")
            )["record"]["arms"][arm_name]
            assert saved["credit_implementation"] == worker.CREDIT_IMPLEMENTATION
            captured["saved"] = saved
            net = captured["net"]
            captured["w_in"] = net.w_in.detach().clone()
            captured["w_ee"] = net.w_ee.detach().clone()
            results[label] = captured

    on, off = results["on"], results["off"]
    c_on, c_off = on["saved"]["config"], off["saved"]["config"]
    assert {k for k in c_on if c_on[k] != c_off[k]} == {"bac_gain_nS"}
    assert c_on["bac_gain_nS"] == full[arm_name].bac_gain_nS == 18.0
    assert c_off["bac_gain_nS"] == 0.0
    assert c_on["burst_isi_ms"] == 16.0

    for label, r in results.items():
        saved = r["saved"]
        assert saved["resolved_config_verified"] is True
        assert saved["oob_events"] == 0 and saved["nonfinite_events"] == 0
        assert len(r["train"]) == 2
        assert len(saved["training_bio_wiring"]) == 1
        epoch = saved["training_bio_wiring"][0]
        events = sum(b["counts"][0] for b in r["train"])
        bursts = sum(b["counts"][1] for b in r["train"])
        burst_spikes = sum(b["counts"][2] for b in r["train"])
        assert epoch["train_event_spikes"] == events
        assert epoch["train_burst_events"] == bursts
        assert epoch["train_burst_spikes"] == burst_spikes
        assert events > 0
        assert saved["training_burst_probability"] == pytest.approx(bursts / events)

        test_events = sum(b["counts"][0] for b in r["test"])
        test_bursts = sum(b["counts"][1] for b in r["test"])
        assert saved["mean_burst_probability"] == pytest.approx(test_bursts / test_events if test_events else 0.0)

    ep_on = on["saved"]["training_bio_wiring"][0]
    ep_off = off["saved"]["training_bio_wiring"][0]
    assert ep_on["bac_g_mean_nS"] > 0.0
    assert ep_on["bac_active_batches"] == 2
    assert ep_off["bac_g_mean_nS"] == 0.0
    assert ep_off["bac_active_batches"] == 0

    # Quiet-awake cortical burst probability: Naud & Sprekeler (2018), PNAS 115:E6329.
    p_on = on["saved"]["training_burst_probability"]
    grad_diff = max(float((a["grad_in"] - b["grad_in"]).abs().max()) for a, b in zip(on["train"], off["train"]))
    w_diff = float((on["w_in"] - off["w_in"]).abs().max())
    ee_diff = float((on["w_ee"] - off["w_ee"]).abs().max())
    print(
        f"BAC pipeline {arm_name}: train F on/off="
        f"{p_on:.4f}/{off['saved']['training_burst_probability']:.4f}; "
        f"test F on/off={on['saved']['mean_burst_probability']:.4f}/{off['saved']['mean_burst_probability']:.4f}; "
        f"BAC nS on/off={ep_on['bac_g_mean_nS']:.6f}/{ep_off['bac_g_mean_nS']:.6f}; "
        f"max diff gradient={grad_diff:.6g}, w_in={w_diff:.6g}, w_ee={ee_diff:.6g}"
    )
    assert 0.10 <= p_on <= 0.30, f"{arm_name}: training burst probability {p_on}"
    assert grad_diff > 1e-6, f"{arm_name}: BAC did not change pre-optimizer gradients"
    assert w_diff > 1e-4, f"{arm_name}: BAC did not change final input weights"

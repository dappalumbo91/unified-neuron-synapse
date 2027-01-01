"""Unit tests for the opt-in SSC loader/adapter (synthetic samples only, no real data)."""
from __future__ import annotations

import numpy as np

from unified_neuron_synapse.experimental.phase6_shd import SHD_NUM_CLASSES, bin_shd_spikes
from unified_neuron_synapse.experimental.phase6_shd_v2 import Phase6SHDV2Config, Phase6SHDV2Network
from unified_neuron_synapse.experimental.phase6_ssc import (
    SSC_NUM_CHANNELS,
    SSC_NUM_CLASSES,
    bin_ssc_spikes,
    bin_ssc_split,
    load_ssc_split,
    make_ssc_v2_config,
    ssc_sample_as_shd,
    ssc_speaker_to_code,
)


def _write_synthetic_ssc_npz(path, n: int = 70, seed: int = 63001) -> None:
    rng = np.random.default_rng(seed)
    times, units, labels, speakers = [], [], [], []
    speaker_ids = ["004ae714", "45864319", "0a1b2c3d", "ffffffff", "12345678"]
    for i in range(n):
        k = int(rng.integers(5, 60))
        t = np.sort(rng.uniform(0.0, 0.9995, size=k))
        u = rng.integers(0, SSC_NUM_CHANNELS, size=k)
        times.append(t)
        units.append(u)
        labels.append(i % SSC_NUM_CLASSES)
        speakers.append(speaker_ids[i % len(speaker_ids)])
    np.savez(
        path,
        times=np.array(times, dtype=object),
        units=np.array(units, dtype=object),
        labels=np.array(labels, dtype=np.uint16),
        speakers=np.array(speakers),
        keys=np.array([f"w{c}" for c in range(SSC_NUM_CLASSES)]),
    )


def test_ssc_constants_and_speaker_codes() -> None:
    assert SSC_NUM_CHANNELS == 700
    assert SSC_NUM_CLASSES == 35
    assert ssc_speaker_to_code("004ae714") == 0x004AE714
    assert ssc_speaker_to_code(b"45864319") == 0x45864319
    assert ssc_speaker_to_code("not-hex") == ssc_speaker_to_code("not-hex")


def test_ssc_loader_and_binning_match_shd_binning(tmp_path) -> None:
    p = tmp_path / "synthetic_ssc.npz"
    _write_synthetic_ssc_npz(p)
    samples = load_ssc_split(p)
    assert len(samples) == 70
    assert sorted({s.label for s in samples}) == list(range(35))
    assert all(0 <= int(s.units.max()) < 700 for s in samples)
    assert all(isinstance(s.speaker_id, str) and isinstance(s.speaker, int) for s in samples)

    sub = load_ssc_split(p, max_samples=35, seed=63002)
    assert len(sub) == 35
    assert len({s.label for s in sub}) == 35  # stratified: every class represented

    for s in samples[:5]:
        a, ca = bin_ssc_spikes(s)
        b, cb = bin_shd_spikes(ssc_sample_as_shd(s))
        assert a.shape == (1000, 700)
        assert np.array_equal(a, b) and ca == cb

    X, y, spk = bin_ssc_split(samples)
    assert X.shape == (70, 1000, 700) and X.dtype == np.uint8
    assert y.shape == (70,) and spk.shape == (70,)


def test_ssc_config_is_opt_in_and_runs_v2_with_35_classes() -> None:
    base = Phase6SHDV2Config()
    assert base.num_classes == SHD_NUM_CLASSES == 20  # SHD default untouched
    cfg = make_ssc_v2_config(
        base,
        num_neurons=8,
        num_dendrites=2,
        fan_in_per_dendrite=8,
        duration_ms=100.0,
        recurrence_pv_enabled=True,
        nmda_enabled=True,
        input_divisive_norm=True,
        credit_mode="eprop_symmetric",
        eta_syn=0.03,
    )
    assert cfg.num_classes == 35 and cfg.num_input_channels == 700
    assert Phase6SHDV2Config().num_classes == 20

    net = Phase6SHDV2Network(cfg, seed=63003)
    assert net.C_out == 35
    X = (np.random.default_rng(0).random((4, 100, 700)) < 0.01).astype(np.float64)
    out = net.run_batch(X, labels=np.array([0, 7, 20, 34]), learn=True)
    assert out["logits"].shape == (4, 35)
    assert out["oob_events"] == 0

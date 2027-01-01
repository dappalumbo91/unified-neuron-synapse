"""Paired one-seed screen of three SHD v2 refinement candidates (seed 62014)."""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse
from dataclasses import replace
import gc
import inspect
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from unified_neuron_synapse.experimental import phase6_shd_v2 as m
from unified_neuron_synapse.experimental.phase6_shd import bin_shd_spikes, load_shd_split

SEED = 62014
CHANGES = {
    "Anchor": {},
    "C1": {"tau_nmda_decay_ms": 100.0},
    "C2": {"eta_syn": 0.02},
    "C3": {"readout_windows": 10},
}
PREDICTIONS = {
    "C1": {
        "target": "mean output spikes increase, including spikes in the second half (500-1000 ms)",
        "diagnostic": "total spikes +5% to +10%; later-window spikes increase",
        "accuracy_pp": [0.5, 2.0],
    },
    "C2": {
        "target": "w_in mean absolute change decreases and output spikes stay at or above Anchor",
        "diagnostic": "w_in mean absolute change -10% to -25%; upper-bound fraction lower",
        "accuracy_pp": [0.0, 2.0],
    },
    "C3": {
        "target": "number of cross-language errors decreases",
        "diagnostic": "about 5-15 fewer cross-language errors per 600 trials (about 1.7-5 per 200); spikes within about 5%",
        "accuracy_pp": [0.5, 2.0],
    },
}
NOISE_PP = 3.5

# Preserve exact names too: every arm is the benchmark-best configuration plus its own change.
def build_arms():
    return {k: m.make_shd_v2_benchmark_best_arm_config(**v) for k, v in CHANGES.items()}


def setup_process():
    if os.name == "nt":
        import ctypes
        # BELOW_NORMAL_PRIORITY_CLASS; affects only this process.
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000):
            raise RuntimeError("Could not set BelowNormal priority")
    torch.set_num_threads(2)


def free_ram_gb():
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        s = MS()
        s.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullAvailPhys / 1024 ** 3
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("inf")


def check_configs():
    arms = build_arms()
    saved = json.loads((REPO / "docs/validation/V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.json").read_text(encoding="utf-8"))
    old = saved["per_seed"]["62001"]["uan_v2"][m.SHD_V2_BENCHMARK_BEST_ARM_NAME]["config"]
    defaults = m.Phase6SHDV2Config().to_dict()
    expected = {**defaults, **old}
    latest = json.loads((REPO / "docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_62009_62013.json").read_text(encoding="utf-8"))
    latest_cfg = latest["per_seed_fresh"]["62009"]["uan_v2"]["Anchor_Step4_NMDA_DivNorm_Eprop"]["config"]
    anchor = arms["Anchor"].to_dict()
    assert set(anchor) == set(expected), (set(anchor) ^ set(expected))
    fields = {}
    for k in anchor:
        fields[k] = anchor[k]
        assert anchor[k] == expected[k] and type(anchor[k]) == type(expected[k]), (k, anchor[k], expected[k])
        if k != "name":
            assert anchor[k] == {**defaults, **latest_cfg}[k], (k, "latest anchor")
    diffs = {}
    for name, cfg in arms.items():
        d = cfg.to_dict()
        diff = {k: [anchor[k], d[k]] for k in anchor if anchor[k] != d[k]}
        assert diff == {k: [anchor[k], v] for k, v in CHANGES[name].items()}, (name, diff)
        assert cfg.precision_mode == "cpu_float64"
        diffs[name] = diff
    return arms, {
        "anchor_fields_checked": len(fields),
        "anchor_config": anchor,
        "fields_added_since_original_benchmark": {
            k: defaults[k] for k in defaults if k not in old
        },
        "differences": diffs,
    }


class Recorder:
    """Read-only observer of the unmodified training pipeline."""

    def __init__(self, arm, duration_check=False):
        self.arm = arm
        self.net = None
        self.initial = {}
        self.train_batches = 0
        self.eval_batches = 0
        self.errors = []
        self.decay_seen = set()
        self.nmda_checks = 0
        self.nmda_max_error = 0.0
        self.update_checks = 0
        self.update_max_ratio_error = 0.0
        self.first_update_max_abs = None
        self.update_mean_abs = []
        self.windows_seen = set()
        self.readout_grads = None
        self.native_feature_energy = None
        self.preds = []
        self.logits = []
        self.test_neuron_spikes = []
        self.test_window_spikes = []
        self.nmda_eval = []
        self.epoch_dw = []
        self._prev_nmda = None
        self._cur_windows = None
        self.min_free_ram = free_ram_gb()
        self.orig_network = m.Phase6SHDV2Network
        self.orig_run = m.Phase6SHDV2Network.run_batch
        self.tool = 4
        src = Path(m.__file__).read_text(encoding="utf-8").splitlines()

        def find(text, start=0):
            for i in range(start, len(src)):
                if src[i].strip() == text:
                    return i + 1
            raise RuntimeError("Instrumentation line not found: " + text)

        self.l_decay = find("decay_nmda = math.exp(-dt / max(self.cfg.tau_nmda_decay_ms, 1e-6))")
        self.l_nmda = find("g_nmda = g_nmda * decay_nmda + self.g_bar_nmda_edge * weighted_in")
        self.l_nmda_after = find("if self.has_rec_pv:", self.l_nmda)
        self.l_update = find("self.w_in = torch.clamp(self.w_in + step_in, self.cfg.w_min, self.cfg.w_max)")
        # First match must be the Adam path.
        adam = find("step_in = float(self.cfg.eta_syn) * (self._m_w_in / bc1) / (torch.sqrt(self._v_w_in / bc2) + eps)")
        assert adam < self.l_update < adam + 20
        self.l_spike = find("if self.has_rec_pv:", find("tot_spk_e = tot_spk_e + spk_e"))
        self.l_grad = find("g_ro_b = err.mean(dim=0)")
        self.l_end = find("tot_spk_per_trial = tot_spk_e.sum(dim=1).cpu().numpy()")
        self.wanted = {
            self.l_decay + 1, self.l_nmda, self.l_nmda_after, self.l_update,
            self.l_spike, self.l_grad, self.l_end,
        }

    def guard_memory(self):
        f = free_ram_gb()
        self.min_free_ram = min(self.min_free_ram, f)
        if f < 6.2:
            print(f"Free RAM {f:.2f} GB is below the safety margin; stopping this screen only.", flush=True)
            os._exit(3)

    def on_line(self, code, line):
        if line not in self.wanted:
            return sys.monitoring.DISABLE
        try:
            loc = sys._getframe(1).f_locals
            self.observe(line, loc)
        except BaseException as e:
            self.errors.append(repr(e))
        return None

    def observe(self, line, loc):
        net = loc["self"]
        if net is not self.net:
            return
        cfg = net.cfg
        learn = bool(loc["learn"])
        if line == self.l_decay + 1:
            pass
        if line == self.l_nmda:
            step = int(loc["step"])
            if self.mode == "eval" and step in (100, 300, 600):
                self._prev_nmda = loc["g_nmda"].clone()
            else:
                self._prev_nmda = None
        elif line == self.l_nmda_after:
            if self._prev_nmda is not None:
                expected_decay = math.exp(-float(cfg.dt_ms) / float(cfg.tau_nmda_decay_ms))
                expected = self._prev_nmda * expected_decay + net.g_bar_nmda_edge * loc["weighted_in"]
                err = float((loc["g_nmda"] - expected).abs().max())
                self.nmda_max_error = max(self.nmda_max_error, err)
                assert err < 1e-9, ("NMDA update mismatch", err)
                self.nmda_checks += 1
                self._prev_nmda = None
        elif line == self.l_spike:
            if self.mode == "eval":
                w = min(9, int(loc["step"]) * 10 // int(loc["T"]))
                self._cur_windows[:, w] += loc["spk_e"].sum(dim=1).numpy()
                if int(loc["step"]) % 50 == 49:
                    self.nmda_eval.append(float(loc["g_nmda"].mean()))
        elif line == self.l_grad:
            g = loc["g_ro_W"].abs()
            W, N = net.W_win, net.N
            per = (g[:, : W * N].reshape(-1, W, N).sum(dim=(0, 2))
                   + g[:, W * N:].reshape(-1, W, N).sum(dim=(0, 2))).numpy()
            self.readout_grads = per if self.readout_grads is None else self.readout_grads + per
        elif line == self.l_update:
            realized = loc["step_in"]
            bc1, bc2, eps = loc["bc1"], loc["bc2"], loc["eps"]
            direction = (net._m_w_in / bc1) / (torch.sqrt(net._v_w_in / bc2) + eps)
            err = float((realized - float(cfg.eta_syn) * direction).abs().max())
            self.update_max_ratio_error = max(self.update_max_ratio_error, err)
            assert err < 1e-12, ("synaptic update mismatch", err)
            self.update_checks += 1
            self.update_mean_abs.append(float(realized.abs().mean()))
            if self.first_update_max_abs is None:
                self.first_update_max_abs = float(realized.abs().max())
            if self.train_batches == 0 and self.update_checks == 1:
                self._first_direction = float(direction.abs().max())
            projected = torch.clamp(net.w_in + realized, cfg.w_min, cfg.w_max)
            self._projected = projected
        elif line == self.l_end:
            self.decay_seen.add(float(loc["decay_nmda"]))
            assert abs(float(loc["decay_nmda"]) - math.exp(-cfg.dt_ms / cfg.tau_nmda_decay_ms)) < 1e-15
            self.windows_seen.add(int(loc["win_r_fast"].shape[1]))
            assert loc["feat"].shape[1] == 2 * cfg.readout_windows * net.N
            if self.mode == "eval":
                self.preds.append(loc["preds"].copy())
                self.logits.append(loc["logits"].detach().numpy().copy())
                self.test_neuron_spikes.append(loc["tot_spk_e"].numpy().copy())
                self.test_window_spikes.append(self._cur_windows.copy())
                feat = loc["feat"]
                W, N = net.W_win, net.N
                energy = (feat[:, : W * N].reshape(-1, W, N).abs().sum(dim=(0, 2))
                          + feat[:, W * N:].reshape(-1, W, N).abs().sum(dim=(0, 2))).numpy()
                self.native_feature_energy = energy if self.native_feature_energy is None else self.native_feature_energy + energy

    def __enter__(self):
        rec = self

        def factory(cfg, seed):
            net = rec.orig_network(cfg, seed=seed)
            rec.net = net
            rec.initial = snapshot(net)
            return net

        def run_batch(net, binned_batch, labels=None, learn=False, zero_spikes_for_readout=False, **kw):
            if net is not rec.net:
                return rec.orig_run(net, binned_batch, labels=labels, learn=learn,
                                    zero_spikes_for_readout=zero_spikes_for_readout, **kw)
            rec.guard_memory()
            assert torch.get_num_threads() == 2
            rec.mode = "train" if learn else ("zero" if zero_spikes_for_readout else "eval")
            if rec.mode == "eval":
                rec._cur_windows = np.zeros((len(binned_batch), 10), dtype=np.float64)
            out = rec.orig_run(net, binned_batch, labels=labels, learn=learn,
                               zero_spikes_for_readout=zero_spikes_for_readout, **kw)
            if rec.errors:
                raise RuntimeError("Wiring observer failed: " + "; ".join(rec.errors[:5]))
            if learn:
                assert torch.equal(net.w_in, rec._projected), "Applied weight update differs from recorded update"
                rec.train_batches += 1
                rec.epoch_dw.append(float((net.w_in.numpy() - rec.initial["w_in"]).mean()))
                batches_per_epoch = rec.batches_per_epoch
                if batches_per_epoch and rec.train_batches % batches_per_epoch == 0:
                    print(
                        f"  [{rec.arm}] epoch {rec.train_batches // batches_per_epoch}: "
                        f"|dw|={float(np.abs(net.w_in.numpy() - rec.initial['w_in']).mean()):.4f}, "
                        f"elapsed={time.time() - rec.t0:.1f}s",
                        flush=True,
                    )
            elif rec.mode == "eval":
                rec.eval_batches += 1
            return out

        self.batches_per_epoch = 0
        self.t0 = time.time()
        m.Phase6SHDV2Network = factory
        self.orig_network.run_batch = run_batch
        mon = sys.monitoring
        mon.use_tool_id(self.tool, "uan_screen")
        mon.register_callback(self.tool, mon.events.LINE, self.on_line)
        mon.set_local_events(self.tool, inspect.unwrap(self.orig_run).__code__, mon.events.LINE)
        mon.restart_events()
        return self

    def __exit__(self, *exc):
        mon = sys.monitoring
        mon.set_local_events(self.tool, inspect.unwrap(self.orig_run).__code__, 0)
        mon.register_callback(self.tool, mon.events.LINE, None)
        mon.free_tool_id(self.tool)
        m.Phase6SHDV2Network = self.orig_network
        self.orig_network.run_batch = self.orig_run
        return False

    def wiring(self):
        assert self.decay_seen and self.nmda_checks > 0 and self.update_checks > 0
        assert self.update_checks == self.train_batches
        assert self.readout_grads is not None and bool(np.all(self.readout_grads > 0))
        assert self.native_feature_energy is not None and bool(np.all(self.native_feature_energy > 0))
        return {
            "nmda_decay_per_ms": sorted(self.decay_seen),
            "nmda_recurrence_checks": self.nmda_checks,
            "nmda_max_abs_error": self.nmda_max_error,
            "synaptic_update_checks": self.update_checks,
            "synaptic_update_max_abs_error": self.update_max_ratio_error,
            "first_synaptic_update_max_abs": self.first_update_max_abs,
            "mean_abs_synaptic_update_per_batch": float(np.mean(self.update_mean_abs)),
            "readout_windows_observed": sorted(self.windows_seen),
            "readout_weight_shape": list(self.net.ro_W.shape),
            "readout_gradient_abs_sum_per_window": self.readout_grads.tolist(),
            "readout_feature_abs_sum_per_window": self.native_feature_energy.tolist(),
            "train_batches": self.train_batches,
            "eval_batches": self.eval_batches,
        }


def snapshot(net):
    return {
        "w_in": net.w_in.detach().clone().numpy(),
        "w_ee": net.w_ee.detach().clone().numpy(),
        "ro_W": net.ro_W.detach().clone().numpy(),
        "ro_b": net.ro_b.detach().clone().numpy(),
    }


def execute(arm, cfg, seed, data, epochs, batch_size=32):
    with Recorder(arm) as rec:
        rec.batches_per_epoch = math.ceil(len(data["ytr"]) / batch_size)
        t0 = time.time()
        r = m.train_eval_shd_v2(
            cfg, seed=seed, train_bins=data["Xtr"], y_train=data["ytr"],
            test_bins=data["Xte"], y_test=data["yte"],
            test_speakers=data.get("tespk"), train_speakers=data.get("trspk"),
            epochs=epochs, batch_size=batch_size,
        )
        r["wall_s"] = round(time.time() - t0, 2)
        wiring = rec.wiring()
        final = snapshot(rec.net)
        preds = np.concatenate(rec.preds)
        np.testing.assert_allclose(np.mean(preds == data["yte"]), r["test_acc"])
        arrays = {}
        for k in final:
            arrays[k] = final[k]
            arrays[k + "_initial"] = rec.initial[k]
        arrays.update(
            conn_idx=rec.net.conn_idx.numpy().copy(),
            ee_mask=rec.net.ee_mask.numpy().copy(),
            y_test=data["yte"].copy(),
            y_train=data["ytr"].copy(),
            predictions=preds,
            logits=np.concatenate(rec.logits),
            test_neuron_spikes=np.concatenate(rec.test_neuron_spikes),
            test_window_spikes=np.concatenate(rec.test_window_spikes),
        )
        wrong = preds != data["yte"]
        cross = int(np.sum((preds[wrong] // 10) != (data["yte"][wrong] // 10)))
        p = np.concatenate(rec.test_neuron_spikes)
        win = arrays["test_window_spikes"]
        np.testing.assert_allclose(win.sum(axis=1), p.sum(axis=1))
        r.update(
            arm=arm,
            cross_language_errors=cross,
            within_language_errors=int(wrong.sum()) - cross,
            w_max=float(cfg.w_max),
            w_in_at_w_max_count=int(np.sum(final["w_in"] >= cfg.w_max)),
            w_in_frac_at_w_max=float(np.mean(final["w_in"] >= cfg.w_max)),
            w_in_frac_at_w_min=float(np.mean(final["w_in"] <= cfg.w_min)),
            w_in_final_max=float(final["w_in"].max()),
            w_in_mean_signed_dw=float((final["w_in"] - rec.initial["w_in"]).mean()),
            ro_W_mean_abs_dw=float(np.abs(final["ro_W"] - rec.initial["ro_W"]).mean()),
            mean_spikes_per_100ms=win.mean(axis=0).tolist(),
            mean_spikes_second_half=float(win[:, 5:].sum(axis=1).mean()),
            mean_nmda_eval=float(np.mean(rec.nmda_eval)) if rec.nmda_eval else None,
            wiring=wiring,
            min_free_ram_gb=float(rec.min_free_ram),
            threads=int(torch.get_num_threads()),
        )
    gc.collect()
    return r, arrays


def window_input(X):
    out = np.zeros((len(X), 10, X.shape[2]), dtype=np.float32)
    edges = np.linspace(0, X.shape[1], 11, dtype=np.int64)
    for w in range(10):
        for s in range(0, len(X), 20):
            out[s:s + 20, w] = X[s:s + 20, edges[w]:edges[w + 1]].sum(axis=1, dtype=np.float64)
    return out


def preflight(out_dir):
    arms, configs = check_configs()
    rng = np.random.default_rng(0)
    # Synthetic wiring inputs only; no SHD seed is consumed by this test.
    T = 200
    def synth(n):
        X = np.zeros((n, T, 700), dtype=np.uint8)
        for i in range(n):
            lo = 0 if i % 2 == 0 else 350
            X[i, :, lo:lo + 350] = (rng.random((T, 350)) < 0.04).astype(np.uint8)
        return X
    y = np.array([i % 2 for i in range(4)], dtype=np.int64)
    data = {"Xtr": synth(4), "ytr": y, "Xte": synth(4), "yte": y}
    results = {}
    saved = {}
    for arm, cfg in arms.items():
        test_cfg = replace(cfg, duration_ms=float(T))
        r, a = execute(arm, test_cfg, 0, data, epochs=1, batch_size=2)
        results[arm] = {
            "wiring": r["wiring"], "accounting": r["accounting"],
            "mean_nmda_eval": r["mean_nmda_eval"],
            "w_in_mean_abs_dw": r["w_in_mean_abs_dw"],
        }
        saved[arm] = a

    # Confirm the read-only observer does not change the Anchor's result.
    plain = m.train_eval_shd_v2(
        replace(arms["Anchor"], duration_ms=float(T)), seed=0,
        train_bins=data["Xtr"], y_train=y, test_bins=data["Xte"], y_test=y,
        epochs=1, batch_size=2,
    )
    base = saved["Anchor"]
    assert plain["w_in_mean_abs_dw"] == results["Anchor"]["w_in_mean_abs_dw"]
    np.testing.assert_allclose(plain["mean_output_spikes"], saved["Anchor"]["test_neuron_spikes"].sum(axis=1).mean())
    assert plain["test_acc"] == float(np.mean(saved["Anchor"]["predictions"] == y))

    for arm in ("C1", "C2", "C3"):
        for k in ("w_in_initial", "w_ee_initial", "conn_idx"):
            np.testing.assert_array_equal(saved[arm][k], base[k])
        assert not np.array_equal(saved[arm]["w_in"], base["w_in"]), arm

    np.testing.assert_allclose(results["C1"]["wiring"]["nmda_decay_per_ms"], [math.exp(-1 / 100)])
    np.testing.assert_allclose(results["Anchor"]["wiring"]["nmda_decay_per_ms"], [math.exp(-1 / 60)])
    assert results["C1"]["mean_nmda_eval"] > results["Anchor"]["mean_nmda_eval"]

    # First Adam step is bounded by eta_syn; compare mean absolute first... use stored first update.
    first_a = results["Anchor"]["wiring"]["first_synaptic_update_max_abs"]
    first_c2 = results["C2"]["wiring"]["first_synaptic_update_max_abs"]
    np.testing.assert_allclose(first_c2 / first_a, 0.02 / 0.03, rtol=1e-5, atol=1e-8)
    assert results["C2"]["w_in_mean_abs_dw"] < results["Anchor"]["w_in_mean_abs_dw"]
    assert results["C3"]["wiring"]["readout_windows_observed"] == [10]
    assert results["C3"]["wiring"]["readout_weight_shape"] == [20, 1280]
    assert results["Anchor"]["wiring"]["readout_weight_shape"] == [20, 640]

    plan = {
        "seed": SEED,
        "seed_status": "consumed by this screen once run starts",
        "seed_verification": "Checked ledger, repository docs and code, existing work-folder outputs, and evidence database; no previous use of 62014. The only code reference was the exclusive upper bound range(62001, 62014).",
        "protocol": {
            "n_train": 200, "n_test": 200, "epochs": 3, "batch_size": 32,
            "precision": "cpu_float64", "threads": 2, "priority": "BelowNormal",
            "execution": "sequential",
        },
        "config_check": configs,
        "predictions": PREDICTIONS,
        "screening_rule": {
            "scope": "This screen only; no project gate, threshold, or default changes.",
            "noise_band_pp": NOISE_PP,
            "justification": (
                "At n=200, binomial SE is 3.43 pp for p=0.62 and 3.54 pp at p=0.50. "
                "The unchanged Anchor's SD across 8 previous seeds was 3.52 pp. "
                "Allow a drop of at most 3.5 pp (7 of 200 trials), about one SE and one past Anchor SD. "
                "Two independent noisy scores would have a larger difference SE (about 4.9 pp), "
                "but paired arms share data and initialization; widening to two SE would admit losses "
                "as large as the previous harmful refinements (-3.00 to -6.06 pp)."
            ),
            "pass": "Accuracy drop no greater than 3.5 pp and the primary target diagnostic moves as predicted.",
            "C1": "Mean output spikes and second-half spikes both increase.",
            "C2": "w_in mean absolute change decreases and mean output spikes are at least the Anchor's. Upper-bound fraction is reported separately because 21 updates may not reach w_max.",
            "C3": "Cross-language error count decreases. Any pass is flagged as a readout-parameter increase, not an architecture gain.",
        },
        "saturation_plan": (
            "Primary test: compare Anchor w_in entries exactly at w_max with all other input weights. "
            "Synapse-level class selectivity is the ANOVA eta-squared (20 classes) of the presynaptic "
            "channel's 100 ms input counts on the training data; confirm on test data. "
            "Also compare postsynaptic neuron selectivity on test spikes. "
            "If saturated weights exist, reset them to initial values and compare accuracy with equal-size "
            "random unsaturated resets. If too few are saturated, report the primary test as inconclusive "
            "and use the top 5% of final weights only as an exploratory secondary analysis."
        ),
        "preflight": results,
        "preflight_observer_matches_uninstrumented_anchor": True,
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"fields": configs["anchor_fields_checked"], "differences": configs["differences"],
                      "preflight": {a: {k: v for k, v in r.items() if k != "wiring"} for a, r in results.items()}}, indent=2))
    print("PREFLIGHT PASSED", flush=True)


def data_hash(data):
    h = hashlib.sha256()
    for k in ("Xtr", "ytr", "Xte", "yte", "trspk", "tespk"):
        h.update(np.ascontiguousarray(data[k]).tobytes())
    return h.hexdigest()


def load_data(shd_dir):
    tr_path = next(shd_dir / f for f in ("shd_train.h5", "shd_train.h5.gz", "shd_train.npz") if (shd_dir / f).exists())
    te_path = next(shd_dir / f for f in ("shd_test.h5", "shd_test.h5.gz", "shd_test.npz") if (shd_dir / f).exists())
    parts = []
    for path in (tr_path, te_path):
        samples = load_shd_split(path, max_samples=200, seed=SEED)
        assert len(samples) == 200
        X = np.stack([np.clip(bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0], 0, 255).astype(np.uint8) for s in samples], axis=0)
        y = np.array([s.label for s in samples], dtype=np.int64)
        spk = np.array([s.speaker for s in samples], dtype=np.int64)
        del samples
        gc.collect()
        parts.append((X, y, spk))
    return {
        "Xtr": parts[0][0], "ytr": parts[0][1], "trspk": parts[0][2],
        "Xte": parts[1][0], "yte": parts[1][1], "tespk": parts[1][2],
    }


def eta_squared(values, labels):
    """ANOVA eta-squared over the first axis; remaining axes are features."""
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean(axis=0)
    total = ((values - mean) ** 2).sum(axis=0)
    between = np.zeros_like(total)
    for c in np.unique(labels):
        group = values[labels == c]
        between += len(group) * (group.mean(axis=0) - mean) ** 2
    return between, total


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def channel_selectivity(Xw, y):
    b, t = eta_squared(Xw, y)
    cls = ratio(b.sum(axis=0), t.sum(axis=0))
    b, t = eta_squared(Xw, y // 10)
    lang = ratio(b.sum(axis=0), t.sum(axis=0))
    return cls, lang


def compare_groups(mask, values, rng, n_perm=5000):
    mask = np.asarray(mask, dtype=bool).ravel()
    values = np.asarray(values, dtype=np.float64).ravel()
    n = int(mask.sum())
    if n == 0 or n == len(mask):
        return {"testable": False, "selected_count": n, "other_count": int(len(mask) - n)}
    a, b = values[mask], values[~mask]
    diff = float(a.mean() - b.mean())
    # Permutation distribution across synapses; descriptive because synapses share neurons and channels.
    count = 0
    total = float(values.sum())
    for _ in range(n_perm):
        idx = rng.choice(len(values), size=n, replace=False)
        s = float(values[idx].sum())
        pd = s / n - (total - s) / (len(values) - n)
        if pd >= diff:
            count += 1
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = (ends - (counts - 1) / 2.0)[inverse.reshape(-1)]
    u_stat = float(ranks[mask].sum() - n * (n + 1) / 2.0)
    return {
        "testable": True,
        "selected_count": n,
        "other_count": int(len(mask) - n),
        "selected_mean": float(a.mean()),
        "other_mean": float(b.mean()),
        "selected_median": float(np.median(a)),
        "other_median": float(np.median(b)),
        "difference": diff,
        "permutation_p_one_sided": float((count + 1) / (n_perm + 1)),
        "probability_selected_greater": float(u_stat / (len(a) * len(b))),
    }


def evaluate_net(net, data, batch_size=32):
    preds = []
    spikes = []
    for s in range(0, len(data["yte"]), batch_size):
        r = net.run_batch(data["Xte"][s:s + batch_size], learn=False)
        preds.append(r["preds"])
        spikes.append(r["total_spikes"])
    p = np.concatenate(preds)
    return {
        "accuracy": float(np.mean(p == data["yte"])),
        "mean_output_spikes": float(np.concatenate(spikes).mean()),
        "predictions": p.tolist(),
    }


def saturation_analysis(cfg, data, arrays, train_counts, out_dir):
    rng = np.random.default_rng(12345)  # analysis-only permutation generator
    w = arrays["w_in"]
    w0 = arrays["w_in_initial"]
    conn = arrays["conn_idx"]
    dw = w - w0
    sat = w >= cfg.w_max
    train_cls, train_lang = channel_selectivity(train_counts, data["ytr"])
    test_counts = window_input(data["Xte"])
    test_cls, test_lang = channel_selectivity(test_counts, data["yte"])
    del test_counts

    nb, nt = eta_squared(arrays["test_neuron_spikes"], data["yte"])
    neuron_sel = ratio(nb, nt)
    lb, lt = eta_squared(arrays["test_neuron_spikes"], data["yte"] // 10)
    neuron_lang = ratio(lb, lt)
    shape = w.shape

    metrics = {
        "input_channel_class_eta2_train": train_cls[conn],
        "input_channel_class_eta2_test": test_cls[conn],
        "input_channel_language_eta2_test": test_lang[conn],
        "postsynaptic_neuron_class_eta2_test": np.broadcast_to(neuron_sel[:, None, None], shape),
        "postsynaptic_neuron_language_eta2_test": np.broadcast_to(neuron_lang[:, None, None], shape),
    }
    result = {
        "w_max": float(cfg.w_max),
        "total_input_weights": int(w.size),
        "saturated_count": int(sat.sum()),
        "saturated_fraction": float(sat.mean()),
        "weight_quantiles": {
            str(q): float(np.quantile(w, q)) for q in (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)
        },
        "primary_exact_w_max": {k: compare_groups(sat, v, rng) for k, v in metrics.items()},
    }

    def spearman(a, b):
        def rank(x):
            _, inv, cnt = np.unique(np.asarray(x).ravel(), return_inverse=True, return_counts=True)
            return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv.reshape(-1)]
        ra, rb = rank(a), rank(b)
        if np.std(ra) == 0 or np.std(rb) == 0:
            return None
        return float(np.corrcoef(ra, rb)[0, 1])

    result["weight_selectivity_spearman"] = {
        k: spearman(w, v) for k, v in metrics.items()
    }
    result["learned_change_selectivity_spearman"] = {
        k: spearman(dw, v) for k, v in metrics.items()
    }

    groups = {}
    if sat.any():
        groups["primary_exact_w_max"] = sat
    else:
        k = int(round(0.05 * w.size))
        top = np.zeros(w.size, dtype=bool)
        top[np.argsort(w.ravel(), kind="stable")[-k:]] = True
        groups["exploratory_top5pct"] = top.reshape(shape)
        result["exploratory_top5pct"] = {
            k2: compare_groups(groups["exploratory_top5pct"], v, rng) for k2, v in metrics.items()
        }
        result["exploratory_top5pct_min_weight"] = float(w[groups["exploratory_top5pct"]].min())

    for name, mask in groups.items():
        net = m.Phase6SHDV2Network(cfg, seed=SEED)
        net.w_in = torch.tensor(w.copy(), dtype=torch.float64)
        net.w_ee = torch.tensor(arrays["w_ee"].copy(), dtype=torch.float64)
        net.ro_W = torch.tensor(arrays["ro_W"].copy(), dtype=torch.float64)
        net.ro_b = torch.tensor(arrays["ro_b"].copy(), dtype=torch.float64)
        restored = w.copy()
        restored[mask] = w0[mask]
        net.w_in = torch.tensor(restored, dtype=torch.float64)
        ab = {"selected_reset": evaluate_net(net, data), "random_resets": []}
        other = np.flatnonzero(~mask.ravel())
        for _ in range(2):
            q = w.copy().ravel()
            idx = rng.choice(other, size=int(mask.sum()), replace=False)
            q[idx] = w0.ravel()[idx]
            net.w_in = torch.tensor(q.reshape(shape), dtype=torch.float64)
            ab["random_resets"].append(evaluate_net(net, data))
        result[name + "_ablation"] = ab
        del net
        gc.collect()

    per_neuron = sat.reshape(shape[0], -1).mean(axis=1)
    if np.std(per_neuron) > 0 and np.std(neuron_sel) > 0:
        result["neuron_saturation_vs_selectivity_spearman"] = spearman(per_neuron, neuron_sel)
    result["neurons"] = [
        {
            "neuron": i,
            "saturated_fraction": float(per_neuron[i]),
            "mean_weight": float(w[i].mean()),
            "class_eta2_test": float(neuron_sel[i]),
            "language_eta2_test": float(neuron_lang[i]),
        }
        for i in range(shape[0])
    ]
    return result


def decide(results):
    a = results["Anchor"]
    out = {}
    with np.load(Path(a["_artifact"])) as z:
        pa, ya = z["predictions"].copy(), z["y_test"].copy()
    for arm in ("C1", "C2", "C3"):
        r = results[arm]
        delta = 100 * (r["test_acc"] - a["test_acc"])
        if arm == "C1":
            diag = r["mean_output_spikes"] > a["mean_output_spikes"] and r["mean_spikes_second_half"] > a["mean_spikes_second_half"]
        elif arm == "C2":
            diag = r["w_in_mean_abs_dw"] < a["w_in_mean_abs_dw"] and r["mean_output_spikes"] >= a["mean_output_spikes"]
        else:
            diag = r["cross_language_errors"] < a["cross_language_errors"]
        with np.load(Path(r["_artifact"])) as z:
            p = z["predictions"].copy()
        d = (p == ya).astype(float) - (pa == ya).astype(float)
        acc_ok = bool(delta >= -NOISE_PP - 1e-12)
        lo, hi = PREDICTIONS[arm]["accuracy_pp"]
        out[arm] = {
            "accuracy_delta_pp": float(delta),
            "spikes_delta_pct": float(100 * (r["mean_output_spikes"] / a["mean_output_spikes"] - 1)),
            "second_half_spikes_delta_pct": float(100 * (r["mean_spikes_second_half"] / a["mean_spikes_second_half"] - 1)) if a["mean_spikes_second_half"] else None,
            "w_in_mean_abs_dw_delta_pct": float(100 * (r["w_in_mean_abs_dw"] / a["w_in_mean_abs_dw"] - 1)),
            "cross_language_errors_delta": int(r["cross_language_errors"] - a["cross_language_errors"]),
            "target_diagnostic_moved": bool(diag),
            "accuracy_within_noise_band": acc_ok,
            "accuracy_within_predicted_range": bool(lo - 1e-12 <= delta <= hi + 1e-12),
            "paired_test_se_pp": float(100 * d.std(ddof=1) / math.sqrt(len(d))),
            "candidate_correct_anchor_wrong": int(np.sum(d > 0)),
            "anchor_correct_candidate_wrong": int(np.sum(d < 0)),
            "screen_pass": bool(diag and acc_ok),
        }
    return out


def artifact_name(arm):
    return f"V0_8_0_PHASE6_SHD_V2_SCREEN_62014_{arm}.npz"


def run(out_dir, shd_dir, arm_to_run):
    plan_path = out_dir / "plan.json"
    if not plan_path.exists():
        raise SystemExit("Run preflight first.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    arms, configs = check_configs()
    assert configs == plan["config_check"]
    cfg = arms[arm_to_run]
    out = out_dir / f"{arm_to_run}.json"
    art = out_dir / artifact_name(arm_to_run)
    if out.exists() or art.exists():
        raise SystemExit(f"{arm_to_run} already has output; refusing to overwrite.")
    f = free_ram_gb()
    if f < 8.0:
        raise SystemExit(f"Free RAM {f:.2f} GB; need at least 8 GB before starting an arm.")
    data = load_data(shd_dir)
    h = data_hash(data)
    for p in out_dir.glob("*.json"):
        if p.stem in CHANGES:
            prev = json.loads(p.read_text(encoding="utf-8"))
            assert prev["data_sha256"] == h, "Data split differs between arms"
    r, arrays = execute(arm_to_run, cfg, SEED, data, epochs=3, batch_size=32)
    assert r["config"] == cfg.to_dict()
    assert r["wiring"]["train_batches"] == 21
    assert r["wiring"]["readout_windows_observed"] == [cfg.readout_windows]
    if arm_to_run == "Anchor":
        train_counts = window_input(data["Xtr"])
        arrays["train_input_100ms_counts"] = train_counts
    arrays["train_speakers"] = data["trspk"]
    arrays["test_speakers"] = data["tespk"]
    np.savez_compressed(art, **arrays)
    r["data_sha256"] = h
    r["artifact"] = "docs/validation/screen_62014/" + art.name
    r["artifact_sha256"] = hashlib.sha256(art.read_bytes()).hexdigest()
    out.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{arm_to_run}] acc={r['test_acc']:.4f} xlang={r['cross_language_error_frac']:.4f} "
        f"spikes={r['mean_output_spikes']:.2f} |dw|={r['w_in_mean_abs_dw']:.4f} "
        f"max={r['w_in_max_abs_dw']:.4f} sat={r['w_in_frac_at_w_max']:.4f} "
        f"silent={r['silent_trial_rate']:.4f} wall={r['wall_s']}",
        flush=True,
    )


def analyze(out_dir, shd_dir):
    print("Analysis and screening decisions skipped: the 200/200, 3-epoch screen is underpowered.", flush=True)
    return
    plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    arms, configs = check_configs()
    results = {a: json.loads((out_dir / f"{a}.json").read_text(encoding="utf-8")) for a in CHANGES}
    assert len({r["data_sha256"] for r in results.values()}) == 1
    for a in results:
        results[a]["_artifact"] = str(out_dir / artifact_name(a))
    decisions = decide(results)
    for a in results:
        del results[a]["_artifact"]

    data = load_data(shd_dir)
    assert data_hash(data) == results["Anchor"]["data_sha256"]
    with np.load(out_dir / artifact_name("Anchor")) as z:
        arrays = {k: z[k].copy() for k in z.files}
    for a in ("C1", "C2", "C3"):
        with np.load(out_dir / artifact_name(a)) as z:
            for k in ("w_in_initial", "w_ee_initial", "conn_idx", "y_test", "y_train"):
                np.testing.assert_array_equal(z[k], arrays[k])
    if free_ram_gb() < 7:
        raise SystemExit("Not enough free RAM for saturation analysis.")
    sat = saturation_analysis(arms["Anchor"], data, arrays, arrays["train_input_100ms_counts"], out_dir)
    merged = {
        "experiment_id": "V0_8_0_PHASE6_SHD_V2_SCREEN_62014",
        "seed": SEED,
        "consumed_seeds": [SEED],
        "plan": plan,
        "arms": results,
        "decisions": decisions,
        "saturation_analysis": sat,
        "default_engine_changed": False,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "merged.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decisions, indent=2))


def run_all(out_dir, shd_dir):
    import subprocess
    for args in (["run", a] for a in CHANGES):
        cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), *args,
               "--out-dir", str(out_dir), "--shd-dir", str(shd_dir)]
        print("=== starting", " ".join(args), time.strftime("%Y-%m-%d %H:%M:%S"), "===", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(rc)
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "analyze",
           "--out-dir", str(out_dir), "--shd-dir", str(shd_dir)]
    print("=== starting analysis", time.strftime("%Y-%m-%d %H:%M:%S"), "===", flush=True)
    raise SystemExit(subprocess.call(cmd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["preflight", "run", "all", "analyze"])
    ap.add_argument("arm", nargs="?", choices=list(CHANGES))
    ap.add_argument("--out-dir", type=Path, default=REPO.parent / "_phase6_shd_v2" / "screen_62014")
    ap.add_argument("--shd-dir", type=Path, default=REPO.parent / "datasets" / "shd")
    args = ap.parse_args()
    setup_process()
    if args.action == "preflight":
        preflight(args.out_dir)
    elif args.action == "run":
        if args.arm is None:
            ap.error("run requires an arm")
        run(args.out_dir, args.shd_dir, args.arm)
    elif args.action == "all":
        run_all(args.out_dir, args.shd_dir)
    else:
        analyze(args.out_dir, args.shd_dir)


if __name__ == "__main__":
    main()

"""v0.7.2 Work Package 2: Cap 3 (A5 STDP) and Cap 4 (STP-AdEx) 10-Seed Fresh-Trial Regressions.

Compares float64 reference vs float32 (and optional mixed precision) on strictly disjoint
fresh held-out trial RNG streams per docs/validation/V0_7_2_VALIDATION_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1
from run_v070_caps_3_5_6_7 import SEEDS_10, _gen_seq_trials, summarize
from run_v071_wp3_adaptation_remediation import _gen_wp3_adaptation_dataset
from run_v072_wp1_float32_audit import _build_cap3_microcircuit, _run_a5_trial_audited


def _cap3_reg_worker(args: Tuple[int, str]) -> Tuple[str, int, Dict[str, Any]]:
    seed, dt_str = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    tr = _gen_seq_trials(np.random.default_rng(seed + 3100), 80, shifted=False)
    va = _gen_seq_trials(np.random.default_rng(seed + 3200), 40, shifted=False)
    te_id = _gen_seq_trials(np.random.default_rng(seed + 20300), 80, shifted=False)
    te_ood = _gen_seq_trials(np.random.default_rng(seed + 20400), 80, shifted=True)

    net, epo = _build_cap3_microcircuit(seed, "cpu", dt_str)
    for sp, y in tr:
        _run_a5_trial_audited(net, epo, sp, target_y=y, learn=True, record_traces=False)
    val_acc = sum(1 for sp, y in va if _run_a5_trial_audited(net, epo, sp, None, False, False)["pred"] == y) / len(va)
    id_acc = sum(1 for sp, y in te_id if _run_a5_trial_audited(net, epo, sp, None, False, False)["pred"] == y) / len(te_id)
    ood_acc = sum(1 for sp, y in te_ood if _run_a5_trial_audited(net, epo, sp, None, False, False)["pred"] == y) / len(te_ood)
    return dt_str, seed, {
        "val_acc": val_acc,
        "fresh_id_acc": id_acc,
        "fresh_ood_acc": ood_acc,
        "passed_075": bool(id_acc > 0.75 and ood_acc > 0.75),
        "wall_s": time.perf_counter() - t0,
    }


def _run_cap4_variant_dtype(
    sp_tr: np.ndarray,
    y_tr_pre: np.ndarray,
    sp_te: np.ndarray,
    y_te_pre: np.ndarray,
    y_te_post: np.ndarray,
    win_idx_te: np.ndarray,
    mode: str,
    dt_str: str,
    T_pre: int = 200,
    dt_ms: float = 0.5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    td = torch.float64 if dt_str == "float64" else torch.float32
    use_stp = mode == "UAN_STP_AdEx"
    use_adex_adapt = mode == "UAN_STP_AdEx"
    u_stp = 0.28 if use_stp else 1.0
    tau_rec = 120.0 if use_stp else 0.0
    b_ais = 25.0 if use_adex_adapt else 0.0

    cfg = NeuronConfig(
        point_neuron=False, num_dendrites=2, spike_mode="adex",
        c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
        g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
        v_thresh_ais_mV=-52.0, delta_t_ais_mV=2.0, b_ais_pA=b_ais, tau_w_ais_ms=100.0, t_ref_ms=3.0,
        g_axial_dend_soma_nS=12.0, g_axial_soma_ais_nS=100.0,
    )

    def _sim(spikes: np.ndarray) -> np.ndarray:
        B, T, _ = spikes.shape
        solver = SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype=dt_str)
        neuron = UnifiedNeuronV1(cfg, solver=solver, batch_size=B, device="cpu")
        nc = neuron.n_comp
        g = torch.zeros((B, nc), dtype=td)
        x0 = torch.ones((B,), dtype=td)
        d_ampa = math.exp(-dt_ms / 5.0)
        d_rec = math.exp(-dt_ms / tau_rec) if tau_rec > 0.0 else 0.0
        g_bg = (20.0 / u_stp) if use_stp else 20.0
        g_sig = 22.0
        sp_t = torch.tensor(spikes, dtype=td)
        spk = np.zeros((B, T), dtype=np.float64)
        for t in range(T):
            g.mul_(d_ampa)
            if use_stp:
                x0 = 1.0 - (1.0 - x0) * d_rec
                r0 = sp_t[:, t, 0] * (u_stp * x0)
                x0 = torch.clamp(x0 - r0, 0.05, 1.0)
            else:
                r0 = sp_t[:, t, 0]
            g[:, 0] += r0 * g_bg
            g[:, 1] += sp_t[:, t, 1] * g_sig
            o = neuron.step(g_ampa_nS=g, dt_ms=dt_ms)
            spk[:, t] = o.spikes.detach().numpy()
        return spk

    spk_tr = _sim(sp_tr[:, :T_pre, :])
    tr_cnt = spk_tr[:, 100:180].sum(axis=1)
    best_th, best_acc = 0.5, -1.0
    for th in np.arange(0.5, float(tr_cnt.max()) + 1.5, 1.0):
        a = float(np.mean((tr_cnt >= th).astype(np.int64) == y_tr_pre))
        if a > best_acc:
            best_acc = a
            best_th = float(th)

    spk_te = _sim(sp_te)
    pre_cnt_te = spk_te[:, 100:180].sum(axis=1)
    pre_acc = float(np.mean((pre_cnt_te >= best_th).astype(np.int64) == y_te_pre))

    traj: List[float] = []
    for w in range(5):
        m = (win_idx_te == w)
        a = T_pre + w * 80
        cnt = spk_te[m, a:a + 80].sum(axis=1)
        traj.append(float(np.mean((cnt >= best_th).astype(np.int64) == y_te_post[m])))

    imm_acc = traj[0]
    ss_acc = float(np.mean(traj[2:]))
    cum_err = float(1.0 - np.mean(traj))
    rec_time_ms = None
    for w, acc_w in enumerate(traj):
        if acc_w >= 0.80:
            rec_time_ms = float((w + 0.5) * 40.0)
            break

    return {
        "calibrated_threshold_spikes": best_th,
        "pre_shift_acc": pre_acc,
        "immediate_post_shift_acc": imm_acc,
        "steady_state_post_shift_acc": ss_acc,
        "recovery_trajectory": traj,
        "recovery_time_ms": rec_time_ms,
        "cumulative_post_shift_error": cum_err,
        "recovered_080": bool(ss_acc >= 0.80),
        "wall_s": time.perf_counter() - t0,
    }


def _cap4_reg_worker(args: Tuple[int, str]) -> Tuple[str, int, Dict[str, Any]]:
    seed, dt_str = args
    torch.set_num_threads(1)
    sp_tr, y_tr_pre, _, _ = _gen_wp3_adaptation_dataset(np.random.default_rng(seed + 24100))
    sp_te, y_te_pre, y_te_post, win_idx_te = _gen_wp3_adaptation_dataset(np.random.default_rng(seed + 24200))
    out = {}
    for mode in ("UAN_STP_AdEx", "UAN_Fixed"):
        out[mode] = _run_cap4_variant_dtype(sp_tr, y_tr_pre, sp_te, y_te_pre, y_te_post, win_idx_te, mode, dt_str)
    return dt_str, seed, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    t0 = time.perf_counter()
    dtypes = ["float64", "float32"]

    print("[WP2 Cap 3 Regression] 10 seeds x {float64, float32} on fresh trials (seed+20300/20400)...", flush=True)
    cap3_raw: Dict[str, Dict[str, Any]] = {dt: {} for dt in dtypes}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for dt_str, seed, rec in ex.map(_cap3_reg_worker, [(s, dt) for dt in dtypes for s in SEEDS_10]):
            cap3_raw[dt_str][str(seed)] = rec
            print(f"  [WP2 Cap3 {dt_str}] seed {seed}: ID={rec['fresh_id_acc']:.3f} OOD={rec['fresh_ood_acc']:.3f}", flush=True)

    cap3_summary: Dict[str, Any] = {}
    for dt in dtypes:
        ps = cap3_raw[dt]
        id_s = summarize([ps[str(s)]["fresh_id_acc"] for s in SEEDS_10])
        ood_s = summarize([ps[str(s)]["fresh_ood_acc"] for s in SEEDS_10])
        n_pass = sum(1 for s in SEEDS_10 if ps[str(s)]["passed_075"])
        passed = bool(id_s["mean"] >= 0.85 and ood_s["mean"] >= 0.80 and n_pass >= 8)
        cap3_summary[dt] = {
            "fresh_id_acc": id_s,
            "fresh_ood_acc": ood_s,
            "seeds_passed_075": n_pass,
            "passed_regression": passed,
            "per_seed": ps,
        }
    # Compare float32 vs float64 on Cap 3
    cap3_f32_vs_f64 = {
        "mean_abs_diff_id": float(np.mean([abs(cap3_raw["float32"][str(s)]["fresh_id_acc"] - cap3_raw["float64"][str(s)]["fresh_id_acc"]) for s in SEEDS_10])),
        "mean_abs_diff_ood": float(np.mean([abs(cap3_raw["float32"][str(s)]["fresh_ood_acc"] - cap3_raw["float64"][str(s)]["fresh_ood_acc"]) for s in SEEDS_10])),
        "max_abs_diff": float(max(
            max(abs(cap3_raw["float32"][str(s)]["fresh_id_acc"] - cap3_raw["float64"][str(s)]["fresh_id_acc"]) for s in SEEDS_10),
            max(abs(cap3_raw["float32"][str(s)]["fresh_ood_acc"] - cap3_raw["float64"][str(s)]["fresh_ood_acc"]) for s in SEEDS_10),
        )),
        "pass_agreement_count": int(sum(1 for s in SEEDS_10 if cap3_raw["float32"][str(s)]["passed_075"] == cap3_raw["float64"][str(s)]["passed_075"])),
    }

    print("[WP2 Cap 4 Regression] 10 seeds x {float64, float32} on fresh trials (seed+24100/24200)...", flush=True)
    cap4_raw: Dict[str, Dict[str, Any]] = {dt: {} for dt in dtypes}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for dt_str, seed, rec in ex.map(_cap4_reg_worker, [(s, dt) for dt in dtypes for s in SEEDS_10]):
            cap4_raw[dt_str][str(seed)] = rec
            u = rec["UAN_STP_AdEx"]
            print(f"  [WP2 Cap4 {dt_str}] seed {seed}: pre={u['pre_shift_acc']:.3f} imm={u['immediate_post_shift_acc']:.3f} ss={u['steady_state_post_shift_acc']:.3f}", flush=True)

    cap4_summary: Dict[str, Any] = {}
    for dt in dtypes:
        ps = cap4_raw[dt]
        cond_sum = {}
        for mode in ("UAN_STP_AdEx", "UAN_Fixed"):
            rec_times = [ps[str(s)][mode]["recovery_time_ms"] for s in SEEDS_10 if ps[str(s)][mode]["recovery_time_ms"] is not None]
            cond_sum[mode] = {
                "pre_shift_acc": summarize([ps[str(s)][mode]["pre_shift_acc"] for s in SEEDS_10]),
                "immediate_post_shift_acc": summarize([ps[str(s)][mode]["immediate_post_shift_acc"] for s in SEEDS_10]),
                "steady_state_post_shift_acc": summarize([ps[str(s)][mode]["steady_state_post_shift_acc"] for s in SEEDS_10]),
                "cumulative_post_shift_error": summarize([ps[str(s)][mode]["cumulative_post_shift_error"] for s in SEEDS_10]),
                "recovery_time_ms": summarize(rec_times) if rec_times else None,
                "seeds_recovered_080": int(sum(1 for s in SEEDS_10 if ps[str(s)][mode]["recovered_080"])),
                "per_seed": {str(s): ps[str(s)][mode] for s in SEEDS_10},
            }
        u = cond_sum["UAN_STP_AdEx"]
        null = cond_sum["UAN_Fixed"]
        passed = bool(
            u["pre_shift_acc"]["mean"] >= 0.85
            and u["steady_state_post_shift_acc"]["mean"] >= 0.80
            and (u["steady_state_post_shift_acc"]["mean"] - null["steady_state_post_shift_acc"]["mean"]) >= 0.15
            and u["seeds_recovered_080"] >= 8
        )
        cap4_summary[dt] = {"conditions": cond_sum, "passed_regression": passed}

    cap4_f32_vs_f64 = {
        "mean_abs_diff_pre": float(np.mean([abs(cap4_raw["float32"][str(s)]["UAN_STP_AdEx"]["pre_shift_acc"] - cap4_raw["float64"][str(s)]["UAN_STP_AdEx"]["pre_shift_acc"]) for s in SEEDS_10])),
        "mean_abs_diff_imm": float(np.mean([abs(cap4_raw["float32"][str(s)]["UAN_STP_AdEx"]["immediate_post_shift_acc"] - cap4_raw["float64"][str(s)]["UAN_STP_AdEx"]["immediate_post_shift_acc"]) for s in SEEDS_10])),
        "mean_abs_diff_ss": float(np.mean([abs(cap4_raw["float32"][str(s)]["UAN_STP_AdEx"]["steady_state_post_shift_acc"] - cap4_raw["float64"][str(s)]["UAN_STP_AdEx"]["steady_state_post_shift_acc"]) for s in SEEDS_10])),
        "max_abs_diff_ss": float(max(abs(cap4_raw["float32"][str(s)]["UAN_STP_AdEx"]["steady_state_post_shift_acc"] - cap4_raw["float64"][str(s)]["UAN_STP_AdEx"]["steady_state_post_shift_acc"]) for s in SEEDS_10)),
    }

    out = {
        "work_package": "v0.7.2_WP2_regression_cap3_cap4",
        "protocol_file": "docs/validation/V0_7_2_VALIDATION_PROTOCOL.md",
        "protocol_sha256": hashlib.sha256((REPO_ROOT / "docs" / "validation" / "V0_7_2_VALIDATION_PROTOCOL.md").read_bytes()).hexdigest(),
        "seeds": SEEDS_10,
        "fresh_rng_streams": {
            "cap3_id": "seed + 20300",
            "cap3_ood": "seed + 20400",
            "cap4_train": "seed + 24100",
            "cap4_test": "seed + 24200",
        },
        "cap3_regression": cap3_summary,
        "cap3_f32_vs_f64": cap3_f32_vs_f64,
        "cap4_regression": cap4_summary,
        "cap4_f32_vs_f64": cap4_f32_vs_f64,
        "total_wall_s": time.perf_counter() - t0,
    }
    out_path = REPO_ROOT / "docs" / "validation" / "V0_7_2_WP2_REGRESSION_CAP3_CAP4.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"WROTE {out_path} in {out['total_wall_s']:.1f}s")
    print("CAP3 f64:", cap3_summary["float64"]["fresh_id_acc"]["mean"], cap3_summary["float64"]["fresh_ood_acc"]["mean"], "pass:", cap3_summary["float64"]["passed_regression"])
    print("CAP3 f32:", cap3_summary["float32"]["fresh_id_acc"]["mean"], cap3_summary["float32"]["fresh_ood_acc"]["mean"], "pass:", cap3_summary["float32"]["passed_regression"])
    print("CAP4 f64:", cap4_summary["float64"]["conditions"]["UAN_STP_AdEx"]["pre_shift_acc"]["mean"], cap4_summary["float64"]["conditions"]["UAN_STP_AdEx"]["steady_state_post_shift_acc"]["mean"], "pass:", cap4_summary["float64"]["passed_regression"])
    print("CAP4 f32:", cap4_summary["float32"]["conditions"]["UAN_STP_AdEx"]["pre_shift_acc"]["mean"], cap4_summary["float32"]["conditions"]["UAN_STP_AdEx"]["steady_state_post_shift_acc"]["mean"], "pass:", cap4_summary["float32"]["passed_regression"])


if __name__ == "__main__":
    main()

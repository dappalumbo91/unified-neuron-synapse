"""v0.6.1 Task 2: Train-Only K2 Calibration (55 Training Donors Only) & Spatially Segregated Dendritic Test.

Data-integrity rules enforced:
- Uses the exact same pinned 259-cell / 67-donor cohort and exact same 55-train / 12-prior-holdout split.
- ALL diagnosis, hyperparameter search, and 5-fold donor-grouped CV run STRICTLY on the 55 training donors (207 cells).
- NEVER uses the 12 previously observed donors to select parameters or choose between K2 variants.
- Preserves v0.6.0 Gate A reports, profiles, and ledger records untouched.
- Any re-check on the 12 previously observed donors is explicitly labeled `previously_observed_diagnostic`
  (NEVER 'untouched test' or 'confirmatory test').
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_gate_a_correspondence as ga  # noqa: E402
from unified_neuron_synapse.config import NeuronConfig, SolverConfig  # noqa: E402
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1  # noqa: E402


def composite_cv_loss_v061(m: Dict[str, Any]) -> float:
    """Corrected v0.6.1 CV loss that NEVER rewards silencing the AIS.

    In v0.6.0, finite isi_adapt_ratio_mae could add up to +7.5 (1.5 * 5.0), while
    N/A (AIS under-fired / silent) only added +5.0, actively selecting silent K2 configs.
    In v0.6.1, N/A adaptation incurs +15.0 (strictly worse than max finite penalty +7.5).
    """
    loss = float(m["fi_mae_hz"]) + 0.02 * float(m["rheobase_mae_pA"])
    if m["isi_adapt_ratio_mae"] is not None:
        loss += 1.5 * min(float(m["isi_adapt_ratio_mae"]), 5.0)
    else:
        loss += 15.0
    return loss


def _score_subset(
    cells: List[Dict[str, Any]],
    indices: List[int],
    pred_rates: np.ndarray,
    spike_lists: List[List[float]],
    cell_slices: List[Tuple[int, int]],
) -> Dict[str, Any]:
    all_abs_err: List[float] = []
    all_sq_err: List[float] = []
    rheo_errs: List[float] = []
    slope_errs: List[float] = []
    adapt_ratio_errs: List[float] = []
    adapt_mean_errs: List[float] = []
    donor_err_map: Dict[str, List[float]] = {}
    subtype_err_map: Dict[str, List[float]] = {}
    n_sweeps_ge3 = 0
    total_sweeps = 0
    pred_rate_vals: List[float] = []

    for ci in indices:
        c = cells[ci]
        s0, s1 = cell_slices[ci]
        obs = np.asarray(c["rates"], dtype=np.float64)
        pred = pred_rates[s0:s1]
        pred_rate_vals.extend(pred.tolist())
        total_sweeps += (s1 - s0)
        errs = np.abs(pred - obs)
        all_abs_err.extend(errs.tolist())
        all_sq_err.extend(((pred - obs) ** 2).tolist())
        donor_err_map.setdefault(c["donor_name"], []).extend(errs.tolist())
        subtype_err_map.setdefault(c["subclass"], []).extend(errs.tolist())

        obs_pos = [a for a, r in zip(c["amps"], obs) if r > 0.0]
        pred_pos = [a for a, r in zip(c["amps"], pred) if r > 0.0]
        obs_rh = min(obs_pos) if obs_pos else max(c["amps"]) + 40.0
        pred_rh = min(pred_pos) if pred_pos else max(c["amps"]) + 40.0
        rheo_errs.append(abs(pred_rh - obs_rh))

        if len(c["amps"]) >= 2:
            obs_sl = float(np.polyfit(c["amps"], obs, 1)[0])
            pred_sl = float(np.polyfit(c["amps"], pred, 1)[0])
            slope_errs.append(abs(pred_sl - obs_sl))

        best_ar, best_am = None, None
        for idx in range(s1 - 1, s0 - 1, -1):
            if len(spike_lists[idx]) >= 3:
                n_sweeps_ge3 += 1
                if best_ar is None:
                    best_ar, best_am = ga.compute_adaptation_from_spikes(spike_lists[idx])
        if best_ar is not None and c["isi_adapt_ratio"] is not None:
            adapt_ratio_errs.append(abs(best_ar - c["isi_adapt_ratio"]))
        if best_am is not None and c["adapt_mean"] is not None:
            adapt_mean_errs.append(abs(best_am - c["adapt_mean"]))

    donor_maes = [float(np.mean(v)) for v in donor_err_map.values()]
    subtype_maes = {k: float(np.mean(v)) for k, v in subtype_err_map.items()}
    return {
        "fi_mae_hz": float(np.mean(all_abs_err)),
        "fi_rmse_hz": float(math.sqrt(np.mean(all_sq_err))),
        "rheobase_mae_pA": float(np.mean(rheo_errs)),
        "fi_slope_mae_hz_per_pA": float(np.mean(slope_errs)) if slope_errs else None,
        "isi_adapt_ratio_mae": float(np.mean(adapt_ratio_errs)) if adapt_ratio_errs else None,
        "adapt_mean_mae": float(np.mean(adapt_mean_errs)) if adapt_mean_errs else None,
        "n_cells_with_adapt": len(adapt_ratio_errs),
        "frac_sweeps_ge3_spikes": float(n_sweeps_ge3 / max(1, total_sweeps)),
        "mean_pred_rate_hz": float(np.mean(pred_rate_vals)),
        "donor_mae_mean_hz": float(np.mean(donor_maes)),
        "donor_mae_sd_hz": float(np.std(donor_maes, ddof=1)) if len(donor_maes) > 1 else 0.0,
        "subtype_mae_hz": subtype_maes,
    }


def _eval_candidate_worker(args: Tuple[str, Dict[str, float], List[Dict[str, Any]], List[List[int]]]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    torch.set_num_threads(1)
    fam, hp, train_cells, val_fold_indices = args
    bp, amps, cell_slices = ga.build_batch_params(fam, train_cells, hp)
    pred_rates, spike_lists = ga.simulate_batch_canonical(fam, bp, amps)
    fold_metrics = []
    for val_idx in val_fold_indices:
        m = _score_subset(train_cells, val_idx, pred_rates, spike_lists, cell_slices)
        m["cv_loss_v061"] = composite_cv_loss_v061(m)
        fold_metrics.append(m)
    ar_vals = [f["isi_adapt_ratio_mae"] for f in fold_metrics if f["isi_adapt_ratio_mae"] is not None]
    am_vals = [f["adapt_mean_mae"] for f in fold_metrics if f["adapt_mean_mae"] is not None]
    agg = {
        "cv_loss_v061": float(np.mean([f["cv_loss_v061"] for f in fold_metrics])),
        "fi_mae_hz": float(np.mean([f["fi_mae_hz"] for f in fold_metrics])),
        "fi_rmse_hz": float(np.mean([f["fi_rmse_hz"] for f in fold_metrics])),
        "rheobase_mae_pA": float(np.mean([f["rheobase_mae_pA"] for f in fold_metrics])),
        "isi_adapt_ratio_mae": float(np.mean(ar_vals)) if len(ar_vals) == 5 else None,
        "adapt_mean_mae": float(np.mean(am_vals)) if len(am_vals) == 5 else None,
        "folds_with_adapt": len(ar_vals),
        "frac_sweeps_ge3_spikes": float(np.mean([f["frac_sweeps_ge3_spikes"] for f in fold_metrics])),
        "mean_pred_rate_hz": float(np.mean([f["mean_pred_rate_hz"] for f in fold_metrics])),
    }
    return hp, agg


def run_spatially_segregated_dendritic_test(k2_hp: Dict[str, float], p0_hp: Dict[str, float]) -> Dict[str, Any]:
    solver = SolverConfig(dt_ms=0.1, adex_substeps=8, dtype="float64")
    g_in, c_eff = 8.96, 177.6
    v_rest, v_th_base, v_rs = -72.3, -37.4, -50.0
    c_list, g_list = ga._build_k2_passive(g_in, c_eff, float(k2_hp["g_ds"]), float(k2_hp["g_sa"]))

    k2_cfg = NeuronConfig(
        num_dendrites=2, point_neuron=False, spike_mode="adex",
        c_dend_pF=c_list[0], c_soma_pF=c_list[2], c_ais_pF=c_list[3],
        g_leak_dend_nS=g_list[0], g_leak_soma_nS=g_list[2], g_leak_ais_nS=g_list[3],
        e_leak_mV=v_rest,
        g_axial_dend_soma_nS=float(k2_hp["g_ds"]),
        g_axial_soma_ais_nS=float(k2_hp["g_sa"]),
        v_thresh_ais_mV=v_th_base + float(k2_hp["v_thresh_offset"]),
        delta_t_ais_mV=float(k2_hp["delta_t"]),
        v_reset_ais_mV=v_rs,
        t_ref_ms=float(k2_hp["t_ref"]),
        a_ais_nS=float(k2_hp["a_ais"]),
        b_ais_pA=float(k2_hp["b_ais"]),
        tau_w_ais_ms=float(k2_hp["tau_w"]),
    )
    p0_cfg = NeuronConfig(
        num_dendrites=0, point_neuron=True, spike_mode="adex",
        c_soma_pF=c_eff, g_leak_soma_nS=g_in, e_leak_mV=v_rest,
        v_thresh_ais_mV=v_th_base + float(p0_hp["v_thresh_offset"]),
        delta_t_ais_mV=float(p0_hp["delta_t"]),
        v_reset_ais_mV=v_rs,
        t_ref_ms=float(p0_hp["t_ref"]),
        a_ais_nS=float(p0_hp["a_ais"]),
        b_ais_pA=float(p0_hp["b_ais"]),
        tau_w_ais_ms=float(p0_hp["tau_w"]),
    )

    def _sim(cfg: NeuronConfig, g_ampa_vec: List[float], g_nmda_vec: List[float], g_gaba_vec: List[float], dur_ms: float = 80.0):
        n = UnifiedNeuronV1(cfg, solver, batch_size=1, device="cpu")
        ga_t = torch.tensor([g_ampa_vec], dtype=torch.float64)
        gn_t = torch.tensor([g_nmda_vec], dtype=torch.float64)
        gg_t = torch.tensor([g_gaba_vec], dtype=torch.float64)
        zero = torch.zeros_like(ga_t)
        v_soma_max = -1e9
        spikes = 0
        steps = int(round(dur_ms / solver.dt_ms))
        for st in range(steps):
            t = st * solver.dt_ms
            active = 10.0 <= t < 50.0
            out = n.step(
                g_ampa_nS=ga_t if active else zero,
                g_nmda_nS=gn_t if active else zero,
                g_gaba_a_nS=gg_t if active else zero,
                dt_ms=solver.dt_ms,
                adex_enabled=True,
            )
            vs = float(out.v_mV[0, n.soma_idx].item())
            if vs > v_soma_max:
                v_soma_max = vs
            if bool(out.spikes[0].item()):
                spikes += 1
        return {"v_soma_peak_mV": v_soma_max, "depol_mV": v_soma_max - v_rest, "spikes": spikes}

    k2_clust = _sim(k2_cfg, [6.0, 0.0, 0.0, 0.0], [18.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    k2_dist = _sim(k2_cfg, [3.0, 3.0, 0.0, 0.0], [9.0, 9.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    p0_clust = _sim(p0_cfg, [6.0], [18.0], [0.0])
    p0_dist = _sim(p0_cfg, [6.0], [18.0], [0.0])

    k2_on = _sim(k2_cfg, [14.0, 0.0, 0.0, 0.0], [14.0, 0.0, 0.0, 0.0], [30.0, 0.0, 0.0, 0.0])
    k2_off = _sim(k2_cfg, [14.0, 0.0, 0.0, 0.0], [14.0, 0.0, 0.0, 0.0], [0.0, 30.0, 0.0, 0.0])
    p0_on = _sim(p0_cfg, [14.0], [14.0], [30.0])
    p0_off = _sim(p0_cfg, [14.0], [14.0], [30.0])

    return {
        "test_a_clustered_vs_distributed_nmda_ampa": {
            "k2_clustered": k2_clust,
            "k2_distributed": k2_dist,
            "k2_peak_diff_mV": k2_clust["v_soma_peak_mV"] - k2_dist["v_soma_peak_mV"],
            "p0_clustered": p0_clust,
            "p0_distributed": p0_dist,
            "p0_peak_diff_mV": p0_clust["v_soma_peak_mV"] - p0_dist["v_soma_peak_mV"],
        },
        "test_b_on_branch_vs_off_branch_shunting": {
            "k2_on_branch": k2_on,
            "k2_off_branch": k2_off,
            "k2_shunting_selectivity_mV": k2_off["v_soma_peak_mV"] - k2_on["v_soma_peak_mV"],
            "k2_spike_diff": k2_off["spikes"] - k2_on["spikes"],
            "p0_on_branch": p0_on,
            "p0_off_branch": p0_off,
            "p0_shunting_selectivity_mV": p0_off["v_soma_peak_mV"] - p0_on["v_soma_peak_mV"],
            "p0_spike_diff": p0_off["spikes"] - p0_on["spikes"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    data_dir = Path(os.environ.get(
        "UAN_DALLEY_DATA_DIR",
        "I:/Human_Cortical_Microcircuit_Research/data/dalley2026_patchseq/human_patchseq_excitatory",
    ))
    workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    print(f"[v0.6.1 K2 Calibration] Running strictly on 55 training donors (CPU float64, workers={workers})...", flush=True)

    df = ga.load_gate4_cohort(data_dir)
    train_df, prior_holdout_df, split_meta = ga.make_deterministic_donor_split(df)
    assert split_meta["donor_overlap_count"] == 0
    assert split_meta["train_donors_count"] == 55
    assert split_meta["test_donors_count"] == 12
    train_cells = ga.extract_sweeps(train_df)
    prior_holdout_cells = ga.extract_sweeps(prior_holdout_df)

    v060_prof = json.loads((REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_gate_a_v0.6.0.json").read_text())
    p0_hp = v060_prof["selected_model_hyperparameters"]["P0_AdEx"]
    k2_v060_hp = v060_prof["selected_model_hyperparameters"]["K2_Compartmental_AdEx"]

    gkf = GroupKFold(n_splits=5)
    donors = np.array([c["donor_name"] for c in train_cells])
    val_fold_indices = [val_idx.tolist() for _, val_idx in gkf.split(train_cells, groups=donors)]

    _, p0_cv = _eval_candidate_worker(("P0_AdEx", p0_hp, train_cells, val_fold_indices))
    _, k2_v060_cv = _eval_candidate_worker(("K2_Compartmental_AdEx", k2_v060_hp, train_cells, val_fold_indices))
    print(f"  [55-donor CV] P0_AdEx_v060  : loss={p0_cv['cv_loss_v061']:.3f} | fi_mae={p0_cv['fi_mae_hz']:.3f} | rheo={p0_cv['rheobase_mae_pA']:.1f} | ar={p0_cv['isi_adapt_ratio_mae']} | am={p0_cv['adapt_mean_mae']} | frac>=3={p0_cv['frac_sweeps_ge3_spikes']:.3f}", flush=True)
    print(f"  [55-donor CV] K2_v060       : loss={k2_v060_cv['cv_loss_v061']:.3f} | fi_mae={k2_v060_cv['fi_mae_hz']:.3f} | rheo={k2_v060_cv['rheobase_mae_pA']:.1f} | ar={k2_v060_cv['isi_adapt_ratio_mae']} | am={k2_v060_cv['adapt_mean_mae']} | frac>=3={k2_v060_cv['frac_sweeps_ge3_spikes']:.3f}", flush=True)

    k2_grid = [
        {"v_thresh_offset": vo, "delta_t": 2.5, "a_ais": a, "b_ais": b, "tau_w": 200.0, "t_ref": 2.0, "g_ds": 12.0, "g_sa": gsa}
        for vo in (-4.0, -2.5, -1.0)
        for a in (0.0, 0.25)
        for b in (10.0, 20.0, 30.0)
        for gsa in (60.0, 100.0)
    ]
    print(f"  Searching {len(k2_grid)} K2 candidates strictly inside 55 training donors...", flush=True)
    tasks = [("K2_Compartmental_AdEx", hp, train_cells, val_fold_indices) for hp in k2_grid]
    leaderboard = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for hp, cv_m in ex.map(_eval_candidate_worker, tasks):
            leaderboard.append({"hp": hp, "cv": cv_m})

    leaderboard.sort(key=lambda x: x["cv"]["cv_loss_v061"])
    best_hp = leaderboard[0]["hp"]
    best_cv = leaderboard[0]["cv"]
    print(f"  [55-donor CV] K2_v061_best  : loss={best_cv['cv_loss_v061']:.3f} | fi_mae={best_cv['fi_mae_hz']:.3f} | rheo={best_cv['rheobase_mae_pA']:.1f} | ar={best_cv['isi_adapt_ratio_mae']} | am={best_cv['adapt_mean_mae']} | frac>=3={best_cv['frac_sweeps_ge3_spikes']:.3f}", flush=True)
    print(f"  Selected K2 v0.6.1 hp (train-only): {best_hp}", flush=True)

    # Diagnostic re-check on the 12 previously observed donors (EXPLICITLY LABELED previously_observed_diagnostic!)
    train_subtype_priors = ga.compute_subtype_priors(train_cells)
    def _eval_holdout(fam: str, hp: Dict[str, float], priors=None) -> Dict[str, Any]:
        bp, amps, sl = ga.build_batch_params(fam, prior_holdout_cells, hp, subtype_priors=priors)
        r, st = ga.simulate_batch_canonical(fam, bp, amps)
        return _score_subset(prior_holdout_cells, list(range(len(prior_holdout_cells))), r, st, sl)

    diag_12_p0 = _eval_holdout("P0_AdEx", p0_hp)
    diag_12_k2 = _eval_holdout("K2_Compartmental_AdEx", best_hp)
    diag_12_k2_sub = _eval_holdout("K2_Compartmental_AdEx", best_hp, priors=train_subtype_priors)
    print(f"  [previously_observed_diagnostic 12-donor] K2_v061: fi_mae={diag_12_k2['fi_mae_hz']:.3f} | rheo={diag_12_k2['rheobase_mae_pA']:.1f} | ar={diag_12_k2['isi_adapt_ratio_mae']} | am={diag_12_k2['adapt_mean_mae']} | subtype_fi={diag_12_k2_sub['fi_mae_hz']:.3f}", flush=True)

    dend_test = run_spatially_segregated_dendritic_test(best_hp, p0_hp)
    print(
        f"  [Dendritic Test A] Clustered-Distributed diff: K2={dend_test['test_a_clustered_vs_distributed_nmda_ampa']['k2_peak_diff_mV']:+.3f} mV vs P0={dend_test['test_a_clustered_vs_distributed_nmda_ampa']['p0_peak_diff_mV']:+.3f} mV",
        flush=True,
    )
    print(
        f"  [Dendritic Test B] Off-vs-On branch shunting : K2={dend_test['test_b_on_branch_vs_off_branch_shunting']['k2_shunting_selectivity_mV']:+.3f} mV (spike diff={dend_test['test_b_on_branch_vs_off_branch_shunting']['k2_spike_diff']}) vs P0={dend_test['test_b_on_branch_vs_off_branch_shunting']['p0_shunting_selectivity_mV']:+.3f} mV",
        flush=True,
    )

    profile_payload = {
        "schema_version": "1.0",
        "architecture_version": "v0.6.1",
        "calibration_scope": "55_training_donors_only_5fold_donor_grouped_cv",
        "prior_12_donor_holdout_used_for_selection": False,
        "cohort_split": split_meta,
        "root_causes_fixed": [
            "v0.6.0 composite_cv_loss penalized N/A adaptation by +5.0 vs up to +7.5 for finite adaptation, actively selecting silent K2 configs; v0.6.1 penalizes N/A by +15.0.",
            "In K2 passive partitioning, g_L[ais] is ~0.10*g_in (~1 nS), so v0.6.0 a_ais=2.0 nS, b_ais=70 pA, v_thresh_offset=+2.0 mV, g_sa=30 nS silenced the AIS; train-only CV recalibrated AIS parameters.",
        ],
        "selected_k2_v061_hyperparameters": best_hp,
        "reference_p0_adex_v060_hyperparameters": p0_hp,
        "historical_k2_v060_hyperparameters": k2_v060_hp,
    }
    prof_path = REPO_ROOT / "configs" / "parameter_profiles" / "human_acute_l23_it_k2_calibrated_v0.6.1.json"
    prof_path.write_text(json.dumps(profile_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    report_payload = {
        "version": "v0.6.1",
        "device": "cpu (float64 deterministic, 6 workers)",
        "cohort_split": split_meta,
        "root_cause_diagnosis": profile_payload["root_causes_fixed"],
        "train_only_55_donor_5fold_cv": {
            "P0_AdEx_v060": p0_cv,
            "K2_v060_historical": k2_v060_cv,
            "K2_v061_calibrated": best_cv,
            "selected_k2_v061_hp": best_hp,
            "top_5_k2_candidates": leaderboard[:5],
        },
        "previously_observed_diagnostic_12_donors": {
            "label": "previously_observed_diagnostic",
            "warning": "NOT an untouched independent test; these 12 donors were previously observed in v0.6.0 and informed diagnostic direction. A fresh independent cohort is required for confirmatory validation.",
            "P0_AdEx_v060": diag_12_p0,
            "K2_v061_calibrated_passive_anchored": diag_12_k2,
            "K2_v061_calibrated_subtype_prior": diag_12_k2_sub,
        },
        "spatially_segregated_dendritic_test": dend_test,
        "total_wall_s": time.perf_counter() - t0,
    }
    out_json = REPO_ROOT / "docs" / "validation" / "GATE_A_K2_CALIBRATION_v0.6.1.json"
    out_json.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[v0.6.1 K2 Calibration] Saved {out_json} & {prof_path} in {report_payload['total_wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

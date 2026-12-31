"""Phase 5C.9 WP3b: Three-decoder comparison on Task A after Task B (post-step, revised).

Revised per Damian's 3:12 PM ET review. For each condition and cohort, Task A is evaluated
AFTER Task B on identical held-out Task A examples (same examples before and after B) with:
  (a-i)  Frozen pre-transfer decoder + frozen pre-B normalization, applied to post-B signals.
         For readout features the pre-B EMA normalization state (end of Task A) is applied to
         the post-B RAW features. For stages without EMA normalization this equals (a-ii).
  (a-ii) Frozen pre-transfer decoder on post-B live-normalized features (previous method).
  (b)    Newly fitted diagnostic decoder, fitted on post-B Task A TRAIN trials only.
  (c)    Online network readout on the same post-B held-out Task A TEST trials.
Comparing (a-i) with (a-ii) separates representation change from a numerical scale change
caused by the running-average normalization.

Stages: dendrite, soma, AIS voltage, spike count, spike timing, spike count+timing, readout
features (live-normalized and raw). Diagnostic decoders are fitted on training data only and
are attribution probes, not model improvements. Interpretation rows follow Damian's table and
are diagnostic interpretations, not proof of a biological mechanism. No mechanism changes.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c9_wp1_trace_and_ais import (
    CACHE_DIR,
    CONDITION_ORDER,
    SCRATCH_DIR,
    ci95,
    save_json,
)

STAGE_CACHE_DIR = SCRATCH_DIR / "cache_taska_stages"
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C9_WP3B_THREE_DECODER.json")
EMA_VAR_FLOOR = 1e-4

# (key, label, needs_capture)
STAGES = [
    ("stage3_dendritic_voltage", "dendrite", True),
    ("stage4_somatic_voltage", "soma", True),
    ("stage5_ais_voltage", "AIS_voltage", True),
    ("stage6_output_spike_count", "spike_count", True),
    ("stage7_timing_only", "spike_timing", True),
    ("stage7_output_spike_timing", "spike_count_plus_timing", True),
    ("readout_raw", "readout_features_raw", True),
    ("stage8a_readout_features", "readout_features_live_normalized", False),
]
STAGE_ORDER_EARLIER = {
    "stage3_dendritic_voltage": [],
    "stage4_somatic_voltage": ["stage3_dendritic_voltage"],
    "stage5_ais_voltage": ["stage3_dendritic_voltage", "stage4_somatic_voltage"],
    "stage6_output_spike_count": ["stage3_dendritic_voltage", "stage4_somatic_voltage", "stage5_ais_voltage"],
    "stage7_timing_only": ["stage3_dendritic_voltage", "stage4_somatic_voltage", "stage5_ais_voltage"],
    "stage7_output_spike_timing": ["stage3_dendritic_voltage", "stage4_somatic_voltage", "stage5_ais_voltage"],
    "readout_raw": ["stage3_dendritic_voltage", "stage4_somatic_voltage", "stage5_ais_voltage"],
    "stage8a_readout_features": ["stage3_dendritic_voltage", "stage4_somatic_voltage", "stage5_ais_voltage"],
}

# Descriptive labeling margin (accuracy units). NOT a gate and NOT a threshold change.
LABEL_MARGIN = 0.05

INTERPRETATION_TABLE = [
    {"result": "frozen decoder succeeds after B", "diagnostic_interpretation": "the original mapping remains usable"},
    {"result": "frozen decoder fails, refit succeeds", "diagnostic_interpretation": "information is recoverable through a changed mapping or feature scale"},
    {"result": "both fail at a stage while earlier stages stay decodable", "diagnostic_interpretation": "information may be lost or obscured between those stages"},
    {"result": "diagnostic succeeds but online fails", "diagnostic_interpretation": "the existing learning or retrieval pathway underuses the information"},
    {"result": "neither recovers at any measured stage", "diagnostic_interpretation": "stronger evidence for representational degradation, subject to the tested decoders and measurements"},
]
HEADLINE_READOUT_FEATURE_FINDING = "Task A performance is recoverable after post-B decoder refitting."


def fit_probe(X_tr: np.ndarray, y_tr: np.ndarray, lam: float = 1.0) -> Dict[str, Any]:
    """Fit a standardized linear ridge probe using TRAINING arrays only.

    The returned model carries its own preprocessing (scaler mean/std), which is frozen with it.
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.int64)
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X_tr - mu) / sd
    A = np.hstack([Z, np.ones((Z.shape[0], 1))])
    t = np.where(y_tr == 1, 1.0, -1.0)
    reg = np.eye(A.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 1e-6
    w = np.linalg.solve(A.T @ A + reg, A.T @ t)
    return {"w": w[:-1], "b": float(w[-1]), "mu": mu.reshape(-1), "sd": sd.reshape(-1)}


def probe_acc(model: Dict[str, Any], X: np.ndarray, y: np.ndarray) -> float:
    Z = (np.asarray(X, dtype=np.float64) - model["mu"].reshape(1, -1)) / model["sd"].reshape(1, -1)
    pred = ((Z @ model["w"] + model["b"]) >= 0.0).astype(int)
    return float(np.mean(pred == np.asarray(y, dtype=np.int64)))


def apply_frozen_ema(raw: np.ndarray, mean: np.ndarray, var: np.ndarray, center: bool, scale: bool) -> np.ndarray:
    """Apply a FROZEN EMA normalization state (captured at end of Task A) to raw features."""
    out = np.asarray(raw, dtype=np.float64).copy()
    if center:
        out = out - np.asarray(mean, dtype=np.float64).reshape(1, -1)
    if scale:
        out = out / np.sqrt(np.maximum(np.asarray(var, dtype=np.float64), EMA_VAR_FLOOR)).reshape(1, -1)
    return out


def succeeds(acc_post: float, reference_pre: float, margin: float = LABEL_MARGIN) -> bool:
    return acc_post >= reference_pre - margin


def interpretation_flags(
    a_post: float,
    b_post: float,
    c_post: float,
    a_pre: float,
    b_pre: float,
    earlier_refit_post: Optional[List[float]] = None,
    earlier_refit_pre: Optional[List[float]] = None,
    margin: float = LABEL_MARGIN,
) -> Dict[str, bool]:
    """Damian's interpretation table as non-exclusive diagnostic flags (not conclusions)."""
    a_ok = succeeds(a_post, a_pre, margin)
    b_ok = succeeds(b_post, b_pre, margin)
    flags = {
        "original_mapping_remains_usable": a_ok,
        "recoverable_through_changed_mapping_or_feature_scale": (not a_ok) and b_ok,
        "diagnostic_succeeds_online_underuses": b_ok and (c_post <= b_post - margin),
        "both_fail_at_stage_earlier_stages_decodable": False,
    }
    if (not a_ok) and (not b_ok) and earlier_refit_post is not None and earlier_refit_pre is not None and earlier_refit_post:
        flags["both_fail_at_stage_earlier_stages_decodable"] = any(
            succeeds(p, q, margin) for p, q in zip(earlier_refit_post, earlier_refit_pre)
        )
    return flags


def _summ(vals: List[float]) -> Dict[str, Any]:
    return {"mean": round(float(np.mean(vals)), 4), "ci95": ci95(vals), "per_seed": [round(float(v), 4) for v in vals]}


def _capture(cohort: str, cname: str) -> Optional[Any]:
    p = STAGE_CACHE_DIR / f"{cohort}_{cname}.npz"
    return np.load(p) if p.exists() else None


def _arrays(stage: str, wp1: Any, cap: Optional[Any]) -> Optional[Dict[str, np.ndarray]]:
    if stage == "stage8a_readout_features":
        return {"tr_pre": wp1["a_tr_pre_s8a"], "te_pre": wp1["a_te_pre_s8a"], "tr_post": wp1["a_tr_post_s8a"], "te_post": wp1["a_te_post_s8a"]}
    if cap is None:
        return None
    if stage == "readout_raw":
        return {"tr_pre": cap["a_tr_pre_readout_raw"], "te_pre": cap["a_te_pre_readout_raw"], "tr_post": cap["a_tr_post_readout_raw"], "te_post": cap["a_te_post_readout_raw"]}
    return {"tr_pre": cap[f"a_tr_pre_{stage}"], "te_pre": cap[f"a_te_pre_{stage}"], "tr_post": cap[f"a_tr_post_{stage}"], "te_post": cap[f"a_te_post_{stage}"]}


REPORT_GOAL = "Identify whether the main limitation is signal scaling, representation change, spike coding, or the learned readout, before any intervention is designed."
OPEN_QUESTIONS_FOR_DAMIAN = [
    "What should count as recovery of the frozen decoder under frozen pre-B normalization (compared with its pre-B reference and with the post-B refit)? No numeric threshold is set; the call is left to review.",
    "What refit advantage over the online readout should count as readout underuse (this gap is separate from behavioral retention)? No numeric threshold is set; the call is left to review.",
    "Should the earlier descriptive per-seed interpretation flags, which use a 0.05 accuracy margin, be kept, changed, or dropped? They are not gates and are not used to assign status in the per-condition diagnosis.",
]


def _brief(v: Any) -> Any:
    if isinstance(v, dict) and "mean" in v:
        return {"mean": v["mean"], "ci95": v.get("ci95")}
    return "pending_capture"


def condition_explanation_diagnosis(stages_out: Dict[str, Any]) -> Dict[str, Any]:
    """Per-condition comparison of three non-exclusive explanations; no automatic thresholding."""
    comparisons: Dict[str, Any] = {}
    missing: List[str] = []
    for stage, s in stages_out.items():
        label = s.get("label", stage)
        if s.get("status") == "pending_capture":
            missing.append(label)
            comparisons[stage] = {"label": label, "status": "pending_capture"}
            continue
        ai = s.get("a_i_frozen_decoder_frozen_pre_B_normalization_on_post_B")
        if not isinstance(ai, dict) and label not in missing:
            missing.append(label)
        comparisons[stage] = {
            "label": label,
            "pre_B_reference_frozen_decoder": _brief(s.get("a_frozen_on_pre_B_test")),
            "frozen_i_post_B_frozen_pre_B_normalization": _brief(ai),
            "frozen_ii_post_B_live_normalized": _brief(s.get("a_ii_frozen_decoder_on_post_B_live_normalized")),
            "refit_post_B": _brief(s.get("b_refit_post_B_on_post_B_test")),
            "online_post_B": _brief(s.get("c_online_on_post_B_test")),
            "online_pre_B": _brief(s.get("c_online_on_pre_B_test")),
            "frozen_i_minus_frozen_ii": _brief(s.get("normalization_scale_effect_a_i_minus_a_ii")),
            "frozen_i_minus_pre_B_reference": _brief(s.get("frozen_decoder_change_a_i_minus_a_pre")),
            "frozen_ii_minus_pre_B_reference": _brief(s.get("frozen_decoder_change_a_ii_minus_a_pre")),
            "refit_minus_online_post_B": _brief(s.get("readout_underuse_gap_b_post_minus_c_post")),
            "online_retention_change_post_minus_pre": _brief(s.get("behavioral_retention_change_c_post_minus_c_pre")),
        }
    reason = ("pending_capture" if missing else "awaiting_review")
    def entry(pattern: str, compared: str) -> Dict[str, Any]:
        return {
            "status": "pending",
            "allowed_statuses": ["supported", "not supported", "pending"],
            "pending_reason": reason,
            "missing_stages": list(missing),
            "pattern": pattern,
            "comparison_to_review": compared,
        }
    return {
        "headline": HEADLINE_READOUT_FEATURE_FINDING,
        "headline_scope": "Keep until frozen-normalization and inner-stage recapture results are complete and reviewed; does not claim representation reorganization.",
        "note": "The three explanations are not mutually exclusive and may differ by condition. Diagnostic interpretations, not proof of a biological mechanism. No numeric recovery threshold is set; statuses remain pending until Damian reviews the numbers.",
        "report_goal": REPORT_GOAL,
        "scaling_change": entry(
            "The frozen pre-B decoder recovers when post-B raw signals are processed with the frozen pre-B normalization (variant i).",
            "Compare frozen variant (i) with frozen variant (ii) and with the pre-B reference; the running-average normalization applies only to readout features.",
        ),
        "representation_reorganization": entry(
            "The frozen decoder still performs poorly under frozen normalization, but a post-B refit recovers performance.",
            "Compare frozen variant (i) with the pre-B reference and with the post-B refit.",
        ),
        "readout_learning_failure": entry(
            "Diagnostic refit performance is well above the online readout (useful information accessible but underused online).",
            "Compare the post-B refit with the online readout on the same held-out Task A examples; this gap is not forgetting. Compare online post-B with online pre-B separately for behavioral retention.",
        ),
        "stage_comparisons": comparisons,
        "open_questions_for_damian": OPEN_QUESTIONS_FOR_DAMIAN[:2],
    }

def analyze_condition(cohort: str, cname: str) -> Dict[str, Any]:
    wp1_path = CACHE_DIR / f"{cohort}_{cname}.npz"
    if not wp1_path.exists():
        return {"condition": cname, "cohort": cohort, "status": "pending_wp1"}
    wp1 = np.load(wp1_path)
    cap = _capture(cohort, cname)
    seeds = [int(s) for s in wp1["seeds"].tolist()]
    n = len(seeds)
    if cap is not None and not np.array_equal(cap["seeds"], wp1["seeds"]):
        raise RuntimeError(f"Seed mismatch between WP1 cache and stage capture for {cohort}/{cname}")

    heldout_identical: Optional[bool] = None
    chk = STAGE_CACHE_DIR / f"{cohort}_{cname}.check.json"
    if chk.exists():
        heldout_identical = bool(json.loads(chk.read_text(encoding="utf-8")).get("heldout_task_a_test_identical_pre_post"))

    c_pre = [float(np.mean(wp1["a_te_pre_pred"][i] == wp1["a_te_pre_y"][i])) for i in range(n)]
    c_post = [float(np.mean(wp1["a_te_post_pred"][i] == wp1["a_te_post_y"][i])) for i in range(n)]

    stages_out: Dict[str, Any] = {}
    refit_post_by_stage: Dict[str, List[float]] = {}
    refit_pre_by_stage: Dict[str, List[float]] = {}

    for stage, label, needs_cap in STAGES:
        arr = _arrays(stage, wp1, cap)
        if arr is None:
            stages_out[stage] = {"label": label, "status": "pending_capture"}
            continue
        rows: Dict[str, List[float]] = {k: [] for k in (
            "a_pre", "a_i_post", "a_ii_post", "b_pre", "b_post")}
        frozen_params: List[Dict[str, Any]] = []
        for i in range(n):
            y_tr_pre, y_te_pre = wp1["a_tr_pre_y"][i], wp1["a_te_pre_y"][i]
            y_tr_post, y_te_post = wp1["a_tr_post_y"][i], wp1["a_te_post_y"][i]
            # Label identity check: Task A labels are fixed by example; identical arrays pre/post.
            if not (np.array_equal(y_te_pre, y_te_post) and np.array_equal(y_tr_pre, y_tr_post)):
                raise RuntimeError(f"Task A labels differ pre/post B for {cohort}/{cname} seed {seeds[i]}")

            if stage == "stage8a_readout_features":
                # (a-ii): frozen decoder fitted on pre-B live-normalized features, applied to post-B live-normalized features
                frozen_live = fit_probe(arr["tr_pre"][i], y_tr_pre)
                a_ii_post = probe_acc(frozen_live, arr["te_post"][i], y_te_post)
                a_pre = probe_acc(frozen_live, arr["te_pre"][i], y_te_pre)
                # (a-i): frozen decoder fitted on pre-B live-normalized features; post-B RAW features re-normalized
                # with the frozen EMA state captured at the end of Task A.
                if cap is not None:
                    center, scale = bool(cap["readout_center"]), bool(cap["readout_scale"])
                    raw_post_te = cap["a_te_post_readout_raw"][i]
                    renorm = apply_frozen_ema(raw_post_te, cap["ema_mean_pre"][i], cap["ema_var_pre"][i], center, scale)
                    a_i_post = probe_acc(frozen_live, renorm, y_te_post)
                else:
                    a_i_post = float("nan")
                frozen = frozen_live
            else:
                frozen = fit_probe(arr["tr_pre"][i], y_tr_pre)
                a_pre = probe_acc(frozen, arr["te_pre"][i], y_te_pre)
                a_ii_post = probe_acc(frozen, arr["te_post"][i], y_te_post)
                a_i_post = a_ii_post  # no EMA normalization at these stages; decoder scaler is frozen with the decoder
            refit = fit_probe(arr["tr_post"][i], y_tr_post)
            b_pre = probe_acc(refit, arr["te_pre"][i], y_te_pre)
            b_post = probe_acc(refit, arr["te_post"][i], y_te_post)
            rows["a_pre"].append(a_pre)
            rows["a_i_post"].append(a_i_post)
            rows["a_ii_post"].append(a_ii_post)
            rows["b_pre"].append(b_pre)
            rows["b_post"].append(b_post)
            frozen_params.append({
                "seed": seeds[i],
                "decoder_scaler_mu": [round(float(v), 6) for v in frozen["mu"]],
                "decoder_scaler_sd": [round(float(v), 6) for v in frozen["sd"]],
            })
        refit_post_by_stage[stage] = rows["b_post"]
        refit_pre_by_stage[stage] = rows["b_pre"]

        per_seed_flags = []
        for i in range(n):
            earlier = STAGE_ORDER_EARLIER[stage]
            e_post = [refit_post_by_stage[s][i] for s in earlier if s in refit_post_by_stage]
            e_pre = [refit_pre_by_stage[s][i] for s in earlier if s in refit_pre_by_stage]
            a_for_flags = rows["a_i_post"][i] if not np.isnan(rows["a_i_post"][i]) else rows["a_ii_post"][i]
            per_seed_flags.append(interpretation_flags(a_for_flags, rows["b_post"][i], c_post[i], rows["a_pre"][i], rows["b_pre"][i], e_post, e_pre))
        flag_counts = {k: int(sum(1 for f in per_seed_flags if f[k])) for k in per_seed_flags[0]}

        a_i_vals = rows["a_i_post"]
        stages_out[stage] = {
            "label": label,
            "status": "complete" if not any(np.isnan(v) for v in a_i_vals) else "partial_pending_capture_for_frozen_variant_i",
            "dim": int(arr["tr_pre"].shape[-1]),
            "a_frozen_on_pre_B_test": _summ(rows["a_pre"]),
            "a_i_frozen_decoder_frozen_pre_B_normalization_on_post_B": _summ(a_i_vals) if not any(np.isnan(v) for v in a_i_vals) else "pending_capture",
            "a_ii_frozen_decoder_on_post_B_live_normalized": _summ(rows["a_ii_post"]),
            "b_refit_post_B_on_pre_B_test": _summ(rows["b_pre"]),
            "b_refit_post_B_on_post_B_test": _summ(rows["b_post"]),
            "c_online_on_pre_B_test": _summ(c_pre),
            "c_online_on_post_B_test": _summ(c_post),
            "frozen_decoder_change_a_i_minus_a_pre": _summ([a_i_vals[i] - rows["a_pre"][i] for i in range(n)]) if not any(np.isnan(v) for v in a_i_vals) else "pending_capture",
            "frozen_decoder_change_a_ii_minus_a_pre": _summ([rows["a_ii_post"][i] - rows["a_pre"][i] for i in range(n)]),
            "normalization_scale_effect_a_i_minus_a_ii": _summ([a_i_vals[i] - rows["a_ii_post"][i] for i in range(n)]) if not any(np.isnan(v) for v in a_i_vals) else "pending_capture",
            "post_transfer_decodability_b_post": _summ(rows["b_post"]),
            "readout_underuse_gap_b_post_minus_c_post": _summ([rows["b_post"][i] - c_post[i] for i in range(n)]),
            "behavioral_retention_change_c_post_minus_c_pre": _summ([c_post[i] - c_pre[i] for i in range(n)]),
            "interpretation_flag_counts_using_a_i": flag_counts,
            "per_seed_interpretation_flags": per_seed_flags,
            "frozen_decoder_preprocessing": frozen_params,
        }

    ema_state = None
    if cap is not None:
        ema_state = {
            "ema_mean_pre_end_of_task_a": np.round(cap["ema_mean_pre"], 6).tolist(),
            "ema_var_pre_end_of_task_a": np.round(cap["ema_var_pre"], 6).tolist(),
            "ema_mean_post_after_task_b": np.round(cap["ema_mean_post"], 6).tolist(),
            "ema_var_post_after_task_b": np.round(cap["ema_var_post"], 6).tolist(),
        }

    return {
        "condition": cname,
        "cohort": cohort,
        "seeds": seeds,
        "status": "complete" if all(v.get("status") == "complete" for v in stages_out.values()) else "partial_pending_capture",
        "heldout_task_a_examples_identical_pre_post": heldout_identical if heldout_identical is not None else "labels_identical_checked; input hash pending capture",
        "retention_fields": {
            "absolute_post_transfer_performance_online_task_a": _summ(c_post),
            "pre_transfer_performance_online_task_a": _summ(c_pre),
            "retention_change_from_matched_pre_transfer_baseline": _summ([c_post[i] - c_pre[i] for i in range(n)]),
            "online_retrieval_performance_task_a_post_B": _summ(c_post),
            "note": "Retention change = online Task A post-B minus online Task A pre-B, same task, same held-out examples, same inferred-context protocol. Negative = loss.",
        },
        "ema_normalization_state": ema_state,
        "explanation_diagnosis": condition_explanation_diagnosis(stages_out),
        "stages": stages_out,
    }


POST_CAPTURE_ASSESSMENTS = {'P2_adex_nmdaOff_learned': {'scaling_change': ['pending', 'Frozen normalization gives higher accuracy in the primary cohort, with a confidence interval for the difference that includes zero; the replication difference is small.'], 'representation_reorganization': ['pending', 'In the primary cohort the frozen decoder under frozen normalization and the refit are close. In replication, the frozen decoder drops under either normalization and refitting recovers part of the loss; the replication raw readout features show the same drop, which is consistent with a change beyond the running-average normalization.'], 'readout_learning_failure': ['not supported', 'The refit-minus-online differences are small, and both cohort confidence intervals include zero. The primary cohort instead shows a behavioral decrease in online Task A accuracy from its matched pre-transfer baseline.'], 'conclusion': 'Task A performance is recoverable after post-B decoder refitting.'}, 'P2_minimal_na_nmdaOff_learned': {'scaling_change': ['pending', 'Frozen normalization improves accuracy in the primary cohort (the interval for the difference narrowly includes zero), but very little in replication.'], 'representation_reorganization': ['not supported', 'The frozen decoder under frozen normalization remains close to the pre-B reference, and refitting does not improve on it at the readout features in either cohort.'], 'readout_learning_failure': ['not supported', 'The online readout after Task B is close to the refit in the primary cohort and equal to it in replication.'], 'conclusion': 'The original Task A decoder remains largely usable after Task B; the primary cohort shows a normalization effect that is smaller in replication.'}, 'P3_adex_nmdaOff_learned': {'scaling_change': ['supported', "In both cohorts, restoring the pre-B normalization brings the frozen decoder back to its pre-B reference. The same frozen decoder applied to raw post-B readout features gives the same accuracy, which localizes the live-feature drop to the network's running-average normalization."], 'representation_reorganization': ['not supported', 'Under frozen normalization the original decoder is at its pre-B reference, and refitting adds only a small amount. Inner dendritic, somatic and AIS signals also remain usable by the frozen decoder.'], 'readout_learning_failure': ['supported', 'Refit performance exceeds online Task A performance in both cohorts, and both intervals exclude zero. Online Task A accuracy itself increased after Task B from a low initial level, so this gap is readout underuse, not forgetting.'], 'conclusion': "P3 AdEx: normalization change accounts for the frozen decoder's drop, and the online readout underuses Task A information that remains present."}, 'P3_minimal_na_nmdaOff_learned': {'scaling_change': ['supported', 'Frozen normalization improves the frozen decoder over live normalization in both cohorts, with both difference intervals above zero, bringing it most of the way back to the pre-B reference.'], 'representation_reorganization': ['not supported', 'The original decoder under frozen normalization stays near its pre-B reference in both cohorts; refitting adds a smaller further improvement.'], 'readout_learning_failure': ['pending', 'The refit is above the online readout in both cohorts, but both intervals for the difference include zero.'], 'conclusion': "P3 minimal_na: normalization change accounts for most of the frozen decoder's drop; the original mapping remains largely usable."}, 'P3H_adex_nmdaOff_learned': {'scaling_change': ['pending', 'Frozen normalization improves accuracy more in the primary cohort than in replication, only partially restores the pre-B reference, and both intervals for the difference include zero.'], 'representation_reorganization': ['pending', 'Task A performance is recoverable after post-B decoder refitting. Under frozen normalization the frozen decoder remains below both its pre-B reference and the refit in both cohorts, which is consistent with a representation change but does not isolate one.'], 'readout_learning_failure': ['supported', 'The refit exceeds the online readout in both cohorts, with both intervals above zero. Online Task A accuracy was already low before Task B and changed little afterward.'], 'conclusion': 'Task A performance is recoverable after post-B decoder refitting. In P3-H AdEx the online readout underuses this information; the remaining split between normalization and representation change is inconclusive.'}, 'P3H_minimal_na_nmdaOff_learned': {'scaling_change': ['pending', 'Frozen normalization gives a modest improvement toward the pre-B reference in both cohorts, but both intervals for the difference from live normalization include zero.'], 'representation_reorganization': ['not supported', 'The frozen decoder under frozen normalization remains close to its pre-B reference, and the refit adds little.'], 'readout_learning_failure': ['pending', 'The refit exceeds the online readout by a similar modest amount in both cohorts; the primary interval includes zero and the replication interval is above zero.'], 'conclusion': 'Task A performance is recoverable after post-B decoder refitting. In P3-H minimal_na the original decoder also remains largely usable under frozen normalization.'}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["primary", "replication"], choices=["primary", "replication"])
    args = ap.parse_args()
    t0 = time.perf_counter()
    payload: Dict[str, Any] = {
        "phase": "5C.9",
        "work_package": "WP3b_three_decoder_comparison_task_A_after_task_B_revised",
        "baseline_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "headline_readout_feature_finding": HEADLINE_READOUT_FEATURE_FINDING,
        "interpretation_table": INTERPRETATION_TABLE,
        "interpretation_note": "Diagnostic interpretations, not proof of a biological mechanism. 'Reorganized' is not used as a conclusion.",
        "protocol": {
            "heldout": "Identical held-out Task A examples before and after Task B (labels checked; input SHA-256 recorded by capture).",
            "a_i": "Frozen pre-transfer decoder with frozen pre-B preprocessing (decoder scaler; for readout features also the EMA state at end of Task A) applied to post-B signals (raw readout features re-normalized with the frozen EMA state).",
            "a_ii": "Frozen pre-transfer decoder on post-B live-normalized features (previous method).",
            "b": "Refit diagnostic decoder fitted on post-B Task A TRAIN trials only; evaluated on post-B held-out Task A TEST trials.",
            "c": "Online network prediction on post-B held-out Task A TEST trials (inferred context).",
            "leakage": "Frozen decoder and frozen normalization see only pre-B data; refit sees only post-B training data; no decoder sees test data during fitting.",
        },
        "label_margin": LABEL_MARGIN,
        "label_margin_note": "Earlier descriptive per-seed flags only; not a gate; not used by explanation_diagnosis; open question for Damian.",
        "report_goal": REPORT_GOAL,
        "open_questions_for_damian": OPEN_QUESTIONS_FOR_DAMIAN,
        "environment": {"python": platform.python_version()},
        "cohorts": {},
    }
    for cohort in args.cohorts:
        payload["cohorts"][cohort] = {}
        for cname in CONDITION_ORDER:
            rec = analyze_condition(cohort, cname)
            dg = rec.get("explanation_diagnosis")
            if dg and rec.get("status") == "complete":
                assess = POST_CAPTURE_ASSESSMENTS[cname]
                ro = dg["stage_comparisons"]["stage8a_readout_features"]
                numbers = {k: ro[k] for k in (
                    "pre_B_reference_frozen_decoder",
                    "frozen_i_post_B_frozen_pre_B_normalization",
                    "frozen_ii_post_B_live_normalized",
                    "refit_post_B", "online_post_B")}
                for key in ("scaling_change", "representation_reorganization", "readout_learning_failure"):
                    status, rationale = assess[key]
                    dg[key].update({
                        "status": status,
                        "pending_reason": "inconclusive_or_differs_between_cohorts" if status == "pending" else None,
                        "post_capture_assessment": rationale,
                        "assessment_basis": "Qualitative diagnostic interpretation across both cohorts; no numeric recovery threshold; final review by Damian.",
                        "readout_feature_numbers": numbers,
                    })
                dg["conclusion"] = assess["conclusion"]
                dg["note"] = "The three explanations are not mutually exclusive and may differ by condition. Diagnostic interpretations, not proof of a biological mechanism. No numeric recovery threshold is set; final review remains with Damian."
                dg["headline_scope"] = "General headline retained; see conclusion for the condition-specific result after frozen-normalization and inner-stage capture."
            payload["cohorts"][cohort][cname] = rec
            print(f"WP3b {cohort}/{cname}: {rec.get('status')}", flush=True)
    verification: Dict[str, Any] = {}
    for cohort in args.cohorts:
        for cname in CONDITION_ORDER:
            chk = STAGE_CACHE_DIR / f"{cohort}_{cname}.check.json"
            if chk.exists():
                verification[f"{cohort}/{cname}"] = json.loads(chk.read_text(encoding="utf-8"))
    payload["capture_verification"] = verification
    payload["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    save_json(OUT_PATH, payload)
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

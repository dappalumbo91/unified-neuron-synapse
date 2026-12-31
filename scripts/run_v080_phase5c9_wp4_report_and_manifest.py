"""Phase 5C.9 Report, SHA-256 Manifest, and Ledger Line 66 Generator.

Reads WP1, WP2, WP3, and WP4 JSON outputs plus the corrected AMPA baseline
revalidation JSON, and generates:
  - docs/validation/V0_8_0_PHASE5C9_ATTRIBUTION_REPORT.md
  - docs/validation/V0_8_0_PHASE5C9_SHA256_MANIFEST.json
  - Optionally appends line 66 to manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl (with --append-ledger)
    matching the exact 21 keys of line 65 and LF line endings.

Analysis and attribution only: no neuron, synapse, routing, or readout mechanism changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WP1_PATH = ROOT / "docs/validation/V0_8_0_PHASE5C9_WP1_INFORMATION_TRACE.json"
WP2_PATH = ROOT / "docs/validation/V0_8_0_PHASE5C9_WP2_CODING_CAPACITY.json"
WP3_PATH = ROOT / "docs/validation/V0_8_0_PHASE5C9_WP3_READOUT_ATTRIBUTION.json"
WP4_PATH = ROOT / "docs/validation/V0_8_0_PHASE5C9_WP4_AIS_LOSS.json"
AMPA_PATH = ROOT / "docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json"
REPORT_PATH = ROOT / "docs/validation/V0_8_0_PHASE5C9_ATTRIBUTION_REPORT.md"
MANIFEST_PATH = ROOT / "docs/validation/V0_8_0_PHASE5C9_SHA256_MANIFEST.json"
LEDGER_PATH = ROOT / "manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl"

CONDITION_ORDER = [
    "P2_adex_nmdaOff_learned",
    "P2_minimal_na_nmdaOff_learned",
    "P3_adex_nmdaOff_learned",
    "P3_minimal_na_nmdaOff_learned",
    "P3H_adex_nmdaOff_learned",
    "P3H_minimal_na_nmdaOff_learned",
]

STAGE_SHORT = [
    ("stage1_input_events", "S1 Input"),
    ("stage2_synapse_conductance", "S2 Syn/Cond"),
    ("stage3_dendritic_voltage", "S3 Dend"),
    ("stage4_somatic_voltage", "S4 Soma"),
    ("stage5_ais_voltage", "S5 AIS"),
    ("stage6_output_spike_count", "S6 SpkCnt"),
    ("stage7_output_spike_timing", "S7 SpkTim"),
    ("stage8a_readout_features", "S8a ROFeat"),
    ("stage8b_readout_logits", "S8b ROLogit"),
    ("stage9_online_predictions", "S9 Online"),
]

REQUIRED_LEDGER_KEYS = [
    "experiment_id",
    "architecture_version",
    "mechanisms_enabled",
    "baseline",
    "dataset_and_version",
    "train_validation_test_split",
    "random_seed",
    "hardware",
    "parameters",
    "training_budget",
    "accuracy",
    "learning_rate",
    "memory",
    "compute",
    "training_time",
    "energy",
    "failure_conditions",
    "result",
    "decision",
    "artifact_checksums",
    "recorded_at_utc",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_val(v: float, signed: bool = False) -> str:
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def fmt_ci(ci: List[float]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _cohort_9stage_table(wp1_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | S1 Input | S2 Syn/Cond | S3 Dend | S4 Soma | S5 AIS | S6 SpkCnt | S7 Cnt+Tim | S8a ROFeat | S8b ROLogit | S9 Online |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp1_cohort:
            continue
        st = wp1_cohort[cname]["stages"]
        vals = []
        for k, _ in STAGE_SHORT:
            if k == "stage9_online_predictions":
                vals.append(fmt_val(st[k]["online_test_mean"]))
            else:
                vals.append(fmt_val(st[k]["linear_mean"]))
        lines.append(f"| `{cname}` | " + " | ".join(vals) + " |")
    return lines


def _cohort_wp2_table(wp2_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | Count-Only (2D) | Timing-Only (9D) | Count+Timing (13D) | Pop/RO-Feat (24D) | RO Spikes (6D) | RO Subthresh (18D) | Timing Gain (C+T - C) | Pop - (C+T) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp2_cohort:
            continue
        c = wp2_cohort[cname]["codes"]
        d = wp2_cohort[cname]["paired_deltas"]
        tg = d["count_plus_timing_minus_count_only"]
        pg = d["population_readout_minus_count_plus_timing"]
        lines.append(
            f"| `{cname}` | {c['count_only']['linear_mean']:.4f} | {c['timing_only']['linear_mean']:.4f} | "
            f"{c['count_plus_timing']['linear_mean']:.4f} | {c['population_readout_features']['linear_mean']:.4f} | "
            f"{c['readout_spikes_subcode']['linear_mean']:.4f} | {c['readout_subthreshold_subcode']['linear_mean']:.4f} | "
            f"{tg['mean']:+.4f} ({tg['positive_seeds']}/{len(wp2_cohort[cname]['seeds'])}) | "
            f"{pg['mean']:+.4f} ({pg['positive_seeds']}/{len(wp2_cohort[cname]['seeds'])}) |"
        )
    return lines


def _cohort_wp3_gap_table(wp3_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | Online Tr | Online Te | Diag Tr | Diag CV5 | Diag Te (lam=1) | Underuse Gap (Diag-Onl) | 95% CI | Pos Seeds | Onl Gen Gap | Diag Gen Gap | Oracle-Inf |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp3_cohort:
            continue
        o = wp3_cohort[cname]["online_vs_diagnostic"]
        n = len(wp3_cohort[cname]["seeds"])
        ora_d = o["online_oracle_test_acc_mean"] - o["online_test_acc_mean"]
        lines.append(
            f"| `{cname}` | {o['online_train_acc_mean']:.4f} | {o['online_test_acc_mean']:.4f} | "
            f"{o['diag_train_acc_mean']:.4f} | {o['diag_cv5_acc_mean']:.4f} | {o['diag_test_acc_mean']:.4f} | "
            f"{o['readout_underuse_gap_test_mean']:+.4f} | {fmt_ci(o['readout_underuse_gap_test_ci95'])} | "
            f"{o['readout_underuse_gap_positive_seeds']}/{n} | {o['online_generalization_gap_mean']:+.4f} | "
            f"{o['diag_generalization_gap_mean']:+.4f} | {ora_d:+.4f} |"
        )
    return lines


def _cohort_wp3_weight_table(wp3_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | Cos(Onl,Diag) | Norm Ratio | Count L2 (O/D) | DendTemp L2 (O/D) | SpkTim L2 (O/D) | Count Contrib (O/D) | DendEarly+Late Contrib (O/D) | Ablation Drop: Cnt / DendT / SpkT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp3_cohort:
            continue
        w = wp3_cohort[cname]["weight_usage"]
        dg = w["disjoint_groups"]
        ag = w["aggregated_groups"]
        dend_onl_c = dg["dend_early"]["online_logit_contrib_share"] + dg["dend_late"]["online_logit_contrib_share"]
        dend_diag_c = dg["dend_early"]["diag_logit_contrib_share"] + dg["dend_late"]["diag_logit_contrib_share"]
        lines.append(
            f"| `{cname}` | {w['overall_cosine_online_vs_diag_mean']:.4f} | {w['online_to_diag_norm_ratio_mean']:.3f} | "
            f"{ag['count_only']['online_l2_energy_share']:.2f}/{ag['count_only']['diag_l2_energy_share']:.2f} | "
            f"{ag['dend_temporal']['online_l2_energy_share']:.2f}/{ag['dend_temporal']['diag_l2_energy_share']:.2f} | "
            f"{ag['spike_timing_windows']['online_l2_energy_share']:.2f}/{ag['spike_timing_windows']['diag_l2_energy_share']:.2f} | "
            f"{dg['spike_count']['online_logit_contrib_share']:.2f}/{dg['spike_count']['diag_logit_contrib_share']:.2f} | "
            f"{dend_onl_c:.2f}/{dend_diag_c:.2f} | "
            f"{ag['count_only']['online_ablation_acc_drop']:+.3f} / {ag['dend_temporal']['online_ablation_acc_drop']:+.3f} / {ag['spike_timing_windows']['online_ablation_acc_drop']:+.3f} |"
        )
    return lines


def _cohort_wp4_table(wp4_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | AIS Mode | Dend->Soma | Soma->AIS | Dend->AIS (95% CI) | AIS->SpkCnt | AIS->SpkTim | Dend->SpkTim | ROFeat->Online | Silent Rate | Nonzero Tie Rate |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp4_cohort:
            continue
        r = wp4_cohort[cname]
        lines.append(
            f"| `{cname}` | {r['ais_mode']} | {r['dend_to_soma_loss_mean']:+.4f} | {r['soma_to_ais_loss_mean']:+.4f} | "
            f"{r['dend_to_ais_loss_mean']:+.4f} {fmt_ci(r['dend_to_ais_loss_ci95'])} | "
            f"{r['ais_to_spike_count_loss_mean']:+.4f} | {r['ais_to_spike_timing_loss_mean']:+.4f} | "
            f"{r['dend_to_spike_timing_loss_mean']:+.4f} | {r['readout_feat_to_online_gap_mean']:+.4f} | "
            f"{r['silent_trial_rate_mean']:.3f} | {r['nonzero_tie_rate_mean']:.3f} |"
        )
    return lines


def _cohort_retention_table(wp3_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | Online A Pre | Online A Post | Online Forgetting | Diag A Pre | Diag A Post | Upstream Rep Drift | Post-B Task A RO Underuse Gap (refit - online) | Post-B Ctx0 Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp3_cohort:
            continue
        r = wp3_cohort[cname]["retention_and_forgetting"]
        lines.append(
            f"| `{cname}` | {r['online_task_a_pre_mean']:.4f} | {r['online_task_a_post_mean']:.4f} | "
            f"{r['online_forgetting_mean']:+.4f} | {r['diag_task_a_pre_mean']:.4f} | {r['diag_task_a_post_mean']:.4f} | "
            f"{r['upstream_representation_drift_mean']:+.4f} | {r['post_b_task_a_readout_underuse_gap_mean']:+.4f} | "
            f"{r['post_b_task_a_ctx0_acc_mean']:.4f} |"
        )
    return lines


def _cohort_shift_table(wp3_cohort: Dict[str, Any]) -> List[str]:
    lines = [
        "| Condition | Probe | Online Acc | Diag Acc | Diag - Online (95% CI) | Inferred Ctx1 Rate |",
        "|---|---|---:|---:|---|---:|",
    ]
    for cname in CONDITION_ORDER:
        if cname not in wp3_cohort:
            continue
        sp = wp3_cohort[cname]["shift_and_unseen_probes"]
        for pname, pv in sp.items():
            lines.append(
                f"| `{cname}` | `{pname}` | {pv['online_acc_mean']:.4f} | {pv['diagnostic_acc_mean']:.4f} | "
                f"{pv['diag_minus_online_mean']:+.4f} {fmt_ci(pv['diag_minus_online_ci95'])} | "
                f"{pv['inferred_ctx1_rate_mean']:.3f} |"
            )
    return lines


GATE1_INTERPRETATION = "Pooled over 15 seeds, AdEx fails Gate 1 on joint score (0.9275, below 0.930), not on forgetting (0.0283, within the 0.030 limit). minimal_na passes Gate 1 narrowly in the pooled estimate (Joint 0.9308), but its estimated probability of passing with a newly sampled cohort is only about 54%. Neither result warrants a claim of robust retention. Recommendation only: more development seeds are warranted before treating either configuration's retention as robust; no extra seeds were run."

def _added_review_sections() -> List[str]:
    out: List[str] = ["---", "", "## 8. Per-condition diagnosis: three non-exclusive explanations", "",
        "**Goal:** Identify whether the main limitation is signal scaling, representation change, spike coding, or the learned readout, before any intervention is designed.", "",
        "**General finding:** Task A performance is recoverable after post-B decoder refitting. This wording is retained for conditions where the cause remains inconclusive.", "",
        "Scaling change, representation reorganization and readout-learning failure are not mutually exclusive and may differ by condition. These are diagnostic interpretations, not proof of a biological mechanism. No numeric recovery threshold is set. Each status is a qualitative interpretation across both cohorts and is therefore the same in the primary and replication tables; the comparison is left to Damian's final review.", ""]
    def f(v: Any) -> str:
        if isinstance(v, dict) and "mean" in v:
            ci = v.get("ci95")
            return f"{v['mean']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else f"{v['mean']:.4f}"
        return "pending capture"
    p3b = ROOT / "docs/validation/V0_8_0_PHASE5C9_WP3B_THREE_DECODER.json"
    if p3b.exists():
        d = json.loads(p3b.read_text(encoding="utf-8"))
        for cohort, cs in d.get("cohorts", {}).items():
            for cname in CONDITION_ORDER:
                rec = cs.get(cname, {})
                out += [f"### {cohort}: {cname}", ""]
                dg = rec.get("explanation_diagnosis")
                if not dg:
                    out += [f"Pending ({rec.get('status', 'not available')}).", ""]
                    continue
                if dg.get("conclusion"):
                    out += [f"**Conclusion:** {dg['conclusion']}", ""]
                out += ["| Explanation | Status | Evidence across both cohorts |", "|---|---|---|"]
                for key, name in (("scaling_change", "Scaling change"), ("representation_reorganization", "Representation reorganization"), ("readout_learning_failure", "Readout-learning failure")):
                    e = dg[key]
                    status = e["status"] + (f" ({e['pending_reason']})" if e.get("pending_reason") else "")
                    out.append(f"| {name} | {status} | {e.get('post_capture_assessment', e['comparison_to_review'])} |")
                out += ["", "Task A on identical held-out examples before and after Task B (mean [95% CI]):", "",
                    "| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
                for c in dg["stage_comparisons"].values():
                    if c.get("status") == "pending_capture":
                        out.append(f"| {c['label']} | pending capture | pending capture | pending capture | pending capture | pending capture | pending capture |")
                    else:
                        out.append(f"| {c['label']} | {f(c['pre_B_reference_frozen_decoder'])} | {f(c['frozen_i_post_B_frozen_pre_B_normalization'])} | {f(c['frozen_ii_post_B_live_normalized'])} | {f(c['refit_post_B'])} | {f(c['online_post_B'])} | {f(c['refit_minus_online_post_B'])} |")
                out.append("")
    out += [
        "At both the inner stages and the spike stages, frozen variants (i) and (ii) coincide because those stages do not use the network's running-average normalization.", "",
        "**Spike coding:** Task A spike count is weakly decodable in P3 AdEx, P3 minimal_na and both P3-H conditions, already before Task B. Task A spike timing and count+timing are also near chance in P3 AdEx and P3-H AdEx before and after Task B. This is a separate spike-output limitation and predates transfer to Task B.", "",
    ]
    out += ["**Open questions for Damian:** what counts as recovery of the frozen decoder under frozen normalization; what refit-versus-online difference counts as readout underuse; and whether to keep the earlier descriptive per-seed flags based on a 0.05 margin (not gates, and not used to assign the statuses above).", "",
            "---", "", "## 9. Corrected P2 retention: Gate 1 uncertainty (thresholds unchanged)", ""]
    gp = ROOT / "docs/validation/V0_8_0_PHASE5C9_P2_GATE1_REPORTING.json"
    if gp.exists():
        g = json.loads(gp.read_text(encoding="utf-8"))
        out += [g.get("methods_new_cohort_probability", ""), ""]
        out += ["| Condition | Cohort | Joint mean [95% CI]; SD; range | Forgetting mean [95% CI]; SD; range | B60 mean [95% CI]; SD; range | Gate 1 on estimate |", "|---|---|---|---|---|---|"]
        for cn, c in g["conditions"].items():
            for tag in ("paired_5", "fresh_10", "pooled_15"):
                b = c[tag]
                cells = []
                for m in ("Joint", "Forgetting", "B60"):
                    e, v = b["pooled_estimate"][m], b["between_seed_variation"][m]
                    cells.append(f"{e['mean']:.4f} [{e['bootstrap_ci95'][0]:.4f}, {e['bootstrap_ci95'][1]:.4f}]; SD {v['sd']:.4f}; {v['min']:.4f} to {v['max']:.4f}")
                verdict = "Pass" if b["gate1_on_estimate"]["pass"] else "Fail (" + ", ".join({"joint_ok": "joint score", "forgetting_ok": "forgetting", "b60_ok": "B60"}[x] for x in b["gate1_on_estimate"]["failed_criteria"]) + ")"
                out.append(f"| {cn} | {tag} | " + " | ".join(cells) + f" | {verdict} |")
        out += ["", "| Condition | New 5-seed cohort: pass / fail | New 10-seed cohort: pass / fail |", "|---|---:|---:|"]
        for cn, c in g["conditions"].items():
            q = c["new_cohort_pass_fail_probability_from_pooled_15"]
            a, b = q["new_5_seed_cohort"], q["new_10_seed_cohort"]
            out.append(f"| {cn} | {a['prob_pass_gate1']:.1%} / {a['prob_fail_gate1']:.1%} | {b['prob_pass_gate1']:.1%} / {b['prob_fail_gate1']:.1%} |")
        out.append("")
    out += [GATE1_INTERPRETATION, ""]
    return out

def generate_report() -> str:
    wp1 = json.loads(WP1_PATH.read_text(encoding="utf-8"))
    wp2 = json.loads(WP2_PATH.read_text(encoding="utf-8"))
    wp3 = json.loads(WP3_PATH.read_text(encoding="utf-8"))
    wp4 = json.loads(WP4_PATH.read_text(encoding="utf-8"))

    cohorts = [c for c in ("primary", "replication") if c in wp1.get("cohorts", {})]
    lines: List[str] = [
        "# Phase 5C.9: Temporal Representation and Readout Attribution Report",
        "",
        "- **Baseline commit:** `814c279b55a041c65a6de7c749a7b7d7bb68c53a` (`main`, corrected AMPA normalization baseline)",
        "- **Scope:** Analysis and attribution only. Neuron, synapse, routing, and readout mechanisms are unchanged.",
        "- **Conditions:** All 6 corrected-baseline learned-routing conditions (`P2`, `P3`, `P3-H` x `{adex, minimal_na}`, NMDA off, canonical P2 protocol: `pair_focused`, `context_infer_temp=0.05`, 5C.3 evaluation order, `weight_fast_clip=1.0` on P2 / `0.5` on P3/P3-H).",
        "- **Seeds:** Fresh development seeds `2871-2880` (primary, 10 seeds) and `2881-2890` (independent replication, 10 seeds). Repo-wide `git grep` verified zero prior use as seeds. Locked confirmation seeds `901-910` remain untouched.",
        "- **Hardware / precision:** CPU `float64`, `torch.set_num_threads(1)`, deterministic.",
        "- **Scientific boundaries:** No claims of robust retention, biological fidelity, continual learning, or general capability. The `minimal_na` AIS is a single reduced compartment; the 5C.7 `minimal_na+NMDA` configuration is a hybrid engineering configuration, not a validated human synapse. Gate thresholds are unchanged. Diagnostic linear decoders are attribution probes fitted strictly on training data (zero test leakage), not model improvements.",
        "",
        "---",
        "",
        "## 1. WP1: 9-Stage Temporal Information Trace (Observations)",
        "",
        "Each internal stage (S1-S8b) is decoded with a standardized L2-regularized linear Ridge classifier (`lam=1.0`) fitted strictly on Task B training trials (60 trials) and evaluated on identical held-out Task B test trials (40 trials). S9 is the actual online network prediction accuracy on those same 40 test trials.",
        "",
    ]

    for cohort in cohorts:
        seeds = wp1["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"### 1.{1 if cohort == 'primary' else 2} {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)})")
        lines.append("")
        lines.extend(_cohort_9stage_table(wp1["cohorts"][cohort]))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 2. WP2: Output Coding Capacity (Observations)",
        "",
        "Decodability across four output coding families (plus sub-feature ablations of the existing 24-D `readout_feat`), with zero new coding mechanisms added:",
        "",
    ])
    for cohort in cohorts:
        seeds = wp2["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"### 2.{1 if cohort == 'primary' else 2} {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]})")
        lines.append("")
        lines.extend(_cohort_wp2_table(wp2["cohorts"][cohort]))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. WP3: Readout Attribution — Why Online Learning Underuses Available Information",
        "",
        "### 3.1 Online Readout vs Train-Fitted Diagnostic Linear Probe (Fixed 24-D Features)",
        "",
    ])
    for cohort in cohorts:
        seeds = wp3["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"#### {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]})")
        lines.append("")
        lines.extend(_cohort_wp3_gap_table(wp3["cohorts"][cohort]))
        lines.append("")

    lines.extend([
        "### 3.2 Timing vs Count Weight Usage & Causal Group Ablations",
        "",
        "Comparing the frozen online Task-B context head effective decision vector (`w_onl = ro_W[ctx=1, class=1] - ro_W[ctx=1, class=0]`) against the train-fitted diagnostic linear probe (`w_diag_raw = w_lin / sd`) in the exact same 24-D `readout_feat` coordinate space.",
        "",
    ])
    for cohort in cohorts:
        seeds = wp3["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"#### {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]})")
        lines.append("")
        lines.extend(_cohort_wp3_weight_table(wp3["cohorts"][cohort]))
        lines.append("")

    lines.extend([
        "### 3.3 Retention & Forgetting Attribution (Task A Pre-B vs Post-B)",
        "",
        "Separates upstream representation drift (`Diag A Pre - Diag A Post`) from readout underuse (refit diagnostic minus online, same post-B Task A test examples; not forgetting) (`Diag A Post - Online A Post`).",
        "",
    ])
    for cohort in cohorts:
        seeds = wp3["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"#### {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]})")
        lines.append("")
        lines.extend(_cohort_retention_table(wp3["cohorts"][cohort]))
        lines.append("")

    lines.extend([
        "### 3.4 Unseen Combinations & Context-Shift Probes",
        "",
        "Evaluated strictly on frozen online networks and Task-B-train-fitted diagnostic probes (zero shift leakage).",
        "",
    ])
    for cohort in cohorts:
        seeds = wp3["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"#### {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]})")
        lines.append("")
        lines.extend(_cohort_shift_table(wp3["cohorts"][cohort]))
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 4. WP4: Dendrite -> Soma -> AIS Bottleneck Tracking",
        "",
        "The readout gap does not resolve the upstream dendrite->soma->AIS information loss. Both bottlenecks are tracked independently below.",
        "",
    ])
    for cohort in cohorts:
        seeds = wp4["cohorts"][cohort][CONDITION_ORDER[0]]["seeds"]
        lines.append(f"### 4.{1 if cohort == 'primary' else 2} {cohort.capitalize()} Cohort (Seeds {seeds[0]}-{seeds[-1]})")
        lines.append("")
        lines.extend(_cohort_wp4_table(wp4["cohorts"][cohort]))
        lines.append("")

    # Compute concise empirical summary metrics from primary + replication for Interpretation & Recommendations
    p1 = wp1["cohorts"]["primary"]
    p2 = wp2["cohorts"]["primary"]
    p3 = wp3["cohorts"]["primary"]
    p4 = wp4["cohorts"]["primary"]
    p3h_adex_gap = p3["P3H_adex_nmdaOff_learned"]["online_vs_diagnostic"]["readout_underuse_gap_test_mean"]
    p3h_mna_gap = p3["P3H_minimal_na_nmdaOff_learned"]["online_vs_diagnostic"]["readout_underuse_gap_test_mean"]
    p3h_adex_ais = p4["P3H_adex_nmdaOff_learned"]["dend_to_ais_loss_mean"]
    p3h_mna_ais = p4["P3H_minimal_na_nmdaOff_learned"]["dend_to_ais_loss_mean"]
    p3h_adex_d2t = p4["P3H_adex_nmdaOff_learned"]["dend_to_spike_timing_loss_mean"]
    p3h_mna_d2t = p4["P3H_minimal_na_nmdaOff_learned"]["dend_to_spike_timing_loss_mean"]
    p3h_adex_cos = p3["P3H_adex_nmdaOff_learned"]["weight_usage"]["overall_cosine_online_vs_diag_mean"]
    p3h_mna_cos = p3["P3H_minimal_na_nmdaOff_learned"]["weight_usage"]["overall_cosine_online_vs_diag_mean"]
    p3h_adex_norm = p3["P3H_adex_nmdaOff_learned"]["weight_usage"]["online_to_diag_norm_ratio_mean"]
    p3h_mna_norm = p3["P3H_minimal_na_nmdaOff_learned"]["weight_usage"]["online_to_diag_norm_ratio_mean"]
    p2_adex_j = p1["P2_adex_nmdaOff_learned"]["task_summary"]["joint_mean"]
    p2_mna_j = p1["P2_minimal_na_nmdaOff_learned"]["task_summary"]["joint_mean"]
    p2_adex_f = p1["P2_adex_nmdaOff_learned"]["task_summary"]["forgetting_mean"]
    p2_mna_f = p1["P2_minimal_na_nmdaOff_learned"]["task_summary"]["forgetting_mean"]

    lines.extend([
        "---",
        "",
        "## 5. Gate Status (Thresholds Unchanged)",
        "",
        "- **Baseline gates (commit `814c279`, fresh seeds 2861-2870):** G1 pass (AdEx J=0.9300, minimal_na J=0.9375); G2 fail for AdEx / pass for minimal_na; G3 fail for P3-H both models (AdEx B60=0.6525, minimal_na B60=0.7650) and P3 AdEx (B60=0.8325), pass for P3 minimal_na (B60=0.9350); G4 pass; G5 pass; G6 split (no NaN/Inf, 20/20 spike/pred parity, AdEx CPU/CUDA voltage gap 7.62e-8 > 1e-9).",
        f"- **5C.9 fresh dev seeds 2871-2880 (primary) status:** P2 AdEx Joint={p2_adex_j:.4f} (Forgetting={p2_adex_f:+.4f}), P2 minimal_na Joint={p2_mna_j:.4f} (Forgetting={p2_mna_f:+.4f}); P3-H Task B online accuracy remains below Gate 3 (0.920) for both AdEx ({p1['P3H_adex_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f}) and minimal_na ({p1['P3H_minimal_na_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f}). Full results for both cohorts, including oracle-context differences, are in section 11. No mechanisms were modified in 5C.9.",
        "",
        "---",
        "",
        "## 6. Separation of Observation, Interpretation, and Engineering Hypotheses",
        "",
        "### 6.1 Direct Observations",
        f"1. **Dual bottlenecks on P3-H:** On primary seeds 2871-2880, P3-H exhibits both an upstream dendrite->AIS linear-decodability drop (AdEx: {p3h_adex_ais:+.4f}, minimal_na: {p3h_mna_ais:+.4f}; dendrite->spike-timing drop AdEx: {p3h_adex_d2t:+.4f}, minimal_na: {p3h_mna_d2t:+.4f}) AND a downstream readout underuse gap between the 24-D `readout_feat` diagnostic linear probe and the online readout (AdEx: {p3h_adex_gap:+.4f}, minimal_na: {p3h_mna_gap:+.4f}).",
        '2. **Low spike-count decodability on temporal tasks (P3 and P3-H):** Output spike count alone (S6) is weakly decodable on P3 and P3-H. Silent trials and nonzero spike-count ties are reported separately in WP4 and differ by condition; their individual causal contributions were not isolated. Spike timing and subthreshold dendritic voltages inside the readout features generally carry higher linear decodability.',
        f"3. **Online weight misalignment and under-scaling:** On P3-H, the online Task-B context head decision vector `w_onl` has modest cosine alignment with the train-fitted diagnostic linear hyperplane (AdEx: cos={p3h_adex_cos:.4f}, norm ratio={p3h_adex_norm:.3f}; minimal_na: cos={p3h_mna_cos:.4f}, norm ratio={p3h_mna_norm:.3f}), and online training-set accuracy already lags the diagnostic training-set accuracy.",
        '4. **P2 retention:** On P2, Task A remains highly decodable after Task B. Online behavioral retention still varies by cohort: primary AdEx fails Gate 1 on forgetting, and both replication P2 conditions fail Gate 1 on joint score (section 11). P2 does not show robust retention.',
        '5. **Shift and unseen-combination probes:** On temporal tasks, the diagnostic linear probe often exceeds the frozen online readout under compressed gaps and unknown context, but not in every probe. Both readouts are poor on several unseen combinations, and on the AdEx P3-H swapped-order probe the diagnostic probe is worse than the online readout in both cohorts.',
        "",
        "### 6.2 Interpretations (Grounded in Observations, Not Proven Causal Fixes)",
        '1. The online readout underuse gap on P3 and P3-H may reflect **software/optimization or feature-stationarity issues**; it does not demonstrate a limitation of the neuron. Possible contributors are 60-trial single-pass SGD, feature-norm step damping, and moving EMA centering/scaling while upstream STDP and routing evolve; 5C.9 did not isolate these contributors.',
        '2. The upstream dendrite->soma->AIS->spike loss is a **separate compartmental bottleneck in the model**. These are differences in diagnostic decodability, not a measurement of biological information loss.',
        "3. Because `readout_feat` currently includes 16 pre-AIS two-window dendritic voltage features (`v_dend_early`, `v_dend_late`), S8a linear decodability can exceed S5/S6/S7 post-AIS decodability. This must not be mistaken for the AIS preserving all temporal information.",
        "",
        "### 6.3 Engineering Hypotheses (Not Implemented in 5C.9; Awaiting Damian's Decision)",
        '1. **Readout hypothesis:** Condition-specific results in section 8 distinguish normalization changes, changes in the mapping from internal signals to Task A, spike-coding loss, and readout underuse; these can overlap. Damian will review the complete results before choosing any intervention.',
        "2. **AIS/spike-timing transmission hypothesis:** Closing the S3->S5->S7 post-AIS bottleneck (especially for AdEx) requires investigating somatic/AIS temporal transmission separately from readout optimization.",
        "",
        "---",
        "",
        "## 7. Candidate-Change Recommendations (For Damian's Decision)",
        "",
        "| Candidate Change | Recommendation | Evidence & Rationale |",
        "|---|---|---|",
        "| Core neuron & synapse physics (corrected AMPA baseline `814c279`) | **Freeze** | Corrected baseline is reproducible across fresh seed cohorts; no physics change is justified before separating readout optimization from AIS transmission. |",
        "| Online readout learning / feature standardization (H3_branch_specific SGD + EMA stats) | **Refine** | Task-dependent readout-underuse gaps appear on P3 and P3-H. Any targeted refinement waits for Damian's review and decision. |",
        "| Adding new output coding mechanisms or changing `readout_feat` dimensionality now | **Reject** | Existing 24-D `readout_feat` already contains substantially more linearly decodable information than the online readout extracts; adding features before fixing online utilization would confound attribution. |",
        "| Treating readout improvement as a substitute for AIS bottleneck work | **Reject** | WP4 confirms persistent dendrite->soma->AIS and dendrite->spike-timing loss (especially in AdEx); S8a recovery relies partly on pre-AIS dendritic features in `readout_feat`. Keep AIS transmission as a separate track. |",
        "| Modifying Gate 1-6 thresholds or unlocking confirmation seeds `901-910` | **Reject** | Gate 3 remains open on P3-H and Gate 2/6 remain open on AdEx; confirmation seeds must remain strictly locked. |",
        "",
    ])
    from scripts.run_v080_phase5c9_framework_report import framework_sections, extra_gate_and_uncertainty, rbf_and_negative_sections
    idx = lines.index("## 1. WP1: 9-Stage Temporal Information Trace (Observations)")
    lines[idx:idx] = framework_sections()
    return "\n".join(lines + _added_review_sections() + extra_gate_and_uncertainty() + rbf_and_negative_sections())


def generate_manifest() -> Dict[str, Any]:
    artifact_relpaths = [
        "src/unified_neuron_synapse/network/phase5_transfer.py",
        "src/unified_neuron_synapse/network/phase5_transfer_batched.py",
        "docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json",
        "docs/validation/V0_8_0_PHASE5C9_P2_GATE1_REPORTING.json",
        "docs/validation/V0_8_0_PHASE5C9_P2_RETENTION_UNCERTAINTY.json",
        "docs/validation/V0_8_0_PHASE5C9_RETENTION_FIELDS_PER_SEED.json",
        "docs/validation/V0_8_0_PHASE5C9_WP1_INFORMATION_TRACE.json",
        "docs/validation/V0_8_0_PHASE5C9_WP2_CODING_CAPACITY.json",
        "docs/validation/V0_8_0_PHASE5C9_WP3B_THREE_DECODER.json",
        "docs/validation/V0_8_0_PHASE5C9_WP3_READOUT_ATTRIBUTION.json",
        "docs/validation/V0_8_0_PHASE5C9_WP4_AIS_LOSS.json",
        "scripts/run_v080_phase5c9_framework_report.py",
        "scripts/run_v080_phase5c9_p2_gate1_reporting.py",
        "scripts/run_v080_phase5c9_p2_retention_uncertainty.py",
        "scripts/run_v080_phase5c9_retention_fields.py",
        "scripts/run_v080_phase5c9_wp1_trace_and_ais.py",
        "scripts/run_v080_phase5c9_wp2_coding_capacity.py",
        "scripts/run_v080_phase5c9_wp3_readout_attribution.py",
        "scripts/run_v080_phase5c9_wp3b_capture_task_a_stages.py",
        "scripts/run_v080_phase5c9_wp3b_three_decoder.py",
        "scripts/run_v080_phase5c9_wp4_report_and_manifest.py",
        "tests/test_phase5c9_readout_attribution.py",
        "tests/test_phase5c9_final_deliverables.py",
        "tests/test_phase5c9_three_decoder.py",
        "docs/validation/V0_8_0_PHASE5C9_ATTRIBUTION_REPORT.md",
    ]
    artifacts: Dict[str, Any] = {}
    for rel in artifact_relpaths:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        artifacts[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {
        "phase": "v0.8.0-phase5c9-readout-attribution",
        "title": "Phase 5C.9 Temporal Representation and Readout Attribution (Development Only)",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "confirmation_seeds_locked": "901-910 untouched",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    return manifest


def build_ledger_entry(manifest_sha: str) -> Dict[str, Any]:
    wp1 = json.loads(WP1_PATH.read_text(encoding="utf-8"))
    wp3 = json.loads(WP3_PATH.read_text(encoding="utf-8"))
    wp4 = json.loads(WP4_PATH.read_text(encoding="utf-8"))
    p1 = wp1["cohorts"]["primary"]
    p3 = wp3["cohorts"]["primary"]
    p4 = wp4["cohorts"]["primary"]
    r1 = wp1["cohorts"].get("replication", {})
    r3 = wp3["cohorts"].get("replication", {})

    acc_parts = [
        f"Primary(2871-2880): P2 AdEx J={p1['P2_adex_nmdaOff_learned']['task_summary']['joint_mean']:.4f} Fgt={p1['P2_adex_nmdaOff_learned']['task_summary']['forgetting_mean']:+.4f} B={p1['P2_adex_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f}",
        f"P2 minimal_na J={p1['P2_minimal_na_nmdaOff_learned']['task_summary']['joint_mean']:.4f} Fgt={p1['P2_minimal_na_nmdaOff_learned']['task_summary']['forgetting_mean']:+.4f} B={p1['P2_minimal_na_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f}",
        f"P3 AdEx B={p1['P3_adex_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f} (Diag={p3['P3_adex_nmdaOff_learned']['online_vs_diagnostic']['diag_test_acc_mean']:.4f} gap={p3['P3_adex_nmdaOff_learned']['online_vs_diagnostic']['readout_underuse_gap_test_mean']:+.4f})",
        f"P3 minimal_na B={p1['P3_minimal_na_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f} (Diag={p3['P3_minimal_na_nmdaOff_learned']['online_vs_diagnostic']['diag_test_acc_mean']:.4f} gap={p3['P3_minimal_na_nmdaOff_learned']['online_vs_diagnostic']['readout_underuse_gap_test_mean']:+.4f})",
        f"P3-H AdEx B={p1['P3H_adex_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f} (Diag={p3['P3H_adex_nmdaOff_learned']['online_vs_diagnostic']['diag_test_acc_mean']:.4f} gap={p3['P3H_adex_nmdaOff_learned']['online_vs_diagnostic']['readout_underuse_gap_test_mean']:+.4f} AIS_loss={p4['P3H_adex_nmdaOff_learned']['dend_to_ais_loss_mean']:+.4f})",
        f"P3-H minimal_na B={p1['P3H_minimal_na_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f} (Diag={p3['P3H_minimal_na_nmdaOff_learned']['online_vs_diagnostic']['diag_test_acc_mean']:.4f} gap={p3['P3H_minimal_na_nmdaOff_learned']['online_vs_diagnostic']['readout_underuse_gap_test_mean']:+.4f} AIS_loss={p4['P3H_minimal_na_nmdaOff_learned']['dend_to_ais_loss_mean']:+.4f})",
    ]
    if r1 and r3:
        acc_parts.append(
            f"Replication(2881-2890): P3-H AdEx B={r1['P3H_adex_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f} gap={r3['P3H_adex_nmdaOff_learned']['online_vs_diagnostic']['readout_underuse_gap_test_mean']:+.4f}; "
            f"P3-H minimal_na B={r1['P3H_minimal_na_nmdaOff_learned']['task_summary']['task_b_test_mean']:.4f} gap={r3['P3H_minimal_na_nmdaOff_learned']['online_vs_diagnostic']['readout_underuse_gap_test_mean']:+.4f}"
        )

    entry = {
        "experiment_id": "V0_8_0_PHASE5C9_READOUT_ATTRIBUTION",
        "architecture_version": "v0.8.0-dev-phase5c9-attribution-only (no neuron/synapse/readout mechanism changes; built on 814c279)",
        "mechanisms_enabled": [
            "corrected learned-routing default AMPA normalization (55/K nS per edge, 13.75 nS at K=4)",
            "AdEx AIS",
            "opt_in_minimal_na_ais",
            "stc_tag_capture routing consolidation",
            "H3_branch_specific online readout (unchanged; analyzed via train-only diagnostic probes)",
        ],
        "baseline": "814c279b55a041c65a6de7c749a7b7d7bb68c53a (AMPA normalization correction on main)",
        "dataset_and_version": "P2_Cap7_PartialConflict_Reuse, P3_TemporalSequence_OrderTransfer, P3H_Dev_L1; 6 learned-routing conditions (3 pairs x AdEx/minimal_na, NMDA off) + shift/unseen-combination probes",
        "train_validation_test_split": "Development only: fresh dev seeds 2871-2880 (primary) and 2881-2890 (replication); diagnostic decoders fitted strictly on 60 train trials and scored on 40 held-out test trials (zero test leakage); confirmation seeds 901-910 strictly locked",
        "random_seed": "2871-2880 (primary); 2881-2890 (replication)",
        "hardware": "fsothub Windows CPU float64 reference (torch_threads=1)",
        "parameters": "Unchanged canonical 814c279 baseline (pair_focused, context_infer_temp=0.05, two_window_dend, lr_readout=0.02, l2_readout=0.001, weight_fast_clip=1.0 on P2 / 0.5 on P3/P3-H); diagnostic probes Ridge lam=1.0 (plus 0.1/10.0 sensitivity) and RBF-Ridge gamma=1/d",
        "training_budget": "Standard Phase 5 60+60 trials per seed; learn=False trace and shift-probe evaluation",
        "accuracy": "; ".join(acc_parts),
        "learning_rate": "Unchanged Phase 5C.4/5C.6 defaults (lr_readout=0.02)",
        "memory": "not_measured_in_phase5c9_attribution",
        "compute": "CPU float64, torch threads 1, sequential checkpointed runs with >=1.5 GB RAM guard",
        "training_time": f"WP1/WP4={wp1.get('total_elapsed_s', 0)}s; WP2={json.loads(WP2_PATH.read_text(encoding='utf-8')).get('total_elapsed_s', 0)}s; WP3={wp3.get('total_elapsed_s', 0)}s",
        "energy": "not_available_no_verified_hardware_interface",
        "failure_conditions": "Task B accuracy remains below the Gate 3 Task B criterion of 0.920 for P3-H (both AdEx and minimal_na) and P3 AdEx; P2 Gate 1 fails for primary AdEx and for both replication P2 conditions; both upstream dendrite->soma->AIS->spike loss and downstream online readout underuse gap persist across primary and replication cohorts.",
        "result": "PHASE5C9_ATTRIBUTION_COMPLETE_DEV_ONLY: 9-stage information trace, 4-family output coding capacity, online-vs-diagnostic readout attribution (held-out, shift/unseen probes, P2 retention/forgetting, timing-vs-count weight usage), three-decoder comparison with frozen and live normalization, per-seed retention fields, and WP4 AIS bottleneck loss recorded across 20 fresh dev seeds (2871-2890). Decision Refine: recommend keeping core physics frozen and deferring any intervention until Damian reviews the complete diagnosis; AIS temporal transmission remains a separate track.",
        "decision": "Refine",
        "artifact_checksums": {
            "docs/validation/V0_8_0_PHASE5C9_SHA256_MANIFEST.json": manifest_sha,
            "docs/validation/V0_8_0_PHASE5C9_ATTRIBUTION_REPORT.md": sha256_file(REPORT_PATH),
            "docs/validation/V0_8_0_PHASE5C9_WP1_INFORMATION_TRACE.json": sha256_file(WP1_PATH),
            "docs/validation/V0_8_0_PHASE5C9_WP2_CODING_CAPACITY.json": sha256_file(WP2_PATH),
            "docs/validation/V0_8_0_PHASE5C9_WP3_READOUT_ATTRIBUTION.json": sha256_file(WP3_PATH),
            "docs/validation/V0_8_0_PHASE5C9_WP4_AIS_LOSS.json": sha256_file(WP4_PATH),
        },
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    assert list(entry.keys()) == REQUIRED_LEDGER_KEYS
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--append-ledger", action="store_true")
    args = parser.parse_args()

    report_md = generate_report()
    REPORT_PATH.write_text(report_md + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {REPORT_PATH} ({REPORT_PATH.stat().st_size} bytes)")

    manifest = generate_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest_sha = sha256_file(MANIFEST_PATH)
    print(f"Wrote {MANIFEST_PATH} (sha256={manifest_sha})")

    if args.append_ledger:
        existing_bytes = LEDGER_PATH.read_bytes()
        existing_lines = [l for l in existing_bytes.decode("utf-8").splitlines() if l.strip()]
        assert len(existing_lines) == 65, f"Expected 65 ledger lines, found {len(existing_lines)}"
        line65_keys = list(json.loads(existing_lines[-1]).keys())
        entry = build_ledger_entry(manifest_sha)
        assert list(entry.keys()) == line65_keys, f"Key mismatch: {list(entry.keys())} vs {line65_keys}"
        # Append with strict LF line ending
        prefix = existing_bytes if existing_bytes.endswith(b"\n") else existing_bytes + b"\n"
        new_line = (json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8")
        LEDGER_PATH.write_bytes(prefix + new_line)
        print(f"Appended ledger line 66 (21 keys verified, LF line endings)")


if __name__ == "__main__":
    main()

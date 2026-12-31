"""Phase 5C.9 report sections: five-level framework, condition profiles, P2 detail, gates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> Any:
    return json.loads((ROOT / "docs/validation" / f"V0_8_0_PHASE5C9_{name}.json").read_text(encoding="utf-8"))


def f(v: Any, signed: bool = False) -> str:
    if isinstance(v, dict) and "mean" in v:
        m, ci = v["mean"], v.get("ci95")
        s = f"{m:+.4f}" if signed else f"{m:.4f}"
        if ci:
            return s + (f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if signed else f" [{ci[0]:.4f}, {ci[1]:.4f}]")
        return s
    return "pending capture"


def short(c: str) -> str:
    return c.replace("_nmdaOff_learned", "").replace("P3H", "P3-H").replace("_adex", " AdEx").replace("_minimal_na", " minimal_na")


def framework_sections() -> List[str]:
    wp1, wp3, wp4 = load("WP1_INFORMATION_TRACE"), load("WP3_READOUT_ATTRIBUTION"), load("WP4_AIS_LOSS")
    d3, ret = load("WP3B_THREE_DECODER"), load("RETENTION_FIELDS_PER_SEED")
    cohorts = ["primary", "replication"]
    conds = list(wp1["cohorts"]["primary"])
    o: List[str] = [
        "## 0. Findings under the five-level memory and information integrity framework", "",
        "**Goal:** Identify whether the main limitation is signal scaling, representation change, spike coding, or the learned readout, before any intervention is designed.", "",
        "**Task A after Task B:** Task A performance is recoverable after post-B decoder refitting. Condition-specific conclusions are in section 8; no single limitation applies to every condition.", "",
        "Behavioral retention, preservation of internal representations, and retrieval are reported separately. Diagnostic decoders are attribution probes, not improvements to the network. Interpretations below are diagnostic and are not proof of a biological mechanism.", "",
        "| Level | What 5C.9 measured | Where |", "|---|---|---|",
        "| 1. Information formation | Task B decodability at input and synapse/conductance; Task A pre-B reference | Sections 0.1, 1, 8 |",
        "| 2. Representation maintenance | Frozen pre-B decoder versus post-B refit on identical held-out Task A examples, before and after Task B | Sections 0.3, 8 |",
        "| 3. Connectivity maintenance | **Not measured in 5C.9** | - |",
        "| 4. Information transmission | Nine-stage trace, dendrite to soma to AIS to spikes, and output coding capacity | Sections 0.4, 0.5, 1, 2, 4 |",
        "| 5. Retrieval and utilization | Online versus diagnostic readout, shift probes, weight usage, and online Task A retrieval | Sections 0.2, 0.5, 3, 8 |", "",
        "Comparability: within each condition and cohort, every stage uses the same held-out split (Task B test for WP1; Task A test for WP3b) and the same train-fitted decoder procedure (standardized linear ridge, lambda=1.0, with an RBF check in WP1/WP2). Decoders are fitted per seed on training trials only. Stage feature dimensionalities differ, so differences between stages are descriptive, not exact information measures. The WP1 column labelled S7 (internal key stage7_output_spike_timing) is the combined 13-dimensional count-plus-timing code; timing-only (9-dimensional) results are in WP2.", "",
        "### 0.1 Information formation", "",
        "| Cohort | Condition | Task B input (S1) | Task B synapse/conductance (S2) | Task A pre-B dendrite | Task A pre-B readout features | Task A pre-B online |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for co in cohorts:
        for c in conds:
            s = wp1["cohorts"][co][c]["stages"]
            q = d3["cohorts"][co][c]["stages"]
            o.append(f"| {co} | {short(c)} | {s['stage1_input_events']['linear_mean']:.4f} | {s['stage2_synapse_conductance']['linear_mean']:.4f} | {f(q['stage3_dendritic_voltage']['a_frozen_on_pre_B_test'])} | {f(q['stage8a_readout_features']['a_frozen_on_pre_B_test'])} | {f(ret['cohorts'][co][c]['summary']['pre_transfer_performance'])} |")
    o += ["", "### 0.2 Six retention fields on matched held-out Task A examples", "",
          "Behavioral retention is the online Task A post-B accuracy minus online Task A pre-B accuracy (negative = loss). Frozen-decoder change and post-transfer decodability are diagnostic measurements on readout features. The readout-underuse gap is refit minus online after Task B; it is not forgetting. Values are mean [95% t interval across 10 seeds]; per-seed values are in V0_8_0_PHASE5C9_RETENTION_FIELDS_PER_SEED.json.", "",
          "| Cohort | Condition | Absolute post-transfer (online) | Pre-transfer (online) | Retention change from matched baseline | Frozen-decoder change (i): frozen normalization | Frozen-decoder change (ii): live normalization | Post-transfer decodability (refit) | Online retrieval | Readout-underuse gap (separate; not forgetting) |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for co in cohorts:
        for c in conds:
            s = ret["cohorts"][co][c]["summary"]
            fields = [("absolute_post_transfer_performance", False), ("pre_transfer_performance", False),
                      ("retention_change_from_matched_pre_transfer_baseline", True),
                      ("frozen_decoder_change_frozen_pre_B_normalization_a_i", True),
                      ("frozen_decoder_change_live_normalized_a_ii", True),
                      ("post_transfer_decodability", False), ("online_retrieval_performance", False),
                      ("readout_underuse_gap", True)]
            o.append(f"| {co} | {short(c)} | " + " | ".join(f(s.get(k), sg) for k, sg in fields) + " |")
    o += ["", "The primary P3 AdEx +0.2300 difference (refit 0.8350 minus online 0.6050) is readout underuse, not forgetting. Online Task A accuracy in that condition went from 0.5550 before Task B to 0.6050 after it: initial online learning was low.", "",
          "### 0.3 Representation maintenance: three-decoder interpretation", "",
          "Diagnostic interpretations, not proof of a biological mechanism:", "",
          "| Result | Most defensible interpretation |", "|---|---|"]
    for row in d3["interpretation_table"]:
        o.append(f"| {row['result']} | {row['diagnostic_interpretation']} |")
    o += ["", "The running-average normalization applies only to the 24-dimensional readout features. At dendrite, soma, AIS, spike stages and raw readout features there is no separate network normalization, so frozen variants (i) and (ii) are identical by construction; both use the decoder scaler fitted before Task B.", "",
          "| Cohort | Condition | Capture matches WP1 exactly | Held-out Task A inputs identical before/after B | Training Task A inputs identical |", "|---|---|---|---|---|"]
    cap = d3.get("capture_verification", {})
    for co in cohorts:
        for c in conds:
            k = cap.get(f"{co}/{c}", {})
            o.append(f"| {co} | {short(c)} | {k.get('all_match', 'pending')} | {k.get('heldout_task_a_test_identical_pre_post', 'pending')} | {k.get('task_a_train_identical_pre_post', 'pending')} |")
    o += ["", "### 0.4 Connectivity maintenance and information transmission", "",
          "**Connectivity maintenance: not measured in 5C.9.** No conclusion about preservation of synapses or routing weights is drawn from representation or behavioral measurements.", "",
          "Information transmission is reported in sections 1, 2 and 4 and in the condition profiles below. The dendrite-to-soma-to-AIS loss remains a separate, unresolved measurement; recovering Task A performance by decoder refitting does not resolve it.", "",
          "### 0.5 Retrieval and utilization and condition-specific information-flow profiles", "",
          "Each profile is specific to its condition. The largest adjacent drop is the largest decrease in linear decodability along S1 input, S2 synapse/conductance, S3 dendrite, S4 soma, S5 AIS, S7 count+timing on Task B. Readout features branch from this sequence because they also include pre-AIS dendritic voltages.", ""]
    seq = [("stage1_input_events", "S1 input"), ("stage2_synapse_conductance", "S2 synapse/conductance"),
           ("stage3_dendritic_voltage", "S3 dendrite"), ("stage4_somatic_voltage", "S4 soma"),
           ("stage5_ais_voltage", "S5 AIS"), ("stage7_output_spike_timing", "S7 count+timing")]
    for c in conds:
        o += [f"#### {short(c)}", ""]
        for co in cohorts:
            s = wp1["cohorts"][co][c]["stages"]
            a = wp4["cohorts"][co][c]
            w = wp3["cohorts"][co][c]
            drops = [(s[x]["linear_mean"] - s[y]["linear_mean"], xn, yn) for (x, xn), (y, yn) in zip(seq, seq[1:])]
            dr = max(drops)
            r = ret["cohorts"][co][c]["summary"]
            q = d3["cohorts"][co][c]["explanation_diagnosis"]["stage_comparisons"]
            ro = q["stage8a_readout_features"]
            od = w["online_vs_diagnostic"]
            o.append(
                f"- **{co.capitalize()}.** Task B: input {s['stage1_input_events']['linear_mean']:.4f}, dendrite {s['stage3_dendritic_voltage']['linear_mean']:.4f}, soma {s['stage4_somatic_voltage']['linear_mean']:.4f}, AIS {s['stage5_ais_voltage']['linear_mean']:.4f}, spike count {s['stage6_output_spike_count']['linear_mean']:.4f}, count+timing {s['stage7_output_spike_timing']['linear_mean']:.4f}, readout features {s['stage8a_readout_features']['linear_mean']:.4f}, online {s['stage9_online_predictions']['online_test_mean']:.4f}. "
                f"Largest adjacent drop: {dr[1]} to {dr[2]} ({dr[0]:.4f}); dendrite to AIS {a['dend_to_ais_loss_mean']:+.4f}. "
                f"Task B readout-underuse gap {od['readout_underuse_gap_test_mean']:+.4f}. "
                f"Task A readout features: pre-B {f(ro['pre_B_reference_frozen_decoder'])}, post-B frozen (i) {f(ro['frozen_i_post_B_frozen_pre_B_normalization'])}, frozen (ii) {f(ro['frozen_ii_post_B_live_normalized'])}, refit {f(ro['refit_post_B'])}. "
                f"Online Task A {r['pre_transfer_performance']['mean']:.4f} before and {r['absolute_post_transfer_performance']['mean']:.4f} after Task B ({r['retention_change_from_matched_pre_transfer_baseline']['mean']:+.4f})."
            )
        o.append("")
    o += ["---", ""]
    return o


def rbf_and_negative_sections() -> List[str]:
    wp2, wp3 = load("WP2_CODING_CAPACITY"), load("WP3_READOUT_ATTRIBUTION")
    o = ["---", "", "## 12. Nonlinear coding check and negative or inconsistent findings", "",
         "RBF-kernel Ridge decoders, fitted on Task B training trials only:", "",
         "| Cohort | Condition | Count only | Timing only | Count + timing | Population readout features |",
         "|---|---|---:|---:|---:|---:|"]
    for co in ("primary", "replication"):
        for c, d in wp2["cohorts"][co].items():
            k = d["codes"]
            o.append(f"| {co} | {short(c)} | " + " | ".join(f"{k[x]['rbf_mean']:.4f}" for x in ("count_only", "timing_only", "count_plus_timing", "population_readout_features")) + " |")
    o += ["", "Shift and unseen-combination probes where the diagnostic decoder did not exceed the online readout:", "",
          "| Cohort | Condition | Probe | Online | Diagnostic |", "|---|---|---|---:|---:|"]
    for co in ("primary", "replication"):
        for c, d in wp3["cohorts"][co].items():
            for name, v in d["shift_and_unseen_probes"].items():
                if v["diagnostic_acc_mean"] <= v["online_acc_mean"]:
                    o.append(f"| {co} | {short(c)} | {name} | {v['online_acc_mean']:.4f} | {v['diagnostic_acc_mean']:.4f} |")
    o += ["",
          "- P2 Gate 1 fails on fresh 5C.9 seeds for primary AdEx (forgetting) and for replication AdEx and minimal_na (joint score). See section 11.",
          "- The dendrite-to-soma-to-AIS drop persists as a separate finding. Readout features include pre-AIS dendritic voltages, so higher decodability at the readout does not mean the AIS preserved the information.",
          "- P3 and P3-H Task B spike-count decoding remains weak. Silent trials were not forced to fire.",
          "- The targeted capture reused the same seeds and matched the original WP1 outputs; see section 0.3. It is a reproduction of the same data, not an independent replication.",
          "- Development experiments only. No recommendation here is an implemented intervention, a release, or a merge.", "",
          "**Ledger decision: Refine.** Keep the corrected core baseline frozen and wait for Damian's review of the complete results before choosing an intervention.", ""]
    return o


def extra_gate_and_uncertainty() -> List[str]:
    wp1 = load("WP1_INFORMATION_TRACE")
    p = load("P2_RETENTION_UNCERTAINTY")
    o = ["---", "", "## 10. P2 per-seed uncertainty on the corrected baseline", "",
         "Source: docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json at 814c279. Paired-5 (2841-2845) and fresh-10 (2861-2870) are different seed sets; the paired five are not a subset of the ten.", "",
         "| Condition | Cohort | Seed | Joint | Forgetting | B60 | Task A pre | Task A post |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c, d in p["conditions"].items():
        for r in d["per_seed"]:
            o.append(f"| {short(c)} | {r['cohort']} | {r['seed']} | {r['Joint']:.4f} | {r['Fgt']:+.4f} | {r['B60']:.4f} | {r['A_pre']:.4f} | {r['A_post']:.4f} |")
    o += ["", "### 10.1 Two-sample comparison and cohort-size sensitivity", "",
          "| Condition | Metric | Paired-5 minus fresh-10 [bootstrap 95% CI] | Welch p | Permutation p |", "|---|---|---:|---:|---:|"]
    for c, d in p["conditions"].items():
        for m, v in d["two_sample_paired5_minus_fresh10"].items():
            name = {"Fgt": "Forgetting"}.get(m, m)
            o.append(f"| {short(c)} | {name} | {v['diff']:+.4f} [{v['bootstrap_ci95_diff'][0]:+.4f}, {v['bootstrap_ci95_diff'][1]:+.4f}] | {v['p_two_sided']:.4f} | {v['permutation_p_two_sided']:.4f} |")
    o += ["", "| Condition | Separate flip analysis | Draws | 5-seed pass rate | 10-seed pass rate | Verdict disagreement between 5 and 10 |", "|---|---|---:|---:|---:|---:|"]
    for c, d in p["conditions"].items():
        for key, name in (("bootstrap_with_replacement", "Bootstrap with replacement"), ("subsample_without_replacement", "Subsample without replacement")):
            v = d["g1_flip_analysis"][key]
            o.append(f"| {short(c)} | {name} | {v['draws']} | {v['g1_pass_rate_5seed_draws']:.1%} | {v['g1_pass_rate_10seed_draws']:.1%} | {v['g1_verdict_flip_rate_between_5_and_10']:.1%} |")
    o += ["", f"The P2 uncertainty script uses seed {p['bootstrap']['rng_seed']}. These flip-analysis rates come from its separate resampling procedure and differ slightly from the resampling runs in section 9.", "",
          "For AdEx, paired-5 forgetting was concentrated in seeds 2841 (0.125), 2845 (0.100), 2843 (0.075) and 2844 (0.075); no seed in fresh-10 exceeded 0.025 forgetting for AdEx. All seeds remain included.", "",
          "---", "", "## 11. 5C.9 gate measurements on fresh development seeds (thresholds unchanged)", "",
          "These are development-only measurements. Gate 2 (low-budget transfer), Gate 3 dAULC, Gate 4 (routing controls) and Gate 6 were not fully rerun in 5C.9; their baseline results remain as recorded in section 5.", "",
          "| Cohort | Condition | Joint | Forgetting | Task B online | Oracle minus inferred Task B | Existing criterion applied |", "|---|---|---:|---:|---:|---:|---|"]
    for co in ("primary", "replication"):
        for c, d in wp1["cohorts"][co].items():
            t = d["task_summary"]
            if c.startswith("P2_"):
                fails = []
                if t["joint_mean"] < 0.930 - 1e-12: fails.append("joint score")
                if t["forgetting_mean"] > 0.030 + 1e-12: fails.append("forgetting")
                if t["task_b_test_mean"] < 0.70 - 1e-12: fails.append("Task B")
                verdict = "Gate 1 pass" if not fails else "Gate 1 fail: " + ", ".join(fails)
            else:
                verdict = "Task B component of Gate 3 " + ("meets" if t["task_b_test_mean"] >= 0.920 - 1e-12 else "below") + " 0.920; full Gate 3 not scored"
            o.append(f"| {co} | {short(c)} | {t['joint_mean']:.4f} | {t['forgetting_mean']:+.4f} | {t['task_b_test_mean']:.4f} | {t['oracle_minus_inferred_b_mean']:+.4f} | {verdict} |")
    o += ["", "Gate 1 outcomes on these fresh cohorts add evidence that retention is not robust across seed cohorts. More development seeds remain a recommendation only; none were added.", ""]
    return o

"""Phase 5C.9: Gate 1 reporting addendum for corrected P2 retention (thresholds unchanged).

For each P2 condition and cohort (paired-5, fresh-10, pooled 15) reports separately:
  1. pooled estimate with bootstrap 95% CI
  2. between-seed variation (SD and range)
  3. estimated probability that a newly sampled 5- or 10-seed cohort passes/fails Gate 1
     (bootstrap from the pooled 15 seeds), plus which criterion drives failures.
Gate 1 (unchanged): Joint >= 0.930, Forgetting <= 0.030, Task B >= 0.70.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json"
OUT = ROOT / "docs/validation/V0_8_0_PHASE5C9_P2_GATE1_REPORTING.json"
G1 = {"Joint_min": 0.930, "Forgetting_max": 0.030, "B60_min": 0.70}
N = 20000
CONDS = ["P2_adex_nmdaOff_learned", "P2_minimal_na_nmdaOff_learned"]


def crit(j: float, f: float, b: float) -> Dict[str, bool]:
    return {"joint_ok": j >= G1["Joint_min"] - 1e-12, "forgetting_ok": f <= G1["Forgetting_max"] + 1e-12, "b60_ok": b >= G1["B60_min"] - 1e-12}


def boot_ci(v: np.ndarray, rng: np.random.Generator) -> list:
    idx = rng.integers(0, len(v), size=(N, len(v)))
    m = v[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def cohort_block(vals: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, Any]:
    j, f, b = float(vals["Joint"].mean()), float(vals["Fgt"].mean()), float(vals["B60"].mean())
    c = crit(j, f, b)
    fails = [k for k, ok in c.items() if not ok]
    return {
        "n": int(len(vals["Joint"])),
        "pooled_estimate": {
            m: {"mean": round(float(vals[k].mean()), 4), "bootstrap_ci95": boot_ci(vals[k], rng)}
            for m, k in (("Joint", "Joint"), ("Forgetting", "Fgt"), ("B60", "B60"))
        },
        "between_seed_variation": {
            m: {"sd": round(float(vals[k].std(ddof=1)), 4), "min": round(float(vals[k].min()), 4), "max": round(float(vals[k].max()), 4),
                "range": round(float(vals[k].max() - vals[k].min()), 4)}
            for m, k in (("Joint", "Joint"), ("Forgetting", "Fgt"), ("B60", "B60"))
        },
        "gate1_on_estimate": {"pass": not fails, "failed_criteria": fails, "criteria": c},
    }


def new_cohort_probs(pool: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, Any]:
    n = len(pool["Joint"])
    out: Dict[str, Any] = {}
    for k in (5, 10):
        p = 0
        fj = ff = fb = 0
        for _ in range(N):
            idx = rng.integers(0, n, size=k)
            c = crit(float(pool["Joint"][idx].mean()), float(pool["Fgt"][idx].mean()), float(pool["B60"][idx].mean()))
            ok = all(c.values())
            p += int(ok)
            fj += int(not c["joint_ok"])
            ff += int(not c["forgetting_ok"])
            fb += int(not c["b60_ok"])
        out[f"new_{k}_seed_cohort"] = {
            "draws": N,
            "prob_pass_gate1": round(p / N, 4),
            "prob_fail_gate1": round(1 - p / N, 4),
            "prob_fail_joint_criterion": round(fj / N, 4),
            "prob_fail_forgetting_criterion": round(ff / N, 4),
            "prob_fail_b60_criterion": round(fb / N, 4),
        }
    return out


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261231)
    out: Dict[str, Any] = {
        "phase": "5C.9",
        "analysis": "gate1_reporting_corrected_P2_retention",
        "baseline_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "gate1_unchanged": G1,
        "cohort_note": "paired-5 (2841-2845) and fresh-10 (2861-2870) are independent seed sets.",
        "methods_new_cohort_probability": "Methods for the new-cohort pass probability. For each P2 configuration separately, the sampling pool was the 15 already recorded corrected-baseline development seeds: the paired-5 seeds 2841-2845 and the independent fresh-10 seeds 2861-2870. Each seed record carries its own Joint, Forgetting and B60 values, and whole records were resampled together so that the three metrics stay linked as observed. For each cohort size, 5 and 10, 20,000 synthetic cohorts were drawn by uniform nonparametric bootstrap resampling with replacement from those 15 records. For every resampled cohort, the mean Joint, mean Forgetting and mean B60 were computed, and the unchanged Gate 1 rule was applied to those three cohort means: the cohort passed only if Joint >= 0.930 and Forgetting <= 0.030 and B60 >= 0.70, and failed otherwise. The estimated pass probability is the fraction of the 20,000 resamples that passed; the fail probability is 1 minus that fraction. The resamples used NumPy's default_rng with seed 20261231; a single generator was shared sequentially across both configurations (AdEx, then minimal_na), and within each configuration across the bootstrap confidence intervals for paired-5, fresh-10 and pooled-15, followed by the 5-seed and then the 10-seed cohorts. The reported confidence intervals are percentile bootstrap 95% intervals (2.5th and 97.5th percentiles) of the mean from 20,000 resamples with replacement within each cohort, computed separately for each metric; SD is the sample standard deviation across seeds, and the range is the minimum to maximum across seeds. The fractions are conditional on the empirical distribution of these 15 seeds; no new seeds were run. A separate earlier flip analysis compared 5-seed and 10-seed draws, including draws without replacement; that analysis is distinct from the new-cohort probabilities reported here.",
        "bootstrap_seed": 20261231,
        "interpretation": "Pooled over 15 seeds, AdEx fails Gate 1 on joint score (0.9275, below 0.930), not on forgetting (0.0283, within the 0.030 limit). minimal_na passes Gate 1 narrowly in the pooled estimate (Joint 0.9308), but its estimated probability of passing with a newly sampled cohort is only about 54%. Neither result warrants a claim of robust retention. Recommendation only: more development seeds are warranted before treating either configuration's retention as robust; no extra seeds were run.",
        "recommendation": "More development seeds are warranted before treating either configuration's retention as robust. Recommendation only; no extra seeds were run.",
        "conditions": {},
    }
    for cn in CONDS:
        coh = {}
        for tag, key in (("paired_5", "paired_5seed"), ("fresh_10", "fresh_10seed")):
            ps = d[key][cn]["per_seed"]
            coh[tag] = {m: np.asarray([float(ps[s][m]) for s in ps]) for m in ("Joint", "Fgt", "B60")}
        pooled = {m: np.concatenate([coh["paired_5"][m], coh["fresh_10"][m]]) for m in ("Joint", "Fgt", "B60")}
        out["conditions"][cn] = {
            "paired_5": cohort_block(coh["paired_5"], rng),
            "fresh_10": cohort_block(coh["fresh_10"], rng),
            "pooled_15": cohort_block(pooled, rng),
            "new_cohort_pass_fail_probability_from_pooled_15": new_cohort_probs(pooled, rng),
        }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for cn, c in out["conditions"].items():
        print(cn)
        for tag in ("paired_5", "fresh_10", "pooled_15"):
            b = c[tag]
            pe, bv = b["pooled_estimate"], b["between_seed_variation"]
            print(f"  {tag}: J={pe['Joint']['mean']} {pe['Joint']['bootstrap_ci95']} sd={bv['Joint']['sd']} range=[{bv['Joint']['min']},{bv['Joint']['max']}] | F={pe['Forgetting']['mean']} {pe['Forgetting']['bootstrap_ci95']} sd={bv['Forgetting']['sd']} range=[{bv['Forgetting']['min']},{bv['Forgetting']['max']}] | B60={pe['B60']['mean']} | G1={b['gate1_on_estimate']}")
        print("  new cohorts:", json.dumps(c["new_cohort_pass_fail_probability_from_pooled_15"]))


if __name__ == "__main__":
    main()

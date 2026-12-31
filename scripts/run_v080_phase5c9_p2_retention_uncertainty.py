"""Phase 5C.9: per-seed uncertainty analysis of corrected P2 retention (AMPA correction, 814c279).

Reads docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json (paired-5 seeds 2841-2845 and
fresh-10 seeds 2861-2870; different seed sets, not a subset). Reports per-seed Joint, Forgetting
and B60 for both P2 conditions, which seeds drive forgetting, bootstrap CIs per cohort and pooled
over all 15 seeds, two-sample comparisons, and how often the unchanged Gate 1 verdict flips
between 5-seed and 10-seed draws. Gate 1 thresholds are read as recorded and never changed:
Joint >= 0.930, Forgetting <= 0.030, Task B >= 0.70.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json"
OUT = ROOT / "docs/validation/V0_8_0_PHASE5C9_P2_RETENTION_UNCERTAINTY.json"

G1_JOINT_MIN = 0.930
G1_FGT_MAX = 0.030
G1_B60_MIN = 0.70
N_BOOT = 20000
N_DRAWS = 20000
RNG_SEED = 20261231
CONDS = ["P2_adex_nmdaOff_learned", "P2_minimal_na_nmdaOff_learned"]
METRICS = ["Joint", "Fgt", "B60", "A_pre", "A_post"]


def g1_pass(joint: float, fgt: float, b60: float) -> bool:
    return (joint >= G1_JOINT_MIN - 1e-12) and (fgt <= G1_FGT_MAX + 1e-12) and (b60 >= G1_B60_MIN - 1e-12)


def boot_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> List[float]:
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def welch(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / na + vb / nb)
    diff = float(a.mean() - b.mean())
    if se == 0:
        return {"diff": round(diff, 4), "se": 0.0, "t": None, "df": None, "p_two_sided": None}
    t = diff / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    try:
        from scipy import stats  # type: ignore
        p = float(2 * stats.t.sf(abs(t), df))
    except Exception:
        p = float("nan")
    return {"diff": round(diff, 4), "se": round(se, 4), "t": round(float(t), 4), "df": round(float(df), 3), "p_two_sided": round(p, 4)}


def perm_test(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_perm: int = 20000) -> float:
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    na = len(a)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        if abs(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            count += 1
    return round((count + 1) / (n_perm + 1), 4)


def summarize(vals: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": int(len(vals["Joint"]))}
    for m in METRICS:
        v = vals[m]
        out[m] = {
            "mean": round(float(v.mean()), 4),
            "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
            "bootstrap_ci95": boot_ci(v, rng),
        }
    out["g1_pass_on_means"] = g1_pass(float(vals["Joint"].mean()), float(vals["Fgt"].mean()), float(vals["B60"].mean()))
    return out


def flip_analysis(pool: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, Any]:
    n = len(pool["Joint"])
    res: Dict[str, Any] = {}
    for mode in ("bootstrap_with_replacement", "subsample_without_replacement"):
        flips = 0
        pass5 = 0
        pass10 = 0
        for _ in range(N_DRAWS):
            if mode == "bootstrap_with_replacement":
                i5 = rng.integers(0, n, size=5)
                i10 = rng.integers(0, n, size=10)
            else:
                perm = rng.permutation(n)
                i5 = perm[:5]
                i10 = perm[5:15]
            p5 = g1_pass(pool["Joint"][i5].mean(), pool["Fgt"][i5].mean(), pool["B60"][i5].mean())
            p10 = g1_pass(pool["Joint"][i10].mean(), pool["Fgt"][i10].mean(), pool["B60"][i10].mean())
            pass5 += int(p5)
            pass10 += int(p10)
            flips += int(p5 != p10)
        res[mode] = {
            "draws": N_DRAWS,
            "g1_pass_rate_5seed_draws": round(pass5 / N_DRAWS, 4),
            "g1_pass_rate_10seed_draws": round(pass10 / N_DRAWS, 4),
            "g1_verdict_flip_rate_between_5_and_10": round(flips / N_DRAWS, 4),
        }
    # Single-cohort verdict stability: bootstrap draws of each size from the pooled 15
    for k in (5, 10, 15):
        passes = 0
        for _ in range(N_DRAWS):
            idx = rng.integers(0, n, size=k)
            passes += int(g1_pass(pool["Joint"][idx].mean(), pool["Fgt"][idx].mean(), pool["B60"][idx].mean()))
        res[f"bootstrap_{k}seed_g1_pass_rate_pooled15"] = round(passes / N_DRAWS, 4)
    return res


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rng = np.random.default_rng(RNG_SEED)
    out: Dict[str, Any] = {
        "phase": "5C.9",
        "analysis": "per_seed_uncertainty_corrected_P2_retention",
        "source": "docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json",
        "baseline_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "cohorts": {"paired_5": d["seeds_paired_5"], "fresh_10": d["seeds_fresh_10"]},
        "cohort_note": "paired-5 (2841-2845) and fresh-10 (2861-2870) are different seed sets; the 5 are not a subset of the 10.",
        "gate1_unchanged": {"Joint_min": G1_JOINT_MIN, "Forgetting_max": G1_FGT_MAX, "B60_min": G1_B60_MIN},
        "bootstrap": {"n_boot": N_BOOT, "rng_seed": RNG_SEED, "method": "percentile bootstrap of the mean"},
        "conditions": {},
    }
    for cn in CONDS:
        coh: Dict[str, Dict[str, np.ndarray]] = {}
        per_seed_rows: List[Dict[str, Any]] = []
        for tag, key in (("paired_5", "paired_5seed"), ("fresh_10", "fresh_10seed")):
            ps = d[key][cn]["per_seed"]
            coh[tag] = {m: np.asarray([float(ps[s][m]) for s in ps], dtype=np.float64) for m in METRICS}
            for s in ps:
                per_seed_rows.append({
                    "cohort": tag,
                    "seed": int(s),
                    **{m: round(float(ps[s][m]), 4) for m in METRICS},
                    "g1_seed_level_joint_below_0p930": bool(float(ps[s]["Joint"]) < G1_JOINT_MIN),
                    "seed_forgetting_above_0p030": bool(float(ps[s]["Fgt"]) > G1_FGT_MAX),
                })
        pooled = {m: np.concatenate([coh["paired_5"][m], coh["fresh_10"][m]]) for m in METRICS}
        seeds_all = [r["seed"] for r in per_seed_rows]

        # Which seeds drive forgetting: contribution to cohort mean and leave-one-out effect
        drivers: Dict[str, Any] = {}
        for tag in ("paired_5", "fresh_10"):
            f = coh[tag]["Fgt"]
            seeds = d["seeds_paired_5"] if tag == "paired_5" else d["seeds_fresh_10"]
            n = len(f)
            loo = [float((f.sum() - f[i]) / (n - 1)) for i in range(n)]
            order = np.argsort(-f)
            drivers[tag] = {
                "cohort_mean_forgetting": round(float(f.mean()), 4),
                "seeds_ranked_by_forgetting": [
                    {"seed": int(seeds[i]), "Fgt": round(float(f[i]), 4), "share_of_sum": round(float(f[i] / f.sum()), 4) if f.sum() != 0 else None,
                     "leave_one_out_mean": round(loo[i], 4)}
                    for i in order
                ],
                "positive_forgetting_seeds": int(np.sum(f > 0)),
                "negative_forgetting_seeds": int(np.sum(f < 0)),
            }
        fp = pooled["Fgt"]
        order = np.argsort(-fp)
        drivers["pooled_15"] = {
            "pooled_mean_forgetting": round(float(fp.mean()), 4),
            "seeds_ranked_by_forgetting": [
                {"seed": int(seeds_all[i]), "Fgt": round(float(fp[i]), 4),
                 "leave_one_out_mean": round(float((fp.sum() - fp[i]) / (len(fp) - 1)), 4)}
                for i in order
            ],
        }

        two_sample = {}
        for m in ("Joint", "Fgt", "B60"):
            a = coh["paired_5"][m]
            b = coh["fresh_10"][m]
            w = welch(a, b)
            w["permutation_p_two_sided"] = perm_test(a, b, rng)
            # bootstrap CI of difference
            diffs = []
            for _ in range(N_BOOT):
                diffs.append(a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean())
            w["bootstrap_ci95_diff"] = [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]
            two_sample[m] = w

        out["conditions"][cn] = {
            "per_seed": per_seed_rows,
            "paired_5": summarize(coh["paired_5"], rng),
            "fresh_10": summarize(coh["fresh_10"], rng),
            "pooled_15": summarize(pooled, rng),
            "forgetting_drivers": drivers,
            "two_sample_paired5_minus_fresh10": two_sample,
            "g1_flip_analysis": flip_analysis(pooled, rng),
        }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {OUT}")
    for cn in CONDS:
        c = out["conditions"][cn]
        print(cn)
        for tag in ("paired_5", "fresh_10", "pooled_15"):
            s = c[tag]
            print(f"  {tag}: J={s['Joint']['mean']} {s['Joint']['bootstrap_ci95']} Fgt={s['Fgt']['mean']} {s['Fgt']['bootstrap_ci95']} B60={s['B60']['mean']} {s['B60']['bootstrap_ci95']} G1={s['g1_pass_on_means']}")
        print("  two-sample:", json.dumps(c["two_sample_paired5_minus_fresh10"]))
        print("  flips:", json.dumps(c["g1_flip_analysis"]))
        for tag in ("paired_5", "fresh_10"):
            print(f"  drivers {tag}:", [(r["seed"], r["Fgt"], r["leave_one_out_mean"]) for r in c["forgetting_drivers"][tag]["seeds_ranked_by_forgetting"]])


if __name__ == "__main__":
    main()

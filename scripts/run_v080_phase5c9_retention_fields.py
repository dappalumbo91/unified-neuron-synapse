"""Phase 5C.9: per-seed retention fields, measured against the matched pre-transfer baseline.

For every finished 5C.9 condition/cohort, per seed, on Task A with the same task, the same
held-out evaluation examples and the same inferred-context protocol before and after Task B:
  - absolute_post_transfer_performance: online Task A accuracy after Task B
  - pre_transfer_performance: online Task A accuracy before Task B
  - retention_change_from_matched_pre_transfer_baseline: post minus pre (negative = loss)
  - frozen_decoder_change: frozen pre-B decoder accuracy after B minus before B (readout features;
    variant a-ii live-normalized, and a-i frozen pre-B normalization when captured)
  - post_transfer_decodability: refit post-B diagnostic decoder on held-out post-B Task A
  - online_retrieval_performance: online Task A accuracy after Task B
  - readout_underuse_gap: refit post-B decodability minus online post-B (NOT forgetting)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.run_v080_phase5c9_wp1_trace_and_ais import CACHE_DIR, CONDITION_ORDER, ci95  # noqa: E402

WP3B = ROOT / "docs/validation/V0_8_0_PHASE5C9_WP3B_THREE_DECODER.json"
OUT = ROOT / "docs/validation/V0_8_0_PHASE5C9_RETENTION_FIELDS_PER_SEED.json"


def _summ(v: List[float]) -> Dict[str, Any]:
    return {"mean": round(float(np.mean(v)), 4), "ci95": ci95(v)}


def main() -> None:
    wp3b = json.loads(WP3B.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {
        "phase": "5C.9",
        "analysis": "retention_fields_per_seed_matched_pre_transfer_baseline",
        "baseline_commit": "814c279b55a041c65a6de7c749a7b7d7bb68c53a",
        "definitions": {
            "absolute_post_transfer_performance": "online Task A accuracy after Task B",
            "pre_transfer_performance": "online Task A accuracy before Task B (matched baseline)",
            "retention_change_from_matched_pre_transfer_baseline": "post minus pre; same task, same held-out examples, same protocol; negative = loss",
            "frozen_decoder_change": "frozen pre-B decoder on post-B held-out Task A minus same decoder on pre-B held-out Task A (readout features)",
            "post_transfer_decodability": "refit post-B diagnostic decoder on held-out post-B Task A (readout features)",
            "online_retrieval_performance": "online Task A accuracy after Task B",
            "readout_underuse_gap": "post_transfer_decodability minus online_retrieval_performance; a readout-underuse gap, not forgetting",
        },
        "cohorts": {},
    }
    for cohort in ("primary", "replication"):
        out["cohorts"][cohort] = {}
        for cn in CONDITION_ORDER:
            p = CACHE_DIR / f"{cohort}_{cn}.npz"
            if not p.exists():
                continue
            d = np.load(p)
            seeds = [int(s) for s in d["seeds"]]
            rec3 = wp3b.get("cohorts", {}).get(cohort, {}).get(cn, {})
            st = rec3.get("stages", {}).get("stage8a_readout_features", {})
            rows = []
            for i, s in enumerate(seeds):
                pre = float(np.mean(d["a_te_pre_pred"][i] == d["a_te_pre_y"][i]))
                post = float(np.mean(d["a_te_post_pred"][i] == d["a_te_post_y"][i]))
                row: Dict[str, Any] = {
                    "seed": s,
                    "absolute_post_transfer_performance": round(post, 4),
                    "pre_transfer_performance": round(pre, 4),
                    "retention_change_from_matched_pre_transfer_baseline": round(post - pre, 4),
                    "online_retrieval_performance": round(post, 4),
                }
                if st.get("status") in ("complete", "partial_pending_capture_for_frozen_variant_i"):
                    a_pre = st["a_frozen_on_pre_B_test"]["per_seed"][i]
                    a_ii = st["a_ii_frozen_decoder_on_post_B_live_normalized"]["per_seed"][i]
                    b = st["b_refit_post_B_on_post_B_test"]["per_seed"][i]
                    ai = st["a_i_frozen_decoder_frozen_pre_B_normalization_on_post_B"]
                    row["frozen_decoder_change_live_normalized_a_ii"] = round(a_ii - a_pre, 4)
                    row["frozen_decoder_change_frozen_pre_B_normalization_a_i"] = (
                        round(ai["per_seed"][i] - a_pre, 4) if isinstance(ai, dict) else "pending_capture"
                    )
                    row["post_transfer_decodability"] = b
                    row["readout_underuse_gap"] = round(b - post, 4)
                rows.append(row)
            keys = [k for k in rows[0] if k != "seed" and isinstance(rows[0][k], float)]
            out["cohorts"][cohort][cn] = {
                "seeds": seeds,
                "per_seed": rows,
                "summary": {k: _summ([r[k] for r in rows]) for k in keys},
            }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for cohort, cs in out["cohorts"].items():
        for cn, r in cs.items():
            print(cohort, cn, {k: v["mean"] for k, v in r["summary"].items()})


if __name__ == "__main__":
    main()

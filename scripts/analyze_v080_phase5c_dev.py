"""Analyze Phase 5C dev results (seeds 801-805) for WP1-WP5 reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "docs" / "validation" / "V0_8_0_PHASE5C_DEV_RESULTS.json"
TIERS = ("very_limited", "limited", "moderate", "full")


def _mname(r: Dict[str, Any]) -> str:
    if "baseline_name" in r:
        return r["baseline_name"]
    return r["config"]["name"]


def summarize(records: List[Dict[str, Any]]) -> None:
    models = sorted(set(_mname(r) for r in records))
    pairs = sorted(set(r["pair_id"] for r in records))
    print(f"Total records: {len(records)} | Models: {len(models)} | Pairs: {pairs}")

    for pair in pairs:
        print()
        print(f"==================== {pair} (FULL B=60) ====================")
        print(f"{'Model':32s} {'A0':>6s} {'B_ab':>6s} {'B_sc':>6s} {'A_af':>6s} {'Jnt':>6s} {'Fgt':>7s} {'dAULC':>8s} {'B_frz':>6s} {'negTr':>5s} | {'H_b':>5s} {'effB':>5s} {'L1_ab':>6s} {'cos':>5s} {'top1':>5s}")
        for m in models:
            rs = [r for r in records if r["pair_id"] == pair and _mname(r) == m]
            if not rs:
                continue
            a0 = np.mean([r["acc_a_before"] for r in rs])
            bab = np.mean([r["acc_b_ab"] for r in rs])
            bsc = np.mean([r["acc_b_scratch"] for r in rs])
            aaf = np.mean([r["acc_a_after"] for r in rs])
            jnt = np.mean([r["joint"] for r in rs])
            fgt = np.mean([r["forgetting"] for r in rs])
            da = np.mean([r["delta_aulc"] for r in rs])
            bfr = np.mean([r["acc_b_frozen_shared"] for r in rs])
            nt = sum(1 for r in rs if r["negative_transfer"])
            rm = rs[0].get("routing_metrics")
            if rm:
                hb = np.mean([r["routing_metrics"]["entropy_after_b"] for r in rs])
                eb = np.mean([r["routing_metrics"]["effective_branches_after_b"] for r in rs])
                l1 = np.mean([r["routing_metrics"]["l1_shift_a_to_b"] for r in rs])
                cs = np.mean([r["routing_metrics"]["cosine_stability_a_to_b"] for r in rs])
                t1 = np.mean([r["routing_metrics"]["top1_preservation_a_to_b"] for r in rs])
                r_str = f"{hb:5.2f} {eb:5.2f} {l1:6.3f} {cs:5.3f} {t1:5.2f}"
            else:
                r_str = "   -     -      -     -     -"
            print(f"{m:32s} {a0:6.3f} {bab:6.3f} {bsc:6.3f} {aaf:6.3f} {jnt:6.3f} {fgt:+7.3f} {da:+8.4f} {bfr:6.3f} {nt:2d}/{len(rs):<2d} | {r_str}")

        print()
        print(f"--- {pair} TRANSFER DIFFICULTY LADDER (dAULC(pos/5) Joint) ---")
        print(f"{'Model':32s} | {'VL(B=6)':>18s} | {'Lim(B=12)':>18s} | {'Mod(B=30)':>18s} | {'Full(B=60)':>18s}")
        for m in models:
            rs = [r for r in records if r["pair_id"] == pair and _mname(r) == m]
            if not rs or "ladder" not in rs[0]:
                continue
            cols = []
            for t in TIERS:
                da = np.mean([r["ladder"][t]["delta_aulc"] for r in rs])
                pos = sum(1 for r in rs if r["ladder"][t]["delta_aulc"] > 0)
                jnt = np.mean([r["ladder"][t]["joint"] for r in rs])
                cols.append(f"{da:+.3f}({pos}/{len(rs)}) J={jnt:.2f}")
            print(f"{m:32s} | {cols[0]:>18s} | {cols[1]:>18s} | {cols[2]:>18s} | {cols[3]:>18s}")


if __name__ == "__main__":
    d = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    recs = list(d["records"].values())
    summarize(recs)


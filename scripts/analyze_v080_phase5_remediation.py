"""Summarize v0.8.0 Phase 5 remediation ablations alongside original U0..U6 and baselines."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List


DEV_ORIG = Path("docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json")
DEV_REMED = Path("docs/validation/V0_8_0_PHASE5_REMEDIATION_RESULTS.json")


def _summarize(records: Dict[str, Any], label: str) -> None:
    by: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    for k, r in records.items():
        parts = k.split("::")
        p, c = parts[0][:2], parts[1]
        by.setdefault((p, c), []).append(r)
    print(f"=== {label} ({len(records)} records) ===")
    for p in ["P1", "P2", "P3"]:
        print(f"--- {p} ---")
        rows = [(c, rs) for (pp, c), rs in sorted(by.items()) if pp == p]
        for c, rs in rows:
            m = lambda f: statistics.mean(r[f] for r in rs)
            neg = sum(1 for r in rs if r["negative_transfer"])
            acc = rs[0]["accounting"]
            rm = rs[0].get("routing_metrics", {})
            ent = statistics.mean(r.get("routing_metrics", {}).get("entropy_after_b", 0.0) for r in rs)
            l1 = statistics.mean(r.get("routing_metrics", {}).get("l1_shift_a_to_b", 0.0) for r in rs)
            print(
                f"  {c:<28} n={len(rs)} | "
                f"A0={m('acc_a_before'):.3f} A1={m('acc_a_after'):.3f} "
                f"Fgt={m('forgetting'):+.3f} B_ab={m('acc_b_ab'):.3f} B_sc={m('acc_b_scratch'):.3f} "
                f"B_frz={m('acc_b_frozen_shared'):.3f} dAULC={m('delta_aulc'):+.3f} "
                f"neg={neg}/{len(rs)} Joint={m('joint'):.3f} | "
                f"p={acc['stored_trainable_params']} dof={acc['functional_dof']} "
                f"st={acc.get('extra_state_scalars', 0)} e={acc.get('directed_edges', 0)} "
                f"H={ent:.2f} dL1={l1:.3f}"
            )


def main() -> int:
    if DEV_REMED.exists():
        _summarize(json.loads(DEV_REMED.read_text(encoding="utf-8"))["records"], "REMEDIATION CANDIDATES")
    if DEV_ORIG.exists():
        orig = json.loads(DEV_ORIG.read_text(encoding="utf-8"))["records"]
        keep = {k: v for k, v in orig.items() if k.split("::")[1].startswith(("B", "U0", "U1", "U3", "U4", "U6"))}
        _summarize(keep, "ORIGINAL REFERENCE (U0,U1,U3,U4,U6 & BASELINES)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

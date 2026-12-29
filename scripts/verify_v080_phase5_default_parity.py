"""Verify exact results-level preservation of original U0..U6 (all flags off) vs cfca2d4."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, "scripts")
from run_v080_phase5_transfer import declared_uan_candidates
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, TaskPairId
from unified_neuron_synapse.network.phase5_transfer_batched import run_uan_transfer_batch


DEV_RESULTS_PATH = Path("docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json")
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5_DEFAULT_PARITY_CHECK.json")
ALL_PAIRS: List[TaskPairId] = [
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
]
IGNORE_KEYS = {"runtime", "wall_time_s", "runtime_s", "wall_s", "elapsed_s"}


def _compare_nested(old: Any, new: Any, prefix: str = "") -> List[tuple[str, float]]:
    diffs: List[tuple[str, float]] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k, ov in old.items():
            if k in IGNORE_KEYS or k.endswith("_s"):
                continue
            if k not in new:
                diffs.append((f"{prefix}{k} (missing)", float("inf")))
                continue
            diffs.extend(_compare_nested(ov, new[k], f"{prefix}{k}."))
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            diffs.append((f"{prefix}len", abs(len(old) - len(new))))
        else:
            for i, (ov, nv) in enumerate(zip(old, new)):
                diffs.extend(_compare_nested(ov, nv, f"{prefix}[{i}]."))
    elif isinstance(old, (int, float)) and not isinstance(old, bool):
        d = abs(float(old) - float(new))
        if d > 0.0 or math.isnan(d):
            diffs.append((prefix.rstrip("."), d))
    return diffs


def main() -> int:
    ref = json.loads(DEV_RESULTS_PATH.read_text(encoding="utf-8"))["records"]
    cands = declared_uan_candidates("cuda_float64")
    seeds = [601]
    report: Dict[str, Any] = {
        "reference_file": str(DEV_RESULTS_PATH).replace("\\", "/"),
        "precision_mode": "cuda_float64",
        "seeds": seeds,
        "checked": 0,
        "all_exact": True,
        "max_abs_diff": 0.0,
        "mismatches": [],
        "per_record": {},
    }
    t_all = time.perf_counter()
    for cfg in cands:
        items = [(pair_id, SeedBundle.from_sweep_seed(s)) for pair_id in ALL_PAIRS for s in seeds]
        t0 = time.perf_counter()
        recs = run_uan_transfer_batch(cfg, items)
        wall = time.perf_counter() - t0
        cand_max = 0.0
        for (pair_id, sb), rec in zip(items, recs):
            key = f"{pair_id}::{cfg.name}::cuda_float64::seed_{sb.sweep_seed}"
            old = ref[key]
            diffs = _compare_nested(old, rec)
            rec_max = max((d for _, d in diffs), default=0.0)
            cand_max = max(cand_max, rec_max)
            report["max_abs_diff"] = max(report["max_abs_diff"], rec_max)
            report["checked"] += 1
            report["per_record"][key] = {
                "max_abs_diff": rec_max,
                "exact_zero": rec_max == 0.0,
                "n_nonzero_fields": len(diffs),
                "acc_b_ab": rec["acc_b_ab"],
                "joint": rec["joint"],
            }
            if rec_max > 1e-12 or math.isnan(rec_max):
                report["all_exact"] = False
                report["mismatches"].append({"key": key, "diffs": diffs[:10]})
        print(
            f"[PARITY] {cfg.name:<28} 3 pairs x s601 | wall={wall:.1f}s | max_diff={cand_max:.3e}",
            flush=True,
        )
    report["total_wall_s"] = time.perf_counter() - t_all
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"PARITY SUMMARY: checked={report['checked']}/21 all_exact={report['all_exact']} "
        f"max_abs_diff={report['max_abs_diff']:.3e} total_wall={report['total_wall_s']:.1f}s",
        flush=True,
    )
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

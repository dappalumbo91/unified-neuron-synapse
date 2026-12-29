"""v0.8.0 Phase 5 (Track A) Transferable Learning Sweep Runner.

Supports incremental checkpointing after every (condition, pair, seed) and --resume.
Never runs confirmation seeds 701-710 unless --stage confirm AND acceptance amendment exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

from unified_neuron_synapse.network.phase5_transfer_batched import run_uan_transfer_batch
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    TaskPairId,
    run_baseline_transfer_seed,
    run_uan_transfer_seed,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE5_TRANSFER_PROTOCOL.md"
AMENDMENT_PATH = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md"
DEV_OUT = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE5_DEV_RESULTS.json"

DEV_SEEDS = [601, 602, 603, 604, 605]
CONFIRM_SEEDS = list(range(701, 711))
ALL_PAIRS: List[TaskPairId] = [
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
]
ALL_BASELINES = [
    "Baseline_Linear_Count_8p",
    "Baseline_Linear_TwoWindow_16p",
    "Baseline_MLP_TwoWindow",
    "Baseline_GRU_MeanPool_Audited",
]


def declared_uan_candidates(precision_mode: str) -> List[Phase5Config]:
    return [
        Phase5Config(
            name="U0_FixedModulo_H0",
            routing_mode="fixed_modulo",
            readout_mode="H0_spike_count",
            num_dendrites=2,
            area_conserved=False,
            precision_mode=precision_mode,
        ),
        Phase5Config(
            name="U1_FixedK4_H1_BranchTie",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H1_branch_tiebreak",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
        ),
        Phase5Config(
            name="U2_FixedK4_H3_Shared",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_shared_linear",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
        ),
        Phase5Config(
            name="U3_FixedK4_H3_BranchConcat",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
        ),
        Phase5Config(
            name="U4_FixedK4_H3_BranchSpecific",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
        ),
        Phase5Config(
            name="U5_RandomK4_H3_BranchConcat",
            routing_mode="randomized",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
        ),
        Phase5Config(
            name="U6_LearnedK4_H3_BranchSpecific",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
        ),
    ]


def _file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_checkpoint(out_path: pathlib.Path, data: Dict[str, Any]) -> None:
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run v0.8.0 Phase 5 transfer experiments")
    parser.add_argument("--stage", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--precision", choices=["cuda_float64", "cpu_float64"], default="cuda_float64")
    parser.add_argument("--pairs", nargs="*", default=ALL_PAIRS)
    parser.add_argument("--candidates", nargs="*", default=None, help="Subset of UAN candidate names to run")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--batched", action="store_true", help="Use opt-in batched CUDA/CPU float64 execution across independent experiments")
    parser.add_argument("--batch-size", type=int, default=15, help="Number of (pair, seed) experiments per GPU batch when --batched is set")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=str, default=str(DEV_OUT))
    args = parser.parse_args()

    if args.stage == "confirm" and not AMENDMENT_PATH.exists():
        print("ERROR: Confirmation stage blocked until V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md is frozen.", file=sys.stderr)
        return 2

    seeds = DEV_SEEDS if args.stage == "dev" else CONFIRM_SEEDS
    out_path = pathlib.Path(args.out)

    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "stage": args.stage,
            "precision_mode": args.precision,
            "protocol_path": str(PROTOCOL_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
            "protocol_sha256": _file_sha256(PROTOCOL_PATH),
            "seeds": seeds,
            "records": {},
        }

    records: Dict[str, Any] = payload["records"]

    # 1) Conventional baselines (fast, always run first)
    for pair_id in args.pairs:
        for bname in ALL_BASELINES:
            for s in seeds:
                key = f"{pair_id}::{bname}::seed_{s}"
                if key in records:
                    continue
                rec = run_baseline_transfer_seed(bname, pair_id, SeedBundle.from_sweep_seed(s))
                records[key] = rec
                _save_checkpoint(out_path, payload)
            print(f"[BASELINE DONE] {pair_id} | {bname}", flush=True)

    if args.baselines_only:
        return 0

    # 2) UAN candidates
    cands = declared_uan_candidates(args.precision)
    if args.candidates:
        wanted = set(args.candidates)
        cands = [c for c in cands if c.name in wanted]

    if args.batched:
        bs = max(1, int(args.batch_size))
        for cfg in cands:
            pending = []
            for pair_id in args.pairs:
                for s in seeds:
                    key = f"{pair_id}::{cfg.name}::{cfg.precision_mode}::seed_{s}"
                    if key not in records:
                        pending.append((key, pair_id, s))
            for start in range(0, len(pending), bs):
                chunk = pending[start : start + bs]
                items = [(pair_id, SeedBundle.from_sweep_seed(s)) for _, pair_id, s in chunk]
                t0 = time.perf_counter()
                recs = run_uan_transfer_batch(cfg, items)
                wall = time.perf_counter() - t0
                for (key, pair_id, s), rec in zip(chunk, recs):
                    records[key] = rec
                _save_checkpoint(out_path, payload)
                for (key, pair_id, s), rec in zip(chunk, recs):
                    print(
                        f"[UAN BATCH DONE] {pair_id} | {cfg.name} | seed {s} | "
                        f"B_ab={rec['acc_b_ab']:.3f} B_sc={rec['acc_b_scratch']:.3f} "
                        f"dAULC={rec['delta_aulc']:+.3f} Joint={rec['joint']:.3f} "
                        f"batch_wall={wall:.1f}s ({wall/len(chunk):.1f}s/exp)",
                        flush=True,
                    )
    else:
        for pair_id in args.pairs:
            for cfg in cands:
                for s in seeds:
                    key = f"{pair_id}::{cfg.name}::{cfg.precision_mode}::seed_{s}"
                    if key in records:
                        continue
                    t0 = time.perf_counter()
                    rec = run_uan_transfer_seed(cfg, pair_id, SeedBundle.from_sweep_seed(s))
                    records[key] = rec
                    _save_checkpoint(out_path, payload)
                    print(
                        f"[UAN DONE] {pair_id} | {cfg.name} | seed {s} | "
                        f"B_ab={rec['acc_b_ab']:.3f} B_sc={rec['acc_b_scratch']:.3f} "
                        f"dAULC={rec['delta_aulc']:+.3f} Joint={rec['joint']:.3f} "
                        f"wall={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

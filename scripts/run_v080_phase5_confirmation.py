"""Run v0.8.0 Phase 5 Confirmation Campaign (Seeds 701..710, Frozen Protocol + Amendment).

Strictly enforces:
  1. docs/validation/V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md exists and matches manifest SHA-256.
  2. docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md matches frozen SHA-256.
  3. Only confirmation seeds 701..710 (from frozen manifest) are executed.
  4. All UAN runs use cuda_float64 (batched) with optional cpu_float64 reference parity sample.
  5. Incremental checkpointing (--resume) to docs/validation/V0_8_0_PHASE5_CONFIRMATION_RESULTS.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v080_phase5_transfer import declared_uan_candidates
from run_v080_phase5_remediation import declared_remediation_candidates
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    TaskPairId,
    run_baseline_transfer_seed,
    run_uan_transfer_seed,
)
from unified_neuron_synapse.network.phase5_transfer_batched import run_uan_transfer_batch


PROTOCOL_PATH = Path("docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md")
AMENDMENT_PATH = Path("docs/validation/V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md")
MANIFEST_PATH = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_MANIFEST.json")
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_RESULTS.json")
CPU_REF_PATH = Path("docs/validation/V0_8_0_PHASE5_CONFIRMATION_CPU_REF.json")

CONFIRM_SEEDS = list(range(701, 711))
ALL_PAIRS: List[TaskPairId] = [
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
]
BASELINES = [
    "Baseline_Linear_Count_8p",
    "Baseline_Linear_TwoWindow_16p",
    "Baseline_MLP_TwoWindow",
    "Baseline_GRU_MeanPool_Audited",
]
CONFIRM_PRIMARY_NAMES = [
    "R4_U4_BranchSpecific_2W",
    "R2C_K2_GidonDCaAP_2W",
    "R3E_U6_Combined_DCaAP_2W",
]


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _all_uan_configs(precision: str) -> Dict[str, Phase5Config]:
    out: Dict[str, Phase5Config] = {}
    for c in declared_remediation_candidates(precision):
        if c.name in CONFIRM_PRIMARY_NAMES:
            out[c.name] = c
    for c in declared_uan_candidates(precision):
        out[c.name] = c
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baselines", "primary", "controls", "all", "cpu_ref"], default="all")
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--candidates", nargs="*", default=None)
    args = parser.parse_args()

    if not AMENDMENT_PATH.exists() or not MANIFEST_PATH.exists():
        raise RuntimeError("Confirmation blocked: frozen amendment or manifest missing!")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    proto_sha = _sha256(PROTOCOL_PATH)
    amend_sha = _sha256(AMENDMENT_PATH)
    if proto_sha != manifest["protocol_sha256"]:
        raise RuntimeError(f"Protocol SHA mismatch! {proto_sha} != {manifest['protocol_sha256']}")
    if amend_sha != manifest["acceptance_amendment_sha256"]:
        raise RuntimeError(f"Amendment SHA mismatch! {amend_sha} != {manifest['acceptance_amendment_sha256']}")

    payload: Dict[str, Any] = {
        "stage": "confirm",
        "precision_mode": "cuda_float64",
        "protocol_sha256": proto_sha,
        "acceptance_amendment_sha256": amend_sha,
        "manifest_path": str(MANIFEST_PATH).replace("\\", "/"),
        "seeds": CONFIRM_SEEDS,
        "records": {},
    }
    if args.resume and OUT_PATH.exists():
        loaded = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        payload["records"] = loaded.get("records", {})
        print(f"Resumed {len(payload['records'])} confirmation records from {OUT_PATH}", flush=True)
    records = payload["records"]

    # 1. Conventional baselines (fast CPU float32, preregistered)
    if args.mode in ("baselines", "all"):
        for bname in BASELINES:
            t0 = time.perf_counter()
            done_now = 0
            for pair_id in ALL_PAIRS:
                for s in CONFIRM_SEEDS:
                    key = f"{pair_id}::{bname}::cpu_float32::seed_{s}"
                    if key in records:
                        continue
                    rec = run_baseline_transfer_seed(bname, pair_id, SeedBundle.from_sweep_seed(s))
                    records[key] = rec
                    done_now += 1
            if done_now:
                _save_checkpoint(OUT_PATH, payload)
                print(f"[CONFIRM BASELINE] {bname:<30} +{done_now} records | wall={time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Batched cuda_float64 UAN candidates (primary/companions first, then U0..U6 controls)
    all_cfgs = _all_uan_configs("cuda_float64")
    run_names: List[str] = []
    if args.mode in ("primary", "all"):
        run_names.extend(CONFIRM_PRIMARY_NAMES)
    if args.mode in ("controls", "all"):
        run_names.extend([c.name for c in declared_uan_candidates("cuda_float64")])
    if args.candidates:
        wanted = set(args.candidates)
        run_names = [n for n in run_names if n in wanted]

    for cname in run_names:
        cfg = all_cfgs[cname]
        pending = []
        for pair_id in ALL_PAIRS:
            for s in CONFIRM_SEEDS:
                key = f"{pair_id}::{cfg.name}::cuda_float64::seed_{s}"
                if key not in records:
                    pending.append((key, pair_id, s))
        if not pending:
            continue
        bs = max(1, int(args.batch_size))
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]
            items = [(pair_id, SeedBundle.from_sweep_seed(s)) for _, pair_id, s in chunk]
            t0 = time.perf_counter()
            recs = run_uan_transfer_batch(cfg, items)
            wall = time.perf_counter() - t0
            for (key, pair_id, s), rec in zip(chunk, recs):
                records[key] = rec
            _save_checkpoint(OUT_PATH, payload)
            print(
                f"[CONFIRM UAN] {cfg.name:<30} chunk={len(chunk)} ({chunk[0][1][:2]} s{chunk[0][2]}..{chunk[-1][1][:2]} s{chunk[-1][2]}) | "
                f"wall={wall:.1f}s ({wall/len(chunk):.1f}s/exp) | total_records={len(records)}",
                flush=True,
            )

    # 3. Sampled cpu_float64 reference parity check on confirmation seeds
    if args.mode == "cpu_ref":
        cpu_cfgs = _all_uan_configs("cpu_float64")
        checks = [
            ("P2_Cap7_PartialConflict_Reuse", "R4_U4_BranchSpecific_2W", 701),
            ("P3_TemporalSequence_OrderTransfer", "R4_U4_BranchSpecific_2W", 701),
            ("P1_NonlinearXOR_TemporalShift", "R2C_K2_GidonDCaAP_2W", 701),
            ("P2_Cap7_PartialConflict_Reuse", "R3E_U6_Combined_DCaAP_2W", 701),
        ]
        keys = ["acc_a_before", "acc_a_after", "acc_b_ab", "acc_b_scratch", "acc_b_frozen_shared", "delta_aulc", "joint"]
        out = []
        for pair_id, cname, s in checks:
            rec_cpu = run_uan_transfer_seed(cpu_cfgs[cname], pair_id, SeedBundle.from_sweep_seed(s))
            rec_gpu = records[f"{pair_id}::{cname}::cuda_float64::seed_{s}"]
            md = max(abs(float(rec_cpu[k]) - float(rec_gpu[k])) for k in keys)
            out.append({"pair": pair_id[:2], "cand": cname, "seed": s, "max_abs_diff": md, "cpu_joint": rec_cpu["joint"], "gpu_joint": rec_gpu["joint"]})
            print(f"[CONFIRM CPU REF] {pair_id[:2]} | {cname:<26} | s{s} | max_diff={md:.3e}", flush=True)
        CPU_REF_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

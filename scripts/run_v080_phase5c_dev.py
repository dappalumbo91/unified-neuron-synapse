"""Phase 5C Development Runner — Transfer-Retention Integration (Dev Seeds 801-805 ONLY).

Strictly enforces:
- Dev seeds 801-805 ONLY (confirmation seeds 901-910 are LOCKED and forbidden here;
  701-710 are historical reference only and forbidden here).
- Primary execution: cuda_float64 (no mixed precision).
- Sampled reference: cpu_float64 (--mode cpu_ref writes ONLY to its own separate file).
- Single writer per results file, atomic checkpointing, --resume support.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unified_neuron_synapse.network.phase5_transfer import (  # noqa: E402
    Phase5Config,
    SeedBundle,
    TaskPairId,
    run_baseline_transfer_seed,
    run_uan_transfer_seed,
)
from unified_neuron_synapse.network.phase5_transfer_batched import (  # noqa: E402
    run_uan_transfer_batch,
)

DEV_SEEDS: Tuple[int, ...] = (801, 802, 803, 804, 805)
PAIRS: Tuple[TaskPairId, ...] = (
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
)
BASELINES: Tuple[str, ...] = (
    "Baseline_Linear_Count_8p",
    "Baseline_Linear_TwoWindow_16p",
    "Baseline_MLP_TwoWindow",
    "Baseline_GRU_MeanPool_Audited",
)

OUT_DEV = ROOT / "docs" / "validation" / "V0_8_0_PHASE5C_DEV_RESULTS.json"
OUT_CPU_REF = ROOT / "docs" / "validation" / "V0_8_0_PHASE5C_DEV_CPU_REF.json"


def _save_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_phase5c_configs(precision: str = "cuda_float64") -> Dict[str, Phase5Config]:
    """Return all WP1 ablations, WP2 candidates (A-F), and original U4/U6 controls."""
    common_r4 = dict(
        readout_mode="H3_branch_specific",
        num_dendrites=4,
        precision_mode=precision,
        lr_readout=0.02,
        l2_readout=1e-3,
        readout_center=True,
        readout_scale=True,
        temporal_feature_mode="two_window_dend",
    )
    common_learned = dict(
        **common_r4,
        routing_mode="learned",
        lr_routing=0.10,
        routing_init_std=0.25,
        routing_grad_mode="combined",
    )
    return {
        # WP2 Controlled Candidates (A-F)
        "A_U4_Ref": Phase5Config(
            name="A_U4_Ref",
            routing_mode="fixed_one_per_dendrite",
            dendritic_mode="linear",
            **common_r4,
        ),
        "B_U6_Ref": Phase5Config(
            name="B_U6_Ref",
            dendritic_mode="gidon_dcaap",
            **common_learned,
        ),
        "C_U4_LearnedRouting": Phase5Config(
            name="C_U4_LearnedRouting",
            dendritic_mode="linear",
            **common_learned,
        ),
        "D_U4_CtxGatedRouting": Phase5Config(
            name="D_U4_CtxGatedRouting",
            dendritic_mode="linear",
            routing_context_gating=True,
            routing_ctx_split=0.5,
            **common_learned,
        ),
        "E_U4_STCConsolidatedRouting": Phase5Config(
            name="E_U4_STCConsolidatedRouting",
            dendritic_mode="linear",
            routing_consolidation_mode="stc_tag_capture",
            routing_cons_lambda=0.08,
            routing_cons_damp=0.65,
            **common_learned,
        ),
        "F_U4_CtxGated_STCConsolidated": Phase5Config(
            name="F_U4_CtxGated_STCConsolidated",
            dendritic_mode="linear",
            routing_context_gating=True,
            routing_ctx_split=0.5,
            routing_consolidation_mode="stc_tag_capture",
            routing_cons_lambda=0.08,
            routing_cons_damp=0.65,
            **common_learned,
        ),
        # Post-hoc dev-only additions (added after 2x2 WP1 interaction finding: dCaAP x learned routing)
        "G_U6_DCaAP_STCConsolidated": Phase5Config(
            name="G_U6_DCaAP_STCConsolidated",
            dendritic_mode="gidon_dcaap",
            routing_consolidation_mode="stc_tag_capture",
            routing_cons_lambda=0.08,
            routing_cons_damp=0.65,
            **common_learned,
        ),
        "H_U6_DCaAP_CtxGated_STCConsolidated": Phase5Config(
            name="H_U6_DCaAP_CtxGated_STCConsolidated",
            dendritic_mode="gidon_dcaap",
            routing_context_gating=True,
            routing_ctx_split=0.5,
            routing_consolidation_mode="stc_tag_capture",
            routing_cons_lambda=0.08,
            routing_cons_damp=0.65,
            **common_learned,
        ),
        # WP1 Factor-Isolating Ablations
        "W1_U4_DCaAP": Phase5Config(
            name="W1_U4_DCaAP",
            routing_mode="fixed_one_per_dendrite",
            dendritic_mode="gidon_dcaap",
            **common_r4,
        ),
        "W3_U6_Linear_K2_16e": Phase5Config(
            name="W3_U6_Linear_K2_16e",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=2,
            precision_mode=precision,
            lr_readout=0.02,
            l2_readout=1e-3,
            lr_routing=0.10,
            readout_center=True,
            readout_scale=True,
            dendritic_mode="linear",
            temporal_feature_mode="two_window_dend",
            routing_init_std=0.25,
            routing_grad_mode="combined",
        ),
        "W4_U6_Linear_UniformFixed32e": Phase5Config(
            name="W4_U6_Linear_UniformFixed32e",
            routing_mode="learned",
            dendritic_mode="linear",
            lr_routing=0.0,
            routing_init_std=0.0,
            routing_grad_mode="combined",
            **common_r4,
        ),
        "W5_U6_DCaAP_DefaultGrad": Phase5Config(
            name="W5_U6_DCaAP_DefaultGrad",
            routing_mode="learned",
            dendritic_mode="gidon_dcaap",
            lr_routing=0.10,
            routing_init_std=0.25,
            routing_grad_mode="default",
            **common_r4,
        ),
        # Original Phase 5 Controls (rerun on dev seeds 801-805)
        "U4_FixedK4_H3_BranchSpecific": Phase5Config(
            name="U4_FixedK4_H3_BranchSpecific",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            precision_mode=precision,
            lr_readout=0.05,
        ),
        "U6_LearnedK4_H3_BranchSpecific": Phase5Config(
            name="U6_LearnedK4_H3_BranchSpecific",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            precision_mode=precision,
            lr_readout=0.05,
        ),
    }


def _rec_key(pair_id: str, model_name: str, seed: int) -> str:
    return f"{pair_id}::{model_name}::s{seed}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev_gpu", "cpu_ref"), default="dev_gpu")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    # Safety assertion: NEVER touch confirmation seeds 901-910 or historical 701-710
    for s in DEV_SEEDS:
        assert 801 <= s <= 805, f"Forbidden seed {s}!"

    if args.mode == "cpu_ref":
        cfgs = build_phase5c_configs("cpu_float64")
        samples = [
            ("P2_Cap7_PartialConflict_Reuse", "A_U4_Ref", 801),
            ("P2_Cap7_PartialConflict_Reuse", "D_U4_CtxGatedRouting", 801),
            ("P3_TemporalSequence_OrderTransfer", "E_U4_STCConsolidatedRouting", 801),
            ("P3_TemporalSequence_OrderTransfer", "G_U6_DCaAP_STCConsolidated", 801),
        ]
        dev_recs = {}
        if OUT_DEV.exists():
            dev_recs = json.loads(OUT_DEV.read_text(encoding="utf-8")).get("records", {})
        checks = []
        for pair_id, mname, seed in samples:
            t0 = time.perf_counter()
            rec_cpu = run_uan_transfer_batch(cfgs[mname], [(pair_id, SeedBundle.from_sweep_seed(seed))], ladder=True)[0]
            dt_s = time.perf_counter() - t0
            key = _rec_key(pair_id, mname, seed)
            max_diff = None
            if key in dev_recs:
                r_gpu = dev_recs[key]
                diffs = [
                    abs(rec_cpu[k] - r_gpu[k])
                    for k in ("acc_a_before", "acc_a_after", "acc_b_ab", "acc_b_scratch", "delta_aulc", "joint")
                ]
                for tier in ("very_limited", "limited", "moderate", "full"):
                    diffs.append(abs(rec_cpu["ladder"][tier]["delta_aulc"] - r_gpu["ladder"][tier]["delta_aulc"]))
                max_diff = float(max(diffs))
            checks.append({
                "key": key,
                "cpu_wall_s": dt_s,
                "cpu_delta_aulc": rec_cpu["delta_aulc"],
                "cpu_joint": rec_cpu["joint"],
                "max_abs_diff_vs_cuda_f64": max_diff,
            })
            print(f"[cpu_ref] {key}: wall={dt_s:.1f}s max_diff={max_diff}", flush=True)
        payload = {
            "phase": "v0.8.0_phase5c_dev_cpu_ref",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "checks": checks,
        }
        _save_atomic(OUT_CPU_REF, payload)
        print(f"Saved {OUT_CPU_REF}", flush=True)
        return 0

    assert torch.cuda.is_available(), "CUDA required for dev_gpu mode"
    cfgs = build_phase5c_configs("cuda_float64")
    records: Dict[str, Any] = {}
    if args.resume and OUT_DEV.exists():
        records = json.loads(OUT_DEV.read_text(encoding="utf-8")).get("records", {})
        print(f"Resumed {len(records)} existing records from {OUT_DEV}", flush=True)

    meta = {
        "phase": "v0.8.0_phase5c_dev",
        "dev_seeds": list(DEV_SEEDS),
        "locked_confirmation_seeds": list(range(901, 911)),
        "pairs": list(PAIRS),
        "precision_uan": "cuda_float64",
        "precision_baselines": "cpu_float32",
        "gpu_name": torch.cuda.get_device_name(0),
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    # 1. Run UAN models in batched cuda_float64 (one batch of 10 = 2 pairs x 5 seeds per model)
    for mname, cfg in cfgs.items():
        pending: List[Tuple[TaskPairId, SeedBundle]] = []
        for pair_id in PAIRS:
            for s in DEV_SEEDS:
                if _rec_key(pair_id, mname, s) not in records:
                    pending.append((pair_id, SeedBundle.from_sweep_seed(s)))
        if not pending:
            print(f"[skip] {mname} (all {len(PAIRS)*len(DEV_SEEDS)} present)", flush=True)
            continue
        t0 = time.perf_counter()
        batch_recs = run_uan_transfer_batch(cfg, pending, ladder=True)
        for (pair_id, sb), rec in zip(pending, batch_recs):
            records[_rec_key(pair_id, mname, sb.sweep_seed)] = rec
        meta["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _save_atomic(OUT_DEV, {"meta": meta, "records": records})
        print(f"[done] {mname}: {len(pending)} runs in {time.perf_counter()-t0:.1f}s (total={len(records)}/180)", flush=True)

    # 2. Run conventional baselines on CPU float32 with identical 4-tier ladder
    for bname in BASELINES:
        t0 = time.perf_counter()
        ran = 0
        for pair_id in PAIRS:
            for s in DEV_SEEDS:
                k = _rec_key(pair_id, bname, s)
                if k in records:
                    continue
                records[k] = run_baseline_transfer_seed(bname, pair_id, SeedBundle.from_sweep_seed(s), ladder=True)
                ran += 1
        if ran:
            meta["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            _save_atomic(OUT_DEV, {"meta": meta, "records": records})
            print(f"[done] {bname}: {ran} runs in {time.perf_counter()-t0:.1f}s (total={len(records)}/180)", flush=True)
        else:
            print(f"[skip] {bname}", flush=True)

    print(f"COMPLETE: {len(records)}/180 dev records in {OUT_DEV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

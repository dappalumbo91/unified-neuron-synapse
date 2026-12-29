"""Run v0.8.0 Phase 5 Development Remediation Ablations & Evaluation (Dev Seeds 601..605 ONLY).

Strictly enforces:
  - Dev seeds 601..605 ONLY (confirmation seeds 701..710 are forbidden and blocked).
  - Preserves docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json untouched.
  - Saves incremental checkpoints to docs/validation/V0_8_0_PHASE5_REMEDIATION_RESULTS.json.
  - Uses batched cuda_float64 (primary) with optional cpu_float64 reference cross-check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    TaskPairId,
    run_uan_transfer_seed,
)
from unified_neuron_synapse.network.phase5_transfer_batched import run_uan_transfer_batch


PROTOCOL_PATH = Path("docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md")
DEV_SEEDS = [601, 602, 603, 604, 605]
ALL_PAIRS: List[TaskPairId] = [
    "P1_NonlinearXOR_TemporalShift",
    "P2_Cap7_PartialConflict_Reuse",
    "P3_TemporalSequence_OrderTransfer",
]


def declared_remediation_candidates(precision_mode: str) -> List[Phase5Config]:
    """Priority-ordered remediation ablations (WP1, WP2, WP3, and combinations)."""
    return [
        # --- Priority Core Combinations (5 seeds x 3 pairs) ---
        # WP1 E: Stabilized H3 readout (Center + Scale/NLMS + Reduced LR)
        Phase5Config(
            name="R1E_U3_CenterScaleLowLR",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
        ),
        # WP2 B: Two-window dendritic peaks + WP1 E (temporal preservation on P3)
        Phase5Config(
            name="R2B_U3_TwoWindowDend",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            temporal_feature_mode="two_window_dend",
        ),
        # WP2 C: Gidon 2020 / Li 2026 dCaAP dendritic nonlinearity with K=2 channel convergence + 2W + WP1 E
        Phase5Config(
            name="R2C_K2_GidonDCaAP_2W",
            routing_mode="fixed_modulo",
            readout_mode="H3_branch_concat",
            num_dendrites=2,
            area_conserved=False,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            dendritic_mode="gidon_dcaap",
            temporal_feature_mode="two_window_dend",
        ),
        # WP4 Context-gated BranchSpecific + WP1 E + TwoWindowDend (remediated U4)
        Phase5Config(
            name="R4_U4_BranchSpecific_2W",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            temporal_feature_mode="two_window_dend",
        ),
        # WP3 E: Remediated U6 (Miehl 2023 symmetry-breaking + competition + stabilization + dCaAP + 2W + WP1 E)
        Phase5Config(
            name="R3E_U6_Combined_DCaAP_2W",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            lr_routing=0.10,
            readout_center=True,
            readout_scale=True,
            dendritic_mode="gidon_dcaap",
            temporal_feature_mode="two_window_dend",
            routing_init_std=0.25,
            routing_grad_mode="combined",
        ),
        # WP2 A: Time-to-peak dendritic feature (0 extra params vs U3) + WP1 E
        Phase5Config(
            name="R2A_U3_TimeToPeak",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            temporal_feature_mode="time_to_peak",
        ),
        # --- Individual WP1 Ablations (A, B, C, D) ---
        Phase5Config(
            name="R1A_U3_CenterOnly",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            readout_center=True,
        ),
        Phase5Config(
            name="R1B_U3_ScaleOnly",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            readout_scale=True,
        ),
        Phase5Config(
            name="R1C_U3_LowLR",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.01,
        ),
        Phase5Config(
            name="R1D_U3_BiasL2",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            readout_bias_l2=0.05,
        ),
        # --- Individual WP3 Ablations (A, B, C, D on U6 + WP1 E) ---
        Phase5Config(
            name="R3A_U6_SymBreakOnly",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            routing_init_std=0.25,
            routing_grad_mode="default",
        ),
        Phase5Config(
            name="R3B_U6_InputDep",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            lr_routing=0.10,
            readout_center=True,
            readout_scale=True,
            routing_init_std=0.25,
            routing_grad_mode="input_dependent",
        ),
        Phase5Config(
            name="R3C_U6_CompetitiveWTA",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            lr_routing=0.10,
            readout_center=True,
            readout_scale=True,
            routing_init_std=0.25,
            routing_grad_mode="competitive_wta",
        ),
        Phase5Config(
            name="R3D_U6_CorrHebbian",
            routing_mode="learned",
            readout_mode="H3_branch_specific",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            lr_routing=0.10,
            readout_center=True,
            readout_scale=True,
            routing_init_std=0.25,
            routing_grad_mode="corr_hebbian",
        ),
        # --- WP4 Unified Candidate: K=2 Gidon dCaAP + BranchSpecific + TwoWindow + WP1 E ---
        Phase5Config(
            name="R4C_K2_U4_GidonDCaAP_2W",
            routing_mode="fixed_modulo",
            readout_mode="H3_branch_specific",
            num_dendrites=2,
            area_conserved=False,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            dendritic_mode="gidon_dcaap",
            temporal_feature_mode="two_window_dend",
        ),
        # --- WP2 Control: K=4 dCaAP without channel convergence ---
        Phase5Config(
            name="R2D_K4_GidonDCaAP_2W",
            routing_mode="fixed_one_per_dendrite",
            readout_mode="H3_branch_concat",
            num_dendrites=4,
            area_conserved=True,
            precision_mode=precision_mode,
            lr_readout=0.02,
            readout_center=True,
            readout_scale=True,
            dendritic_mode="gidon_dcaap",
            temporal_feature_mode="two_window_dend",
        ),
    ]


def _save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", default="cuda_float64", choices=["cuda_float64", "cpu_float64"])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEV_SEEDS)
    parser.add_argument("--pairs", nargs="+", default=ALL_PAIRS)
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--batched", action="store_true")
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("docs/validation/V0_8_0_PHASE5_REMEDIATION_RESULTS.json"))
    args = parser.parse_args()

    for s in args.seeds:
        if not (601 <= int(s) <= 605):
            raise RuntimeError(f"Remediation is restricted to dev seeds 601..605! Refusing seed {s}.")

    proto_sha = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    payload: Dict[str, Any] = {
        "stage": "dev_remediation",
        "precision_mode": args.precision,
        "protocol_path": str(PROTOCOL_PATH).replace("\\", "/"),
        "protocol_sha256": proto_sha,
        "seeds": [int(s) for s in args.seeds],
        "records": {},
    }
    if args.resume and args.out.exists():
        loaded = json.loads(args.out.read_text(encoding="utf-8"))
        payload["records"] = loaded.get("records", {})
        print(f"Resumed {len(payload['records'])} records from {args.out}", flush=True)

    records = payload["records"]
    cands = declared_remediation_candidates(args.precision)
    if args.candidates:
        wanted = set(args.candidates)
        cands = [c for c in cands if c.name in wanted]

    for cfg in cands:
        pending = []
        for pair_id in args.pairs:
            for s in args.seeds:
                key = f"{pair_id}::{cfg.name}::{cfg.precision_mode}::seed_{s}"
                if key not in records:
                    pending.append((key, pair_id, int(s)))
        if not pending:
            continue
        if args.batched:
            bs = max(1, int(args.batch_size))
            for start in range(0, len(pending), bs):
                chunk = pending[start : start + bs]
                items = [(pair_id, SeedBundle.from_sweep_seed(s)) for _, pair_id, s in chunk]
                t0 = time.perf_counter()
                recs = run_uan_transfer_batch(cfg, items)
                wall = time.perf_counter() - t0
                for (key, pair_id, s), rec in zip(chunk, recs):
                    records[key] = rec
                _save_checkpoint(args.out, payload)
                for (key, pair_id, s), rec in zip(chunk, recs):
                    print(
                        f"[REMED BATCH DONE] {pair_id[:2]} | {cfg.name:<26} | s{s} | "
                        f"A0={rec['acc_a_before']:.3f} A1={rec['acc_a_after']:.3f} "
                        f"B_ab={rec['acc_b_ab']:.3f} B_sc={rec['acc_b_scratch']:.3f} "
                        f"dAULC={rec['delta_aulc']:+.3f} Joint={rec['joint']:.3f} "
                        f"wall={wall:.1f}s ({wall/len(chunk):.1f}s/exp)",
                        flush=True,
                    )
        else:
            for key, pair_id, s in pending:
                t0 = time.perf_counter()
                rec = run_uan_transfer_seed(cfg, pair_id, SeedBundle.from_sweep_seed(s))
                wall = time.perf_counter() - t0
                records[key] = rec
                _save_checkpoint(args.out, payload)
                print(
                    f"[REMED CPU DONE] {pair_id[:2]} | {cfg.name:<26} | s{s} | "
                    f"B_ab={rec['acc_b_ab']:.3f} dAULC={rec['delta_aulc']:+.3f} Joint={rec['joint']:.3f} wall={wall:.1f}s",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

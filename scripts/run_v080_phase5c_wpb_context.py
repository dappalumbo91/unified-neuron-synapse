"""Phase 5C Work Package B (GPU-Batched): Inferred-Context Gap Diagnostic & Minimal Opt-In Remediation on P2.

Evaluates G_WC_CtxFastSlow and H_WC_CtxFastSlow on P2_Cap7_PartialConflict_Reuse (seeds 811-815, cuda_float64)
under baseline and separate single-change opt-in corrections (no task labels at eval, knowledge sharing preserved,
oracle upper bound + unknown-context + transition tests, <=0.050 criterion unchanged).
Since training uses oracle context (H(c)=0 -> conf=1.0), training is identical within each context_signature_mode;
each (model, signature_mode) is trained once and evaluated across all inference variants bit-identically.
Development-only (seeds 811-815); confirmation seeds 901-910 remain LOCKED.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Any, Dict, List

import numpy as np

from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork
from scripts.run_v080_phase5c2_dev import build_phase5c2_configs

OUT_PATH = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPB_CONTEXT.json")
SEEDS = [811, 812, 813, 814, 815]

# Grouped by signature_mode (only factor that changes context_prototypes during oracle-context training)
GROUPS = [
    ("default", [
        ("baseline_default", dict()),
        ("C2a_temp_T005_only", dict(context_infer_temp=0.05)),
        ("C2b_entropy_gate_only", dict(context_entropy_gate=True)),
    ]),
    ("pair_focused", [
        ("C1_repr_pair_focused_only", dict(context_signature_mode="pair_focused")),
        ("C3a_pair_T005", dict(context_signature_mode="pair_focused", context_infer_temp=0.05)),
        ("C3b_pair_T005_entgate", dict(context_signature_mode="pair_focused", context_infer_temp=0.05, context_entropy_gate=True)),
    ]),
]


def _train_and_eval_group(
    base_cfg: Phase5Config,
    sig_mode: str,
    variants: List[tuple[str, Dict[str, Any]]],
    sbs: List[SeedBundle],
    datasets: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    n_s = len(sbs)
    init_seeds = [sb.model_init_seed for sb in sbs]
    train_cfg = dataclasses.replace(base_cfg, name=f"{base_cfg.name}__{sig_mode}", context_signature_mode=sig_mode)
    bnet = BatchedPhase5TransferNetwork(train_cfg, init_seeds)

    te_a = [datasets[bi]["test_a"] for bi in range(n_s)]
    te_b = [datasets[bi]["test_b"] for bi in range(n_s)]
    te_unk = [datasets[bi]["unknown_trials"] for bi in range(n_s)]
    te_tr = [datasets[bi]["transition_trials"] for bi in range(n_s)]

    # Phase A
    for ti in range(len(datasets[0]["train_a"])):
        bnet.run_trial_batch([datasets[bi]["train_a"][ti] for bi in range(n_s)], learn=True)
    a0_ora = np.array([r["acc"] for r in bnet.evaluate_trials_batch(te_a, use_oracle_context=True)], dtype=np.float64)
    w_slow_after_a = bnet.w_slow.copy() if bnet.w_slow is not None else None
    route_after_a = bnet.routing_distribution().copy()
    bnet.consolidate_routing()
    bnet.consolidate_weights()

    # Phase B
    for ti in range(len(datasets[0]["train_b"])):
        bnet.run_trial_batch([datasets[bi]["train_b"][ti] for bi in range(n_s)], learn=True)

    w_slow_drift = float(np.mean(np.linalg.norm(bnet.w_slow - w_slow_after_a, axis=1))) if (bnet.w_slow is not None and w_slow_after_a is not None) else 0.0
    w_ctx_norm = float(np.mean([np.linalg.norm(bnet.w_ctx[bi]) for bi in range(n_s)])) if bnet.w_ctx is not None else 0.0
    route_drift = float(np.mean(np.linalg.norm(bnet.routing_distribution() - route_after_a, axis=(1, 2))))

    out_map: Dict[str, Dict[str, Any]] = {}
    for vname, kw in variants:
        vcfg = dataclasses.replace(base_cfg, name=f"{base_cfg.name}__{vname}", **kw)
        bnet.cfg = vcfg
        acc_meta = Phase5TransferNetwork(dataclasses.replace(vcfg, precision_mode="cpu_float64"), init_seeds[0]).accounting().to_dict()

        # Oracle evaluation (upper bound)
        res_a_ora = bnet.evaluate_trials_batch(te_a, use_oracle_context=True)
        res_b_ora = bnet.evaluate_trials_batch(te_b, use_oracle_context=True)

        # Inferred-context evaluation (NO task labels; reset context_state to uniform before each stream)
        bnet.context_state[:] = 1.0 / bnet.num_contexts
        res_a_inf = bnet.evaluate_trials_batch(te_a, use_oracle_context=False)
        bnet.context_state[:] = 1.0 / bnet.num_contexts
        res_b_inf = bnet.evaluate_trials_batch(te_b, use_oracle_context=False)
        bnet.context_state[:] = 1.0 / bnet.num_contexts
        res_unk = bnet.evaluate_trials_batch(te_unk, use_oracle_context=False)
        bnet.context_state[:] = 1.0 / bnet.num_contexts
        res_tr = bnet.evaluate_trials_batch(te_tr, use_oracle_context=False)

        a_ora = np.array([r["acc"] for r in res_a_ora], dtype=np.float64)
        b_ora = np.array([r["acc"] for r in res_b_ora], dtype=np.float64)
        a_inf = np.array([r["acc"] for r in res_a_inf], dtype=np.float64)
        b_inf = np.array([r["acc"] for r in res_b_inf], dtype=np.float64)
        unk_acc = np.array([r["acc"] for r in res_unk], dtype=np.float64)
        tr_acc = np.array([r["acc"] for r in res_tr], dtype=np.float64)
        cid_a = np.array([r["context_id_acc"] for r in res_a_inf], dtype=np.float64)
        cid_b = np.array([r["context_id_acc"] for r in res_b_inf], dtype=np.float64)
        cid_tr = np.array([r["context_id_acc"] for r in res_tr], dtype=np.float64)

        da = a_ora - a_inf
        db = b_ora - b_inf
        j_ora = 0.5 * (a_ora + b_ora)
        j_inf = 0.5 * (a_inf + b_inf)
        fgt_ora = a0_ora - a_ora
        fgt_inf = a0_ora - a_inf

        out_map[vname] = {
            "accounting": acc_meta,
            "acc_a_before_oracle": float(a0_ora.mean()),
            "oracle_a": float(a_ora.mean()),
            "oracle_b": float(b_ora.mean()),
            "oracle_joint": float(j_ora.mean()),
            "oracle_forgetting": float(fgt_ora.mean()),
            "inferred_a": float(a_inf.mean()),
            "inferred_b": float(b_inf.mean()),
            "inferred_joint": float(j_inf.mean()),
            "inferred_forgetting": float(fgt_inf.mean()),
            "gap_a_oracle_minus_inf": float(da.mean()),
            "gap_b_oracle_minus_inf": float(db.mean()),
            "max_gap": float(max(abs(da.mean()), abs(db.mean()))),
            "passes_005_gate": bool(abs(da.mean()) <= 0.050 and abs(db.mean()) <= 0.050),
            "ctx_id_acc_a": float(cid_a.mean()),
            "ctx_id_acc_b": float(cid_b.mean()),
            "ctx_id_acc_transition": float(cid_tr.mean()),
            "acc_unknown": float(unk_acc.mean()),
            "acc_transition": float(tr_acc.mean()),
            "w_slow_drift_l2": w_slow_drift,
            "w_ctx_norm_l2": w_ctx_norm,
            "route_drift_l2": route_drift,
            "per_seed_gap_a": [round(float(x), 4) for x in da],
            "per_seed_gap_b": [round(float(x), 4) for x in db],
        }
    return out_map


def main() -> None:
    t0 = time.perf_counter()
    cfgs = build_phase5c2_configs("cuda_float64")
    sbs = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", sb) for sb in sbs]
    out: Dict[str, Any] = {"pair": "P2_Cap7_PartialConflict_Reuse", "seeds": SEEDS, "results": {}}
    if OUT_PATH.exists():
        out = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    for base_name in ["G_WC_CtxFastSlow", "H_WC_CtxFastSlow"]:
        out["results"].setdefault(base_name, {})
        for sig_mode, variants in GROUPS:
            todo = [(vn, kw) for vn, kw in variants if vn not in out["results"][base_name]]
            if not todo:
                continue
            ts = time.perf_counter()
            rmap = _train_and_eval_group(cfgs[base_name], sig_mode, todo, sbs, datasets)
            elapsed = time.perf_counter() - ts
            for vn, r in rmap.items():
                out["results"][base_name][vn] = r
                print(
                    f"[WP-B] {base_name:18s} | {vn:26s} ({elapsed:5.1f}s) | "
                    f"Ora(A={r['oracle_a']:.3f},B={r['oracle_b']:.3f},J={r['oracle_joint']:.3f}) | "
                    f"Inf(A={r['inferred_a']:.3f},B={r['inferred_b']:.3f},J={r['inferred_joint']:.3f}) | "
                    f"dA={r['gap_a_oracle_minus_inf']:+.3f} dB={r['gap_b_oracle_minus_inf']:+.3f} "
                    f"idA={r['ctx_id_acc_a']:.3f} idB={r['ctx_id_acc_b']:.3f} unk={r['acc_unknown']:.3f} tr={r['acc_transition']:.3f} "
                    f"PASS={r['passes_005_gate']}",
                    flush=True,
                )
            OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"DONE WP-B in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

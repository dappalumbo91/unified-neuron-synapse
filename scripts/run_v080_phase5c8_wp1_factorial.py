"""Phase 5C.8 WP1: Complete Causal AIS x NMDA Factorial Comparison (+ AMPA-Matched Deconfounding).

Runs 42 matched conditions on 5 fresh inventory-verified dev seeds [2841..2845]:
  - Core 2x2x3x3 factorial (36 conditions):
      ais_mode in {adex, minimal_na}
      x nmda_enabled in {False, True} (5C.7 default 4.35 nS, 2 ms rise / 60 ms decay)
      x routing_mode in {learned, fixed_one_per_dendrite, randomized}
      x pair in {P2, P3, P3H}
  - AMPA-matched learned-routing deconfounding controls (6 conditions):
      ais_mode in {adex, minimal_na}, nmda_enabled=False,
      synapse_overrides={"g_bar_ampa_nS": 55.0} (13.75 nS/edge, matching nmda_enabled=True)
      x pair in {P2, P3, P3H}

Why the AMPA-matched control is critical:
  In ce6540b, legacy default learned routing (nmda=False, profile="default", fan_in=1)
  divides 55.0 by K twice (55/16 = 3.4375 nS/edge), whereas the opt-in branch (nmda=True)
  divides once (55/4 = 13.75 nS/edge). Running both the 5C.7-as-wired 2x2 AND the
  AMPA-matched 2x2 cleanly separates the 4x AMPA jump, pure NMDA, pure AIS, and AISxNMDA.

Runs sequentially (1 worker, cpu_float64, torch.set_num_threads(1)) to keep free RAM >= 1.5 GB.
Checkpoints incrementally after each condition.
"""
from __future__ import annotations

import dataclasses
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_phase5c2_dev import build_phase5c2_configs
from unified_neuron_synapse.network.eval_isolation import capture_network_snapshot, restore_network_snapshot
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS = [2841, 2842, 2843, 2844, 2845]
BUDGETS = [6, 12, 30, 60]
LOW_BUDGETS = [6, 12, 30]
CANON = dict(context_signature_mode="pair_focused", context_infer_temp=0.05)
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C8_WP1_FACTORIAL.json")
TCRIT = {4: 2.7764, 9: 2.2622, 14: 2.1448}


def ci95(vals: List[float]) -> List[float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return [round(m, 4), round(m, 4)]
    se = float(np.std(vals, ddof=1)) / math.sqrt(n)
    t = TCRIT.get(n - 1, 1.96)
    return [round(m - t * se, 4), round(m + t * se, 4)]


def _routing_cosine(r0: np.ndarray, r1: np.ndarray) -> float:
    a = r0.reshape(-1)
    b = r1.reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    return float(np.dot(a, b) / (na * nb))


def _routing_l2(r0: np.ndarray, r1: np.ndarray) -> float:
    return float(np.linalg.norm((r1 - r0).reshape(-1)))


def run_condition(cname: str, pair: str, cfg: Phase5Config, seeds: List[int]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(pair, sb) for sb in bundles]
    inits = [sb.model_init_seed for sb in bundles]

    net = BatchedPhase5TransferNetwork(cfg, inits)
    eff_ampa = float(net.syn_cfg.g_bar_nS)
    eff_nmda = float(net.syn_cfg.g_bar_nmda_nS)

    n_train_a = len(ds[0]["train_a"])
    spk_counts_a: List[List[float]] = [[] for _ in seeds]
    spk_counts_b: List[List[float]] = [[] for _ in seeds]
    first_spk_ms: List[List[float]] = [[] for _ in seeds]

    t_train_start = time.perf_counter()
    for i in range(n_train_a):
        outs = net.run_trial_batch([d["train_a"][i] for d in ds], learn=True, record_traces=True)
        for bi, o in enumerate(outs):
            spk_arr = o["traces"]["spk_out"]
            sp = float(np.sum(spk_arr))
            spk_counts_a[bi].append(sp)
            if sp > 0.0:
                spkt = o["traces"]["spkt_out"]
                valid = spkt[np.isfinite(spkt)]
                if len(valid) > 0:
                    first_spk_ms[bi].append(float(np.min(valid)))

    t_eval_acc = 0.0
    te = time.perf_counter()
    a0e = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    t_eval_acc += time.perf_counter() - te
    a0 = [float(e["acc"]) for e in a0e]

    r_pre = net.routing_logits.copy() if net.routing_logits is not None else None
    net.consolidate_routing()
    net.consolidate_weights()

    btr: Dict[int, List[float]] = {}
    bctx: Dict[int, List[float]] = {}
    for step in range(1, 61):
        outs = net.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True, record_traces=True)
        for bi, o in enumerate(outs):
            spk_arr = o["traces"]["spk_out"]
            sp = float(np.sum(spk_arr))
            spk_counts_b[bi].append(sp)
            if sp > 0.0:
                spkt = o["traces"]["spkt_out"]
                valid = spkt[np.isfinite(spkt)]
                if len(valid) > 0:
                    first_spk_ms[bi].append(float(np.min(valid)))
        if step in BUDGETS:
            te = time.perf_counter()
            ev = net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)
            t_eval_acc += time.perf_counter() - te
            btr[step] = [float(e["acc"]) for e in ev]
            bctx[step] = [float(e["context_id_acc"]) for e in ev]

    train_elapsed = time.perf_counter() - t_train_start - t_eval_acc
    r_post = net.routing_logits.copy() if net.routing_logits is not None else None

    # 5C.5 three evaluation modes from identical post-B60 snapshot:
    #   1) continuous_stream (canonical 5C.3 order: B60 oracle -> A_post inf -> A_post oracle)
    #   2) independent clones (fresh clone per test split, inferred context)
    #   3) oracle in its own independent clone
    te = time.perf_counter()
    snap = capture_network_snapshot(net)

    # 1) Canonical continuous stream (5C.3 order)
    bora = net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)
    a1e = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    a1o = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)
    a1 = [float(e["acc"]) for e in a1e]

    # 2) Independent snapshots (inferred context)
    restore_network_snapshot(net, snap)
    ind_a = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=False)
    restore_network_snapshot(net, snap)
    ind_b = net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)

    # 3) Isolated oracle snapshots
    restore_network_snapshot(net, snap)
    ora_a = net.evaluate_trials_batch([d["test_a"] for d in ds], use_oracle_context=True)
    restore_network_snapshot(net, snap)
    ora_b = net.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=True)
    t_eval_acc += time.perf_counter() - te

    # Scratch Task B baseline (identical architecture & init)
    sc = BatchedPhase5TransferNetwork(cfg, inits)
    bsc: Dict[int, List[float]] = {}
    for step in range(1, 61):
        sc.run_trial_batch([d["train_b"][step - 1] for d in ds], learn=True)
        if step in BUDGETS:
            ev = sc.evaluate_trials_batch([d["test_b"] for d in ds], use_oracle_context=False)
            bsc[step] = [float(e["acc"]) for e in ev]

    per_seed: Dict[str, Any] = {}
    for i, s in enumerate(seeds):
        aulc_tr = float(np.mean([btr[b][i] for b in BUDGETS]))
        aulc_sc = float(np.mean([bsc[b][i] for b in BUDGETS]))
        da = aulc_tr - aulc_sc
        lb = float(np.mean([btr[b][i] for b in LOW_BUDGETS])) - float(np.mean([bsc[b][i] for b in LOW_BUDGETS]))
        cos_r = _routing_cosine(r_pre[i], r_post[i]) if (r_pre is not None and r_post is not None) else 1.0
        l2_r = _routing_l2(r_pre[i], r_post[i]) if (r_pre is not None and r_post is not None) else 0.0
        all_spks = np.asarray(spk_counts_a[i] + spk_counts_b[i], dtype=np.float64)
        a_arr = np.asarray(spk_counts_a[i], dtype=np.float64)
        b_arr = np.asarray(spk_counts_b[i], dtype=np.float64)
        fsp = np.asarray(first_spk_ms[i], dtype=np.float64)
        per_seed[str(s)] = {
            "A_pre": a0[i],
            "A_post": a1[i],
            "Fgt": a0[i] - a1[i],
            "B60": btr[60][i],
            "B60_scratch": bsc[60][i],
            "Joint": 0.5 * (a1[i] + btr[60][i]),
            "AULC": aulc_tr,
            "AULC_scratch": aulc_sc,
            "dAULC": da,
            "low_budget_dAULC": lb,
            "infGap_A": float(a1o[i]["acc"]) - a1[i],
            "infGap_B": float(bora[i]["acc"]) - btr[60][i],
            "ctx_id_acc_A_post": float(a1e[i]["context_id_acc"]),
            "ctx_id_acc_B60": bctx[60][i],
            "eval3_ind_A_post": float(ind_a[i]["acc"]),
            "eval3_ind_B60": float(ind_b[i]["acc"]),
            "eval3_ora_A_post": float(ora_a[i]["acc"]),
            "eval3_ora_B60": float(ora_b[i]["acc"]),
            "cosR": cos_r,
            "routing_l2_drift": l2_r,
            "mean_spks_A": float(np.mean(a_arr)),
            "mean_spks_B": float(np.mean(b_arr)),
            "mean_spks_all": float(np.mean(all_spks)),
            "spk_count_std": float(np.std(all_spks)),
            "spk_count_p50": float(np.median(all_spks)),
            "spk_count_p90": float(np.percentile(all_spks, 90)),
            "first_spk_mean_ms": float(np.mean(fsp)) if len(fsp) > 0 else None,
            "first_spk_std_ms": float(np.std(fsp)) if len(fsp) > 0 else None,
            "first_spk_p50_ms": float(np.median(fsp)) if len(fsp) > 0 else None,
            "silent_rate_A": float(np.mean(a_arr == 0.0)),
            "silent_rate_B": float(np.mean(b_arr == 0.0)),
            "silent_rate_all": float(np.mean(all_spks == 0.0)),
            "curve": {str(b): btr[b][i] for b in BUDGETS},
            "curve_scratch": {str(b): bsc[b][i] for b in BUDGETS},
        }

    def _agg(k: str) -> float:
        vals = [per_seed[str(s)][k] for s in seeds if per_seed[str(s)][k] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    da_list = [per_seed[str(s)]["dAULC"] for s in seeds]
    lb_list = [per_seed[str(s)]["low_budget_dAULC"] for s in seeds]
    return {
        "pair": pair,
        "routing_mode": cfg.routing_mode,
        "ais_mode": cfg.ais_mode,
        "nmda_enabled": cfg.nmda_enabled,
        "synapse_overrides": cfg.synapse_overrides,
        "effective_g_bar_ampa_nS": eff_ampa,
        "effective_g_bar_nmda_nS": eff_nmda,
        "A_pre": _agg("A_pre"),
        "A_post": _agg("A_post"),
        "Fgt": _agg("Fgt"),
        "B60": _agg("B60"),
        "B60_scratch": _agg("B60_scratch"),
        "Joint": _agg("Joint"),
        "AULC": _agg("AULC"),
        "AULC_scratch": _agg("AULC_scratch"),
        "dAULC": _agg("dAULC"),
        "dAULC_pos": int(sum(1 for x in da_list if x > 0.0)),
        "dAULC_ci95": ci95(da_list),
        "low_budget_dAULC": _agg("low_budget_dAULC"),
        "low_budget_dAULC_ci95": ci95(lb_list),
        "infGap_A": _agg("infGap_A"),
        "infGap_B": _agg("infGap_B"),
        "ctx_id_acc_A_post": _agg("ctx_id_acc_A_post"),
        "ctx_id_acc_B60": _agg("ctx_id_acc_B60"),
        "eval3_ind_A_post": _agg("eval3_ind_A_post"),
        "eval3_ind_B60": _agg("eval3_ind_B60"),
        "eval3_ora_A_post": _agg("eval3_ora_A_post"),
        "eval3_ora_B60": _agg("eval3_ora_B60"),
        "cosR": _agg("cosR"),
        "routing_l2_drift": _agg("routing_l2_drift"),
        "mean_spks_all": _agg("mean_spks_all"),
        "silent_rate_all": _agg("silent_rate_all"),
        "first_spk_mean_ms": _agg("first_spk_mean_ms"),
        "train_elapsed_s": round(train_elapsed, 2),
        "eval_elapsed_s": round(t_eval_acc, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_seed": per_seed,
    }


def build_jobs() -> List[Tuple[str, str, Phase5Config]]:
    base5c2 = build_phase5c2_configs(precision="cpu_float64")
    p2_base = dataclasses.replace(
        base5c2["H_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        weight_tag_sharpen_power=2.0,
        weight_tag_quantile_floor=0.5,
        weight_ctx_full_plasticity=True,
        weight_fast_clip=1.0,
    )
    p3_base = dataclasses.replace(
        base5c2["G_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        temporal_feature_mode="two_window_dend",
    )

    jobs: List[Tuple[str, str, Phase5Config]] = []
    for tag, pair, base in [
        ("P2", "P2_Cap7_PartialConflict_Reuse", p2_base),
        ("P3", "P3_TemporalSequence_OrderTransfer", p3_base),
        ("P3H", "P3H_Dev_L1", p3_base),
    ]:
        for rtag, rmode in [("learned", "learned"), ("fixed", "fixed_one_per_dendrite"), ("random", "randomized")]:
            for ais in ("adex", "minimal_na"):
                for nmda_on, ntag in [(False, "nmdaOff"), (True, "nmdaOn")]:
                    cname = f"{tag}_{ais}_{ntag}_{rtag}"
                    jobs.append((
                        cname,
                        pair,
                        dataclasses.replace(
                            base,
                            name=cname,
                            routing_mode=rmode,
                            ais_mode=ais,
                            nmda_enabled=nmda_on,
                            synapse_profile="default",
                            fan_in_per_channel=1,
                        ),
                    ))
        # AMPA-matched learned-routing deconfounding control (13.75 nS/edge, NMDA off)
        for ais in ("adex", "minimal_na"):
            cname = f"{tag}_{ais}_nmdaOff_ampaMatched_learned"
            jobs.append((
                cname,
                pair,
                dataclasses.replace(
                    base,
                    name=cname,
                    routing_mode="learned",
                    ais_mode=ais,
                    nmda_enabled=False,
                    synapse_profile="default",
                    fan_in_per_channel=1,
                    synapse_overrides={"g_bar_ampa_nS": 55.0},
                ),
            ))
    return jobs


def compute_factorial_effects(results: Dict[str, Any], seeds: List[int]) -> Dict[str, Any]:
    def _vec(cname: str, metric: str) -> np.ndarray:
        return np.asarray([results[cname]["per_seed"][str(s)][metric] for s in seeds], dtype=np.float64)

    def _stat(v: np.ndarray) -> Dict[str, Any]:
        return {"mean": round(float(np.mean(v)), 4), "ci95": ci95(v.tolist())}

    effects: Dict[str, Any] = {"as_wired_2x2": {}, "ampa_matched_learned_2x2": {}, "ampa_4x_jump_effect": {}}
    metrics = ["dAULC", "B60", "Joint", "Fgt", "silent_rate_all"]

    for tag in ("P2", "P3", "P3H"):
        for rtag in ("learned", "fixed", "random"):
            k00 = f"{tag}_adex_nmdaOff_{rtag}"
            k01 = f"{tag}_adex_nmdaOn_{rtag}"
            k10 = f"{tag}_minimal_na_nmdaOff_{rtag}"
            k11 = f"{tag}_minimal_na_nmdaOn_{rtag}"
            if not all(k in results for k in (k00, k01, k10, k11)):
                continue
            block = {}
            for m in metrics:
                y00, y01, y10, y11 = _vec(k00, m), _vec(k01, m), _vec(k10, m), _vec(k11, m)
                ais_main = 0.5 * ((y10 - y00) + (y11 - y01))
                nmda_main = 0.5 * ((y01 - y00) + (y11 - y10))
                inter = (y11 - y10) - (y01 - y00)
                block[m] = {"ais_main": _stat(ais_main), "nmda_main": _stat(nmda_main), "ais_x_nmda": _stat(inter)}
            effects["as_wired_2x2"][f"{tag}_{rtag}"] = block

        # AMPA-matched learned 2x2 (all 4 cells at 13.75 nS/edge AMPA)
        m00 = f"{tag}_adex_nmdaOff_ampaMatched_learned"
        m01 = f"{tag}_adex_nmdaOn_learned"
        m10 = f"{tag}_minimal_na_nmdaOff_ampaMatched_learned"
        m11 = f"{tag}_minimal_na_nmdaOn_learned"
        if all(k in results for k in (m00, m01, m10, m11)):
            block = {}
            for m in metrics:
                y00, y01, y10, y11 = _vec(m00, m), _vec(m01, m), _vec(m10, m), _vec(m11, m)
                ais_main = 0.5 * ((y10 - y00) + (y11 - y01))
                nmda_main = 0.5 * ((y01 - y00) + (y11 - y10))
                inter = (y11 - y10) - (y01 - y00)
                block[m] = {"ais_main": _stat(ais_main), "nmda_main": _stat(nmda_main), "ais_x_nmda": _stat(inter)}
            effects["ampa_matched_learned_2x2"][tag] = block

        # Isolated 4x AMPA conductance jump (13.75 vs 3.4375 nS, NMDA off, learned)
        for ais in ("adex", "minimal_na"):
            lo = f"{tag}_{ais}_nmdaOff_learned"
            hi = f"{tag}_{ais}_nmdaOff_ampaMatched_learned"
            if lo in results and hi in results:
                effects["ampa_4x_jump_effect"][f"{tag}_{ais}"] = {
                    m: _stat(_vec(hi, m) - _vec(lo, m)) for m in metrics
                }
    return effects


def main() -> None:
    t_start = time.perf_counter()
    jobs = build_jobs()
    results: Dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            if prev.get("seeds") == SEEDS:
                results = prev.get("conditions", {})
                print(f"Resuming WP1 with {len(results)}/{len(jobs)} completed conditions", flush=True)
        except Exception:
            results = {}

    print(f"Phase 5C.8 WP1 factorial: {len(jobs)} conditions x {len(SEEDS)} fresh dev seeds {SEEDS} (sequential, 1 thread)", flush=True)
    for idx, (cname, pair, cfg) in enumerate(jobs, 1):
        if cname in results:
            continue
        res = run_condition(cname, pair, cfg, SEEDS)
        results[cname] = res
        print(
            f"  [{idx:02d}/{len(jobs)}] {cname:42s} | gA={res['effective_g_bar_ampa_nS']:5.2f} gN={res['effective_g_bar_nmda_nS']:4.2f} "
            f"| J={res['Joint']:.3f} B60={res['B60']:.3f} Fgt={res['Fgt']:+.3f} dA={res['dAULC']:+.4f}({res['dAULC_pos']}/5) "
            f"sil={res['silent_rate_all']*100:.1f}% ({res['elapsed_s']}s)",
            flush=True,
        )
        ordered = {c: results[c] for c, _, _ in jobs if c in results}
        payload = {
            "phase": "5C.8",
            "work_package": "WP1_causal_ais_nmda_factorial",
            "seeds": SEEDS,
            "budgets": BUDGETS,
            "low_budgets": LOW_BUDGETS,
            "protocol": {
                "precision_mode": "cpu_float64",
                "context_signature_mode": "pair_focused",
                "context_infer_temp": 0.05,
                "eval_modes": ["continuous_stream_5c3", "independent_clones_5c5", "oracle_clone_5c5"],
                "full_plasticity_weight_fast_clip": 1.0,
            },
            "environment": {"python": platform.python_version(), "torch": torch.__version__},
            "completed_count": len(ordered),
            "total_count": len(jobs),
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "conditions": ordered,
            "factorial_effects": compute_factorial_effects(ordered, SEEDS) if len(ordered) == len(jobs) else {},
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"WP1 COMPLETE in {round(time.perf_counter() - t_start, 2)}s", flush=True)


if __name__ == "__main__":
    main()

"""AMPA Normalization Correction Revalidation Runner (Part A).

Revalidates all affected default-profile learned-routing conditions after fixing
the 1/K double-division bug in phase5_transfer.py (3.4375 nS -> 13.75 nS at K=4):
  1. Paired 5-seed before/after comparison on 5C.8 dev seeds [2841..2845]
     (P2, P3, P3-H x {adex, minimal_na}, NMDA off, learned routing, default profile),
     plus unconsolidated-routing control on P2 for Gate 4.
  2. Fresh 10-seed dev replication on inventory-verified seeds [2861..2870]
     (confirmation seeds 901..910 remain strictly locked) across P2, P3, P3-H,
     plus Gate 4 unconsolidated control and Gate 5 oracle-vs-inferred checks.
  3. Gate 6 numerical checks (NaN/Inf, scalar-vs-batched, CPU-vs-CUDA float64).

Runs sequentially (cpu_float64, torch.set_num_threads(1)), checks free RAM >= 1.5 GB
before each condition, and checkpoints incrementally after every condition.
"""
from __future__ import annotations

import ctypes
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
from scripts.run_v080_phase5c8_wp1_factorial import BUDGETS, CANON, LOW_BUDGETS, ci95, run_condition
from scripts.run_v080_phase5c8_wp5_dev_replication import eval_gate5_oracle_vs_inferred, recompute_ci10
from unified_neuron_synapse.network.phase5_transfer import (
    Phase5Config,
    Phase5TransferNetwork,
    SeedBundle,
    generate_pair_dataset,
)
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

SEEDS_5 = [2841, 2842, 2843, 2844, 2845]
SEEDS_10 = [2861, 2862, 2863, 2864, 2865, 2866, 2867, 2868, 2869, 2870]
WP1_REF_PATH = Path("docs/validation/V0_8_0_PHASE5C8_WP1_FACTORIAL.json")
OUT_PATH = Path("docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json")
PROGRESS_LOG = Path(__file__).resolve().parents[2] / "_ampa_fix" / "revalidation.log"


def free_ram_gb() -> float:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / (1024.0 ** 3)
    return 99.0


def wait_for_ram(min_gb: float = 1.5) -> None:
    while True:
        avail = free_ram_gb()
        if avail >= min_gb:
            return
        log(f"RAM low ({avail:.2f} GB < {min_gb:.2f} GB); waiting 60s...")
        time.sleep(60)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with PROGRESS_LOG.open("a", encoding="utf-8") as f:
            f.write(line + chr(10))
    except Exception:
        pass


def build_configs() -> Dict[str, Tuple[str, Phase5Config]]:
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
        routing_mode="learned",
        synapse_profile="default",
        fan_in_per_channel=1,
        nmda_enabled=False,
        synapse_overrides=None,
    )
    p3_base = dataclasses.replace(
        base5c2["G_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        temporal_feature_mode="two_window_dend",
        routing_mode="learned",
        synapse_profile="default",
        fan_in_per_channel=1,
        nmda_enabled=False,
        synapse_overrides=None,
    )
    out: Dict[str, Tuple[str, Phase5Config]] = {}
    for tag, pair, base in [
        ("P2", "P2_Cap7_PartialConflict_Reuse", p2_base),
        ("P3", "P3_TemporalSequence_OrderTransfer", p3_base),
        ("P3H", "P3H_Dev_L1", p3_base),
    ]:
        for ais in ("adex", "minimal_na"):
            cname = f"{tag}_{ais}_nmdaOff_learned"
            out[cname] = (pair, dataclasses.replace(base, name=cname, ais_mode=ais))
    # Unconsolidated routing control on P2 for Gate 4 drift reduction
    out["P2_adex_nmdaOff_learned_noCons"] = (
        "P2_Cap7_PartialConflict_Reuse",
        dataclasses.replace(
            p2_base,
            name="P2_adex_nmdaOff_learned_noCons",
            ais_mode="adex",
            routing_consolidation_mode="none",
        ),
    )
    out["P2_minimal_na_nmdaOff_learned_noCons"] = (
        "P2_Cap7_PartialConflict_Reuse",
        dataclasses.replace(
            p2_base,
            name="P2_minimal_na_nmdaOff_learned_noCons",
            ais_mode="minimal_na",
            routing_consolidation_mode="none",
        ),
    )
    return out


def compute_paired_deltas(pre: Dict[str, Any], post: Dict[str, Any], seeds: List[int]) -> Dict[str, Any]:
    metrics = ["A_pre", "A_post", "Fgt", "B60", "Joint", "dAULC"]
    out: Dict[str, Any] = {}
    for m in metrics:
        diffs = [float(post["per_seed"][str(s)][m]) - float(pre["per_seed"][str(s)][m]) for s in seeds]
        pre_vals = [float(pre["per_seed"][str(s)][m]) for s in seeds]
        post_vals = [float(post["per_seed"][str(s)][m]) for s in seeds]
        out[m] = {
            "pre_mean": round(float(np.mean(pre_vals)), 4),
            "post_mean": round(float(np.mean(post_vals)), 4),
            "delta_mean": round(float(np.mean(diffs)), 4),
            "delta_ci95": ci95(diffs),
            "pos_seeds": int(sum(d > 0 for d in diffs)),
            "neg_seeds": int(sum(d < 0 for d in diffs)),
        }
    return out


def run_gate6_checks() -> Dict[str, Any]:
    torch.set_num_threads(1)
    sb = SeedBundle.from_sweep_seed(2861)
    ds = generate_pair_dataset("P3H_Dev_L1", sb)
    res: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available()), "modes": {}}
    for ais in ("adex", "minimal_na"):
        cfg_cpu = Phase5Config(
            name=f"g6_{ais}_cpu",
            routing_mode="learned",
            num_dendrites=4,
            ais_mode=ais,
            nmda_enabled=False,
            synapse_profile="default",
            fan_in_per_channel=1,
            dendritic_mode="gidon_dcaap",
            dcaap_use_m_kinetics=True,
            dcaap_tau_m_ms=2.0,
            precision_mode="cpu_float64",
        )
        snet = Phase5TransferNetwork(cfg_cpu, sb.model_init_seed)
        bnet_cpu = BatchedPhase5TransferNetwork(cfg_cpu, [sb.model_init_seed])
        sb_preds_match = True
        for i in range(5):
            so = snet.run_trial(ds["train_a"][i], learn=True)
            bo = bnet_cpu.run_trial_batch([ds["train_a"][i]], learn=True)[0]
            if int(so["pred"]) != int(bo["pred"]):
                sb_preds_match = False
        s_w = np.asarray([float(s.w) for s in snet.core.net.synapses], dtype=np.float64)
        b_w = bnet_cpu.w.cpu().numpy()[0]
        sb_w_max_diff = float(np.max(np.abs(s_w - b_w)))

        entry: Dict[str, Any] = {
            "effective_g_bar_ampa_nS": float(bnet_cpu.syn_cfg.g_bar_nS),
            "scalar_vs_batched_preds_match": sb_preds_match,
            "scalar_vs_batched_weight_max_diff": sb_w_max_diff,
            "nan_or_inf": bool(not np.all(np.isfinite(b_w))),
        }

        if torch.cuda.is_available():
            cfg_cuda = dataclasses.replace(cfg_cpu, name=f"g6_{ais}_cuda", precision_mode="cuda_float64")
            b_cpu2 = BatchedPhase5TransferNetwork(cfg_cpu, [sb.model_init_seed])
            b_gpu2 = BatchedPhase5TransferNetwork(cfg_cuda, [sb.model_init_seed])
            pred_agree = 0
            spk_agree = 0
            max_v_diff = 0.0
            n_trials = 10
            for i in range(n_trials):
                oc = b_cpu2.run_trial_batch([ds["train_a"][i]], learn=True, record_traces=True)[0]
                og = b_gpu2.run_trial_batch([ds["train_a"][i]], learn=True, record_traces=True)[0]
                if int(oc["pred"]) == int(og["pred"]):
                    pred_agree += 1
                if np.array_equal(oc["traces"]["spk_out"], og["traces"]["spk_out"]):
                    spk_agree += 1
                vc = np.asarray(oc["traces"]["v_out"], dtype=np.float64)
                vg = np.asarray(og["traces"]["v_out"], dtype=np.float64)
                max_v_diff = max(max_v_diff, float(np.max(np.abs(vc - vg))))
            w_diff = float(np.max(np.abs(b_cpu2.w.cpu().numpy() - b_gpu2.w.cpu().numpy())))
            entry["cpu_vs_cuda_trials"] = n_trials
            entry["cpu_vs_cuda_pred_agree"] = f"{pred_agree}/{n_trials}"
            entry["cpu_vs_cuda_spk_agree"] = f"{spk_agree}/{n_trials}"
            entry["cpu_vs_cuda_max_v_out_diff_mV"] = max_v_diff
            entry["cpu_vs_cuda_max_weight_diff"] = w_diff
            entry["cpu_vs_cuda_strict_1e9_pass"] = max_v_diff <= 1e-9 and w_diff <= 1e-9
        res["modes"][ais] = entry
    return res


def save(data: Dict[str, Any]) -> None:
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    if OUT_PATH.exists():
        data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        data = {
            "phase": "v0.8.0-ampa-normalization-correction",
            "title": "Learned-Routing AMPA Conductance Normalization Correction Revalidation",
            "seeds_paired_5": SEEDS_5,
            "seeds_fresh_10": SEEDS_10,
            "confirmation_seeds_locked": "901-910 untouched",
            "protocol": {
                "budgets": BUDGETS,
                "low_budgets": LOW_BUDGETS,
                "canonical_p2": {**CANON, "eval_order": "5c3", "weight_fast_clip": 1.0},
                "precision": "cpu_float64",
                "torch_num_threads": 1,
            },
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "platform": platform.platform(),
            },
            "paired_5seed": {},
            "paired_before_after": {},
            "paired_vs_5c8_ampaMatched_check": {},
            "fresh_10seed": {},
            "gate5_10seed": {},
            "gate4_summary": {},
            "gate6_checks": {},
            "revised_gates": {},
        }

    cfgs = build_configs()
    wp1_ref = json.loads(WP1_REF_PATH.read_text(encoding="utf-8"))["conditions"]

    # 1. Paired 5-seed runs on 2841-2845
    for cname, (pair, cfg) in cfgs.items():
        if cname in data["paired_5seed"]:
            log(f"[SKIP paired-5] {cname}")
            continue
        wait_for_ram(1.5)
        log(f"[RUN paired-5] {cname} ({pair}) free_ram={free_ram_gb():.2f} GB")
        res = run_condition(cname, pair, cfg, SEEDS_5)
        data["paired_5seed"][cname] = res
        save(data)
        log(f"[DONE paired-5] {cname}: J={res['Joint']} Fgt={res['Fgt']} B60={res['B60']} dAULC={res['dAULC']} g_ampa={res['effective_g_bar_ampa_nS']}")

    # Compute paired before/after deltas & 5C.8 ampaMatched identity check
    for tag in ("P2", "P3", "P3H"):
        for ais in ("adex", "minimal_na"):
            cname = f"{tag}_{ais}_nmdaOff_learned"
            ampa_m = f"{tag}_{ais}_nmdaOff_ampaMatched_learned"
            data["paired_before_after"][cname] = compute_paired_deltas(
                wp1_ref[cname], data["paired_5seed"][cname], SEEDS_5
            )
            # Check exact match vs 5C.8 ampaMatched control
            max_diff = 0.0
            for s in SEEDS_5:
                for m in ("A_pre", "A_post", "Fgt", "B60", "Joint", "dAULC"):
                    d = abs(float(data["paired_5seed"][cname]["per_seed"][str(s)][m]) - float(wp1_ref[ampa_m]["per_seed"][str(s)][m]))
                    max_diff = max(max_diff, d)
            data["paired_vs_5c8_ampaMatched_check"][cname] = {
                "max_abs_diff_vs_5c8_ampaMatched": max_diff,
                "exact_match": max_diff < 1e-12,
            }
    save(data)

    # 2. Fresh 10-seed runs on 2861-2870
    for cname, (pair, cfg) in cfgs.items():
        if cname in data["fresh_10seed"]:
            log(f"[SKIP fresh-10] {cname}")
            continue
        wait_for_ram(1.5)
        log(f"[RUN fresh-10] {cname} ({pair}) free_ram={free_ram_gb():.2f} GB")
        res = recompute_ci10(run_condition(cname, pair, cfg, SEEDS_10), SEEDS_10)
        data["fresh_10seed"][cname] = res
        save(data)
        log(f"[DONE fresh-10] {cname}: J={res['Joint']} Fgt={res['Fgt']} B60={res['B60']} dAULC={res['dAULC']} g_ampa={res['effective_g_bar_ampa_nS']}")

    # 3. Gate 5 on 10 fresh seeds (P2 and P3H x adex, minimal_na)
    for cname in (
        "P2_adex_nmdaOff_learned",
        "P2_minimal_na_nmdaOff_learned",
        "P3H_adex_nmdaOff_learned",
        "P3H_minimal_na_nmdaOff_learned",
    ):
        if cname in data["gate5_10seed"]:
            log(f"[SKIP gate5] {cname}")
            continue
        wait_for_ram(1.5)
        pair, cfg = cfgs[cname]
        log(f"[RUN gate5] {cname}")
        data["gate5_10seed"][cname] = eval_gate5_oracle_vs_inferred(pair, cfg, SEEDS_10)
        save(data)
        log(f"[DONE gate5] {cname}: {data['gate5_10seed'][cname]}")

    # 4. Gate 4 drift reduction summary (5-seed and 10-seed)
    for label, store in [("paired_5seed", data["paired_5seed"]), ("fresh_10seed", data["fresh_10seed"])]:
        g4_entry: Dict[str, Any] = {}
        for ais in ("adex", "minimal_na"):
            c_cons = store[f"P2_{ais}_nmdaOff_learned"]
            c_nocons = store[f"P2_{ais}_nmdaOff_learned_noCons"]
            l2_cons = float(c_cons["routing_l2_drift"])
            l2_nocons = float(c_nocons["routing_l2_drift"])
            cos_cons = float(c_cons["cosR"])
            cos_nocons = float(c_nocons["cosR"])
            drift_red = (1.0 - (l2_cons / l2_nocons)) if l2_nocons > 1e-12 else 0.0
            g4_entry[ais] = {
                "l2_consolidated": round(l2_cons, 4),
                "l2_unconsolidated": round(l2_nocons, 4),
                "drift_reduction_pct": round(100.0 * drift_red, 2),
                "cosine_consolidated": round(cos_cons, 6),
                "cosine_unconsolidated": round(cos_nocons, 6),
                "gate4_pass": bool(drift_red >= 0.35 and cos_cons >= 0.970),
            }
        data["gate4_summary"][label] = g4_entry
    save(data)

    # 5. Gate 6 checks
    if not data["gate6_checks"]:
        wait_for_ram(1.5)
        log("[RUN gate6]")
        data["gate6_checks"] = run_gate6_checks()
        save(data)
        log(f"[DONE gate6] {data['gate6_checks']}")

    # 6. Revised gate table (fresh 10-seed 2861-2870 primary)
    f10 = data["fresh_10seed"]
    p2_adex = f10["P2_adex_nmdaOff_learned"]
    p2_na = f10["P2_minimal_na_nmdaOff_learned"]
    p3h_adex = f10["P3H_adex_nmdaOff_learned"]
    p3h_na = f10["P3H_minimal_na_nmdaOff_learned"]
    p3_adex = f10["P3_adex_nmdaOff_learned"]
    p3_na = f10["P3_minimal_na_nmdaOff_learned"]

    def _g1(c: Dict[str, Any]) -> Dict[str, Any]:
        ok = (c["Joint"] >= 0.930) and (c["Fgt"] <= 0.030) and (c["B60"] >= 0.70)
        return {"Joint": c["Joint"], "Fgt": c["Fgt"], "B60": c["B60"], "pass": bool(ok)}

    def _g2(c: Dict[str, Any]) -> Dict[str, Any]:
        pos = int(sum(float(v["dAULC"]) > 0 for v in c["per_seed"].values()))
        ci = c["dAULC_ci95_df9"]
        ok = (c["dAULC"] >= 0.020) and (pos >= 7) and (ci[0] > 0.0)
        return {"dAULC": c["dAULC"], "pos_seeds": f"{pos}/10", "ci95": ci, "pass": bool(ok)}

    def _g3(c: Dict[str, Any]) -> Dict[str, Any]:
        pos = int(sum(float(v["dAULC"]) > 0 for v in c["per_seed"].values()))
        ok = (c["dAULC"] >= 0.030) and (pos >= 7) and (c["B60"] >= 0.920)
        return {"dAULC": c["dAULC"], "pos_seeds": f"{pos}/10", "B60": c["B60"], "ci95": c["dAULC_ci95_df9"], "pass": bool(ok)}

    data["revised_gates"] = {
        "G1_P2_adex": _g1(p2_adex),
        "G1_P2_minimal_na": _g1(p2_na),
        "G2_P2_adex": _g2(p2_adex),
        "G2_P2_minimal_na": _g2(p2_na),
        "G3_P3H_adex": _g3(p3h_adex),
        "G3_P3H_minimal_na": _g3(p3h_na),
        "G3_P3_adex": _g3(p3_adex),
        "G3_P3_minimal_na": _g3(p3_na),
        "G4_10seed": data["gate4_summary"]["fresh_10seed"],
        "G5_10seed": data["gate5_10seed"],
        "G6": data["gate6_checks"],
    }
    data["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    save(data)
    log(f"ALL REVALIDATION COMPLETE in {data['total_elapsed_s']}s")


if __name__ == "__main__":
    main()

"""Phase 5C.8 WP3: Human Synapse-Profile Component Decomposition.

Part A: Exact reproduction of Phase 5C.7 full_hunt_fi8_learned and full_planert_fi8_learned
        on seeds [831..835] (P3 and P3-H) vs V0_8_0_PHASE5C7_OPTIN_AIS_RESULTS.json.
Part B: Controlled single-property component ablations on fresh dev seeds [2841..2845]
        (P3 and P3-H, learned routing, minimal_na), changing ONE property at a time from
        each human L2/3 profile toward the default-synapse minimal_na+NMDA winner:
          - full_fi8 (baseline)
          - swap_ampa_g_to_default (total channel AMPA = 55.0 nS -> 13.75 nS/edge)
          - swap_nmda_g_to_default (total channel NMDA = 4.35 nS -> 1.0875 nS/edge)
          - ablate_nmda_off (nmda_enabled=False)
          - swap_ampa_kinetics_to_default (tau_rise=0.0, tau_decay=6.0)
          - swap_nmda_kinetics_fast (tau_decay_nmda=20.0 ms)
          - swap_stp_to_default (u=0.35, tau_f=100, tau_d=150)
          - swap_delay_to_default (delay=1.0 ms, Planert)
          - fan_in_1 and fan_in_4 (conductance scaling ablation)
          - fixed_routing comparator (routing interaction)

Explicit provenance note: fan_in_per_channel multiplies edge conductance (lumped scaling)
and is NOT eight independently dynamic biological contacts. Explicit multi-contact modeling
is not attempted in 5C.8 because per-contact release state, asynchronous release, and
per-contact STDP/consolidation require a dedicated multi-contact synapse architecture.
"""
from __future__ import annotations

import dataclasses
import json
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
from scripts.run_v080_phase5c8_wp1_factorial import run_condition, ci95
from unified_neuron_synapse.network.phase5_transfer import Phase5Config

REPRO_SEEDS = [831, 832, 833, 834, 835]
FRESH_SEEDS = [2841, 2842, 2843, 2844, 2845]
CANON = dict(context_signature_mode="pair_focused", context_infer_temp=0.05)
OUT_PATH = Path("docs/validation/V0_8_0_PHASE5C8_WP3_PROFILE_ABLATION.json")
REF_5C7_PATH = Path("docs/validation/V0_8_0_PHASE5C7_OPTIN_AIS_RESULTS.json")


def build_p3_base() -> Phase5Config:
    base5c2 = build_phase5c2_configs(precision="cpu_float64")
    return dataclasses.replace(
        base5c2["G_WC_CtxFastSlow"],
        **CANON,
        dendritic_mode="gidon_dcaap",
        dcaap_use_m_kinetics=True,
        dcaap_tau_m_ms=2.0,
        temporal_feature_mode="two_window_dend",
        ais_mode="minimal_na",
    )


def build_ablation_jobs(p3_base: Phase5Config) -> List[Tuple[str, str, Phase5Config]]:
    jobs: List[Tuple[str, str, Phase5Config]] = []
    profiles = [
        ("hunt", "human_l23_hunt_slowap_like", False),
        ("planert", "human_l23_planert_fastap_like", True),
    ]
    for tag, pair in [("P3", "P3_TemporalSequence_OrderTransfer"), ("P3H", "P3H_Dev_L1")]:
        for ptag, pname, has_delay_diff in profiles:
            base_prof = dataclasses.replace(
                p3_base,
                routing_mode="learned",
                nmda_enabled=True,
                synapse_profile=pname,
                fan_in_per_channel=8,
            )
            ablations: List[Tuple[str, Dict[str, Any]]] = [
                ("full_fi8", {}),
                ("swap_ampa_g_to_default", {"synapse_overrides": {"g_bar_ampa_nS": 55.0 / 8.0}}),
                ("swap_nmda_g_to_default", {"synapse_overrides": {"g_bar_nmda_nS": 4.35 / 8.0}}),
                ("ablate_nmda_off", {"nmda_enabled": False}),
                ("swap_ampa_kinetics_to_default", {"synapse_overrides": {"tau_rise_ampa_ms": 0.0, "tau_decay_ampa_ms": 6.0}}),
                ("swap_nmda_kinetics_fast", {"synapse_overrides": {"tau_decay_nmda_ms": 20.0}}),
                ("swap_stp_to_default", {"synapse_overrides": {"u_baseline": 0.35, "tau_f_ms": 100.0, "tau_d_ms": 150.0}}),
                ("fan_in_4", {"fan_in_per_channel": 4}),
                ("fan_in_1", {"fan_in_per_channel": 1}),
                ("fixed_routing", {"routing_mode": "fixed_one_per_dendrite"}),
            ]
            if has_delay_diff:
                ablations.insert(7, ("swap_delay_to_default", {"synapse_overrides": {"delay_ms": 1.0}}))
            for aname, kw in ablations:
                cname = f"{tag}_{ptag}_{aname}"
                jobs.append((cname, pair, dataclasses.replace(base_prof, name=cname, **kw)))
    return jobs


def main() -> None:
    t0 = time.perf_counter()
    p3_base = build_p3_base()

    # Part A: Exact 5C.7 reproduction check on seeds 831-835
    ref5c7 = json.loads(REF_5C7_PATH.read_text(encoding="utf-8"))["conditions"]
    repro_check: Dict[str, Any] = {}
    repro_specs = [
        ("P3_full_hunt_fi8_learned", "P3_TemporalSequence_OrderTransfer", "human_l23_hunt_slowap_like"),
        ("P3H_full_hunt_fi8_learned", "P3H_Dev_L1", "human_l23_hunt_slowap_like"),
        ("P3_full_planert_fi8_learned", "P3_TemporalSequence_OrderTransfer", "human_l23_planert_fastap_like"),
        ("P3H_full_planert_fi8_learned", "P3H_Dev_L1", "human_l23_planert_fastap_like"),
    ]
    print("WP3 Part A: Exact 5C.7 reproduction on seeds 831-835...", flush=True)
    for cname, pair, pname in repro_specs:
        cfg = dataclasses.replace(
            p3_base, name=cname, routing_mode="learned", nmda_enabled=True, synapse_profile=pname, fan_in_per_channel=8
        )
        res = run_condition(cname, pair, cfg, REPRO_SEEDS)
        ref = ref5c7[cname]
        diffs = {
            k: round(abs(float(res[k]) - float(ref[k])), 8)
            for k in ("Joint", "B60", "Fgt", "dAULC", "silent_rate_all")
        }
        exact = all(v == 0.0 for v in diffs.values())
        repro_check[cname] = {"exact_match": exact, "max_abs_diff": max(diffs.values()), "diffs": diffs, "dAULC": res["dAULC"], "B60": res["B60"]}
        print(f"  REPRO {cname:32s} | exact={exact} max_diff={max(diffs.values()):.2e} dA={res['dAULC']:+.4f} B60={res['B60']:.3f}", flush=True)

    # Part B: Single-property component ablations on fresh dev seeds 2841-2845
    jobs = build_ablation_jobs(p3_base)
    results: Dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            if prev.get("fresh_seeds") == FRESH_SEEDS:
                results = prev.get("ablations", {})
                print(f"Resuming WP3 Part B with {len(results)}/{len(jobs)} completed", flush=True)
        except Exception:
            results = {}

    print(f"WP3 Part B: {len(jobs)} single-property ablations on fresh seeds {FRESH_SEEDS}...", flush=True)
    for idx, (cname, pair, cfg) in enumerate(jobs, 1):
        if cname in results:
            continue
        res = run_condition(cname, pair, cfg, FRESH_SEEDS)
        results[cname] = res
        print(
            f"  [{idx:02d}/{len(jobs)}] {cname:38s} | gA={res['effective_g_bar_ampa_nS']:5.2f} gN={res['effective_g_bar_nmda_nS']:4.2f} "
            f"| B60={res['B60']:.3f} dA={res['dAULC']:+.4f}({res['dAULC_pos']}/5) sil={res['silent_rate_all']*100:.1f}% ({res['elapsed_s']}s)",
            flush=True,
        )
        # Compute paired delta vs full_fi8 baseline
        deltas = {}
        for tag in ("P3", "P3H"):
            for ptag in ("hunt", "planert"):
                base_k = f"{tag}_{ptag}_full_fi8"
                if base_k not in results:
                    continue
                b_da = np.asarray([results[base_k]["per_seed"][str(s)]["dAULC"] for s in FRESH_SEEDS])
                b_b60 = np.asarray([results[base_k]["per_seed"][str(s)]["B60"] for s in FRESH_SEEDS])
                for k, v in results.items():
                    if k.startswith(f"{tag}_{ptag}_") and k != base_k:
                        v_da = np.asarray([v["per_seed"][str(s)]["dAULC"] for s in FRESH_SEEDS])
                        v_b60 = np.asarray([v["per_seed"][str(s)]["B60"] for s in FRESH_SEEDS])
                        deltas[k] = {
                            "delta_dAULC": round(float(np.mean(v_da - b_da)), 4),
                            "delta_dAULC_ci95": ci95((v_da - b_da).tolist()),
                            "delta_B60": round(float(np.mean(v_b60 - b_b60)), 4),
                            "delta_B60_ci95": ci95((v_b60 - b_b60).tolist()),
                        }
        payload = {
            "phase": "5C.8",
            "work_package": "WP3_human_profile_decomposition",
            "repro_seeds": REPRO_SEEDS,
            "fresh_seeds": FRESH_SEEDS,
            "lumped_fan_in_caveat": "fan_in_per_channel multiplies edge conductance (lumped scaling) and is NOT eight independently dynamic biological contacts. Explicit multi-contact modeling was not attempted in 5C.8 because per-contact release state, asynchronous release, and per-contact STDP/consolidation require a dedicated multi-contact synapse architecture.",
            "reproduction_5c7": repro_check,
            "completed_count": len(results),
            "total_count": len(jobs),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "ablations": {c: results[c] for c, _, _ in jobs if c in results},
            "paired_deltas_vs_full_fi8": deltas,
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"WP3 COMPLETE in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()

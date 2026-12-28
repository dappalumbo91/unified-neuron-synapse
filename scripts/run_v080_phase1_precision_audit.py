"""v0.8.0 Phase 1: Precision Policy & Mixed-Precision Audit.

Re-runs the frozen v0.7.2 WP1 Probe 1A (K2 AdEx neuron) and Probe 1B (5-seed Cap 3 A5
microcircuit) setups with identical configs, inputs, initial states, event schedules and
durations, comparing against the CPU float64 reference:

  - cpu_float64          (scientific reference)
  - cuda_float64         (verified GPU learning path)
  - cpu_mixed_f32_f64    (mixed-precision candidate on CPU)
  - cuda_mixed_f32_f64   (mixed-precision candidate on CUDA)

The mixed candidate is the explicit PrecisionPolicy mode "mixed_f32_f64": float32 only for
the passive synaptic receptor buffers, float64 for everything else. Gates are the frozen
v0.7.2 WP1 thresholds (docs/validation/V0_7_2_VALIDATION_PROTOCOL.md section 1.3), imported
unchanged from scripts/run_v072_wp1_float32_audit.py. The mixed candidate is judged against
the frozen float32 column (the reduced-precision column of that table); the strict
CUDA-float64 identity column is also reported for transparency.

Usage: python scripts/run_v080_phase1_precision_audit.py [--workers N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_v072_wp1_float32_audit as wp1  # noqa: E402
from run_v070_caps_3_5_6_7 import _gen_seq_trials  # noqa: E402
from unified_neuron_synapse.config import SolverConfig  # noqa: E402
from unified_neuron_synapse.network.microcircuit import MicrocircuitNetworkV1  # noqa: E402
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1  # noqa: E402
from unified_neuron_synapse.precision import (  # noqa: E402
    MIXED_PRECISION_VERIFIED,
    PrecisionPolicy,
    resolve_learning_dtype,
)

MODES = [
    # name, device, policy mode
    ("cpu_float64", "cpu", "cpu_float64"),
    ("cuda_float64", "cuda", "cuda_float64"),
    ("cpu_mixed_f32_f64", "cpu", "mixed_f32_f64"),
    ("cuda_mixed_f32_f64", "cuda", "mixed_f32_f64"),
]
SEEDS = [201, 202, 203, 204, 205]
THRESHOLDS = wp1.THRESHOLDS
PROTOCOL = REPO_ROOT / "docs" / "validation" / "V0_7_2_VALIDATION_PROTOCOL.md"
DESIGN = REPO_ROOT / "docs" / "architecture" / "V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md"
OUT_JSON = REPO_ROOT / "docs" / "validation" / "V0_8_0_PHASE1_PRECISION_AUDIT.json"
CACHE = Path(tempfile.gettempdir()) / "v080_phase1_probe1b_cache.pkl"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _gpu_telemetry() -> Dict[str, Any]:
    try:
        return wp1._query_gpu_telemetry()
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


# ----------------------------------------------------------------------------- Probe 1A
def run_probe_1a() -> Dict[str, Any]:
    print("[Phase1 Probe 1A] K2 AdEx neuron + reset-window audit (policy-driven modes)...", flush=True)
    cfg = wp1._make_k2_cfg()
    B, T, dt_ms = 16, 200, 0.5
    rng = np.random.default_rng(7201)
    base_g = np.linspace(4.0, 22.0, B)[:, None, None]
    g_np = np.zeros((T, B, 4), dtype=np.float64)
    for t in range(T):
        pulse = 1.0 + 0.5 * np.sin(2.0 * np.pi * t / 40.0)
        g_np[t, :, 0] = base_g[:, 0, 0] * pulse + rng.uniform(0.0, 2.0, size=B)
        g_np[t, :, 1] = base_g[:, 0, 0] * (1.2 - 0.4 * pulse) + rng.uniform(0.0, 2.0, size=B)

    results: Dict[str, Any] = {}
    for step_kind in ("step", "step_fast"):
        raw: Dict[str, Dict[str, Any]] = {}
        alloc: Dict[str, Any] = {}
        for name, dev, pol_mode in MODES:
            pol = PrecisionPolicy(pol_mode)
            n = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=dt_ms, adex_substeps=4), batch_size=B, device=dev, precision_policy=pol)
            alloc[name] = {"neuron_state_dtype": str(n.dtype).replace("torch.", ""), "policy": pol_mode}
            g_t = torch.tensor(g_np, dtype=n.dtype, device=dev)
            v_hist = np.zeros((T, B, 4), dtype=np.float64)
            w_hist = np.zeros((T, B), dtype=np.float64)
            sp_hist = np.zeros((T, B), dtype=bool)
            st_hist = np.full((T, B), np.nan, dtype=np.float64)
            for t in range(T):
                out = n.step(g_ampa_nS=g_t[t], dt_ms=dt_ms) if step_kind == "step" else n.step_fast(g_ampa_nS=g_t[t], dt_ms=dt_ms, fixed_substeps=4)
                v_hist[t] = out.v_mV.detach().cpu().to(torch.float64).numpy()
                w_hist[t] = out.w_ais_pA.detach().cpu().to(torch.float64).numpy()
                sp_hist[t] = out.spikes.detach().cpu().numpy()
                st_hist[t] = out.spike_times_ms.detach().cpu().to(torch.float64).numpy()
            if dev == "cuda":
                torch.cuda.synchronize()
            raw[name] = {"v": v_hist, "w": w_hist, "sp": sp_hist, "st": st_hist}

        ref = raw["cpu_float64"]
        reset_mask = np.zeros((T, B), dtype=bool)
        for t in range(T):
            for b in range(B):
                if ref["sp"][t, b]:
                    reset_mask[max(0, t - 2):min(T, t + 3), b] = True
        ref_total_spikes = int(ref["sp"].sum())
        ref_rates_hz = ref["sp"].sum(axis=0) / (T * dt_ms / 1000.0)
        comp: Dict[str, Any] = {
            "ref_total_spikes": ref_total_spikes,
            "ref_mean_rate_hz": float(ref_rates_hz.mean()),
            "cpu_float64": {"total_spikes": ref_total_spikes, "mean_rate_hz": float(ref_rates_hz.mean()), **alloc["cpu_float64"]},
        }
        for name, _, _ in MODES[1:]:
            cur = raw[name]
            dv = np.abs(cur["v"] - ref["v"])
            dw = np.abs(cur["w"] - ref["w"])
            step_mismatches = int(np.sum(cur["sp"] != ref["sp"]))
            count_diff_abs = int(np.sum(np.abs(cur["sp"].sum(axis=0) - ref["sp"].sum(axis=0))))
            dt_spikes: List[float] = []
            for b in range(B):
                t_ref = ref["st"][ref["sp"][:, b], b]
                t_cur = cur["st"][cur["sp"][:, b], b]
                m = min(len(t_ref), len(t_cur))
                if m > 0:
                    dt_spikes.extend(np.abs(t_cur[:m] - t_ref[:m]).tolist())
            cur_rates_hz = cur["sp"].sum(axis=0) / (T * dt_ms / 1000.0)
            m_ = {
                "v_mae_mV": float(dv.mean()),
                "v_max_mV": float(dv.max()),
                "v_reset_window_mae_mV": float(dv[reset_mask].mean()) if reset_mask.any() else 0.0,
                "v_reset_window_max_mV": float(dv[reset_mask].max()) if reset_mask.any() else 0.0,
                "v_nonreset_max_mV": float(dv[~reset_mask].max()) if (~reset_mask).any() else 0.0,
                "total_spikes": int(cur["sp"].sum()),
                "spike_count_abs_diff": count_diff_abs,
                "spike_step_mismatches": step_mismatches,
                "spike_mismatch_rate": float(count_diff_abs / max(1, ref_total_spikes)),
                "spike_time_mean_diff_ms": float(np.mean(dt_spikes)) if dt_spikes else 0.0,
                "spike_time_max_diff_ms": float(max(dt_spikes)) if dt_spikes else 0.0,
                "rate_mae_hz": float(np.mean(np.abs(cur_rates_hz - ref_rates_hz))),
                "rate_max_hz": float(np.max(np.abs(cur_rates_hz - ref_rates_hz))),
                "w_adapt_mae_pA": float(dw.mean()),
                "w_adapt_max_pA": float(dw.max()),
                **alloc[name],
            }
            th_id = THRESHOLDS["cuda_f64"]
            th_f32 = THRESHOLDS["f32"]
            m_["identity_gates_cuda_f64_column"] = {
                "v_mae": m_["v_mae_mV"] <= th_id["v_mae_mV"],
                "reset_window_max": m_["v_reset_window_max_mV"] <= th_id["v_reset_max_mV"],
                "spike_mismatch_rate": m_["spike_mismatch_rate"] <= th_id["spike_mismatch_rate"],
                "spike_time_max": m_["spike_time_max_diff_ms"] <= th_id["spike_time_max_ms"],
                "rate_diff": m_["rate_mae_hz"] <= th_id["rate_diff_hz"],
                "w_adapt_mae": m_["w_adapt_mae_pA"] <= th_id["w_adapt_mae_pA"],
            }
            # Reduced-precision column: reset-window max |dV| is "reported transparently (gated via downstream behavior)".
            m_["behavioral_gates_f32_column"] = {
                "v_mae": m_["v_mae_mV"] <= th_f32["v_mae_mV"],
                "spike_mismatch_rate": m_["spike_mismatch_rate"] <= th_f32["spike_mismatch_rate"],
                "spike_time_max": m_["spike_time_max_diff_ms"] <= th_f32["spike_time_max_ms"],
                "rate_diff": m_["rate_mae_hz"] <= th_f32["rate_diff_hz"],
                "w_adapt_mae": m_["w_adapt_mae_pA"] <= th_f32["w_adapt_mae_pA"],
            }
            comp[name] = m_
            print(
                f"  [{step_kind:9s} {name:18s}] v_mae={m_['v_mae_mV']:.3e} v_reset_max={m_['v_reset_window_max_mV']:.3e} "
                f"sp={m_['total_spikes']}/{ref_total_spikes} step_mism={step_mismatches} dt_sp_max={m_['spike_time_max_diff_ms']:.3e}ms "
                f"w_mae={m_['w_adapt_mae_pA']:.3e}pA",
                flush=True,
            )
        results[step_kind] = comp
    return results


# ----------------------------------------------------------------------------- Probe 1B
def _build_policy_microcircuit(seed: int, device: str, pol_mode: str) -> Tuple[MicrocircuitNetworkV1, List[int]]:
    """Identical Cap 3 microcircuit to v0.7.2 WP1 Probe 1B, constructed through PrecisionPolicy."""
    net, epo = wp1._build_cap3_microcircuit(seed, device, "float64")
    pol = PrecisionPolicy(pol_mode)
    net2 = MicrocircuitNetworkV1(
        neuron_configs=[n.cfg for n in net.neurons],
        edges=net.edges,
        solver=SolverConfig(dt_ms=0.5, adex_substeps=4),
        modulation=wp1.ModulationConfig(),
        device=device,
        precision_policy=pol,
    )
    return net2, epo


def _probe_1b_worker(args: Tuple[int, str, str, str]) -> Tuple[str, int, Dict[str, Any]]:
    seed, name, dev, pol_mode = args
    torch.set_num_threads(1)
    tr = _gen_seq_trials(np.random.default_rng(seed + 3100), 80, shifted=False)
    te_id = _gen_seq_trials(np.random.default_rng(seed + 20300), 80, shifted=False)
    te_ood = _gen_seq_trials(np.random.default_rng(seed + 20400), 80, shifted=True)
    t0 = time.perf_counter()
    net, epo = _build_policy_microcircuit(seed, dev, pol_mode)
    dtypes = {
        "neuron_state_dtype": str(net.neurons[2].dtype).replace("torch.", ""),
        "stp_dtype": str(net.synapses[0].u.dtype).replace("torch.", ""),
        "master_weight_dtype": str(net.synapses[0].w.dtype).replace("torch.", ""),
        "eligibility_dtype": str(net.plasticity[0].e.dtype).replace("torch.", ""),
        "receptor_buffer_dtype": str(net.synapses[0].sw_decay.dtype).replace("torch.", ""),
    }
    tr_logs = []
    w_min_tot, w_max_tot = 0, 0
    for ti, (sp, y) in enumerate(tr):
        rec = wp1._run_a5_trial_audited(net, epo, sp, target_y=y, learn=True, record_traces=(ti < 15))
        tr_logs.append(rec)
        w_min_tot += rec["w_min_hits"]
        w_max_tot += rec["w_max_hits"]
    w_final = np.array([float(s.w[0].item()) for s in net.synapses], dtype=np.float64)
    id_acc = sum(1 for sp, y in te_id if wp1._run_a5_trial_audited(net, epo, sp, None, False, False)["pred"] == y) / len(te_id)
    ood_acc = sum(1 for sp, y in te_ood if wp1._run_a5_trial_audited(net, epo, sp, None, False, False)["pred"] == y) / len(te_ood)
    if dev == "cuda":
        torch.cuda.synchronize()
    return name, seed, {
        "tr_logs": tr_logs,
        "w_final": w_final,
        "w_min_hits": w_min_tot,
        "w_max_hits": w_max_tot,
        "id_acc": id_acc,
        "ood_acc": ood_acc,
        "passed_075": bool(id_acc > 0.75 and ood_acc > 0.75),
        "wall_s": time.perf_counter() - t0,
        "dtypes": dtypes,
    }


def _compare(ref_m, cur_m, th) -> Dict[str, Any]:
    v_diffs, wa_diffs = [], []
    u_diffs, x_diffs, p_diffs, r_diffs, e_diffs, dw_diffs, wfin_diffs = [], [], [], [], [], [], []
    sp_dt, rel_dt, arr_dt = [], [], []
    ref_sp_tot, sp_cnt_diff = 0, 0
    ref_rel_tot, rel_cnt_diff = 0, 0
    ref_arr_tot, arr_cnt_diff = 0, 0
    rate_diffs_hz = []
    bound_diff_tot = 0
    bound_ref_tot = 0
    id_diffs, ood_diffs = [], []
    pass_agree = 0
    per_seed_out = {}
    v_max = 0.0
    for s in SEEDS:
        r_s = ref_m[s]
        c_s = cur_m[s]
        wfin_diffs.extend(np.abs(c_s["w_final"] - r_s["w_final"]).tolist())
        bound_diff_tot += abs(c_s["w_min_hits"] - r_s["w_min_hits"]) + abs(c_s["w_max_hits"] - r_s["w_max_hits"])
        bound_ref_tot += r_s["w_min_hits"] + r_s["w_max_hits"]
        id_diffs.append(abs(c_s["id_acc"] - r_s["id_acc"]))
        ood_diffs.append(abs(c_s["ood_acc"] - r_s["ood_acc"]))
        if c_s["passed_075"] == r_s["passed_075"]:
            pass_agree += 1
        per_seed_out[str(s)] = {
            "ref_id_acc": r_s["id_acc"],
            "ref_ood_acc": r_s["ood_acc"],
            "id_acc": c_s["id_acc"],
            "ood_acc": c_s["ood_acc"],
            "abs_diff_id": abs(c_s["id_acc"] - r_s["id_acc"]),
            "abs_diff_ood": abs(c_s["ood_acc"] - r_s["ood_acc"]),
            "passed_075": c_s["passed_075"],
            "pass_agrees_ref": bool(c_s["passed_075"] == r_s["passed_075"]),
            "w_final_max_diff": float(np.max(np.abs(c_s["w_final"] - r_s["w_final"]))),
            "ref_w_min_hits": r_s["w_min_hits"],
            "w_min_hits": c_s["w_min_hits"],
            "ref_w_max_hits": r_s["w_max_hits"],
            "w_max_hits": c_s["w_max_hits"],
        }
        for ti, (rl, cl) in enumerate(zip(r_s["tr_logs"], c_s["tr_logs"])):
            u_diffs.extend(np.abs(cl["u"] - rl["u"]).tolist())
            x_diffs.extend(np.abs(cl["x"] - rl["x"]).tolist())
            p_diffs.extend(np.abs(cl["p"] - rl["p"]).tolist())
            r_diffs.extend(np.abs(cl["r"] - rl["r"]).tolist())
            e_diffs.extend(np.abs(cl["e"] - rl["e"]).tolist())
            dw_diffs.extend(np.abs(cl["dw"] - rl["dw"]).tolist())
            for oi in (0, 1):
                ref_sp_tot += rl["out_counts"][oi]
                sp_cnt_diff += abs(cl["out_counts"][oi] - rl["out_counts"][oi])
                rate_diffs_hz.append(abs(cl["out_counts"][oi] - rl["out_counts"][oi]) / 0.06)
                m = min(len(rl["out_spike_times"][oi]), len(cl["out_spike_times"][oi]))
                for k in range(m):
                    sp_dt.append(abs(cl["out_spike_times"][oi][k] - rl["out_spike_times"][oi][k]))
            if ti < 15:
                v_diffs.append(float(np.mean(np.abs(cl["v_soma"] - rl["v_soma"]))))
                v_max = max(v_max, float(np.max(np.abs(cl["v_soma"] - rl["v_soma"]))))
                wa_diffs.append(float(np.mean(np.abs(cl["w_a"] - rl["w_a"]))))
                for ei in range(len(rl["rel_times"])):
                    ref_rel_tot += len(rl["rel_times"][ei])
                    rel_cnt_diff += abs(len(cl["rel_times"][ei]) - len(rl["rel_times"][ei]))
                    mr = min(len(rl["rel_times"][ei]), len(cl["rel_times"][ei]))
                    for k in range(mr):
                        rel_dt.append(abs(cl["rel_times"][ei][k] - rl["rel_times"][ei][k]))
                    ref_arr_tot += len(rl["arr_times"][ei])
                    arr_cnt_diff += abs(len(cl["arr_times"][ei]) - len(rl["arr_times"][ei]))
                    ma = min(len(rl["arr_times"][ei]), len(cl["arr_times"][ei]))
                    for k in range(ma):
                        arr_dt.append(abs(cl["arr_times"][ei][k] - rl["arr_times"][ei][k]))
    metrics = {
        "v_soma_mae_mV": float(np.mean(v_diffs)),
        "v_soma_max_diff_mV": v_max,
        "w_adapt_mae_pA": float(np.mean(wa_diffs)),
        "ref_output_spikes_total": int(ref_sp_tot),
        "spike_count_abs_diff": int(sp_cnt_diff),
        "spike_mismatch_rate": float(sp_cnt_diff / max(1, ref_sp_tot)),
        "spike_time_max_diff_ms": float(max(sp_dt)) if sp_dt else 0.0,
        "syn_release_count_mismatch_rate": float(rel_cnt_diff / max(1, ref_rel_tot)),
        "syn_release_time_max_diff_ms": float(max(rel_dt)) if rel_dt else 0.0,
        "syn_arrival_count_mismatch_rate": float(arr_cnt_diff / max(1, ref_arr_tot)),
        "syn_arrival_time_max_diff_ms": float(max(arr_dt)) if arr_dt else 0.0,
        "stp_u_max_diff": float(max(u_diffs)),
        "stp_x_max_diff": float(max(x_diffs)),
        "elig_p_max_diff": float(max(p_diffs)),
        "elig_r_max_diff": float(max(r_diffs)),
        "elig_e_mae": float(np.mean(e_diffs)),
        "elig_e_max_diff": float(max(e_diffs)),
        "dw_mae": float(np.mean(dw_diffs)),
        "dw_max_diff": float(max(dw_diffs)),
        "w_final_mae": float(np.mean(wfin_diffs)),
        "w_final_max_diff": float(max(wfin_diffs)),
        "bound_hit_diff_count": int(bound_diff_tot),
        "bound_hit_ref_total": int(bound_ref_tot),
        "bound_hit_diff_rate": float(bound_diff_tot / max(1, 5 * 80 * 8)),
        "rate_mae_hz": float(np.mean(rate_diffs_hz)),
        "id_acc_mean": float(np.mean([cur_m[s]["id_acc"] for s in SEEDS])),
        "ood_acc_mean": float(np.mean([cur_m[s]["ood_acc"] for s in SEEDS])),
        "mean_abs_diff_id": float(np.mean(id_diffs)),
        "mean_abs_diff_ood": float(np.mean(ood_diffs)),
        "max_seed_abs_diff": float(max(max(id_diffs), max(ood_diffs))),
        "pass_agreement_rate": float(pass_agree / len(SEEDS)),
        "per_seed": per_seed_out,
        "dtypes": cur_m[SEEDS[0]]["dtypes"],
    }
    gates = {
        "v_mae": metrics["v_soma_mae_mV"] <= th["v_mae_mV"],
        "spike_mismatch_rate": metrics["spike_mismatch_rate"] <= th["spike_mismatch_rate"],
        "spike_time_max": metrics["spike_time_max_diff_ms"] <= th["spike_time_max_ms"],
        "syn_time_max": max(metrics["syn_release_time_max_diff_ms"], metrics["syn_arrival_time_max_diff_ms"]) <= th["syn_time_max_ms"],
        "syn_count_mismatch": max(metrics["syn_release_count_mismatch_rate"], metrics["syn_arrival_count_mismatch_rate"]) <= th["syn_count_mismatch_rate"],
        "stp_max": max(metrics["stp_u_max_diff"], metrics["stp_x_max_diff"]) <= th["stp_max_diff"],
        "elig_mae": metrics["elig_e_mae"] <= th["elig_mae"],
        "elig_max": metrics["elig_e_max_diff"] <= th["elig_max"],
        "weight_mae": metrics["w_final_mae"] <= th["weight_mae"],
        "bound_hit_diff": metrics["bound_hit_diff_rate"] <= th["bound_hit_diff_rate"],
        "rate_diff": metrics["rate_mae_hz"] <= th["rate_diff_hz"],
        "w_adapt_mae": metrics["w_adapt_mae_pA"] <= th["w_adapt_mae_pA"],
        "mean_acc_diff": max(metrics["mean_abs_diff_id"], metrics["mean_abs_diff_ood"]) <= th["mean_acc_diff"],
        "max_seed_acc_diff": metrics["max_seed_abs_diff"] <= th["max_seed_acc_diff"],
        "pass_agreement": metrics["pass_agreement_rate"] >= th["pass_agreement_min"],
    }
    metrics["gates"] = gates
    metrics["all_gates_passed"] = bool(all(gates.values()))
    metrics["failed_gates"] = [k for k, v in gates.items() if not v]
    return metrics


def run_probe_1b(workers: int) -> Dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    print("[Phase1 Probe 1B] 5-seed Cap 3 A5 microcircuit audit (4 policy modes)...", flush=True)
    per_mode: Dict[str, Dict[int, Dict[str, Any]]] = {m[0]: {} for m in MODES}
    if CACHE.exists():
        try:
            loaded = pickle.loads(CACHE.read_bytes())
            for k in per_mode:
                if k in loaded:
                    per_mode[k].update(loaded[k])
            print("  [cache] " + ", ".join(f"{k}={len(v)}/5" for k, v in per_mode.items()), flush=True)
        except Exception:
            pass
    cpu_tasks = [(s, n, d, p) for n, d, p in MODES if d == "cpu" for s in SEEDS if s not in per_mode[n]]
    cuda_tasks = [(s, n, d, p) for n, d, p in MODES if d == "cuda" for s in SEEDS if s not in per_mode[n]]
    for label, tasks, n_workers in [("CPU", cpu_tasks, min(5, max(1, workers + 3))), ("CUDA", cuda_tasks, max(1, workers))]:
        if not tasks:
            continue
        print(f"  Running {len(tasks)} {label} tasks with {n_workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_probe_1b_worker, t) for t in tasks]
            for fut in as_completed(futs):
                name, seed, rec = fut.result()
                per_mode[name][seed] = rec
                CACHE.write_bytes(pickle.dumps(per_mode))
                print(f"  [Probe 1B] {name:18s} seed {seed}: ID={rec['id_acc']:.3f} OOD={rec['ood_acc']:.3f} ({rec['wall_s']:.1f}s)", flush=True)

    ref_m = per_mode["cpu_float64"]
    summary: Dict[str, Any] = {
        "seeds": SEEDS,
        "cpu_float64_ref": {
            "id_acc_mean": float(np.mean([ref_m[s]["id_acc"] for s in SEEDS])),
            "ood_acc_mean": float(np.mean([ref_m[s]["ood_acc"] for s in SEEDS])),
            "seeds_passed_075": int(sum(1 for s in SEEDS if ref_m[s]["passed_075"])),
            "w_min_hits_total": int(sum(ref_m[s]["w_min_hits"] for s in SEEDS)),
            "w_max_hits_total": int(sum(ref_m[s]["w_max_hits"] for s in SEEDS)),
            "dtypes": ref_m[SEEDS[0]]["dtypes"],
            "per_seed": {str(s): {"id_acc": ref_m[s]["id_acc"], "ood_acc": ref_m[s]["ood_acc"], "passed_075": ref_m[s]["passed_075"],
                                  "w_min_hits": ref_m[s]["w_min_hits"], "w_max_hits": ref_m[s]["w_max_hits"]} for s in SEEDS},
        },
        "comparisons": {},
    }
    for name, _, _ in MODES[1:]:
        judged = "cuda_f64" if name == "cuda_float64" else "f32"
        m = _compare(ref_m, per_mode[name], THRESHOLDS[judged])
        m["judged_against_threshold_column"] = "CUDA float64 vs CPU float64" if judged == "cuda_f64" else "float32 (CPU/CUDA) vs CPU float64"
        if judged == "f32":
            strict = _compare(ref_m, per_mode[name], THRESHOLDS["cuda_f64"])
            m["strict_identity_column_all_gates_passed"] = strict["all_gates_passed"]
            m["strict_identity_column_failed_gates"] = strict["failed_gates"]
        summary["comparisons"][name] = m
        print(f"  [Probe 1B {name:18s}] all_pass={m['all_gates_passed']} failed={m['failed_gates']} "
              f"bound_diff={m['bound_hit_diff_count']} ({m['bound_hit_diff_rate']:.5f}) w_mae={m['w_final_mae']:.3e}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="CUDA Probe 1B worker processes")
    ap.add_argument("--probe", choices=["all", "1a", "1b"], default="all")
    args = ap.parse_args()
    t0 = time.perf_counter()
    tele_start = _gpu_telemetry()
    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    p1a = run_probe_1a() if args.probe in ("all", "1a") else prev.get("probe_1a_neuron_adex")
    p1b = run_probe_1b(args.workers) if args.probe in ("all", "1b") else prev.get("probe_1b_microcircuit_learning")

    verdicts: Dict[str, Any] = {}
    if p1a and p1b:
        for name in ("cuda_float64", "cpu_mixed_f32_f64", "cuda_mixed_f32_f64"):
            p1b_ok = p1b["comparisons"][name]["all_gates_passed"]
            key = "identity_gates_cuda_f64_column" if name == "cuda_float64" else "behavioral_gates_f32_column"
            p1a_ok = all(all(p1a[k][name][key].values()) for k in ("step", "step_fast"))
            ok = bool(p1a_ok and p1b_ok)
            verdicts[name] = {
                "probe_1a_gates_passed": p1a_ok,
                "probe_1a_gate_set": key,
                "probe_1b_gates_passed": p1b_ok,
                "probe_1b_failed_gates": p1b["comparisons"][name]["failed_gates"],
                "all_gates_passed": ok,
                "decision": "Retain" if ok else "Refine",
            }
        mixed_ok = verdicts["cpu_mixed_f32_f64"]["all_gates_passed"] and verdicts["cuda_mixed_f32_f64"]["all_gates_passed"]
    else:
        mixed_ok = None

    out = {
        "work_package": "v0.8.0_phase1_precision_policy_mixed_precision_audit",
        "milestone": "v0.8.0 Phase 1",
        "baseline_release": "v0.7.2",
        "protocol_file": "docs/validation/V0_7_2_VALIDATION_PROTOCOL.md",
        "protocol_sha256": _sha(PROTOCOL),
        "design_file": "docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md",
        "design_sha256": _sha(DESIGN),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "gpu_telemetry_start": tele_start,
            "gpu_telemetry_end": _gpu_telemetry(),
        },
        "modes": {n: {"device": d, "policy_mode": p, "allocation": PrecisionPolicy(p).allocation()} for n, d, p in MODES},
        "frozen_thresholds": THRESHOLDS,
        "probe_1a_neuron_adex": p1a,
        "probe_1b_microcircuit_learning": p1b,
        "verdicts": verdicts,
        "mixed_precision_verified": mixed_ok,
        "learning_default_resolution": {
            m: resolve_learning_dtype(m).__dict__ for m in ("cpu_float64", "cuda_float64", "mixed_f32_f64", "float32_inference_only")
        },
        "module_mixed_precision_verified_flag": MIXED_PRECISION_VERIFIED,
        "total_wall_s": time.perf_counter() - t0,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(f"WROTE {OUT_JSON.name} in {out['total_wall_s']:.1f}s")
    print("VERDICTS:", json.dumps(verdicts, indent=1))


if __name__ == "__main__":
    main()

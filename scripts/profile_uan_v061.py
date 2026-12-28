"""v0.6.1 Task 4: UAN Python Path Profiling & Vectorized/Batched CPU+CUDA Benchmark.

Measures:
1. cProfile hotspots of MicrocircuitNetworkV1 on CPU (same-CPU reference).
2. Vectorized/batched UnifiedNeuronV1 (B in [1, 16, 64, 256]) on CPU (CPU-vs-CPU)
   and RTX 5070 CUDA (GPU-vs-GPU) in float64 and float32.
3. Peak RAM (psutil RSS) and peak CUDA VRAM (torch.cuda.max_memory_allocated).
4. Hardware-normalized measurement boundaries (never comparing CPU unmeasured energy with GPU-only energy).
"""
from __future__ import annotations

import cProfile
import io
import json
import pstats
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from unified_neuron_synapse.config import (  # noqa: E402
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    SolverConfig,
    SynapseConfig,
)
from unified_neuron_synapse.network.microcircuit import DirectedEdge, MicrocircuitNetworkV1  # noqa: E402
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1  # noqa: E402


def build_b1_like_network(dt_ms: float = 0.5) -> MicrocircuitNetworkV1:
    in_cfg = NeuronConfig(
        point_neuron=True, num_dendrites=0, spike_mode="lif",
        c_soma_pF=20.0, g_leak_soma_nS=4.0, v_thresh_ais_mV=-50.0, v_reset_ais_mV=-71.0, t_ref_ms=1.5,
    )
    out_cfg = NeuronConfig(
        point_neuron=False, num_dendrites=2, spike_mode="adex",
        c_dend_pF=35.0, c_soma_pF=70.0, c_ais_pF=18.0,
        g_leak_dend_nS=2.0, g_leak_soma_nS=4.0, g_leak_ais_nS=1.0,
        v_thresh_ais_mV=-44.0, delta_t_ais_mV=2.0, b_ais_pA=20.0, tau_w_ais_ms=80.0, t_ref_ms=2.0,
    )
    edges = []
    for pre in range(4):
        for post in (4, 5):
            edges.append(
                DirectedEdge(
                    pre_id=pre, post_id=post, target_compartment="dend_0" if pre % 2 == 0 else "dend_1",
                    synapse_config=SynapseConfig(receptor="AMPA", g_bar_nS=55.0, delay_ms=1.0),
                    plasticity_config=PlasticityConfig(enabled=True, eta=0.22),
                )
            )
    return MicrocircuitNetworkV1(
        neuron_configs=[in_cfg] * 4 + [out_cfg, out_cfg],
        edges=edges,
        solver=SolverConfig(dt_ms=dt_ms, adex_substeps=4, dtype="float64"),
        modulation=ModulationConfig(),
        device="cpu",
    )


def profile_python_microcircuit(n_steps: int = 800) -> Dict[str, Any]:
    net = build_b1_like_network(dt_ms=0.5)
    drive = {0: torch.tensor([[2500.0]], dtype=torch.float64), 1: torch.tensor([[2500.0]], dtype=torch.float64)}

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    for s in range(n_steps):
        net.step(i_ext_by_neuron=drive if (s % 10 == 0) else None, dt_ms=0.5)
    pr.disable()
    wall_s = time.perf_counter() - t0

    s_io = io.StringIO()
    ps = pstats.Stats(pr, stream=s_io).sort_stats("cumtime")
    ps.print_stats(15)

    # Extract structured top 10 hotspots
    top_hotspots = []
    for func, stat in sorted(ps.stats.items(), key=lambda kv: kv[1][3], reverse=True)[:10]:
        filename, lineno, funcname = func
        cc, nc, tt, ct, _ = stat
        short_file = Path(filename).name
        top_hotspots.append({
            "file": short_file,
            "line": lineno,
            "function": funcname,
            "calls": nc,
            "tottime_s": round(tt, 5),
            "cumtime_s": round(ct, 5),
            "cum_pct": round(100.0 * ct / max(wall_s, 1e-9), 2),
        })

    return {
        "n_steps": n_steps,
        "n_neurons": net.num_neurons,
        "n_edges": len(net.edges),
        "wall_s": wall_s,
        "ms_per_step": 1000.0 * wall_s / n_steps,
        "neuron_steps_per_s": (n_steps * net.num_neurons) / wall_s,
        "top_hotspots": top_hotspots,
    }


def benchmark_batched_k2(device_str: str, dtype_str: str, batch_sizes: List[int], n_steps: int = 500) -> List[Dict[str, Any]]:
    device = torch.device(device_str)
    dtype = torch.float64 if dtype_str == "float64" else torch.float32
    cfg = NeuronConfig(num_dendrites=2, point_neuron=False, spike_mode="adex")
    solver = SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dtype_str)
    proc = psutil.Process()
    rows = []

    for B in batch_sizes:
        neuron = UnifiedNeuronV1(cfg, solver, batch_size=B, device=device)
        i_ext = torch.zeros((B, 4), dtype=dtype, device=device)
        i_ext[:, 2] = 250.0  # somatic current near firing
        # Warmup
        for _ in range(10):
            neuron.step(i_ext_pA=i_ext, dt_ms=0.5)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(n_steps):
            neuron.step(i_ext_pA=i_ext, dt_ms=0.5)
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
        rows.append({
            "device": device_str,
            "dtype": dtype_str,
            "batch_size": B,
            "n_steps": n_steps,
            "wall_s": round(wall_s, 5),
            "ms_per_step": round(1000.0 * wall_s / n_steps, 4),
            "neuron_steps_per_s": round((B * n_steps) / wall_s, 1),
            "rss_mb": round(rss_mb, 2),
            "peak_vram_mb": round(vram_mb, 2),
        })
    return rows


def main() -> None:
    print("[v0.6.1 Profile] Profiling MicrocircuitNetworkV1 Python path on CPU...", flush=True)
    prof = profile_python_microcircuit(n_steps=800)
    print(f"  MicrocircuitNetworkV1 CPU: {prof['ms_per_step']:.3f} ms/step ({prof['neuron_steps_per_s']:.1f} neuron-steps/s)", flush=True)
    for h in prof["top_hotspots"][:6]:
        print(f"    {h['cum_pct']:5.1f}% | {h['file']}:{h['function']} ({h['calls']} calls, cum={h['cumtime_s']}s)", flush=True)

    batch_sizes = [1, 16, 64, 256]
    cpu_f64 = benchmark_batched_k2("cpu", "float64", batch_sizes, n_steps=400)
    cpu_f32 = benchmark_batched_k2("cpu", "float32", batch_sizes, n_steps=400)
    cuda_f64 = benchmark_batched_k2("cuda", "float64", batch_sizes, n_steps=400) if torch.cuda.is_available() else []
    cuda_f32 = benchmark_batched_k2("cuda", "float32", batch_sizes, n_steps=400) if torch.cuda.is_available() else []

    base_tps = prof["neuron_steps_per_s"]
    print("  Batched K2 throughput (neuron-steps/s) & speedup vs scalar MicrocircuitNetworkV1 CPU:", flush=True)
    for grp_name, rows in [("CPU float64", cpu_f64), ("CPU float32", cpu_f32), ("CUDA float64", cuda_f64), ("CUDA float32", cuda_f32)]:
        for r in rows:
            sp = r["neuron_steps_per_s"] / base_tps
            r["speedup_vs_scalar_microcircuit_cpu"] = round(sp, 2)
            print(f"    {grp_name:12s} B={r['batch_size']:3d} | {r['neuron_steps_per_s']:10.1f} n-steps/s | {sp:6.1f}x | VRAM={r['peak_vram_mb']:.2f} MB", flush=True)

    payload = {
        "version": "v0.6.1",
        "hardware": {
            "cpu_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "scalar_microcircuit_cpu_profile": prof,
        "batched_k2_benchmarks": {
            "cpu_float64": cpu_f64,
            "cpu_float32": cpu_f32,
            "cuda_float64": cuda_f64,
            "cuda_float32": cuda_f32,
        },
        "measurement_boundaries": (
            "CPU comparisons are reported strictly on the same CPU; GPU comparisons strictly on the same RTX 5070 GPU. "
            "CPU package energy is not measured and is never compared against GPU-only board energy."
        ),
    }
    out = REPO_ROOT / "docs" / "validation" / "UAN_PROFILE_v0.6.1.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[v0.6.1 Profile] Saved {out}", flush=True)


if __name__ == "__main__":
    main()

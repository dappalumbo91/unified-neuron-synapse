"""v0.7.1 Work Package 4: CUDA Profiling, Branchless Schur + CUDAGraph Optimization & Synchronized GPU Energy.

Strictly follows docs/validation/V0_7_1_REMEDIATION_PROTOCOL.md on RTX 5070.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from unified_neuron_synapse.config import NeuronConfig, SolverConfig
from unified_neuron_synapse.neuron.unified_neuron import UnifiedNeuronV1


def summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


class GPUPowerSampler:
    """Background GPU board power sampler (pynvml preferred, nvidia-smi fallback)."""

    def __init__(self, interval_s: float = 0.03) -> None:
        self.interval_s = interval_s
        self.samples: List[Tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.backend = "nvidia-smi"
        self._nvml = None
        self._nvml_handle = None
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.backend = "pynvml"
        except Exception:
            self._nvml = None

    def _read_w(self) -> float | None:
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                return float(self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle)) / 1000.0
            except Exception:
                return None
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            return float(out.splitlines()[0].strip())
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            t = time.perf_counter()
            w = self._read_w()
            if w is not None:
                self.samples.append((t, w))
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> List[Tuple[float, float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return list(self.samples)


def build_cuda_graph_runner(cfg: NeuronConfig, B: int, T: int, dtype_str: str) -> Tuple[UnifiedNeuronV1, torch.cuda.CUDAGraph, torch.Tensor]:
    """Capture T branchless Schur-complement step_fast() calls into a single CUDA Graph."""
    td = torch.float64 if dtype_str == "float64" else torch.float32
    neuron = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dtype_str), batch_size=B, device="cuda")
    g_static = torch.full((B, 4), 2.5, dtype=td, device="cuda")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            neuron.step_fast(g_ampa_nS=g_static, dt_ms=0.5, fixed_substeps=4)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(T):
            neuron.step_fast(g_ampa_nS=g_static, dt_ms=0.5, fixed_substeps=4)
    torch.cuda.synchronize()
    return neuron, graph, g_static


def profile_cuda_breakdown(B: int, T: int, dtype_str: str, mode: str) -> Dict[str, Any]:
    """Profile ref_step, eager_step_fast, or cudagraph_step_fast on RTX 5070."""
    td = torch.float64 if dtype_str == "float64" else torch.float32
    cfg = NeuronConfig(point_neuron=False, num_dendrites=2, spike_mode="adex")

    if mode == "cudagraph":
        _, graph, _ = build_cuda_graph_runner(cfg, B, T, dtype_str)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev0.record()
        graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_span_ms = float(ev0.elapsed_time(ev1))

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            graph.replay()
            torch.cuda.synchronize()
    else:
        neuron = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dtype_str), batch_size=B, device="cuda")
        g = torch.full((B, 4), 2.5, dtype=td, device="cuda")
        for _ in range(5):
            neuron.step_fast(g_ampa_nS=g, dt_ms=0.5) if mode == "eager_fast" else neuron.step(g_ampa_nS=g, dt_ms=0.5)
        torch.cuda.synchronize()

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev0.record()
        for _ in range(T):
            neuron.step_fast(g_ampa_nS=g, dt_ms=0.5) if mode == "eager_fast" else neuron.step(g_ampa_nS=g, dt_ms=0.5)
        ev1.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_span_ms = float(ev0.elapsed_time(ev1))

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(T):
                neuron.step_fast(g_ampa_nS=g, dt_ms=0.5) if mode == "eager_fast" else neuron.step(g_ampa_nS=g, dt_ms=0.5)
            torch.cuda.synchronize()

    sync_us = 0.0
    memcpy_us = 0.0
    cuda_kernel_us = 0.0
    cpu_total_us = 0.0
    sync_calls = 0

    for evt in prof.key_averages():
        key = evt.key
        dev_t = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
        cpu_t = float(evt.self_cpu_time_total)
        cuda_kernel_us += dev_t
        cpu_total_us += cpu_t
        if any(tok in key for tok in ("Synchronize", "_local_scalar_dense", "item")):
            sync_us += cpu_t
            sync_calls += int(evt.count)
        if any(tok in key for tok in ("Memcpy", "memcpy", "to_copy")):
            memcpy_us += cpu_t

    sync_ms = sync_us / 1000.0
    memcpy_ms = memcpy_us / 1000.0
    cuda_kernel_ms = cuda_kernel_us / 1000.0
    prof_cpu_ms = cpu_total_us / 1000.0
    python_dispatch_ms = max(0.0, prof_cpu_ms - sync_ms - memcpy_ms)
    denom = max(1e-6, prof_cpu_ms)

    return {
        "batch_size": B,
        "steps": T,
        "dtype": dtype_str,
        "mode": mode,
        "clean_wall_ms": round(wall_ms, 3),
        "clean_gpu_span_ms": round(gpu_span_ms, 3),
        "neuron_steps_per_s": float((B * T) / (wall_ms / 1000.0)),
        "profiler_breakdown_ms": {
            "cpu_total_ms": round(prof_cpu_ms, 3),
            "python_and_dispatch_ms": round(python_dispatch_ms, 3),
            "cpu_gpu_sync_ms": round(sync_ms, 3),
            "host_device_transfer_ms": round(memcpy_ms, 3),
            "cuda_kernel_exec_ms": round(cuda_kernel_ms, 3),
        },
        "profiler_shares_of_cpu_wall_pct": {
            "python_and_dispatch_pct": round(100.0 * python_dispatch_ms / denom, 1),
            "cpu_gpu_sync_pct": round(100.0 * sync_ms / denom, 1),
            "host_device_transfer_pct": round(100.0 * memcpy_ms / denom, 1),
        },
        "sync_and_scalar_calls": sync_calls,
    }


def verify_numerical_equivalence() -> Dict[str, Any]:
    """Verify exact numerical equivalence of Schur-complement step_fast() vs linalg.solve step() at matched substep count."""
    cfg = NeuronConfig(point_neuron=False, num_dendrites=2, spike_mode="adex")
    B, T = 64, 100
    rng = np.random.default_rng(2026)
    g_np = rng.uniform(0.0, 12.0, size=(T, B, 4))
    g_np[:, 0, 0] = 28.0  # guarantees suprathreshold spiking, overshoot isolation & refractory clamping
    checks: Dict[str, Any] = {}

    for dev in ["cpu", "cuda"]:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        for dt_str, td in [("float64", torch.float64), ("float32", torch.float32)]:
            n_ref = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dt_str), batch_size=B, device=dev)
            n_opt = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dt_str), batch_size=B, device=dev)
            g_t = torch.tensor(g_np, dtype=td, device=dev)
            max_v_diff = 0.0
            max_w_diff = 0.0
            spike_mismatches = 0
            total_spikes_ref = 0
            for t in range(T):
                near = bool(torch.any(n_ref.v[:, n_ref.spike_idx] > (cfg.v_thresh_ais_mV - 6.0 * cfg.delta_t_ais_mV)))
                n_sub = 4 if near else 1
                o_ref = n_ref.step(g_ampa_nS=g_t[t], dt_ms=0.5)
                o_opt = n_opt.step_fast(g_ampa_nS=g_t[t], dt_ms=0.5, fixed_substeps=n_sub)
                max_v_diff = max(max_v_diff, float((o_ref.v_mV - o_opt.v_mV).abs().max().item()))
                max_w_diff = max(max_w_diff, float((o_ref.w_ais_pA - o_opt.w_ais_pA).abs().max().item()))
                spike_mismatches += int((o_ref.spikes != o_opt.spikes).sum().item())
                total_spikes_ref += int(o_ref.spikes.sum().item())
            tol = 1e-10 if dt_str == "float64" else 1e-4
            checks[f"{dev}_{dt_str}"] = {
                "max_abs_diff_v_mV": max_v_diff,
                "max_abs_diff_w_pA": max_w_diff,
                "spike_mismatches": spike_mismatches,
                "total_spikes_ref": total_spikes_ref,
                "tolerance_mV": tol,
                "passed": (max_v_diff < tol) and (spike_mismatches == 0),
            }
    return checks


def measure_long_window_gpu_energy(
    name: str,
    fn_one_unit: Callable[[], None],
    unit_neuron_steps: int,
    unit_trials: int,
    idle_power_w: float,
    target_window_s: float = 3.2,
    n_repeats: int = 5,
) -> Dict[str, Any]:
    """Controlled, repeated (N=5), long-window (>=3.0s) synchronized RTX 5070 throughput & energy."""
    t_w0 = time.perf_counter()
    warmup_calls = 0
    while (time.perf_counter() - t_w0) < 0.5 or warmup_calls < 3:
        fn_one_unit()
        torch.cuda.synchronize()
        warmup_calls += 1

    t_c0 = time.perf_counter()
    cal_calls = max(1, min(30, warmup_calls))
    for _ in range(cal_calls):
        fn_one_unit()
    torch.cuda.synchronize()
    per_call_s = (time.perf_counter() - t_c0) / cal_calls
    n_iters = max(1, int(math.ceil(target_window_s / max(per_call_s, 1e-7))))

    walls, thr_ns, thr_tr, p_act, p_net, gross_j_1m, net_j_1m, gross_j_256, net_j_256 = [], [], [], [], [], [], [], [], []
    sampler_backend = ""
    sample_counts = []

    for _ in range(n_repeats):
        torch.cuda.reset_peak_memory_stats()
        sampler = GPUPowerSampler(interval_s=0.03)
        sampler_backend = sampler.backend
        torch.cuda.synchronize()
        sampler.start()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fn_one_unit()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        samples = sampler.stop()
        wall_s = t1 - t0
        in_win = [w for ts, w in samples if t0 <= ts <= t1] or [w for _, w in samples]
        mean_pw = float(np.mean(in_win))
        net_pw = max(0.0, mean_pw - idle_power_w)
        tot_ns = n_iters * unit_neuron_steps
        tot_tr = n_iters * unit_trials
        gross_j = mean_pw * wall_s
        net_j = net_pw * wall_s

        walls.append(wall_s)
        thr_ns.append(tot_ns / wall_s)
        thr_tr.append(tot_tr / wall_s)
        p_act.append(mean_pw)
        p_net.append(net_pw)
        gross_j_1m.append(gross_j / (tot_ns / 1e6))
        net_j_1m.append(net_j / (tot_ns / 1e6))
        gross_j_256.append(gross_j / (tot_tr / 256.0))
        net_j_256.append(net_j / (tot_tr / 256.0))
        sample_counts.append(len(in_win))

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / 1e6)
    print(
        f"  [WP4 Energy] {name:30s}: {n_iters:5d} iters, wall={np.mean(walls):.2f}s, "
        f"thr={np.mean(thr_ns):>11,.0f} ns/s, P_act={np.mean(p_act):.2f}W (net {np.mean(p_net):.2f}W), "
        f"gross={np.mean(gross_j_1m):.4f} J/1M, net={np.mean(net_j_1m):.4f} J/1M",
        flush=True,
    )
    return {
        "n_repeats": n_repeats,
        "iters_per_repeat": n_iters,
        "total_neuron_steps_per_repeat": n_iters * unit_neuron_steps,
        "sampler_backend": sampler_backend,
        "mean_power_samples_per_repeat": float(np.mean(sample_counts)),
        "peak_vram_mb": peak_vram_mb,
        "wall_s": summarize(walls),
        "neuron_steps_per_s": summarize(thr_ns),
        "trials_per_s": summarize(thr_tr),
        "active_power_w": summarize(p_act),
        "idle_power_w": idle_power_w,
        "net_above_idle_power_w": summarize(p_net),
        "gross_energy_j_per_1m_neuron_steps": summarize(gross_j_1m),
        "net_energy_j_per_1m_neuron_steps": summarize(net_j_1m),
        "gross_energy_j_per_256_trials": summarize(gross_j_256),
        "net_energy_j_per_256_trials": summarize(net_j_256),
    }


def run_wp4() -> Dict[str, Any]:
    print("[WP4: CUDA Profiling, Schur+CUDAGraph Optimization & Synchronized Energy]", flush=True)
    gpu_name = torch.cuda.get_device_name(0)
    cfg = NeuronConfig(point_neuron=False, num_dendrites=2, spike_mode="adex")

    # 1. Exact numerical equivalence
    equiv = verify_numerical_equivalence()
    for k, v in equiv.items():
        print(f"  [Equiv] {k:12s}: max_v={v['max_abs_diff_v_mV']:.3e} mV, spk_mis={v['spike_mismatches']}, total_spk={v['total_spikes_ref']} -> {'PASS' if v['passed'] else 'FAIL'}", flush=True)

    # 2. Profiling breakdown: ref vs eager_fast vs cudagraph
    prof = {
        "B256_T100_f64_ref": profile_cuda_breakdown(256, 100, "float64", "ref"),
        "B256_T100_f64_eager_fast": profile_cuda_breakdown(256, 100, "float64", "eager_fast"),
        "B256_T100_f64_cudagraph": profile_cuda_breakdown(256, 100, "float64", "cudagraph"),
        "B256_T100_f32_ref": profile_cuda_breakdown(256, 100, "float32", "ref"),
        "B256_T100_f32_cudagraph": profile_cuda_breakdown(256, 100, "float32", "cudagraph"),
        "B1024_T200_f32_ref": profile_cuda_breakdown(1024, 200, "float32", "ref"),
        "B1024_T200_f32_cudagraph": profile_cuda_breakdown(1024, 200, "float32", "cudagraph"),
    }
    for k, v in prof.items():
        print(
            f"  [Profile] {k:24s}: wall={v['clean_wall_ms']:7.2f}ms ({v['neuron_steps_per_s']:>10,.0f} ns/s), "
            f"sync={v['profiler_shares_of_cpu_wall_pct']['cpu_gpu_sync_pct']:4.1f}%, "
            f"dispatch={v['profiler_shares_of_cpu_wall_pct']['python_and_dispatch_pct']:4.1f}%, "
            f"kernel={v['profiler_breakdown_ms']['cuda_kernel_exec_ms']:6.2f}ms, sync_calls={v['sync_and_scalar_calls']}",
            flush=True,
        )

    # 3. CPU 4-thread reference vs Schur step_fast
    cpu_bench: Dict[str, Any] = {}
    for dt_str, td in [("float64", torch.float64), ("float32", torch.float32)]:
        torch.set_num_threads(4)
        for label, use_fast in [("ref_step", False), ("opt_step_fast", True)]:
            neuron = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype=dt_str), batch_size=256, device="cpu")
            g = torch.full((256, 4), 2.5, dtype=td)
            for _ in range(5):
                neuron.step_fast(g_ampa_nS=g, dt_ms=0.5) if use_fast else neuron.step(g_ampa_nS=g, dt_ms=0.5)
            walls = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(100):
                    neuron.step_fast(g_ampa_nS=g, dt_ms=0.5) if use_fast else neuron.step(g_ampa_nS=g, dt_ms=0.5)
                walls.append(time.perf_counter() - t0)
            cpu_bench[f"UAN_K2_{label}_{dt_str}"] = {
                "wall_s": summarize(walls),
                "neuron_steps_per_s": summarize([25600.0 / w for w in walls]),
                "threads": 4,
                "energy_j": None,
            }

    # 4. Idle baseline (3.0s)
    torch.cuda.synchronize()
    time.sleep(2.0)
    idle_sampler = GPUPowerSampler(interval_s=0.05)
    idle_sampler.start()
    time.sleep(3.0)
    idle_pre_w = float(np.mean([w for _, w in idle_sampler.stop()]))
    print(f"  [Idle Pre] {idle_pre_w:.2f} W", flush=True)

    # 5. Long-window (>=3.0s, N=5) GPU energy comparisons
    gpu_energy: Dict[str, Any] = {}

    n_ref64 = UnifiedNeuronV1(cfg, solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"), batch_size=256, device="cuda")
    g_256_64 = torch.full((256, 4), 2.5, dtype=torch.float64, device="cuda")
    gpu_energy["UAN_K2_ref_B256_float64"] = measure_long_window_gpu_energy(
        "UAN_K2_ref_B256_float64",
        lambda: [n_ref64.step(g_ampa_nS=g_256_64, dt_ms=0.5) for _ in range(100)],
        25600, 256, idle_pre_w,
    )

    _, cg_256_64, _ = build_cuda_graph_runner(cfg, 256, 100, "float64")
    gpu_energy["UAN_K2_CUDAGraph_B256_float64"] = measure_long_window_gpu_energy(
        "UAN_K2_CUDAGraph_B256_float64", cg_256_64.replay, 25600, 256, idle_pre_w,
    )

    _, cg_256_32, _ = build_cuda_graph_runner(cfg, 256, 100, "float32")
    gpu_energy["UAN_K2_CUDAGraph_B256_float32"] = measure_long_window_gpu_energy(
        "UAN_K2_CUDAGraph_B256_float32", cg_256_32.replay, 25600, 256, idle_pre_w,
    )

    _, cg_1024_32, _ = build_cuda_graph_runner(cfg, 1024, 100, "float32")
    gpu_energy["UAN_K2_CUDAGraph_B1024_float32"] = measure_long_window_gpu_energy(
        "UAN_K2_CUDAGraph_B1024_float32", cg_1024_32.replay, 102400, 1024, idle_pre_w,
    )

    gru_g = nn.GRU(4, 6, batch_first=True).cuda().eval()
    x_g = torch.randn(256, 100, 4, device="cuda")
    def _run_gru():
        with torch.no_grad():
            gru_g(x_g)
    gpu_energy["Conv_GRU_B256_float32"] = measure_long_window_gpu_energy(
        "Conv_GRU_B256_float32", _run_gru, 25600, 256, idle_pre_w,
    )

    torch.cuda.synchronize()
    time.sleep(2.0)
    idle_sampler_post = GPUPowerSampler(interval_s=0.05)
    idle_sampler_post.start()
    time.sleep(3.0)
    idle_post_w = float(np.mean([w for _, w in idle_sampler_post.stop()]))
    print(f"  [Idle Post] {idle_post_w:.2f} W", flush=True)

    return {
        "work_package": "WP4_cuda_profiling_optimization_energy",
        "protocol_version": "v0.7.1",
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "energy_measurement_policy": "CPU power is unmeasured (null). GPU board power is measured over >=3.0s synchronized windows (N=5 repeats) with idle baseline subtracted; GPU-vs-GPU only.",
        "idle_baseline_w": {"pre_w": idle_pre_w, "post_w": idle_post_w, "mean_w": 0.5 * (idle_pre_w + idle_post_w)},
        "numerical_equivalence": equiv,
        "cuda_profiling_breakdown": prof,
        "speedups": {
            "cuda_B256_f64_cudagraph_vs_ref": round(gpu_energy["UAN_K2_CUDAGraph_B256_float64"]["neuron_steps_per_s"]["mean"] / gpu_energy["UAN_K2_ref_B256_float64"]["neuron_steps_per_s"]["mean"], 2),
            "cuda_B256_f32_cudagraph_vs_ref": round(prof["B256_T100_f32_cudagraph"]["neuron_steps_per_s"] / prof["B256_T100_f32_ref"]["neuron_steps_per_s"], 2),
            "cuda_B1024_f32_cudagraph_vs_ref": round(prof["B1024_T200_f32_cudagraph"]["neuron_steps_per_s"] / prof["B1024_T200_f32_ref"]["neuron_steps_per_s"], 2),
            "cuda_B256_f64_cudagraph_vs_cpu_4thread": round(gpu_energy["UAN_K2_CUDAGraph_B256_float64"]["neuron_steps_per_s"]["mean"] / cpu_bench["UAN_K2_ref_step_float64"]["neuron_steps_per_s"]["mean"], 2),
            "gpu_net_energy_reduction_B256_f64_x": round(gpu_energy["UAN_K2_ref_B256_float64"]["net_energy_j_per_1m_neuron_steps"]["mean"] / gpu_energy["UAN_K2_CUDAGraph_B256_float64"]["net_energy_j_per_1m_neuron_steps"]["mean"], 2),
            "gpu_net_energy_ratio_uan_opt_f32_vs_gru": round(gpu_energy["UAN_K2_CUDAGraph_B256_float32"]["net_energy_j_per_1m_neuron_steps"]["mean"] / gpu_energy["Conv_GRU_B256_float32"]["net_energy_j_per_1m_neuron_steps"]["mean"], 1),
        },
        "cpu_4thread_comparison": cpu_bench,
        "gpu_long_window_energy": gpu_energy,
    }


if __name__ == "__main__":
    out_path = REPO_ROOT / "docs" / "validation" / "V0_7_1_WP4_CUDA_PROFILE_ENERGY.json"
    result = run_wp4()
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"WP4_DONE -> {out_path}", flush=True)

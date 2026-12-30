"""Passive, opt-in cognitive electrophysiology and load telemetry observer (Phase 5C.5 WP3).

Terminology (explicit, non-literal):
  - EEG-inspired population activity proxies: software aggregate transmembrane-current proxies,
    event-rate distributions, cross-region correlations, bursts, and resolution-guarded spectral
    proxies. NOT equivalent to literal biological EEG.
  - ECG-inspired processing-event rhythm traces: software processing-cycle durations, event
    intervals, latency distributions, interval variability, queue depth, stalls, and recovery.
    NOT equivalent to literal biological ECG.
  - Hardware/resource metrics: CPU, RAM, VRAM (when CUDA is active), allocation/reclamation,
    execution time, and throughput. Energy is only reported if a verified hardware interface is
    available (otherwise explicitly marked unavailable).
  - Computational usefulness: task accuracy, stage-to-stage information retention, downstream
    response, learning progress, cost per useful operation, and correlation of activity/load
    with successful vs. failed trials.

Design invariant: the observer is strictly passive and opt-in. It never mutates neuron,
synapse, learning, routing, or scheduler state.
"""
from __future__ import annotations

import dataclasses
import math
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import psutil
import torch


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    if a_f.size < 2 or b_f.size != a_f.size:
        return 0.0
    sa = float(np.std(a_f))
    sb = float(np.std(b_f))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a_f, b_f)[0, 1])


def compute_spectral_proxies(signal_1d: np.ndarray, dt_ms: float) -> Dict[str, Any]:
    """Compute resolution-guarded spectral power proxies for an EEG-inspired population signal.

    Frequency bands whose lower bound is below the Rayleigh resolution (1 / window_s) or whose
    upper bound exceeds Nyquist are explicitly marked unresolved rather than fabricated.
    """
    sig = np.asarray(signal_1d, dtype=np.float64).ravel()
    n = int(sig.size)
    if n < 8 or dt_ms <= 0.0:
        return {"status": "insufficient_samples", "n_samples": n, "dt_ms": float(dt_ms)}
    fs_hz = 1000.0 / float(dt_ms)
    window_s = n * float(dt_ms) / 1000.0
    freq_res_hz = 1.0 / window_s
    nyquist_hz = 0.5 * fs_hz

    centered = sig - float(np.mean(sig))
    win = np.hanning(n)
    spec = np.fft.rfft(centered * win)
    freqs = np.fft.rfftfreq(n, d=float(dt_ms) / 1000.0)
    psd = (np.abs(spec) ** 2) / max(1e-12, float(np.sum(win ** 2)))
    total_power = float(np.sum(psd[1:])) if psd.size > 1 else 0.0

    bands = {
        "delta_1_4_hz": (1.0, 4.0),
        "theta_4_8_hz": (4.0, 8.0),
        "alpha_8_13_hz": (8.0, 13.0),
        "beta_13_30_hz": (13.0, 30.0),
        "gamma_30_100_hz": (30.0, 100.0),
        "high_gamma_100_300_hz": (100.0, 300.0),
    }
    band_out: Dict[str, Any] = {}
    for bname, (f_lo, f_hi) in bands.items():
        if f_lo < freq_res_hz or f_hi > nyquist_hz:
            band_out[bname] = {
                "status": "unresolved_short_window" if f_lo < freq_res_hz else "above_nyquist",
                "min_resolvable_hz": round(freq_res_hz, 3),
                "nyquist_hz": round(nyquist_hz, 3),
            }
        else:
            mask = (freqs >= f_lo) & (freqs < f_hi)
            p = float(np.sum(psd[mask])) if np.any(mask) else 0.0
            band_out[bname] = {
                "status": "resolved",
                "power": round(p, 6),
                "relative_power": round(p / total_power, 6) if total_power > 1e-12 else 0.0,
            }
    return {
        "n_samples": n,
        "dt_ms": float(dt_ms),
        "window_ms": round(window_s * 1000.0, 3),
        "freq_resolution_hz": round(freq_res_hz, 3),
        "nyquist_hz": round(nyquist_hz, 3),
        "total_ac_power": round(total_power, 6),
        "bands": band_out,
    }


def correlate_activity_with_outcome(
    records: Sequence["TelemetryTrialRecord"],
    metric_keys: Sequence[str],
) -> Dict[str, Any]:
    """Correlate activity and load metrics with successful vs. failed trials.

    High activity is never labeled waste unless it fails to correlate with useful output.
    """
    if not records:
        return {"n_trials": 0, "n_correct": 0, "n_failed": 0, "metrics": {}}
    y = np.array([1.0 if r.correct else 0.0 for r in records], dtype=np.float64)
    n_cor = int(np.sum(y > 0.5))
    n_fail = int(len(records) - n_cor)
    out: Dict[str, Any] = {}
    for k in metric_keys:
        vals = np.array([float(getattr(r, k)) for r in records], dtype=np.float64)
        c_vals = vals[y > 0.5]
        f_vals = vals[y <= 0.5]
        out[k] = {
            "correct_mean": round(float(np.mean(c_vals)), 6) if c_vals.size else None,
            "correct_sd": round(float(np.std(c_vals, ddof=1)), 6) if c_vals.size > 1 else 0.0,
            "failed_mean": round(float(np.mean(f_vals)), 6) if f_vals.size else None,
            "failed_sd": round(float(np.std(f_vals, ddof=1)), 6) if f_vals.size > 1 else 0.0,
            "point_biserial_r": round(_safe_corr(vals, y), 6),
        }
    return {
        "n_trials": len(records),
        "n_correct": n_cor,
        "n_failed": n_fail,
        "accuracy": round(float(np.mean(y)), 6),
        "metrics": out,
    }


@dataclasses.dataclass
class TelemetryTrialRecord:
    """Per-trial passive telemetry observation."""

    trial_idx: int
    correct: bool
    label: int
    cycle_duration_ms: float
    inter_trial_interval_ms: float
    queue_depth: int
    transmembrane_current_abs_mean_pA: float
    dend_soma_dipole_abs_mean_pA: float
    ais_spike_count: int
    ais_firing_rate_hz: float
    ais_burst_count: int
    ais_max_threshold_margin_mV: float
    downstream_spike_count: int
    downstream_g_mean_nS: float
    corr_dend_soma: float
    corr_soma_ais: float
    corr_ais_downstream: float
    rss_mb: float


class CognitiveTelemetryObserver:
    """Passive, opt-in diagnostic observer for EEG-inspired proxies, ECG-inspired rhythm,
    hardware resource usage, and computational usefulness.
    """

    def __init__(self, *, enabled: bool = True, track_allocations: bool = False) -> None:
        self.enabled = bool(enabled)
        self.track_allocations = bool(track_allocations)
        self._proc = psutil.Process()
        self.records: List[TelemetryTrialRecord] = []
        self._pop_current_traces: List[np.ndarray] = []
        self._t_start_ns: Optional[int] = None
        self._t_end_ns: Optional[int] = None
        self._last_event_ns: Optional[int] = None
        self._cpu_times_start: Optional[Any] = None
        self._cpu_times_end: Optional[Any] = None
        self._rss_start_mb: float = 0.0
        self._rss_peak_mb: float = 0.0
        self._alloc_current_kb: float = 0.0
        self._alloc_peak_kb: float = 0.0
        self._tracemalloc_started_here: bool = False
        self._dt_ms: float = 0.5

    def start(self) -> None:
        if not self.enabled:
            return
        self._t_start_ns = time.perf_counter_ns()
        self._last_event_ns = self._t_start_ns
        self._cpu_times_start = self._proc.cpu_times()
        self._rss_start_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
        self._rss_peak_mb = self._rss_start_mb
        if self.track_allocations and not tracemalloc.is_tracing():
            tracemalloc.start()
            self._tracemalloc_started_here = True

    def stop(self) -> None:
        if not self.enabled:
            return
        self._t_end_ns = time.perf_counter_ns()
        self._cpu_times_end = self._proc.cpu_times()
        rss_now = self._proc.memory_info().rss / (1024.0 * 1024.0)
        self._rss_peak_mb = max(self._rss_peak_mb, rss_now)
        if self.track_allocations and tracemalloc.is_tracing():
            cur, peak = tracemalloc.get_traced_memory()
            self._alloc_current_kb = cur / 1024.0
            self._alloc_peak_kb = peak / 1024.0
            if self._tracemalloc_started_here:
                tracemalloc.stop()
                self._tracemalloc_started_here = False

    def observe_trial(
        self,
        *,
        trial_idx: int,
        correct: bool,
        label: int,
        dt_ms: float,
        cycle_duration_ms: float,
        v_dend: np.ndarray,
        v_soma: np.ndarray,
        v_ais: np.ndarray,
        i_syn_dend: np.ndarray,
        i_axial_dend_soma: np.ndarray,
        i_axial_soma_ais: np.ndarray,
        ais_spikes: np.ndarray,
        ais_v_thresh_mV: float,
        downstream_g_nS: np.ndarray,
        downstream_spikes: int,
        queue_depth: int = 0,
    ) -> None:
        """Passively record one completed trial from read-only arrays."""
        if not self.enabled:
            return
        self._dt_ms = float(dt_ms)
        now_ns = time.perf_counter_ns()
        iti_ms = (now_ns - self._last_event_ns) / 1e6 if self._last_event_ns is not None else 0.0
        self._last_event_ns = now_ns

        # EEG-inspired population transmembrane-current proxy: aggregate over neurons & dendrites per timestep [T]
        t_steps = int(v_soma.shape[0])
        tm_proxy = np.sum(np.abs(i_syn_dend), axis=tuple(range(1, i_syn_dend.ndim))) + np.sum(
            np.abs(i_axial_dend_soma), axis=tuple(range(1, i_axial_dend_soma.ndim))
        )
        dipole_proxy = np.sum(i_axial_dend_soma, axis=tuple(range(1, i_axial_dend_soma.ndim))) - np.sum(
            i_axial_soma_ais, axis=tuple(range(1, i_axial_soma_ais.ndim))
        )
        self._pop_current_traces.append(dipole_proxy.astype(np.float64, copy=True))

        # Spike & burst metrics (burst = >= 2 consecutive spikes with ISI <= 15 ms)
        spk_arr = np.asarray(ais_spikes, dtype=np.float64)
        spk_count = int(np.sum(spk_arr > 0.5))
        n_neurons = int(spk_arr.shape[1]) if spk_arr.ndim >= 2 else 1
        trial_s = max(1e-6, t_steps * float(dt_ms) / 1000.0)
        rate_hz = spk_count / (n_neurons * trial_s)

        burst_count = 0
        for u in range(n_neurons):
            col = spk_arr[:, u] if spk_arr.ndim >= 2 else spk_arr
            times_ms = np.where(col > 0.5)[0] * float(dt_ms)
            if times_ms.size >= 2:
                isis = np.diff(times_ms)
                in_burst = False
                for isi in isis:
                    if isi <= 15.0:
                        if not in_burst:
                            burst_count += 1
                            in_burst = True
                    else:
                        in_burst = False

        # Cross-region synchronization/correlation
        vd_mean = np.mean(v_dend, axis=tuple(range(1, v_dend.ndim)))
        vs_mean = np.mean(v_soma, axis=tuple(range(1, v_soma.ndim))) if v_soma.ndim > 1 else v_soma
        va_mean = np.mean(v_ais, axis=tuple(range(1, v_ais.ndim))) if v_ais.ndim > 1 else v_ais
        dg_mean = (
            np.mean(downstream_g_nS, axis=tuple(range(1, downstream_g_nS.ndim)))
            if downstream_g_nS.ndim > 1
            else downstream_g_nS
        )

        max_margin = float(np.max(v_ais) - float(ais_v_thresh_mV))
        rss_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
        self._rss_peak_mb = max(self._rss_peak_mb, rss_mb)

        self.records.append(
            TelemetryTrialRecord(
                trial_idx=int(trial_idx),
                correct=bool(correct),
                label=int(label),
                cycle_duration_ms=float(cycle_duration_ms),
                inter_trial_interval_ms=float(iti_ms),
                queue_depth=int(queue_depth),
                transmembrane_current_abs_mean_pA=float(np.mean(tm_proxy)),
                dend_soma_dipole_abs_mean_pA=float(np.mean(np.abs(dipole_proxy))),
                ais_spike_count=spk_count,
                ais_firing_rate_hz=float(rate_hz),
                ais_burst_count=burst_count,
                ais_max_threshold_margin_mV=max_margin,
                downstream_spike_count=int(downstream_spikes),
                downstream_g_mean_nS=float(np.mean(downstream_g_nS)),
                corr_dend_soma=_safe_corr(vd_mean, vs_mean),
                corr_soma_ais=_safe_corr(vs_mean, va_mean),
                corr_ais_downstream=_safe_corr(va_mean, dg_mean),
                rss_mb=float(rss_mb),
            )
        )

    def summarize(self, *, stage_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Produce structured passive telemetry report across all 4 monitoring pillars."""
        if not self.records:
            return {"status": "no_trials_observed"}

        durs = np.array([r.cycle_duration_ms for r in self.records], dtype=np.float64)
        itis = np.array([r.inter_trial_interval_ms for r in self.records], dtype=np.float64)
        med_dur = float(np.median(durs))
        stall_mask = durs > (3.0 * max(1e-6, med_dur))
        stall_count = int(np.sum(stall_mask))
        # Recovery time: mean duration of the trial immediately following a stall
        rec_times = [float(durs[i + 1]) for i in range(len(durs) - 1) if stall_mask[i]]

        rates = np.array([r.ais_firing_rate_hz for r in self.records], dtype=np.float64)
        spks = np.array([r.ais_spike_count for r in self.records], dtype=np.float64)
        bursts = np.array([r.ais_burst_count for r in self.records], dtype=np.float64)
        margins = np.array([r.ais_max_threshold_margin_mV for r in self.records], dtype=np.float64)
        tm_cur = np.array([r.transmembrane_current_abs_mean_pA for r in self.records], dtype=np.float64)
        dip_cur = np.array([r.dend_soma_dipole_abs_mean_pA for r in self.records], dtype=np.float64)
        rx_spks = np.array([r.downstream_spike_count for r in self.records], dtype=np.float64)

        # Spectral proxy on trial-averaged dipole trace (and concatenated trace with window disclosure)
        mean_dipole = np.mean(np.stack(self._pop_current_traces, axis=0), axis=0)
        spec_trial = compute_spectral_proxies(mean_dipole, self._dt_ms)

        wall_s = (
            ((self._t_end_ns or time.perf_counter_ns()) - self._t_start_ns) / 1e9
            if self._t_start_ns is not None
            else float(np.sum(durs)) / 1000.0
        )
        cpu_user_s = 0.0
        cpu_sys_s = 0.0
        if self._cpu_times_start is not None and self._cpu_times_end is not None:
            cpu_user_s = float(self._cpu_times_end.user - self._cpu_times_start.user)
            cpu_sys_s = float(self._cpu_times_end.system - self._cpu_times_start.system)

        n_correct = int(sum(1 for r in self.records if r.correct))
        n_trials = len(self.records)
        cuda_active = bool(torch.cuda.is_available() and torch.cuda.memory_allocated() > 0)

        corr_summary = correlate_activity_with_outcome(
            self.records,
            (
                "transmembrane_current_abs_mean_pA",
                "dend_soma_dipole_abs_mean_pA",
                "ais_spike_count",
                "ais_max_threshold_margin_mV",
                "downstream_spike_count",
                "cycle_duration_ms",
                "corr_dend_soma",
                "corr_soma_ais",
            ),
        )

        return {
            "disclaimer": "EEG-inspired and ECG-inspired labels denote software architectural proxies only; they are NOT literal biological EEG or ECG recordings.",
            "n_trials": n_trials,
            "eeg_inspired_population_proxies": {
                "transmembrane_current_abs_mean_pA": round(float(np.mean(tm_cur)), 4),
                "transmembrane_current_abs_sd_pA": round(float(np.std(tm_cur, ddof=1)) if n_trials > 1 else 0.0, 4),
                "dend_soma_dipole_abs_mean_pA": round(float(np.mean(dip_cur)), 4),
                "ais_firing_rate_hz_mean": round(float(np.mean(rates)), 4),
                "ais_firing_rate_hz_p50": round(float(np.median(rates)), 4),
                "ais_firing_rate_hz_p90": round(float(np.percentile(rates, 90)), 4),
                "silent_trial_fraction": round(float(np.mean(spks == 0)), 4),
                "burst_trials_fraction": round(float(np.mean(bursts > 0)), 4),
                "mean_bursts_per_trial": round(float(np.mean(bursts)), 4),
                "ais_max_threshold_margin_mV_mean": round(float(np.mean(margins)), 4),
                "ais_max_threshold_margin_mV_p50": round(float(np.median(margins)), 4),
                "cross_region_corr_dend_soma": round(float(np.mean([r.corr_dend_soma for r in self.records])), 4),
                "cross_region_corr_soma_ais": round(float(np.mean([r.corr_soma_ais for r in self.records])), 4),
                "cross_region_corr_ais_downstream": round(float(np.mean([r.corr_ais_downstream for r in self.records])), 4),
                "spectral_proxy_trial_mean_dipole": spec_trial,
            },
            "ecg_inspired_processing_rhythm": {
                "cycle_duration_ms_mean": round(float(np.mean(durs)), 4),
                "cycle_duration_ms_sd": round(float(np.std(durs, ddof=1)) if n_trials > 1 else 0.0, 4),
                "cycle_duration_ms_p50": round(med_dur, 4),
                "cycle_duration_ms_p90": round(float(np.percentile(durs, 90)), 4),
                "cycle_duration_ms_p99": round(float(np.percentile(durs, 99)), 4),
                "cycle_duration_cv": round(float(np.std(durs) / max(1e-9, float(np.mean(durs)))), 4),
                "inter_trial_interval_ms_mean": round(float(np.mean(itis)), 4),
                "inter_trial_interval_cv": round(float(np.std(itis) / max(1e-9, float(np.mean(itis)))), 4),
                "max_queue_depth": int(max(r.queue_depth for r in self.records)),
                "stall_count_gt_3x_median": stall_count,
                "stall_recovery_ms_mean": round(float(np.mean(rec_times)), 4) if rec_times else None,
            },
            "hardware_resource_metrics": {
                "wall_time_s": round(wall_s, 4),
                "cpu_user_s": round(cpu_user_s, 4),
                "cpu_system_s": round(cpu_sys_s, 4),
                "cpu_utilization_ratio": round((cpu_user_s + cpu_sys_s) / max(1e-6, wall_s), 4),
                "rss_start_mb": round(self._rss_start_mb, 3),
                "rss_peak_mb": round(self._rss_peak_mb, 3),
                "rss_delta_mb": round(self._rss_peak_mb - self._rss_start_mb, 3),
                "tracemalloc_current_kb": round(self._alloc_current_kb, 3) if self.track_allocations else None,
                "tracemalloc_peak_kb": round(self._alloc_peak_kb, 3) if self.track_allocations else None,
                "gpu_active": cuda_active,
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 3) if cuda_active else 0.0,
                "throughput_trials_per_s": round(n_trials / max(1e-6, wall_s), 3),
                "energy_joules": "not_available_no_verified_hardware_interface",
            },
            "computational_usefulness_and_efficiency": {
                "accuracy": round(n_correct / max(1, n_trials), 4),
                "useful_correct_trials": n_correct,
                "useful_throughput_correct_per_s": round(n_correct / max(1e-6, wall_s), 3),
                "ms_per_correct_trial": round((wall_s * 1000.0) / n_correct, 4) if n_correct > 0 else None,
                "ais_spikes_per_correct_trial": round(float(np.sum(spks)) / n_correct, 4) if n_correct > 0 else None,
                "downstream_spikes_per_correct_trial": round(float(np.sum(rx_spks)) / n_correct, 4) if n_correct > 0 else None,
                "stage_information": stage_info,
                "outcome_correlations": corr_summary,
            },
        }

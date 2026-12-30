# Phase 5C.5 WP3 — Cognitive Electrophysiology & Load Telemetry Technical Specification

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development only, passive & opt-in (`enabled=False` by default).
**Implementation:** `src/unified_neuron_synapse/telemetry/cognitive_observer.py`
**Tests:** `tests/test_phase5c5_telemetry.py` (2/2 passed, including zero-perturbation bitwise parity).

## 1. Explicit Non-Literal Terminology Policy

This subsystem borrows diagnostic concepts from electrophysiology and systems performance engineering while keeping all terminology strictly non-literal:
- **EEG-inspired population activity proxies:** Software aggregates of modeled transmembrane currents, dipole proxies, firing rates, and cross-compartment correlations. **Not equivalent to scalp EEG recordings.**
- **ECG-inspired processing-event rhythm traces:** Execution-cycle timing, inter-event intervals, latency distributions, bursts, stalls, and queue depth. **Not equivalent to cardiac ECG.**
- **Hardware/resource metrics:** Wall-clock time, throughput, RSS RAM, Python heap allocations (`tracemalloc`), and CUDA VRAM when applicable.
- **Energy reporting rule:** Energy is reported **only** when read from a verified hardware power interface; otherwise explicitly recorded as `not_available_no_verified_hardware_interface` (never fabricated or estimated from TDP).

## 2. Architecture & Non-Perturbation Guarantee

`CognitiveTelemetryObserver` operates strictly out-of-band as a read-only sink over numpy copies of trial traces. It holds no mutable reference to neuron, synapse, plasticity, routing, or scheduler state.
- **Verified parity:** Both `tests/test_phase5c5_telemetry.py::test_telemetry_observer_zero_perturbation_parity` and all 12 WP2 config×pair runs verified identical predictions and identical `NetworkStateSnapshot.state_sha256` before and after instrumentation (`all_zero_perturbation_parity = True`).

## 3. Collected Metric Families

### 3.1 EEG-Inspired Population Activity Proxies
- **Aggregate transmembrane-current proxy:** `mean(|I_syn_dend| + |I_axial_dend_soma| + |I_axial_soma_ais|)` (pA).
- **Dendrite-to-soma axial dipole proxy:** `mean(|Σ_k I_axial_dend_soma,k|)` (pA), capturing current-source/sink separation rather than naive voltage averaging.
- **Event-rate & burst distributions:** AIS firing rate (Hz), burst fraction (ISI ≤ 10 ms), silent-trial fraction, and threshold-margin distribution (`max(V_ais) - V_thresh_ais`, mV).
- **Cross-region synchronization:** Pearson correlation between dendritic mean voltage and somatic voltage (`corr_dend_soma`), and between somatic and AIS voltage (`corr_soma_ais`).
- **Spectral/frequency proxy with Rayleigh resolution guard:** FFT band power is computed **only** for frequency bands whose lower edge satisfies `f_low >= 1 / window_s`. Bands below the Rayleigh limit (e.g., theta/alpha/beta on a 120 ms trial where `Δf = 8.33 Hz`) are explicitly flagged `unresolved_short_window` rather than reporting aliased noise.

### 3.2 ECG-Inspired Processing-Event Rhythm
- Cycle duration distribution (`mean`, `sd`, `p50`, `p95`, `max` ms), inter-event interval variability (CV), stall detection (`duration > 2.5 × median`), burst count, queue depth, and recovery latency.

### 3.3 Hardware & Resource Utilization
- Process RSS memory (MB), Python peak/current allocation (`tracemalloc`, KB), wall-clock elapsed time, throughput (trials/s), CUDA allocated/reserved VRAM (when GPU active; CPU float64 preferred for reference runs to avoid contending with shared GPU workloads), and energy status (`not_available_no_verified_hardware_interface`).

### 3.4 Computational Usefulness & Outcome Correlation
- Task accuracy, useful throughput (`correct_trials / s`), latency per useful trial (`ms / correct_trial`), AIS and downstream spikes per useful trial, and stage-to-stage information retention.
- **Productive vs. unproductive activity:** `correlate_activity_with_outcome` computes mean ± sd separately on **correct** vs **failed** trials plus point-biserial correlation `r` for every activity and load metric. High activity is **never** labeled waste unless it fails to produce useful task progress or downstream information transmission.

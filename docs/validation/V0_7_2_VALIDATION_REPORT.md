# v0.7.2 Pre-v0.8.0 Validation Report

**Release:** `v0.7.2` — Pre-v0.8.0 Validation & Float32 Audit Release
**Parent baseline:** `v0.7.1` (commit `ae1e911b65a3313bd5c0a85dc10721c4823cc816`, preserved byte-identical)
**Protocol:** `docs/validation/V0_7_2_VALIDATION_PROTOCOL.md` (frozen prior to execution, SHA-256 `ce75431707d10d1a15f4fd356921630abead10b342a81d05167dc41568b33c9d`)
**Hardware:** NVIDIA GeForce RTX 5070, PyTorch `2.11.0+cu128`, Python `3.14.4`
**Date:** 2026-12-28
**Scope:** Validate numerical precision safety, regression stability, and associative / generalization / continual-learning behavior of the `v0.7.1` remediated mechanisms (`A5` bounded-step + subthreshold-eligibility three-factor STDP, corrected `STP-AdEx` adaptation) before `v0.8.0` integration. WP4 is a design document only; no `v0.8.0` implementation was started and `src/` is unchanged from `v0.7.1`.

All numbers below are taken from the three result files:
- `docs/validation/V0_7_2_WP1_FLOAT32_AUDIT.json` (SHA-256 `310d12e66914d8ecec8bff12f62ea7c071ef19b0fba0f5143a33bd4146f81655`)
- `docs/validation/V0_7_2_WP2_REGRESSION_CAP3_CAP4.json` (SHA-256 `5cf09f2e33af486fbfa81fd0d3b7930b300ae7d82fb710c2cb2fa9333b58201f`)
- `docs/validation/V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json` (SHA-256 `00db7d15948ff8fe6713aba96c1985719253026b5eaa798db71d29e6ea467ae7`)

Table values are rounded to 4 decimals (throughput to whole nsteps/s); the JSON files hold full precision.

---

## Executive Summary

| Work package | Target | Pre-registered gate | Outcome | Decision |
|---|---|---|---|---|
| **WP1** | Four-way precision audit (`CPU f64`, `CUDA f64`, `CPU f32`, `CUDA f32`) | All behavioral gates (voltage alone is not sufficient) | `CUDA float64` passed all 15 Probe 1B gates. `CPU float32` and `CUDA float32` each failed only `bound_hit_diff` (rate `0.0559375` > `0.02`), with identical per-seed accuracy. Probe 1A `float32` shows large reset-window voltage excursions and spike-time shifts up to `0.384 ms`. `mixed_precision_required = true`. Probe 1C reproduced `~449k–452k` nsteps/s for `B=256 float32` under clean idle conditions, attributing the `v0.7.1` `63,147` nsteps/s long-window figure to GPU contention. | **Refine** (use `float64` for online plasticity until mixed precision is audited) |
| **WP2 Cap 3** | `A5` STDP regression, 10 seeds, fresh held-out streams | Fresh ID `>= 0.85`, fresh OOD `>= 0.80`, `>= 8/10` seeds `> 0.75` on both | Fresh ID `0.9163 ± 0.0547`, fresh OOD `0.8925 ± 0.0852`, `8/10` seeds `> 0.75`; `float32` identical to `float64` | **Retain** |
| **WP2 Cap 4** | `UAN_STP_AdEx` regression, 10 seeds, fresh streams | Pre-shift `>= 0.85`, steady-state `>= 0.80`, `>= +0.15` over `UAN_Fixed`, `>= 8/10` seeds recover | Pre-shift `0.9875`, steady-state `0.9983`, `+0.4983` over `UAN_Fixed` (`0.5`), `10/10` recovered; `float32` identical | **Retain** |
| **WP3 Cap 5** | Associative learning at 25 / 50 / 100 ms with `A5` | `>= 0.85` at 50 ms AND `>= 0.75` at 100 ms | `UAN_ThreeFactor_STDP_A5` `0.9617` / `0.9517` / `0.9467`, `10/10` seeds `>= 0.75` at each delay (vs `v0.7.0` `A0`: `0.795` / `0.772` / `0.693`) | **Retain** |
| **WP3 Cap 6** | Generalization ID + 3 OOD shifts | Mean OOD `>= 0.80` AND gap `<= ParamMatched_Linear_8p` | `UAN_Full_Compartmental_A5` ID `0.9183`, mean OOD `0.8539` (passes `>= 0.80`), gap `0.0644` > baseline gap `0.0278` (fails gap) | **Refine** |
| **WP3 Cap 7** | Stability, `partial_conflict` & `full_reversal` | `Acc_T2 >= 0.70` AND joint `> ParamMatched_Linear_8p` on BOTH regimes | `partial_conflict`: `A5` T2 `0.6200`, joint `0.6025` vs `0.8900` — failed. `full_reversal`: `A5` T2 `0.7625`, joint `0.5038` vs `0.5000` — regime passed, but T1 after `0.2450`, forgetting `0.5900` | **Refine** |
| **WP4** | `v0.8.0` integrated learning architecture design | Design only | `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md` | Design (no decision) |

> **Immutability note:** Tag `v0.7.1`, commit `ae1e911b65a3313bd5c0a85dc10721c4823cc816`, `manifests/RELEASE_v0.7.1_SHA256.json`, all `v0.7.0` and `v0.7.1` artifacts, and lines 1–40 of `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (SHA-256 `0edbbc23846073b39d000fe6865d9022d833b12dbe5d2adead7c5dd5f11d0d68`) are untouched. No claim of superiority over conventional networks or of biological equivalence is made.

---

## 1. WP1 — Four-Way Precision Numerical, Behavioral and Throughput Audit

Artifact: `docs/validation/V0_7_2_WP1_FLOAT32_AUDIT.json` (`scripts/run_v072_wp1_float32_audit.py`). Reference for every comparison: `CPU float64`.

### 1.1 Probe 1A — Compartmental `K2` AdEx Neuron and Spike-Reset Dynamics

`B=16`, `T=200` steps (`100 ms`), `dt = 0.5 ms`, `adex_substeps = 4`. Reference: `185` spikes, mean rate `115.625 Hz`. Reset window = `±2` steps around any reference spike.

| Step kernel | Mode | V MAE (mV) | V max (mV) | Reset-window MAE (mV) | Reset-window max (mV) | Non-reset max (mV) | Spikes | Spike-step mismatches | Spike-time max diff (ms) | Rate MAE (Hz) | `w_a` MAE / max (pA) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `step` | `CUDA float64` | `3.281e-11` | `1.925e-07` | `8.461e-11` | `1.925e-07` | `2.879e-09` | 185 | 0 | `4.265e-10` | 0.0 | `0.0` / `0.0` |
| `step` | `CPU float32` | `0.02057` | `64.9618` | `0.05369` | `64.9618` | `1.6565` | 185 | 4 | `0.3640` | 0.0 | `0.006815` / `10.0003` |
| `step` | `CUDA float32` | `0.02033` | `64.9618` | `0.05325` | `64.9618` | `1.6407` | 185 | 4 | `0.3647` | 0.0 | `0.006815` / `10.0003` |
| `step_fast` | `CUDA float64` | `1.291e-14` | `7.100e-12` | `2.487e-14` | `7.100e-12` | `4.974e-13` | 185 | 0 | `1.279e-13` | 0.0 | `0.0` / `0.0` |
| `step_fast` | `CPU float32` | `0.01394` | `21.3302` | `0.02410` | `21.3302` | `1.7827` | 185 | 2 | `0.3841` | 0.0 | `0.003673` / `9.9996` |
| `step_fast` | `CUDA float32` | `0.01393` | `21.3302` | `0.02409` | `21.3302` | `1.7827` | 185 | 2 | `0.3841` | 0.0 | `0.003673` / `9.9996` |

**Reading:** `CUDA float64` reproduces the reference to `~1e-7 mV` or better. `float32` keeps the total spike count (`185/185`) and mean rate, and its overall voltage MAE (`0.0139`–`0.0206 mV`) is within the `0.05 mV` tolerance, but near resets the voltage differs by up to `64.96 mV` (`step`) or `21.33 mV` (`step_fast`), a few spikes land on different steps (`4` and `2` spike-step mismatches), and individual spike times shift by up to `0.364`–`0.384 ms`. That is larger than the `0.10 ms` `float32` spike-time tolerance defined for Probe 1B. The adaptation variable differs by up to `~10 pA` at its maximum. This is the negative finding behind keeping AdEx reset dynamics in `float64` for sensitive runs. (The `spike_mismatch_rate` field is `0.0` for all modes because it is computed from total spike-count differences, which are zero; the step-level mismatches are recorded separately in `spike_step_mismatches`.)

### 1.2 Probe 1B — Full Microcircuit + Dynamic Synapse + `A5` STDP Behavioral Audit

5 seeds `[201..205]`, Cap 3 temporal sequence task, 80 training trials, 80 fresh ID and 80 fresh OOD test trials.

Reference `CPU float64`: ID mean `0.89`, OOD mean `0.8975`, `4/5` seeds passed `>= 0.75` (seed `203`: ID `0.725`, OOD `0.75`, failed).

| Metric | `CUDA float64` | `CPU float32` | `CUDA float32` | `f64` gate | `f32` gate |
|---|---:|---:|---:|---|---|
| Soma V MAE (mV) | `8.979e-14` | `5.163e-05` | `5.571e-05` | `<= 1e-6` | `<= 0.05` |
| Adaptation `w_a` MAE (pA) | `1.764e-14` | `1.260e-05` | `1.328e-05` | `<= 1e-5` | `<= 0.5` |
| Spike mismatch rate | `0.0` | `0.0` | `0.0` | `0.0` | `<= 0.005` |
| Spike-time max diff (ms) | `9.436e-12` | `0.001873` | `0.003370` | `<= 1e-6` | `<= 0.10` |
| Release count mismatch rate | `0.0` | `0.0` | `0.0` | `0.0` | `<= 0.005` |
| Release-time max diff (ms) | `0.0` | `8.057e-07` | `8.057e-07` | `<= 1e-6` | `<= 0.10` |
| Arrival count mismatch rate | `0.0` | `0.0` | `0.0` | `0.0` | `<= 0.005` |
| Arrival-time max diff (ms) | `0.0` | `8.057e-07` | `8.057e-07` | `<= 1e-6` | `<= 0.10` |
| STP `u` max diff | `0.0` | `4.386e-08` | `4.386e-08` | `<= 1e-6` | `<= 1e-3` |
| STP `x` max diff | `0.0` | `9.697e-09` | `9.697e-09` | `<= 1e-6` | `<= 1e-3` |
| Eligibility `p` max diff | `6.661e-16` | `7.621e-07` | `7.793e-07` | — | — |
| Eligibility `r` max diff | `3.127e-13` | `8.307e-05` | `2.075e-04` | — | — |
| Eligibility `e` MAE | `3.444e-15` | `2.189e-06` | `2.643e-06` | `<= 1e-6` | `<= 0.01` |
| Eligibility `e` max diff | `8.034e-13` | `1.616e-04` | `4.040e-04` | `<= 1e-6` | `<= 0.05` |
| Weight update `dw` MAE / max | `5.319e-17` / `3.209e-14` | `2.849e-08` / `6.463e-06` | `3.515e-08` / `1.616e-05` | — | — |
| Final weight MAE | `2.067e-15` | `8.140e-07` | `1.036e-06` | `<= 1e-6` | `<= 0.01` |
| Final weight max diff | `2.986e-14` | `6.305e-06` | `1.444e-05` | — | — |
| Bound-hit diff count / rate | `0` / `0.0` | `179` / `0.0559375` | `179` / `0.0559375` | `0%` | `<= 2.0%` |
| Rate MAE (Hz) | `0.0` | `0.0` | `0.0` | `<= 1e-5` | `<= 0.5` |
| ID / OOD mean | `0.89` / `0.8975` | `0.89` / `0.8975` | `0.89` / `0.8975` | — | — |
| Mean abs diff ID / OOD | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` / `0.0` | `0.0` | `<= 0.02` |
| Max per-seed abs diff | `0.0` | `0.0` | `0.0` | `0.0` | `<= 0.05` |
| Pass agreement | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| **All gates passed** | **true** | **false** (`bound_hit_diff`) | **false** (`bound_hit_diff`) | | |

Per-seed outcomes (identical ID/OOD accuracy in all four modes):

| Seed | ID | OOD | Passed `> 0.75` | `CUDA f64` final-w max diff | `CPU f32` final-w max diff | `CUDA f32` final-w max diff |
|---|---:|---:|---|---:|---:|---:|
| 201 | `0.9625` | `0.9125` | yes | `2.609e-15` | `6.215e-06` | `1.444e-05` |
| 202 | `0.7625` | `0.8250` | yes | `6.439e-15` | `7.248e-07` | `9.632e-07` |
| 203 | `0.7250` | `0.7500` | **no** | `4.441e-16` | `1.155e-06` | `1.304e-06` |
| 204 | `1.0000` | `1.0000` | yes | `3.553e-15` | `1.466e-06` | `7.516e-07` |
| 205 | `1.0000` | `1.0000` | yes | `2.986e-14` | `6.305e-06` | `5.411e-06` |

**Reading:** In the learning microcircuit, `float32` preserved spikes, synaptic event counts and timing, STP state, eligibility traces, final weights and every per-seed accuracy exactly at the decision level. The single failed gate is the weight-bound hit discrepancy: `179` differences in `w_min`/`w_max` hit counts across the 5 seeds × 80 training trials × 8 edges (denominator `3200`), i.e. rate `0.0559375`, above the `0.02` limit. Bound-hit behavior is part of the plasticity mechanism (weights pinned at `w_min` were the root of the `v0.7.0` silent-output deadlock), so this discrepancy is treated as a real precision risk for online plasticity even though accuracy did not change on these seeds. The audit script's bound-hit test counts a hit when the stored weight is within `1e-12` of the bound.

### 1.3 Probe 1C — Throughput Discrepancy Reconciliation

| Configuration | Single replay wall | Single replay GPU event | 50-iter batched wall | 50-iter per-sync wall | 3 s window, no polling | 3 s window, `nvidia-smi` polling |
|---|---:|---:|---:|---:|---:|---:|
| `B=256, T=100, float32` | `450,144` | `451,373` | `451,334` | `451,688` | `448,970` | `448,867` |
| `B=256, T=100, float64` | `385,297` | `386,289` | `385,422` | `391,543` | `398,953` | `396,457` |
| `B=1024, T=100, float32` | `1,811,979` | `1,814,775` | `1,842,144` | `1,841,850` | `1,843,683` | `1,832,395` |

(nsteps/s, rounded to whole numbers.) Discarded-reference `B=256 float32`: `457,996` nsteps/s. Start telemetry: graphics clock `180 MHz`, `14.24 W`, `37 °C`, `P3`; after runs: `2887 MHz`, `~44.8–45.1 W`, `40–41 °C`, `P1`. `pynvml` was not available (`has_pynvml = false`), so telemetry used `nvidia-smi`.

`v0.7.1` reference: profiler `B=256 f32` `458,272.17` nsteps/s; long-window energy `B=256 f32` `63,147.17` nsteps/s; `v0.7.1` energy idle baseline `51.86 W`.

**Root cause (as recorded):** "The v0.7.1 long-window energy run experienced concurrent GPU contention (recorded idle baseline was 51.86 W vs true idle ~7.8 W on RTX 5070), throttling B=256 float32 CUDAGraph from ~458k to 63.1k nsteps/s and B=1024 float32 from ~1.80M to 221k nsteps/s. Under clean idle GPU conditions, single-replay, 50-iter batched, 3.2s unpolled, 3.2s nvidia-smi-polled, and discarded-ref CUDAGraph replays all reproduce ~440k-462k nsteps/s." Timing method, batching and polling did not cause the discrepancy.

### 1.4 Precision Verdict and Mixed-Precision Recommendation

- `cuda_f64_all_gates_passed = true`
- `cpu_f32_all_gates_passed = false`
- `cuda_f32_all_gates_passed = false`
- `mixed_precision_required = true`

**Verdict:** `CUDA float64` is safe for forward simulation and online plasticity. `float32` reproduced task accuracy exactly on Probe 1B and in WP2, but it failed the pre-registered bound-hit gate and showed reset-window spike-time shifts in Probe 1A, so plain `float32` is **not approved for online plasticity**. **Recommendation:** keep `float64` for plasticity master weights, `A5` updates and `w_min`/`w_max` bound checks, and for AdEx reset/substep state; `float32` may be considered for forward state only after verification. The protocol's mixed-precision contingency called for implementing and auditing a mixed-precision mode against the same thresholds if `float32` failed any gate. **That mixed-precision implementation and audit was not performed in `v0.7.2`**; it remains an open item. Consistent with this verdict, WP3 ran in `cpu_float64_verified_reference`.

WP1 wall time: `4051.9 s`.

---

## 2. WP2 — Regression: Capabilities 3 and 4 (10 Seeds, Fresh Held-Out Trials)

Artifact: `docs/validation/V0_7_2_WP2_REGRESSION_CAP3_CAP4.json` (`scripts/run_v072_wp2_regression_cap3_cap4.py`). Seeds `[101..110]`. Fresh streams: Cap 3 ID `seed + 20300`, OOD `seed + 20400`; Cap 4 calibration `seed + 24100`, test `seed + 24200`.

### 2.1 Cap 3 — `A5` Bounded-Step + Subthreshold Eligibility STDP

| Precision | Fresh ID (mean ± sd) | Min / Max | Fresh OOD (mean ± sd) | Min / Max | Seeds `> 0.75` (both) | Passed regression |
|---|---|---|---|---|---:|---|
| `float64` | `0.9163 ± 0.0547` | `0.8125` / `1.0` | `0.8925 ± 0.0852` | `0.75` / `1.0` | 8/10 | **true** |
| `float32` | `0.9163 ± 0.0547` | `0.8125` / `1.0` | `0.8925 ± 0.0852` | `0.75` / `1.0` | 8/10 | **true** |

`float32` vs `float64`: mean abs diff ID `0.0`, OOD `0.0`, max abs diff `0.0`, pass agreement `10/10`.

Per-seed (`float64`; `float32` identical):

| Seed | Val | Fresh ID | Fresh OOD | Passed > 0.75 (both) |
|---|---:|---:|---:|---|
| 101 | 0.7250 | 0.8625 | 0.8750 | yes |
| 102 | 1.0000 | 0.9500 | 0.9750 | yes |
| 103 | 0.8750 | 0.9000 | 0.9375 | yes |
| 104 | 0.9500 | 0.9250 | 0.8750 | yes |
| 105 | 0.8250 | 0.8875 | 0.7500 | **no** |
| 106 | 0.8500 | 0.8125 | 0.7500 | **no** |
| 107 | 1.0000 | 1.0000 | 1.0000 | yes |
| 108 | 0.9000 | 0.9125 | 0.9500 | yes |
| 109 | 0.9500 | 0.9375 | 0.9125 | yes |
| 110 | 0.9750 | 0.9750 | 0.9000 | yes |

Seeds `105` and `106` have fresh OOD exactly `0.75`, which does not satisfy `> 0.75`; `8/10` meets the `>= 8/10` requirement. The `v0.7.1` result (`0.919` ID / `0.908` OOD, `10/10`) was measured on its own held-out streams; on these fresh streams the mean remains above threshold but seed reliability is `8/10`. **Decision: Retain.**

### 2.2 Cap 4 — Corrected `STP-AdEx` Adaptation

| Precision | Condition | Pre-shift | Immediate post-shift | Steady-state post-shift | Cumulative post-shift error | Recovery (ms) | Seeds recovered `>= 0.80` |
|---|---|---|---|---|---|---|---:|
| `float64` | `UAN_STP_AdEx` | `0.9875 ± 0.0049` | `0.9000 ± 0.0833` | `0.9983 ± 0.0035` | `0.0215 ± 0.0151` | `24.0 ± 12.6` | 10/10 |
| `float64` | `UAN_Fixed` | `0.9685 ± 0.0094` | `0.5025 ± 0.0079` | `0.5000 ± 0.0000` | `0.4995 ± 0.0016` | — | 0/10 |
| `float32` | `UAN_STP_AdEx` | `0.9875 ± 0.0049` | `0.9000 ± 0.0833` | `0.9983 ± 0.0035` | `0.0215 ± 0.0151` | `24.0 ± 12.6` | 10/10 |
| `float32` | `UAN_Fixed` | `0.9685 ± 0.0094` | `0.5025 ± 0.0079` | `0.5000 ± 0.0000` | `0.4995 ± 0.0016` | — | 0/10 |

`float32` vs `float64`: mean abs diff pre `0.0`, immediate `0.0`, steady-state `0.0`, max abs diff steady-state `0.0`. Both precisions: `passed_regression = true`.

Per-seed (`float64`; `float32` identical):

| Seed | `UAN_STP_AdEx` pre | immediate post | steady-state post | recovery (ms) | `UAN_Fixed` pre | `UAN_Fixed` steady-state post |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 0.9900 | 0.9750 | 0.9917 | 20.0 | 0.9650 | 0.5000 |
| 102 | 0.9900 | 1.0000 | 0.9917 | 20.0 | 0.9650 | 0.5000 |
| 103 | 0.9850 | 0.9750 | 1.0000 | 20.0 | 0.9600 | 0.5000 |
| 104 | 0.9800 | 0.9000 | 1.0000 | 20.0 | 0.9650 | 0.5000 |
| 105 | 0.9850 | 0.8000 | 1.0000 | 20.0 | 0.9800 | 0.5000 |
| 106 | 0.9900 | 0.9000 | 1.0000 | 20.0 | 0.9600 | 0.5000 |
| 107 | 0.9800 | 0.7750 | 1.0000 | 60.0 | 0.9800 | 0.5000 |
| 108 | 0.9900 | 0.9000 | 1.0000 | 20.0 | 0.9800 | 0.5000 |
| 109 | 0.9950 | 0.8000 | 1.0000 | 20.0 | 0.9750 | 0.5000 |
| 110 | 0.9900 | 0.9750 | 1.0000 | 20.0 | 0.9550 | 0.5000 |


**Decision: Retain.** WP2 wall time: `483.8 s`.

---

## 3. WP3 — Retest Capabilities 5, 6 and 7 with Remediated `A5` STDP

Artifact: `docs/validation/V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json` (`scripts/run_v072_wp3_cap5_cap6_cap7_retest.py`). Precision mode: `cpu_float64_verified_reference`. Seeds `[101..110]`; `v0.7.0` task definitions, splits, baselines, parameter accounting and thresholds reused, with `A0` STDP replaced by `A5`.

### 3.1 Cap 5 — Associative Learning (25, 50, 100 ms)

Split: 60 train / 30 val / 60 test per delay per seed. Threshold: mean `>= 0.85` at 50 ms AND `>= 0.75` at 100 ms.

| Condition | Params (trainable/total) | 25 ms | 50 ms | 100 ms | Delay sensitivity (25−100 ms) | Seeds ≥ 0.75 (25/50/100 ms) |
|---|---:|---:|---:|---:|---:|---:|
| `UAN_Fixed` | 0 / 8 | 0.4633 ± 0.0684 | 0.4950 ± 0.0930 | 0.5083 ± 0.0806 | -0.0450 | 0 / 0 / 0 |
| `UAN_STP_Only` | 0 / 8 | 0.5217 ± 0.0653 | 0.5150 ± 0.0951 | 0.5117 ± 0.0676 | 0.0100 | 0 / 0 / 0 |
| `UAN_ThreeFactor_STDP_A5` | 8 / 8 | 0.9617 ± 0.0273 | 0.9517 ± 0.0319 | 0.9467 ± 0.0270 | 0.0150 | 10 / 10 / 10 |
| `ParamMatched_Linear_8p` | 8 / 8 | 0.9933 ± 0.0086 | 0.9917 ± 0.0088 | 0.9917 ± 0.0088 | 0.0017 | 10 / 10 / 10 |
| `Conv_GRU_230p` | 230 / 230 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 | 0 / 0 / 0 |

Per-seed `UAN_ThreeFactor_STDP_A5` test accuracy (25 / 50 / 100 ms):

| Seed | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 ms | 0.9667 | 0.9833 | 0.9333 | 0.9500 | 0.9833 | 0.9833 | 0.9167 | 1.0000 | 0.9333 | 0.9667 |
| 50 ms | 0.9333 | 1.0000 | 0.9333 | 0.9667 | 0.9500 | 0.9833 | 0.9667 | 0.8833 | 0.9500 | 0.9500 |
| 100 ms | 0.9167 | 0.9333 | 0.9667 | 0.9167 | 0.9833 | 0.9833 | 0.9500 | 0.9333 | 0.9667 | 0.9167 |

**Result:** `UAN_ThreeFactor_STDP_A5` passes both thresholds (`0.9517 >= 0.85` at 50 ms, `0.9467 >= 0.75` at 100 ms) with `10/10` seeds `>= 0.75` at every delay and small delay sensitivity (`0.0150`). `ParamMatched_Linear_8p` remains higher (`0.9917` at 50 and 100 ms). `UAN_Fixed` and `UAN_STP_Only` stay near chance, showing the association depends on the three-factor rule. `Conv_GRU_230p` is at `0.5` on every seed under the campaign budget. **Passed: true. Decision: Retain.**

### 3.2 Cap 6 — Generalization (ID and 3 OOD Shifts)

Split: 80 clean train / 40 clean val / 60 ID test / 60 per OOD shift. Threshold: mean OOD `>= 0.80` AND gap (ID − OOD) `<= ParamMatched_Linear_8p`.

| Condition | Params (trainable) | ID | Mean OOD | Gap (ID − OOD) | OOD `jitter_4ms` | OOD `dropout_30pct` | OOD `rate_scale_1_5x` | Seeds mean OOD ≥ 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `UAN_ThreeFactor_STDP_A5` | 8 | 0.9217 ± 0.0401 | 0.8511 ± 0.0459 | 0.0706 ± 0.0302 | 0.8900 | 0.8400 | 0.8233 | 8/10 |
| `UAN_Full_Compartmental_A5` | 8 | 0.9183 ± 0.0468 | 0.8539 ± 0.0253 | 0.0644 ± 0.0269 | 0.8983 | 0.8600 | 0.8033 | 10/10 |
| `ParamMatched_Linear_8p` | 8 | 0.9900 ± 0.0179 | 0.9622 ± 0.0130 | 0.0278 ± 0.0201 | 0.9967 | 0.8933 | 0.9967 | 10/10 |
| `Conv_MLP_130p` | 128 | 0.9867 ± 0.0172 | 0.9639 ± 0.0151 | 0.0228 ± 0.0250 | 0.9967 | 0.9000 | 0.9950 | 10/10 |
| `Conv_GRU_230p` | 230 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 | 0.5000 | 0.5000 | 0/10 |

Per-seed `UAN_ThreeFactor_STDP_A5`:

| Seed | ID | `jitter_4ms` | `dropout_30pct` | `rate_scale_1_5x` | Mean OOD | Gap |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 0.8667 | 0.8167 | 0.8833 | 0.7000 | 0.8000 | 0.0667 |
| 102 | 0.9500 | 0.9667 | 0.8333 | 0.9167 | 0.9056 | 0.0444 |
| 103 | 0.9500 | 0.8333 | 0.8667 | 0.8667 | 0.8556 | 0.0944 |
| 104 | 0.9667 | 0.9833 | 0.9167 | 0.8500 | 0.9167 | 0.0500 |
| 105 | 0.9167 | 0.8833 | 0.8500 | 0.7667 | 0.8333 | 0.0833 |
| 106 | 0.9000 | 0.9500 | 0.8000 | 0.8667 | 0.8722 | 0.0278 |
| 107 | 0.9333 | 0.8333 | 0.7500 | 0.8333 | 0.8056 | 0.1278 |
| 108 | 0.9167 | 0.9167 | 0.8667 | 0.8333 | 0.8722 | 0.0444 |
| 109 | 0.9667 | 0.9833 | 0.8333 | 0.8000 | 0.8722 | 0.0944 |
| 110 | 0.8500 | 0.7333 | 0.8000 | 0.8000 | 0.7778 | 0.0722 |

Per-seed `UAN_Full_Compartmental_A5`:

| Seed | ID | `jitter_4ms` | `dropout_30pct` | `rate_scale_1_5x` | Mean OOD | Gap |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 0.9333 | 0.8833 | 0.8167 | 0.8833 | 0.8611 | 0.0722 |
| 102 | 0.9000 | 0.9500 | 0.8500 | 0.8167 | 0.8722 | 0.0278 |
| 103 | 0.9833 | 0.8500 | 0.8833 | 0.9000 | 0.8778 | 0.1056 |
| 104 | 0.9333 | 0.9167 | 0.9000 | 0.8000 | 0.8722 | 0.0611 |
| 105 | 0.8833 | 0.8500 | 0.8500 | 0.7833 | 0.8278 | 0.0556 |
| 106 | 0.9333 | 0.9667 | 0.8167 | 0.8000 | 0.8611 | 0.0722 |
| 107 | 0.8167 | 0.8667 | 0.8333 | 0.7000 | 0.8000 | 0.0167 |
| 108 | 0.9333 | 0.8500 | 0.9167 | 0.7833 | 0.8500 | 0.0833 |
| 109 | 0.9667 | 0.9667 | 0.9000 | 0.7667 | 0.8778 | 0.0889 |
| 110 | 0.9000 | 0.8833 | 0.8333 | 0.8000 | 0.8389 | 0.0611 |


**Result:** Best UAN variant `UAN_Full_Compartmental_A5`: mean OOD `0.8539 >= 0.80` (first part passes), but gap `0.0644 > 0.0278` (parameter-matched baseline gap), so the gate fails. Per shift, the UAN drops most on `rate_scale_1_5x` (`0.8033`) and `dropout_30pct` (`0.8600`), while the baseline stays at `0.9967` on `jitter_4ms` and `rate_scale_1_5x`. `v0.7.0` `A0` had OOD `0.734` with gap `0.032`; `A5` raises absolute OOD accuracy but widens the gap because ID accuracy rose more. **Passed: false. Decision: Refine.**

### 3.3 Cap 7 — Stability / Continual Learning

Split: 60 Task 1 train / 60 Task 2 train / 40 Task 1 test / 40 Task 2 test per regime per seed. Threshold: `Acc_T2 >= 0.70` AND joint score `> ParamMatched_Linear_8p` on BOTH regimes. Forgetting = T1 before − T1 after, and is **never** interpreted as stability unless `Acc_T2 >= 0.70`.

**Regime `partial_conflict`** — `passed_regime = False`, `uan_acc_t2_ge_070 = False`, `uan_joint_gt_param_matched = False`, `forgetting_interpretable = False`

| Condition | Params (trainable) | T1 before | T2 acquisition | T1 after | Forgetting (T1 before − T1 after) | Joint score | Seeds T2 ≥ 0.70 | Forgetting interpretable? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `UAN_Fixed` | 0 | 0.4825 ± 0.0842 | 0.5225 ± 0.0712 | 0.4825 ± 0.0842 | 0.0000 ± 0.0000 | 0.5025 ± 0.0394 | 0/10 | **no** (T2 < 0.70) |
| `UAN_ThreeFactor_STDP_A5` | 8 | 0.8350 ± 0.1068 | 0.6200 ± 0.0468 | 0.5850 ± 0.0568 | 0.2500 ± 0.1247 | 0.6025 ± 0.0444 | 0/10 | **no** (T2 < 0.70) |
| `UAN_ThreeFactor_STDP_A5_Homeostatic` | 10 | 0.7925 ± 0.1405 | 0.5825 ± 0.1275 | 0.5250 ± 0.0408 | 0.2675 ± 0.1434 | 0.5538 ± 0.0773 | 2/10 | **no** (T2 < 0.70) |
| `ParamMatched_Linear_8p` | 8 | 0.9225 ± 0.0909 | 0.9425 ± 0.0566 | 0.8375 ± 0.0868 | 0.0850 ± 0.0929 | 0.8900 ± 0.0658 | 10/10 | yes |
| `Conv_MLP_130p` | 128 | 0.9175 ± 0.0808 | 0.9600 ± 0.0269 | 0.7850 ± 0.1075 | 0.1325 ± 0.1297 | 0.8725 ± 0.0589 | 10/10 | yes |
| `Conv_GRU_230p` | 230 | 0.5000 ± 0.0000 | 0.5350 ± 0.1107 | 0.5400 ± 0.1265 | -0.0400 ± 0.1265 | 0.5375 ± 0.1186 | 1/10 | **no** (T2 < 0.70) |

**Regime `full_reversal`** — `passed_regime = True`, `uan_acc_t2_ge_070 = True`, `uan_joint_gt_param_matched = True`, `forgetting_interpretable = True`

| Condition | Params (trainable) | T1 before | T2 acquisition | T1 after | Forgetting (T1 before − T1 after) | Joint score | Seeds T2 ≥ 0.70 | Forgetting interpretable? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `UAN_Fixed` | 0 | 0.4825 ± 0.0842 | 0.5150 ± 0.0952 | 0.4825 ± 0.0842 | 0.0000 ± 0.0000 | 0.4987 ± 0.0466 | 0/10 | **no** (T2 < 0.70) |
| `UAN_ThreeFactor_STDP_A5` | 8 | 0.8350 ± 0.1068 | 0.7625 ± 0.0995 | 0.2450 ± 0.0963 | 0.5900 ± 0.1608 | 0.5038 ± 0.0417 | 6/10 | yes |
| `UAN_ThreeFactor_STDP_A5_Homeostatic` | 10 | 0.7925 ± 0.1405 | 0.6500 ± 0.1856 | 0.3525 ± 0.1854 | 0.4400 ± 0.2028 | 0.5012 ± 0.0260 | 3/10 | **no** (T2 < 0.70) |
| `ParamMatched_Linear_8p` | 8 | 0.9225 ± 0.0909 | 0.9450 ± 0.0665 | 0.0550 ± 0.0815 | 0.8675 ± 0.1080 | 0.5000 ± 0.0167 | 10/10 | yes |
| `Conv_MLP_130p` | 128 | 0.9175 ± 0.0808 | 0.9625 ± 0.0377 | 0.0625 ± 0.0637 | 0.8550 ± 0.1079 | 0.5125 ± 0.0289 | 10/10 | yes |
| `Conv_GRU_230p` | 230 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0/10 | **no** (T2 < 0.70) |

Per-seed `partial_conflict` / `UAN_ThreeFactor_STDP_A5`:

| Seed | T1 before | T2 | T1 after | Forgetting | Joint |
|---|---:|---:|---:|---:|---:|
| 101 | 0.8750 | 0.5500 | 0.6000 | 0.2750 | 0.5750 |
| 102 | 0.7250 | 0.5750 | 0.5250 | 0.2000 | 0.5500 |
| 103 | 0.8500 | 0.6250 | 0.5250 | 0.3250 | 0.5750 |
| 104 | 0.9750 | 0.5750 | 0.5500 | 0.4250 | 0.5625 |
| 105 | 0.7500 | 0.6750 | 0.5750 | 0.1750 | 0.6250 |
| 106 | 0.7250 | 0.6750 | 0.7000 | 0.0250 | 0.6875 |
| 107 | 0.7000 | 0.6750 | 0.6000 | 0.1000 | 0.6375 |
| 108 | 1.0000 | 0.6500 | 0.6250 | 0.3750 | 0.6375 |
| 109 | 0.8500 | 0.6000 | 0.5250 | 0.3250 | 0.5625 |
| 110 | 0.9000 | 0.6000 | 0.6250 | 0.2750 | 0.6125 |

Per-seed `partial_conflict` / `UAN_ThreeFactor_STDP_A5_Homeostatic`:

| Seed | T1 before | T2 | T1 after | Forgetting | Joint |
|---|---:|---:|---:|---:|---:|
| 101 | 0.7250 | 0.5500 | 0.5000 | 0.2250 | 0.5250 |
| 102 | 0.5500 | 0.5000 | 0.5000 | 0.0500 | 0.5000 |
| 103 | 0.8250 | 0.5000 | 0.5000 | 0.3250 | 0.5000 |
| 104 | 1.0000 | 0.5000 | 0.5500 | 0.4500 | 0.5250 |
| 105 | 0.7500 | 0.9000 | 0.5500 | 0.2000 | 0.7250 |
| 106 | 0.7250 | 0.7000 | 0.6250 | 0.1000 | 0.6625 |
| 107 | 0.6750 | 0.5250 | 0.5000 | 0.1750 | 0.5125 |
| 108 | 0.9500 | 0.6000 | 0.5250 | 0.4250 | 0.5625 |
| 109 | 0.9500 | 0.5250 | 0.5000 | 0.4500 | 0.5125 |
| 110 | 0.7750 | 0.5250 | 0.5000 | 0.2750 | 0.5125 |

Per-seed `full_reversal` / `UAN_ThreeFactor_STDP_A5`:

| Seed | T1 before | T2 | T1 after | Forgetting | Joint |
|---|---:|---:|---:|---:|---:|
| 101 | 0.8750 | 0.6250 | 0.1500 | 0.7250 | 0.3875 |
| 102 | 0.7250 | 0.6750 | 0.3750 | 0.3500 | 0.5250 |
| 103 | 0.8500 | 0.9000 | 0.1250 | 0.7250 | 0.5125 |
| 104 | 0.9750 | 0.7750 | 0.2750 | 0.7000 | 0.5250 |
| 105 | 0.7500 | 0.6500 | 0.3500 | 0.4000 | 0.5000 |
| 106 | 0.7250 | 0.8000 | 0.2500 | 0.4750 | 0.5250 |
| 107 | 0.7000 | 0.8500 | 0.1750 | 0.5250 | 0.5125 |
| 108 | 1.0000 | 0.8000 | 0.2250 | 0.7750 | 0.5125 |
| 109 | 0.8500 | 0.6750 | 0.3750 | 0.4750 | 0.5250 |
| 110 | 0.9000 | 0.8750 | 0.1500 | 0.7500 | 0.5125 |

Per-seed `full_reversal` / `UAN_ThreeFactor_STDP_A5_Homeostatic`:

| Seed | T1 before | T2 | T1 after | Forgetting | Joint |
|---|---:|---:|---:|---:|---:|
| 101 | 0.7250 | 0.8750 | 0.0250 | 0.7000 | 0.4500 |
| 102 | 0.5500 | 0.5000 | 0.5000 | 0.0500 | 0.5000 |
| 103 | 0.8250 | 0.9250 | 0.1500 | 0.6750 | 0.5375 |
| 104 | 1.0000 | 0.5000 | 0.4750 | 0.5250 | 0.4875 |
| 105 | 0.7500 | 0.5250 | 0.4250 | 0.3250 | 0.4750 |
| 106 | 0.7250 | 0.9250 | 0.1000 | 0.6250 | 0.5125 |
| 107 | 0.6750 | 0.6500 | 0.4000 | 0.2750 | 0.5250 |
| 108 | 0.9500 | 0.5000 | 0.5000 | 0.4500 | 0.5000 |
| 109 | 0.9500 | 0.5000 | 0.5000 | 0.4500 | 0.5000 |
| 110 | 0.7750 | 0.6000 | 0.4500 | 0.3250 | 0.5250 |


**Result:**
- `partial_conflict`: `UAN_ThreeFactor_STDP_A5` learns Task 1 (T1 before `0.8350`) but Task 2 reaches only `0.6200` (`0/10` seeds `>= 0.70`), and joint `0.6025` is below `ParamMatched_Linear_8p` `0.8900`. Regime failed. Its forgetting `0.2500` is **not interpretable** as stability because Task 2 acquisition failed.
- `full_reversal`: `A5` Task 2 `0.7625 >= 0.70` (`6/10` seeds `>= 0.70`) and joint `0.5038 > 0.5000`, so the regime flag passed — narrowly. But Task 1 after Task 2 falls to `0.2450`, forgetting `0.5900`: catastrophic forgetting of Task 1. The baselines also forget heavily here (`ParamMatched_Linear_8p` `0.8675`, `Conv_MLP_130p` `0.8550`).
- `UAN_ThreeFactor_STDP_A5_Homeostatic` did not repair either regime (partial T2 `0.5825`, full-reversal T2 `0.6500`).
- `UAN_Fixed` shows forgetting `0.0` with T2 `≈ 0.52`: rigidity, not retention.

Because `partial_conflict` failed, the capability fails. **Passed: false. Decision: Refine.** WP3 wall time: `2348.4 s`.

---

## 4. WP4 — `v0.8.0` Integrated Learning Architecture Design (Summary)

Artifact: `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md` (byte-identical copy: `docs/architecture/V0_8_0_INTEGRATED_LEARNING_DESIGN.md`; see naming note in the design). Design only; no `src/` changes.

- **Objective:** a unified general-purpose AI architecture that learns across task families, forms reusable representations, adapts, generalizes and retains knowledge, compared against conventional networks under controlled budgets. Biological mechanisms are engineering tools toward that goal.
- **`K2` compartmental units** as the default column unit (dendritic nonlinearity); on Cap 6 the compartmental variant was the most reliable UAN (`10/10` seeds mean OOD `>= 0.80`) but did not close the gap.
- **`OP4a/OP4b` coordination** as input-dependent routing/gating, enabled together by default (`v0.7.1`: `OP4b` main effect `+0.178`, interaction `+0.050`, `OP4a` alone `0.000`), and reused as context-gated routing for continual learning.
- **`A5` three-factor STDP** as the default local learning rule writing fast weights.
- **`STP-AdEx`** as fast gain control on input statistics.
- **Consolidation / memory:** fast/slow weights, importance-protected plasticity, context-gated sub-populations, and budgeted replay, targeting Cap 7 `partial_conflict` Task 2 acquisition and `full_reversal` forgetting.
- **Generalization:** timing-tolerant encoding, redundant distributed codes, rate normalization, train-only augmentation, readout robustness, targeting the Cap 6 gap and the weak `rate_scale_1_5x` shift.
- **Configurable organization:** layers, columns, routing, readouts and precision policy declared in configuration, with parameter accounting preserved.
- **Precision policy:** `float64` for online plasticity and bound checks and for sensitive AdEx reset state; mixed precision only after it is implemented and passes the WP1 gates.

---

## 5. Unresolved Problems Entering `v0.8.0`

1. **`float32` bound-hit discrepancy:** `179` differences, rate `0.0559375 > 0.02`, on both CPU and CUDA `float32`.
2. **`float32` AdEx reset behavior:** reset-window max `|ΔV|` `64.96 mV` (`step`) / `21.33 mV` (`step_fast`), spike-time shifts up to `0.364` / `0.384 ms`.
3. **Mixed precision not implemented or audited**, although the WP1 verdict marks it required.
4. **Cap 6 generalization gap** `0.0644` vs `0.0278`; weakest shift `rate_scale_1_5x` (`0.8033`).
5. **Cap 7 `partial_conflict`:** Task 2 acquisition `0.6200 < 0.70`; joint `0.6025` vs `0.8900`.
6. **Cap 7 `full_reversal`:** catastrophic forgetting `0.5900` (T1 after `0.2450`) despite the narrow regime pass.
7. **Homeostatic variant** did not fix Cap 7.
8. **Cap 3 seed reliability** on fresh streams is `8/10` (seeds `105`, `106` at OOD `0.75`); Probe 1B seed `203` fails `> 0.75`.
9. **`Conv_GRU_230p`** stayed at `0.5` on Cap 5, Cap 6 and most Cap 7 seeds under the campaign budget; baseline adequacy should be checked before comparative claims.
10. **`v0.7.1` long-window GPU energy figures** were measured under GPU contention and should be re-measured under verified idle conditions before citation.

---

## 6. Artifact and Preservation Verification

- Protocol SHA-256 `ce75431707d10d1a15f4fd356921630abead10b342a81d05167dc41568b33c9d` matches the value recorded in all three result JSONs.
- Ledger: 6 `v0.7.2` records appended (lines 41–46); lines 1–40 unchanged, SHA-256 `0edbbc23846073b39d000fe6865d9022d833b12dbe5d2adead7c5dd5f11d0d68`.
- Prior release manifests `v0.1.0`–`v0.7.1` and all prior artifacts unchanged.
- Release manifest: `manifests/RELEASE_v0.7.2_SHA256.json` generated with `python scripts/build_manifest.py v0.7.2`.
- Verification: full `pytest` suite and `python scripts/check_hygiene.py`; `tests/integration/test_v072_validation_artifacts.py` checks ledger immutability, the six new records, and the WP1–WP4 artifacts and this report.

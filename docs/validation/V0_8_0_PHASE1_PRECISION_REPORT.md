# v0.8.0 Phase 1 — Precision Policy & Mixed-Precision Audit Report

- **Milestone:** v0.8.0 Phase 1 — precision policy and mixed-precision gate
- **Baseline:** v0.7.2 (commit 497c641656788ec023e184bfe15e893d9c77c278), preserved
- **Frozen protocol:** docs/validation/V0_7_2_VALIDATION_PROTOCOL.md (SHA-256 ce75431707d10d1a15f4fd356921630abead10b342a81d05167dc41568b33c9d)
- **Design:** docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md (SHA-256 c9fda5b2e36303d43bebfac2ea4e97e609b7719c18fb9575996ea631292fb685)
- **Audit results:** docs/validation/V0_8_0_PHASE1_PRECISION_AUDIT.json (SHA-256 6e4c9b0cecad6f01886e51fb5d61372a6899534792f4a173e1948518e15d2c1b)
- **Raw Probe 1B outputs:** docs/validation/V0_8_0_PHASE1_PRECISION_RAW.json.gz (SHA-256 36dc5272687e9868f6caa99772ade81f50b2a150b977d07823502df356f665a8)
- **Audit script:** scripts/run_v080_phase1_precision_audit.py
- **Hardware:** NVIDIA GeForce RTX 5070, PyTorch 2.11.0+cu128, Python 3.14.4
- **Date:** 2026-12-28

Values below are rounded for display; the JSON files contain the recorded precision.

## 1. Precision policy

src/unified_neuron_synapse/precision.py defines an explicit PrecisionPolicy with four modes. UnifiedNeuronV1, DynamicSynapseV1, ThreeFactorSTDP and MicrocircuitNetworkV1 accept an optional precision_policy. Omitting it preserves the legacy SolverConfig.dtype behavior.

| Component | cpu_float64 | cuda_float64 | mixed_f32_f64 | float32_inference_only |
|---|---|---|---|---|
| neuron_membrane_state_and_adex_reset_substeps | float64 | float64 | float64 | float32 |
| adaptation_w_ais | float64 | float64 | float64 | float32 |
| stp_u_x | float64 | float64 | float64 | float32 |
| eligibility_p_r_e | float64 | float64 | float64 | float32 |
| plasticity_master_weights | float64 | float64 | float64 | float32 |
| a5_updates_and_weight_bound_checks | float64 | float64 | float64 | float32 |
| passive_synaptic_receptor_buffers | float64 | float64 | float32 | float32 |
| delivered_conductance_to_neuron | float64 | float64 | float64 | float32 |

In mixed mode, only the passive synaptic receptor buffers (s_decay, s_rise, sw_decay, sw_rise) use float32. The conductance they deliver is promoted to float64 before reaching the neuron. AdEx reset and substep dynamics, STP states, eligibility traces, master weights, A5 updates and weight-bound checks remain float64.

cpu_float64 is the default scientific reference, and cuda_float64 is the verified CUDA learning path. float32_inference_only is blocked for online learning: the resolver falls back to float64, and runtime plasticity updates raise PrecisionPolicyError. Pure float32 learning is possible only through the explicit diagnostic override allow_diagnostic_float32_learning=True. If mixed precision is unverified, the resolver automatically falls back to float64.

## 2. Frozen acceptance criteria

No threshold was changed. cuda_float64 is judged against the strict CUDA float64 column of section 1.3 of the frozen v0.7.2 protocol. The mixed candidate is judged against the reduced-precision float32 column, as specified by the audit script before the run. For transparency, the mixed results are also compared below with the strict float64 identity column. The bound-hit discrepancy rate is the sum of absolute differences in lower- and upper-bound hit counts, divided by 3,200 (5 seeds × 80 training trials × 8 synapses).

## 3. Probe 1A — K2 AdEx neuron and reset windows

B = 16, T = 200 steps, dt = 0.5 ms, 4 AdEx substeps, input seed 7201. The reset window is ±2 steps around each reference spike. This probe drives the neuron directly, so mixed-precision CPU execution is identical to CPU float64.

### step()

| Metric | cpu_float64 (reference) | cuda_float64 | cpu_mixed_f32_f64 | cuda_mixed_f32_f64 |
|---|---|---|---|---|
| Voltage MAE (mV) | 0 | 3.281e-11 | 0 | 3.281e-11 |
| Voltage max abs diff (mV) | 0 | 1.925e-07 | 0 | 1.925e-07 |
| Reset-window voltage MAE (mV) | 0 | 8.461e-11 | 0 | 8.461e-11 |
| Reset-window voltage max abs diff (mV) | 0 | 1.925e-07 | 0 | 1.925e-07 |
| Non-reset voltage max abs diff (mV) | 0 | 2.879e-09 | 0 | 2.879e-09 |
| Total spikes | 185 | 185 | 185 | 185 |
| Spike count abs diff | 0 | 0 | 0 | 0 |
| Spike step mismatches | 0 | 0 | 0 | 0 |
| Spike mismatch rate | 0 | 0 | 0 | 0 |
| Spike-time mean abs diff (ms) | 0 | 4.820e-12 | 0 | 4.820e-12 |
| Spike-time max abs diff (ms) | 0 | 4.265e-10 | 0 | 4.265e-10 |
| Firing-rate MAE (Hz) | 0 | 0 | 0 | 0 |
| Firing-rate max diff (Hz) | 0 | 0 | 0 | 0 |
| Adaptation w MAE (pA) | 0 | 0 | 0 | 0 |
| Adaptation w max abs diff (pA) | 0 | 0 | 0 | 0 |
| Applicable gates | Reference | 6/6 PASS | 5/5 PASS | 5/5 PASS |
| Strict float64 identity gates | Reference | 6/6 PASS | 6/6 PASS | 6/6 PASS |

### step_fast()

| Metric | cpu_float64 (reference) | cuda_float64 | cpu_mixed_f32_f64 | cuda_mixed_f32_f64 |
|---|---|---|---|---|
| Voltage MAE (mV) | 0 | 1.291e-14 | 0 | 1.291e-14 |
| Voltage max abs diff (mV) | 0 | 7.100e-12 | 0 | 7.100e-12 |
| Reset-window voltage MAE (mV) | 0 | 2.487e-14 | 0 | 2.487e-14 |
| Reset-window voltage max abs diff (mV) | 0 | 7.100e-12 | 0 | 7.100e-12 |
| Non-reset voltage max abs diff (mV) | 0 | 4.974e-13 | 0 | 4.974e-13 |
| Total spikes | 185 | 185 | 185 | 185 |
| Spike count abs diff | 0 | 0 | 0 | 0 |
| Spike step mismatches | 0 | 0 | 0 | 0 |
| Spike mismatch rate | 0 | 0 | 0 | 0 |
| Spike-time mean abs diff (ms) | 0 | 1.647e-15 | 0 | 1.647e-15 |
| Spike-time max abs diff (ms) | 0 | 1.279e-13 | 0 | 1.279e-13 |
| Firing-rate MAE (Hz) | 0 | 0 | 0 | 0 |
| Firing-rate max diff (Hz) | 0 | 0 | 0 | 0 |
| Adaptation w MAE (pA) | 0 | 0 | 0 | 0 |
| Adaptation w max abs diff (pA) | 0 | 0 | 0 | 0 |
| Applicable gates | Reference | 6/6 PASS | 5/5 PASS | 5/5 PASS |
| Strict float64 identity gates | Reference | 6/6 PASS | 6/6 PASS | 6/6 PASS |

Reference mean firing rate: 115.625 Hz. All four modes produced 185 spikes in both stepping methods. For comparison, the preserved v0.7.2 pure-float32 audit recorded reset-window voltage excursions of 64.96 mV (step) and 21.33 mV (step_fast).

## 4. Probe 1B — Cap 3 A5 microcircuit learning, seeds 201–205

Each seed uses 80 training trials, 80 ID test trials and 80 OOD test trials, with the same inputs and initial states across modes.

### Per-seed accuracy and bound hits

| Seed | cpu_float64 ID / OOD | cuda_float64 ID / OOD | cpu_mixed_f32_f64 ID / OOD | cuda_mixed_f32_f64 ID / OOD | Lower/upper bound hits |
|---|---|---|---|---|---|
| 201 | 0.9625 / 0.9125 | 0.9625 / 0.9125 | 0.9625 / 0.9125 | 0.9625 / 0.9125 | identical: 139/0 |
| 202 | 0.7625 / 0.8250 | 0.7625 / 0.8250 | 0.7625 / 0.8250 | 0.7625 / 0.8250 | identical: 132/0 |
| 203 | 0.7250 / 0.7500 | 0.7250 / 0.7500 | 0.7250 / 0.7500 | 0.7250 / 0.7500 | identical: 125/0 |
| 204 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | identical: 140/0 |
| 205 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | identical: 129/0 |
| Mean | 0.8900 / 0.8975 | 0.8900 / 0.8975 | 0.8900 / 0.8975 | 0.8900 / 0.8975 | 665/0 reference total |

Seed 203 has ID accuracy 0.7250 and OOD accuracy 0.7500 in every mode. The implementation records its task pass flag using strict > 0.75, so this seed is below the task threshold in every mode; the precision gate checks agreement with the reference, which is 5/5. This is a precision-equivalence audit, not a new Capability 3 acceptance run.

### Per-seed maximum final-weight difference

| Seed | cpu_float64 | cuda_float64 | cpu_mixed_f32_f64 | cuda_mixed_f32_f64 |
|---|---|---|---|---|
| 201 | 0 | 2.609e-15 | 6.665e-07 | 6.665e-07 |
| 202 | 0 | 6.439e-15 | 5.498e-07 | 5.498e-07 |
| 203 | 0 | 4.441e-16 | 7.282e-08 | 7.282e-08 |
| 204 | 0 | 3.553e-15 | 2.115e-07 | 2.115e-07 |
| 205 | 0 | 2.986e-14 | 6.126e-08 | 6.126e-08 |

### Frozen gate verdicts

| Gate | CUDA float64 limit | Mixed / float32 limit | cuda_float64 | cpu_mixed_f32_f64 | cuda_mixed_f32_f64 |
|---|---|---|---|---|---|
| v_mae: Somatic voltage MAE (mV) | <= 1.000e-06 | <= 0.05 | 8.979e-14 (PASS) | 4.145e-06 (PASS) | 4.145e-06 (PASS) |
| spike_mismatch_rate: Spike count mismatch rate | <= 0 | <= 0.005 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| spike_time_max: Spike-time max abs diff (ms) | <= 1.000e-06 | <= 0.1 | 9.436e-12 (PASS) | 1.497e-04 (PASS) | 1.497e-04 (PASS) |
| syn_time_max: Synaptic release/arrival max abs time diff (ms) | <= 1.000e-06 | <= 0.1 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| syn_count_mismatch: Synaptic release/arrival count mismatch rate | <= 0 | <= 0.005 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| stp_max: STP max abs diff (u, x) | <= 1.000e-06 | <= 0.001 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| elig_mae: Eligibility e MAE | <= 1.000e-06 | <= 0.01 | 3.444e-15 (PASS) | 1.086e-07 (PASS) | 1.086e-07 (PASS) |
| elig_max: Eligibility e max abs diff | <= 1.000e-06 | <= 0.05 | 8.034e-13 (PASS) | 1.466e-05 (PASS) | 1.466e-05 (PASS) |
| weight_mae: Final weight MAE | <= 1.000e-06 | <= 0.01 | 2.067e-15 (PASS) | 7.543e-08 (PASS) | 7.543e-08 (PASS) |
| bound_hit_diff: Weight-bound hit discrepancy rate | <= 0 | <= 0.02 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| rate_diff: Firing-rate MAE (Hz) | <= 1.000e-05 | <= 0.5 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| w_adapt_mae: Adaptation w MAE (pA) | <= 1.000e-05 | <= 0.5 | 1.764e-14 (PASS) | 8.064e-07 (PASS) | 8.064e-07 (PASS) |
| mean_acc_diff: Mean abs accuracy diff (ID/OOD) | <= 0 | <= 0.02 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| max_seed_acc_diff: Max per-seed abs accuracy diff | <= 0 | <= 0.05 | 0 (PASS) | 0 (PASS) | 0 (PASS) |
| pass_agreement: Per-seed pass/fail agreement | >= 1 | >= 1 | 1 (PASS) | 1 (PASS) | 1 (PASS) |
| **Total** |  |  | **15/15 PASS** | **15/15 PASS** | **15/15 PASS** |

### Additional recorded differences

| Metric | cpu_float64 | cuda_float64 | cpu_mixed_f32_f64 | cuda_mixed_f32_f64 |
|---|---|---|---|---|
| Somatic voltage max abs diff (mV) | 0 | 5.816e-11 | 0.00188319 | 0.00188319 |
| Output spike count abs diff (reference total 1052) | 0 | 0 | 0 | 0 |
| Synaptic release count mismatch rate | 0 | 0 | 0 | 0 |
| Synaptic release max time diff (ms) | 0 | 0 | 0 | 0 |
| Synaptic arrival count mismatch rate | 0 | 0 | 0 | 0 |
| Synaptic arrival max time diff (ms) | 0 | 0 | 0 | 0 |
| STP u max abs diff | 0 | 0 | 0 | 0 |
| STP x max abs diff | 0 | 0 | 0 | 0 |
| Eligibility p max abs diff | 0 | 6.661e-16 | 8.882e-16 | 8.882e-16 |
| Eligibility r max abs diff | 0 | 3.127e-13 | 7.597e-06 | 7.597e-06 |
| Weight-update MAE | 0 | 5.319e-17 | 1.745e-09 | 1.745e-09 |
| Weight-update max abs diff | 0 | 3.209e-14 | 5.865e-07 | 5.865e-07 |
| Final weight max abs diff | 0 | 2.986e-14 | 6.665e-07 | 6.665e-07 |
| Bound-hit difference count | 0 | 0 | 0 | 0 |
| Reference bound hits | reference | 665 | 665 | 665 |
| Mean abs ID accuracy diff | 0 | 0 | 0 | 0 |
| Mean abs OOD accuracy diff | 0 | 0 | 0 | 0 |

All three comparison modes had 0 bound-hit discrepancies. In the preserved v0.7.2 audit, pure float32 had 179 discrepancies (rate 0.0559375), exceeding the 0.02 limit.

### Observed dtypes

| State | cpu_float64 | cuda_float64 | cpu_mixed_f32_f64 | cuda_mixed_f32_f64 |
|---|---|---|---|---|
| neuron_state_dtype | float64 | float64 | float64 | float64 |
| stp_dtype | float64 | float64 | float64 | float64 |
| master_weight_dtype | float64 | float64 | float64 | float64 |
| eligibility_dtype | float64 | float64 | float64 | float64 |
| receptor_buffer_dtype | float64 | float64 | float32 | float32 |

## 5. Runtime

| Mode | 201 | 202 | 203 | 204 | 205 |
|---|---|---|---|---|---|
| cpu_float64 | 68.3 | 68.2 | 67.9 | 68.5 | 75.0 |
| cuda_float64 | 1029.3 | 660.2 | 698.1 | 691.0 | 734.8 |
| cpu_mixed_f32_f64 | 79.1 | 78.4 | 79.5 | 71.3 | 69.1 |
| cuda_mixed_f32_f64 | 704.4 | 730.0 | 677.3 | 644.4 | 832.9 |

Times are seconds per Probe 1B run. Total audit wall time was 7640.9 s. CPU tasks ran with 4 workers and CUDA tasks with 1 worker. Other applications, including Ollama, shared the GPU, and the machine had high memory use during the CUDA runs. These timings are not a controlled throughput benchmark and do not establish a mixed-precision speedup.

## 6. Verdicts and Phase 1 → Phase 2 decision

| Mode | Probe 1A | Probe 1B | Overall | Decision |
|---|---|---|---|---|
| cpu_float64 | Reference | Reference | Reference | Default |
| cuda_float64 | PASS | 15/15 PASS | PASS | Retain |
| cpu_mixed_f32_f64 | PASS | 15/15 PASS | PASS | Retain |
| cuda_mixed_f32_f64 | PASS | 15/15 PASS | PASS | Retain |

- cpu_mixed_f32_f64 against the informational strict float64 identity column: does not meet v_mae, spike_time_max, elig_max. This column is not the acceptance criterion for reduced-precision modes.
- cuda_mixed_f32_f64 against the informational strict float64 identity column: does not meet v_mae, spike_time_max, elig_max. This column is not the acceptance criterion for reduced-precision modes.

**Phase 1 gate: PASS.** mixed_f32_f64 passed every applicable frozen gate on both CPU and CUDA. MIXED_PRECISION_VERIFIED is now True, so mixed precision is available when explicitly requested. This verification applies only to the tested allocation and probes; it does not approve moving additional state to float32.

The audit JSON preserves the policy state at the time of execution: module_mixed_precision_verified_flag was False and the resolver still fell back to float64. The module flag was updated afterward based on that recorded result.

Phase 2 (integrated core) may begin using the verified float64 path, as approved: cpu_float64 remains the default scientific reference and cuda_float64 remains the verified CUDA learning path. float32_inference_only remains blocked for online learning. This milestone does not establish continual-learning or general-purpose capability.

## 7. Tests and reproducibility

tests/test_precision_policy.py covers all four modes, defaults and serialization, the float32 online-learning guard, fallback for unverified mixed precision, dtype allocation, short deterministic equivalence, and consistency with the audit artifact and historical ledger.

Reproduce with python scripts/run_v080_phase1_precision_audit.py --workers 1. The script reuses completed Probe 1B runs from a temporary cache when that cache exists.

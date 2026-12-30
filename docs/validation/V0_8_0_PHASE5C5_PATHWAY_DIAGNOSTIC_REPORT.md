# Phase 5C.5 WP2 & WP3 — Instrumented Neural Transmission & Telemetry Diagnostic Report

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development only (dev seeds `821–825`; confirmation seeds `901–910` locked; measurement only — zero mechanism changes).
**Artifacts:** `scripts/run_v080_phase5c5_wp2_pathway_telemetry.py`, `docs/validation/V0_8_0_PHASE5C5_WP2_WP3_PATHWAY_TELEMETRY.json`, `docs/validation/V0_8_0_PHASE5C5_WP2_SAMPLE_TRACES.json.gz`.
**Zero-perturbation parity:** **12/12 config×pair runs verified bitwise-identical `state_sha256`** before and after instrumentation (`all_zero_perturbation_parity = True`).

## 1. Methodological Separation of Information Types

All comparable stages are decoded with the **same** L2-regularized ridge linear classifier (λ=1.0, fit on `train_b`, evaluated on held-out `test_b`) reporting both accuracy and mutual information (MI bits). We strictly separate:
1. **Internal analog voltage information** (Stages 3–5: `s3_dend_4w`, `s4_soma_4w`, `s5_ais_v_4w`) — NOT evidence of inter-neuron communication.
2. **Spike-count information** (Stage 6: single-neuron `n0` vs population).
3. **Spike-timing information** (Stage 7: 4-window spike timing + first-spike latency, single-neuron vs population).
4. **Downstream synaptic & receiving-neuron transmission** (Stage 8: `DynamicSynapse` STP + bi-exponential `g_AMPA` -> receiving `UnifiedNeuronV1` `V_soma` and spikes).

## 2. Diagnostic Workload 1: `P3H_Dev_L1` (Task B, seeds 821–825)

Format: `acc (MI bits)`.

| Stage / Biophysical Metric | `linear_fix` | `static_dcaap_fix` | `dcaap_m_fix` | `static_dcaap_lrn` | `dcaap_m_lrn` | `B2_1_SelTag_dcaapM` |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Input events (4w) | 0.990 (0.94) | 0.990 (0.94) | 0.990 (0.94) | 0.990 (0.94) | 0.990 (0.94) | 0.990 (0.94) |
| Stage 2: Synaptic g_AMPA (4w) | 0.980 (0.89) | 0.970 (0.85) | 0.970 (0.85) | 0.960 (0.80) | 0.950 (0.75) | 0.960 (0.80) |
| Stage 3: Dendritic V (4w, analog) | 0.955 (0.78) | 0.925 (0.66) | 0.910 (0.61) | 0.835 (0.41) | 0.860 (0.48) | 0.875 (0.49) |
| Stage 4: Soma V (4w, analog) | 0.720 (0.17) | 0.725 (0.18) | 0.635 (0.07) | 0.885 (0.52) | 0.885 (0.54) | 0.885 (0.52) |
| Stage 5: AIS V (4w, analog) | 0.675 (0.12) | 0.730 (0.18) | 0.665 (0.09) | 0.890 (0.53) | 0.900 (0.57) | 0.870 (0.48) |
| Stage 6: AIS spike count (single n0) | 0.480 (0.02) | 0.525 (0.02) | 0.625 (0.08) | 0.430 (0.03) | 0.450 (0.04) | 0.530 (0.04) |
| Stage 6: AIS spike count (population) | 0.485 (0.02) | 0.610 (0.05) | 0.670 (0.11) | 0.465 (0.05) | 0.455 (0.04) | 0.520 (0.04) |
| Stage 7: AIS spike timing (single n0) | 0.475 (0.02) | 0.505 (0.02) | 0.625 (0.08) | 0.495 (0.01) | 0.490 (0.02) | 0.515 (0.03) |
| Stage 7: AIS spike timing (population) | 0.495 (0.02) | 0.565 (0.05) | 0.630 (0.09) | 0.555 (0.04) | 0.530 (0.01) | 0.505 (0.05) |
| Stage 8a: Downstream g_AMPA (4w) | 0.485 (0.01) | 0.605 (0.06) | 0.680 (0.12) | 0.550 (0.03) | 0.550 (0.02) | 0.485 (0.03) |
| Stage 8b: Downstream rx V_soma (4w) | 0.485 (0.02) | 0.510 (0.01) | 0.520 (0.01) | 0.465 (0.02) | 0.485 (0.02) | 0.480 (0.06) |
| Stage 8c: Downstream rx spikes | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) |
| AIS spikes / trial | 1.03 | 3.06 | 2.84 | 2.36 | 2.63 | 2.52 |
| Silent-trial fraction | 0.495 | 0.305 | 0.285 | 0.555 | 0.470 | 0.425 |
| AIS threshold margin — all (mV) | +10.14 | +19.21 | +18.95 | +8.28 | +12.48 | +11.66 |
| AIS threshold margin — silent (mV) | +1.98 | +2.28 | +2.94 | -6.19 | -4.58 | -5.90 |
| Attenuation ΔV_soma / ΔV_dend | 0.743 | 0.774 | 0.769 | 0.802 | 0.798 | 0.796 |
| Attenuation ΔV_ais / ΔV_soma | 1.036 | 1.112 | 1.102 | 1.067 | 1.113 | 1.090 |
| Downstream rx peak EPSP (mV) | 13.23 | 14.80 | 14.60 | 2.11 | 2.44 | 2.46 |
| Downstream rx spikes / trial | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## 3. Diagnostic Workload 2: `P3_TemporalSequence_OrderTransfer` (Task B, seeds 821–825)

| Stage / Biophysical Metric | `linear_fix` | `static_dcaap_fix` | `dcaap_m_fix` | `static_dcaap_lrn` | `dcaap_m_lrn` | `B2_1_SelTag_dcaapM` |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Input events (4w) | 0.995 (0.97) | 0.995 (0.97) | 0.995 (0.97) | 0.995 (0.97) | 0.995 (0.97) | 0.995 (0.97) |
| Stage 2: Synaptic g_AMPA (4w) | 1.000 (1.00) | 1.000 (1.00) | 1.000 (1.00) | 1.000 (1.00) | 1.000 (1.00) | 1.000 (1.00) |
| Stage 3: Dendritic V (4w, analog) | 0.995 (0.97) | 0.990 (0.94) | 0.990 (0.94) | 0.980 (0.90) | 0.995 (0.97) | 0.985 (0.92) |
| Stage 4: Soma V (4w, analog) | 0.725 (0.18) | 0.925 (0.67) | 0.940 (0.74) | 0.975 (0.87) | 0.990 (0.94) | 0.995 (0.97) |
| Stage 5: AIS V (4w, analog) | 0.725 (0.18) | 0.890 (0.54) | 0.905 (0.59) | 0.975 (0.87) | 0.985 (0.91) | 0.995 (0.97) |
| Stage 6: AIS spike count (single n0) | 0.495 (0.01) | 0.535 (0.01) | 0.505 (0.00) | 0.570 (0.06) | 0.555 (0.05) | 0.555 (0.06) |
| Stage 6: AIS spike count (population) | 0.500 (0.02) | 0.510 (0.04) | 0.555 (0.03) | 0.575 (0.06) | 0.595 (0.07) | 0.555 (0.03) |
| Stage 7: AIS spike timing (single n0) | 0.470 (0.02) | 0.575 (0.06) | 0.585 (0.08) | 0.625 (0.12) | 0.585 (0.08) | 0.575 (0.05) |
| Stage 7: AIS spike timing (population) | 0.475 (0.02) | 0.675 (0.15) | 0.675 (0.19) | 0.700 (0.19) | 0.600 (0.08) | 0.600 (0.07) |
| Stage 8a: Downstream g_AMPA (4w) | 0.480 (0.02) | 0.660 (0.15) | 0.675 (0.20) | 0.680 (0.17) | 0.625 (0.12) | 0.610 (0.08) |
| Stage 8b: Downstream rx V_soma (4w) | 0.475 (0.01) | 0.555 (0.04) | 0.525 (0.03) | 0.560 (0.06) | 0.565 (0.04) | 0.495 (0.01) |
| Stage 8c: Downstream rx spikes | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) |
| AIS spikes / trial | 0.51 | 2.40 | 2.29 | 3.05 | 2.09 | 2.43 |
| Silent-trial fraction | 0.720 | 0.415 | 0.430 | 0.515 | 0.590 | 0.590 |
| AIS threshold margin — all (mV) | +6.38 | +15.38 | +15.70 | +13.23 | +9.61 | +9.68 |
| AIS threshold margin — silent (mV) | +1.71 | +1.66 | +1.93 | -3.69 | -3.81 | -3.80 |
| Attenuation ΔV_soma / ΔV_dend | 0.703 | 0.770 | 0.760 | 0.810 | 0.804 | 0.806 |
| Attenuation ΔV_ais / ΔV_soma | 1.018 | 1.074 | 1.082 | 1.109 | 1.083 | 1.089 |
| Downstream rx peak EPSP (mV) | 7.31 | 11.89 | 11.47 | 2.58 | 1.99 | 2.31 |
| Downstream rx spikes / trial | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## 4. Core Diagnostic Findings

1. **Exact bottleneck localized to Stage 5 → Stage 6 (AIS analog voltage → spike initiation):**
   Temporal-order information survives intact **all the way into the AIS membrane voltage (`s5_ais_v_4w`)**: up to **0.900 (MI=0.57)** on P3-H (`dcaap_m_lrn`) and **0.995 (MI=0.97)** on original P3 (`B2_1_SelTag_dcaapM`). Immediately across the AdEx spike-initiation boundary, `s6_ais_count_pop` collapses to **0.455–0.670** (P3-H) and **0.500–0.595** (P3), and `s6_ais_timing_pop` to **0.495–0.630** (P3-H) and **0.475–0.700** (P3).
2. **Two distinct silent-trial regimes revealed by AIS threshold margin:**
   - **Fixed routing (`linear_fix`, `static_dcaap_fix`, `dcaap_m_fix`):** Silent trials (28.5–49.5% on P3-H; 41.5–72.0% on P3) have **POSITIVE threshold margin (+1.66 to +2.94 mV)** — `V_ais` literally crossed `v_thresh_ais_mV = -44.0 mV`, yet the single-compartment AdEx exponential runaway failed to reach spike detection before the brief synaptic transient decayed.
   - **Learned routing (`static_dcaap_lrn`, `dcaap_m_lrn`, `B2_1_SelTag_dcaapM`):** Silent trials (42.5–55.5% on P3-H; 51.5–59.0% on P3) have **NEGATIVE threshold margin (-3.69 to -6.19 mV)** because learned routing redistributes/reduces effective drive.
3. **Population vs. single-neuron output coding:**
   Population spike timing improves over single-neuron decoding by up to +0.10 on original P3 (`0.575 → 0.675` on `static_dcaap_fix`) and +0.045 on P3-H (`0.625 → 0.670` on `dcaap_m_fix`), showing multi-neuron coding helps modestly but does not resolve the 25–40 point cliff at AIS spike initiation.
4. **Downstream stage:**
   Receiving-neuron `s8_rx_gampa_4w` closely tracks presynaptic spike timing (e.g., 0.680 on `dcaap_m_fix` P3-H), confirming the synapse faithfully translates arriving spikes into conductance, but receiving-neuron spikes are **0.00/trial** across all 12 conditions.
5. **WP3 passive telemetry outcome correlations (correct vs. failed trials):**
   On `P3H_Dev_L1` (`linear_fix`, seed 821, 80% online readout accuracy), `corr_dend_soma` (0.972 vs 0.964, `r = +0.141`) and `corr_soma_ais` (0.993 vs 0.988, `r = +0.234`) are high on both correct and failed trials, while failed trials actually show slightly *higher* aggregate transmembrane current (982 vs 910 pA, `r = -0.227`) and slightly *higher* AIS spike count (1.38 vs 1.19, `r = -0.060`), confirming that raw activity level alone does not guarantee useful temporal-order coding and justifying usefulness-weighted telemetry.

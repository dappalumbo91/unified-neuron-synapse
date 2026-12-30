# Phase 5C.6 — AIS (WP1), Synapse (WP2), & Receiving-Neuron (WP3) Calibration Report

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development only (Track A — Biological Correspondence). Default path unchanged; no candidate merged; not tuned to P3-H.

## 1. WP1 — Isolated AIS Initiation Validation

| Model | Params / States | Rheobase (200 ms) | Brief-Pulse Prob | AIS Thresh (10 mV/ms) & Ramp Δ | Max dV/dt AIS / Soma (mV/ms) | Peak AIS / Soma (mV) | AIS Half-Width | 50 Hz Rep-Pulse Rel. |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `adex_control` | 8 / 3 | 275.0 pA | 0.150 | -33.53 mV (Δramp -0.58 mV) | 78.32 / 14.77 | -27.708 / -35.03 | None ms | 0.00 |
| `minimal_na_ais` | 12 / 6 | 200.0 pA | 0.450 | -39.771 mV (Δramp -3.16 mV) | 70.5 / 15.86 | -3.51 / -31.366 | 9.25 ms | 0.00 |
| `two_region_ais` | 20 / 11 | 150.0 pA | 0.500 | -46.537 mV (Δramp -2.05 mV) | 165.28 / 25.39 | 4.51 / -33.899 | 5.6 ms | 0.80 |

- **Numerical stability (25× dt convergence, 350 pA 100 ms):** Exact spike-count match across `dt = 0.25, 0.05, 0.01 ms` for all three models (`adex_control`: 4/4/4; `minimal_na_ais`: 1/1/1; `two_region_ais`: 2/2/2).
- **Threshold dynamics:** `adex_control` has almost static threshold across a 6.25× ramp slope (Δ = -0.58 mV), whereas both conductance models exhibit genuine preceding-dV/dt threshold shifts (`minimal_na_ais` Δ = **-3.16 mV**, `two_region_ais` Δ = **-2.05 mV**) driven by Na⁺ inactivation `h(V)`.
- **DANDI:002018 sample somatic reference (`sub-592433014`, nearest metadata match L5 IT — NOT a cohort statistic or L2/3 ground truth):** Somatic threshold `-41.406 mV`, peak `+30.656 mV`, max dV/dt `292.97 mV/ms`, onset rapidness `43.75 ms⁻¹`, half-width `0.76 ms`, 1 s rheobase `30.0 pA`. **Honest gap:** Because all three reduced models have a *passive* soma (no somatic Na⁺ channels), somatic max dV/dt (14.8–25.4 mV/ms) and somatic peak (-35.0 to -31.4 mV) remain well below biological somatic APs, and AIS half-widths (5.6–9.25 ms) remain broader than 0.76 ms.

## 2. WP2 — Isolated Synaptic Transmission Validation

- **Postsynaptic Input Resistance (`R_in`):** `K=2` soma **129.9 MΩ** (dend0 238.4 MΩ); `K=4` soma **106.3 MΩ** (dend0 221.0 MΩ) — already inside the human L2/3 ~50–150 MΩ range. Thus the Phase 5 default unitary EPSP (2.724 mV on K=2, 2.251 mV on K=4) stems from high `u_base × g_bar = 2.0 nS`, not inflated `R_in`.
- **Why NMDA was inactive in Phase 5C.5:** (1) `g_nmda_nS` is **not wired** in `Phase5TransferNetwork` / `BatchedPhase5TransferNetwork` (identically 0), and (2) at resting `E_L = -71 mV` (`1.0 mM Mg²⁺`), `B(-71 mV) = 0.0419` (95.8% blocked), rising to `0.1055` at -55 mV and `0.2302` at -40 mV. Wiring NMDA with `g_bar_nmda/g_bar_ampa = 2.0` yields 17.3% amplitude and 29.9% decay contribution (approaching Hunt 2022 AP5: ~23% amp / ~17% decay, n=7).

| Synapse Profile (K=4 dendrite, 1 contact) | Unitary EPSP | Onset (10%) | Decay (1/e) | NMDA Contrib (Amp / Dec) | PPR (10, 20, 50, 100 ms) | 10-spk 80 Hz Sum |
|---|---:|---:|---:|---:|---|---:|
| `phase5_default_ampa_only` | 2.251 mV | 1.5 ms | 26.5 ms | 0.0% / 0.0% | 0.54, 0.61, 0.70, 0.79 | 1.35× |
| `human_l23_hunt_slowap_like` | 1.805 mV | 2.0 ms | 38.5 ms | 17.28% / 29.87% | 0.77, 0.79, 0.83, 0.89 | 1.85× |
| `human_l23_planert_fastap_like` | 1.006 mV | 2.0 ms | 34.0 ms | 11.07% / 25.0% | 1.07, 1.12, 1.17, 1.17 | 3.04× |

- **Release reliability & latency variability:** Deterministic Tsodyks–Markram emits continuous `u·x` (0% failure rate, 0 ms latency jitter); trial-level stochasticity requires a quantal release model if needed.

## 3. WP3 — Receiving-Neuron Integration & Failure Attribution

Minimum convergent presynaptic inputs `N` required for downstream spiking (5-spike 50 Hz burst across K=4 dendrites):

| Synapse Profile | `adex_control` | `minimal_na_ais` | `two_region_ais` |
|---|---:|---:|---:|
| `phase5_default_ampa_only` | None | 12 | 8 |
| `human_l23_hunt_slowap_like` | 8 | 8 | 8 |
| `human_l23_planert_fastap_like` | 12 | 8 | 8 |

**Matched-total-input synchrony (12 single spikes):**
- Under `phase5_default_ampa_only`, `adex_control` fires **0 spikes** even at 0 ms synchrony (22.4 mV EPSP), while `minimal_na_ais` (1 spike on 0–10 ms sync, 0 on 40 ms async) and `two_region_ais` (3 spikes on 0–10 ms sync, 0 on 40 ms async) both show clean temporal coincidence detection.
- Under `human_l23_hunt_slowap_like` (prolonged 38.5 ms NMDA decay), `minimal_na_ais` preserves coincidence selectivity (1 spike on 0–10 ms, 0 on 40 ms), whereas `two_region_ais` fires 4 spikes even on 40 ms async (showing a real tradeoff between excitability and temporal selectivity).
- **Attribution:** Phase 5C.5 downstream silence was a **joint interaction** of (1) over-depressing AMPA-only synapses (fixing the synapse alone lowers `adex_control` `N_min` from `None` to `8`), (2) AdEx sluggishness on brief synchronous volleys, and (3) low circuit fan-in (`num_out = 2` vs `N >= 8` required for human-amplitude synapses).

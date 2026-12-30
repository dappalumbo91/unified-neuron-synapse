# Phase 5C.6 — Human Biological Evidence-to-Parameter Map

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development only; isolated experimental validation (`src/unified_neuron_synapse/experimental/`). Default engine untouched; confirmation seeds `901–910` locked.

Every parameter used across WP1–WP4 is explicitly labeled as **direct_human**, **animal (<species>)**, or **engineering_assumption**.
Citation accuracy note: the human cortical AIS NaV1.2/NaV1.6 spatial localization study is **Tian et al. 2014** (Shu lab, PMID 25294986); **Hu et al. 2009** is rodent.

## 1. AIS & Axonal Parameter Map

| Parameter / Mechanism | Value in Experimental Harness | Provenance Label | Primary Citation / Basis |
|---|---|---|---|
| `proximal_ais_location_um` | 9-14 um from soma (effective proximal compartment) | **direct_human** | Tian et al. 2014 (PMID 25294986), human cortical pyramidal AIS NaV1.2 peak |
| `distal_ais_location_um` | 25-29 um from soma (effective distal compartment) | **direct_human** | Tian et al. 2014 (PMID 25294986), human cortical pyramidal AIS NaV1.6 peak |
| `kv1_distal_ais_presence` | Distal AIS Kv1-like fast activating/slow inactivating K+ current | **direct_human** | Mittermaier et al. 2024, human axonal Kv1 channels regulating AP repolarization/width |
| `soma_to_axon_latency_ms` | 0.33 ms (velocity 0.85 m/s) | **direct_human** | Olah et al. 2025, human L2/3 pyramidal axonal propagation |
| `dendritic_load_morphology` | 4-branch reduced dendrite load (17.5 pF/branch, g_ax=6.0 nS) | **engineering_assumption** | Reduced compartmental approximation; human total dendritic length ~14,533 um (Mohan et al. 2015, direct_human) |
| `e_na_mV` | +55.0 mV | **animal (mammalian cortical standard)** | Standard mammalian cortical pyramidal Na+ reversal potential |
| `e_k_mV` | -85.0 mV | **animal (mammalian cortical standard)** | Standard mammalian cortical pyramidal K+ reversal potential |
| `nav12_vs_nav16_v_half_shift_mV` | NaV1.6 V_1/2 = -43 mV vs NaV1.2 V_1/2 = -31 mV (12 mV hyperpolarized shift) | **animal (rodent cortical)** | Hu et al. 2009 (rodent L5 pyramidal AIS NaV1.6 vs NaV1.2 activation shift); spatial segregation confirmed in human by Tian et al. 2014 |
| `minimal_na_g_bar_nS` | g_Na = 900 nS, g_K = 280 nS (C_ais = 18 pF) | **engineering_assumption** | Biophysically scaled to C_ais = 18 pF (50 nS/pF Na+, ~15.5 nS/pF K+) without tuning to P3-H |
| `two_region_g_bar_nS` | Proximal: C_p=9 pF, g_Na12=450 nS, g_Kp=140 nS; Distal: C_d=9 pF, g_Na16=650 nS, g_Kv1=220 nS; g_ax_sp=40 nS, g_ax_pd=50 nS | **engineering_assumption** | Splits C_ais=18 pF into proximal/distal halves with distal NaV1.6 enrichment (Tian et al. 2014) and distal Kv1 (Mittermaier et al. 2024) |
| `spike_detect_dvdt_threshold` | dV/dt >= 10 mV/ms (waveform threshold definition); upward crossing V >= -10 mV (discrete event emission) | **direct_human** | Matches DANDI:002018 sample waveform audit definition (dV/dt >= 10 mV/ms) |

## 2. Synaptic Transmission Parameter Map

| Parameter / Profile | Value | Provenance Label | Primary Citation / Basis |
|---|---|---|---|
| `human_l23_hunt_slowap_like` unitary target | EPSP ~1.12–1.81 mV, onset 1.5–2.0 ms, decay ~31–38.5 ms, NMDA ~17–23%, PPR 0.77–0.97 | **direct_human** (targets); **engineering_assumption** (conductance scaling to K=4 R_in) | **Hunt et al. 2022** (PMID 35802476: median 1.12 mV, 1.5 ms onset, ~31 ms decay, AP5 -23% amp / -17% decay, n=7); **Planert et al. 2025/2026** (SlowAP depressing PPR 0.87+) |
| `human_l23_planert_fastap_like` unitary target | EPSP ~1.01 mV, decay 34.0 ms, PPR 1.07–1.17 | **direct_human** (targets); **engineering_assumption** (conductance scaling to K=4 R_in) | **Planert et al. 2025/2026** (human L2/3 per-type EPSP 0.31–1.14 mV, facilitating PPR up to 1.33 — argues against a single universal target) |
| Synaptic transmission delay | 1.1 ms (human profiles) vs 1.0 ms (Phase 5 default) | **direct_human** | **Oláh et al. 2025** (human L2/3 synaptic latency 1.1 ms) |
| NMDA Mg²⁺ block `B(V)` | `1 / (1 + ([Mg²⁺]/3.57) exp(-0.062 V))`, `[Mg²⁺] = 1.0 mM` | **animal (rodent/mammalian standard)** | Jahr & Stevens 1990 standard biophysical formulation |
| Deterministic Tsodyks–Markram STP | Continuous release `rel = u · x` (0% failure, 0 ms latency jitter) | **engineering_assumption** | Deterministic expectation; human L2/3 sampled failure rate 0% (Hunt 2022), but trial-level stochasticity requires binomial quantal extension |

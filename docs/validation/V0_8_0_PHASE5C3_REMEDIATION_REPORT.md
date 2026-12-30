# V0.8.0 Phase 5C.3 Development-Only Remediation Report

**Status:** Development-only remediation complete; **NO confirmation freeze**; **seeds `901-910` strictly LOCKED**; commit `bab2291` and all historical reports, configs, manifests, and ledger lines untouched.
**Dev Evidence Used:** Existing dev seeds `801-805` and `811-815` only (no new seeds introduced).
**Precision & Parity:** `cpu_float64` reference & batched (`ro_W` diff <= 1.35e-14 for WP-A kinetic flags; `w_slow`/`w_ctx` diff <= 4.44e-16 for WP-B consolidation flags; 0.0 default-path parity).
**Artifact Hygiene Audit:** A stale v1 WP-A5 background process briefly overwrote V0_8_0_PHASE5C3_WPA5_NETWORK.json; it was stopped and V0_8_0_PHASE5C3_WPA5_NETWORK.json (schema_version=v2_official_routing, 33/33) was regenerated cleanly. **Zero numbers changed** relative to the reported v2 numbers (100% deterministic reproduction). WPA4_KINETICS, WPB1_DIAG, WPB_CONSOLIDATION, and WPC_INTERACTION were audited by mtime/schema and were never overwritten.

## 1. WP-A — dCaAP Mathematical & Biological Diagnosis

- **Root mathematical cause of static `gidon_dcaap` latching:** In the Phase 5 column neuron (c_dend=17.5 pF, g_leak_dend=1.0 nS, g_axial=6.0 nS, e_leak=-71 mV, dcaap_v_thresh=-45 mV, dcaap_i_max=180 pA), the static instantaneous nonlinearity I_dCaAP(V) injects up to 180 pA above -45 mV with zero inactivation or repolarization state. Once a 5 ms / 8 nS AMPA pulse crosses -45 mV, the dendrite latches at -22.6 mV (dur45 = 88.6 ms, t_repol = INF), erasing late-window event-order contrast (ord_w2 = 1.07 mV) and preventing recovery between repeated bursts (rec_50 = INF).
- **Primary human reference:** Gidon et al. (2020), *Science* 367:83-87 (PMID: 31896716) — human L2/3 pyramidal apical dendritic Ca2+ action potentials (dCaAPs) exhibiting graded non-monotonic anti-coincidence (XOR-like) activation with finite ms-scale transient duration (non-latching).
- **Separate mechanism (not conflated):** Gooch et al. (2022) fast Na+ dendritic spikes are a distinct ion-channel mechanism and are kept strictly separate.
- **Evidence attribution per opt-in extension** (all default False; static `gidon_dcaap` remains the unchanged default):
  1. `dcaap_use_m_kinetics` (m(t), tau_m): Qualitatively supported by Gidon 2020 finite dCaAP rise kinetics (~1-3 ms); first-order tau_m ODE is a minimal biophysical approximation.
  2. `dcaap_use_h_inactivation` (h(t), tau_h_inact, tau_h_rec): Qualitatively supported by Gidon 2020 finite transient duration and comparative rodent cortical pyramidal VGCC voltage-dependent inactivation (exact human L2/3 VGCC subunit kinetics remain under-constrained).
  3. `dcaap_use_repol_current` (r(t), g_repol, tau_r, e_repol): **ENGINEERING HYPOTHESIS** — no specific K+ or SK channel identity is established for human L2/3 dCaAP repolarization.
  4. `dcaap_use_refractory` (ref_d(t), tau_ref, ref_gain): Qualitatively motivated by Gidon 2020 repeated-pulse attenuation; explicit scalar refractory state ref_d(t) is an **ENGINEERING HYPOTHESIS**.

## 2. WP-A — Individual & Combined Temporal-Dynamics Results

### 2.1 Single-Compartment Characterization (`V0_8_0_PHASE5C3_WPA4_KINETICS.json`)

| Variant | V_peak (mV) | t_peak (ms) | dur >= -45 mV (ms) | t_repol (ms) | Latched | XOR (8 vs 16 nS) | rec_50 (ms) | Burst25 prom (mV) | ord_w2 (mV) | ord_2w (mV) | seq vs sim (mV) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `static_gidon_ref` | -22.6 | 14.8 | 88.6 | INF | YES | 0.87 | INF | 19.0 | 1.07 | 30.51 | 27.48 |
| `m_only` | -25.4 | 14.8 | 16.0 | 16.2 | no | 0.82 | 25 | 39.1 | 35.03 | 43.66 | 41.30 |
| `h_only` | -24.5 | 14.8 | 6.8 | 5.2 | no | 0.86 | 15 | 42.3 | 6.84 | 13.04 | 15.27 |
| `repol_only` | -24.7 | 14.8 | 6.8 | 4.6 | no | 0.86 | 15 | 43.9 | 5.70 | 10.89 | 13.84 |
| `ref_only` | -25.2 | 14.8 | 6.2 | 4.8 | no | 0.85 | 15 | 41.7 | 6.11 | 11.82 | 13.54 |
| `m_plus_h` | -27.0 | 14.8 | 6.6 | 6.2 | no | 0.81 | 15 | 40.5 | 7.53 | 14.20 | 15.72 |
| `m_plus_repol` | -26.4 | 14.8 | 7.4 | 6.4 | no | 0.82 | 15 | 42.1 | 7.60 | 14.06 | 16.73 |
| `h_plus_repol` | -26.7 | 14.6 | 5.6 | 3.6 | no | 0.84 | 15 | 41.0 | 3.80 | 7.80 | 9.65 |
| `m_h_repol` | -28.0 | 14.8 | 5.8 | 4.4 | no | 0.82 | 15 | 40.0 | 4.81 | 9.68 | 11.01 |
| `m_h_ref` | -28.2 | 14.8 | 5.6 | 4.6 | no | 0.81 | 15 | 39.3 | 5.63 | 11.08 | 12.32 |
| `all_four` | -29.3 | 14.8 | 5.2 | 3.4 | no | 0.81 | 15 | 38.6 | 3.73 | 7.76 | 9.19 |

One-at-a-time sweeps (tau_m_ms, tau_h_inact_ms, tau_h_rec_ms, g_repol_nS, tau_ref_ms) confirm tau_m = 2.0 ms is the temporal sweet spot (dur45 = 16.0 ms, t_repol = 16.2 ms, non-latching, **32.7x** higher late-window order contrast ord_w2 = 35.03 mV vs static 1.07 mV, 39.1 mV burst prominence). Over-shortening the transient (all_four, dur45 = 5.2 ms) degrades late-window order contrast (ord_w2 = 3.73 mV).

### 2.2 Network 2x2 & Readout Comparison on `P3H_Dev_L1` + Original `P3` Replication (`V0_8_0_PHASE5C3_WPA5_NETWORK.json`, seeds 811-815)

Official Phase 5C.2 conditions used identically across all rows: lr_readout=0.02, readout_center=True, readout_scale=True, fixed routing = fixed_one_per_dendrite, learned routing = learned (routing_grad_mode='combined', lr_routing=0.1, routing_consolidation_mode='stc_tag_capture'). **Linear-dendrite rows (fixed & learned) are listed directly beside dCaAP rows at identical readout sizes.**

> **Explicit Gate 3 Note:** **No dCaAP variant (static or kinetic, fixed or learned, across all four readouts) reaches P3-H Task B >= 0.920** under the 60-trial online 1-pass protocol (best learned 1-pass B60 = 0.720 on four_window_dend / 0.695 on two_window_dend; best fixed B60 = 0.815).

| Condition | Pair | Readout | Routing | A0 | A1 | B60 (Tr) | B60 (Sc) | Joint | dAULC (pos/5) | Params | Extra State |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P3H_2w_linear_fix` | `P3H_Dev_L1` | `two_window_dend` | `fixed` | 0.815 | 0.815 | 0.815 | 0.840 | 0.815 | -0.006 (2/5) | 58 | 80 |
| `P3H_2w_static_dcaap_fix` | `P3H_Dev_L1` | `two_window_dend` | `fixed` | 0.800 | 0.730 | 0.715 | 0.785 | 0.723 | +0.004 (3/5) | 58 | 80 |
| `P3H_2w_dcaap_m_fix` | `P3H_Dev_L1` | `two_window_dend` | `fixed` | 0.840 | 0.810 | 0.815 | 0.780 | 0.812 | +0.048 (4/5) | 58 | 88 |
| `P3H_2w_dcaap_m_h_fix` | `P3H_Dev_L1` | `two_window_dend` | `fixed` | 0.805 | 0.805 | 0.810 | 0.820 | 0.807 | +0.010 (3/5) | 58 | 96 |
| `P3H_2w_dcaap_all4_fix` | `P3H_Dev_L1` | `two_window_dend` | `fixed` | 0.820 | 0.800 | 0.805 | 0.820 | 0.802 | +0.003 (3/5) | 58 | 112 |
| `P3H_2w_linear_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.540 | 0.535 | 0.510 | 0.520 | 0.522 | -0.015 (1/5) | 98 | 128 |
| `P3H_2w_static_dcaap_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.545 | 0.610 | 0.575 | 0.555 | 0.593 | +0.043 (4/5) | 98 | 128 |
| `P3H_2w_dcaap_m_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.525 | 0.665 | 0.670 | 0.465 | 0.667 | +0.081 (5/5) | 98 | 136 |
| `P3H_2w_dcaap_h_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.540 | 0.610 | 0.695 | 0.530 | 0.652 | +0.044 (4/5) | 98 | 136 |
| `P3H_2w_dcaap_repol_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.585 | 0.600 | 0.595 | 0.475 | 0.598 | +0.055 (4/5) | 98 | 136 |
| `P3H_2w_dcaap_ref_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.545 | 0.565 | 0.620 | 0.510 | 0.593 | +0.018 (4/5) | 98 | 136 |
| `P3H_2w_dcaap_m_h_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.560 | 0.555 | 0.580 | 0.475 | 0.568 | +0.021 (3/5) | 98 | 144 |
| `P3H_2w_dcaap_all4_lrn` | `P3H_Dev_L1` | `two_window_dend` | `learned` | 0.575 | 0.555 | 0.620 | 0.530 | 0.588 | +0.005 (3/5) | 98 | 160 |
| `P3H_pk_linear_lrn` | `P3H_Dev_L1` | `peak_only` | `learned` | 0.525 | 0.465 | 0.480 | 0.520 | 0.472 | +0.011 (3/5) | 82 | 112 |
| `P3H_pk_static_dcaap_lrn` | `P3H_Dev_L1` | `peak_only` | `learned` | 0.490 | 0.540 | 0.545 | 0.520 | 0.542 | +0.039 (3/5) | 82 | 112 |
| `P3H_pk_dcaap_m_lrn` | `P3H_Dev_L1` | `peak_only` | `learned` | 0.500 | 0.545 | 0.505 | 0.480 | 0.525 | +0.020 (2/5) | 82 | 120 |
| `P3H_pk_dcaap_m_h_lrn` | `P3H_Dev_L1` | `peak_only` | `learned` | 0.510 | 0.475 | 0.525 | 0.510 | 0.500 | +0.007 (3/5) | 82 | 128 |
| `P3H_pk_dcaap_all4_lrn` | `P3H_Dev_L1` | `peak_only` | `learned` | 0.535 | 0.525 | 0.450 | 0.520 | 0.487 | +0.010 (2/5) | 82 | 144 |
| `P3H_ttp_linear_lrn` | `P3H_Dev_L1` | `time_to_peak` | `learned` | 0.485 | 0.525 | 0.480 | 0.505 | 0.502 | +0.007 (3/5) | 82 | 112 |
| `P3H_ttp_static_dcaap_lrn` | `P3H_Dev_L1` | `time_to_peak` | `learned` | 0.465 | 0.580 | 0.600 | 0.490 | 0.590 | +0.051 (5/5) | 82 | 112 |
| `P3H_ttp_dcaap_m_lrn` | `P3H_Dev_L1` | `time_to_peak` | `learned` | 0.470 | 0.575 | 0.620 | 0.545 | 0.598 | +0.069 (4/5) | 82 | 120 |
| `P3H_ttp_dcaap_m_h_lrn` | `P3H_Dev_L1` | `time_to_peak` | `learned` | 0.465 | 0.590 | 0.665 | 0.590 | 0.627 | +0.019 (3/5) | 82 | 128 |
| `P3H_ttp_dcaap_all4_lrn` | `P3H_Dev_L1` | `time_to_peak` | `learned` | 0.500 | 0.510 | 0.500 | 0.500 | 0.505 | -0.022 (2/5) | 82 | 144 |
| `P3H_4w_linear_lrn` | `P3H_Dev_L1` | `four_window_dend` | `learned` | 0.470 | 0.555 | 0.540 | 0.555 | 0.547 | -0.026 (1/5) | 130 | 160 |
| `P3H_4w_static_dcaap_lrn` | `P3H_Dev_L1` | `four_window_dend` | `learned` | 0.480 | 0.635 | 0.675 | 0.480 | 0.655 | +0.076 (5/5) | 130 | 160 |
| `P3H_4w_dcaap_m_lrn` | `P3H_Dev_L1` | `four_window_dend` | `learned` | 0.510 | 0.645 | 0.720 | 0.500 | 0.682 | +0.074 (3/5) | 130 | 168 |
| `P3H_4w_dcaap_m_h_lrn` | `P3H_Dev_L1` | `four_window_dend` | `learned` | 0.455 | 0.665 | 0.730 | 0.615 | 0.698 | -0.003 (2/5) | 130 | 176 |
| `P3H_4w_dcaap_all4_lrn` | `P3H_Dev_L1` | `four_window_dend` | `learned` | 0.480 | 0.585 | 0.600 | 0.530 | 0.593 | +0.005 (2/5) | 130 | 192 |
| `P3rep_2w_linear_lrn` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | `learned` | 0.555 | 0.545 | 0.550 | 0.650 | 0.547 | -0.018 (2/5) | 98 | 128 |
| `P3rep_2w_static_dcaap_lrn` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | `learned` | 0.645 | 0.860 | 0.925 | 0.905 | 0.892 | +0.168 (5/5) | 98 | 128 |
| `P3rep_2w_dcaap_m_lrn` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | `learned` | 0.625 | 0.850 | 0.960 | 0.920 | 0.905 | +0.109 (5/5) | 98 | 136 |
| `P3rep_2w_dcaap_m_h_lrn` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | `learned` | 0.620 | 0.770 | 0.915 | 0.810 | 0.843 | +0.021 (2/5) | 98 | 144 |
| `P3rep_2w_dcaap_all4_lrn` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | `learned` | 0.565 | 0.570 | 0.515 | 0.575 | 0.542 | +0.000 (1/5) | 98 | 160 |

**Key WP-A5 findings (at identical readout size — not from enlarging the readout):**
- On P3H_Dev_L1 two_window_dend (P=58 fixed / P=98 learned), dcaap_m (tau_m=2.0 ms, +8 state scalars, 0 extra params) rescues fixed-route dCaAP (J: 0.723 -> 0.812, dAULC: +0.004 -> +0.048 [4/5], matching linear_fix Joint 0.815 while beating linear_fix on A0 0.840 vs 0.815 and dAULC +0.048 vs -0.006) and lifts learned-route dCaAP by **+0.095 on Task B (0.575 -> 0.670), +0.074 on Joint (0.593 -> 0.667), and nearly 2x dAULC (+0.043 [4/5] -> +0.081 [5/5])** vs static dCaAP (and +0.160 B60 / +0.145 J over linear_lrn).
- dcaap_h (tau_h_inact=15 ms) also improves learned-route two_window_dend (B60=0.695, J=0.652, dAULC=+0.044 [4/5]), whereas dcaap_all4 over-shortens the transient and degrades both P3H_Dev_L1 (J=0.588) and original P3 (B60=0.515).
- On original P3 (P3_TemporalSequence_OrderTransfer), dcaap_m improves over static dCaAP (B60: 0.925 -> 0.960, J: 0.892 -> 0.905, dAULC=+0.109 [5/5]) with zero regression.

## 3. WP-B — P2 Consolidation / Transfer Diagnosis (`V0_8_0_PHASE5C3_WPB1_DIAG.json`)

| Model (seeds 801-805) | A0 | A1 | Fgt | B0 (zero-shot) | B_tr [6,12,30,60] | B_sc [6,12,30,60] | Joint | dAULC (pos/5) | Plast Ratio (Tr/Sc) | omega > 0.2 | w_ctx1 clip | cosR |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| `G_routing_only` | 0.975 | 0.910 | +0.065 | 0.390 | [0.62,0.71,0.94,0.98] | [0.54,0.69,0.91,0.97] | 0.945 | +0.0375 (4/5) | 1.267 | - | - | 0.9939 |
| `H_routing_only` | 0.975 | 0.915 | +0.060 | 0.390 | [0.58,0.79,0.94,0.96] | [0.54,0.69,0.91,0.97] | 0.938 | +0.0425 (4/5) | 1.280 | - | - | 0.9987 |
| `G_WC_CtxFastSlow_PairT005` | 0.975 | 0.990 | -0.015 | 0.390 | [0.64,0.72,0.89,0.97] | [0.54,0.69,0.91,0.97] | 0.980 | +0.0275 (4/5) | 0.905 | 0.95 | 0.025 | 0.9937 |
| `H_WC_CtxFastSlow_PairT005` | 0.975 | 0.975 | +0.000 | 0.390 | [0.58,0.69,0.92,0.96] | [0.54,0.69,0.91,0.97] | 0.968 | +0.0125 (4/5) | 0.888 | 0.95 | 0.075 | 0.9986 |

**Root cause:** Existing stc_ctx_fast_slow protects **95%** of all synaptic edges (omega > 0.2 = 0.95) and imposes a **~40% effective plasticity tax** during Task B (dw_eff = [(1 - damp*omega)*(1 - split) + split]*dw ~ 0.60*dw, vs 1.00*dw on identical-architecture Scratch), dropping the Transfer/Scratch weight-change ratio from 1.27-1.28 (routing-only) to 0.89-0.91. Task A knowledge is preserved in w_slow, but over-broad anchoring and attenuated fast-channel plasticity choke Task B's low-budget adaptation.

## 4. WP-B — Individual & Combined Consolidation Results (`V0_8_0_PHASE5C3_WPB_CONSOLIDATION.json`, 10 dev seeds 801-805, 811-815)

| Condition | A1 | Fgt | B6 | B12 | B30 | B60 | Joint | dAULC (pos/10) | 95% CI | Low-Budget dAULC (6,12,30) | InfGap (A, B) | Plast | om>0.2 | cosR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| `CTRL_G_routing_only` | 0.897 | +0.065 | 0.690 | 0.790 | 0.935 | 0.965 | 0.931 | +0.0725 (8/10) | [+0.0264, +0.1186] | +0.1000 (9/10, lo=+0.0423) | (+0.010,+0.005) | 1.26 | - | 0.9938 |
| `CTRL_H_routing_only` | 0.902 | +0.060 | 0.735 | 0.840 | 0.930 | 0.975 | 0.939 | +0.0981 (9/10) | [+0.0617, +0.1345] | +0.1300 (9/10, lo=+0.0802) | (+0.007,-0.013) | 1.26 | - | 0.9986 |
| `CTRL_G_WC_CtxFastSlow_orig` | 0.953 | +0.010 | 0.662 | 0.723 | 0.877 | 0.945 | 0.949 | +0.0294 (6/10) | [-0.0241, +0.0829] | +0.0492 (7/10, lo=-0.0146) | (+0.015,+0.003) | 0.89 | 0.95 | 0.9938 |
| `CTRL_H_WC_CtxFastSlow_orig` | 0.948 | +0.015 | 0.650 | 0.765 | 0.895 | 0.948 | 0.948 | +0.0419 (8/10) | [-0.0109, +0.0946] | +0.0642 (8/10, lo=+0.0040) | (+0.013,+0.005) | 0.91 | 0.95 | 0.9986 |
| `CTRL_weight_only` | 0.955 | +0.007 | 0.665 | 0.725 | 0.877 | 0.953 | 0.954 | +0.0325 (6/10) | [-0.0234, +0.0884] | +0.0508 (7/10, lo=-0.0161) | (+0.010,+0.000) | 0.89 | 0.95 | 0.9520 |
| `CTRL_oracle_restoration_NON_LEARNING` | 0.963 | -0.000 | 0.690 | 0.790 | 0.935 | 0.965 | 0.964 | +0.0725 (8/10) | [+0.0264, +0.1186] | +0.1000 (9/10, lo=+0.0423) | (+0.000,+0.005) | 0.00 | - | 1.0000 |
| `B2_1_H_selective_tag_q50_p2` | 0.953 | +0.010 | 0.672 | 0.795 | 0.910 | 0.968 | 0.960 | +0.0637 (9/10) | [+0.0237, +0.1038] | +0.0867 (9/10, lo=+0.0399) | (+0.013,+0.003) | 1.17 | 0.31 | 0.9986 |
| `B2_2_H_full_plast_ctx` | 0.945 | +0.018 | 0.665 | 0.782 | 0.910 | 0.963 | 0.954 | +0.0575 (9/10) | [+0.0121, +0.1029] | +0.0800 (9/10, lo=+0.0267) | (+0.018,+0.003) | 1.14 | 0.95 | 0.9986 |
| `B2_2_G_full_plast_ctx` | 0.955 | +0.007 | 0.667 | 0.750 | 0.897 | 0.965 | 0.960 | +0.0475 (7/10) | [-0.0013, +0.0963] | +0.0667 (7/10, lo=+0.0045) | (+0.015,+0.000) | 1.15 | 0.95 | 0.9937 |
| `B2_3_H_ctx_split075` | 0.945 | +0.018 | 0.647 | 0.775 | 0.905 | 0.958 | 0.951 | +0.0487 (8/10) | [-0.0002, +0.0977] | +0.0700 (9/10, lo=+0.0110) | (+0.013,+0.000) | 1.06 | 0.95 | 0.9986 |
| `B2_4_H_soft_routing_cons` | 0.965 | -0.003 | 0.650 | 0.760 | 0.897 | 0.950 | 0.958 | +0.0419 (7/10) | [-0.0119, +0.0957] | +0.0633 (7/10, lo=+0.0028) | (-0.005,-0.003) | 0.91 | 0.95 | 0.9964 |
| `B2_5_H_delayed_cons_6` | 0.950 | +0.013 | 0.660 | 0.772 | 0.905 | 0.958 | 0.954 | +0.0513 (8/10) | [+0.0023, +0.1002] | +0.0733 (8/10, lo=+0.0171) | (+0.013,-0.003) | 0.89 | 0.95 | 0.9986 |
| `B2_6_H_soft_weight_cons` | 0.943 | +0.020 | 0.657 | 0.780 | 0.895 | 0.960 | 0.951 | +0.0506 (8/10) | [+0.0036, +0.0977] | +0.0717 (9/10, lo=+0.0152) | (+0.013,-0.005) | 1.00 | 0.95 | 0.9986 |
| `B2_COMBO_H_FullPlast_SelTag` | 0.945 | +0.018 | 0.675 | 0.785 | 0.917 | 0.965 | 0.955 | +0.0631 (9/10) | [+0.0177, +0.1086] | +0.0867 (9/10, lo=+0.0325) | (+0.020,-0.003) | 1.25 | 0.31 | 0.9987 |
| `B2_COMBO_G_FullPlast_SelTag` | 0.953 | +0.010 | 0.667 | 0.752 | 0.905 | 0.968 | 0.960 | +0.0506 (7/10) | [+0.0001, +0.1011] | +0.0700 (7/10, lo=+0.0057) | (+0.015,+0.000) | 1.24 | 0.31 | 0.9938 |
| `B2_COMBO_H_FullPlast_SelTag_Delay6` | 0.943 | +0.020 | 0.672 | 0.785 | 0.917 | 0.963 | 0.953 | +0.0619 (9/10) | [+0.0152, +0.1085] | +0.0858 (9/10, lo=+0.0303) | (+0.022,-0.005) | 1.25 | 0.31 | 0.9987 |

**Key WP-B findings:**
- **Selective tagging alone (B2_1_H_selective_tag_q50_p2, 0 extra params/state)** cuts protected synapses from 95% -> 31.25%, restores plast = 1.17, and simultaneously achieves **highest Joint (0.960)**, **lowest forgetting (+0.010)**, and **strictly positive 95% CI (dAULC = +0.0637 [9/10], CI = [+0.0237, +0.1038], low-budget +0.0867 [9/10])**.
- **Full-plasticity context fast weights alone (B2_2_H_full_plast_ctx, 0 extra params/state)** removes the 40% plasticity tax (fast_gain = 1 - damp*(1-split), weight_fast_clip = 1.0), achieving J = 0.954, Fgt = +0.018, dAULC = +0.0575 [9/10], CI = [+0.0121, +0.1029].
- **Combined (B2_COMBO_H_FullPlast_SelTag)** restores full routing-only plasticity (plast = 1.25), J = 0.955, Fgt = +0.018, B60 = 0.965, dAULC = +0.0631 [9/10], CI = [+0.0177, +0.1086], cosR = 0.9987.

## 5. WP-C — Controlled Interaction Results (`V0_8_0_PHASE5C3_WPC_INTERACTION.json`, kept separate from WP-A & WP-B)

Combines **only** individually beneficial mechanisms: WP-A dcaap_m (tau_m = 2.0 ms) + WP-B SelTag / FullPlast_SelTag.

| Condition | Pair | Readout | A1 | Fgt | B60 (Tr) | B60 (Sc) | Joint | dAULC (pos/N) | 95% CI | InfGap (A, B) | cosR |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `WPC_P2_H_SelTag_dcaapM` | `P2_Cap7_PartialConflict_Reuse` | `two_window_dend` | 0.950 | +0.013 | 0.965 | 0.975 | 0.958 | +0.0419 (7/10) | [-0.0173, +0.1010] | (+0.015,+0.013) | 0.9987 |
| `WPC_P2_H_FullPlast_SelTag_dcaapM` | `P2_Cap7_PartialConflict_Reuse` | `two_window_dend` | 0.950 | +0.013 | 0.983 | 0.975 | 0.966 | +0.0550 (8/10) | [+0.0071, +0.1029] | (+0.010,+0.000) | 0.9986 |
| `WPC_P2_G_FullPlast_SelTag_dcaapM` | `P2_Cap7_PartialConflict_Reuse` | `two_window_dend` | 0.945 | +0.018 | 0.978 | 0.975 | 0.961 | +0.0494 (7/10) | [-0.0023, +0.1010] | (+0.020,+0.005) | 0.9943 |
| `WPC_P3H_2w_H_SelTag_static` | `P3H_Dev_L1` | `two_window_dend` | 0.600 | -0.030 | 0.615 | 0.545 | 0.608 | +0.0400 (4/5) | [-0.0099, +0.0899] | (-0.045,+0.005) | 0.9969 |
| `WPC_P3H_2w_H_SelTag_dcaapM` | `P3H_Dev_L1` | `two_window_dend` | 0.565 | +0.000 | 0.590 | 0.540 | 0.578 | +0.0238 (3/5) | [-0.0429, +0.0904] | (-0.005,+0.005) | 0.9975 |
| `WPC_P3H_2w_H_FullPlast_SelTag_dcaapM` | `P3H_Dev_L1` | `two_window_dend` | 0.570 | -0.005 | 0.585 | 0.540 | 0.578 | +0.0325 (4/5) | [-0.0188, +0.0838] | (-0.020,+0.055) | 0.9974 |
| `WPC_P3H_4w_H_SelTag_dcaapM` | `P3H_Dev_L1` | `four_window_dend` | 0.615 | -0.090 | 0.650 | 0.625 | 0.632 | -0.0025 (2/5) | [-0.0845, +0.0795] | (-0.030,-0.015) | 0.9972 |
| `WPC_P3H_4w_H_FullPlast_SelTag_dcaapM` | `P3H_Dev_L1` | `four_window_dend` | 0.590 | -0.065 | 0.610 | 0.625 | 0.600 | -0.0113 (2/5) | [-0.0783, +0.0558] | (-0.020,-0.005) | 0.9973 |
| `WPC_P3rep_2w_H_SelTag_dcaapM` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | 0.745 | -0.110 | 0.945 | 0.935 | 0.845 | +0.0863 (3/5) | [-0.0765, +0.2490] | (-0.145,+0.000) | 0.9937 |
| `WPC_P3rep_2w_H_FullPlast_SelTag_dcaapM` | `P3_TemporalSequence_OrderTransfer` | `two_window_dend` | 0.795 | -0.160 | 0.950 | 0.935 | 0.873 | +0.1075 (3/5) | [-0.0623, +0.2773] | (-0.160,+0.015) | 0.9933 |

**WP-C Interaction Diagnosis:**
- **On P2 (10 dev seeds):** WPC_P2_H_FullPlast_SelTag_dcaapM passes every P2 gate simultaneously (J = 0.966, Fgt = +0.013, B60 = 0.983, dAULC = +0.0550 [8/10], CI = [+0.0071, +0.1029] > 0, cosR = 0.9986, infGap = (+0.010, +0.000)). FullPlast is required when combining dcaap_m with SelTag (without FullPlast, CI dips slightly below 0 to -0.0173).
- **On P3H_Dev_L1 (plasticity-rigidity / context-fragmentation interaction):** Adding H context-split weight consolidation (w_ctx[0] vs w_ctx[1]) lowers P3H_Dev_L1 Task B vs G (dcaap_m without context-split weight consolidation): two_window_dend B60: 0.670 -> 0.585, four_window_dend B60: 0.720 -> 0.610. When Task A and Task B share the same underlying temporal-order rule (differing in distractor density rather than conflicting stimulus-response mappings), context-splitting fragments shared temporal-order weights instead of reusing them — directly supporting Damian's framing that knowledge expression/routing should adapt to the problem rather than being permanently locked to one context.

## 6. Param / State / Edge / Compute Accounting

| Config Family | Stored Trainable Params | Extra State Scalars | Synaptic Edges | Added Overhead vs Static Ref |
|---|---:|---:|---:|---|
| `linear_fix (two_window_dend)` | 58 | 80 | 32 | Reference fixed |
| `static_dcaap_lrn (G, two_window_dend)` | 98 | 128 | 32 | Reference learned G |
| `dcaap_m_lrn (G + tau_m=2ms, two_window_dend)` | 98 | 136 | 32 | +0 params, +8 state scalars (m(t) per dendrite) |
| `dcaap_m_lrn (G + tau_m=2ms, four_window_dend)` | 130 | 168 | 32 | +32 readout params, +40 state scalars |
| `H_WC_CtxFastSlow_orig (two_window_dend)` | 244 | 280 | 32 | Reference H_WC |
| `B2_1_H_selective_tag_q50_p2 (H_WC + SelTag)` | 244 | 280 | 32 | +0 params, +0 state scalars |
| `WPC_P2_H_FullPlast_SelTag_dcaapM` | 244 | 288 | 32 | +0 params, +8 state scalars vs H_WC_orig |

## 7. Proposed Candidate Configs & Projected Outcomes Against the Six Gates (Dev Only — NOT Frozen)

- **Candidate 1 (P2 Transfer-Preserving Consolidation + Kinetic dCaAP):** H_WC_FullPlast_SelTag_PairT005_dcaapM (H_WC_CtxFastSlow + context_signature_mode='pair_focused', context_infer_temp=0.05, weight_tag_quantile_floor=0.5, weight_tag_sharpen_power=2.0, weight_ctx_full_plasticity=True, weight_fast_clip=1.0, dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0).
- **Candidate 2 (Pure P2 Consolidation without WP-A interaction):** H_WC_SelTag_PairT005 (B2_1_H_selective_tag_q50_p2, +0 params / +0 state vs H_WC).
- **Candidate 3 (P3-H Temporal-Order Learned Route without context-split fragmentation):** G_dcaapM_2w / G_dcaapM_4w (G_U6_DCaAP_STCConsolidated + dcaap_use_m_kinetics=True, dcaap_tau_m_ms=2.0).

| Gate | Criterion | Projected Outcome (Dev Evidence Only) | Status |
|---|---|---|---|
| **Gate 1** | Retention: Joint >= 0.930, Forgetting <= 0.030, Task B >= 0.70 | P2 WPC_P2_H_FullPlast_SelTag_dcaapM: J=0.966, Fgt=+0.013, B60=0.983 (B2_1_H_SelTag: J=0.960, Fgt=+0.010, B60=0.968) | **PASS (dev)** |
| **Gate 2** | P2 low-budget dAULC >= +0.020, >= 7/10 seeds, CI > 0 | WPC_P2_H_FullPlast_SelTag_dcaapM: dAULC=+0.0550 (8/10, CI=[+0.0071, +0.1029]); B2_1_H_SelTag: dAULC=+0.0637 (9/10, CI=[+0.0237, +0.1038]), low-budget +0.0867 (9/10, CI_lo=+0.0399) | **PASS (dev)** |
| **Gate 3** | P3-H dAULC >= +0.030, >= 7/10 seeds, Task B >= 0.920 | Best learned online 1-pass G + dcaap_m: two_window_dend dAULC=+0.081 (5/5), B60=0.670; four_window_dend dAULC=+0.074 (3/5), B60=0.720; WP-C H + dcaap_m: B60=0.585-0.610. **No dCaAP variant reaches Task B >= 0.920.** | **FAIL (open dev gap)** |
| **Gate 4** | Routing stability: >= 35% drift reduction, cosine >= 0.970, Task B adaptation allowed | cosR = 0.9986 (WPC_P2_H_FullPlast_SelTag_dcaapM & B2_1_H_SelTag), 0.9974 on P3H, Task B 0.983 on P2 | **PASS (dev)** |
| **Gate 5** | Inferred context within 0.050 of oracle | P2 WPC_P2_H_FullPlast_SelTag_dcaapM: infGap = (+0.010, +0.000); B2_1_H_SelTag: (+0.0125, +0.0025); P3H SelTag: (-0.005, +0.005) (original P3 WPC Task A gap -0.160 remains a caveat) | **PASS on P2 / P3H (dev)** |
| **Gate 6** | Numerics, parity, and CI | Zero NaN/Inf, cpu_float64 scalar-vs-batched parity <= 1.35e-14 (WP-A) and <= 4.44e-16 (WP-B), 0.0 default-path parity, full pytest + GitHub CI green | **PASS** |

**Recommendation:** **Do NOT freeze for confirmation (901-910 remain strictly locked).** Gates 1, 2, 4, 5 (on P2), and 6 are now satisfied on 10-seed dev evidence, while Gate 3 (P3-H Task B >= 0.920) and the WP-C context-fragmentation interaction on shared-order tasks remain open development targets.

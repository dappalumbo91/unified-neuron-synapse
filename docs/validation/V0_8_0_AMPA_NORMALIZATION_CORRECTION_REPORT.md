# v0.8.0 — Learned-Routing AMPA Normalization Correction (Development Only)

**Date:** 2026-12-31 (America/Indianapolis)
**Status:** Corrected default baseline for learned routing. Starting point: main at 8c83aac (Phase 5C.8). Development seeds only: paired before/after on 2841–2845, fresh replication on 2861–2870. Confirmation seeds 901–910 were not used and remain locked. No gate, threshold or scoring rule was changed. No parameter was tuned on task results. No tag, release or upload.
**Decision authority:** Damian Arthur Palumbo, 2026-12-31 9:52 AM ET, approved fixing the learned-routing AMPA normalization in a separate, explicitly versioned correction, with the corrected behavior becoming the new baseline.

**Results files:**
- docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json (paired-5: 6 conditions + 2 no-consolidation controls; fresh-10: 6 conditions + 2 controls; Gate 4; Gate 5)
- docs/validation/V0_8_0_AMPA_NORMALIZATION_PER_SEED.json (per-seed values, before and after, gates, Gate 6)
- docs/validation/V0_8_0_AMPA_NORMALIZATION_SHA256_MANIFEST.json

**Runner:** scripts/run_v080_ampa_normalization_revalidation.py. **Tests:** tests/test_ampa_normalization_correction.py (11 tests).

All comparisons are CPU float64 against CPU float64 (torch threads 1). Gate A (biological correspondence) is never counted as Gate B (AI utility).

---

## 1. Old and corrected calculation

With learned routing (all_dendrites), each input channel connects to all K dendrites. The intended normalization is a total AMPA budget of 55.0 nS per channel, divided once across the K target dendrites: **55.0 / K nS per edge** (13.75 nS at K = 4).

- **Old (8c83aac and earlier):** in the legacy default branch of Phase5TransferNetwork (default synapse profile, NMDA off, fan-in 1, no synapse_overrides), learned routing set g_bar = 55.0 / K. integrated_core._add_connection then applied g_scale = 1/K again for all_dendrites. Effective AMPA = 55 / K / K = **3.4375 nS per edge at K = 4** (13.75 nS at K = 2; 55 nS at K = 1).
- **Corrected:** the legacy branch passes g_bar = 55.0, and the core divides once. Effective AMPA = 55 / K = **13.75 nS per edge at K = 4** (27.5 nS at K = 2; 55 nS at K = 1, unchanged).
- The opt-in branch (NMDA on, non-default profile, fan-in > 1, or overrides) already divided once, so the corrected default now matches the 5C.8 AMPA-matched controls (synapse_overrides g_bar_ampa_nS = 55.0).
- Non-learned routing (fixed_modulo, fixed_one_per_dendrite, randomized) never used the learned branch and is unchanged: 55.0 nS, byte-identical weights and predictions to 8c83aac.

## 2. Code change

src/unified_neuron_synapse/network/phase5_transfer.py, legacy default branch: g_bar = 55.0 / self.K if config.routing_mode == "learned" else 55.0 becomes g_bar = 55.0, with a comment explaining that the core normalizes once. The batched engine reads the synapses built by the scalar core, so it needed no separate change. CRLF line endings are preserved.

Three existing seed-803 pins in tests/test_phase5c4_correction_reproducibility.py and tests/test_phase5c5_eval_isolation.py recorded the old 3.4375 nS baseline (A_post 0.925 in the 5C.3 order, 0.950 in the 5C.4 order). They are updated to the corrected value 0.85, with comments citing the old values and 8c83aac. Tolerance unchanged (1e-12).

## 3. Tests

| Run | Result |
|---|---|
| New tests (tests/test_ampa_normalization_correction.py): K = 1, 2, 4 per-edge and route-total conductance; default equals explicit equivalent override; non-learned routing unchanged; scalar vs batched parity | 11 tests, passed |
| Full pytest suite | 180 passed, 0 failed, 0 errors, 0 skipped (180 tests, 1023.17 s) |
| Hygiene check | 0 violations |

## 4. Affected experiment conditions

A condition changes only if routing_mode == "learned" AND synapse_profile == "default" AND nmda_enabled == False AND fan_in_per_channel == 1 AND synapse_overrides is None.

Unaffected: fixed_modulo, fixed_one_per_dendrite and randomized routing; learned routing with NMDA on; learned routing with a non-default synapse profile (Hunt, Planert); learned routing with fan_in_per_channel != 1; learned routing with synapse_overrides (the 5C.8 AMPA-matched controls); integrated_core all_dendrites outside Phase5TransferNetwork; conventional baselines.

| Phase | Affected conditions |
|---|---|
| Phase 5 dev/confirmation | U6_LearnedK4_H3_BranchSpecific on P1, P2, P3 (dev seeds 601-605; confirmation 701-710) |
| Phase 5 remediation | R3A_U6_SymBreakOnly, R3B_U6_InputDep, R3C_U6_CompetitiveWTA, R3D_U6_CorrHebbian, R3E_U6_Combined_DCaAP_2W on P1, P2, P3 (confirmation seeds 701-710 for R3E) |
| Phase 5C dev | B_U6_Ref, C_U4_LearnedRouting, D_U4_CtxGatedRouting, E_U4_STCConsolidatedRouting, F_U4_CtxGated_STCConsolidated, G_U6_DCaAP_STCConsolidated, H_U6_DCaAP_CtxGated_STCConsolidated, U6_LearnedK4_H3_BranchSpecific, W4_U6_Linear_UniformFixed32e, W5_U6_DCaAP_DefaultGrad (K=4) and W3_U6_Linear_K2_16e (K=2: 13.75 -> 27.5) on P2 and P3 |
| Phase 5C.2 | B_U6_Ref, G_*, H_* learned configs incl. G_WC_CtxFastSlow, H_WC_CtxFastSlow, G_WeightOnly_CtxFS on P2, P3, P3H_Dev_L1-L3 |
| Phase 5C.3 | WPA5 P3H/P3rep *_lrn variants; WPB consolidation B2_* and CTRL_G/H learned configs; WPC interaction WPC_P2/P3H/P3rep learned configs |
| Phase 5C.4 | Correction B2_1 and Common/H learned configs; WP1 infopath dcaap_m_lrn, static_dcaap_lrn; WP2 matrix P3H_lrn_*, P3H_staged30_*, P3_orig_lrn_*; WP3/WP4 shared-K B2_1 family |
| Phase 5C.5 | WP1 eval isolation B2_1 family; WP2/WP3 pathway telemetry learned runs; WP5 isolation experiments where learned |
| Phase 5C.6 | WP4 computational utility learned runs |
| Phase 5C.7 | P2/P3/P3H control_learned (AdEx) and minimal_na_only_learned; NOT minimal_na_nmda_learned, full_hunt_fi8, full_planert_fi8 |
| Phase 5C.8 | WP1 *_adex_nmdaOff_learned and *_minimal_na_nmdaOff_learned (learned routing) on P2, P3, P3H; WP2 P3H_adex_nmdaOff_learned; WP5 P2/P3H adex_nmdaOff_learned and minimal_na_nmdaOff_learned; NOT nmdaOn, ampaMatched, fixed, randomized |
| Tests | tests/test_phase5c4_correction_reproducibility.py and tests/test_phase5c5_eval_isolation.py pinned seed 803 A_post under B2_1 learned routing (updated) |

## 5. Paired before/after on seeds 2841–2845

Before = 5C.8 WP1 legacy learned routing at 3.4375 nS/edge. After = corrected default at 13.75 nS/edge. Delta = after minus before, paired by seed.

Every corrected paired-5 result matched the corresponding 5C.8 WP1 AMPA-matched control exactly (max absolute difference 0.0 per seed, all six conditions).

| Condition | Joint before -> after | Fgt before -> after | B60 before -> after | dAULC before -> after | low-budget dAULC before -> after | silent before -> after | cosR before -> after |
|---|---|---|---|---|---|---|---|
| P2_adex_nmdaOff_learned | 0.9425 -> 0.9225 (-0.0200) | 0.06 -> 0.075 (+0.0150) | 0.965 -> 0.94 (-0.0250) | 0.095 -> -0.0075 (-0.1025) | 0.13 -> -0.0083 (-0.1383) | 0.3533 -> 0.0 (-0.3533) | 0.9716 -> 0.9771 (+0.0055) |
| P2_minimal_na_nmdaOff_learned | 0.97 -> 0.9175 (-0.0525) | 0.005 -> 0.02 (+0.0150) | 0.97 -> 0.935 (-0.0350) | 0.0825 -> 0.0325 (-0.0500) | 0.1117 -> 0.04 (-0.0717) | 0.24 -> 0.0017 (-0.2383) | 0.9679 -> 0.9746 (+0.0067) |
| P3_adex_nmdaOff_learned | 0.7925 -> 0.8175 (+0.0250) | 0.0 -> -0.025 (-0.0250) | 0.93 -> 0.865 (-0.0650) | 0.0663 -> 0.135 (+0.0688) | 0.0817 -> 0.13 (+0.0483) | 0.6533 -> 0.2967 (-0.3567) | 0.8761 -> 0.9197 (+0.0437) |
| P3_minimal_na_nmdaOff_learned | 0.6075 -> 0.9225 (+0.3150) | -0.025 -> -0.105 (-0.0800) | 0.615 -> 0.96 (+0.3450) | 0.0387 -> 0.1212 (+0.0825) | 0.05 -> 0.1617 (+0.1117) | 0.4967 -> 0.0833 (-0.4133) | 0.9153 -> 0.895 (-0.0203) |
| P3H_adex_nmdaOff_learned | 0.5825 -> 0.6575 (+0.0750) | -0.045 -> 0.035 (+0.0800) | 0.525 -> 0.725 (+0.2000) | 0.0388 -> 0.125 (+0.0863) | 0.0683 -> 0.1367 (+0.0683) | 0.5817 -> 0.2417 (-0.3400) | 0.9622 -> 0.9445 (-0.0176) |
| P3H_minimal_na_nmdaOff_learned | 0.6825 -> 0.7325 (+0.0500) | -0.09 -> 0.06 (+0.1500) | 0.75 -> 0.72 (-0.0300) | 0.0412 -> 0.1338 (+0.0925) | 0.0483 -> 0.19 (+0.1417) | 0.415 -> 0.0 (-0.4150) | 0.9438 -> 0.9495 (+0.0057) |

Paired deltas with 95% confidence intervals:

| Condition | Metric | Before | After | Delta | 95% CI |
|---|---|---|---|---|---|
| P2_adex_nmdaOff_learned | Joint | 0.9425 | 0.9225 | -0.0200 | [-0.0619, +0.0219] |
| P2_adex_nmdaOff_learned | Fgt | 0.06 | 0.075 | +0.0150 | [-0.0204, +0.0504] |
| P2_adex_nmdaOff_learned | B60 | 0.965 | 0.94 | -0.0250 | [-0.0560, +0.0060] |
| P2_adex_nmdaOff_learned | dAULC | 0.095 | -0.0075 | -0.1025 | [-0.2199, +0.0149] |
| P2_adex_nmdaOff_learned | low_budget_dAULC | 0.13 | -0.0083 | -0.1383 | [-0.2837, +0.0070] |
| P2_adex_nmdaOff_learned | silent_rate_all | 0.3533 | 0.0 | -0.3533 | [-0.4741, -0.2325] |
| P2_adex_nmdaOff_learned | cosR | 0.9716 | 0.9771 | +0.0055 | [-0.0033, +0.0142] |
| P2_minimal_na_nmdaOff_learned | Joint | 0.97 | 0.9175 | -0.0525 | [-0.1044, -0.0006] |
| P2_minimal_na_nmdaOff_learned | Fgt | 0.005 | 0.02 | +0.0150 | [-0.0128, +0.0428] |
| P2_minimal_na_nmdaOff_learned | B60 | 0.97 | 0.935 | -0.0350 | [-0.0628, -0.0072] |
| P2_minimal_na_nmdaOff_learned | dAULC | 0.0825 | 0.0325 | -0.0500 | [-0.1452, +0.0452] |
| P2_minimal_na_nmdaOff_learned | low_budget_dAULC | 0.1117 | 0.04 | -0.0717 | [-0.1949, +0.0515] |
| P2_minimal_na_nmdaOff_learned | silent_rate_all | 0.24 | 0.0017 | -0.2383 | [-0.2761, -0.2006] |
| P2_minimal_na_nmdaOff_learned | cosR | 0.9679 | 0.9746 | +0.0067 | [-0.0109, +0.0243] |
| P3_adex_nmdaOff_learned | Joint | 0.7925 | 0.8175 | +0.0250 | [-0.1704, +0.2204] |
| P3_adex_nmdaOff_learned | Fgt | 0.0 | -0.025 | -0.0250 | [-0.1907, +0.1407] |
| P3_adex_nmdaOff_learned | B60 | 0.93 | 0.865 | -0.0650 | [-0.2873, +0.1573] |
| P3_adex_nmdaOff_learned | dAULC | 0.0663 | 0.135 | +0.0688 | [-0.1475, +0.2850] |
| P3_adex_nmdaOff_learned | low_budget_dAULC | 0.0817 | 0.13 | +0.0483 | [-0.1798, +0.2765] |
| P3_adex_nmdaOff_learned | silent_rate_all | 0.6533 | 0.2967 | -0.3567 | [-0.4967, -0.2166] |
| P3_adex_nmdaOff_learned | cosR | 0.8761 | 0.9197 | +0.0437 | [-0.0161, +0.1034] |
| P3_minimal_na_nmdaOff_learned | Joint | 0.6075 | 0.9225 | +0.3150 | [+0.1459, +0.4841] |
| P3_minimal_na_nmdaOff_learned | Fgt | -0.025 | -0.105 | -0.0800 | [-0.3238, +0.1638] |
| P3_minimal_na_nmdaOff_learned | B60 | 0.615 | 0.96 | +0.3450 | [+0.1494, +0.5406] |
| P3_minimal_na_nmdaOff_learned | dAULC | 0.0387 | 0.1212 | +0.0825 | [-0.1777, +0.3427] |
| P3_minimal_na_nmdaOff_learned | low_budget_dAULC | 0.05 | 0.1617 | +0.1117 | [-0.2010, +0.4244] |
| P3_minimal_na_nmdaOff_learned | silent_rate_all | 0.4967 | 0.0833 | -0.4133 | [-0.5630, -0.2636] |
| P3_minimal_na_nmdaOff_learned | cosR | 0.9153 | 0.895 | -0.0203 | [-0.0424, +0.0018] |
| P3H_adex_nmdaOff_learned | Joint | 0.5825 | 0.6575 | +0.0750 | [-0.0731, +0.2231] |
| P3H_adex_nmdaOff_learned | Fgt | -0.045 | 0.035 | +0.0800 | [-0.0774, +0.2374] |
| P3H_adex_nmdaOff_learned | B60 | 0.525 | 0.725 | +0.2000 | [-0.0750, +0.4750] |
| P3H_adex_nmdaOff_learned | dAULC | 0.0388 | 0.125 | +0.0863 | [-0.0809, +0.2534] |
| P3H_adex_nmdaOff_learned | low_budget_dAULC | 0.0683 | 0.1367 | +0.0683 | [-0.1056, +0.2423] |
| P3H_adex_nmdaOff_learned | silent_rate_all | 0.5817 | 0.2417 | -0.3400 | [-0.4129, -0.2671] |
| P3H_adex_nmdaOff_learned | cosR | 0.9622 | 0.9445 | -0.0176 | [-0.0561, +0.0208] |
| P3H_minimal_na_nmdaOff_learned | Joint | 0.6825 | 0.7325 | +0.0500 | [-0.0306, +0.1306] |
| P3H_minimal_na_nmdaOff_learned | Fgt | -0.09 | 0.06 | +0.1500 | [-0.0375, +0.3375] |
| P3H_minimal_na_nmdaOff_learned | B60 | 0.75 | 0.72 | -0.0300 | [-0.0705, +0.0105] |
| P3H_minimal_na_nmdaOff_learned | dAULC | 0.0412 | 0.1338 | +0.0925 | [-0.0366, +0.2216] |
| P3H_minimal_na_nmdaOff_learned | low_budget_dAULC | 0.0483 | 0.19 | +0.1417 | [-0.0158, +0.2991] |
| P3H_minimal_na_nmdaOff_learned | silent_rate_all | 0.415 | 0.0 | -0.4150 | [-0.5144, -0.3156] |
| P3H_minimal_na_nmdaOff_learned | cosR | 0.9438 | 0.9495 | +0.0057 | [-0.0407, +0.0521] |

**Observation:** On P2 the correction lowers Joint (AdEx −0.0200, minimal_na −0.0525) and dAULC, and raises forgetting slightly. On P3 and P3-H it raises Joint and dAULC, most strongly for P3 minimal_na (Joint +0.3150, B60 +0.3450, 5/5 seeds). Silent-trial rate falls in every condition. Forgetting rises on P3-H (AdEx +0.0800, minimal_na +0.1500).

**Interpretation:** The old default under-drove learned-routing synapses by 4×. Restoring the intended drive helps the harder transfer tasks (P3, P3-H) and costs P2 retention, consistent with the 5C.8 attribution that AMPA drive, not NMDA, produced the 5C.7 P3-H gain.

## 6. Fresh 10-seed replication on seeds 2861–2870

| Condition | g_AMPA (nS) | Joint | Fgt | B60 | dAULC (pos/10) [95% CI] | low-budget dAULC (pos/10) [95% CI] | cosR | silent |
|---|---|---|---|---|---|---|---|---|
| P2_adex_nmdaOff_learned | 13.75 | 0.93 | 0.005 | 0.9325 | +0.0263 (6/10) [-0.0223, 0.0748] | +0.0358 (6/10) [-0.0329, 0.1046] | 0.9866 | 0.0008 |
| P2_minimal_na_nmdaOff_learned | 13.75 | 0.9375 | -0.01 | 0.93 | +0.0663 (9/10) [0.0245, 0.108] | +0.0783 (8/10) [0.0186, 0.1381] | 0.9846 | 0.0033 |
| P3_adex_nmdaOff_learned | 13.75 | 0.745 | -0.08 | 0.8325 | +0.1575 (9/10) [0.0503, 0.2647] | +0.1400 (8/10) [0.0242, 0.2558] | 0.8584 | 0.3292 |
| P3_minimal_na_nmdaOff_learned | 13.75 | 0.9213 | -0.0375 | 0.935 | +0.0581 (8/10) [0.0238, 0.0924] | +0.0875 (10/10) [0.0498, 0.1252] | 0.893 | 0.06 |
| P3H_adex_nmdaOff_learned | 13.75 | 0.62 | -0.01 | 0.6525 | +0.0575 (9/10) [0.0035, 0.1115] | +0.0575 (7/10) [0.0004, 0.1146] | 0.96 | 0.2525 |
| P3H_minimal_na_nmdaOff_learned | 13.75 | 0.7738 | 0.02 | 0.765 | +0.1237 (10/10) [0.0906, 0.1569] | +0.1658 (10/10) [0.1262, 0.2054] | 0.9485 | 0.0008 |
| P2_adex_nmdaOff_learned_noCons | 13.75 | 0.935 | 0.005 | 0.9425 | +0.0288 (5/10) [-0.0215, 0.079] | +0.0358 (6/10) [-0.034, 0.1057] | 0.9559 | 0.0008 |
| P2_minimal_na_nmdaOff_learned_noCons | 13.75 | 0.94 | -0.01 | 0.935 | +0.0675 (9/10) [0.0243, 0.1107] | +0.0783 (8/10) [0.0171, 0.1395] | 0.9543 | 0.0025 |

The noCons rows are the Gate 4 controls (routing_consolidation_mode = "none").

## 7. Revised gates G1–G6 (thresholds unchanged)

Gate 2 uses the P2 low-budget dAULC (budgets 6/12/30), as in 5C.3 and 5C.8. Gate 4 compares consolidated routing with the routing_consolidation_mode = "none" control (L2 routing-logit drift); cosine is cosR (routing after Task A vs after Task B).

### 7.1 Fresh 10 seeds (2861–2870), primary

| Gate | Threshold (unchanged) | Evidence | Status |
|---|---|---|---|
| **Gate 1** | P2 Joint ≥ 0.930, forgetting ≤ 0.030, Task B ≥ 0.70 | AdEx: Joint 0.930, Fgt +0.005, B60 0.9325. minimal_na: Joint 0.9375, Fgt −0.010, B60 0.930. | **Pass** (both; AdEx Joint exactly at 0.930) |
| **Gate 2** | P2 low-budget dAULC ≥ +0.020, ≥ 7/10 seeds, CI > 0 | AdEx: +0.0358, 6/10, CI [−0.0329, +0.1046]. minimal_na: +0.0783, 8/10, CI [+0.0186, +0.1381]. | AdEx **Fail** (6/10, CI includes 0); minimal_na **Pass** |
| **Gate 3** | P3-H dAULC ≥ +0.030, ≥ 7/10 seeds, Task B ≥ 0.920 | P3-H AdEx: +0.0575, 9/10, B60 0.6525. P3-H minimal_na: +0.1237, 10/10, B60 0.765. P3 AdEx: +0.1575, 9/10, B60 0.8325. P3 minimal_na: +0.0581, 8/10, B60 0.935. | P3-H AdEx **Fail**, P3-H minimal_na **Fail**, P3 AdEx **Fail** (Task B); P3 minimal_na **Pass** |
| **Gate 4** | ≥ 35% routing drift reduction, cosine ≥ 0.970 | AdEx: drift reduction 55.23% (L2 0.2841 vs 0.6346), cosR 0.9866. minimal_na: 50.82% (0.2959 vs 0.6017), cosR 0.9846. | **Pass** (both) |
| **Gate 5** | Inferred context within 0.050 of oracle | Oracle minus inferred Joint: P2 AdEx +0.010, P2 minimal_na −0.0025, P3-H AdEx −0.0087, P3-H minimal_na +0.005. | **Pass** (all four) |
| **Gate 6** | No NaN/Inf; CPU vs CUDA float64 ≤ 1e-9 plus spike and prediction agreement; exact default parity; green CI | No NaN/Inf. Scalar vs batched predictions match in all four cases (max weight diff 2.66e-10). CPU vs CUDA: predictions and spikes agree 20/20 in all four cases; voltage difference P2 AdEx 1.109e-09, P3-H AdEx 7.618e-08 (both > 1e-9); P2 minimal_na 1.478e-12 and P3-H minimal_na 3.229e-12 (within 1e-9). Corrected default equals the explicit single-division configuration; non-learned routing byte-identical to 8c83aac. CI is checked after push. | **Fail** under the unchanged strict 1e-9 tolerance for AdEx; minimal_na within tolerance. Spikes and predictions agree in all cases. |

### 7.2 Paired 5 seeds (2841–2845)

The unchanged gate requires ≥ 7/10 positive seeds. These five development seeds are reported descriptively: the positive count out of 5 is shown, and a paired-5 pass is marked only when all other criteria hold and all 5 seeds are positive. The fresh-10 results are the primary gate scores.

| Gate | AdEx | minimal_na |
|---|---|---|
| **Gate 1** (P2) | Fail: Joint 0.9225, Fgt +0.075, B60 0.94 | Fail: Joint 0.9175, Fgt +0.020, B60 0.935 |
| **Gate 2** (P2 low-budget) | Fail: −0.0083, 3/5, CI [−0.1365, +0.1199] | Fail: +0.0400, 3/5, CI [−0.0555, +0.1355] |
| **Gate 3** (P3-H) | Fail: dAULC +0.1250, 5/5, B60 0.725 | Fail: dAULC +0.1338, 5/5, B60 0.720 |
| **Gate 3** (P3) | Fail: dAULC +0.1350, 4/5, B60 0.865 | Pass on mean, seed count and Task B: dAULC +0.1212, 5/5, B60 0.960 |
| **Gate 4** (P2) | Pass: 58.92%, cosR 0.9771 | Pass: 50.36%, cosR 0.9746 |
| **Gate 5** | Not run on the paired-5 seeds | Not run on the paired-5 seeds |

Gate 1 differs between the two seed sets: both P2 conditions fail on 2841–2845 and pass on 2861–2870. The fresh-10 AdEx Joint of 0.930 sits exactly on the threshold.

### 7.3 Gate 6 details

| Case | AMPA nS/edge | NaN/Inf | scalar vs batched preds | scalar vs batched max weight diff | CPU vs CUDA trials | pred agree | spike agree | max dv_out (mV) | max weight diff | <= 1e-9 |
|---|---|---|---|---|---|---|---|---|---|---|
| P2_Cap7_PartialConflict_Reuse / adex | 13.75 | no | match (20 trials) | 3.109e-15 | 20 | 20/20 | 20/20 | 1.109e-09 | 2.220e-16 | no |
| P2_Cap7_PartialConflict_Reuse / minimal_na | 13.75 | no | match (20 trials) | 2.220e-16 | 20 | 20/20 | 20/20 | 1.478e-12 | 2.220e-16 | yes |
| P3H_Dev_L1 / adex | 13.75 | no | match (20 trials) | 2.662e-10 | 20 | 20/20 | 20/20 | 7.618e-08 | 1.427e-13 | no |
| P3H_Dev_L1 / minimal_na | 13.75 | no | match (20 trials) | 2.220e-16 | 20 | 20/20 | 20/20 | 3.229e-12 | 3.886e-16 | yes |

Seed 2861, learned routing, NMDA off, default profile, corrected 13.75 nS/edge. Each case runs 10 Task A plus 10 Task B training trials with learning on. CUDA was available (GPU free) and the comparison ran; nothing is deferred. Default parity: the corrected default learned-routing synapse equals the explicit single-division configuration (synapse_overrides g_bar_ampa_nS = 55.0) exactly, and non-learned routing is byte-identical to 8c83aac. The default path is intentionally different from 8c83aac for the affected learned-routing conditions.

**Observation:** CPU and CUDA agree 20/20 on spikes and 20/20 on predictions in all four cases. For AdEx the maximum voltage difference is 1.109e-9 (P2) and 7.618e-8 (P3-H), above the 1e-9 tolerance. minimal_na is within it (P2 1.478e-12, P3-H 3.229e-12). The tolerance is unchanged; any change to a gate is Damian's decision. A scan of the revalidation results and Gate 6 output found 0 non-finite values among 5732 numeric values.

**Did the AdEx exceedance exist before the fix?** AdEx already exceeded 1e-9 before this correction, but on a different protocol. The 5C.8 report at 8c83aac (Sections 2 and 11) states that CPU vs CUDA was not re-run in 5C.8; none of the 5C.8 WP1–WP5 result files contains a CUDA comparison. Because the 5C.8 default path was bit-identical to ce6540b, 5C.8 carried over the 5C.7 measurement: on P2, seed 831, learned routing at the old 3.4375 nS, the default AdEx control exceeded 1e-9 over the full 120 training trials (voltage 5.47e-04, routing 3.66e-09), while spike counts and predictions agreed 120/120. The first 6 trials of that 5C.7 check were within 1e-9 (5.68e-14). The historical record therefore does not contain the exact 20-trial seed-2861 comparison run here, on P2 or P3-H.

**Interpretation:** An AdEx CPU-vs-CUDA voltage exceedance is not new to this correction; it was recorded before the fix. In this run it appears within 20 trials. Whether the stronger corrected drive changes the size or onset of the difference cannot be determined from the historical data, because the protocols differ.

**Engineering hypothesis:** The difference is accumulated float64 rounding that differs between CPU and CUDA and grows on the AdEx exponential upstroke, as diagnosed in 5C.7. This was not re-tested here, and no numerical change was made.

## 8. Which earlier results remain valid as historical results

- Results produced at 8c83aac and earlier stay valid as historical records of the 3.4375 nS learned-routing default. Old commits remain reproducible by checking out that commit; no historical report or result file was edited.
- Earlier learned-routing default-profile, NMDA-off, fan-in-1 results listed in Section 4 are not the corrected baseline. They should not be compared directly with corrected runs except through the paired comparison in Section 5.
- Earlier results for unaffected conditions (non-learned routing, NMDA on, non-default profiles, fan-in > 1, AMPA-matched overrides, conventional baselines) remain valid as current results, because those code paths are unchanged.
- The 5C.8 AMPA-matched controls remain valid and are the reference the corrected default reproduces exactly.

## 9. Five questions

1. **Hypothesis:** The learned-routing default divided the AMPA budget by K twice, and correcting it makes the default equal to the 5C.8 AMPA-matched controls.
2. **Predictions:** Corrected paired-5 runs reproduce the AMPA-matched rows exactly; non-learned routing is unchanged; per-edge conductance is 55/K.
3. **Evidence:** Sections 1, 3 and 5. Exact match (0.0) for all six paired conditions; non-learned byte-identical; 13.75 nS per edge at K = 4.
4. **Baselines / ablations:** 5C.8 WP1 legacy rows; 5C.8 WP1 AMPA-matched controls; no-consolidation controls; non-learned routing reference.
5. **Maturity supported:** The correction itself is verified on development seeds. Capability gates remain mixed (Section 7); this is not a confirmation run.

## 10. Track A and Track B kept separate

**Track A — biological correspondence:** No biological claim is made or changed by this correction. The 55 nS budget and its division across dendrites are an engineering normalization.

**Track B — AI utility:**
- *Observation:* Correcting the drive improves P3 and P3-H transfer and lowers P2 retention on the paired seeds; on fresh seeds both P2 conditions meet Gate 1, P2 minimal_na meets Gate 2, and P3-H Task B stays at 0.6525–0.765.
- *Interpretation:* AMPA drive trades P2 retention against transfer on the harder tasks. It does not close the P3-H Task B gap to 0.920.
- *Engineering hypothesis:* The remaining P3-H Task B gap needs a mechanism other than synaptic drive, for example the dendrite-to-AIS temporal loss identified in 5C.8 WP2. Not tested here.

## 11. Negative findings preserved

- On paired seeds 2841–2845 both corrected P2 conditions fail Gate 1 (Joint 0.9225 and 0.9175), and P2 forgetting for AdEx rises to +0.075.
- P2 AdEx fails Gate 2 on fresh seeds (6/10 positive, CI includes 0).
- P3-H Task B remains far below 0.920 for both neuron models (0.6525 and 0.765 on fresh seeds).
- P3-H forgetting increases after the correction on paired seeds (AdEx −0.045 to +0.035; minimal_na −0.090 to +0.060).
- CPU vs CUDA float64 exceeds 1e-9 for the AdEx cases (Section 7.3), continuing the 5C.7 long-run AdEx finding.

## 12. Hashes

| File | SHA-256 |
|---|---|
| src/unified_neuron_synapse/network/phase5_transfer.py (before, 8c83aac) | eecd323cedb664466911cff3d84dd93ab879aaf95ede378576342de7ba8edb26 |
| src/unified_neuron_synapse/network/phase5_transfer.py | 1a2bd21dbb89390a8256aebf79e33829fcdebdb147251067f2705b73448a84bb |
| src/unified_neuron_synapse/network/phase5_transfer_batched.py | 478c8144c0c4a180d32218608c991033dad1c3e97d1d3b8dc3c98c3b1ed6b33b |
| src/unified_neuron_synapse/network/integrated_core.py | 192aa7255e632123f1c9ed764cb596e593e7619f218ce3568b0bfc78806cb548 |
| scripts/run_v080_ampa_normalization_revalidation.py | 0f45e06e3b268bf0104deafceb54eeb773ecfa4974ee7a7cfcd89d90d781c5d6 |
| tests/test_ampa_normalization_correction.py | 1fa9d813a8fafb74c2a8188022130993d7edb1e81f67ad26ae4fcb4714efdeca |
| tests/test_phase5c4_correction_reproducibility.py | 0f48c4dcee5e866066c0a93501a2528f4f1ef397246ad088c4408583c8ef1b2a |
| tests/test_phase5c5_eval_isolation.py | 2266229ced36b901199ac12c2a54c448db4676992eba79e5ce2bea1cf2154079 |
| docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json | b47fb4130b859abb67b62bdc6f863cd6bb8001a3514fb461cef1a2891b595b4c |
| docs/validation/V0_8_0_AMPA_NORMALIZATION_PER_SEED.json | f1de1d9ef53bbd6fc121859bb69a6be88e174991cbec9b9c171549f193dc139a |

The SHA-256 of this report is recorded in docs/validation/V0_8_0_AMPA_NORMALIZATION_SHA256_MANIFEST.json. The scientific results ledger (line 65) records the SHA-256 of that manifest.

## 13. Decision

Ledger decision: **Refine**, because the corrected default is verified and reproduces the AMPA-matched controls exactly, while several capability gates and the strict AdEx CPU-vs-CUDA check remain open. The correction is verified: the default now normalizes once, reproduces the AMPA-matched controls exactly, and leaves non-learned routing unchanged. Capability gates remain open: Gate 2 fails for P2 AdEx, Gate 3 fails for both P3-H models and P3 AdEx, and Gate 6 fails the strict 1e-9 CPU-vs-CUDA check for AdEx. Development only; seeds 901–910 stay locked.

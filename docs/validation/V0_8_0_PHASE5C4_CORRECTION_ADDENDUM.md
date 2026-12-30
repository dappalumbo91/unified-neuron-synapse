# Phase 5C.4 Correction Addendum: Canonical-Protocol Rerun

**Status:** correction record, development only. Not frozen, not tagged. Confirmation seeds 901-910 were not used. This addendum does not rewrite or delete commit dd65b9b, commit 110c3aa, the Phase 5C.4 report, the WP1-WP4 result files, or any earlier ledger entry.

Companion data: `docs/validation/V0_8_0_PHASE5C4_CORRECTION_RESULTS.json`. Runner: `scripts/run_v080_phase5c4_correction.py`. Regression tests: `tests/test_phase5c4_correction_reproducibility.py`.

## 1. The mismatch and how it entered Phase 5C.4

The Phase 5C.3 WP-B runner (`scripts/run_v080_phase5c3_wpb_consolidation.py`, lines 198-200) set `context_signature_mode="pair_focused"` and `context_infer_temp=0.05` for the context fast/slow configurations, including the selected candidate `B2_1_H_selective_tag_q50_p2`. The Phase 5C.4 P2 runner (`scripts/run_v080_phase5c4_wp3_p2_shared.py`) and the combined-architecture runner (`scripts/run_v080_phase5c4_wp4_interaction.py`) built their configurations from `build_phase5c2_configs` and never set these two fields, so they silently ran with the defaults `context_signature_mode="default"` and `context_infer_temp=0.15`.

A second, separate mismatch: the Phase 5C.3 full-plasticity variants set `weight_fast_clip=1.0`. The Phase 5C.4 full-plasticity variants (`H_FullPlast_SelTag`, `H_FullPlast_SelTag_dcaapM`, `H_SharedKB_FullPlast_SelTag`, `H_SharedKB_FullPlast_dcaapM`, and the WP4 full-plasticity common architectures) set `weight_ctx_full_plasticity=True` but left `weight_fast_clip` at its default of 0.5.

A third difference: the final evaluation order. The 5C.3 runner evaluates Task B with oracle context, then Task A with inferred context, then Task A with oracle context. The 5C.4 WP3 runner evaluated Task A with inferred context first, then Task A oracle, then Task B oracle. See section 3.

## 2. Original claims affected and claims still valid

Affected (produced under the mismatched settings; superseded by the corrected numbers below):

- All WP3 P2 results: B2_1, the SharedKB variants, the full-plasticity variants, and the P2 controls.
- The WP3 Gate 1 statement that 15-seed B2_1 forgetting is +0.0333 (exceeds 0.030) and that FullPlast+SelTag+dcaap_m is +0.0300.
- The WP3 statement that shared knowledge raises P2 transfer at the cost of retention (direction rechecked below).
- All WP4 common-architecture P3-H results, and the WP4 P2 cross-references taken from WP3.

Still valid:

- WP1 dendrite-to-output information-path findings (section 6).
- WP2 routing x dendrite x readout matrix, including the conventional-readout comparator and the original P3 replication (section 6).
- Gate 3 remains open regardless: no online P3-H candidate reaches Task B >= 0.920.
- The seed inventory for 821-825 (`docs/validation/V0_8_0_PHASE5C4_SEED_INVENTORY.md`) is unchanged.

## 3. Cause of the single-seed-versus-batch discrepancy

The reported difference was old-10 B2_1 forgetting 0.010 in the original 5C.3 run versus 0.0075 for those same seeds inside the 15-seed 5C.4 batch.

Batch composition is not the cause. Under the same code, configuration and evaluation order, B2_1 gives identical per-seed results run alone, in the original 10-seed batch, and in the 15-seed batch. In the canonical rerun, each of the 15 seeds run alone matches the 15-seed batch exactly (maximum absolute difference 0.0), and the old-10 batch matches the 15-seed batch exactly.

The cause is the final evaluation order. The inferred `context_state` is an exponential moving average that carries over from one `evaluate_trials_batch` call to the next, so an earlier evaluation changes the context state seen by a later one. Only seed 803 changed: its Task A accuracy after Task B was **0.925 in the 5C.3 order and 0.950 in the 5C.4 order**. That single seed moves the old-10 mean forgetting from 0.010 to 0.0075. Per-seed dAULC is identical under both orders, because the Task B learning curve is measured before these final evaluations.

**Open protocol issue.** This evaluation-order sensitivity is documented here and in `test_evaluation_order_changes_task_a_after_b_for_seed_803`. The evaluation code was not changed to reset the context state between evaluation calls, because that would be a protocol change, and Damian decides it. The canonical protocol for this correction is the 5C.3 order.

The larger gap between the published 5C.4 P2 numbers and the 5C.3 numbers is the context-setting mismatch, plus `weight_fast_clip` for the full-plasticity variants.

## 4. Canonical configuration, seeds, code revision and environment

- Context signature: `pair_focused`. Context-inference temperature: `0.05`. Both set explicitly on every rerun configuration.
- Evaluation order: 5C.3 order (A_pre inferred -> consolidate -> Task B budgets inferred -> B60 oracle -> A_post inferred -> A_post oracle).
- Full-plasticity variants: `weight_fast_clip=1.0`, as in 5C.3.
- Candidate: `B2_1_H_selective_tag_q50_p2`.
- Development seeds: 801-805, 811-815, 821-825 for P2. WP4 combined architectures: 821-825, as in the original WP4. Seeds 901-910 locked and not used.
- Code revision: base 110c3aa91565946a975c61eb7fcc73abc3536398. The correction adds a runner, tests, this addendum and the JSON; it does not change `src/`.
- Environment: Python 3.14.4 (tags/v3.14.4:23116f9, Apr  7 2026, 14:10:54) [MSC v.1944 64 bit (AMD64)]; torch 2.11.0+cu128; numpy 2.4.3; Windows-11-10.0.26300-SP0; backend cpu_float64; 1 torch thread per worker.

Declared configurations (every rerun config is recorded in the JSON under `declared_config`):

| Config | Group | signature | temp | weight_fast_clip | full plasticity | shared KB | dcaap_m | staged routing | consolidation |
|---|---|---|---|---|---|---|---|---|---|
| B2_1_H_selective_tag_q50_p2 | P2 | pair_focused | 0.05 | 0.5 | False | False | False | 0 | stc_ctx_fast_slow |
| H_routing_only | P2 | pair_focused | 0.05 | 0.5 | False | False | False | 0 | none |
| H_WC_CtxFastSlow_existing | P2 | pair_focused | 0.05 | 0.5 | False | False | False | 0 | stc_ctx_fast_slow |
| H_FullPlast_SelTag | P2 | pair_focused | 0.05 | 1.0 | True | False | False | 0 | stc_ctx_fast_slow |
| H_FullPlast_SelTag_dcaapM | P2 | pair_focused | 0.05 | 1.0 | True | False | True | 0 | stc_ctx_fast_slow |
| H_SharedKB_SelTag | P2 | pair_focused | 0.05 | 0.5 | False | True | False | 0 | stc_ctx_fast_slow |
| H_SharedKB_FullPlast_SelTag | P2 | pair_focused | 0.05 | 1.0 | True | True | False | 0 | stc_ctx_fast_slow |
| H_SharedKB_SelTag_dcaapM | P2 | pair_focused | 0.05 | 0.5 | False | True | True | 0 | stc_ctx_fast_slow |
| H_SharedKB_FullPlast_dcaapM | P2 | pair_focused | 0.05 | 1.0 | True | True | True | 0 | stc_ctx_fast_slow |
| G_routing_only | P2 | pair_focused | 0.05 | 0.5 | False | False | False | 0 | none |
| G_WeightOnly_CtxFS | P2 | pair_focused | 0.05 | 0.5 | False | False | False | 0 | stc_ctx_fast_slow |
| H_WC_FastSlow_nonctx | P2 | pair_focused | 0.05 | 0.4 | False | False | False | 0 | stc_fast_slow |
| Common_G_dcaapM_ref | P3H | pair_focused | 0.05 | 0.5 | False | False | True | 0 | none |
| Common_B2_1_SelTag_static | P3H | pair_focused | 0.05 | 0.5 | False | False | False | 0 | stc_ctx_fast_slow |
| Common_B2_1_SelTag_dcaapM | P3H | pair_focused | 0.05 | 0.5 | False | False | True | 0 | stc_ctx_fast_slow |
| Common_FullPlast_SelTag_dcaapM | P3H | pair_focused | 0.05 | 1.0 | True | False | True | 0 | stc_ctx_fast_slow |
| Common_SharedKB_SelTag_static | P3H | pair_focused | 0.05 | 0.5 | False | True | False | 0 | stc_ctx_fast_slow |
| Common_SharedKB_SelTag_dcaapM | P3H | pair_focused | 0.05 | 0.5 | False | True | True | 0 | stc_ctx_fast_slow |
| Common_SharedKB_FullPlast_dcaapM | P3H | pair_focused | 0.05 | 1.0 | True | True | True | 0 | stc_ctx_fast_slow |
| Common_SharedKB_FullPlast_dcaapM_st30 | P3H | pair_focused | 0.05 | 1.0 | True | True | True | 30 | stc_ctx_fast_slow |

Intentional control difference: `H_WC_FastSlow_nonctx` uses non-context fast/slow consolidation (`stc_fast_slow`) with `weight_fast_clip=0.4`, as in its own definition. It is a control, not a silent fallback. All other non-full-plasticity configs keep `weight_fast_clip=0.5`, which is also what 5C.3 used for them.

## 5. Corrected results

### 5.1 P2 aggregate, 15 development seeds, published 5C.4 versus corrected

| Config | Published J | Corrected J | Published Fgt | Corrected Fgt | Corrected Fgt sd | Corrected Fgt 95% CI | Seeds Fgt > 0.030 | Corrected B60 | Published dAULC | Corrected dAULC | Corrected dAULC 95% CI | Positive seeds | Negative seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2_1_H_selective_tag_q50_p2 | 0.9425 | 0.9492 | +0.0333 | +0.0300 | 0.0445 | [+0.0053, +0.0547] | 6/15 | 0.9617 | +0.0612 | +0.0617 | [+0.0315, +0.0918] | 13/15 | 2 |
| H_routing_only | 0.9267 | 0.9300 | +0.0817 | +0.0717 | 0.0462 | [+0.0461, +0.0972] | 12/15 | 0.9650 | +0.1058 | +0.0783 | [+0.0451, +0.1115] | 14/15 | 1 |
| H_WC_CtxFastSlow_existing | 0.9317 | 0.9417 | +0.0167 | +0.0267 | 0.0334 | [+0.0082, +0.0451] | 4/15 | 0.9433 | +0.0267 | +0.0446 | [+0.0077, +0.0815] | 12/15 | 3 |
| H_FullPlast_SelTag | 0.9358 | 0.9483 | +0.0433 | +0.0317 | 0.0417 | [+0.0086, +0.0548] | 6/15 | 0.9617 | +0.0658 | +0.0688 | [+0.0365, +0.1010] | 14/15 | 1 |
| H_FullPlast_SelTag_dcaapM | 0.9458 | 0.9542 | +0.0300 | +0.0233 | 0.0458 | [-0.0020, +0.0487] | 6/15 | 0.9717 | +0.0517 | +0.0583 | [+0.0201, +0.0966] | 11/15 | 4 |
| H_SharedKB_SelTag | 0.9308 | 0.9317 | +0.0650 | +0.0633 | 0.0597 | [+0.0303, +0.0964] | 10/15 | 0.9600 | +0.0825 | +0.0625 | [+0.0288, +0.0962] | 13/15 | 2 |
| H_SharedKB_FullPlast_SelTag | 0.9267 | 0.9250 | +0.0650 | +0.0750 | 0.0582 | [+0.0427, +0.1073] | 11/15 | 0.9583 | +0.0833 | +0.0675 | [+0.0332, +0.1018] | 14/15 | 1 |
| H_SharedKB_SelTag_dcaapM | 0.9325 | 0.9358 | +0.0533 | +0.0550 | 0.0455 | [+0.0298, +0.0802] | 10/15 | 0.9667 | +0.0596 | +0.0500 | [+0.0041, +0.0959] | 9/15 | 6 |
| H_SharedKB_FullPlast_dcaapM | 0.9333 | 0.9350 | +0.0483 | +0.0567 | 0.0495 | [+0.0292, +0.0841] | 11/15 | 0.9667 | +0.0617 | +0.0554 | [+0.0116, +0.0992] | 10/15 | 5 |
| G_routing_only | 0.9292 | 0.9317 | +0.0817 | +0.0783 | 0.0490 | [+0.0512, +0.1055] | 11/15 | 0.9750 | +0.0883 | +0.0754 | [+0.0379, +0.1129] | 13/15 | 1 |
| G_WeightOnly_CtxFS | 0.8983 | 0.9392 | +0.0233 | +0.0283 | 0.0604 | [-0.0051, +0.0618] | 6/15 | 0.9400 | -0.0112 | +0.0442 | [+0.0027, +0.0856] | 10/15 | 5 |
| H_WC_FastSlow_nonctx | 0.9325 | 0.9325 | +0.0167 | +0.0167 | 0.0309 | [-0.0004, +0.0338] | 4/15 | 0.9150 | +0.0500 | +0.0308 | [-0.0092, +0.0709] | 9/15 | 5 |

### 5.2 P2 subsets, low-budget transfer and context inference (corrected)

| Config | Old-10 Fgt | Fresh 821-825 Fgt | Fresh dAULC [95% CI] | Fresh positive | Low-budget dAULC [95% CI] | Low-budget positive | Inference gap A | Inference gap B | Ctx-ID acc A_post | Ctx-ID acc B60 |
|---|---|---|---|---|---|---|---|---|---|---|
| B2_1_H_selective_tag_q50_p2 | +0.0100 | +0.0700 | +0.0575 [-0.0137, +0.1287] | 4/5 | +0.0833 [+0.0470, +0.1197] | 13/15 | +0.0133 | +0.0017 | 0.880 | 1.000 |
| H_routing_only | +0.0575 | +0.1000 | +0.0875 [+0.0170, +0.1580] | 5/5 | +0.1044 [+0.0628, +0.1460] | 14/15 | +0.0017 | -0.0033 | 0.880 | 1.000 |
| H_WC_CtxFastSlow_existing | +0.0150 | +0.0500 | +0.0500 [-0.0211, +0.1211] | 4/5 | +0.0667 [+0.0239, +0.1094] | 12/15 | +0.0100 | +0.0050 | 0.880 | 1.000 |
| H_FullPlast_SelTag | +0.0175 | +0.0600 | +0.0800 [+0.0176, +0.1424] | 5/5 | +0.0928 [+0.0537, +0.1319] | 14/15 | +0.0133 | -0.0017 | 0.880 | 1.000 |
| H_FullPlast_SelTag_dcaapM | +0.0125 | +0.0450 | +0.0650 [-0.0351, +0.1651] | 3/5 | +0.0767 [+0.0267, +0.1267] | 10/15 | +0.0100 | +0.0017 | 0.880 | 1.000 |
| H_SharedKB_SelTag | +0.0425 | +0.1050 | +0.0487 [-0.0241, +0.1216] | 4/5 | +0.0850 [+0.0427, +0.1273] | 13/15 | +0.0000 | -0.0017 | 0.880 | 1.000 |
| H_SharedKB_FullPlast_SelTag | +0.0575 | +0.1100 | +0.0737 [+0.0021, +0.1454] | 5/5 | +0.0922 [+0.0486, +0.1359] | 14/15 | +0.0033 | +0.0000 | 0.880 | 1.000 |
| H_SharedKB_SelTag_dcaapM | +0.0550 | +0.0550 | +0.0612 [-0.0409, +0.1634] | 3/5 | +0.0672 [+0.0085, +0.1260] | 9/15 | +0.0133 | -0.0017 | 0.880 | 1.000 |
| H_SharedKB_FullPlast_dcaapM | +0.0550 | +0.0600 | +0.0638 [-0.0420, +0.1695] | 3/5 | +0.0744 [+0.0183, +0.1306] | 10/15 | +0.0033 | +0.0033 | 0.880 | 1.000 |
| G_routing_only | +0.0625 | +0.1100 | +0.0975 [+0.0291, +0.1659] | 5/5 | +0.0978 [+0.0529, +0.1427] | 13/15 | +0.0067 | +0.0000 | 0.880 | 1.000 |
| G_WeightOnly_CtxFS | +0.0075 | +0.0700 | +0.0675 [-0.0188, +0.1538] | 4/5 | +0.0678 [+0.0201, +0.1154] | 12/15 | +0.0050 | +0.0067 | 0.880 | 1.000 |
| H_WC_FastSlow_nonctx | +0.0125 | +0.0250 | +0.0362 [-0.0362, +0.1087] | 3/5 | +0.0578 [+0.0132, +0.1024] | 11/15 | +0.0017 | +0.0033 | 0.880 | 1.000 |

### 5.3 Combined architectures on P3-H, seeds 821-825, published versus corrected

| Config | Published A_post | Corrected A_post | Published B60 | Corrected B60 | Published Joint | Corrected Joint | Published dAULC | Corrected dAULC | Corrected dAULC 95% CI | Positive | Ctx-ID acc B60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Common_G_dcaapM_ref | 0.6250 | 0.6050 | 0.6850 | 0.7000 | 0.6550 | 0.6525 | +0.0388 | +0.0488 | [-0.0081, +0.1056] | 4/5 | 0.990 |
| Common_B2_1_SelTag_static | 0.6250 | 0.6050 | 0.6750 | 0.7000 | 0.6500 | 0.6525 | +0.0425 | +0.0487 | [-0.0336, +0.1311] | 3/5 | 0.990 |
| Common_B2_1_SelTag_dcaapM | 0.5800 | 0.5850 | 0.6650 | 0.6650 | 0.6225 | 0.6250 | +0.0338 | +0.0500 | [-0.0319, +0.1319] | 4/5 | 0.990 |
| Common_FullPlast_SelTag_dcaapM | 0.5800 | 0.6000 | 0.6500 | 0.6550 | 0.6150 | 0.6275 | +0.0450 | +0.0463 | [-0.0165, +0.1090] | 4/5 | 0.990 |
| Common_SharedKB_SelTag_static | 0.6200 | 0.5900 | 0.6850 | 0.7000 | 0.6525 | 0.6450 | +0.0513 | +0.0637 | [+0.0038, +0.1237] | 5/5 | 0.990 |
| Common_SharedKB_SelTag_dcaapM | 0.5600 | 0.5600 | 0.6700 | 0.6900 | 0.6150 | 0.6250 | +0.0350 | +0.0563 | [-0.0196, +0.1321] | 4/5 | 0.990 |
| Common_SharedKB_FullPlast_dcaapM | 0.5700 | 0.5650 | 0.6600 | 0.6650 | 0.6150 | 0.6150 | +0.0425 | +0.0450 | [-0.0236, +0.1136] | 4/5 | 0.990 |
| Common_SharedKB_FullPlast_dcaapM_st30 | 0.5400 | 0.5750 | 0.6200 | 0.6050 | 0.5800 | 0.5900 | +0.0313 | +0.0225 | [-0.0512, +0.0962] | 4/5 | 0.990 |

### 5.4 Per-seed results (corrected, including negative seeds)

#### B2_1_H_selective_tag_q50_p2 (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 1.0000 | -0.0250 | 1.0000 | 1.0000 | +0.0687 | +0.0917 | +0.0000 | +0.0000 |
| 802 | 0.9750 | 0.9500 | +0.0250 | 1.0000 | 0.9750 | +0.1000 | +0.1000 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.9250 | +0.0500 | 0.9750 | 0.9500 | +0.0375 | +0.0500 | +0.0250 | +0.0000 |
| 804 | 0.9500 | 0.9250 | +0.0250 | 0.8750 | 0.9000 | +0.0062 | +0.0417 | +0.0250 | +0.0250 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0812 | +0.1083 | +0.0000 | +0.0000 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9250 | 0.9250 | +0.0312 | +0.0500 | +0.0000 | +0.0000 |
| 812 | 0.9750 | 0.9250 | +0.0500 | 0.9750 | 0.9500 | +0.1625 | +0.2167 | +0.0250 | +0.0000 |
| 813 | 0.9500 | 0.9750 | -0.0250 | 0.9500 | 0.9625 | -0.0250 | -0.0167 | +0.0000 | +0.0000 |
| 814 | 0.9500 | 0.9500 | +0.0000 | 0.9750 | 0.9625 | +0.1250 | +0.1583 | +0.0000 | +0.0000 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 1.0000 | 0.9750 | +0.0500 | +0.0667 | +0.0250 | +0.0000 |
| 821 | 0.9750 | 0.9250 | +0.0500 | 0.9500 | 0.9375 | +0.0312 | +0.0500 | +0.0000 | +0.0000 |
| 822 | 1.0000 | 0.9000 | +0.1000 | 0.9500 | 0.9250 | +0.0938 | +0.1417 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.9000 | +0.1000 | 1.0000 | 0.9500 | +0.0312 | +0.0250 | +0.0250 | +0.0000 |
| 824 | 0.9500 | 0.8500 | +0.1000 | 0.9750 | 0.9125 | -0.0062 | +0.0000 | +0.0250 | +0.0000 |
| 825 | 0.9500 | 0.9500 | +0.0000 | 0.8750 | 0.9125 | +0.1375 | +0.1667 | +0.0000 | +0.0000 |
all15: {"Joint": 0.9492, "A_pre": 0.9667, "A_post": 0.9367, "Fgt": 0.03, "Fgt_sd": 0.0445, "Fgt_ci95": [0.0053, 0.0547], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 6, "B60": 0.9617, "dAULC": 0.0617, "dAULC_sd": 0.0545, "dAULC_ci95": [0.0315, 0.0918], "dAULC_pos": "13/15", "dAULC_neg": 2, "low_budget_dAULC": 0.0833, "low_budget_ci95": [0.047, 0.1197], "low_budget_pos": "13/15", "infGap_A": 0.0133, "infGap_B": 0.0017, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.96, "A_pre": 0.9625, "A_post": 0.9525, "Fgt": 0.01, "Fgt_sd": 0.0293, "Fgt_ci95": [-0.011, 0.031], "Fgt_max": 0.05, "seeds_Fgt_gt_0.030": 2, "B60": 0.9675, "dAULC": 0.0637, "dAULC_sd": 0.056, "dAULC_ci95": [0.0237, 0.1038], "dAULC_pos": "9/10", "dAULC_neg": 1, "low_budget_dAULC": 0.0867, "low_budget_ci95": [0.0399, 0.1335], "low_budget_pos": "9/10", "infGap_A": 0.0125, "infGap_B": 0.0025, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.9275, "A_pre": 0.975, "A_post": 0.905, "Fgt": 0.07, "Fgt_sd": 0.0447, "Fgt_ci95": [0.0145, 0.1255], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 4, "B60": 0.95, "dAULC": 0.0575, "dAULC_sd": 0.0574, "dAULC_ci95": [-0.0137, 0.1287], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0767, "low_budget_ci95": [-0.0145, 0.1679], "low_budget_pos": "4/5", "infGap_A": 0.015, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_routing_only (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9000 | +0.0750 | 1.0000 | 0.9500 | +0.0625 | +0.0833 | +0.0250 | +0.0000 |
| 802 | 0.9750 | 0.9000 | +0.0750 | 1.0000 | 0.9500 | +0.1250 | +0.1333 | +0.0000 | +0.0000 |
| 803 | 0.9750 | 0.8750 | +0.1000 | 0.9500 | 0.9125 | +0.0625 | +0.0917 | +0.0000 | +0.0000 |
| 804 | 0.9500 | 0.8750 | +0.0750 | 0.9000 | 0.8875 | +0.0375 | +0.0750 | +0.0000 | -0.0250 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0750 | +0.1000 | +0.0000 | -0.0250 |
| 811 | 0.9500 | 0.8750 | +0.0750 | 0.9250 | 0.9000 | +0.0312 | +0.0500 | +0.0500 | -0.0250 |
| 812 | 0.9750 | 0.8750 | +0.1000 | 0.9500 | 0.9125 | +0.1875 | +0.2583 | -0.0250 | +0.0250 |
| 813 | 0.9500 | 0.8750 | +0.0750 | 0.9750 | 0.9250 | -0.0375 | -0.0417 | -0.0250 | +0.0000 |
| 814 | 0.9500 | 0.9500 | +0.0000 | 0.9750 | 0.9625 | +0.1438 | +0.1833 | +0.0000 | +0.0000 |
| 815 | 0.9250 | 0.9250 | +0.0000 | 1.0000 | 0.9625 | +0.0500 | +0.0667 | +0.0250 | +0.0000 |
| 821 | 0.9750 | 0.9250 | +0.0500 | 0.9750 | 0.9500 | +0.0500 | +0.0667 | +0.0000 | -0.0250 |
| 822 | 1.0000 | 0.8250 | +0.1750 | 0.9500 | 0.8875 | +0.1250 | +0.1833 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.9000 | +0.1000 | 1.0000 | 0.9500 | +0.0562 | +0.0583 | -0.0250 | +0.0000 |
| 824 | 0.9500 | 0.8500 | +0.1000 | 0.9750 | 0.9125 | +0.0375 | +0.0583 | -0.0250 | +0.0000 |
| 825 | 0.9500 | 0.8750 | +0.0750 | 0.9000 | 0.8875 | +0.1688 | +0.2000 | +0.0000 | +0.0250 |
all15: {"Joint": 0.93, "A_pre": 0.9667, "A_post": 0.895, "Fgt": 0.0717, "Fgt_sd": 0.0462, "Fgt_ci95": [0.0461, 0.0972], "Fgt_max": 0.175, "seeds_Fgt_gt_0.030": 12, "B60": 0.965, "dAULC": 0.0783, "dAULC_sd": 0.0599, "dAULC_ci95": [0.0451, 0.1115], "dAULC_pos": "14/15", "dAULC_neg": 1, "low_budget_dAULC": 0.1044, "low_budget_ci95": [0.0628, 0.146], "low_budget_pos": "14/15", "infGap_A": 0.0017, "infGap_B": -0.0033, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9363, "A_pre": 0.9625, "A_post": 0.905, "Fgt": 0.0575, "Fgt_sd": 0.0409, "Fgt_ci95": [0.0282, 0.0868], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 7, "B60": 0.9675, "dAULC": 0.0738, "dAULC_sd": 0.0639, "dAULC_ci95": [0.028, 0.1195], "dAULC_pos": "9/10", "dAULC_neg": 1, "low_budget_dAULC": 0.1, "low_budget_ci95": [0.0427, 0.1573], "low_budget_pos": "9/10", "infGap_A": 0.005, "infGap_B": -0.005, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.9175, "A_pre": 0.975, "A_post": 0.875, "Fgt": 0.1, "Fgt_sd": 0.0468, "Fgt_ci95": [0.0419, 0.1581], "Fgt_max": 0.175, "seeds_Fgt_gt_0.030": 5, "B60": 0.96, "dAULC": 0.0875, "dAULC_sd": 0.0568, "dAULC_ci95": [0.017, 0.158], "dAULC_pos": "5/5", "dAULC_neg": 0, "low_budget_dAULC": 0.1133, "low_budget_ci95": [0.0241, 0.2025], "low_budget_pos": "5/5", "infGap_A": -0.005, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_WC_CtxFastSlow_existing (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9500 | +0.0250 | 1.0000 | 0.9750 | +0.0750 | +0.1000 | +0.0250 | +0.0000 |
| 802 | 0.9750 | 0.9500 | +0.0250 | 1.0000 | 0.9750 | +0.1000 | +0.1000 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.9750 | +0.0000 | 0.9750 | 0.9750 | +0.0062 | +0.0083 | +0.0000 | +0.0000 |
| 804 | 0.9500 | 0.9250 | +0.0250 | 0.8500 | 0.8875 | -0.0500 | -0.0250 | +0.0250 | +0.0250 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 0.9750 | 0.9875 | +0.0687 | +0.1000 | +0.0000 | -0.0250 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9250 | 0.9250 | +0.0063 | +0.0167 | +0.0250 | +0.0000 |
| 812 | 0.9750 | 0.9000 | +0.0750 | 0.9500 | 0.9250 | +0.1687 | +0.2333 | +0.0250 | +0.0000 |
| 813 | 0.9500 | 0.9500 | +0.0000 | 0.8750 | 0.9125 | -0.0750 | -0.0583 | -0.0250 | +0.0250 |
| 814 | 0.9500 | 0.9500 | +0.0000 | 0.9750 | 0.9625 | +0.0938 | +0.1167 | +0.0000 | +0.0000 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 0.9500 | 0.9500 | +0.0250 | +0.0500 | +0.0250 | +0.0250 |
| 821 | 0.9750 | 0.9000 | +0.0750 | 0.9250 | 0.9125 | +0.0437 | +0.0750 | -0.0250 | +0.0000 |
| 822 | 1.0000 | 0.9250 | +0.0750 | 0.9500 | 0.9375 | +0.0875 | +0.1333 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.9750 | +0.0250 | 0.9750 | 0.9750 | +0.0312 | +0.0333 | +0.0000 | +0.0000 |
| 824 | 0.9500 | 0.8750 | +0.0750 | 0.9500 | 0.9125 | -0.0312 | -0.0250 | +0.0250 | +0.0250 |
| 825 | 0.9500 | 0.9500 | +0.0000 | 0.8750 | 0.9125 | +0.1188 | +0.1417 | +0.0000 | +0.0000 |
all15: {"Joint": 0.9417, "A_pre": 0.9667, "A_post": 0.94, "Fgt": 0.0267, "Fgt_sd": 0.0334, "Fgt_ci95": [0.0082, 0.0451], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 4, "B60": 0.9433, "dAULC": 0.0446, "dAULC_sd": 0.0667, "dAULC_ci95": [0.0077, 0.0815], "dAULC_pos": "12/15", "dAULC_neg": 3, "low_budget_dAULC": 0.0667, "low_budget_ci95": [0.0239, 0.1094], "low_budget_pos": "12/15", "infGap_A": 0.01, "infGap_B": 0.005, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9475, "A_pre": 0.9625, "A_post": 0.9475, "Fgt": 0.015, "Fgt_sd": 0.0269, "Fgt_ci95": [-0.0042, 0.0342], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 1, "B60": 0.9475, "dAULC": 0.0419, "dAULC_sd": 0.0737, "dAULC_ci95": [-0.0109, 0.0946], "dAULC_pos": "8/10", "dAULC_neg": 2, "low_budget_dAULC": 0.0642, "low_budget_ci95": [0.004, 0.1244], "low_budget_pos": "8/10", "infGap_A": 0.0125, "infGap_B": 0.005, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.93, "A_pre": 0.975, "A_post": 0.925, "Fgt": 0.05, "Fgt_sd": 0.0354, "Fgt_ci95": [0.0061, 0.0939], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 3, "B60": 0.935, "dAULC": 0.05, "dAULC_sd": 0.0573, "dAULC_ci95": [-0.0211, 0.1211], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0717, "low_budget_ci95": [-0.0151, 0.1584], "low_budget_pos": "4/5", "infGap_A": 0.005, "infGap_B": 0.005, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_FullPlast_SelTag (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9750 | +0.0000 | 1.0000 | 0.9875 | +0.0563 | +0.0750 | +0.0250 | +0.0000 |
| 802 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | +0.1250 | +0.1333 | +0.0500 | +0.0000 |
| 803 | 0.9750 | 0.9500 | +0.0250 | 0.9750 | 0.9625 | +0.0500 | +0.0667 | +0.0000 | +0.0000 |
| 804 | 0.9500 | 0.9000 | +0.0500 | 0.8750 | 0.8875 | +0.0062 | +0.0417 | +0.0250 | +0.0000 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0750 | +0.1000 | +0.0000 | +0.0000 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9250 | 0.9250 | +0.0250 | +0.0417 | +0.0250 | -0.0250 |
| 812 | 0.9750 | 0.9000 | +0.0750 | 0.9500 | 0.9250 | +0.1625 | +0.2250 | +0.0500 | +0.0000 |
| 813 | 0.9500 | 0.9750 | -0.0250 | 0.9500 | 0.9625 | -0.0500 | -0.0500 | +0.0000 | +0.0000 |
| 814 | 0.9500 | 0.9500 | +0.0000 | 0.9750 | 0.9625 | +0.1313 | +0.1667 | +0.0000 | +0.0000 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 1.0000 | 0.9750 | +0.0500 | +0.0667 | +0.0250 | +0.0000 |
| 821 | 0.9750 | 0.9500 | +0.0250 | 0.9750 | 0.9625 | +0.0500 | +0.0667 | -0.0250 | -0.0250 |
| 822 | 1.0000 | 0.9000 | +0.1000 | 0.9500 | 0.9250 | +0.1062 | +0.1583 | +0.0500 | +0.0000 |
| 823 | 1.0000 | 0.9000 | +0.1000 | 1.0000 | 0.9500 | +0.0500 | +0.0500 | -0.0250 | +0.0000 |
| 824 | 0.9500 | 0.8750 | +0.0750 | 0.9750 | 0.9250 | +0.0375 | +0.0583 | +0.0000 | +0.0000 |
| 825 | 0.9500 | 0.9500 | +0.0000 | 0.8750 | 0.9125 | +0.1562 | +0.1917 | +0.0000 | +0.0250 |
all15: {"Joint": 0.9483, "A_pre": 0.9667, "A_post": 0.935, "Fgt": 0.0317, "Fgt_sd": 0.0417, "Fgt_ci95": [0.0086, 0.0548], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 6, "B60": 0.9617, "dAULC": 0.0688, "dAULC_sd": 0.0582, "dAULC_ci95": [0.0365, 0.101], "dAULC_pos": "14/15", "dAULC_neg": 1, "low_budget_dAULC": 0.0928, "low_budget_ci95": [0.0537, 0.1319], "low_budget_pos": "14/15", "infGap_A": 0.0133, "infGap_B": -0.0017, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.955, "A_pre": 0.9625, "A_post": 0.945, "Fgt": 0.0175, "Fgt_sd": 0.0334, "Fgt_ci95": [-0.0064, 0.0414], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 3, "B60": 0.965, "dAULC": 0.0631, "dAULC_sd": 0.0636, "dAULC_ci95": [0.0177, 0.1086], "dAULC_pos": "9/10", "dAULC_neg": 1, "low_budget_dAULC": 0.0867, "low_budget_ci95": [0.0325, 0.1408], "low_budget_pos": "9/10", "infGap_A": 0.02, "infGap_B": -0.0025, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.935, "A_pre": 0.975, "A_post": 0.915, "Fgt": 0.06, "Fgt_sd": 0.0454, "Fgt_ci95": [0.0036, 0.1164], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 3, "B60": 0.955, "dAULC": 0.08, "dAULC_sd": 0.0503, "dAULC_ci95": [0.0176, 0.1424], "dAULC_pos": "5/5", "dAULC_neg": 0, "low_budget_dAULC": 0.105, "low_budget_ci95": [0.024, 0.186], "low_budget_pos": "5/5", "infGap_A": 0.0, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_FullPlast_SelTag_dcaapM (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 1.0000 | 0.9750 | +0.0250 | 1.0000 | 0.9875 | +0.0562 | +0.0750 | +0.0250 | +0.0000 |
| 802 | 0.9000 | 0.9750 | -0.0750 | 1.0000 | 0.9875 | +0.0125 | +0.0000 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.9000 | +0.0750 | 0.9750 | 0.9375 | +0.0062 | +0.0083 | +0.0500 | +0.0000 |
| 804 | 0.9500 | 0.8750 | +0.0750 | 1.0000 | 0.9375 | +0.1000 | +0.1333 | +0.0500 | -0.0250 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 0.9750 | 0.9875 | +0.1125 | +0.1500 | +0.0000 | +0.0000 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9750 | 0.9500 | -0.0125 | -0.0167 | +0.0250 | +0.0000 |
| 812 | 1.0000 | 0.9500 | +0.0500 | 0.9750 | 0.9625 | +0.1812 | +0.2250 | +0.0000 | +0.0000 |
| 813 | 0.9500 | 0.9750 | -0.0250 | 0.9500 | 0.9625 | -0.0375 | -0.0417 | -0.0250 | +0.0250 |
| 814 | 0.9750 | 0.9750 | +0.0000 | 0.9750 | 0.9750 | +0.0938 | +0.1250 | -0.0250 | +0.0000 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 1.0000 | 0.9750 | +0.0375 | +0.0500 | -0.0250 | +0.0000 |
| 821 | 0.9250 | 0.9000 | +0.0250 | 0.9750 | 0.9375 | +0.1000 | +0.1333 | +0.0250 | +0.0000 |
| 822 | 0.9750 | 0.8750 | +0.1000 | 0.9500 | 0.9125 | +0.1562 | +0.2083 | +0.0500 | +0.0250 |
| 823 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | -0.0000 | -0.0083 | +0.0000 | +0.0000 |
| 824 | 0.9500 | 0.9000 | +0.0500 | 0.9750 | 0.9375 | -0.0375 | -0.0417 | +0.0000 | +0.0000 |
| 825 | 0.9500 | 0.9500 | +0.0000 | 0.8500 | 0.9000 | +0.1063 | +0.1500 | -0.0250 | +0.0000 |
all15: {"Joint": 0.9542, "A_pre": 0.96, "A_post": 0.9367, "Fgt": 0.0233, "Fgt_sd": 0.0458, "Fgt_ci95": [-0.002, 0.0487], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 6, "B60": 0.9717, "dAULC": 0.0583, "dAULC_sd": 0.069, "dAULC_ci95": [0.0201, 0.0966], "dAULC_pos": "11/15", "dAULC_neg": 4, "low_budget_dAULC": 0.0767, "low_budget_ci95": [0.0267, 0.1267], "low_budget_pos": "10/15", "infGap_A": 0.01, "infGap_B": 0.0017, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9662, "A_pre": 0.9625, "A_post": 0.95, "Fgt": 0.0125, "Fgt_sd": 0.0475, "Fgt_ci95": [-0.0215, 0.0465], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 3, "B60": 0.9825, "dAULC": 0.055, "dAULC_sd": 0.067, "dAULC_ci95": [0.0071, 0.1029], "dAULC_pos": "8/10", "dAULC_neg": 2, "low_budget_dAULC": 0.0708, "low_budget_ci95": [0.0093, 0.1324], "low_budget_pos": "7/10", "infGap_A": 0.01, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.93, "A_pre": 0.955, "A_post": 0.91, "Fgt": 0.045, "Fgt_sd": 0.0371, "Fgt_ci95": [-0.001, 0.091], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 3, "B60": 0.95, "dAULC": 0.065, "dAULC_sd": 0.0806, "dAULC_ci95": [-0.0351, 0.1651], "dAULC_pos": "3/5", "dAULC_neg": 2, "low_budget_dAULC": 0.0883, "low_budget_ci95": [-0.0455, 0.2222], "low_budget_pos": "3/5", "infGap_A": 0.01, "infGap_B": 0.005, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_SharedKB_SelTag (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | +0.0687 | +0.0917 | +0.0000 | +0.0000 |
| 802 | 0.9750 | 0.9500 | +0.0250 | 1.0000 | 0.9750 | +0.1062 | +0.1083 | -0.0250 | +0.0000 |
| 803 | 0.9750 | 0.8500 | +0.1250 | 0.9750 | 0.9125 | +0.0500 | +0.0667 | +0.0000 | +0.0000 |
| 804 | 0.9500 | 0.8750 | +0.0750 | 0.9000 | 0.8875 | +0.0125 | +0.0417 | +0.0000 | +0.0250 |
| 805 | 1.0000 | 0.9500 | +0.0500 | 1.0000 | 0.9750 | +0.0812 | +0.1083 | +0.0000 | -0.0250 |
| 811 | 0.9500 | 0.9500 | +0.0000 | 0.9250 | 0.9375 | +0.0312 | +0.0500 | +0.0000 | +0.0000 |
| 812 | 0.9750 | 0.8500 | +0.1250 | 0.9500 | 0.9000 | +0.1938 | +0.2667 | +0.0250 | +0.0000 |
| 813 | 0.9500 | 0.9500 | +0.0000 | 0.9500 | 0.9500 | -0.0250 | -0.0167 | -0.0500 | -0.0250 |
| 814 | 0.9500 | 0.9500 | +0.0000 | 0.9750 | 0.9625 | +0.1375 | +0.1750 | +0.0250 | +0.0000 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 1.0000 | 0.9750 | +0.0375 | +0.0500 | +0.0250 | +0.0000 |
| 821 | 0.9750 | 0.9250 | +0.0500 | 0.9250 | 0.9250 | +0.0250 | +0.0500 | +0.0000 | +0.0000 |
| 822 | 1.0000 | 0.9250 | +0.0750 | 0.9500 | 0.9375 | +0.1000 | +0.1500 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.8500 | +0.1500 | 1.0000 | 0.9250 | +0.0375 | +0.0333 | -0.0250 | +0.0000 |
| 824 | 0.9500 | 0.7750 | +0.1750 | 0.9750 | 0.8750 | -0.0312 | -0.0333 | +0.0250 | +0.0000 |
| 825 | 0.9500 | 0.8750 | +0.0750 | 0.8750 | 0.8750 | +0.1125 | +0.1333 | -0.0250 | +0.0000 |
all15: {"Joint": 0.9317, "A_pre": 0.9667, "A_post": 0.9033, "Fgt": 0.0633, "Fgt_sd": 0.0597, "Fgt_ci95": [0.0303, 0.0964], "Fgt_max": 0.175, "seeds_Fgt_gt_0.030": 10, "B60": 0.96, "dAULC": 0.0625, "dAULC_sd": 0.0608, "dAULC_ci95": [0.0288, 0.0962], "dAULC_pos": "13/15", "dAULC_neg": 2, "low_budget_dAULC": 0.085, "low_budget_ci95": [0.0427, 0.1273], "low_budget_pos": "13/15", "infGap_A": 0.0, "infGap_B": -0.0017, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9437, "A_pre": 0.9625, "A_post": 0.92, "Fgt": 0.0425, "Fgt_sd": 0.0528, "Fgt_ci95": [0.0047, 0.0803], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 5, "B60": 0.9675, "dAULC": 0.0694, "dAULC_sd": 0.0638, "dAULC_ci95": [0.0238, 0.115], "dAULC_pos": "9/10", "dAULC_neg": 1, "low_budget_dAULC": 0.0942, "low_budget_ci95": [0.0375, 0.1508], "low_budget_pos": "9/10", "infGap_A": 0.0, "infGap_B": -0.0025, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.9075, "A_pre": 0.975, "A_post": 0.87, "Fgt": 0.105, "Fgt_sd": 0.0542, "Fgt_ci95": [0.0377, 0.1723], "Fgt_max": 0.175, "seeds_Fgt_gt_0.030": 5, "B60": 0.945, "dAULC": 0.0487, "dAULC_sd": 0.0587, "dAULC_ci95": [-0.0241, 0.1216], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0667, "low_budget_ci95": [-0.027, 0.1604], "low_budget_pos": "4/5", "infGap_A": -0.0, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_SharedKB_FullPlast_SelTag (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9000 | +0.0750 | 1.0000 | 0.9500 | +0.0563 | +0.0750 | +0.0000 | +0.0000 |
| 802 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | +0.1063 | +0.1083 | +0.0500 | +0.0000 |
| 803 | 0.9750 | 0.8750 | +0.1000 | 0.9750 | 0.9250 | +0.0562 | +0.0750 | +0.0000 | +0.0000 |
| 804 | 0.9500 | 0.8500 | +0.1000 | 0.9000 | 0.8750 | +0.0312 | +0.0667 | +0.0000 | +0.0000 |
| 805 | 1.0000 | 0.9500 | +0.0500 | 1.0000 | 0.9750 | +0.0687 | +0.0917 | -0.0250 | +0.0000 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9250 | 0.9250 | +0.0250 | +0.0417 | +0.0000 | +0.0000 |
| 812 | 0.9750 | 0.8000 | +0.1750 | 0.9250 | 0.8625 | +0.1812 | +0.2583 | +0.0500 | +0.0000 |
| 813 | 0.9500 | 0.9250 | +0.0250 | 0.9500 | 0.9375 | -0.0563 | -0.0583 | +0.0000 | +0.0000 |
| 814 | 0.9500 | 0.9500 | +0.0000 | 0.9750 | 0.9625 | +0.1438 | +0.1833 | +0.0250 | +0.0000 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 1.0000 | 0.9750 | +0.0312 | +0.0417 | +0.0250 | +0.0000 |
| 821 | 0.9750 | 0.9250 | +0.0500 | 0.9250 | 0.9250 | +0.0250 | +0.0500 | +0.0000 | +0.0000 |
| 822 | 1.0000 | 0.8750 | +0.1250 | 0.9500 | 0.9125 | +0.1125 | +0.1667 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.8500 | +0.1500 | 1.0000 | 0.9250 | +0.0375 | +0.0333 | -0.0250 | +0.0000 |
| 824 | 0.9500 | 0.8000 | +0.1500 | 0.9750 | 0.8875 | +0.0375 | +0.0583 | +0.0000 | +0.0000 |
| 825 | 0.9500 | 0.8750 | +0.0750 | 0.8750 | 0.8750 | +0.1562 | +0.1917 | -0.0750 | +0.0000 |
all15: {"Joint": 0.925, "A_pre": 0.9667, "A_post": 0.8917, "Fgt": 0.075, "Fgt_sd": 0.0582, "Fgt_ci95": [0.0427, 0.1073], "Fgt_max": 0.175, "seeds_Fgt_gt_0.030": 11, "B60": 0.9583, "dAULC": 0.0675, "dAULC_sd": 0.062, "dAULC_ci95": [0.0332, 0.1018], "dAULC_pos": "14/15", "dAULC_neg": 1, "low_budget_dAULC": 0.0922, "low_budget_ci95": [0.0486, 0.1359], "low_budget_pos": "14/15", "infGap_A": 0.0033, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.935, "A_pre": 0.9625, "A_post": 0.905, "Fgt": 0.0575, "Fgt_sd": 0.0578, "Fgt_ci95": [0.0162, 0.0988], "Fgt_max": 0.175, "seeds_Fgt_gt_0.030": 6, "B60": 0.965, "dAULC": 0.0644, "dAULC_sd": 0.0668, "dAULC_ci95": [0.0166, 0.1122], "dAULC_pos": "9/10", "dAULC_neg": 1, "low_budget_dAULC": 0.0883, "low_budget_ci95": [0.0275, 0.1491], "low_budget_pos": "9/10", "infGap_A": 0.0125, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.905, "A_pre": 0.975, "A_post": 0.865, "Fgt": 0.11, "Fgt_sd": 0.0454, "Fgt_ci95": [0.0536, 0.1664], "Fgt_max": 0.15, "seeds_Fgt_gt_0.030": 5, "B60": 0.945, "dAULC": 0.0737, "dAULC_sd": 0.0577, "dAULC_ci95": [0.0021, 0.1454], "dAULC_pos": "5/5", "dAULC_neg": 0, "low_budget_dAULC": 0.1, "low_budget_ci95": [0.0089, 0.1911], "low_budget_pos": "5/5", "infGap_A": -0.015, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_SharedKB_SelTag_dcaapM (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 1.0000 | 0.9000 | +0.1000 | 1.0000 | 0.9500 | +0.0312 | +0.0417 | +0.0250 | +0.0000 |
| 802 | 0.9000 | 0.9500 | -0.0500 | 1.0000 | 0.9750 | +0.0250 | +0.0167 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.9000 | +0.0750 | 0.9750 | 0.9375 | -0.0062 | -0.0083 | +0.0500 | +0.0000 |
| 804 | 0.9500 | 0.8250 | +0.1250 | 0.9750 | 0.9000 | +0.1062 | +0.1500 | +0.0000 | -0.0250 |
| 805 | 1.0000 | 0.9750 | +0.0250 | 1.0000 | 0.9875 | +0.1187 | +0.1500 | +0.0000 | -0.0250 |
| 811 | 0.9500 | 0.9000 | +0.0500 | 0.9000 | 0.9000 | -0.0563 | -0.0500 | +0.0250 | +0.0000 |
| 812 | 1.0000 | 0.9000 | +0.1000 | 0.9750 | 0.9375 | +0.2312 | +0.2917 | +0.0000 | +0.0000 |
| 813 | 0.9500 | 0.9250 | +0.0250 | 0.9750 | 0.9500 | -0.0375 | -0.0500 | +0.0250 | +0.0000 |
| 814 | 0.9750 | 0.9000 | +0.0750 | 0.9750 | 0.9375 | +0.0500 | +0.0667 | +0.0250 | +0.0000 |
| 815 | 0.9250 | 0.9000 | +0.0250 | 0.9750 | 0.9375 | -0.0188 | -0.0167 | -0.0250 | +0.0000 |
| 821 | 0.9250 | 0.9250 | +0.0000 | 0.9500 | 0.9375 | +0.0937 | +0.1333 | +0.0000 | +0.0000 |
| 822 | 0.9750 | 0.8750 | +0.1000 | 0.9500 | 0.9125 | +0.1750 | +0.2333 | +0.0250 | +0.0000 |
| 823 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | -0.0125 | -0.0250 | +0.0000 | +0.0000 |
| 824 | 0.9500 | 0.9000 | +0.0500 | 0.9750 | 0.9375 | -0.0250 | -0.0250 | +0.0250 | +0.0000 |
| 825 | 0.9500 | 0.8750 | +0.0750 | 0.8750 | 0.8750 | +0.0750 | +0.1000 | +0.0000 | +0.0250 |
all15: {"Joint": 0.9358, "A_pre": 0.96, "A_post": 0.905, "Fgt": 0.055, "Fgt_sd": 0.0455, "Fgt_ci95": [0.0298, 0.0802], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 10, "B60": 0.9667, "dAULC": 0.05, "dAULC_sd": 0.0829, "dAULC_ci95": [0.0041, 0.0959], "dAULC_pos": "9/15", "dAULC_neg": 6, "low_budget_dAULC": 0.0672, "low_budget_ci95": [0.0085, 0.126], "low_budget_pos": "9/15", "infGap_A": 0.0133, "infGap_B": -0.0017, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9412, "A_pre": 0.9625, "A_post": 0.9075, "Fgt": 0.055, "Fgt_sd": 0.0511, "Fgt_ci95": [0.0184, 0.0916], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 6, "B60": 0.975, "dAULC": 0.0444, "dAULC_sd": 0.0871, "dAULC_ci95": [-0.0179, 0.1067], "dAULC_pos": "6/10", "dAULC_neg": 4, "low_budget_dAULC": 0.0592, "low_budget_ci95": [-0.0188, 0.1371], "low_budget_pos": "6/10", "infGap_A": 0.015, "infGap_B": -0.005, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.925, "A_pre": 0.955, "A_post": 0.9, "Fgt": 0.055, "Fgt_sd": 0.0371, "Fgt_ci95": [0.009, 0.101], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 4, "B60": 0.95, "dAULC": 0.0612, "dAULC_sd": 0.0823, "dAULC_ci95": [-0.0409, 0.1634], "dAULC_pos": "3/5", "dAULC_neg": 2, "low_budget_dAULC": 0.0833, "low_budget_ci95": [-0.0537, 0.2204], "low_budget_pos": "3/5", "infGap_A": 0.01, "infGap_B": 0.005, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_SharedKB_FullPlast_dcaapM (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 1.0000 | 0.9250 | +0.0750 | 0.9750 | 0.9500 | +0.0438 | +0.0667 | +0.0000 | +0.0000 |
| 802 | 0.9000 | 0.9500 | -0.0500 | 1.0000 | 0.9750 | +0.0188 | +0.0083 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.8500 | +0.1250 | 0.9500 | 0.9000 | -0.0188 | -0.0167 | +0.0500 | +0.0000 |
| 804 | 0.9500 | 0.8250 | +0.1250 | 0.9750 | 0.9000 | +0.1062 | +0.1500 | +0.0250 | -0.0250 |
| 805 | 1.0000 | 0.9500 | +0.0500 | 1.0000 | 0.9750 | +0.1062 | +0.1333 | +0.0000 | -0.0250 |
| 811 | 0.9500 | 0.9000 | +0.0500 | 0.9500 | 0.9250 | -0.0313 | -0.0333 | +0.0250 | +0.0250 |
| 812 | 1.0000 | 0.9000 | +0.1000 | 0.9750 | 0.9375 | +0.2187 | +0.2750 | +0.0000 | +0.0000 |
| 813 | 0.9500 | 0.9750 | -0.0250 | 0.9750 | 0.9750 | -0.0375 | -0.0500 | -0.0250 | +0.0000 |
| 814 | 0.9750 | 0.9000 | +0.0750 | 0.9750 | 0.9375 | +0.0938 | +0.1250 | +0.0000 | +0.0000 |
| 815 | 0.9250 | 0.9000 | +0.0250 | 0.9750 | 0.9375 | +0.0125 | +0.0250 | -0.0250 | +0.0250 |
| 821 | 0.9250 | 0.9000 | +0.0250 | 0.9750 | 0.9375 | +0.0938 | +0.1250 | +0.0250 | +0.0250 |
| 822 | 0.9750 | 0.8750 | +0.1000 | 0.9750 | 0.9250 | +0.1875 | +0.2417 | +0.0000 | +0.0000 |
| 823 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | -0.0062 | -0.0167 | +0.0000 | +0.0000 |
| 824 | 0.9500 | 0.9000 | +0.0500 | 0.9750 | 0.9375 | -0.0250 | -0.0250 | +0.0250 | +0.0000 |
| 825 | 0.9500 | 0.8750 | +0.0750 | 0.8250 | 0.8500 | +0.0687 | +0.1083 | -0.0750 | +0.0250 |
all15: {"Joint": 0.935, "A_pre": 0.96, "A_post": 0.9033, "Fgt": 0.0567, "Fgt_sd": 0.0495, "Fgt_ci95": [0.0292, 0.0841], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 11, "B60": 0.9667, "dAULC": 0.0554, "dAULC_sd": 0.0791, "dAULC_ci95": [0.0116, 0.0992], "dAULC_pos": "10/15", "dAULC_neg": 5, "low_budget_dAULC": 0.0744, "low_budget_ci95": [0.0183, 0.1306], "low_budget_pos": "10/15", "infGap_A": 0.0033, "infGap_B": 0.0033, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9412, "A_pre": 0.9625, "A_post": 0.9075, "Fgt": 0.055, "Fgt_sd": 0.0587, "Fgt_ci95": [0.013, 0.097], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 7, "B60": 0.975, "dAULC": 0.0512, "dAULC_sd": 0.0804, "dAULC_ci95": [-0.0062, 0.1087], "dAULC_pos": "7/10", "dAULC_neg": 3, "low_budget_dAULC": 0.0683, "low_budget_ci95": [-0.0047, 0.1414], "low_budget_pos": "7/10", "infGap_A": 0.0075, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.9225, "A_pre": 0.955, "A_post": 0.895, "Fgt": 0.06, "Fgt_sd": 0.0285, "Fgt_ci95": [0.0246, 0.0954], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 4, "B60": 0.95, "dAULC": 0.0638, "dAULC_sd": 0.0852, "dAULC_ci95": [-0.042, 0.1695], "dAULC_pos": "3/5", "dAULC_neg": 2, "low_budget_dAULC": 0.0867, "low_budget_ci95": [-0.0509, 0.2242], "low_budget_pos": "3/5", "infGap_A": -0.005, "infGap_B": 0.01, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### G_routing_only (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.8750 | +0.1000 | 0.9750 | 0.9250 | +0.0312 | +0.0500 | +0.0250 | +0.0000 |
| 802 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | +0.0875 | +0.0833 | +0.0000 | +0.0000 |
| 803 | 0.9750 | 0.8250 | +0.1500 | 1.0000 | 0.9125 | +0.1250 | +0.1583 | +0.0250 | +0.0000 |
| 804 | 0.9500 | 0.8750 | +0.0750 | 0.9250 | 0.9000 | +0.0375 | +0.0750 | +0.0000 | +0.0000 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0625 | +0.0833 | +0.0000 | +0.0000 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9500 | 0.9375 | +0.0125 | +0.0167 | +0.0250 | +0.0000 |
| 812 | 0.9750 | 0.8500 | +0.1250 | 0.9500 | 0.9000 | +0.1875 | +0.2583 | +0.0000 | +0.0000 |
| 813 | 0.9500 | 0.9000 | +0.0500 | 0.9000 | 0.9000 | -0.0500 | -0.0333 | -0.0500 | +0.0000 |
| 814 | 0.9500 | 0.9250 | +0.0250 | 1.0000 | 0.9625 | +0.1500 | +0.1833 | +0.0250 | +0.0000 |
| 815 | 0.9250 | 0.9000 | +0.0250 | 1.0000 | 0.9500 | +0.0000 | +0.0000 | +0.0250 | +0.0000 |
| 821 | 0.9750 | 0.9000 | +0.0750 | 0.9750 | 0.9375 | +0.0625 | +0.0833 | +0.0250 | +0.0000 |
| 822 | 1.0000 | 0.8500 | +0.1500 | 0.9750 | 0.9125 | +0.1437 | +0.2000 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.8750 | +0.1250 | 1.0000 | 0.9375 | +0.0687 | +0.0750 | +0.0000 | +0.0000 |
| 824 | 0.9500 | 0.8250 | +0.1250 | 1.0000 | 0.9125 | +0.0438 | +0.0583 | -0.0250 | +0.0000 |
| 825 | 0.9500 | 0.8750 | +0.0750 | 0.9750 | 0.9250 | +0.1688 | +0.1750 | +0.0000 | +0.0000 |
all15: {"Joint": 0.9317, "A_pre": 0.9667, "A_post": 0.8883, "Fgt": 0.0783, "Fgt_sd": 0.049, "Fgt_ci95": [0.0512, 0.1055], "Fgt_max": 0.15, "seeds_Fgt_gt_0.030": 11, "B60": 0.975, "dAULC": 0.0754, "dAULC_sd": 0.0677, "dAULC_ci95": [0.0379, 0.1129], "dAULC_pos": "13/15", "dAULC_neg": 1, "low_budget_dAULC": 0.0978, "low_budget_ci95": [0.0529, 0.1427], "low_budget_pos": "13/15", "infGap_A": 0.0067, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.935, "A_pre": 0.9625, "A_post": 0.9, "Fgt": 0.0625, "Fgt_sd": 0.0489, "Fgt_ci95": [0.0275, 0.0975], "Fgt_max": 0.15, "seeds_Fgt_gt_0.030": 6, "B60": 0.97, "dAULC": 0.0644, "dAULC_sd": 0.0734, "dAULC_ci95": [0.0119, 0.1169], "dAULC_pos": "8/10", "dAULC_neg": 1, "low_budget_dAULC": 0.0875, "low_budget_ci95": [0.0234, 0.1516], "low_budget_pos": "8/10", "infGap_A": 0.0075, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.925, "A_pre": 0.975, "A_post": 0.865, "Fgt": 0.11, "Fgt_sd": 0.0335, "Fgt_ci95": [0.0684, 0.1516], "Fgt_max": 0.15, "seeds_Fgt_gt_0.030": 5, "B60": 0.985, "dAULC": 0.0975, "dAULC_sd": 0.0551, "dAULC_ci95": [0.0291, 0.1659], "dAULC_pos": "5/5", "dAULC_neg": 0, "low_budget_dAULC": 0.1183, "low_budget_ci95": [0.0384, 0.1983], "low_budget_pos": "5/5", "infGap_A": 0.005, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### G_WeightOnly_CtxFS (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | +0.0062 | +0.0083 | +0.0750 | +0.0000 |
| 802 | 0.9750 | 0.9750 | +0.0000 | 1.0000 | 0.9875 | +0.0938 | +0.0917 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.9250 | +0.0500 | 0.9500 | 0.9375 | +0.0750 | +0.1083 | +0.0500 | +0.0000 |
| 804 | 0.9500 | 0.9000 | +0.0500 | 0.9250 | 0.9125 | -0.0125 | +0.0083 | +0.0250 | -0.0250 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0563 | +0.0750 | -0.0250 | +0.0000 |
| 811 | 0.9500 | 0.9750 | -0.0250 | 0.9000 | 0.9375 | -0.0750 | -0.0833 | +0.0000 | +0.0000 |
| 812 | 0.9750 | 0.9250 | +0.0500 | 0.9500 | 0.9375 | +0.1563 | +0.2167 | +0.0000 | +0.0000 |
| 813 | 0.9500 | 0.9500 | +0.0000 | 1.0000 | 0.9750 | -0.0188 | -0.0250 | +0.0250 | +0.0000 |
| 814 | 0.9500 | 0.9750 | -0.0250 | 0.9500 | 0.9625 | +0.1125 | +0.1500 | -0.0500 | +0.0000 |
| 815 | 0.9250 | 1.0000 | -0.0750 | 0.8500 | 0.9250 | -0.0687 | -0.0417 | -0.0250 | +0.0250 |
| 821 | 0.9750 | 0.9500 | +0.0250 | 0.9500 | 0.9500 | +0.0500 | +0.0750 | +0.0000 | +0.0000 |
| 822 | 1.0000 | 0.8500 | +0.1500 | 0.9500 | 0.9000 | +0.1000 | +0.1500 | -0.0250 | +0.0000 |
| 823 | 1.0000 | 0.9750 | +0.0250 | 1.0000 | 0.9875 | +0.0312 | +0.0250 | +0.0250 | +0.0000 |
| 824 | 0.9500 | 0.8000 | +0.1500 | 0.7250 | 0.7625 | -0.0125 | +0.0750 | -0.0250 | +0.0750 |
| 825 | 0.9500 | 0.9500 | +0.0000 | 0.9500 | 0.9500 | +0.1687 | +0.1833 | +0.0000 | +0.0250 |
all15: {"Joint": 0.9392, "A_pre": 0.9667, "A_post": 0.9383, "Fgt": 0.0283, "Fgt_sd": 0.0604, "Fgt_ci95": [-0.0051, 0.0618], "Fgt_max": 0.15, "seeds_Fgt_gt_0.030": 6, "B60": 0.94, "dAULC": 0.0442, "dAULC_sd": 0.0748, "dAULC_ci95": [0.0027, 0.0856], "dAULC_pos": "10/15", "dAULC_neg": 5, "low_budget_dAULC": 0.0678, "low_budget_ci95": [0.0201, 0.1154], "low_budget_pos": "12/15", "infGap_A": 0.005, "infGap_B": 0.0067, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.9538, "A_pre": 0.9625, "A_post": 0.955, "Fgt": 0.0075, "Fgt_sd": 0.0426, "Fgt_ci95": [-0.023, 0.038], "Fgt_max": 0.05, "seeds_Fgt_gt_0.030": 4, "B60": 0.9525, "dAULC": 0.0325, "dAULC_sd": 0.0782, "dAULC_ci95": [-0.0234, 0.0884], "dAULC_pos": "6/10", "dAULC_neg": 4, "low_budget_dAULC": 0.0508, "low_budget_ci95": [-0.0161, 0.1178], "low_budget_pos": "7/10", "infGap_A": 0.01, "infGap_B": 0.0, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.91, "A_pre": 0.975, "A_post": 0.905, "Fgt": 0.07, "Fgt_sd": 0.0737, "Fgt_ci95": [-0.0216, 0.1616], "Fgt_max": 0.15, "seeds_Fgt_gt_0.030": 2, "B60": 0.915, "dAULC": 0.0675, "dAULC_sd": 0.0695, "dAULC_ci95": [-0.0188, 0.1538], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.1017, "low_budget_ci95": [0.0224, 0.1809], "low_budget_pos": "5/5", "infGap_A": -0.005, "infGap_B": 0.02, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### H_WC_FastSlow_nonctx (P2)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 801 | 0.9750 | 0.9500 | +0.0250 | 1.0000 | 0.9750 | +0.0687 | +0.0917 | +0.0250 | +0.0000 |
| 802 | 0.9750 | 0.9250 | +0.0500 | 1.0000 | 0.9625 | +0.1125 | +0.1167 | +0.0250 | +0.0000 |
| 803 | 0.9750 | 0.9500 | +0.0250 | 0.9250 | 0.9375 | -0.0125 | +0.0000 | +0.0000 | +0.0000 |
| 804 | 0.9500 | 0.9500 | +0.0000 | 0.8000 | 0.8750 | -0.0563 | -0.0167 | +0.0000 | +0.0250 |
| 805 | 1.0000 | 1.0000 | +0.0000 | 0.9000 | 0.9500 | +0.0500 | +0.1000 | +0.0000 | +0.0500 |
| 811 | 0.9500 | 0.9250 | +0.0250 | 0.9250 | 0.9250 | +0.0125 | +0.0250 | +0.0000 | -0.0500 |
| 812 | 0.9750 | 0.9250 | +0.0500 | 0.9500 | 0.9375 | +0.1750 | +0.2417 | -0.0250 | +0.0000 |
| 813 | 0.9500 | 0.9500 | +0.0000 | 0.8250 | 0.8875 | -0.1063 | -0.0833 | +0.0000 | -0.0250 |
| 814 | 0.9500 | 0.9750 | -0.0250 | 0.8750 | 0.9250 | +0.0438 | +0.0833 | +0.0000 | +0.0250 |
| 815 | 0.9250 | 0.9500 | -0.0250 | 0.9000 | 0.9250 | -0.0062 | +0.0250 | +0.0000 | +0.0000 |
| 821 | 0.9750 | 0.9750 | +0.0000 | 0.9250 | 0.9500 | +0.0375 | +0.0667 | -0.0500 | +0.0250 |
| 822 | 1.0000 | 0.9250 | +0.0750 | 0.9500 | 0.9375 | +0.0687 | +0.1083 | +0.0250 | +0.0000 |
| 823 | 1.0000 | 0.9500 | +0.0500 | 0.9250 | 0.9375 | +0.0000 | +0.0083 | +0.0000 | +0.0000 |
| 824 | 0.9500 | 0.9250 | +0.0250 | 0.9500 | 0.9375 | -0.0375 | -0.0333 | +0.0250 | +0.0000 |
| 825 | 0.9500 | 0.9750 | -0.0250 | 0.8750 | 0.9250 | +0.1125 | +0.1333 | +0.0000 | +0.0000 |
all15: {"Joint": 0.9325, "A_pre": 0.9667, "A_post": 0.95, "Fgt": 0.0167, "Fgt_sd": 0.0309, "Fgt_ci95": [-0.0004, 0.0338], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 4, "B60": 0.915, "dAULC": 0.0308, "dAULC_sd": 0.0723, "dAULC_ci95": [-0.0092, 0.0709], "dAULC_pos": "9/15", "dAULC_neg": 5, "low_budget_dAULC": 0.0578, "low_budget_ci95": [0.0132, 0.1024], "low_budget_pos": "11/15", "infGap_A": 0.0017, "infGap_B": 0.0033, "ctx_id_acc_A_post": 0.88, "ctx_id_acc_B60": 1.0}
old10: {"Joint": 0.93, "A_pre": 0.9625, "A_post": 0.95, "Fgt": 0.0125, "Fgt_sd": 0.027, "Fgt_ci95": [-0.0068, 0.0318], "Fgt_max": 0.05, "seeds_Fgt_gt_0.030": 2, "B60": 0.91, "dAULC": 0.0281, "dAULC_sd": 0.0812, "dAULC_ci95": [-0.03, 0.0862], "dAULC_pos": "6/10", "dAULC_neg": 4, "low_budget_dAULC": 0.0583, "low_budget_ci95": [-0.0056, 0.1222], "low_budget_pos": "7/10", "infGap_A": 0.0025, "infGap_B": 0.0025, "ctx_id_acc_A_post": 0.8875, "ctx_id_acc_B60": 1.0}
fresh5: {"Joint": 0.9375, "A_pre": 0.975, "A_post": 0.95, "Fgt": 0.025, "Fgt_sd": 0.0395, "Fgt_ci95": [-0.0241, 0.0741], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 2, "B60": 0.925, "dAULC": 0.0362, "dAULC_sd": 0.0584, "dAULC_ci95": [-0.0362, 0.1087], "dAULC_pos": "3/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0567, "low_budget_ci95": [-0.0291, 0.1424], "low_budget_pos": "4/5", "infGap_A": -0.0, "infGap_B": 0.005, "ctx_id_acc_A_post": 0.865, "ctx_id_acc_B60": 1.0}

#### Common_G_dcaapM_ref (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5250 | 0.5000 | +0.0250 | 0.6250 | 0.5625 | +0.0875 | +0.1250 | +0.1000 | -0.0500 |
| 822 | 0.6000 | 0.5750 | +0.0250 | 0.7250 | 0.6500 | +0.0312 | +0.0417 | -0.0750 | +0.1000 |
| 823 | 0.4000 | 0.7500 | -0.3500 | 0.7250 | 0.7375 | +0.0000 | -0.0417 | -0.2500 | +0.0250 |
| 824 | 0.5500 | 0.4750 | +0.0750 | 0.6250 | 0.5500 | +0.0187 | -0.0250 | +0.0250 | +0.0000 |
| 825 | 0.5250 | 0.7250 | -0.2000 | 0.8000 | 0.7625 | +0.1063 | +0.1333 | -0.0250 | -0.0250 |
all5: {"Joint": 0.6525, "A_pre": 0.52, "A_post": 0.605, "Fgt": -0.085, "Fgt_sd": 0.1825, "Fgt_ci95": [-0.3116, 0.1416], "Fgt_max": 0.075, "seeds_Fgt_gt_0.030": 1, "B60": 0.7, "dAULC": 0.0488, "dAULC_sd": 0.0458, "dAULC_ci95": [-0.0081, 0.1056], "dAULC_pos": "4/5", "dAULC_neg": 0, "low_budget_dAULC": 0.0467, "low_budget_ci95": [-0.0546, 0.1479], "low_budget_pos": "3/5", "infGap_A": -0.045, "infGap_B": 0.01, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_B2_1_SelTag_static (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5500 | 0.5250 | +0.0250 | 0.6250 | 0.5750 | +0.0000 | -0.0167 | -0.0500 | -0.0500 |
| 822 | 0.6000 | 0.6000 | +0.0000 | 0.7500 | 0.6750 | +0.1062 | +0.0750 | +0.0500 | +0.0000 |
| 823 | 0.4000 | 0.8000 | -0.4000 | 0.8500 | 0.8250 | +0.1312 | +0.0750 | -0.3750 | +0.0250 |
| 824 | 0.5000 | 0.4500 | +0.0500 | 0.6500 | 0.5500 | +0.0250 | -0.0250 | -0.0250 | +0.0750 |
| 825 | 0.5000 | 0.6500 | -0.1500 | 0.6250 | 0.6375 | -0.0188 | +0.0583 | +0.0750 | +0.1750 |
all5: {"Joint": 0.6525, "A_pre": 0.51, "A_post": 0.605, "Fgt": -0.095, "Fgt_sd": 0.1874, "Fgt_ci95": [-0.3277, 0.1377], "Fgt_max": 0.05, "seeds_Fgt_gt_0.030": 1, "B60": 0.7, "dAULC": 0.0487, "dAULC_sd": 0.0664, "dAULC_ci95": [-0.0336, 0.1311], "dAULC_pos": "3/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0333, "low_budget_ci95": [-0.0287, 0.0954], "low_budget_pos": "3/5", "infGap_A": -0.065, "infGap_B": 0.045, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_B2_1_SelTag_dcaapM (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5250 | 0.5250 | +0.0000 | 0.6000 | 0.5625 | +0.0438 | +0.0750 | -0.0250 | +0.0500 |
| 822 | 0.6500 | 0.5500 | +0.1000 | 0.6750 | 0.6125 | +0.0875 | +0.1333 | -0.0250 | +0.0750 |
| 823 | 0.4250 | 0.7750 | -0.3500 | 0.8250 | 0.8000 | +0.0875 | +0.0500 | -0.3750 | -0.0250 |
| 824 | 0.5250 | 0.4750 | +0.0500 | 0.4500 | 0.4625 | -0.0625 | -0.0750 | +0.0000 | +0.0500 |
| 825 | 0.5000 | 0.6000 | -0.1000 | 0.7750 | 0.6875 | +0.0938 | +0.1250 | -0.1000 | +0.0000 |
all5: {"Joint": 0.625, "A_pre": 0.525, "A_post": 0.585, "Fgt": -0.06, "Fgt_sd": 0.1782, "Fgt_ci95": [-0.2812, 0.1612], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 2, "B60": 0.665, "dAULC": 0.05, "dAULC_sd": 0.066, "dAULC_ci95": [-0.0319, 0.1319], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0617, "low_budget_ci95": [-0.0425, 0.1658], "low_budget_pos": "4/5", "infGap_A": -0.105, "infGap_B": 0.03, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_FullPlast_SelTag_dcaapM (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5250 | 0.4750 | +0.0500 | 0.6250 | 0.5500 | +0.0437 | +0.0667 | +0.0250 | +0.0250 |
| 822 | 0.6500 | 0.5500 | +0.1000 | 0.6750 | 0.6125 | +0.0750 | +0.1167 | +0.0250 | +0.0500 |
| 823 | 0.4250 | 0.8000 | -0.3750 | 0.8250 | 0.8125 | +0.0938 | +0.0583 | -0.4250 | +0.0500 |
| 824 | 0.5250 | 0.4500 | +0.0750 | 0.4750 | 0.4625 | -0.0375 | -0.0500 | +0.0500 | -0.0250 |
| 825 | 0.5000 | 0.7250 | -0.2250 | 0.6750 | 0.7000 | +0.0563 | +0.1083 | -0.0500 | +0.1000 |
all5: {"Joint": 0.6275, "A_pre": 0.525, "A_post": 0.6, "Fgt": -0.075, "Fgt_sd": 0.2129, "Fgt_ci95": [-0.3393, 0.1893], "Fgt_max": 0.1, "seeds_Fgt_gt_0.030": 3, "B60": 0.655, "dAULC": 0.0463, "dAULC_sd": 0.0505, "dAULC_ci95": [-0.0165, 0.109], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.06, "low_budget_ci95": [-0.0226, 0.1426], "low_budget_pos": "4/5", "infGap_A": -0.075, "infGap_B": 0.04, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_SharedKB_SelTag_static (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5500 | 0.5250 | +0.0250 | 0.6000 | 0.5625 | +0.0375 | +0.0417 | +0.0000 | -0.0250 |
| 822 | 0.6000 | 0.5750 | +0.0250 | 0.5250 | 0.5500 | +0.0437 | +0.0667 | -0.1250 | +0.0250 |
| 823 | 0.4000 | 0.8250 | -0.4250 | 0.8750 | 0.8500 | +0.1500 | +0.0917 | -0.3250 | +0.0000 |
| 824 | 0.5000 | 0.4750 | +0.0250 | 0.6750 | 0.5750 | +0.0437 | -0.0083 | +0.0000 | +0.0500 |
| 825 | 0.5000 | 0.5500 | -0.0500 | 0.8250 | 0.6875 | +0.0437 | +0.0750 | -0.0500 | +0.1000 |
all5: {"Joint": 0.645, "A_pre": 0.51, "A_post": 0.59, "Fgt": -0.08, "Fgt_sd": 0.1956, "Fgt_ci95": [-0.3228, 0.1628], "Fgt_max": 0.025, "seeds_Fgt_gt_0.030": 0, "B60": 0.7, "dAULC": 0.0637, "dAULC_sd": 0.0483, "dAULC_ci95": [0.0038, 0.1237], "dAULC_pos": "5/5", "dAULC_neg": 0, "low_budget_dAULC": 0.0533, "low_budget_ci95": [0.005, 0.1016], "low_budget_pos": "4/5", "infGap_A": -0.1, "infGap_B": 0.03, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_SharedKB_SelTag_dcaapM (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5250 | 0.5250 | +0.0000 | 0.6500 | 0.5875 | +0.0563 | +0.0750 | +0.0250 | +0.0250 |
| 822 | 0.6500 | 0.5750 | +0.0750 | 0.7750 | 0.6750 | +0.0875 | +0.1000 | -0.0500 | -0.0500 |
| 823 | 0.4250 | 0.6500 | -0.2250 | 0.7750 | 0.7125 | +0.0625 | +0.0333 | -0.1500 | -0.0500 |
| 824 | 0.5250 | 0.4000 | +0.1250 | 0.4750 | 0.4375 | -0.0437 | -0.0583 | +0.0750 | +0.0250 |
| 825 | 0.5000 | 0.6500 | -0.1500 | 0.7750 | 0.7125 | +0.1188 | +0.1583 | -0.0750 | -0.0250 |
all5: {"Joint": 0.625, "A_pre": 0.525, "A_post": 0.56, "Fgt": -0.035, "Fgt_sd": 0.1485, "Fgt_ci95": [-0.2194, 0.1494], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 2, "B60": 0.69, "dAULC": 0.0563, "dAULC_sd": 0.0611, "dAULC_ci95": [-0.0196, 0.1321], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.0617, "low_budget_ci95": [-0.0388, 0.1621], "low_budget_pos": "4/5", "infGap_A": -0.035, "infGap_B": -0.015, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_SharedKB_FullPlast_dcaapM (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5250 | 0.5000 | +0.0250 | 0.6250 | 0.5625 | +0.0437 | +0.0667 | +0.0500 | +0.0000 |
| 822 | 0.6500 | 0.5250 | +0.1250 | 0.7250 | 0.6250 | +0.0812 | +0.1083 | -0.0750 | -0.0250 |
| 823 | 0.4250 | 0.7000 | -0.2750 | 0.8000 | 0.7500 | +0.0687 | +0.0333 | -0.2000 | +0.0250 |
| 824 | 0.5250 | 0.4000 | +0.1250 | 0.4500 | 0.4250 | -0.0500 | -0.0583 | +0.1250 | +0.1000 |
| 825 | 0.5000 | 0.7000 | -0.2000 | 0.7250 | 0.7125 | +0.0813 | +0.1250 | -0.0500 | +0.0500 |
all5: {"Joint": 0.615, "A_pre": 0.525, "A_post": 0.565, "Fgt": -0.04, "Fgt_sd": 0.1867, "Fgt_ci95": [-0.2719, 0.1919], "Fgt_max": 0.125, "seeds_Fgt_gt_0.030": 2, "B60": 0.665, "dAULC": 0.045, "dAULC_sd": 0.0553, "dAULC_ci95": [-0.0236, 0.1136], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.055, "low_budget_ci95": [-0.0354, 0.1454], "low_budget_pos": "4/5", "infGap_A": -0.03, "infGap_B": 0.03, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}

#### Common_SharedKB_FullPlast_dcaapM_st30 (P3H)
| seed | A_pre | A_post | Fgt | B60 | Joint | dAULC | low-budget dAULC | gap A | gap B |
|---|---|---|---|---|---|---|---|---|---|
| 821 | 0.5000 | 0.5500 | -0.0500 | 0.5500 | 0.5500 | +0.0250 | +0.0500 | -0.0500 | +0.0000 |
| 822 | 0.4750 | 0.5750 | -0.1000 | 0.6250 | 0.6000 | +0.0750 | +0.1417 | -0.0500 | +0.1500 |
| 823 | 0.5250 | 0.5500 | -0.0250 | 0.7000 | 0.6250 | +0.0063 | -0.0333 | -0.1750 | -0.1500 |
| 824 | 0.5000 | 0.4750 | +0.0250 | 0.3750 | 0.4250 | -0.0688 | -0.0917 | +0.0000 | +0.0250 |
| 825 | 0.6500 | 0.7250 | -0.0750 | 0.7750 | 0.7500 | +0.0750 | +0.0583 | -0.0500 | +0.0500 |
all5: {"Joint": 0.59, "A_pre": 0.53, "A_post": 0.575, "Fgt": -0.045, "Fgt_sd": 0.0481, "Fgt_ci95": [-0.1047, 0.0147], "Fgt_max": 0.025, "seeds_Fgt_gt_0.030": 0, "B60": 0.605, "dAULC": 0.0225, "dAULC_sd": 0.0594, "dAULC_ci95": [-0.0512, 0.0962], "dAULC_pos": "4/5", "dAULC_neg": 1, "low_budget_dAULC": 0.025, "low_budget_ci95": [-0.0867, 0.1367], "low_budget_pos": "3/5", "infGap_A": -0.065, "infGap_B": 0.015, "ctx_id_acc_A_post": 0.76, "ctx_id_acc_B60": 0.99}


## 6. Unaffected findings

WP1 and WP2 use `A_U4_Ref` and `G_U6_DCaAP_STCConsolidated`, which have no context weights and no context routing. They were rerun under both the default settings and `pair_focused`/0.05:

| Work package | Config | Default rerun matches published | pair_focused/0.05 equals default |
|---|---|---|---|
| WP1 | linear_fix | True | True |
| WP1 | static_dcaap_fix | True | True |
| WP1 | dcaap_m_fix | True | True |
| WP1 | static_dcaap_lrn | True | True |
| WP1 | dcaap_m_lrn | True | True |
| WP2 | P3H_fix_lin_2w | True | True |
| WP2 | P3H_fix_stat_2w | True | True |
| WP2 | P3H_fix_dcaapM_2w | True | True |
| WP2 | P3H_lrn_lin_2w | True | True |
| WP2 | P3H_lrn_stat_2w | True | True |
| WP2 | P3H_lrn_dcaapM_2w | True | True |
| WP2 | P3H_fix_lin_4w | True | True |
| WP2 | P3H_fix_dcaapM_4w | True | True |
| WP2 | P3H_lrn_lin_4w | True | True |
| WP2 | P3H_lrn_dcaapM_4w | True | True |
| WP2 | P3H_staged30_dcaapM_2w | True | True |
| WP2 | P3H_staged30_dcaapM_4w | True | True |
| WP2 | P3_orig_fix_stat_2w | True | True |
| WP2 | P3_orig_fix_dcaapM_2w | True | True |
| WP2 | P3_orig_lrn_stat_2w | True | True |
| WP2 | P3_orig_lrn_dcaapM_2w | True | True |

All WP1 (5 configs) and WP2 (16 configs) results are identical under both settings and reproduce the published files, so the WP1 information-path finding (dendritic and soma voltages retain order; AIS silence blocks spike transmission) and the WP2 routing/readout findings are unaffected.

## 7. Gate status after correction

Thresholds unchanged: forgetting <= 0.030; P3-H Task B >= 0.920.

- **Gate 1 (retention).** B2_1 15-seed forgetting is **+0.0300, exactly at the <= 0.030 limit** (published +0.0333, which exceeded it). This is not robust: forgetting sd is 0.0445, the 95% CI is [+0.0053, +0.0547], 6 of 15 seeds exceed 0.030, and the fresh seeds 821-825 forget +0.0700 (4 of 5 above 0.030). The favorable old-10 mean (+0.0100) does not hold on the fresh seeds. B2_1 joint 0.9492 and Task B 0.9617 meet the other Gate 1 clauses. **B2_1 is not validated as robust retention.**
- FullPlast+SelTag+dcaapM forgetting moves from +0.0300 (exactly at the limit) to +0.0233, but 6 of 15 seeds exceed 0.030 (sd 0.0458), and fresh-seed forgetting is +0.0450.
- H_WC_CtxFastSlow_existing forgetting is +0.0267 (4 of 15 above 0.030); G_WeightOnly_CtxFS +0.0283 (6 of 15); H_WC_FastSlow_nonctx +0.0167 (4 of 15), but its dAULC CI includes zero.
- All SharedKB variants remain above the limit: +0.0550 to +0.0750. The shared-knowledge retention cost stands.
- **Gate 2 (P2 transfer).** B2_1 dAULC +0.0617, 13/15 positive, CI [+0.0315, +0.0918]: still passes on development evidence. Negative seeds for B2_1: 813 (-0.0250) and 824 (-0.0062).
- **Gate 3 (P3-H Task B >= 0.920).** Still fails. Best corrected common-architecture P3-H Task B is 0.700.
- **Gate 5 (inferred within 0.050 of oracle).** B2_1 gaps +0.0133 (A) and +0.0017 (B): still passes on P2 development evidence.

## 8. Scope

No freeze, no tag, no transmission-mechanism implementation, and no use of seeds 901-910. Next step awaits Damian's review.

# Phase 5C.8 — Causal Mechanism Attribution and Temporal Information Bottleneck Analysis

**Date:** 2026-12-31 (America/Indianapolis)
**Status:** Development only. Analysis, attribution and reporting of experiments that were already run; no new training experiments were run for this report. The default engine is unchanged and bit-identical to the Phase 5C.7 baseline ce6540b (Section 2). Confirmation seeds 901–910 were not used and remain locked. No gate, threshold or scoring rule was changed. No parameter was tuned on task results.

**Baseline:** main at ce6540b (Phase 5C.7).
**Development seeds:** WP1, WP2 and WP3 ablations use fresh seeds 2841–2845; WP3 reproduction uses the 5C.7 seeds 831–835; WP5 uses fresh seeds 2851–2860.
**Results files:**
- docs/validation/V0_8_0_PHASE5C8_WP1_FACTORIAL.json (42/42 conditions)
- docs/validation/V0_8_0_PHASE5C8_WP2_TEMPORAL_TRACE.json (4 conditions)
- docs/validation/V0_8_0_PHASE5C8_WP3_PROFILE_ABLATION.json (4/4 reproductions + 42/42 ablations, finished 2:51 AM ET)
- docs/validation/V0_8_0_PHASE5C8_WP4_AIS_VALIDATION.json
- docs/validation/V0_8_0_PHASE5C8_WP5_DEV_REPLICATION.json (8/8 conditions)

**Runners:** scripts/run_v080_phase5c8_wp1_factorial.py, ..._wp2_temporal_trace.py, ..._wp3_profile_ablation.py, ..._wp4_ais_validation.py, ..._wp5_dev_replication.py. **Tests:** tests/test_phase5c8_causal_attribution.py.

**Scope note (WP0):** The Human Neural Generalization Reference work (WP0) that was run in parallel is kept outside this repository, in the human_generalization_reference folder, until Damian reviews it. It is not part of this commit and none of its results are used as evidence here.

---

## 1. Code changes in 5C.8 (opt-in only)

| Change | File | Default |
|---|---|---|
| Phase5Config.synapse_overrides (optional dict of synapse-profile fields, validated against the profile dataclass; unknown keys raise ValueError). Used by WP1/WP3/WP5 to set one synapse property at a time, e.g. AMPA conductance 55.0 nS so the learned-routing edge gets 13.75 nS with NMDA off. | network/phase5_transfer.py | None (off) |
| record_full_diagnostics flag on BatchedPhase5TransferNetwork.run_trial_batch, which additionally records dendritic AMPA/NMDA conductance traces and the readout features/logits for WP2. | network/phase5_transfer_batched.py | False (off) |

The legacy default branch condition gained "and not config.synapse_overrides", which is true whenever the new field is left at its default None. Section 2 confirms the default path is bit-identical.

One hygiene fix was made while finalizing: the WP4 runner had two machine-specific absolute paths (the local Octave executable and the local Octave cross-check folder), which fail scripts/check_hygiene.py and would have failed CI. They now come from the environment variables UAN_OCTAVE_EXE and UAN_OCTAVE_DIR; if those are unset the optional Octave check is skipped. The recorded WP4 result is unchanged.

### 1.1 The double-division inconsistency in the learned-routing default path

In ce6540b, with learned routing (K = 4):
- The **legacy default branch** (default profile, NMDA off, fan-in 1, no overrides) sets g_bar = 55.0 / K, and integrated_core._add_connection then applies g_scale = 1/K again for all_dendrites routing. Effective AMPA = 55/16 = **3.4375 nS per edge**.
- The **opt-in branch** (NMDA on, a non-default profile, fan-in > 1, or overrides) does not divide by K a second time (the 5C.7 fix removed that second division in the opt-in branch only). Effective AMPA = 55/4 = **13.75 nS per edge**.

So in 5C.7, switching nmda_enabled=True on the default synapse under learned routing also quadrupled the AMPA drive. Fixed and randomized routing are not affected (55 nS in both branches). This is why "NMDA on" in 5C.7 was confounded with AMPA drive, and why WP1 added the AMPA-matched controls. **The default engine was not changed in 5C.8.** Whether to fix this or document it explicitly is Damian's decision (Section 13).

---

## 2. Default-path parity and numerics

| Check | Result | Status |
|---|---|---|
| Default-path parity vs ce6540b (_phase5c4_parity_runner.py; working tree vs git archive of ce6540b; 3 cases: G_U6_DCaAP_STCConsolidated on P3H_Dev_L1 seed 821, H_WC_CtxFastSlow on P2 seed 822, A_U4_Ref on P3H_Dev_L1 seed 823; scalar and batched engines; routing logits, context routing logits, slow/context weights, readout weights and biases) | 22 arrays compared, every array byte-equal, worst max abs diff 0.0 | **Bit-identical** |
| NaN/Inf scan of WP1, WP2, WP3, WP5 result files | 0 non-finite values, 0 NaN/Infinity tokens | Pass |
| NaN scan of WP4 result file | 1 "NaN" token: octave_open_item_p3_linear_fix_label0.parsed.VOLTAGE_COUPLED_SPIKE_MS = "NaN". This is Octave's marker that the voltage-coupled replay produced **no spike**, which is the resolved result (Section 7). It is not a numerical failure. | Pass (explained) |
| record_full_diagnostics leaves outputs unchanged | New test: predictions and v_out traces bit-identical with the flag on vs off | Pass |
| CPU vs CUDA float64 | Not re-run in 5C.8 (no new experiments). The default path is bit-identical to ce6540b, so the 5C.7 finding carries over: the default AdEx control exceeds 1e-9 over the full 120 training trials (voltage 5.47e-04) with spike counts and predictions agreeing 120/120. | Carried over, split |

---

## 3. WP1 — AIS × NMDA factorial and AMPA-matched deconfounding (seeds 2841–2845)

Protocol: canonical pair_focused / context_infer_temp=0.05, 60 + 60 trials, cpu_float64. 36 conditions = AIS {AdEx, minimal_na} × NMDA {off, on} × routing {learned, fixed, random} × task {P2, P3, P3-H}, plus 6 AMPA-matched learned-routing controls (NMDA off, AMPA raised to 13.75 nS/edge through synapse_overrides).

### 3.1 All 42 conditions

| Condition | AMPA nS/edge | NMDA nS/edge | Joint | B60 | Fgt | dAULC (pos/5) [95% CI] | silent |
|---|---:|---:|---:|---:|---:|---|---:|
| P2_adex_nmdaOff_learned | 3.4375 | 0.0000 | 0.9425 | 0.9650 | +0.0600 | +0.0950 (5/5) [+0.0408, +0.1492] | 35.3% |
| P2_adex_nmdaOn_learned | 13.7500 | 1.0875 | 0.9250 | 0.9500 | +0.0750 | +0.0050 (2/5) [−0.0539, +0.0639] | 0.0% |
| P2_minimal_na_nmdaOff_learned | 3.4375 | 0.0000 | 0.9700 | 0.9700 | +0.0050 | +0.0825 (5/5) [+0.0179, +0.1471] | 24.0% |
| P2_minimal_na_nmdaOn_learned | 13.7500 | 1.0875 | 0.9300 | 0.9400 | −0.0050 | +0.0425 (3/5) [−0.0596, +0.1446] | 0.2% |
| P2_adex_nmdaOff_fixed | 55.0000 | 0.0000 | 0.9700 | 0.9850 | +0.0250 | +0.0025 (1/5) [−0.0664, +0.0714] | 3.8% |
| P2_adex_nmdaOn_fixed | 55.0000 | 4.3500 | 0.9725 | 0.9800 | +0.0200 | +0.0087 (4/5) [−0.0402, +0.0577] | 3.8% |
| P2_minimal_na_nmdaOff_fixed | 55.0000 | 0.0000 | 0.9650 | 0.9700 | +0.0300 | −0.0400 (1/5) [−0.1309, +0.0509] | 0.7% |
| P2_minimal_na_nmdaOn_fixed | 55.0000 | 4.3500 | 0.9525 | 0.9650 | +0.0350 | −0.0075 (2/5) [−0.0816, +0.0666] | 0.3% |
| P2_adex_nmdaOff_random | 55.0000 | 0.0000 | 0.9700 | 0.9800 | +0.0250 | −0.0050 (1/5) [−0.0855, +0.0755] | 4.2% |
| P2_adex_nmdaOn_random | 55.0000 | 4.3500 | 0.9775 | 0.9900 | +0.0250 | −0.0163 (1/5) [−0.0485, +0.0160] | 3.3% |
| P2_minimal_na_nmdaOff_random | 55.0000 | 0.0000 | 0.9650 | 0.9750 | +0.0350 | −0.0400 (1/5) [−0.0972, +0.0172] | 0.7% |
| P2_minimal_na_nmdaOn_random | 55.0000 | 4.3500 | 0.9575 | 0.9700 | +0.0350 | −0.0400 (2/5) [−0.1133, +0.0333] | 0.5% |
| P2_adex_nmdaOff_ampaMatched_learned | 13.7500 | 0.0000 | 0.9225 | 0.9400 | +0.0750 | −0.0075 (3/5) [−0.1045, +0.0895] | 0.0% |
| P2_minimal_na_nmdaOff_ampaMatched_learned | 13.7500 | 0.0000 | 0.9175 | 0.9350 | +0.0200 | +0.0325 (3/5) [−0.0477, +0.1127] | 0.2% |
| P3_adex_nmdaOff_learned | 3.4375 | 0.0000 | 0.7925 | 0.9300 | +0.0000 | +0.0663 (5/5) [−0.0197, +0.1522] | 65.3% |
| P3_adex_nmdaOn_learned | 13.7500 | 1.0875 | 0.8000 | 0.8850 | −0.0450 | +0.1400 (4/5) [−0.0331, +0.3131] | 29.0% |
| P3_minimal_na_nmdaOff_learned | 3.4375 | 0.0000 | 0.6075 | 0.6150 | −0.0250 | +0.0387 (3/5) [−0.1597, +0.2372] | 49.7% |
| P3_minimal_na_nmdaOn_learned | 13.7500 | 1.0875 | 0.9250 | 0.9600 | −0.1050 | +0.1575 (5/5) [+0.0869, +0.2281] | 7.0% |
| P3_adex_nmdaOff_fixed | 55.0000 | 0.0000 | 0.9225 | 0.9650 | +0.0200 | −0.0013 (2/5) [−0.1026, +0.1001] | 49.5% |
| P3_adex_nmdaOn_fixed | 55.0000 | 4.3500 | 0.8975 | 0.9600 | +0.0300 | +0.0150 (3/5) [−0.1023, +0.1323] | 46.3% |
| P3_minimal_na_nmdaOff_fixed | 55.0000 | 0.0000 | 0.9000 | 0.9500 | +0.0300 | +0.0038 (2/5) [−0.0706, +0.0781] | 6.8% |
| P3_minimal_na_nmdaOn_fixed | 55.0000 | 4.3500 | 0.8950 | 0.9350 | +0.0400 | +0.0237 (3/5) [−0.0594, +0.1069] | 5.7% |
| P3_adex_nmdaOff_random | 55.0000 | 0.0000 | 0.9325 | 0.9700 | +0.0050 | +0.0212 (2/5) [−0.1097, +0.1522] | 43.7% |
| P3_adex_nmdaOn_random | 55.0000 | 4.3500 | 0.9225 | 0.9550 | +0.0200 | +0.0437 (3/5) [−0.0682, +0.1557] | 42.3% |
| P3_minimal_na_nmdaOff_random | 55.0000 | 0.0000 | 0.8875 | 0.9400 | +0.0650 | +0.0375 (3/5) [−0.0704, +0.1454] | 6.8% |
| P3_minimal_na_nmdaOn_random | 55.0000 | 4.3500 | 0.9000 | 0.9350 | +0.0300 | +0.0312 (2/5) [−0.0732, +0.1357] | 6.0% |
| P3_adex_nmdaOff_ampaMatched_learned | 13.7500 | 0.0000 | 0.8175 | 0.8650 | −0.0250 | +0.1350 (4/5) [−0.0074, +0.2774] | 29.7% |
| P3_minimal_na_nmdaOff_ampaMatched_learned | 13.7500 | 0.0000 | 0.9225 | 0.9600 | −0.1050 | +0.1212 (5/5) [+0.0397, +0.2028] | 8.3% |
| P3H_adex_nmdaOff_learned | 3.4375 | 0.0000 | 0.5825 | 0.5250 | −0.0450 | +0.0388 (3/5) [−0.0838, +0.1613] | 58.2% |
| P3H_adex_nmdaOn_learned | 13.7500 | 1.0875 | 0.6075 | 0.6450 | −0.0000 | +0.0188 (3/5) [−0.0761, +0.1136] | 19.7% |
| P3H_minimal_na_nmdaOff_learned | 3.4375 | 0.0000 | 0.6825 | 0.7500 | −0.0900 | +0.0412 (3/5) [−0.0428, +0.1253] | 41.5% |
| P3H_minimal_na_nmdaOn_learned | 13.7500 | 1.0875 | 0.7200 | 0.7150 | +0.0850 | +0.1375 (5/5) [+0.0824, +0.1926] | 0.0% |
| P3H_adex_nmdaOff_fixed | 55.0000 | 0.0000 | 0.7850 | 0.8200 | +0.0700 | +0.0613 (3/5) [−0.0954, +0.2179] | 38.5% |
| P3H_adex_nmdaOn_fixed | 55.0000 | 4.3500 | 0.7875 | 0.8000 | +0.0350 | +0.0487 (3/5) [−0.0280, +0.1255] | 35.0% |
| P3H_minimal_na_nmdaOff_fixed | 55.0000 | 0.0000 | 0.7800 | 0.8000 | +0.0800 | +0.0125 (3/5) [−0.0195, +0.0445] | 1.2% |
| P3H_minimal_na_nmdaOn_fixed | 55.0000 | 4.3500 | 0.7775 | 0.8100 | +0.0800 | +0.0138 (3/5) [−0.0128, +0.0403] | 0.3% |
| P3H_adex_nmdaOff_random | 55.0000 | 0.0000 | 0.7675 | 0.7650 | +0.0400 | +0.0087 (2/5) [−0.0918, +0.1093] | 30.8% |
| P3H_adex_nmdaOn_random | 55.0000 | 4.3500 | 0.7975 | 0.8200 | +0.0300 | +0.0237 (3/5) [−0.1044, +0.1519] | 32.8% |
| P3H_minimal_na_nmdaOff_random | 55.0000 | 0.0000 | 0.7825 | 0.8050 | +0.0700 | +0.0338 (4/5) [−0.0164, +0.0839] | 1.3% |
| P3H_minimal_na_nmdaOn_random | 55.0000 | 4.3500 | 0.7825 | 0.8000 | +0.0750 | +0.0413 (5/5) [+0.0015, +0.0810] | 0.3% |
| P3H_adex_nmdaOff_ampaMatched_learned | 13.7500 | 0.0000 | 0.6575 | 0.7250 | +0.0350 | +0.1250 (5/5) [+0.0119, +0.2381] | 24.2% |
| P3H_minimal_na_nmdaOff_ampaMatched_learned | 13.7500 | 0.0000 | 0.7325 | 0.7200 | +0.0600 | +0.1338 (5/5) [+0.0541, +0.2134] | 0.0% |

### 3.2 Factorial effects, as wired in 5C.7 (learned routing: "NMDA on" also means AMPA 13.75 instead of 3.4375)

Paired across seeds, 95% t intervals (df = 4).

| Cell | Metric | AIS main (minimal_na - AdEx) | NMDA main (on - off) | AIS x NMDA |
|---|---|---|---|---|
| P2_learned | dAULC | +0.0125 [−0.0325, +0.0575] | −0.0650 [−0.1661, +0.0361] | +0.0500 [−0.0057, +0.1057] |
| P2_learned | B60 | −0.0025 [−0.0361, +0.0311] | −0.0225 [−0.0561, +0.0111] | −0.0150 [−0.0504, +0.0204] |
| P2_learned | Joint | +0.0162 [−0.0191, +0.0516] | −0.0287 [−0.0439, −0.0136] | −0.0225 [−0.1064, +0.0614] |
| P2_learned | Fgt | −0.0675 [−0.1348, −0.0002] | +0.0025 [−0.0329, +0.0379] | −0.0250 [−0.1411, +0.0911] |
| P2_learned | silent_rate_all | −0.0558 [−0.1099, −0.0017] | −0.2958 [−0.3657, −0.2259] | +0.1150 [+0.0032, +0.2268] |
| P2_fixed | dAULC | −0.0294 [−0.1485, +0.0897] | +0.0194 [−0.0148, +0.0536] | +0.0263 [−0.0091, +0.0616] |
| P2_fixed | B60 | −0.0150 [−0.0352, +0.0052] | −0.0050 [−0.0135, +0.0035] | +0.0000 [−0.0219, +0.0219] |
| P2_fixed | Joint | −0.0125 [−0.0290, +0.0040] | −0.0050 [−0.0151, +0.0051] | −0.0150 [−0.0405, +0.0105] |
| P2_fixed | Fgt | +0.0100 [−0.0130, +0.0330] | +0.0000 [−0.0347, +0.0347] | +0.0100 [−0.0648, +0.0848] |
| P2_fixed | silent_rate_all | −0.0333 [−0.0712, +0.0045] | −0.0017 [−0.0076, +0.0042] | −0.0033 [−0.0090, +0.0023] |
| P2_random | dAULC | −0.0294 [−0.1080, +0.0492] | −0.0056 [−0.0468, +0.0356] | +0.0113 [−0.0358, +0.0583] |
| P2_random | B60 | −0.0125 [−0.0370, +0.0120] | +0.0025 [−0.0105, +0.0155] | −0.0150 [−0.0320, +0.0020] |
| P2_random | Joint | −0.0125 [−0.0290, +0.0040] | +0.0000 [−0.0123, +0.0123] | −0.0150 [−0.0449, +0.0149] |
| P2_random | Fgt | +0.0100 [−0.0130, +0.0330] | −0.0000 [−0.0155, +0.0155] | +0.0000 [−0.0694, +0.0694] |
| P2_random | silent_rate_all | −0.0317 [−0.0613, −0.0020] | −0.0050 [−0.0143, +0.0043] | +0.0067 [−0.0118, +0.0252] |
| P3_learned | dAULC | −0.0050 [−0.0603, +0.0503] | +0.0963 [+0.0065, +0.1860] | +0.0450 [−0.2832, +0.3732] |
| P3_learned | B60 | −0.1200 [−0.2167, −0.0233] | +0.1500 [+0.0359, +0.2641] | +0.3900 [+0.2150, +0.5650] |
| P3_learned | Joint | −0.0300 [−0.1284, +0.0684] | +0.1625 [+0.0462, +0.2788] | +0.3100 [+0.1482, +0.4718] |
| P3_learned | Fgt | −0.0425 [−0.1314, +0.0464] | −0.0625 [−0.1431, +0.0181] | −0.0350 [−0.3482, +0.2782] |
| P3_learned | silent_rate_all | −0.1883 [−0.3141, −0.0625] | −0.3950 [−0.4932, −0.2968] | −0.0633 [−0.2460, +0.1194] |
| P3_fixed | dAULC | +0.0069 [−0.0990, +0.1128] | +0.0181 [−0.0110, +0.0472] | +0.0037 [−0.0133, +0.0208] |
| P3_fixed | B60 | −0.0200 [−0.0797, +0.0397] | −0.0100 [−0.0378, +0.0178] | −0.0100 [−0.1211, +0.1011] |
| P3_fixed | Joint | −0.0125 [−0.0721, +0.0471] | −0.0150 [−0.0504, +0.0204] | +0.0200 [−0.0603, +0.1003] |
| P3_fixed | Fgt | +0.0100 [−0.1311, +0.1511] | +0.0100 [−0.0302, +0.0502] | −0.0000 [−0.0850, +0.0850] |
| P3_fixed | silent_rate_all | −0.4167 [−0.5096, −0.3237] | −0.0217 [−0.0501, +0.0068] | +0.0200 [−0.0283, +0.0683] |
| P3_random | dAULC | +0.0019 [−0.1245, +0.1283] | +0.0081 [−0.0191, +0.0354] | −0.0287 [−0.0780, +0.0205] |
| P3_random | B60 | −0.0250 [−0.0646, +0.0146] | −0.0100 [−0.0471, +0.0271] | +0.0100 [−0.0371, +0.0571] |
| P3_random | Joint | −0.0338 [−0.1206, +0.0531] | +0.0012 [−0.0332, +0.0357] | +0.0225 [−0.0206, +0.0656] |
| P3_random | Fgt | +0.0350 [−0.1140, +0.1840] | −0.0100 [−0.0642, +0.0442] | −0.0500 [−0.1702, +0.0702] |
| P3_random | silent_rate_all | −0.3658 [−0.4631, −0.2686] | −0.0108 [−0.0320, +0.0104] | +0.0050 [−0.0348, +0.0448] |
| P3H_learned | dAULC | +0.0606 [−0.0074, +0.1287] | +0.0381 [−0.0745, +0.1508] | +0.1163 [+0.0272, +0.2053] |
| P3H_learned | B60 | +0.1475 [+0.0143, +0.2807] | +0.0425 [−0.0940, +0.1790] | −0.1550 [−0.3716, +0.0616] |
| P3H_learned | Joint | +0.1062 [+0.0296, +0.1829] | +0.0313 [−0.0418, +0.1043] | +0.0125 [−0.1890, +0.2140] |
| P3H_learned | Fgt | +0.0200 [−0.1299, +0.1699] | +0.1100 [−0.0016, +0.2216] | +0.1300 [−0.0752, +0.3352] |
| P3H_learned | silent_rate_all | −0.1817 [−0.2323, −0.1310] | −0.4000 [−0.4864, −0.3136] | −0.0300 [−0.1656, +0.1056] |
| P3H_fixed | dAULC | −0.0419 [−0.1547, +0.0709] | −0.0056 [−0.0508, +0.0396] | +0.0138 [−0.0739, +0.1014] |
| P3H_fixed | B60 | −0.0050 [−0.0469, +0.0369] | −0.0050 [−0.0227, +0.0127] | +0.0300 [−0.0561, +0.1161] |
| P3H_fixed | Joint | −0.0075 [−0.0461, +0.0311] | −0.0000 [−0.0306, +0.0306] | −0.0050 [−0.0548, +0.0448] |
| P3H_fixed | Fgt | +0.0275 [−0.0703, +0.1253] | −0.0175 [−0.0673, +0.0323] | +0.0350 [−0.0121, +0.0821] |
| P3H_fixed | silent_rate_all | −0.3600 [−0.4431, −0.2769] | −0.0217 [−0.0610, +0.0176] | +0.0267 [−0.0334, +0.0867] |
| P3H_random | dAULC | +0.0213 [−0.0655, +0.1080] | +0.0112 [−0.0409, +0.0634] | −0.0075 [−0.1312, +0.1162] |
| P3H_random | B60 | +0.0100 [−0.0344, +0.0544] | +0.0250 [−0.0130, +0.0630] | −0.0600 [−0.1620, +0.0420] |
| P3H_random | Joint | −0.0000 [−0.0485, +0.0485] | +0.0150 [−0.0105, +0.0405] | −0.0300 [−0.0991, +0.0391] |
| P3H_random | Fgt | +0.0375 [−0.0613, +0.1363] | −0.0025 [−0.0324, +0.0274] | +0.0150 [−0.1380, +0.1680] |
| P3H_random | silent_rate_all | −0.3100 [−0.3802, −0.2398] | +0.0050 [−0.0315, +0.0415] | −0.0300 [−0.1004, +0.0404] |

### 3.3 Factorial effects, AMPA-matched learned routing (all four cells at 13.75 nS/edge)

| Cell | Metric | AIS main (minimal_na - AdEx) | NMDA main (on - off) | AIS x NMDA |
|---|---|---|---|---|
| P2 | dAULC | +0.0388 [+0.0049, +0.0726] | +0.0113 [−0.0075, +0.0300] | −0.0025 [−0.0869, +0.0819] |
| P2 | B60 | −0.0075 [−0.0310, +0.0160] | +0.0075 [−0.0160, +0.0310] | −0.0050 [−0.0310, +0.0210] |
| P2 | Joint | +0.0000 [−0.0439, +0.0439] | +0.0075 [−0.0185, +0.0335] | +0.0100 [−0.0218, +0.0418] |
| P2 | Fgt | −0.0675 [−0.1348, −0.0002] | −0.0125 [−0.0536, +0.0286] | −0.0250 [−0.0944, +0.0444] |
| P2 | silent_rate_all | +0.0017 [−0.0030, +0.0063] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| P3 | dAULC | +0.0019 [−0.1306, +0.1343] | +0.0206 [−0.1036, +0.1448] | +0.0313 [−0.1959, +0.2584] |
| P3 | B60 | +0.0850 [−0.0369, +0.2069] | +0.0100 [−0.0890, +0.1090] | −0.0200 [−0.2475, +0.2075] |
| P3 | Joint | +0.1150 [−0.0153, +0.2453] | −0.0075 [−0.0997, +0.0847] | +0.0200 [−0.1864, +0.2264] |
| P3 | Fgt | −0.0700 [−0.1709, +0.0309] | −0.0100 [−0.1040, +0.0840] | +0.0200 [−0.1828, +0.2228] |
| P3 | silent_rate_all | −0.2167 [−0.3799, −0.0534] | −0.0100 [−0.0414, +0.0214] | −0.0067 [−0.0785, +0.0652] |
| P3H | dAULC | +0.0638 [−0.0089, +0.1364] | −0.0512 [−0.1171, +0.0146] | +0.1100 [−0.0207, +0.2407] |
| P3H | B60 | +0.0325 [−0.1670, +0.2320] | −0.0425 [−0.1071, +0.0221] | +0.0750 [−0.0585, +0.2085] |
| P3H | Joint | +0.0937 [−0.0589, +0.2464] | −0.0312 [−0.0676, +0.0051] | +0.0375 [−0.0302, +0.1052] |
| P3H | Fgt | +0.0550 [−0.1346, +0.2446] | −0.0050 [−0.0407, +0.0307] | +0.0600 [+0.0246, +0.0954] |
| P3H | silent_rate_all | −0.2192 [−0.3100, −0.1283] | −0.0225 [−0.0500, +0.0050] | +0.0450 [−0.0100, +0.1000] |

### 3.4 AMPA 4× jump effect (learned routing, NMDA off: 13.75 minus 3.4375 nS/edge)

| Cell | dAULC | B60 | Joint | Fgt | silent |
|---|---|---|---|---|---|
| P2_adex | −0.1025 [−0.2199, +0.0149] | −0.0250 [−0.0560, +0.0060] | −0.0200 [−0.0619, +0.0219] | +0.0150 [−0.0204, +0.0504] | −0.3533 [−0.4741, −0.2325] |
| P2_minimal_na | −0.0500 [−0.1452, +0.0452] | −0.0350 [−0.0628, −0.0072] | −0.0525 [−0.1044, −0.0006] | +0.0150 [−0.0128, +0.0428] | −0.2383 [−0.2761, −0.2006] |
| P3_adex | +0.0688 [−0.1475, +0.2850] | −0.0650 [−0.2873, +0.1573] | +0.0250 [−0.1704, +0.2204] | −0.0250 [−0.1907, +0.1407] | −0.3567 [−0.4967, −0.2166] |
| P3_minimal_na | +0.0825 [−0.1777, +0.3427] | +0.3450 [+0.1494, +0.5406] | +0.3150 [+0.1459, +0.4841] | −0.0800 [−0.3238, +0.1638] | −0.4133 [−0.5630, −0.2636] |
| P3H_adex | +0.0863 [−0.0809, +0.2534] | +0.2000 [−0.0750, +0.4750] | +0.0750 [−0.0731, +0.2231] | +0.0800 [−0.0774, +0.2374] | −0.3400 [−0.4129, −0.2671] |
| P3H_minimal_na | +0.0925 [−0.0366, +0.2216] | −0.0300 [−0.0705, +0.0105] | +0.0500 [−0.0306, +0.1306] | +0.1500 [−0.0375, +0.3375] | −0.4150 [−0.5144, −0.3156] |

### 3.5 Paired deconfounding contrasts (learned routing)

| Task | Contrast | ddAULC (pos/5) [95% CI] | dB60 [95% CI] | dJoint [95% CI] | dFgt [95% CI] | dsilent [95% CI] |
|---|---|---|---|---|---|---|
| P2 | NMDA on - off, AMPA matched 13.75, minimal_na | +0.0100 (3/5) [−0.0223, +0.0423] | +0.0050 [−0.0290, +0.0390] | +0.0125 [−0.0255, +0.0505] | −0.0250 [−0.0978, +0.0478] | +0.0000 [+0.0000, +0.0000] |
| P2 | NMDA on - off, AMPA matched 13.75, AdEx | +0.0125 (2/5) [−0.0443, +0.0693] | +0.0100 [−0.0070, +0.0270] | +0.0025 [−0.0177, +0.0227] | +0.0000 [−0.0219, +0.0219] | +0.0000 [+0.0000, +0.0000] |
| P2 | AMPA 3.4375 -> 13.75, NMDA off, minimal_na | −0.0500 (1/5) [−0.1452, +0.0452] | −0.0350 [−0.0628, −0.0072] | −0.0525 [−0.1044, −0.0006] | +0.0150 [−0.0128, +0.0428] | −0.2383 [−0.2761, −0.2006] |
| P2 | AMPA 3.4375 -> 13.75, NMDA off, AdEx | −0.1025 (1/5) [−0.2199, +0.0149] | −0.0250 [−0.0560, +0.0060] | −0.0200 [−0.0619, +0.0219] | +0.0150 [−0.0204, +0.0504] | −0.3533 [−0.4741, −0.2325] |
| P2 | As wired: NMDA on - off (includes AMPA jump), minimal_na | −0.0400 (1/5) [−0.1521, +0.0721] | −0.0300 [−0.0705, +0.0105] | −0.0400 [−0.0754, −0.0046] | −0.0100 [−0.0909, +0.0709] | −0.2383 [−0.2761, −0.2006] |
| P2 | As wired: NMDA on - off (includes AMPA jump), AdEx | −0.0900 (1/5) [−0.1870, +0.0070] | −0.0150 [−0.0504, +0.0204] | −0.0175 [−0.0697, +0.0347] | +0.0150 [−0.0369, +0.0669] | −0.3533 [−0.4741, −0.2325] |
| P2 | AIS minimal_na - AdEx at 3.4375, NMDA off | −0.0125 (2/5) [−0.0713, +0.0463] | +0.0050 [−0.0355, +0.0455] | +0.0275 [−0.0320, +0.0870] | −0.0550 [−0.1439, +0.0339] | −0.1133 [−0.2232, −0.0034] |
| P2 | AIS minimal_na - AdEx at 13.75, NMDA off | +0.0400 (4/5) [−0.0210, +0.1010] | −0.0050 [−0.0189, +0.0089] | −0.0050 [−0.0483, +0.0383] | −0.0550 [−0.1147, +0.0047] | +0.0017 [−0.0030, +0.0063] |
| P2 | AIS minimal_na - AdEx at 13.75, NMDA on | +0.0375 (4/5) [−0.0087, +0.0837] | −0.0100 [−0.0454, +0.0254] | +0.0050 [−0.0448, +0.0548] | −0.0800 [−0.1689, +0.0089] | +0.0017 [−0.0030, +0.0063] |
| P3 | NMDA on - off, AMPA matched 13.75, minimal_na | +0.0363 (4/5) [−0.0133, +0.0858] | +0.0000 [−0.0581, +0.0581] | +0.0025 [−0.0105, +0.0155] | +0.0000 [−0.0791, +0.0791] | −0.0133 [−0.0272, +0.0005] |
| P3 | NMDA on - off, AMPA matched 13.75, AdEx | +0.0050 (2/5) [−0.2278, +0.2378] | +0.0200 [−0.1852, +0.2252] | −0.0175 [−0.2128, +0.1778] | −0.0200 [−0.1989, +0.1589] | −0.0067 [−0.0727, +0.0593] |
| P3 | AMPA 3.4375 -> 13.75, NMDA off, minimal_na | +0.0825 (3/5) [−0.1777, +0.3427] | +0.3450 [+0.1494, +0.5406] | +0.3150 [+0.1459, +0.4841] | −0.0800 [−0.3238, +0.1638] | −0.4133 [−0.5630, −0.2636] |
| P3 | AMPA 3.4375 -> 13.75, NMDA off, AdEx | +0.0688 (4/5) [−0.1475, +0.2850] | −0.0650 [−0.2873, +0.1573] | +0.0250 [−0.1704, +0.2204] | −0.0250 [−0.1907, +0.1407] | −0.3567 [−0.4967, −0.2166] |
| P3 | As wired: NMDA on - off (includes AMPA jump), minimal_na | +0.1188 (4/5) [−0.1086, +0.3461] | +0.3450 [+0.1689, +0.5211] | +0.3175 [+0.1459, +0.4891] | −0.0800 [−0.2642, +0.1042] | −0.4267 [−0.5818, −0.2716] |
| P3 | As wired: NMDA on - off (includes AMPA jump), AdEx | +0.0737 (4/5) [−0.0615, +0.2090] | −0.0450 [−0.1465, +0.0565] | +0.0075 [−0.0958, +0.1108] | −0.0450 [−0.2127, +0.1227] | −0.3633 [−0.4725, −0.2542] |
| P3 | AIS minimal_na - AdEx at 3.4375, NMDA off | −0.0275 (3/5) [−0.1835, +0.1285] | −0.3150 [−0.4914, −0.1386] | −0.1850 [−0.3187, −0.0513] | −0.0250 [−0.2445, +0.1945] | −0.1567 [−0.3040, −0.0094] |
| P3 | AIS minimal_na - AdEx at 13.75, NMDA off | −0.0138 (2/5) [−0.1726, +0.1451] | +0.0950 [−0.1346, +0.3246] | +0.1050 [−0.0967, +0.3067] | −0.0800 [−0.2358, +0.0758] | −0.2133 [−0.3844, −0.0423] |
| P3 | AIS minimal_na - AdEx at 13.75, NMDA on | +0.0175 (3/5) [−0.1713, +0.2063] | +0.0750 [+0.0212, +0.1288] | +0.1250 [+0.0043, +0.2457] | −0.0600 [−0.1891, +0.0691] | −0.2200 [−0.3832, −0.0568] |
| P3H | NMDA on - off, AMPA matched 13.75, minimal_na | +0.0038 (3/5) [−0.0235, +0.0310] | −0.0050 [−0.0310, +0.0210] | −0.0125 [−0.0235, −0.0015] | +0.0250 [−0.0060, +0.0560] | +0.0000 [+0.0000, +0.0000] |
| P3H | NMDA on - off, AMPA matched 13.75, AdEx | −0.1062 (0/5) [−0.2346, +0.0221] | −0.0800 [−0.2087, +0.0487] | −0.0500 [−0.1194, +0.0194] | −0.0350 [−0.0821, +0.0121] | −0.0450 [−0.1000, +0.0100] |
| P3H | AMPA 3.4375 -> 13.75, NMDA off, minimal_na | +0.0925 (4/5) [−0.0366, +0.2216] | −0.0300 [−0.0705, +0.0105] | +0.0500 [−0.0306, +0.1306] | +0.1500 [−0.0375, +0.3375] | −0.4150 [−0.5144, −0.3156] |
| P3H | AMPA 3.4375 -> 13.75, NMDA off, AdEx | +0.0863 (4/5) [−0.0809, +0.2534] | +0.2000 [−0.0750, +0.4750] | +0.0750 [−0.0731, +0.2231] | +0.0800 [−0.0774, +0.2374] | −0.3400 [−0.4129, −0.2671] |
| P3H | As wired: NMDA on - off (includes AMPA jump), minimal_na | +0.0963 (4/5) [−0.0129, +0.2054] | −0.0350 [−0.0821, +0.0121] | +0.0375 [−0.0454, +0.1204] | +0.1750 [+0.0022, +0.3478] | −0.4150 [−0.5144, −0.3156] |
| P3H | As wired: NMDA on - off (includes AMPA jump), AdEx | −0.0200 (2/5) [−0.1521, +0.1121] | +0.1200 [−0.1218, +0.3618] | +0.0250 [−0.1302, +0.1802] | +0.0450 [−0.0819, +0.1719] | −0.3850 [−0.5044, −0.2656] |
| P3H | AIS minimal_na - AdEx at 3.4375, NMDA off | +0.0025 (3/5) [−0.0675, +0.0725] | +0.2250 [+0.1109, +0.3391] | +0.1000 [+0.0575, +0.1425] | −0.0450 [−0.2305, +0.1405] | −0.1667 [−0.2118, −0.1216] |
| P3H | AIS minimal_na - AdEx at 13.75, NMDA off | +0.0087 (3/5) [−0.0950, +0.1125] | −0.0050 [−0.2114, +0.2014] | +0.0750 [−0.0616, +0.2116] | +0.0250 [−0.1774, +0.2274] | −0.2417 [−0.3173, −0.1660] |
| P3H | AIS minimal_na - AdEx at 13.75, NMDA on | +0.1187 (5/5) [+0.0274, +0.2101] | +0.0700 [−0.1444, +0.2844] | +0.1125 [−0.0614, +0.2864] | +0.0850 [−0.0928, +0.2628] | −0.1967 [−0.3075, −0.0858] |

### 3.6 Reading

- **Observation.** On P3-H with learned routing and minimal_na, the as-wired change from NMDA off to NMDA on raised dAULC from +0.0412 to +0.1375 (+0.0963, CI [−0.0129, +0.2054]). With AMPA held at 13.75 and NMDA off, dAULC is already +0.1338 (5/5, CI [+0.0541, +0.2134]), B60 0.720. Adding NMDA on top of that changes dAULC by +0.0038 (CI [−0.0235, +0.0310]) and B60 by −0.0050.
- **Observation.** With AdEx at matched 13.75 nS, NMDA off gives dAULC +0.1250 (5/5) and B60 0.725; adding NMDA lowers dAULC to +0.0188 (change −0.1062, 0/5 seeds positive, CI [−0.2346, +0.0221]).
- **Observation.** On P2, raising AMPA from 3.4375 to 13.75 with NMDA off lowers Joint by −0.0525 (CI [−0.1044, −0.0006]) for minimal_na and lowers dAULC for both AIS types. At matched AMPA, NMDA changes P2 dAULC by only +0.0100 (minimal_na) and +0.0125 (AdEx).
- **Observation.** On P3 with minimal_na, the AMPA jump raises B60 by +0.3450 (CI [+0.1494, +0.5406]) and Joint by +0.3150; at matched AMPA, NMDA adds +0.0363 dAULC (CI [−0.0133, +0.0858]).
- **Observation.** Under fixed and randomized routing (where AMPA is 55 nS in both branches), the NMDA main effects on dAULC, B60 and Joint are small and every CI includes 0. The minimal_na AIS reduces silent trials there (e.g. P3 fixed AIS main effect on silence −0.4167).
- **Interpretation.** The 5C.7 P3-H gain attributed to "minimal_na + NMDA" is carried mainly by the 4× AMPA drive that came with the opt-in branch, not by NMDA. NMDA itself adds essentially nothing on P3-H with minimal_na and hurts with AdEx. The minimal_na AIS mainly reduces silence; at matched AMPA without NMDA its dAULC advantage over AdEx on P3-H is +0.0087 (CI [−0.0950, +0.1125]).
- **Caveat.** On the 5 WP1 seeds the P3-H AMPA-jump contrast for dAULC is +0.0925 with CI [−0.0366, +0.2216]. The 10-seed WP5 replication gives +0.1000 with CI [+0.0386, +0.1614] (Section 8).

---

## 4. WP2 — temporal information bottleneck on P3-H (seeds 2841–2845)

Decoder protocol: Standardized L2-regularized linear Ridge (lam=1.0) and RBF-kernel Ridge (gamma=1/d, lam=1.0), fitted strictly on Task B train split (60 trials) and scored on identical held-out Task B test split (40 trials), zero test-label leakage.

Each cell shows linear decoding accuracy with 95% CI, then the RBF-kernel check.

| Stage | dim | minimal_na + NMDA | minimal_na, AMPA-matched, NMDA off | AdEx + NMDA | AdEx, NMDA off (3.4375) |
|---|---:|---|---|---|---|
| stage1_input_events | 16 | 0.965 [+0.9372, +0.9928] / RBF 0.950 | 0.965 [+0.9372, +0.9928] / RBF 0.950 | 0.965 [+0.9372, +0.9928] / RBF 0.950 | 0.965 [+0.9372, +0.9928] / RBF 0.950 |
| stage2_synapse_conductance | 70 | 0.945 [+0.8777, +1.0123] / RBF 0.905 | 0.890 [+0.8256, +0.9544] / RBF 0.900 | 0.905 [+0.8247, +0.9853] / RBF 0.825 | 0.880 [+0.8340, +0.9260] / RBF 0.745 |
| stage3_dendritic_voltage | 40 | 0.880 [+0.7858, +0.9742] / RBF 0.885 | 0.850 [+0.7772, +0.9228] / RBF 0.845 | 0.835 [+0.7176, +0.9524] / RBF 0.780 | 0.825 [+0.7459, +0.9041] / RBF 0.715 |
| stage4_somatic_voltage | 10 | 0.805 [+0.7161, +0.8939] / RBF 0.825 | 0.820 [+0.7397, +0.9003] / RBF 0.815 | 0.755 [+0.5961, +0.9139] / RBF 0.765 | 0.695 [+0.5760, +0.8140] / RBF 0.670 |
| stage5_ais_voltage | 10 | 0.715 [+0.5897, +0.8403] / RBF 0.760 | 0.700 [+0.6095, +0.7905] / RBF 0.750 | 0.770 [+0.6758, +0.8642] / RBF 0.770 | 0.640 [+0.4886, +0.7914] / RBF 0.630 |
| stage6_output_spike_count | 2 | 0.495 [+0.4314, +0.5586] / RBF 0.480 | 0.495 [+0.4209, +0.5691] / RBF 0.500 | 0.710 [+0.5434, +0.8766] / RBF 0.715 | 0.585 [+0.5680, +0.6020] / RBF 0.570 |
| stage7_output_spike_timing | 13 | 0.700 [+0.5612, +0.8388] / RBF 0.750 | 0.705 [+0.5672, +0.8428] / RBF 0.735 | 0.705 [+0.5289, +0.8811] / RBF 0.715 | 0.610 [+0.5581, +0.6619] / RBF 0.545 |
| stage8a_readout_features | 24 | 0.830 [+0.7559, +0.9041] / RBF 0.760 | 0.835 [+0.7706, +0.8994] / RBF 0.755 | 0.835 [+0.7602, +0.9098] / RBF 0.805 | 0.820 [+0.7051, +0.9349] / RBF 0.700 |
| stage8b_readout_logits | 2 | 0.780 [+0.7540, +0.8060] / RBF 0.760 | 0.770 [+0.7295, +0.8105] / RBF 0.765 | 0.740 [+0.6001, +0.8799] / RBF 0.710 | 0.605 [+0.4131, +0.7969] / RBF 0.600 |
| Network test accuracy (online readout) | - | 0.715 [+0.6631, +0.7669] | 0.730 [+0.6895, +0.7705] | 0.665 [+0.4900, +0.8400] | 0.530 [+0.4261, +0.6339] |

Error breakdown over 5 seeds (200 test trials per condition):

- P3H_minimal_na_nmdaOn_learned: {"n_err": 57, "err_both_silent": 0, "err_tie_spikes": 37, "err_right_spike_winner": 9, "err_wrong_spike_winner": 11}
- P3H_minimal_na_nmdaOff_ampaMatched_learned: {"n_err": 54, "err_both_silent": 0, "err_tie_spikes": 34, "err_right_spike_winner": 7, "err_wrong_spike_winner": 13}
- P3H_adex_nmdaOn_learned: {"n_err": 67, "err_both_silent": 13, "err_tie_spikes": 1, "err_right_spike_winner": 31, "err_wrong_spike_winner": 22}
- P3H_adex_nmdaOff_learned: {"n_err": 94, "err_both_silent": 51, "err_tie_spikes": 3, "err_right_spike_winner": 20, "err_wrong_spike_winner": 20}

**Observation.** For minimal_na + NMDA, order is decodable at 0.965 in the input events, 0.945 in synaptic conductance, 0.880 in dendritic voltage, 0.805 in somatic voltage and 0.715 at the AIS. Output spike **count** is at chance (0.495), spike **timing** keeps 0.700, the readout features hold 0.830, the readout logits 0.780, and the online-trained network reaches 0.715. The AMPA-matched NMDA-off run is nearly identical (conductance 0.890, dendrite 0.850, soma 0.820, AIS 0.700, count 0.495, timing 0.705, features 0.835, network 0.730). AdEx + NMDA keeps 0.710 in spike count.

**Observation.** For both minimal_na conditions, most errors are spike-count ties (37/57 and 34/54), with no silent errors. For AdEx, errors are mostly silent trials (51/94 for AdEx NMDA off) or the wrong spike winner.

**Interpretation.** There are two separate leaks on P3-H:
1. **Dendrite → soma → AIS:** about 16.5 points of linearly decodable order are lost between dendritic voltage (0.880) and AIS voltage (0.715) for minimal_na + NMDA (15.0 points for the AMPA-matched run). With minimal_na the spike count then carries none of it, because the cell fires the same number of spikes for either order; the order that survives is in spike timing.
2. **Readout / online learning:** the readout features hold 0.830, but the online-trained readout reaches 0.715 (logits decode at 0.780), so roughly 6–11 points that are already linearly available are not used.

**Engineering hypothesis (not tested in 5C.8):** part of the remaining P3-H gap is a learning/readout problem rather than a neuron problem, and the minimal_na spike-count code discards order that spike timing retains. Any change here is Damian's decision.

---

## 5. WP3 — human synapse-profile decomposition

### 5.1 Reproduction of the 5C.7 profile runs (seeds 831–835)

| 5C.7 condition | dAULC | B60 | Exact match | max abs diff |
|---|---:|---:|---|---:|
| P3 full Hunt fi8 learned | −0.1287 | 0.765 | yes | 0.00e+00 |
| P3-H full Hunt fi8 learned | −0.0125 | 0.660 | yes | 0.00e+00 |
| P3 full Planert fi8 learned | −0.0763 | 0.700 | yes | 0.00e+00 |
| P3-H full Planert fi8 learned | −0.0500 | 0.600 | yes | 0.00e+00 |

### 5.2 Single-property ablations (fresh seeds 2841–2845, learned routing, minimal_na)

Each ablation changes one property of the full profile (fan-in 8) toward the default synapse. "Swap AMPA g to default" raises effective AMPA to 13.75 nS/edge. The Hunt profile already uses delay 1.0 ms, the default value, so there is no Hunt delay swap. Fan-in changes are lumped conductance scaling (Section 5.4).

| Condition | routing | AMPA nS/edge | NMDA nS/edge | Joint | B60 | Fgt | dAULC (pos/5) [95% CI] | silent | ddAULC vs full fi8 [95% CI] | dB60 vs full fi8 [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| P3_hunt_full_fi8 | learned | 2.700 | 8.700 | 0.6125 | 0.6650 | −0.0000 | −0.1475 (0/5) [−0.2958, +0.0008] | 16.2% | baseline | baseline |
| P3_hunt_swap_ampa_g_to_default | learned | 13.750 | 8.700 | 0.8575 | 0.8700 | −0.0600 | +0.1413 (5/5) [+0.0637, +0.2188] | 4.3% | +0.2888 [+0.1806, +0.3969] | +0.2050 [−0.0388, +0.4488] |
| P3_hunt_swap_nmda_g_to_default | learned | 2.700 | 1.087 | 0.5975 | 0.6100 | +0.0000 | +0.0100 (2/5) [−0.0286, +0.0486] | 43.2% | +0.1575 [+0.0120, +0.3030] | −0.0550 [−0.2339, +0.1239] |
| P3_hunt_ablate_nmda_off | learned | 2.700 | 0.000 | 0.6175 | 0.6450 | +0.0950 | −0.0025 (2/5) [−0.1637, +0.1587] | 54.2% | +0.1450 [−0.1391, +0.4291] | −0.0200 [−0.1863, +0.1463] |
| P3_hunt_swap_ampa_kinetics_to_default | learned | 2.700 | 8.700 | 0.7025 | 0.7550 | +0.0250 | −0.1400 (0/5) [−0.2080, −0.0720] | 14.8% | +0.0075 [−0.0900, +0.1050] | +0.0900 [−0.2224, +0.4024] |
| P3_hunt_swap_nmda_kinetics_fast | learned | 2.700 | 8.700 | 0.6250 | 0.7000 | +0.0700 | −0.1388 (0/5) [−0.2191, −0.0584] | 24.2% | +0.0087 [−0.2030, +0.2205] | +0.0350 [−0.1414, +0.2114] |
| P3_hunt_swap_stp_to_default | learned | 2.700 | 8.700 | 0.5975 | 0.6150 | +0.0050 | −0.0362 (3/5) [−0.1245, +0.0520] | 21.3% | +0.1113 [−0.0495, +0.2720] | −0.0500 [−0.1553, +0.0553] |
| P3_hunt_fan_in_4 | learned | 1.350 | 4.350 | 0.7825 | 0.8250 | +0.0050 | +0.0475 (4/5) [−0.1350, +0.2300] | 40.5% | +0.1950 [−0.0509, +0.4409] | +0.1600 [−0.0739, +0.3939] |
| P3_hunt_fan_in_1 | learned | 0.338 | 1.087 | 0.6100 | 0.6600 | +0.0650 | +0.0600 (4/5) [−0.0393, +0.1593] | 100.0% | +0.2075 [−0.0355, +0.4505] | −0.0050 [−0.1713, +0.1613] |
| P3_hunt_fixed_routing | fixed | 10.800 | 34.800 | 0.9150 | 0.9150 | −0.0250 | −0.0663 (2/5) [−0.1905, +0.0580] | 29.8% | +0.0813 [−0.0841, +0.2466] | +0.2500 [+0.1028, +0.3972] |
| P3_planert_full_fi8 | learned | 5.200 | 7.000 | 0.7000 | 0.7100 | −0.0250 | −0.0600 (0/5) [−0.1287, +0.0087] | 25.2% | baseline | baseline |
| P3_planert_swap_ampa_g_to_default | learned | 13.750 | 7.000 | 0.8600 | 0.8750 | −0.0700 | +0.0600 (4/5) [−0.0329, +0.1529] | 14.7% | +0.1200 [−0.0086, +0.2486] | +0.1650 [−0.0357, +0.3657] |
| P3_planert_swap_nmda_g_to_default | learned | 5.200 | 1.087 | 0.6425 | 0.7200 | +0.0300 | +0.0225 (3/5) [−0.1207, +0.1657] | 36.5% | +0.0825 [−0.1108, +0.2758] | +0.0100 [−0.1580, +0.1780] |
| P3_planert_ablate_nmda_off | learned | 5.200 | 0.000 | 0.6900 | 0.7600 | +0.0050 | +0.0575 (4/5) [−0.0200, +0.1350] | 41.0% | +0.1175 [−0.0265, +0.2615] | +0.0500 [−0.0482, +0.1482] |
| P3_planert_swap_ampa_kinetics_to_default | learned | 5.200 | 7.000 | 0.6600 | 0.7250 | −0.0200 | −0.0763 (1/5) [−0.1449, −0.0076] | 24.0% | −0.0163 [−0.1481, +0.1156] | +0.0150 [−0.2489, +0.2789] |
| P3_planert_swap_nmda_kinetics_fast | learned | 5.200 | 7.000 | 0.6975 | 0.7700 | +0.0350 | −0.0062 (2/5) [−0.1714, +0.1589] | 30.8% | +0.0538 [−0.1425, +0.2500] | +0.0600 [−0.1760, +0.2960] |
| P3_planert_swap_stp_to_default | learned | 5.200 | 7.000 | 0.8550 | 0.8750 | −0.1050 | +0.1000 (4/5) [−0.0058, +0.2058] | 21.5% | +0.1600 [+0.0199, +0.3001] | +0.1650 [−0.1225, +0.4525] |
| P3_planert_swap_delay_to_default | learned | 5.200 | 7.000 | 0.6975 | 0.7050 | −0.0800 | −0.0788 (0/5) [−0.1647, +0.0072] | 25.3% | −0.0187 [−0.0650, +0.0275] | −0.0050 [−0.0992, +0.0892] |
| P3_planert_fan_in_4 | learned | 2.600 | 3.500 | 0.6525 | 0.7150 | +0.0500 | −0.0312 (1/5) [−0.1111, +0.0486] | 47.3% | +0.0288 [−0.0429, +0.1004] | +0.0050 [−0.2781, +0.2881] |
| P3_planert_fan_in_1 | learned | 0.650 | 0.875 | 0.6175 | 0.6350 | +0.0650 | +0.0713 (4/5) [−0.0671, +0.2096] | 100.0% | +0.1313 [−0.0676, +0.3301] | −0.0750 [−0.3420, +0.1920] |
| P3_planert_fixed_routing | fixed | 20.800 | 28.000 | 0.9300 | 0.9450 | −0.0050 | −0.0363 (1/5) [−0.1462, +0.0737] | 30.0% | +0.0237 [−0.0986, +0.1461] | +0.2350 [+0.0901, +0.3799] |
| P3H_hunt_full_fi8 | learned | 2.700 | 8.700 | 0.6525 | 0.6800 | +0.0250 | +0.0588 (5/5) [−0.0027, +0.1202] | 17.3% | baseline | baseline |
| P3H_hunt_swap_ampa_g_to_default | learned | 13.750 | 8.700 | 0.7425 | 0.7400 | +0.0550 | +0.1525 (5/5) [+0.0980, +0.2070] | 0.0% | +0.0938 [−0.0010, +0.1885] | +0.0600 [−0.0294, +0.1494] |
| P3H_hunt_swap_nmda_g_to_default | learned | 2.700 | 1.087 | 0.6200 | 0.6600 | −0.0300 | +0.0675 (5/5) [−0.0084, +0.1434] | 40.7% | +0.0087 [−0.0190, +0.0365] | −0.0200 [−0.2216, +0.1816] |
| P3H_hunt_ablate_nmda_off | learned | 2.700 | 0.000 | 0.5900 | 0.6250 | +0.0550 | +0.0438 (4/5) [−0.0369, +0.1244] | 50.2% | −0.0150 [−0.0458, +0.0158] | −0.0550 [−0.2694, +0.1594] |
| P3H_hunt_swap_ampa_kinetics_to_default | learned | 2.700 | 8.700 | 0.5575 | 0.5350 | +0.0050 | −0.0425 (2/5) [−0.1670, +0.0820] | 14.8% | −0.1012 [−0.1791, −0.0234] | −0.1450 [−0.3594, +0.0694] |
| P3H_hunt_swap_nmda_kinetics_fast | learned | 2.700 | 8.700 | 0.6950 | 0.7150 | −0.0450 | +0.0413 (4/5) [−0.0742, +0.1567] | 20.5% | −0.0175 [−0.1096, +0.0746] | +0.0350 [−0.1066, +0.1766] |
| P3H_hunt_swap_stp_to_default | learned | 2.700 | 8.700 | 0.7300 | 0.7350 | −0.0350 | +0.0562 (3/5) [−0.0198, +0.1323] | 12.5% | −0.0025 [−0.1161, +0.1111] | +0.0550 [−0.0961, +0.2061] |
| P3H_hunt_fan_in_4 | learned | 1.350 | 4.350 | 0.5350 | 0.5300 | −0.0200 | +0.0237 (3/5) [−0.0690, +0.1165] | 37.0% | −0.0350 [−0.0943, +0.0243] | −0.1500 [−0.3524, +0.0524] |
| P3H_hunt_fan_in_1 | learned | 0.338 | 1.087 | 0.5425 | 0.5200 | −0.0600 | +0.0162 (2/5) [−0.0573, +0.0898] | 100.0% | −0.0425 [−0.0660, −0.0190] | −0.1600 [−0.3266, +0.0066] |
| P3H_hunt_fixed_routing | fixed | 10.800 | 34.800 | 0.7550 | 0.7800 | +0.0250 | +0.0375 (2/5) [−0.0672, +0.1422] | 15.7% | −0.0213 [−0.1413, +0.0988] | +0.1000 [−0.0053, +0.2053] |
| P3H_planert_full_fi8 | learned | 5.200 | 7.000 | 0.6850 | 0.7200 | +0.0800 | +0.0500 (4/5) [−0.1036, +0.2036] | 24.0% | baseline | baseline |
| P3H_planert_swap_ampa_g_to_default | learned | 13.750 | 7.000 | 0.7575 | 0.7850 | +0.0050 | +0.0863 (5/5) [−0.0154, +0.1879] | 1.7% | +0.0363 [−0.2143, +0.2868] | +0.0650 [−0.1030, +0.2330] |
| P3H_planert_swap_nmda_g_to_default | learned | 5.200 | 1.087 | 0.6525 | 0.6750 | +0.0000 | +0.0375 (3/5) [−0.1103, +0.1853] | 35.8% | −0.0125 [−0.0963, +0.0713] | −0.0450 [−0.1123, +0.0223] |
| P3H_planert_ablate_nmda_off | learned | 5.200 | 0.000 | 0.6250 | 0.6400 | +0.0300 | +0.0188 (3/5) [−0.1272, +0.1647] | 39.3% | −0.0312 [−0.0869, +0.0244] | −0.0800 [−0.2311, +0.0711] |
| P3H_planert_swap_ampa_kinetics_to_default | learned | 5.200 | 7.000 | 0.6125 | 0.6200 | +0.0350 | −0.0113 (2/5) [−0.2206, +0.1981] | 22.0% | −0.0613 [−0.2291, +0.1066] | −0.1000 [−0.2742, +0.0742] |
| P3H_planert_swap_nmda_kinetics_fast | learned | 5.200 | 7.000 | 0.6850 | 0.6950 | +0.0550 | +0.0300 (4/5) [−0.0821, +0.1421] | 28.5% | −0.0200 [−0.0848, +0.0448] | −0.0250 [−0.1010, +0.0510] |
| P3H_planert_swap_stp_to_default | learned | 5.200 | 7.000 | 0.7350 | 0.7150 | −0.0150 | +0.0775 (5/5) [+0.0122, +0.1428] | 8.3% | +0.0275 [−0.1803, +0.2353] | −0.0050 [−0.2006, +0.1906] |
| P3H_planert_swap_delay_to_default | learned | 5.200 | 7.000 | 0.6825 | 0.7050 | +0.0100 | +0.0550 (4/5) [−0.0928, +0.2028] | 25.0% | +0.0050 [−0.0135, +0.0235] | −0.0150 [−0.1146, +0.0846] |
| P3H_planert_fan_in_4 | learned | 2.600 | 3.500 | 0.5825 | 0.5750 | +0.0200 | +0.0187 (2/5) [−0.0704, +0.1079] | 48.8% | −0.0313 [−0.1315, +0.0690] | −0.1450 [−0.3292, +0.0392] |
| P3H_planert_fan_in_1 | learned | 0.650 | 0.875 | 0.5625 | 0.5600 | +0.0350 | +0.0300 (2/5) [−0.0619, +0.1219] | 100.0% | −0.0200 [−0.1338, +0.0938] | −0.1600 [−0.3990, +0.0790] |
| P3H_planert_fixed_routing | fixed | 20.800 | 28.000 | 0.7800 | 0.8100 | −0.0050 | +0.0413 (5/5) [+0.0203, +0.0622] | 22.3% | −0.0087 [−0.1634, +0.1459] | +0.0900 [−0.0428, +0.2228] |

### 5.3 Attribution summary (change in dAULC relative to the full profile, paired)

| Property changed | P3 Hunt (full −0.1475) | P3 Planert (full −0.0600) | P3-H Hunt (full +0.0588) | P3-H Planert (full +0.0500) |
|---|---|---|---|---|
| AMPA g → 13.75 nS/edge | **+0.2888** [+0.1806, +0.3969] → +0.1413 (5/5) | +0.1200 [−0.0086, +0.2486] → +0.0600 (4/5) | +0.0938 [−0.0010, +0.1885] → +0.1525 | +0.0363 [−0.2143, +0.2868] → +0.0863 |
| NMDA g → default | +0.1575 [+0.0120, +0.3030] → +0.0100 | +0.0825 [−0.1108, +0.2758] | +0.0087 [−0.0190, +0.0365] | −0.0125 [−0.0963, +0.0713] |
| NMDA off | +0.1450 [−0.1391, +0.4291] | +0.1175 [−0.0265, +0.2615] | −0.0150 [−0.0458, +0.0158] | −0.0312 [−0.0869, +0.0244] |
| AMPA kinetics → default | +0.0075 [−0.0900, +0.1050] | −0.0163 [−0.1481, +0.1156] | **−0.1012** [−0.1791, −0.0234] | −0.0613 [−0.2291, +0.1066] |
| NMDA kinetics fast (20 ms) | +0.0087 [−0.2030, +0.2205] | +0.0538 [−0.1425, +0.2500] | −0.0175 [−0.1096, +0.0746] | −0.0200 [−0.0848, +0.0448] |
| STP → default | +0.1113 [−0.0495, +0.2720] | **+0.1600** [+0.0199, +0.3001] → +0.1000 | −0.0025 [−0.1161, +0.1111] | +0.0275 [−0.1803, +0.2353] |
| Delay → default (Planert) | n/a (already 1.0 ms) | −0.0187 [−0.0650, +0.0275] | n/a | +0.0050 [−0.0135, +0.0235] |
| Fan-in 4 (lumped) | +0.1950 [−0.0509, +0.4409] | +0.0288 [−0.0429, +0.1004] | −0.0350 [−0.0943, +0.0243] | −0.0313 [−0.1315, +0.0690] |
| Fan-in 1 (lumped) | +0.2075 [−0.0355, +0.4505], 100% silent | +0.1313 [−0.0676, +0.3301], 100% silent | −0.0425 [−0.0660, −0.0190], 100% silent | −0.0200 [−0.1338, +0.0938], 100% silent |
| Fixed routing (comparator) | +0.0813 [−0.0841, +0.2466]; B60 +0.2500 | +0.0237 [−0.0986, +0.1461]; B60 +0.2350 | −0.0213 [−0.1413, +0.0988] | −0.0087 [−0.1634, +0.1459] |

**Observation.** On P3, the full Hunt profile gives negative transfer (−0.1475, 0/5). Raising only its AMPA conductance to 13.75 nS/edge turns it positive (+0.1413, 5/5). Lowering NMDA conductance (+0.1575) or turning NMDA off (+0.1450) also moves it toward zero transfer. For Planert on P3, the AMPA swap (+0.1200) and the STP swap to default (+0.1600, CI excludes 0) give the largest improvements. On P3-H, the fresh-seed full profiles are **positive** (+0.0588 Hunt, +0.0500 Planert), unlike the 5C.7 seeds (−0.0125, −0.0500). The AMPA swap still improves both (+0.0938, +0.0363), while replacing Hunt's AMPA kinetics with the default makes P3-H worse (−0.1012, CI excludes 0).

**Interpretation.** The negative transfer of the human-profile combinations on P3 under learned routing is mainly a weak-AMPA-drive effect (Hunt fi8 effective AMPA 2.70 nS/edge, Planert 5.20 nS/edge), with a contribution from the profiles' stronger NMDA conductance and, for Planert, its STP. Profile kinetics and delay are not the cause of the P3 loss; on P3-H the Hunt AMPA kinetics appear helpful. The sign of P3-H profile transfer depends on the seed set.

**Caveat on fan-in 1.** All four fan-in 1 runs are 100% silent. Their dAULC values (e.g. +0.0600 on P3 Hunt) come from a network that never fires, so they are not evidence that lower fan-in improves transfer.

### 5.4 Fan-in caveat

fan_in_per_channel multiplies edge conductance (lumped scaling). It does **not** model eight independently dynamic biological contacts. Explicit multi-contact modeling was not attempted in 5C.8.

---

## 6. WP4 — minimal sodium AIS validation against human data (Track A)

| Measure | minimal_na AIS | AdEx AIS | Human reference |
|---|---|---|---|
| Rheobase (200 ms step) | 300 pA | 500 pA | — |
| Spikes in 200 ms at 500 pA | 1 (5 Hz) | 16 (80 Hz) | — |
| AIS max dV/dt at 500 pA | 137.27 mV/ms | 242.84 mV/ms | DANDI:002018 sample L5 IT trace: 292.97 mV/ms (single trace, **not** an L2/3 statistic) |
| AIS onset rapidity at 500 pA | 1.83 /ms | 4.30 /ms | Testa-Silva et al. 2014 (PMC4244038), human L2/3 temporal cortex (n = 23): mean onset rapidity > 32 /ms |
| AIS half-width at 500 pA | 6.65 ms | 4.85 ms | DANDI:002018 sample L5 IT trace: 0.76 ms |
| AIS threshold / peak at 500 pA | −42.03 mV / +11.79 mV | −28.05 mV / −10.00 mV | DANDI sample: threshold −41.41 mV, peak +30.66 mV |
| AIS waveform at 300 pA | max dV/dt 48.23 mV/ms, onset 1.51 /ms, half-width 10.8 ms, peak −9.57 mV | no spike | — |
| Soma waveform at 500 pA | peak −48.13 mV, max dV/dt 5.30 mV/ms | peak −49.00 mV | — |
| Ramp threshold (AIS) | −39.53 mV (5 pA/ms), −41.70 mV (15), −42.80 mV (25) | −27.97 mV (5 pA/ms); no spike at 15 or 25 | — |
| Pre-history threshold (AIS) | −41.91 / −41.70 / −41.76 mV after −60 / 0 / +80 pA holds | spike only after +80 pA hold | — |
| Repeated pulses 20 Hz / 50 Hz | 0/5 fired | 0/5 fired | — |
| Dendrite→soma→AIS EPSP (5 nS) | soma/dendrite 0.308, AIS/soma 0.973; delays 7.5 ms, 0.5 ms | 0.310, 0.972; delays 7.0 ms, 1.0 ms | — |

**Observation.** The minimal_na AIS fires at a lower rheobase than AdEx (300 vs 500 pA) but produces at most one spike per 200 ms step up to 500 pA. Its upstroke is slow and its spike wide compared with the human references: onset rapidity 1.83 /ms against > 32 /ms in human L2/3 (Testa-Silva 2014), and half-width 6.65 ms against 0.76 ms in the single DANDI L5 IT sample trace.

**Interpretation.** The minimal_na AIS helps the model reach threshold, but its spike kinetics are far from human L2/3 kinetics. It is a single reduced compartment, not a NaV1.2/NaV1.6 model. Tian et al. 2014 (PMC4172021) report NaV1.2 proximally and NaV1.6 distally in the human cortical pyramidal AIS; no two-region AIS was built or tested in 5C.8.

---

## 7. WP4 — Octave replay open item (resolved)

The open 5C.6 replay discrepancy (P3_TemporalSequence_OrderTransfer__linear_fix, label_0) was re-checked in Octave. Recorded AIS maximum −39.0070 mV. The isolated current-source replay spikes at 67.7599 ms. The voltage-coupled replay, which includes the soma's load on the AIS (g_sa = 40 nS), stays silent: maximum −39.0055 mV, spike time NaN (no spike), RMS difference 0.0246 mV, max abs difference 0.1653 mV.

**Interpretation.** The 67.76 ms spike was a replay artifact of driving the AIS as an isolated current source, not an engine bug.

---

## 8. WP5 — 10-seed development replication (seeds 2851–2860)

| Condition | AMPA nS/edge | Joint [95% CI] | Fgt | B60 | dAULC (pos/10) [95% CI] | low-budget dAULC (pos/10) [95% CI] | silent | G5 gap |
|---|---:|---|---:|---:|---|---|---:|---:|
| P2_adex_nmdaOff_learned | 3.4375 | 0.9425 [+0.9231, +0.9619] | +0.0225 | 0.9550 | +0.0356 (6/10) [−0.0395, +0.1108] | +0.0425 (5/10) [−0.0590, +0.1440] | 42.9% | +0.0125 |
| P2_minimal_na_nmdaOff_learned | 3.4375 | 0.9238 [+0.8953, +0.9522] | +0.0150 | 0.9100 | +0.0294 (7/10) [−0.0236, +0.0824] | +0.0467 (6/10) [−0.0310, +0.1243] | 21.8% | +0.0188 |
| P2_minimal_na_nmdaOff_ampaMatched_learned | 13.7500 | 0.9225 [+0.9052, +0.9398] | −0.0125 | 0.9200 | +0.0081 (5/10) [−0.0604, +0.0766] | +0.0150 (4/10) [−0.0681, +0.0981] | 0.2% | −0.0062 |
| P2_minimal_na_nmdaOn_learned | 13.7500 | 0.9200 [+0.9079, +0.9321] | −0.0100 | 0.9200 | +0.0112 (6/10) [−0.0812, +0.1037] | +0.0150 (6/10) [−0.0978, +0.1278] | 0.2% | −0.0063 |
| P3H_adex_nmdaOff_learned | 3.4375 | 0.5813 [+0.5259, +0.6366] | +0.0000 | 0.5800 | +0.0325 (5/10) [−0.0152, +0.0802] | +0.0400 (6/10) [−0.0202, +0.1002] | 60.1% | +0.0150 |
| P3H_minimal_na_nmdaOff_learned | 3.4375 | 0.6775 [+0.6065, +0.7485] | −0.0775 | 0.7225 | +0.0100 (5/10) [−0.0553, +0.0753] | +0.0183 (5/10) [−0.0329, +0.0695] | 42.8% | −0.0188 |
| P3H_minimal_na_nmdaOff_ampaMatched_learned | 13.7500 | 0.7750 [+0.7320, +0.8180] | +0.0225 | 0.7500 | +0.1100 (10/10) [+0.0580, +0.1620] | +0.1567 (10/10) [+0.0914, +0.2220] | 0.1% | +0.0062 |
| P3H_minimal_na_nmdaOn_learned | 13.7500 | 0.7675 [+0.7190, +0.8160] | +0.0450 | 0.7500 | +0.1250 (10/10) [+0.0836, +0.1664] | +0.1717 (10/10) [+0.1198, +0.2235] | 0.0% | +0.0200 |

Paired contrasts on the WP5 seeds:

| Task | Contrast | ddAULC (pos/10) [95% CI] | dB60 (pos/10) [95% CI] | dJoint (pos/10) [95% CI] | dFgt (pos/10) [95% CI] |
|---|---|---|---|---|---|
| P2 | NMDA on - AMPA-matched NMDA off (minimal_na) | +0.0031 (5/10) [−0.0385, +0.0448] | −0.0000 (2/10) [−0.0119, +0.0119] | −0.0025 (3/10) [−0.0117, +0.0067] | +0.0025 (2/10) [−0.0189, +0.0239] |
| P2 | AMPA 3.4375 -> 13.75, NMDA off (minimal_na) | −0.0213 (5/10) [−0.0879, +0.0454] | +0.0100 (5/10) [−0.0340, +0.0540] | −0.0012 (4/10) [−0.0297, +0.0272] | −0.0275 (1/10) [−0.0595, +0.0045] |
| P3H | NMDA on - AMPA-matched NMDA off (minimal_na) | +0.0150 (6/10) [−0.0032, +0.0332] | +0.0000 (2/10) [−0.0119, +0.0119] | −0.0075 (3/10) [−0.0210, +0.0060] | +0.0225 (6/10) [−0.0165, +0.0615] |
| P3H | AMPA 3.4375 -> 13.75, NMDA off (minimal_na) | +0.1000 (9/10) [+0.0386, +0.1614] | +0.0275 (5/10) [−0.0717, +0.1267] | +0.0975 (8/10) [+0.0203, +0.1747] | +0.1000 (7/10) [+0.0191, +0.1809] |

**Observation.** On P3-H, minimal_na with AMPA matched to 13.75 and NMDA off gives dAULC +0.1100 (10/10, CI [+0.0580, +0.1620]), B60 0.750; with NMDA on, +0.1250 (10/10), B60 0.750. The paired NMDA difference is +0.0150 (CI [−0.0032, +0.0332]). The AMPA jump with NMDA off is +0.1000 (9/10, CI [+0.0386, +0.1614]). On P2, the AdEx control reaches Joint 0.9425, Fgt +0.0225, B60 0.955; the three minimal_na variants reach Joint 0.9200–0.9238 and fail Gate 1.

---

## 9. Five questions per experiment

### 9.1 WP1 factorial and deconfounding (Track B)
1. **Hypothesis:** The 5C.7 P3-H gain of minimal_na + NMDA comes from NMDA and/or the sodium AIS, rather than from the AMPA drive change that accompanies the opt-in branch.
2. **Predictions:** If NMDA is causal, NMDA on beats AMPA-matched NMDA off. If the AIS is causal, minimal_na beats AdEx at matched AMPA. If AMPA drive is causal, the AMPA-matched NMDA-off run reproduces most of the gain.
3. **Evidence:** Sections 3.5–3.6. P3-H minimal_na AMPA-matched NMDA off +0.1338 vs NMDA on +0.1375; NMDA effect at matched AMPA +0.0038. AMPA jump +0.0925 (5 seeds), +0.1000 (WP5, 10 seeds).
4. **Baselines / ablations:** AdEx control; fixed and random routing (no double division); 6 AMPA-matched controls.
5. **Maturity supported:** Level 3 (integrated experimental architecture) for the attribution on development seeds. The hypothesis that NMDA caused the gain is not supported.

### 9.2 WP2 temporal tracing (Track B)
1. **Hypothesis:** Temporal-order information on P3-H is lost at an identifiable stage between input and readout.
2. **Predictions:** Decoding stays high early and drops at the stage that discards order.
3. **Evidence:** Section 4. Drop from dendrite 0.880 to AIS 0.715; spike count at chance 0.495 for minimal_na; features 0.830 vs network 0.715.
4. **Baselines / ablations:** AMPA-matched NMDA off; AdEx + NMDA; AdEx NMDA off; linear vs RBF decoders.
5. **Maturity supported:** Level 2–3 diagnostic evidence on development seeds; the leak locations are descriptive, not yet shown to be causal by intervention.

### 9.3 WP3 profile decomposition (Track A input, Track B outcome)
1. **Hypothesis:** The negative transfer of the full human-profile fi8 combinations under learned routing is caused by one identifiable profile property.
2. **Predictions:** Swapping the causal property toward the default synapse removes the negative transfer.
3. **Evidence:** Section 5. AMPA g swap: P3 Hunt −0.1475 → +0.1413; P3 Planert −0.0600 → +0.0600. Planert STP swap +0.1600.
4. **Baselines / ablations:** exact 5C.7 reproduction; NMDA g, NMDA off, AMPA kinetics, NMDA kinetics, STP, delay, fan-in 4/1, fixed routing.
5. **Maturity supported:** Level 3 attribution on development seeds. Track A: the profiles remain engineering calibrations, not validated human synapses.

### 9.4 WP4 AIS validation (Track A)
1. **Hypothesis:** The minimal_na AIS reproduces human L2/3 spike-initiation kinetics.
2. **Predictions:** Onset rapidity near or above 32 /ms, sub-millisecond half-width, repetitive firing.
3. **Evidence:** Section 6. Onset 1.83 /ms, half-width 6.65 ms, one spike per 200 ms.
4. **Baselines / ablations:** AdEx AIS under the same protocols; human literature and one DANDI sample trace.
5. **Maturity supported:** Level 2 (proof of concept) as an isolated reduced AIS; biological correspondence of spike kinetics **not** demonstrated.

### 9.5 WP5 replication and gates (Track B)
1. **Hypothesis:** The WP1 attribution and the P3-H transfer gain hold on fresh development seeds, and the gates can be reviewed on 10 seeds.
2. **Predictions:** AMPA-matched minimal_na reproduces P3-H dAULC near +0.13 with NMDA adding little; P2 Gate 1 status as in WP1.
3. **Evidence:** Section 8.
4. **Baselines / ablations:** AdEx control; minimal_na at 3.4375; AMPA-matched; NMDA on.
5. **Maturity supported:** Level 3 on development seeds; not Level 4 (Gate 3 open, no confirmation run).

---

## 10. Track A and Track B kept separate

**Track A — biological correspondence**
- *Biological observation:* Human L2/3 pyramidal neurons have fast AP onsets (Testa-Silva 2014: onset rapidity > 32 /ms). Human cortical AIS expresses NaV1.2 proximally and NaV1.6 distally (Tian 2014).
- *Computational interpretation:* The minimal_na AIS lowers rheobase but produces slow, wide spikes (onset 1.83 /ms, half-width 6.65 ms) and little repetitive firing.
- *Engineering hypothesis:* A faster sodium activation or a two-region AIS might bring spike kinetics closer to human data. Not built or tested here.

**Track B — AI utility**
- The P3-H transfer gain is driven mainly by AMPA drive under learned routing. Stronger drive is an engineering lever, not evidence of a biological mechanism.
- Task B on P3-H stays at 0.72–0.75 for the best learned-routing conditions, far below Gate 3's 0.920. WP2 points to a dendrite-to-AIS loss and unused readout information.
- The 5C.7 "winner" (minimal_na + NMDA, learned routing) is a **hybrid engineering configuration**, not a validated human synapse.

---

## 11. Gate 6 and six-gate table (thresholds unchanged)

Gate review uses the WP5 10-seed development replication (2851–2860). This is not a confirmation run.

| Gate | Threshold (unchanged) | 5C.8 evidence (WP5, dev seeds 2851–2860) | Status |
|---|---|---|---|
| **Gate 1** | P2 retention: Joint ≥ 0.930, Forgetting ≤ 0.030, Task B ≥ 0.70 | AdEx control learned: Joint 0.9425, Fgt +0.0225, B60 0.955. minimal_na NMDA off 3.4375: Joint 0.9238, Fgt +0.0150. minimal_na AMPA-matched: Joint 0.9225, Fgt −0.0125. minimal_na + NMDA: Joint 0.9200, Fgt −0.0100. | Control **passes**; all three minimal_na variants **fail** (Joint < 0.930). A P3-H gain does not offset this. |
| **Gate 2** | P2 low-budget dAULC ≥ +0.020, ≥ 7/10 seeds, CI > 0 | AdEx control +0.0425 (5/10, CI [−0.0590, +0.1440]); minimal_na 3.4375 +0.0467 (6/10, CI [−0.0310, +0.1243]); AMPA-matched +0.0150 (4/10); NMDA on +0.0150 (6/10). | **Fail** for all four (seed count and CI) |
| **Gate 3** | P3-H dAULC ≥ +0.030, ≥ 7/10 seeds, Task B ≥ 0.920 | AMPA-matched minimal_na dAULC +0.1100 (10/10) but B60 **0.750**; NMDA on +0.1250 (10/10) but B60 **0.750**; AdEx control +0.0325 (5/10), B60 0.580; minimal_na 3.4375 +0.0100 (5/10), B60 0.7225. | **Fail (open)** |
| **Gate 4** | ≥ 35% routing drift reduction, cosine ≥ 0.970 | Not re-measured as a drift-reduction gate in 5C.8. | Not re-evaluated; earlier dev evidence unchanged |
| **Gate 5** | Inferred context within 0.050 of oracle | WP5 oracle-minus-inferred Joint gaps: P2 +0.0125, +0.0188, −0.0062, −0.0063; P3-H +0.0150, −0.0188, +0.0062, +0.0200. | **Pass** (all 8) |
| **Gate 6** | No NaN/Inf, CPU/CUDA ≤ 1e-9 plus spike/prediction agreement, exact default parity, green CI | Default path bit-identical to ce6540b; no unexplained NaN/Inf; tests reported in Section 12. CPU/CUDA not re-run; 5C.7 long-run AdEx result carries over (split). CI checked after push. | **Split** (parity, NaN/Inf and tests pass; long-run AdEx CPU/CUDA carried over as failing 1e-9) |

---

## 12. Tests

| Run | Result |
|---|---|
| New 5C.8 tests (tests/test_phase5c8_causal_attribution.py) | 4 passed, 0 failed |
| Full pytest suite | 169 passed, 0 failed, 0 skipped, 0 errors (exit code 0; 1088.3 s wall time; counted from the progress output) |
| Hygiene check (scripts/check_hygiene.py) | 0 violations after moving the WP4 Octave paths to environment variables |
| Initial CI run on fa1cf38 (52931341119) | Failed: 1 failed, 164 passed, 4 skipped. test_default_config_unchanged_and_overrides_validated built its invalid-override config with the default CUDA precision, and CI is CPU-only. Fixed by setting precision_mode="cpu_float64" on that test config only; all 4 new 5C.8 tests rerun and passed locally. No engine code changed. |
| CI | Checked after push and recorded in the commit history / CI run |

---

## 13. Negative findings preserved

- NMDA is not the cause of the 5C.7 P3-H gain: at matched AMPA it changes P3-H dAULC by +0.0038 (WP1) and +0.0150 (WP5, CI includes 0) with minimal_na, and lowers it by −0.1062 with AdEx.
- The 4× AMPA drive lowers P2 Joint for minimal_na (−0.0525, CI [−0.1044, −0.0006]) and lowers P2 dAULC.
- All minimal_na variants fail Gate 1 on P2 in the 10-seed replication (Joint 0.9200–0.9238). Gate 2 fails for all four WP5 conditions. Gate 3 stays open: best P3-H Task B 0.750.
- minimal_na P3-H forgetting on WP5 is +0.0450 with NMDA on.
- With minimal_na, P3-H output spike count carries no order information (0.495, chance).
- The minimal_na AIS spike kinetics are far from human L2/3 data (onset 1.83 /ms vs > 32 /ms; half-width 6.65 ms), and it fires at most once per 200 ms step.
- Fan-in 1 profile runs are 100% silent; their dAULC values are not evidence of transfer.
- On P3-H the full human profiles are positive on seeds 2841–2845 (+0.0588, +0.0500) but were negative on the 5C.7 seeds 831–835 (−0.0125, −0.0500): the result is seed-dependent.
- On the 5 WP1 seeds the P3-H AMPA-jump dAULC contrast CI includes 0 ([−0.0366, +0.2216]); only the 10-seed WP5 contrast excludes 0.

---

## 14. Research maturity scorecard

Levels: 1 proposal, 2 proof of concept, 3 integrated, 4 validated, 5 competitive. Levels are evidence levels, not deadlines.

| Dimension | Track A (biological correspondence) | Track B (AI utility) |
|---|---|---|
| minimal_na AIS | Level 2: reduced AIS runs in the engine, but spike kinetics far from human L2/3; not NaV1.2/1.6 | Level 3: reduces silence; little dAULC advantage at matched AMPA on P3-H (+0.0087); spike count loses order |
| NMDA | Level 2: co-localized NMDA implemented; profile NMDA calibrated in 5C.7 | Level 3 attribution: no meaningful P3-H benefit at matched AMPA; harmful with AdEx |
| Human synapse profiles (Hunt, Planert) | Level 2: engineering calibrations to human EPSP/PPR targets (5C.7) | Level 3 attribution: P3 negative transfer mainly weak AMPA drive; seed-dependent on P3-H |
| AMPA drive scaling | Not a biological claim | Level 3: main lever for P3-H transfer under learned routing; hurts P2 Joint; Task B stays ≤ 0.75 |
| Fan-in | Not modeled as independent contacts (lumped scaling) | Level 2: fan-in changes act as conductance scaling; fan-in 1 silent |
| Default-path numerics | — | Bit-identical to ce6540b |

**Overall:** Level 3 (integrated experimental architecture) on development seeds. Publication should report the level actually demonstrated, including the negative findings above.

---

## 15. Recommendations per mechanism (for Damian to decide)

These are recommendations only. Nothing was changed in the default engine, and no rule was added.

| Mechanism | Recommendation | Basis |
|---|---|---|
| minimal_na AIS | **Refine** (keep opt-in, off by default) | Reduces silence and lowers rheobase, but spike kinetics are far from human L2/3, spike count loses order on P3-H, and all minimal_na variants fail P2 Gate 1 on 10 seeds. |
| NMDA | **Refine**, and stop crediting it for the 5C.7 gain | At matched AMPA, NMDA adds +0.0038 (WP1) / +0.0150 (WP5) P3-H dAULC with minimal_na and −0.1062 with AdEx. Not rejected outright: small positive P3 effect (+0.0363, CI includes 0) and profile NMDA effects are mixed. |
| Human profiles (Hunt, Planert) | **Refine** | P3 negative transfer is mostly weak AMPA drive; P3-H profile transfer is seed-dependent; Hunt AMPA kinetics help on P3-H. Keep as Track A calibrations, not validated synapses. |
| AMPA drive scaling | **Refine** | Main driver of the P3-H learned-routing gain (+0.1000, 9/10 in WP5), but lowers P2 Joint and leaves Task B at about 0.75. Any drive setting is an engineering choice for Damian. |
| Fan-in | **Refine** (document as lumped conductance scaling) | fan_in_per_channel multiplies conductance and is not independent contacts; fan-in 1 is 100% silent. |
| Double division in the learned-routing default path (3.4375 vs 13.75 nS) | **Fix or explicitly document — Damian's decision** | The legacy default branch divides by K twice while the opt-in branch divides once, which confounded 5C.7. Either correct the default path (which changes default results and needs a new parity baseline) or document the difference explicitly. The default engine was **not** changed in 5C.8. |

Ledger decision recorded: **Refine**. Seeds 901–910 stay locked.

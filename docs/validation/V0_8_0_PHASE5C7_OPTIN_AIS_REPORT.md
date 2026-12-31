# Phase 5C.7 — Opt-in Minimal Sodium-Channel AIS Prototype (NMDA, Cell-Type Synapse Profiles, Higher Fan-In)

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development only. Damian approved this opt-in prototype at 7:32 PM ET on 2026-12-30. Every new mechanism is **off by default**; the default engine is bit-identical to the Phase 5C.6 baseline `6b7592b`. Nothing is merged into the default path. Confirmation seeds `901–910` were not used and remain locked. No gate or threshold was changed. No parameter was tuned on task results.

**Baseline:** `main` at `6b7592b` (Phase 5C.6).
**Fresh development seeds:** 831–835 (not used in any earlier ledger entry, script or test).
**Results file:** `docs/validation/V0_8_0_PHASE5C7_OPTIN_AIS_RESULTS.json` (27 conditions × 5 seeds, plus the Gate 6 CPU-vs-CUDA audit).
**Runner:** `scripts/run_v080_phase5c7_optin_ais_prototype.py`. **Tests:** `tests/test_phase5c7_optin_ais_prototype.py`.

---

## 1. What was built (all opt-in, default off)

| Mechanism | Switch (default) | Where |
|---|---|---|
| Minimal sodium-channel AIS (`minimal_na_ais` from 5C.6, Na⁺ m/h + K⁺ n conductances at the AIS, hysteresis spike detection at −10 mV, re-arm at −35 mV, no hard reset) | `Phase5Config.ais_mode="minimal_na"` (`"adex"`), `minimal_na_substeps=10` | `config.py`, `neuron/unified_neuron.py`, `network/phase5_transfer_batched.py` |
| Co-localized NMDA with Jahr–Stevens Mg²⁺ block on AMPA synapses | `nmda_enabled=False`, `SynapseConfig.g_bar_nmda_nS=0.0`, NMDA rise 2 ms / decay 60 ms | `synapse/dynamic_synapse.py`, `network/microcircuit.py`, `network/integrated_core.py`, both Phase 5 engines |
| Per-cell-type synapse profiles: `default`, `human_l23_hunt_slowap_like`, `human_l23_planert_fastap_like` | `synapse_profile="default"` | `synapse/profiles.py` |
| Higher fan-in (conductance of each input→dendrite connection scaled by `fan_in_per_channel`, representing that many co-active contacts) | `fan_in_per_channel=1` | both Phase 5 engines |

The legacy branch (default profile, NMDA off, fan-in 1) keeps the exact 6b7592b conductance rule (`55.0 / K` for learned routing, `55.0` otherwise).

### 1.1 Bug found and fixed in the opt-in code only

During the first wiring, the **opt-in branch** of the learned-routing path divided each synapse's conductance by `K` even though `integrated_core._add_connection` already applies `g_scale = 1/K` for `all_dendrites` routing. With `K = 4` this made opt-in learned-routing synapses 16× too weak, so every learned-routing opt-in setup stayed silent in the first six-trial checks. The fix removed the second division in the opt-in branch only (see the comment in `phase5_transfer.py`). The default branch never had this bug and was not changed; default-path parity against `6b7592b` is bit-identical (Section 6). The pre-fix learned-routing firing check (terminal run at 8:04 PM ET: learned Hunt/Planert 100% silent at fan-in 1–12) is superseded by the post-fix training matrix below and is not used as evidence.

---

## 2. Synapse profile calibration (Track A input, engineering calibration)

The Hunt and Planert conductances are an **engineering calibration to direct human L2/3 targets** (Hunt et al. 2022: median unitary EPSP ≈ 1.12 mV, ≈ 23% NMDA contribution; Planert et al. 2025/2026: FastAP facilitating PPR ≈ 1.15–1.33, EPSP 0.31–1.14 mV). They were scaled to the model's input resistance. They were **not** fitted to any task result.

Re-measured in the engine on 2026-12-30 at dt = 0.5 ms, one contact on dendrite 0, AdEx neuron (matches the earlier 5C.7 measurement):

| Profile | Neuron | Unitary EPSP | NMDA contribution (vs NMDA blocked) | PPR 20 ms | PPR 50 ms |
|---|---|---:|---:|---:|---:|
| `human_l23_hunt_slowap_like` (AMPA 1.35 nS, NMDA 4.35 nS) | K4 output | 1.129 mV | 23.6% | 0.851 | 0.909 |
| | K4 receiving | 0.741 mV | 21.9% | 0.836 | 0.899 |
| | K2 receiving | 1.036 mV | 22.3% | 0.837 | 0.900 |
| `human_l23_planert_fastap_like` (AMPA 2.6 nS, NMDA 3.5 nS) | K4 output | 1.006 mV | 11.1% | 1.117 | 1.169 |
| | K4 receiving | 0.669 mV | 10.1% | 1.114 | 1.167 |
| | K2 receiving | 0.931 mV | 10.4% | 1.113 | 1.167 |

Octave estimate check: the Octave cross-check suggested g_bar ≈ 1.348 nS for a 1.12 mV EPSP. In the engine that conductance gives **0.887 mV** on K2 receiving (and 1.026 mV on K4 output at 1.464 nS), so the Octave arithmetic overestimated the engine EPSP; the engine calibration is the one used.

### 2.1 Minimum simultaneous inputs to fire (single volley, contacts spread over the dendrites)

| Synapse | K4 output AdEx → minimal_na | K4 receiving AdEx → minimal_na | K2 receiving AdEx → minimal_na |
|---|---|---|---|
| Octave-scale 1.985 nS peak (earlier measurement) | 49 → 12 | 49 → 17 | 51 → 13 |
| `default` AMPA (55 nS) | 4 → 2 | 4 → 2 | 4 → 2 |
| 5C.6 WP2 Hunt AMPA-only (earlier measurement) | 75 → 19 | 77 → 26 | 78 → 20 |
| 5C.6 WP2 Hunt AMPA+NMDA (earlier measurement) | 21 → 11 | 31 → 18 | 22 → 12 |
| **Calibrated Hunt** AMPA-only (re-measured) | none ≤ 128 → 33 | none ≤ 128 → 46 | none ≤ 128 → 36 |
| **Calibrated Hunt** AMPA+NMDA (re-measured) | 26 → 16 | 39 → 25 | 28 → 17 |
| Planert AMPA+NMDA (re-measured) | 45 → 22 | 63 → 33 | 48 → 24 |

P2 fixed-routing firing check (Hunt/Planert, minimal_na + NMDA, 50 trials, before training): fan-in 1 per channel 100% silent; fan-in 4 per channel 22% (Hunt) / 26% (Planert) silent; fan-in 8 per channel 0% silent (≈ 3.9 spikes/trial). Fan-in 8 was therefore used for the full human-profile conditions. This choice was based on firing, not on task accuracy.

---

## 3. Training matrix (27 conditions, seeds 831–835, cpu_float64)

Protocol: canonical `pair_focused` / `context_infer_temp=0.05`, 5C.3 evaluation order, 60 + 60 trials, full-plasticity `weight_fast_clip=1.0` on P2. P2 base = `H_WC_CtxFastSlow` + selective-tag q50_p2 + dcaap_m; P3/P3-H base = `G_WC_CtxFastSlow` + dcaap_m + two_window_dend. Total runtime 1105.51 s.

Columns: Joint = (A_post + B60)/2; Fgt = A_pre − A_post; dAULC = transfer AULC minus scratch AULC (positive seeds / 5); silent = fraction of training trials with zero output spikes.

### 3.1 P2_Cap7_PartialConflict_Reuse

| Condition | Joint | B60 | Fgt | dAULC (pos/5) [95% CI] | low-budget dAULC | spikes/trial | silent |
|---|---:|---:|---:|---|---:|---:|---:|
| control, learned | 0.9550 | 0.970 | +0.005 | +0.0487 (4/5) [−0.0338, +0.1313] | +0.0700 | 4.985 | 36.8% |
| minimal_na only, learned | 0.9650 | 0.975 | −0.010 | +0.0362 (4/5) [−0.0195, +0.0920] | +0.0433 | 1.807 | 21.2% |
| minimal_na + NMDA, learned | 0.9150 | 0.930 | +0.030 | +0.0462 (4/5) [−0.0165, +0.1090] | +0.0733 | 3.240 | 0.3% |
| full Hunt fi8, learned | 0.9525 | 0.970 | +0.040 | −0.0063 (2/5) [−0.0911, +0.0786] | −0.0033 | 2.398 | 0.8% |
| full Planert fi8, learned | 0.9825 | 0.990 | +0.025 | −0.0087 (2/5) [−0.0785, +0.0610] | −0.0117 | 2.293 | 1.5% |
| control, fixed | 0.9625 | 0.990 | +0.040 | −0.0000 (2/5) [−0.0529, +0.0529] | −0.0033 | 8.252 | 5.0% |
| full Hunt fi8, fixed | 0.9550 | 0.980 | +0.020 | −0.0200 (2/5) [−0.1146, +0.0746] | −0.0267 | 2.867 | 0.2% |
| control, random | 0.9550 | 0.975 | +0.030 | −0.0125 (1/5) [−0.0505, +0.0255] | −0.0167 | 8.160 | 5.7% |
| full Hunt fi8, random | 0.9575 | 0.985 | +0.020 | +0.0025 (3/5) [−0.0814, +0.0864] | +0.0017 | 2.848 | 0.2% |

### 3.2 P3_TemporalSequence_OrderTransfer

| Condition | Joint | B60 | Fgt | dAULC (pos/5) [95% CI] | low-budget dAULC | spikes/trial | silent |
|---|---:|---:|---:|---|---:|---:|---:|
| control, learned | 0.7400 | 0.795 | −0.050 | −0.0063 (3/5) [−0.1273, +0.1148] | +0.0233 | 1.940 | 68.0% |
| minimal_na only, learned | 0.6225 | 0.650 | −0.005 | +0.0475 (4/5) [−0.0933, +0.1883] | +0.0450 | 1.435 | 45.0% |
| minimal_na + NMDA, learned | 0.8800 | 0.910 | −0.010 | +0.0325 (4/5) [−0.0176, +0.0826] | +0.0567 | 3.248 | 2.7% |
| full Hunt fi8, learned | 0.6550 | 0.765 | +0.135 | −0.1287 (0/5) [−0.2669, +0.0094] | −0.1900 | 1.992 | 17.8% |
| full Planert fi8, learned | 0.6500 | 0.700 | +0.040 | −0.0763 (0/5) [−0.1651, +0.0126] | −0.1083 | 1.817 | 25.5% |
| control, fixed | 0.9000 | 0.940 | +0.015 | +0.0063 (3/5) [−0.0729, +0.0854] | +0.0067 | 3.245 | 51.3% |
| full Hunt fi8, fixed | 0.9150 | 0.935 | −0.000 | −0.0100 (3/5) [−0.1541, +0.1341] | −0.0150 | 1.825 | 29.7% |
| control, random | 0.8700 | 0.900 | +0.055 | +0.0012 (2/5) [−0.0886, +0.0911] | +0.0233 | 3.497 | 45.5% |
| full Hunt fi8, random | 0.9250 | 0.945 | −0.025 | +0.0075 (2/5) [−0.0939, +0.1089] | +0.0067 | 1.857 | 28.8% |

### 3.3 P3H_Dev_L1

| Condition | Joint | B60 | Fgt | dAULC (pos/5) [95% CI] | low-budget dAULC | spikes/trial | silent |
|---|---:|---:|---:|---|---:|---:|---:|
| control, learned | 0.6850 | 0.720 | −0.070 | +0.0400 (4/5) [−0.0096, +0.0896] | +0.0283 | 2.213 | 60.5% |
| minimal_na only, learned | 0.6350 | 0.680 | −0.030 | +0.0363 (4/5) [−0.0204, +0.0929] | +0.0267 | 1.547 | 39.2% |
| **minimal_na + NMDA, learned** | **0.8050** | **0.795** | −0.005 | **+0.1413 (5/5) [+0.0929, +0.1896]** | +0.1833 | 3.715 | 0.0% |
| full Hunt fi8, learned | 0.6150 | 0.660 | −0.040 | −0.0125 (2/5) [−0.1418, +0.1168] | +0.0333 | 2.025 | 12.7% |
| full Planert fi8, learned | 0.6000 | 0.600 | −0.025 | −0.0500 (1/5) [−0.1142, +0.0142] | −0.0333 | 1.892 | 16.2% |
| control, fixed | 0.8225 | 0.830 | +0.020 | +0.0713 (5/5) [−0.0002, +0.1427] | +0.1033 | 3.670 | 39.7% |
| full Hunt fi8, fixed | 0.8050 | 0.840 | −0.005 | +0.0525 (3/5) [−0.0357, +0.1407] | +0.0417 | 2.155 | 15.3% |
| control, random | 0.8125 | 0.845 | +0.050 | +0.0663 (5/5) [+0.0176, +0.1149] | +0.0850 | 3.530 | 42.8% |
| full Hunt fi8, random | 0.8250 | 0.835 | −0.080 | +0.0538 (4/5) [−0.0475, +0.1550] | +0.0467 | 2.065 | 17.0% |

---

## 4. Five questions per experiment

### 4.1 Engine calibration of synapse profiles and convergence (Track A)

1. **Hypothesis:** Human-scale L2/3 unitary EPSPs (≈ 1 mV) can be reproduced in the engine by scaling conductances to the model input resistance, and the minimal_na AIS lowers the number of simultaneous inputs needed to fire.
2. **Predictions:** Calibrated Hunt EPSP near 1.12 mV with ≈ 23% NMDA; Planert facilitating PPR within 1.15–1.33; minimal_na N_min lower than AdEx for every human-scale synapse.
3. **Evidence:** Section 2. Hunt K4 output 1.129 mV, 23.6% NMDA, PPR50 0.909; Planert K4 output 1.006 mV, PPR20 1.117, PPR50 1.169. minimal_na lowers N_min in every row (e.g. calibrated Hunt AMPA+NMDA K4 output 26 → 16).
4. **Baselines / ablations:** default 55 nS AMPA synapse; NMDA blocked (AP5-like) runs for the NMDA share; AdEx vs minimal_na; 5C.6 WP2 Hunt profile as the pre-calibration reference.
5. **Maturity supported:** Level 2 (functional proof of concept) for the opt-in synapse profiles as isolated engine components; demonstrated under controlled conditions for the EPSP/PPR targets only.

### 4.2 Online training matrix (Track B)

1. **Hypothesis:** Replacing the AdEx AIS with the minimal_na AIS, adding co-localized NMDA, and (optionally) human-scale synapses with higher fan-in reduces silent output trials and improves transfer on P3/P3-H without harming P2 retention.
2. **Predictions:** Silent rate falls with minimal_na and falls further with NMDA; P3-H dAULC and Task B rise relative to the AdEx control; P2 forgetting stays ≤ 0.030.
3. **Evidence:** Silent trials fall sharply (P3-H learned 60.5% → 39.2% minimal_na only → 0.0% minimal_na + NMDA; P3 learned 68.0% → 2.7%; P2 learned 36.8% → 0.3%). P3-H learned minimal_na + NMDA: dAULC +0.1413 (5/5, CI [+0.0929, +0.1896]) vs control +0.0400 (4/5), Task B 0.795 vs 0.720. P3 learned minimal_na + NMDA: Task B 0.910 vs 0.795, Joint 0.880 vs 0.740. **Negative findings:** the full human-profile combinations gave **negative transfer with learned routing** on P3 (Hunt −0.1287, 0/5; Planert −0.0763, 0/5), P3-H (Hunt −0.0125, 2/5; Planert −0.0500, 1/5) and slightly on P2 (Hunt −0.0063, Planert −0.0087). P2 forgetting increased for minimal_na + NMDA (+0.030, at the Gate 1 limit; Joint 0.915 < 0.930) and full Hunt learned (+0.040). minimal_na alone lowered P3/P3-H Task B and Joint relative to control (P3 B60 0.650 vs 0.795; P3-H B60 0.680 vs 0.720).
4. **Baselines / ablations:** AdEx control under learned, fixed and randomized routing; minimal_na only (AIS ablation); minimal_na + NMDA (default synapse); full Hunt fi8 and full Planert fi8; fixed/random routing for control vs full Hunt fi8.
5. **Maturity supported:** Level 3 (integrated experimental architecture) for the opt-in mechanisms as integrated, trainable components on development seeds. Not Level 4: Gate 3 is not met and there is no confirmation run.

### 4.3 Numerical parity and Gate 6 audit

1. **Hypothesis:** The opt-in code leaves the default path unchanged, the scalar and batched engines agree with the opt-ins on, and CPU vs CUDA float64 differences are reported both as the strict 1e-9 state difference and as spike/prediction agreement.
2. **Predictions:** Default-path difference 0.0 vs 6b7592b; scalar-vs-batched ≤ 1e-12; short runs within 1e-9; long AdEx runs may exceed 1e-9 while spikes and predictions agree.
3. **Evidence:** Section 6.
4. **Baselines / ablations:** `6b7592b` source extracted with `git archive` and run through the same parity runner; control AdEx vs minimal_na + NMDA vs full Hunt fi8 learned.
5. **Maturity supported:** reproducibility demonstrated under controlled conditions for the default path and the opt-in engines; the strict long-run CPU-vs-CUDA 1e-9 check still fails for the default AdEx control.

---

## 5. Track A and Track B kept separate

**Track A — biological correspondence**
- *Biological observation:* Human L2/3 unitary EPSPs are ≈ 1 mV (Hunt 2022 median ≈ 1.12 mV, ≈ 23% NMDA); Planert 2025/2026 FastAP connections facilitate (PPR ≈ 1.15–1.33). AIS initiation depends on fast Na⁺ activation.
- *Computational interpretation:* In this model, human-scale EPSPs need many simultaneous contacts to drive the AIS (calibrated Hunt AMPA+NMDA: 16–25 with minimal_na, 26–39 with AdEx), and the minimal_na AIS needs fewer contacts than AdEx.
- *Engineering hypothesis:* A minimal Na⁺ AIS plus co-localized NMDA can make the model fire reliably at moderate fan-in; human-scale profiles need fan-in ≥ 8 per channel to avoid silence. The profile conductances are engineering calibrations, not biological measurements of conductance.

**Track B — AI utility**
- Reliable firing is **not** the same as useful learning. Silent trials fell to ≈ 0% for minimal_na + NMDA on P3-H, and transfer improved there, but the full human-profile conditions also fired reliably while showing negative transfer with learned routing.
- The best P3-H Task B in this matrix is 0.845 (control, randomized routing); the best opt-in learned-routing Task B is 0.795 (minimal_na + NMDA). Both are below 0.920.

---

## 6. Gate 6 — numerics, parity and CI (new reporting format)

Damian's decision (7:32 PM ET, 2026-12-30): **keep the 1e-9 limit, and also report spike-count, spike-time and prediction agreement.** The limit is unchanged.

| Check | Result | Status |
|---|---|---|
| Default-path parity vs `6b7592b` (`_phase5c4_parity_runner.py`, working tree vs `git archive` of `6b7592b`) | Output strings identical | **Bit-identical** |
| Scalar vs batched, opt-ins on (5 configs, seed 831, 4 training trials + 8 eval trials) | predictions equal, weights and routing ≤ 1e-12 | Pass (new tests) |
| New 5C.7 tests | 9 passed, 0 failed | Pass |
| Full pytest suite | 165 passed, 0 failed, 0 skipped (156 previous + 9 new; 1207.50 s) | Pass |
| Hygiene check | 0 violations | Pass |

**CPU vs CUDA float64, seed 831, P2, learned routing** (batched engine; threshold 1e-9 on max |Δv_out|, |Δw|, |Δrouting|):

| Case | Protocol | max Δv_out (mV) | max Δw | max Δrouting | ≤ 1e-9 | spike-count agreement | max spike-time diff (ms) | prediction agreement | Δacc A / B | NaN/Inf |
|---|---|---:|---:|---:|---|---|---:|---|---|---:|
| control AdEx | first 6 trials | 5.68e-14 | 1.11e-16 | 5.55e-17 | yes | 6/6 | 0 (no spikes) | 6/6 | — | 0 |
| control AdEx | full 120 training trials | 5.47e-04 | 8.33e-10 | 3.66e-09 | **no** | 120/120 | 4.90e-05 | 120/120 | 0.000 / 0.000 | 0 |
| minimal_na + NMDA | first 6 trials | 4.23e-13 | 0 | 5.00e-16 | yes | 6/6 | 3.55e-15 | 6/6 | — | 0 |
| minimal_na + NMDA | full 120 training trials | 3.94e-11 | 5.55e-16 | 9.33e-15 | yes | 120/120 | 8.31e-13 | 120/120 | 0.000 / 0.000 | 0 |
| full Hunt fi8, learned | first 6 trials | 2.91e-13 | 1.11e-16 | 3.33e-16 | yes | 6/6 | 7.11e-15 | 6/6 | — | 0 |
| full Hunt fi8, learned | full 120 training trials | 3.48e-11 | 3.33e-16 | 2.44e-15 | yes | 120/120 | 2.56e-13 | 120/120 | 0.000 / 0.000 | 0 |

Reading: all three cases pass 1e-9 over the first 6 trials. Over the full 120 training trials the default AdEx control exceeds 1e-9 (voltage 5.47e-04, routing 3.66e-09) while spike counts, predictions and test accuracy agree exactly. Both minimal_na cases stay within 1e-9 over the full protocol. This matches the earlier diagnosis that float64 rounding grows on the AdEx exponential upstroke. Gate 6 for the default path is therefore **split**: parity, tests and NaN/Inf pass; the strict long-run CPU-vs-CUDA state check fails for the AdEx control, with full behavioral agreement. Under the strict 1e-9 requirement this is recorded as a Gate 6 failure for the default AdEx path on long runs, not as a pass.

---

## 7. Six-gate table (thresholds unchanged)

These are **5 development seeds (831–835)**, not a confirmation run. The "≥ 7/10 seeds" clauses are shown as positive-seed counts out of 5.

| Gate | Threshold (unchanged) | 5C.7 evidence (dev seeds 831–835) | Status |
|---|---|---|---|
| **Gate 1** | Retention: Joint ≥ 0.930, Forgetting ≤ 0.030, Task B ≥ 0.70 | P2 control learned: Joint 0.955, Fgt +0.005, B60 0.970. Opt-ins on P2 learned: minimal_na only Joint 0.965 / Fgt −0.010; minimal_na + NMDA Joint **0.915** / Fgt +0.030; full Hunt Joint 0.9525 / Fgt **+0.040**; full Planert Joint 0.9825 / Fgt +0.025. Earlier record: B2_1 15-seed forgetting +0.0300, exactly at the limit and not robust. | Control passes on these 5 seeds; minimal_na + NMDA and full Hunt learned fail on P2 |
| **Gate 2** | P2 low-budget dAULC ≥ +0.020, ≥ 7/10 seeds, CI > 0 | P2 control learned low-budget dAULC +0.0700 (4/5, CI [−0.0387, +0.1787]); minimal_na + NMDA +0.0733 (5/5, CI [+0.0169, +0.1297]); full Hunt fi8 learned −0.0033; full Planert fi8 learned −0.0117. Earlier 15-seed record passed. | Control mean passes but CI includes 0 on 5 seeds; not confirmation |
| **Gate 3** | P3-H dAULC ≥ +0.030, ≥ 7/10 seeds, Task B ≥ 0.920 | Best learned opt-in: minimal_na + NMDA dAULC +0.1413 (5/5, CI [+0.0929, +0.1896]) but Task B **0.795**. Best P3-H Task B overall: control random 0.845; full Hunt fi8 fixed 0.840. No condition reaches 0.920. | **Fail (open)** |
| **Gate 4** | Routing stability: ≥ 35% drift reduction, cosine ≥ 0.970, Task B adaptation allowed | Not re-measured as a drift-reduction gate in 5C.7. Earlier same-day re-measurement on B2_1 (15 dev seeds): drift reduction 80.58%, routing cosine 0.998637. 5C.7 routing cosine (pre- vs post-consolidation) for P2 learned: control 0.9664, minimal_na + NMDA 0.9795, full Hunt 0.9769 (a different quantity from the gate cosine). | Pass on earlier dev evidence; not re-evaluated here |
| **Gate 5** | Inferred context within 0.050 of oracle | P2 learned gaps (A, B): control (+0.010, 0.000), minimal_na + NMDA (0.000, −0.025). P3-H learned: control (−0.075, +0.050), minimal_na + NMDA (−0.030, 0.000), minimal_na only (−0.060, **+0.125**), full Hunt (**+0.095**, +0.005). | Pass on P2 for control and minimal_na + NMDA; some P3-H opt-in gaps exceed 0.050 |
| **Gate 6** | Numerics, parity, and CI; 1e-9 CPU-vs-CUDA kept, plus spike/prediction agreement | Default path bit-identical to 6b7592b; tests 9 passed, 0 failed / 165 passed, 0 failed, 0 skipped (156 previous + 9 new; 1207.50 s); no NaN/Inf. Long-run CPU-vs-CUDA: AdEx control fails 1e-9 (5.47e-04) with spikes/predictions 120/120; minimal_na cases pass 1e-9. CI: checked after push and recorded in the commit history | **Split** (see Section 6) |

---

## 8. Negative findings preserved

- Full human-profile combinations (Hunt fi8, Planert fi8) with learned routing gave **negative transfer** on P3 (dAULC −0.1287 and −0.0763, 0/5 seeds each) and P3-H (−0.0125 and −0.0500), and slightly negative on P2 (−0.0063 and −0.0087).
- Full Hunt fi8 learned on P3 forgot +0.135 of Task A.
- P2 forgetting rose from +0.005 (control learned) to +0.030 (minimal_na + NMDA) and +0.040 (full Hunt fi8 learned).
- minimal_na alone reduced silent trials but lowered P3 and P3-H Task B and Joint relative to the AdEx control.
- Even the best opt-in P3-H Task B (0.795 learned) is far from Gate 3's 0.920.
- The strict long-run CPU-vs-CUDA 1e-9 check still fails for the default AdEx control.

## 9. Research maturity

**Overall:** Level 3 (integrated experimental architecture) for the opt-in prototype on development seeds. Track A profile calibration is demonstrated under controlled conditions as isolated components. Track B shows one promising development result (P3-H learned minimal_na + NMDA) that does not meet Gate 3, and negative results for the full human-profile combinations. Levels are evidence levels, not deadlines.

## 10. Recommendation (for Damian to decide)

Keep the opt-in mechanisms available and off by default. The most promising development lead is **minimal_na + NMDA on the default synapse with learned routing**, which removed silent trials and raised P3-H transfer on 5 development seeds, but it did not reach Gate 3 and it increased P2 forgetting to the Gate 1 limit. The full human-profile + fan-in 8 combinations are not supported for learned routing on this evidence. Suggested next development step, if Damian wants it: diagnose why the human-profile combinations lose transfer under learned routing, and test minimal_na + NMDA on more development seeds before any confirmation proposal. Seeds 901–910 stay locked. Ledger decision recorded: **Refine**.

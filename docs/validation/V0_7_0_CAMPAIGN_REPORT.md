# v0.7.0 Seven-Capability Benchmark Campaign Report

**Release:** `v0.7.0`  
**Protocol:** `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md` (FROZEN in `v0.6.1`, SHA-256 `ae156f58fe742858e8672da84dca1ed059c87d4cbdd39474f608464f05e5b021`, zero protocol amendments)  
**Pre-Campaign Erratum & Snapshot Commit:** `defa4730ba47cb79ad3667f166492c9e274b55e8`  
**Preserved `v0.6.1` Tag Commit:** `2ce8ffbe0082070e8df5472c11caf70452f44891` (untouched)  
**Multi-Seed Plan:** 10 deterministic seeds `[101..110]` per capability  
**Campaign Outcome Tally:** **2 `Retain`** (Capabilities 1, 2) | **2 `Refine`** (Capabilities 5, 6) | **3 `Reject`** (Capabilities 3, 4, 7)

> **Scientific Scope & Non-Claim Notice:** These controlled synthetic benchmarks quantify where specific biological mechanisms in Unified Neuron-Synapse Architecture earn their computational overhead and where they currently fail. **No general claim of biological equivalence, superior AI performance over conventional models, or solved continual learning is authorized by these results.**

---

## 1. Pre-Campaign B3 Seed-Provenance Reconciliation

Before executing any `v0.7.0` benchmark, the `v0.6.1` Gate B prose inconsistency was reconciled in [`docs/validation/ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md`](ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md) (commit `defa4730ba47cb79ad3667f166492c9e274b55e8`) without altering `v0.6.1`:

- Line 35 of `GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.md` listed `101, 202, 303` among the 7 failed seeds of `[101..110]`. Seeds `202` and `303` belong exclusively to the historical 3-seed set `[101, 202, 303]`; only seed `101` is shared.
- In the expanded 10-seed set `[101..110]`, the **3 learned seeds** were `104, 105, 110` and the **7 failed seeds** (at `0.500`) were **`101, 102, 103, 106, 107, 108, 109`**.
- All summary statistics in `GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json` were verified exact over their labeled subsets; no seed results were inferred or altered.
- Fresh held-out denotes newly generated trial instances from disjoint RNG stream `seed + 10000` with shifted onset `U[-1.5, +2.0] ms` evaluated on the same trained model per seed ID.

---

## 2. Preflight Snapshot & Immutable Artifact Checksums

Recorded in `docs/validation/V0_7_0_PREFLIGHT_SNAPSHOT.json` prior to campaign execution and verified unchanged after completion:

| Immutable Artifact | SHA-256 |
|---|---|
| `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md` | `ae156f58fe742858e8672da84dca1ed059c87d4cbdd39474f608464f05e5b021` |
| `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (first 19 `v0.6.0` lines) | `7dad263cfceb36cdb587ca8ae8defeeb1939dba718a18ea3f5684de62d5cf891` |
| `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (first 27 `v0.6.0`+`v0.6.1` lines) | `eaca05c33217eb4ff084780eae3147816b562382b37c7e3a50d4eae93a01eff8` |
| `configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json` | `5aefd7db901a9fa40b72c834df4074d68e497c48937f2d314292ad566964a57b` |
| `manifests/RELEASE_v0.6.1_SHA256.json` | `5aa2ca9f9feb28e8ec4b214afb1046c0d024c755412ab86e2ba8b4a347d2c9d3` |

---

## 3. Master Seven-Capability Summary Table (10 Seeds `[101..110]`)

| # | Capability | Best UAN Variant (Params / Edges) | UAN Primary Metric (Mean +/- SD) | Param-Matched Baseline (Mean +/- SD) | Conventional Reference (Mean +/- SD) | Preregistered Threshold | Pass? | Decision |
|---:|---|---|---|---|---|---|---:|---|
| **1** | **Signal Integration** | `K2_v061_Calibrated` (2 tr / 10 tot / 4 e) | `1.000 +/- 0.000` (margin `26.927 +/- 0.406 mV`) | `ParamMatched_MLP_16p` (16p): `0.765 +/- 0.223` | `Conv_MLP_128p` (128p): `1.000 +/- 0.000`; `P0_AdEx`: `0.492 +/- 0.051` | K2 >= 0.85 AND K2 - P0 >= +0.15 | **PASS** | **`Retain`** |
| **2** | **Selective Processing** | `UAN_VIP_SST_Pyr_Modulated` (0 tr / 10 tot / 10 e) | `0.927 +/- 0.035` (SNR +`10.912 +/- 0.323 dB`) | `ParamMatched_GatedLinear_10p` (10p): `0.992 +/- 0.012` | `Conv_GRU_248p` (248p): `0.632 +/- 0.121`; `UAN_No_Mod`: `0.773 +/- 0.045` | Acc >= 0.85 AND >= +0.10 over unmodulated | **PASS** | **`Retain`** |
| **3** | **Temporal Learning** | `UAN_ThreeFactor_STDP` (8 tr / 8 tot / 8 e) | `0.545 +/- 0.142` ID / `0.545 +/- 0.142` OOD (1/10 > 0.75) | `ParamMatched_Linear_8p` (8p): `1.000 +/- 0.000` ID / `0.999 +/- 0.004` OOD | `Conv_GRU_194p` (194p): `0.500 +/- 0.000` | Mean >= 0.85 AND >= 8/10 seeds > 0.75 | **FAIL** | **`Reject`** |
| **4** | **Adaptation** | `UAN_STP_AdEx` (0 tr / 8 tot / 2 e) | `0.500 +/- 0.000` post-shift (delta -0.488) | `ParamMatched_MLP_7p` (7p): `0.700 +/- 0.258` | `Conv_GRU_194p` (194p): `0.932 +/- 0.078`; `UAN_Fixed`: `0.988 +/- 0.018`; `P0_LIF`: `0.967 +/- 0.021` | Post-shift >= 0.80 AND >= +0.10 over P0_LIF/UAN_Fixed | **FAIL** | **`Reject`** |
| **5** | **Associative Learning** | `UAN_ThreeFactor_STDP` (8 tr / 8 tot / 8 e) | 50ms: `0.772 +/- 0.159`; 100ms: `0.693 +/- 0.117` | `ParamMatched_Linear_8p` (8p): 50ms `0.992 +/- 0.009`; 100ms `0.992 +/- 0.009` | `Conv_GRU_230p` (230p): 50ms `0.500 +/- 0.000`; 100ms `0.500 +/- 0.000` | >= 0.85 @ 50 ms AND >= 0.75 @ 100 ms | **FAIL** | **`Refine`** |
| **6** | **Generalization** | `UAN_ThreeFactor_STDP` (8 tr / 8 tot / 8 e) | OOD `0.734 +/- 0.168`; gap `0.032 +/- 0.054` | `ParamMatched_Linear_8p` (8p): OOD `0.962 +/- 0.013`; gap `0.028 +/- 0.020` | `Conv_MLP_130p` (128p actual): OOD `0.964 +/- 0.015`; `Conv_GRU_230p`: `0.500 +/- 0.000` | OOD >= 0.80 AND gap <= param-matched | **FAIL** | **`Refine`** |
| **7** | **Stability** | `UAN_ThreeFactor_STDP` (8 tr / 8 tot / 8 e) | Partial: T2 `0.540 +/- 0.174`, Joint `0.637 +/- 0.119`; Full: T2 `0.250 +/- 0.175`, Joint `0.493 +/- 0.019` | `ParamMatched_Linear_8p` (8p): Partial Joint `0.890 +/- 0.066`; Full Joint `0.500 +/- 0.017` | `Conv_MLP_130p` (128p actual): Partial Joint `0.873 +/- 0.059`; Full Joint `0.513 +/- 0.029` | Acc_T2 >= 0.70 AND Joint > param-matched | **FAIL** | **`Reject`** |

---

## 4. Detailed Capability Results & Failure Tracking

### Capability 1 -- Signal Integration (**PASS -> `Retain`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAPS_1_2_4_RT.json` (`1_signal_integration`)
- **Split:** 80 train / 40 val / 80 test across seeds `[101..110]`.
- **Separation of claims:** This synthetic spatial-integration result demonstrates compartmental branch selectivity (+26.927 +/- 0.406 mV margin, delta +0.508 over `P0_AdEx`). It is reported **separately** from human somatic current-clamp biological correspondence and composite CV performance, where `P0_AdEx` remains the somatic current-clamp reference (cv_loss 12.292 vs K2_v061 12.381) and the 12 previously observed donors remain labeled `previously_observed_diagnostic`.

| Condition | Trainable | Total | Edges | Test Acc (Mean +/- SD) | Min - Max | Extra Metric | 10-Seed Wall | Device |
|---|---:|---:|---:|---:|---|---|---:|---|
| `K2_v061_Calibrated` | 2 | 10 | 4 | `1.000 +/- 0.000` | `1.000 - 1.000` | margin `26.927 +/- 0.406 mV` | 4.95 s | cpu (1-thread float64 batched) |
| `P0_AdEx` | 2 | 8 | 4 | `0.492 +/- 0.051` | `0.412 - 0.575` | margin `0.035 +/- 1.475 mV` | 3.99 s | cpu (1-thread float64 batched) |
| `ParamMatched_MLP_16p` | 16 | 16 | 12 | `0.765 +/- 0.223` | `0.500 - 1.000` | -- | 4.47 s | cpu (1-thread float32) |
| `Conv_MLP_128p` | 128 | 128 | 108 | `1.000 +/- 0.000` | `1.000 - 1.000` | -- | 0.61 s | cpu (1-thread float32) |

### Capability 2 -- Selective Processing (**PASS -> `Retain`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAPS_1_2_4_RT.json` (`2_selective_processing`)
- **Split:** 60 train / 30 val / 60 test across seeds `[101..110]`.
- **Finding:** Context-gated `OP-4a` / VIP->SST->Pyr disinhibition (`UAN_VIP_SST_Pyr_Modulated`) cleared both preregistered gates (0.927 >= 0.85 and delta +0.153 >= +0.10 over `UAN_No_Modulation`), delivering +10.912 +/- 0.323 dB SNR gain. `ParamMatched_GatedLinear_10p` reached 0.992 +/- 0.012; no AI-superiority claim is made.

| Condition | Trainable | Total | Edges | Test Acc (Mean +/- SD) | Min - Max | SNR Gain (dB) | 10-Seed Wall | Device |
|---|---:|---:|---:|---:|---|---|---:|---|
| `UAN_VIP_SST_Pyr_Modulated` | 0 | 10 | 10 | `0.927 +/- 0.035` | `0.867 - 0.967` | `10.912 +/- 0.323` | 7.71 s | cpu (1-thread float64 batched) |
| `UAN_No_Modulation` | 0 | 8 | 8 | `0.773 +/- 0.045` | `0.717 - 0.850` | `-0.074 +/- 0.476` | 7.44 s | cpu (1-thread float64 batched) |
| `ParamMatched_GatedLinear_10p` | 10 | 10 | 8 | `0.992 +/- 0.012` | `0.967 - 1.000` | -- | 4.13 s | cpu (1-thread float32) |
| `Conv_GRU_248p` | 248 | 248 | 78 | `0.632 +/- 0.121` | `0.450 - 0.817` | -- | 8.19 s | cpu (1-thread float32) |

### Capability 3 -- Temporal Learning (**FAIL -> `Reject`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAP3.json`
- **Split:** 80 train / 40 val / 80 ID test / 80 shifted-onset OOD test across seeds `[101..110]`.
- **Tracked failure:** Although delayed-arrival STDP timing is unit-tested, **silent-output deadlock persisted on 9/10 seeds** for `UAN_ThreeFactor_STDP` (only 1/10 seeds > 0.75, mean 0.545 +/- 0.142). Adding threshold homeostasis (`UAN_ThreeFactor_STDP_Homeostatic`, 0.526 +/- 0.048 ID / 0.543 +/- 0.067 OOD, 0/10 seeds > 0.75) did not clear the frozen threshold. `ParamMatched_Linear_8p` achieved 1.000 +/- 0.000 ID and 0.999 +/- 0.004 OOD.

| Condition | Trainable | Total | Edges | ID Test Acc | Shifted-OOD Acc | Seeds > 0.75 (ID/OOD) | 10-Seed Wall | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `UAN_Fixed` | 0 | 8 | 8 | `0.480 +/- 0.109` | `0.475 +/- 0.081` | 0/10 / 0/10 | 620.78 s | cpu (1-thread float64) |
| `UAN_STP_Only` | 0 | 8 | 8 | `0.485 +/- 0.068` | `0.512 +/- 0.087` | 0/10 / 0/10 | 588.47 s | cpu (1-thread float64) |
| `UAN_ThreeFactor_STDP` | 8 | 8 | 8 | `0.545 +/- 0.142` | `0.545 +/- 0.142` | 1/10 / 1/10 | 737.35 s | cpu (1-thread float64) |
| `UAN_ThreeFactor_STDP_Homeostatic` | 10 | 10 | 8 | `0.526 +/- 0.048` | `0.543 +/- 0.067` | 0/10 / 0/10 | 851.80 s | cpu (1-thread float64) |
| `ParamMatched_Linear_8p` | 8 | 8 | 8 | `1.000 +/- 0.000` | `0.999 +/- 0.004` | 10/10 / 10/10 | 4.15 s | cpu (1-thread float32) |
| `Conv_GRU_194p` | 194 | 194 | 60 | `0.500 +/- 0.000` | `0.500 +/- 0.000` | 0/10 / 0/10 | 8.91 s | cpu (1-thread float32) |

### Capability 4 -- Adaptation (**FAIL -> `Reject`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAPS_1_2_4_RT.json` (`4_adaptation`)
- **Split:** 60 train / 40 pre-shift test / 40 post-shift test across seeds `[101..110]`.
- **Tracked failure:** Under the 3x firing-rate step shift, `UAN_STP_AdEx` collapsed to 0.500 +/- 0.000 in both pre-shift and post-shift regimes due to synaptic over-depression and AdEx adaptation, whereas unadapted `UAN_Fixed` (0.988 +/- 0.018) and `P0_LIF` (0.967 +/- 0.021) solved the task cleanly (delta -0.488).

| Condition | Trainable | Total | Edges | Pre-Shift Acc | Post-Shift Acc | Adapt Time (ms) | 10-Seed Wall | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `UAN_STP_AdEx` | 0 | 8 | 2 | `0.500 +/- 0.000` | `0.500 +/- 0.000` | `0.00 +/- 0.00` | 7.82 s | cpu (1-thread float64 batched) |
| `UAN_Fixed` | 0 | 6 | 2 | `0.967 +/- 0.033` | `0.988 +/- 0.018` | `1.10 +/- 0.70` | 9.94 s | cpu (1-thread float64 batched) |
| `P0_LIF` | 0 | 4 | 2 | `0.960 +/- 0.032` | `0.967 +/- 0.021` | `0.65 +/- 0.24` | 2.40 s | cpu (1-thread float64 batched) |
| `ParamMatched_MLP_7p` | 7 | 7 | 4 | `0.685 +/- 0.239` | `0.700 +/- 0.258` | -- | 4.41 s | cpu (1-thread float32) |
| `Conv_GRU_194p` | 194 | 194 | 60 | `0.867 +/- 0.060` | `0.932 +/- 0.078` | -- | 7.59 s | cpu (1-thread float32) |

### Capability 5 -- Associative Learning (**FAIL -> `Refine`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAP5.json`
- **Split:** 60 train / 30 val / 60 test per silent gap (25, 50, 100 ms) across seeds `[101..110]`.
- **Finding:** `UAN_ThreeFactor_STDP` demonstrated genuine delayed credit assignment across all three silent gaps (0.795 +/- 0.207 @ 25ms, 0.772 +/- 0.159 @ 50ms, 0.693 +/- 0.117 @ 100ms), well above `UAN_Fixed` and `UAN_STP_Only`, but high across-seed variance kept both means below the preregistered >= 0.85 @ 50 ms and >= 0.75 @ 100 ms gates.

| Condition | Trainable | Total | Edges | Acc @ 25 ms | Acc @ 50 ms | Acc @ 100 ms | 10-Seed Wall | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `UAN_Fixed` | 0 | 8 | 8 | `0.463 +/- 0.068` | `0.495 +/- 0.093` | `0.508 +/- 0.081` | 1278.65 s | cpu (1-thread float64) |
| `UAN_STP_Only` | 0 | 8 | 8 | `0.522 +/- 0.065` | `0.515 +/- 0.095` | `0.512 +/- 0.068` | 1291.77 s | cpu (1-thread float64) |
| `UAN_ThreeFactor_STDP` | 8 | 8 | 8 | `0.795 +/- 0.207` | `0.772 +/- 0.159` | `0.693 +/- 0.117` | 2017.70 s | cpu (1-thread float64) |
| `ParamMatched_Linear_8p` | 8 | 8 | 8 | `0.993 +/- 0.009` | `0.992 +/- 0.009` | `0.992 +/- 0.009` | 4.12 s | cpu (1-thread float32) |
| `Conv_GRU_230p` | 230 | 230 | 72 | `0.500 +/- 0.000` | `0.500 +/- 0.000` | `0.500 +/- 0.000` | 33.16 s | cpu (1-thread float32) |

### Capability 6 -- Generalization (**FAIL -> `Refine`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAP6.json`
- **Split:** 80 clean train / 40 clean val / 60 ID test / 3 x 60 OOD test (4 ms jitter, 30% spike dropout, 1.5x rate scaling) across seeds `[101..110]`.
- **Finding:** `UAN_ThreeFactor_STDP` achieved 0.734 +/- 0.168 mean OOD (gap 0.032 +/- 0.054) and `UAN_Full_Compartmental` achieved 0.671 +/- 0.140 OOD (gap 0.029 +/- 0.053), below the >= 0.80 OOD gate and slightly exceeding `ParamMatched_Linear_8p` degradation (0.028 +/- 0.020). Note: `Conv_MLP_130p` has exactly 128 trainable/total parameters.

| Condition | Trainable | Total | Edges | ID Acc | Mean OOD Acc | Degradation Gap | Jitter / Dropout / Rate-Scale | 10-Seed Wall |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `UAN_ThreeFactor_STDP` | 8 | 8 | 8 | `0.767 +/- 0.194` | `0.734 +/- 0.168` | `0.032 +/- 0.054` | `0.758` / `0.722` / `0.723` | 784.04 s |
| `UAN_Full_Compartmental` | 8 | 8 | 8 | `0.700 +/- 0.159` | `0.671 +/- 0.140` | `0.029 +/- 0.053` | `0.707` / `0.663` / `0.643` | 831.10 s |
| `ParamMatched_Linear_8p` | 8 | 8 | 8 | `0.990 +/- 0.018` | `0.962 +/- 0.013` | `0.028 +/- 0.020` | `0.997` / `0.893` / `0.997` | 5.13 s |
| `Conv_MLP_130p` | 128 | 128 | 108 | `0.987 +/- 0.017` | `0.964 +/- 0.015` | `0.023 +/- 0.025` | `0.997` / `0.900` / `0.995` | 0.30 s |
| `Conv_GRU_230p` | 230 | 230 | 72 | `0.500 +/- 0.000` | `0.500 +/- 0.000` | `0.000 +/- 0.000` | `0.500` / `0.500` / `0.500` | 5.59 s |

### Capability 7 -- Stability (**FAIL -> `Reject`**)
- **Raw artifact:** `docs/validation/V0_7_0_CAP7.json`
- **Split:** Task 1 (60 train / 40 test) -> Task 2 (60 train / 40 test), zero replay, across seeds `[101..110]` in `partial_conflict` and `full_reversal` regimes.
- **Tracked failure (rigidity vs. retention):** `UAN_ThreeFactor_STDP` recorded `Forgetting = 0.000 +/- 0.000` in both regimes **strictly because it failed to acquire Task 2** (`Acc_T2 = 0.540 +/- 0.174` partial, `0.250 +/- 0.175` full reversal, failing the preregistered `Acc_T2 >= 0.70` acquisition gate). Joint score (0.637 +/- 0.119 partial / 0.493 +/- 0.019 full) trailed `ParamMatched_Linear_8p` (0.890 +/- 0.066 / 0.500 +/- 0.017). Zero forgetting under failed Task 2 acquisition is **plasticity-rigidity deadlock**, not continual learning.

#### 7A. Partial Conflict Regime
| Condition | Trainable | Total | Edges | `Acc_T1_before` | `Acc_T2` | `Acc_T1_after` | `Forgetting` | `Joint Score` | 10-Seed Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `UAN_Fixed` | 0 | 8 | 8 | `0.483 +/- 0.084` | `0.523 +/- 0.071` | `0.483 +/- 0.084` | `0.000 +/- 0.000` | `0.503 +/- 0.039` | 317.28 s |
| `UAN_STP_Only` | 0 | 8 | 8 | `0.458 +/- 0.033` | `0.530 +/- 0.098` | `0.458 +/- 0.033` | `0.000 +/- 0.000` | `0.494 +/- 0.044` | 316.12 s |
| `UAN_ThreeFactor_STDP` | 8 | 8 | 8 | `0.735 +/- 0.176` | `0.540 +/- 0.174` | `0.735 +/- 0.176` | `0.000 +/- 0.000` | `0.637 +/- 0.119` | 622.21 s |
| `ParamMatched_Linear_8p` | 8 | 8 | 8 | `0.922 +/- 0.091` | `0.943 +/- 0.057` | `0.838 +/- 0.087` | `0.085 +/- 0.093` | `0.890 +/- 0.066` | 5.73 s |
| `Conv_MLP_130p` | 128 | 128 | 108 | `0.918 +/- 0.081` | `0.960 +/- 0.027` | `0.785 +/- 0.107` | `0.132 +/- 0.130` | `0.873 +/- 0.059` | 0.70 s |
| `Conv_GRU_230p` | 230 | 230 | 72 | `0.500 +/- 0.000` | `0.535 +/- 0.111` | `0.540 +/- 0.126` | `-0.040 +/- 0.126` | `0.537 +/- 0.119` | 17.04 s |

#### 7B. Full Reversal Regime
| Condition | Trainable | Total | Edges | `Acc_T1_before` | `Acc_T2` | `Acc_T1_after` | `Forgetting` | `Joint Score` | 10-Seed Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `UAN_Fixed` | 0 | 8 | 8 | `0.483 +/- 0.084` | `0.515 +/- 0.095` | `0.483 +/- 0.084` | `0.000 +/- 0.000` | `0.499 +/- 0.047` | 343.46 s |
| `UAN_STP_Only` | 0 | 8 | 8 | `0.458 +/- 0.033` | `0.542 +/- 0.109` | `0.458 +/- 0.033` | `0.000 +/- 0.000` | `0.500 +/- 0.051` | 332.51 s |
| `UAN_ThreeFactor_STDP` | 8 | 8 | 8 | `0.735 +/- 0.176` | `0.250 +/- 0.175` | `0.735 +/- 0.176` | `0.000 +/- 0.000` | `0.493 +/- 0.019` | 602.32 s |
| `ParamMatched_Linear_8p` | 8 | 8 | 8 | `0.922 +/- 0.091` | `0.945 +/- 0.066` | `0.055 +/- 0.081` | `0.867 +/- 0.108` | `0.500 +/- 0.017` | 0.27 s |
| `Conv_MLP_130p` | 128 | 128 | 108 | `0.918 +/- 0.081` | `0.963 +/- 0.038` | `0.062 +/- 0.064` | `0.855 +/- 0.108` | `0.513 +/- 0.029` | 0.64 s |
| `Conv_GRU_230p` | 230 | 230 | 72 | `0.500 +/- 0.000` | `0.500 +/- 0.000` | `0.500 +/- 0.000` | `0.000 +/- 0.000` | `0.500 +/- 0.000` | 14.94 s |

---

## 5. Same-Device Runtime, Memory, and Energy Boundaries

- **Raw artifact:** `docs/validation/V0_7_0_CAPS_1_2_4_RT.json` (`runtime_benchmark`)
- **Workload:** B = 256 parallel trials x 100 simulation steps (25,600 neuron-steps).
- **Energy boundary policy:** CPU energy is unmeasured (null) and is **never** compared against GPU board power (nvidia-smi). GPU energy is compared strictly GPU-vs-GPU on the same NVIDIA GeForce RTX 5070.

| Device & Model | Wall Time (s) | Throughput | Memory | GPU Power (W) | GPU Energy (J) |
|---|---:|---:|---:|---:|---:|
| **CPU (4 thr)** `UAN_K2_batched_float64` | `0.0976` | `262,416.9` neuron-steps/s | `570.5` MB RSS | unmeasured | unmeasured |
| **CPU (4 thr)** `UAN_K2_batched_float32` | `0.1205` | `212,440.2` neuron-steps/s | `570.8` MB RSS | unmeasured | unmeasured |
| **CPU (4 thr)** `Conv_GRU_batched_float32` | `0.00757` | `33,837.4` trials/s | -- | unmeasured | unmeasured |
| **CUDA (RTX 5070)** `UAN_K2_batched_float64` | `0.4782` | `53,533.2` neuron-steps/s | `8.75` MB VRAM | `23.42` | `11.200` |
| **CUDA (RTX 5070)** `UAN_K2_batched_float32` | `0.4768` | `53,685.9` neuron-steps/s | `8.64` MB VRAM | `35.95` | `17.140` |
| **CUDA (RTX 5070)** `Conv_GRU_batched_float32` | `0.000427` | `599,250.9` trials/s | `34.64` MB VRAM | `40.63` | `0.01736` |

- **Key runtime finding:** Batched CPU (float64) is **4.90x faster** than naive step-by-step CUDA (float64) and **3.96x faster** in float32, confirming batched CPU as the required performance reference until sync-free fused CUDA kernels exist. On the same RTX 5070 GPU, `Conv_GRU_batched_float32` ran 1,116x faster and used 645x less GPU board energy than `UAN_K2_batched_float64` (0.0174 J vs 11.200 J).

---

## 6. Open Limitations & Unresolved Failures

1. **Capability 3 (Temporal Learning -- `Reject`):** Silent-output deadlock persisted on 9/10 seeds for `UAN_ThreeFactor_STDP`, and threshold homeostasis (0/10 seeds > 0.75) failed to resolve it.
2. **Capability 4 (Adaptation -- `Reject`):** `UAN_STP_AdEx` suffered over-depression / adaptation collapse (0.500 post-shift) where unadapted `UAN_Fixed` (0.988) and `P0_LIF` (0.968) succeeded.
3. **Capability 7 (Stability -- `Reject`):** Plasticity-rigidity deadlock prevented Task 2 acquisition (0.540 partial, 0.250 full reversal) despite 0.000 measured forgetting.
4. **Capabilities 5 & 6 (`Refine`):** Delayed credit assignment and OOD generalization are functional above chance but trail `ParamMatched_Linear_8p` and miss preregistered thresholds due to high across-seed variance.
5. **Human Biological Validation (Unchanged from `v0.6.1`):**
   - Raw DANDI:002018 NWB voltage traces remain absent locally (feature-level correspondence only, not waveform-level validation).
   - Specific membrane capacitance (C_m: Eyal et al. 2016 ~0.45 uF/cm^2 vs. Gooch et al. 2022 ~0.9-1.0 uF/cm^2) remains an open discrepancy.
   - `P0_AdEx` remains the somatic current-clamp reference; the 12 previously observed donors remain `previously_observed_diagnostic`, and a fresh independent human cohort is still required for confirmatory K2 validation.


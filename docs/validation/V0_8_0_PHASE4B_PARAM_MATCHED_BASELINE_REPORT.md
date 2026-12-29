# v0.8.0 Phase 4B — Supplementary 16-Parameter Linear Baseline Audit Report

**Date:** 2026-12-28  
**Protocol:** `docs/validation/V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_PROTOCOL.md`  
**Frozen Protocol SHA-256:** `6d52f931a064bc786c13903f7b963f64b76c95ac68bf670c412ec4ac2e8158a9`  
**Results JSON:** `docs/validation/V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_RESULTS.json`  
**Untouched Phase 4 Protocol SHA-256:** `7a1357eb7f7a35e65dc14ec91be895878b3b6f0886ab7dd88b1cda80af11b7fa`  
**Script:** `scripts/run_v080_phase4b_param_matched_baseline.py` (imports Phase 4 & v0.7.0 utilities without modifying them)  
**Precision Mode:** Verified `cpu_float64` (UAN) / `cpu_float32` 1-thread (Linear, GRU) on the same CPU

---

## 1. Executive Summary & Three Separate Conclusions

Per Damian Arthur Palumbo's decision (2026-12-28, 9:55 PM ET), this supplementary audit tests whether `Comb_BC_Redundant_RateNorm` (16 trainable parameters) outperforms a genuinely parameter-matched, representation-matched 16-parameter linear baseline (`ParamMatched_Linear_16p_RepMatched`), keeping **three conclusions strictly separate** and adding **no new gates, tolerances, or rules**:

### Conclusion A — Original Frozen Cap 6 Threshold Against the 8-Parameter Linear Baseline
- **Verdict: Met (unchanged from Phase 4, and replicated on fresh seeds `501..510`).**
- The published Phase 4 result (`301..310`: `Comb_BC_Redundant_RateNorm` Mean OOD `0.9322`, gap `0.0144` vs `ParamMatched_Linear_8p` gap `0.0367`; `101..110`: Mean OOD `0.9100`, gap `0.0183` vs `0.0278`) is retained untouched.
- On the new fresh confirmation seeds `501..510`, `Comb_BC_Redundant_RateNorm` again satisfies both clauses of the frozen Cap 6 rule: Mean OOD `0.9056 >= 0.80` (9/10 seeds `>= 0.80`) and gap `0.0144 <= 0.0389` (`ParamMatched_Linear_8p`).

### Conclusion B — Does the 16-Parameter UAN Outperform the Genuine 16-Parameter Linear Baseline?
- **Verdict: No on absolute accuracy (ID, Rate 1.5×, Dropout 30%, Jitter 4 ms, Mean OOD), seed stability, and compute cost; Yes only on the relative ID→OOD degradation gap (`0.0144` vs `0.0383` / `0.0394`), which is confounded by UAN's 7.5 percentage-point lower ID accuracy.**
- On fresh confirmation seeds `501..510`, `ParamMatched_Linear_16p_RepMatched` (16 genuinely connected trainable weights, 0 biases, 16 edges, 0 extra state, rank 8) outperforms `Comb_BC_Redundant_RateNorm` on every accuracy metric:
  - **ID:** `0.9950 ± 0.0112` vs `0.9200 ± 0.0470` (`+0.0750`)
  - **Rate 1.5×:** `1.0000 ± 0.0000` vs `0.9267 ± 0.0903` (`+0.0733`)
  - **Dropout 30%:** `0.8967 ± 0.0414` vs `0.8800 ± 0.0422` (`+0.0167`)
  - **Jitter 4 ms:** `0.9733 ± 0.0141` vs `0.9100 ± 0.0370` (`+0.0633`)
  - **Mean OOD:** `0.9567 ± 0.0136` (10/10 `>= 0.80`) vs `0.9056 ± 0.0515` (9/10 `>= 0.80`) (`+0.0511`)
- Both the rate-normalized variant (`ParamMatched_Linear_16p_RepMatched_RateNorm`: ID `0.9950`, Mean OOD `0.9556`, gap `0.0394`) and the unexpanded two-window 16p linear baseline (`ParamMatched_Linear_16p_Unexpanded_TwoWindow`: ID `0.9933`, Mean OOD `0.9567`, gap `0.0367`) show the exact same pattern.
- **Therefore, a parameter-matched superiority claim for `Comb_BC_Redundant_RateNorm` on Cap 6 is NOT supported.**

### Conclusion C — Does Compartmental Processing Add Benefit Beyond the Redundant Representation Itself?
- **Verdict: Within the UAN family, yes for closing UAN's own rate-shift vulnerability; relative to a conventional linear classifier on the same redundant dual-delay representation, no accuracy advantage is demonstrated.**
- Within the UAN family on `501..510`, combining dual-delay redundant pathways (`B`) with rate normalization (`C`) raises Mean OOD from `0.8517` (`B0`) and `0.8617` (`C_RateNorm`) to `0.9056` (`Comb_BC`), while cutting the UAN's ID→OOD gap from `0.0583` to `0.0144`.
- However, a conventional linear classifier already achieves `0.9561` Mean OOD with 8 parameters and `0.9567` with 16 rep-matched parameters — ~5.1 percentage points higher than `Comb_BC` (`0.9056`) with far lower variance and ~27,000× faster inference. Thus, on this linearly separable 4-channel spike-count task, compartmental K2/STP/A5 dynamics do not yield higher accuracy than a linear classifier given the same dual-delay representation, though UAN does maintain flatter relative ID→OOD stability under 1-pass online local STDP learning.

### GRU Baseline Visibility & Scope Discipline
- `Conv_GRU_230p_MeanPool_Audited` continues to perform strongly on both `dev (401..405)` (ID `0.9900`, Mean OOD `0.9344`) and `confirm (501..510)` (ID `0.9850`, Mean OOD `0.9250`, 10/10 `>= 0.80`).
- Legacy `Conv_GRU_230p` (`h[-1]` readout after 30 trailing zero steps) remains severely degraded (Mean OOD `0.5478` dev / `0.6444` confirm) and **must never be used to claim UAN superiority**.
- No general-purpose AI superiority claim is made from this audit. The nine open Phase 5 questions remain unchanged (note: because Phase 4B consumed seeds `401..405` and `501..510`, Phase 5 will require fresh unused seeds when executed).

---

## 2. Fresh Confirmation Results — Seeds `501..510` (Frozen, Zero Tuning)

| Condition | Params | Edges | Biases | ID Acc (mean ± SD) | Rate 1.5x | Dropout 30% | Jitter 4 ms | Mean OOD (≥0.80) | Gap (ID - OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ParamMatched_Linear_8p` | 8 | 8 | 0 | 0.9950 ± 0.0081 | 1.0000 ± 0.0000 | 0.8867 ± 0.0463 | 0.9817 ± 0.0123 | 0.9561 ± 0.0149 (10/10) | 0.0389 ± 0.0180 |
| `ParamMatched_Linear_16p_RepMatched` | 16 | 16 | 0 | 0.9950 ± 0.0112 | 1.0000 ± 0.0000 | 0.8967 ± 0.0414 | 0.9733 ± 0.0141 | 0.9567 ± 0.0136 (10/10) | 0.0383 ± 0.0200 |
| `ParamMatched_Linear_16p_RepMatched_RateNorm` | 16 | 16 | 0 | 0.9950 ± 0.0112 | 1.0000 ± 0.0000 | 0.8933 ± 0.0387 | 0.9733 ± 0.0141 | 0.9556 ± 0.0128 (10/10) | 0.0394 ± 0.0182 |
| `ParamMatched_Linear_16p_Unexpanded_TwoWindow` | 16 | 16 | 0 | 0.9933 ± 0.0086 | 1.0000 ± 0.0000 | 0.8900 ± 0.0504 | 0.9800 ± 0.0070 | 0.9567 ± 0.0159 (10/10) | 0.0367 ± 0.0158 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 72 | 38 | 0.9850 ± 0.0166 | 0.9883 ± 0.0137 | 0.8267 ± 0.0599 | 0.9600 ± 0.0316 | 0.9250 ± 0.0293 (10/10) | 0.0600 ± 0.0259 |
| `Conv_GRU_230p` | 230 | 72 | 38 | 0.6750 ± 0.2298 | 0.6717 ± 0.2259 | 0.6000 ± 0.1403 | 0.6617 ± 0.2120 | 0.6444 ± 0.1899 (4/10) | 0.0306 ± 0.0493 |
| `B0_Integrated_Core_A5` | 8 | 8 | 0 | 0.9100 ± 0.0896 | 0.8117 ± 0.1060 | 0.8517 ± 0.0755 | 0.8917 ± 0.1019 | 0.8517 ± 0.0879 (9/10) | 0.0583 ± 0.0393 |
| `C_RateNorm` | 8 | 8 | 0 | 0.9333 ± 0.0385 | 0.8417 ± 0.0649 | 0.8467 ± 0.0592 | 0.8967 ± 0.0514 | 0.8617 ± 0.0433 (9/10) | 0.0717 ± 0.0421 |
| `Comb_BC_Redundant_RateNorm` | 16 | 16 | 0 | 0.9200 ± 0.0470 | 0.9267 ± 0.0903 | 0.8800 ± 0.0422 | 0.9100 ± 0.0370 | 0.9056 ± 0.0515 (9/10) | 0.0144 ± 0.0459 |

### Per-Seed Confirmation Breakdown (`501..510`) — Key Comparisons

| Seed | `ParamMatched_Linear_8p` (ID / OOD / Gap) | `ParamMatched_Linear_16p_RepMatched` (ID / OOD / Gap) | `ParamMatched_Linear_16p_RepMatched_RateNorm` (ID / OOD / Gap) | `Comb_BC_Redundant_RateNorm` (ID / OOD / Gap) | `Conv_GRU_230p_MeanPool_Audited` (ID / OOD / Gap) |
|---:|---:|---:|---:|---:|---:|
| 501 | 0.9833 / 0.9389 / 0.0444 | 1.0000 / 0.9444 / 0.0556 | 1.0000 / 0.9444 / 0.0556 | 0.9167 / 0.9167 / 0.0000 | 1.0000 / 0.9278 / 0.0722 |
| 502 | 0.9833 / 0.9667 / 0.0167 | 1.0000 / 0.9611 / 0.0389 | 1.0000 / 0.9611 / 0.0389 | 0.9167 / 0.9278 / -0.0111 | 1.0000 / 0.9111 / 0.0889 |
| 503 | 1.0000 / 0.9667 / 0.0333 | 1.0000 / 0.9500 / 0.0500 | 1.0000 / 0.9500 / 0.0500 | 0.9500 / 0.9167 / 0.0333 | 0.9833 / 0.9722 / 0.0111 |
| 504 | 1.0000 / 0.9278 / 0.0722 | 1.0000 / 0.9333 / 0.0667 | 1.0000 / 0.9333 / 0.0667 | 0.9667 / 0.9167 / 0.0500 | 0.9500 / 0.8722 / 0.0778 |
| 505 | 1.0000 / 0.9444 / 0.0556 | 0.9667 / 0.9611 / 0.0056 | 0.9667 / 0.9556 / 0.0111 | 0.9000 / 0.9278 / -0.0278 | 0.9833 / 0.9111 / 0.0722 |
| 506 | 1.0000 / 0.9667 / 0.0333 | 1.0000 / 0.9722 / 0.0278 | 1.0000 / 0.9722 / 0.0278 | 0.9500 / 0.8944 / 0.0556 | 1.0000 / 0.9389 / 0.0611 |
| 507 | 1.0000 / 0.9611 / 0.0389 | 1.0000 / 0.9444 / 0.0556 | 1.0000 / 0.9444 / 0.0556 | 0.9833 / 0.9000 / 0.0833 | 0.9833 / 0.9111 / 0.0722 |
| 508 | 1.0000 / 0.9500 / 0.0500 | 1.0000 / 0.9556 / 0.0444 | 1.0000 / 0.9556 / 0.0444 | 0.8167 / 0.7667 / 0.0500 | 1.0000 / 0.9278 / 0.0722 |
| 509 | 1.0000 / 0.9667 / 0.0333 | 1.0000 / 0.9722 / 0.0278 | 1.0000 / 0.9722 / 0.0278 | 0.9000 / 0.9389 / -0.0389 | 0.9833 / 0.9667 / 0.0167 |
| 510 | 0.9833 / 0.9722 / 0.0111 | 0.9833 / 0.9722 / 0.0111 | 0.9833 / 0.9667 / 0.0167 | 0.9000 / 0.9500 / -0.0500 | 0.9667 / 0.9111 / 0.0556 |

---

## 3. Development Results — Seeds `401..405`

| Condition | Params | Edges | Biases | ID Acc (mean ± SD) | Rate 1.5x | Dropout 30% | Jitter 4 ms | Mean OOD (≥0.80) | Gap (ID - OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ParamMatched_Linear_8p` | 8 | 8 | 0 | 0.9933 ± 0.0091 | 0.9967 ± 0.0075 | 0.8800 ± 0.0274 | 0.9900 ± 0.0091 | 0.9556 ± 0.0104 (5/5) | 0.0378 ± 0.0138 |
| `ParamMatched_Linear_16p_RepMatched` | 16 | 16 | 0 | 0.9967 ± 0.0075 | 0.9967 ± 0.0075 | 0.8767 ± 0.0560 | 0.9933 ± 0.0091 | 0.9556 ± 0.0196 (5/5) | 0.0411 ± 0.0128 |
| `ParamMatched_Linear_16p_RepMatched_RateNorm` | 16 | 16 | 0 | 0.9967 ± 0.0075 | 0.9967 ± 0.0075 | 0.8833 ± 0.0527 | 0.9933 ± 0.0091 | 0.9578 ± 0.0183 (5/5) | 0.0389 ± 0.0118 |
| `ParamMatched_Linear_16p_Unexpanded_TwoWindow` | 16 | 16 | 0 | 0.9933 ± 0.0091 | 0.9967 ± 0.0075 | 0.8733 ± 0.0190 | 0.9933 ± 0.0091 | 0.9544 ± 0.0072 (5/5) | 0.0389 ± 0.0079 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 72 | 38 | 0.9900 ± 0.0091 | 0.9933 ± 0.0091 | 0.8233 ± 0.0494 | 0.9867 ± 0.0139 | 0.9344 ± 0.0206 (5/5) | 0.0556 ± 0.0171 |
| `Conv_GRU_230p` | 230 | 72 | 38 | 0.5667 ± 0.1491 | 0.5733 ± 0.1640 | 0.5133 ± 0.0298 | 0.5567 ± 0.1267 | 0.5478 ± 0.1068 (0/5) | 0.0189 ± 0.0422 |
| `B0_Integrated_Core_A5` | 8 | 8 | 0 | 0.9200 ± 0.0545 | 0.8233 ± 0.0796 | 0.8567 ± 0.0384 | 0.8900 ± 0.0585 | 0.8567 ± 0.0514 (4/5) | 0.0633 ± 0.0575 |
| `C_RateNorm` | 8 | 8 | 0 | 0.9200 ± 0.0721 | 0.8633 ± 0.0740 | 0.8300 ± 0.0811 | 0.8833 ± 0.0471 | 0.8589 ± 0.0613 (5/5) | 0.0611 ± 0.0663 |
| `Comb_BC_Redundant_RateNorm` | 16 | 16 | 0 | 0.9200 ± 0.0594 | 0.8867 ± 0.1017 | 0.8667 ± 0.0791 | 0.8900 ± 0.0303 | 0.8811 ± 0.0574 (4/5) | 0.0389 ± 0.0281 |

### Per-Seed Development Breakdown (`401..405`) — Key Comparisons

| Seed | `ParamMatched_Linear_8p` (ID / OOD / Gap) | `ParamMatched_Linear_16p_RepMatched` (ID / OOD / Gap) | `ParamMatched_Linear_16p_RepMatched_RateNorm` (ID / OOD / Gap) | `Comb_BC_Redundant_RateNorm` (ID / OOD / Gap) | `Conv_GRU_230p_MeanPool_Audited` (ID / OOD / Gap) |
|---:|---:|---:|---:|---:|---:|
| 401 | 1.0000 / 0.9667 / 0.0333 | 1.0000 / 0.9611 / 0.0389 | 1.0000 / 0.9611 / 0.0389 | 0.8167 / 0.7944 / 0.0222 | 0.9833 / 0.9278 / 0.0556 |
| 402 | 1.0000 / 0.9500 / 0.0500 | 1.0000 / 0.9722 / 0.0278 | 1.0000 / 0.9722 / 0.0278 | 0.9500 / 0.9278 / 0.0222 | 1.0000 / 0.9278 / 0.0722 |
| 403 | 1.0000 / 0.9500 / 0.0500 | 1.0000 / 0.9667 / 0.0333 | 1.0000 / 0.9722 / 0.0278 | 0.9667 / 0.9167 / 0.0500 | 1.0000 / 0.9667 / 0.0333 |
| 404 | 0.9833 / 0.9444 / 0.0389 | 0.9833 / 0.9222 / 0.0611 | 0.9833 / 0.9278 / 0.0556 | 0.9333 / 0.9167 / 0.0167 | 0.9833 / 0.9111 / 0.0722 |
| 405 | 0.9833 / 0.9667 / 0.0167 | 1.0000 / 0.9556 / 0.0444 | 1.0000 / 0.9556 / 0.0444 | 0.9333 / 0.8500 / 0.0833 | 0.9833 / 0.9389 / 0.0444 |

---

## 4. Parameter, Edge, Bias, State & Separate Compute/Cost Accounting (Confirmation `501..510`)

Because UAN uses 1-pass online 3-factor STDP in `cpu_float64` ODE simulation while the linear and GRU baselines use full-batch Adam in `cpu_float32`, training and inference costs are reported separately:

| Condition | Device / Precision | Train Trials × Epochs | Train Wall (s) | Infer Trials | Infer Wall (s) | Infer (ms/trial) | Total Wall (s) | Extra State |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ParamMatched_Linear_8p` | cpu (1-thread float32) | 80 × 50 | 0.919 ± 0.776 | 240 | 0.0031 ± 0.0026 | 0.013 | 0.922 | 0 |
| `ParamMatched_Linear_16p_RepMatched` | cpu (1-thread float32) | 80 × 50 | 0.788 ± 0.666 | 240 | 0.0026 ± 0.0006 | 0.011 | 0.791 | 0 |
| `ParamMatched_Linear_16p_RepMatched_RateNorm` | cpu (1-thread float32) | 80 × 50 | 0.719 ± 0.605 | 240 | 0.0046 ± 0.0010 | 0.019 | 0.723 | 1 scalar (r_ref from tr only) |
| `ParamMatched_Linear_16p_Unexpanded_TwoWindow` | cpu (1-thread float32) | 80 × 50 | 0.724 ± 0.612 | 240 | 0.0023 ± 0.0007 | 0.009 | 0.726 | 0 |
| `Conv_GRU_230p_MeanPool_Audited` | cpu (1-thread float32) | 80 × 150 | 3.470 ± 0.786 | 240 | 0.0150 ± 0.0034 | 0.062 | 3.485 | 6 hidden units (mean-pooled) |
| `Conv_GRU_230p` | cpu (1-thread float32) | 80 × 35 | 1.311 ± 0.614 | 240 | 0.0151 ± 0.0056 | 0.063 | 1.326 | 6 hidden units (h[-1], legacy ref only) |
| `B0_Integrated_Core_A5` | cpu (1-thread float64) | 80 × 1 | 23.910 ± 1.031 | 240 | 70.5886 ± 3.3796 | 294.119 | 94.498 | 0 |
| `C_RateNorm` | cpu (1-thread float64) | 80 × 1 | 26.229 ± 2.076 | 240 | 79.0598 ± 5.7784 | 329.416 | 105.289 | 1 scalar (r_ref from tr only) |
| `Comb_BC_Redundant_RateNorm` | cpu (1-thread float64) | 80 × 1 | 27.086 ± 3.753 | 240 | 71.3181 ± 4.0862 | 297.159 | 98.404 | +8 edge states, +2 dendrite states/output, 1 scalar r_ref |

**Connectivity & Rank Verification:** On every seed in `401..405` and `501..510`, all three 16-parameter linear baselines had exact `trainable_params == 16`, `total_params == 16`, `directed_edges == 16`, `biases == 0`, full training feature matrix rank `8/8`, and strictly nonzero accumulated gradients on all 16 weights (`all_weights_nonzero_grad == True`).

---

## 5. Retained Previously Observed Reference Results (Unmodified from Phase 4 JSON)

### Historical Reference Seeds `101..110` (from `V0_8_0_PHASE4_GENERALIZATION_RESULTS.json`)
| Condition | Params | ID Acc | Mean OOD | Gap |
|---|---:|---:|---:|---:|
| `ParamMatched_Linear_8p` | 8 | 0.9900 | 0.9622 | 0.0278 |
| `Conv_GRU_230p` | 230 | 0.5000 | 0.5000 | 0.0000 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 0.9817 | 0.9361 | 0.0456 |
| `B0_Integrated_Core_A5` | 8 | 0.9183 | 0.8539 | 0.0644 |
| `C_RateNorm` | 8 | 0.9267 | 0.8667 | 0.0600 |
| `Comb_BC_Redundant_RateNorm` | 16 | 0.9283 | 0.9100 | 0.0183 |

### Phase 4 Confirmation Seeds `301..310` (from `V0_8_0_PHASE4_GENERALIZATION_RESULTS.json`)
| Condition | Params | ID Acc | Mean OOD | Gap |
|---|---:|---:|---:|---:|
| `ParamMatched_Linear_8p` | 8 | 0.9967 | 0.9600 | 0.0367 |
| `Conv_GRU_230p` | 230 | 0.5000 | 0.5000 | 0.0000 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 0.9867 | 0.9383 | 0.0483 |
| `B0_Integrated_Core_A5` | 8 | 0.9383 | 0.8539 | 0.0844 |
| `C_RateNorm` | 8 | 0.9483 | 0.8711 | 0.0772 |
| `Comb_BC_Redundant_RateNorm` | 16 | 0.9467 | 0.9322 | 0.0144 |

---

## 6. Reproducibility & Hygiene Checks

- Unit tests: `tests/test_phase4b_param_matched_baseline.py` verifies exact 16 trainable parameters, full rank 8, nonzero gradients on all 16 weights, per-feature logit sensitivity across all 8 features, determinism across repeated calls, and zero test leakage in `r_ref`.
- Untouched artifacts verified: Phase 4 protocol SHA `7a1357eb7f7a35e65dc14ec91be895878b3b6f0886ab7dd88b1cda80af11b7fa`, Phase 4 report/results JSON, Phase 5 design doc (`87e433f`), and ledger lines 1–51.

# v0.8.0 Phase 4 — Generalization Ablations & GRU Baseline Audit Report

**Date:** 2026-12-28  
**Precision mode:** Verified `cpu_float64` for all UAN / `Integrated_Core` runs (Phase 1 `PrecisionPolicy` enforced); `cpu_float32` for PyTorch linear and GRU baselines on the same CPU  
**Frozen protocol:** `docs/validation/V0_8_0_PHASE4_GENERALIZATION_PROTOCOL.md` (SHA-256 `7a1357eb7f7a35e65dc14ec91be895878b3b6f0886ab7dd88b1cda80af11b7fa`, unchanged)  
**Baseline commit preserved:** `10f8d0b056a1fca92fa5e99e2c3d16d53da2f587` (releases `v0.1.0`–`v0.7.2`, Phase 1/2/3/3B reports, and ledger lines 1–50 untouched)  
**Raw results & per-seed outputs:** `docs/validation/V0_8_0_PHASE4_GENERALIZATION_RESULTS.json`  
**Runner & tests:** `scripts/run_v080_phase4_generalization.py`, `tests/test_phase4_generalization.py`  
**Core code modified:** None (all Phase 4 candidates are opt-in configurations / script-level wrappers; default `Integrated_Core` behavior for Caps 3–5 is unchanged).

---

## 1. Executive Summary

Phase 4 evaluated four controlled, independent generalization ablations on Capability 6 (`rate_scale_1_5x`, `dropout_30pct`, `jitter_4ms`) and audited the historical `Conv_GRU_230p` baseline.

1. **Generalization Ablations (Cap 6):**
   - On development seeds `201..205`, baseline `B0_Integrated_Core_A5` (8p) suffered its largest drop on `rate_scale_1_5x` (`0.7333`, mean OOD `0.8189`, gap `0.1078`).
   - Two independent ablations improved every metric over `B0`: **`C_RateNorm`** (8p, +1 training-only scalar `r_ref`: rate `0.8300`, mean OOD `0.8756`, gap `0.0544`) and **`B_RedundantRep`** (16p, dual-delay `(1.0, 5.0) ms` + Phase 3B per-channel dendrite routing: rate `0.8233`, mean OOD `0.8733`, gap `0.0633`). `A_TimingTolerant` degraded ID and all OOD regimes (`mean OOD 0.7922`), and `D_TrainAugment` was mixed (`rate +0.043`, `ID -0.030`).
   - Combining the two individual winners (**`Comb_BC_Redundant_RateNorm`**, 16p, 16 edges, +1 scalar `r_ref`) produced a strong synergy on dev seeds (`ID 0.9667`, `rate 0.9533`, `mean OOD 0.9333`, `gap 0.0333`) and was frozen for confirmation.
   - **Fresh confirmation seeds `301..310`:** `Comb_BC_Redundant_RateNorm` achieved **`ID = 0.9467`**, **`rate_scale_1_5x = 0.9483`** (`+0.1416` vs `B0`), **`dropout_30pct = 0.9050`** (exceeding both `ParamMatched_Linear_8p` `0.8900` and audited GRU `0.8317`), **`jitter_4ms = 0.9433`**, **`mean OOD = 0.9322`** (`10/10` seeds `>= 0.80`), and **`degradation_gap = 0.0144`** (less than half of `ParamMatched_Linear_8p`'s `0.0367` and less than one-third of `Conv_GRU_230p_MeanPool_Audited`'s `0.0483`).
   - **Historical seeds `101..110`:** `B0_Integrated_Core_A5` reproduced `v0.7.2` `UAN_Full_Compartmental_A5` to 4 decimal places (`ID 0.9183`, `mean OOD 0.8539`, `gap 0.0644`). `Comb_BC_Redundant_RateNorm` achieved **`ID = 0.9283`**, **`mean OOD = 0.9100`** (`10/10 >= 0.80`), and **`gap = 0.0183`** vs `ParamMatched_Linear_8p` `0.0278`.
   - **Honest parameter-matching caveat:** Strictly 8-parameter `C_RateNorm` alone improved over `B0` on both seed sets (`gap 0.0772` confirm, `0.0600` historical) but **did not** close the gap to `ParamMatched_Linear_8p`. `Comb_BC_Redundant_RateNorm` meets both numerical halves of the frozen Cap 6 threshold on both seed sets, but uses **16 trainable parameters** (2x the 8-parameter linear baseline). Whether a 16-parameter linear comparison is required is recorded as an **open question** (Section 6); no new rule was added.

2. **GRU Baseline Audit (`Conv_GRU_230p`):**
   - Historical `Conv_GRU_230p` reproduced **exact chance (`0.5000`)** across all 10 historical seeds `101..110` and all 10 fresh confirmation seeds `301..310`.
   - Root cause is **architectural/readout misconfiguration**, not missing inputs: `Conv_GRU_230p` received the exact same `(N, 80, 4)` temporal spike tensor, but classified solely from the final hidden state `h[-1]` at step 79 after **30 consecutive all-zero post-cue timesteps** (steps 50–79). Hidden-state class separation collapsed from `0.0903` at step 45 to `0.0000` at step 79, stalling at `loss = ln(2) = 0.6931` even after 300 epochs.
   - A **separate, newly labeled baseline** `Conv_GRU_230p_MeanPool_Audited` (exact same 230 parameters and `(N, 80, 4)` input, using `out.mean(dim=1)`, Adam `lr=0.01`, 150 epochs) trained cleanly to **`ID = 0.9867` / `mean OOD = 0.9383` / `gap = 0.0483`** on confirmation seeds `301..310` (and `0.9817 / 0.9361 / 0.0456` on historical seeds `101..110`). Historical `Conv_GRU_230p` results remain untouched, and no advantage is claimed over the misconfigured legacy GRU.

3. **Phase 3B Cap 7 Status Recap:**
   - The Phase 3B routing correction (`R2_K4_OnePerDendrite_Raw`, commit `10f8d0b`) left Capability 7 **partial**: `full_reversal` passes on both fresh confirmation (`joint 0.8300` vs linear `0.5038`) and historical seeds (`0.7925` vs `0.5000`), whereas `partial_conflict` **fails** despite raising Task 2 acquisition above `0.70` (`0.7975`, 9/10) because its joint score (`0.8187` confirmation, `0.8013` historical) remains below `ParamMatched_Linear_8p` (`0.8500` confirmation, `0.8900` historical).

---

## 2. Development-Seed Ablations (Seeds `201..205`, Selection Only)

Held-out confirmation seeds `301..310` were never accessed during this stage. OOD regimes are ordered per protocol: `rate_scale_1_5x` -> `dropout_30pct` -> `jitter_4ms`.

| Condition | Params | Edges | Extra State | ID Acc | rate_scale_1_5x | dropout_30pct | jitter_4ms | Mean OOD | Gap (ID - OOD) | Seeds >= 0.80 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ParamMatched_Linear_8p` | 8 | 8 | 0 | 1.0000 | 1.0000 | 0.9300 | 0.9933 | 0.9744 | 0.0256 | 5/5 |
| `Conv_GRU_230p` (legacy) | 230 | 72 | 6 hidden | 0.7400 | 0.7333 | 0.6933 | 0.7500 | 0.7256 | 0.0144 | 2/5 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 72 | 6 hidden (mean) | 0.9800 | 0.9800 | 0.8700 | 0.9633 | 0.9378 | 0.0422 | 5/5 |
| `B0_Integrated_Core_A5` (baseline) | 8 | 8 | 0 | 0.9267 | 0.7333 | 0.8333 | 0.8900 | 0.8189 | 0.1078 | 4/5 |
| `A_TimingTolerant` (a) | 8 | 8 | 0 | 0.8833 | 0.7100 | 0.8100 | 0.8567 | 0.7922 | 0.0911 | 3/5 |
| `B_RedundantRep` (b) | 16 | 16 | +8 edge, +2 dend/out | 0.9367 | 0.8233 | 0.8700 | 0.9267 | 0.8733 | 0.0633 | 4/5 |
| `C_RateNorm` (c) | 8 | 8 | 1 scalar (`r_ref`) | 0.9300 | 0.8300 | 0.8667 | 0.9300 | 0.8756 | 0.0544 | 5/5 |
| `D_TrainAugment` (d) | 8 | 8 | 0 | 0.8967 | 0.7767 | 0.8300 | 0.8700 | 0.8256 | 0.0711 | 3/5 |
| **`Comb_BC_Redundant_RateNorm`** | **16** | **16** | **+8 edge, +2 dend/out, 1 scalar** | **0.9667** | **0.9533** | **0.9133** | **0.9333** | **0.9333** | **0.0333** | **5/5** |
| `Comb_BCD_Redundant_RateNorm_Augment` | 16 | 16 | +8 edge, +2 dend/out, 1 scalar | 0.9433 | 0.8800 | 0.8967 | 0.9433 | 0.9067 | 0.0367 | 5/5 |

**Mechanism interpretation:**
- **Why `A_TimingTolerant` failed:** Lengthening `tau_decay_ms` to `14.0 ms` blurred temporal discrimination and let background noise spikes accumulate in the dendritic conductance trace, lowering both ID (`-0.043`) and every OOD regime.
- **Why `C_RateNorm` worked:** Divisive gain normalization (`g_bar_eff = g_bar * clip(r_ref / max(r_trial, 1), 0.5, 1.5)`, calibrated solely on `tr`) directly prevents dendritic/soma saturation under `rate_scale_1_5x` (`+0.097`) while boosting under-driven trials under `dropout_30pct` (`+0.033`).
- **Why `B_RedundantRep` + `C_RateNorm` synergized:** Per-channel dendrite isolation (`K=4`) removes single-dendrite shunting collisions, dual delays `(1.0, 5.0) ms` buffer against 30% spike drops, and trial-local divisive gain normalization keeps all 4 isolated dendrites in their linear operating regime across 0.7x–1.5x total rate shifts. Adding `D_TrainAugment` on top (`Comb_BCD`) reduced `rate_scale_1_5x` (`0.9533 -> 0.8800`) and ID (`0.9667 -> 0.9433`), so `Comb_BC_Redundant_RateNorm` was selected and frozen.

---

## 3. Fresh Confirmation Results (Seeds `301..310`)

Evaluated once on frozen candidates; no hyperparameters were changed after inspecting confirmation seeds.

| Condition | Params | Edges | ID Acc (mean ± sd) | rate_scale_1_5x | dropout_30pct | jitter_4ms | Mean OOD (mean ± sd) | Gap (mean ± sd) | Seeds >= 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ParamMatched_Linear_8p` | 8 | 8 | 0.9967 ± 0.0070 | 0.9917 | 0.8900 | 0.9983 | 0.9600 ± 0.0119 | 0.0367 ± 0.0118 | 10/10 |
| `Conv_GRU_230p` (legacy) | 230 | 72 | 0.5000 ± 0.0000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0/10 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 72 | 0.9867 ± 0.0131 | 0.9950 | 0.8317 | 0.9883 | 0.9383 ± 0.0230 | 0.0483 ± 0.0157 | 10/10 |
| `B0_Integrated_Core_A5` | 8 | 8 | 0.9383 ± 0.0324 | 0.8067 | 0.8450 | 0.9100 | 0.8539 ± 0.0325 | 0.0844 ± 0.0378 | 10/10 |
| `C_RateNorm` (strictly 8p) | 8 | 8 | 0.9483 ± 0.0355 | 0.8300 | 0.8583 | 0.9250 | 0.8711 ± 0.0411 | 0.0772 ± 0.0382 | 10/10 |
| **`Comb_BC_Redundant_RateNorm`** | **16** | **16** | **0.9467 ± 0.0219** | **0.9483** | **0.9050** | **0.9433** | **0.9322 ± 0.0278** | **0.0144 ± 0.0262** | **10/10** |

---

## 4. Historical Reference Comparison (Seeds `101..110`)

Direct parity check against `docs/validation/V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json`:

| Condition | Params | Edges | ID Acc (mean ± sd) | rate_scale_1_5x | dropout_30pct | jitter_4ms | Mean OOD (mean ± sd) | Gap (mean ± sd) | Seeds >= 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0.7.2 UAN_Full_Compartmental_A5` (ref) | 8 | 8 | 0.9183 ± 0.0468 | 0.8033 | 0.8600 | 0.8983 | 0.8539 ± 0.0253 | 0.0644 ± 0.0269 | 10/10* |
| `B0_Integrated_Core_A5` (repro) | 8 | 8 | 0.9183 ± 0.0468 | 0.8033 | 0.8600 | 0.8983 | 0.8539 ± 0.0253 | 0.0644 ± 0.0269 | 9/10* |
| `ParamMatched_Linear_8p` | 8 | 8 | 0.9900 ± 0.0179 | 0.9967 | 0.8933 | 0.9967 | 0.9622 ± 0.0130 | 0.0278 ± 0.0201 | 10/10 |
| `Conv_GRU_230p` (legacy) | 230 | 72 | 0.5000 ± 0.0000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0/10 |
| `Conv_GRU_230p_MeanPool_Audited` | 230 | 72 | 0.9817 ± 0.0200 | 0.9817 | 0.8500 | 0.9767 | 0.9361 ± 0.0215 | 0.0456 ± 0.0237 | 10/10 |
| `C_RateNorm` (strictly 8p) | 8 | 8 | 0.9267 ± 0.0425 | 0.8233 | 0.8617 | 0.9150 | 0.8667 ± 0.0339 | 0.0600 ± 0.0247 | 9/10 |
| **`Comb_BC_Redundant_RateNorm`** | **16** | **16** | **0.9283 ± 0.0315** | **0.9233** | **0.8800** | **0.9267** | **0.9100 ± 0.0281** | **0.0183 ± 0.0371** | **10/10** |

*Note: On seed 101, `mean_ood_acc` is `0.7999999999999999` in float64 (exact `144/180 = 0.80`); `B0` matches `v0.7.2 UAN_Full_Compartmental_A5` identically across all means and standard deviations.*

---

## 5. GRU Baseline Audit (`Conv_GRU_230p`) & Baseline Adequacy

### 5.1 Root Cause of Legacy `Conv_GRU_230p` Chance Performance
- **Input equivalence confirmed:** `_run_gru_baseline` receives the exact `(80, 80, 4)` binary spike tensor used by the UAN (mean `11.05` spikes/trial on seed 101).
- **Exact failure mode:** All cue spikes occur in steps `2..49` (`0–25 ms`); steps `50..79` (`25–40 ms`) contain **`0.0` spikes** (30 consecutive trailing zero timesteps). Legacy `Conv_GRU_230p` classifies solely from the final hidden state `h[-1]` at step 79.
- **Diagnostic trace on seed 101 (preserved in `V0_8_0_PHASE4_GENERALIZATION_RESULTS.json`):**
  - `legacy_h_last_35ep_lr003` (exact v0.7.2 config): epoch 1 `loss=0.7657`, `d_cue(step 45)=0.0903`, `d_end(step 79)=0.0000` -> epoch 35 `loss=0.6935`, `grad_norm=0.0235`, `train_acc=0.500`, `id_test_acc=0.500`, `d_end=0.0000`.
  - `legacy_h_last_300ep_lr0005` (extended training budget): epoch 300 `loss=0.693147 = ln(2)`, `grad_norm=0.000000`, `train_acc=0.500`, `id_test_acc=0.500`, `d_end=0.0000`. Extending epochs alone cannot fix the `h[-1]` readout.
  - `audited_meanpool_150ep_lr001` (`out.mean(dim=1)`, exact same 230 params): epoch 1 `loss=0.7661` -> epoch 150 `loss=0.0089`, `train_acc=1.000`, `id_test_acc=1.000`, `d_cue=3.0177`, `d_end=3.1772`.
- **Verdict:** Legacy `Conv_GRU_230p` was **misconfigured** (final-step readout after 30 zero steps), producing chance (`0.5000`) on 20/20 confirmation+historical seeds and erratic high variance (`0.7400 ± 0.2382`) on dev seeds `201..205`. It must never be cited as a competitive baseline.

### 5.2 Separate Comparisons Against Adequate Baselines
- **vs `ParamMatched_Linear_8p` (8p, spike-count features):** Linear achieves higher absolute ID (`0.9967` confirm / `0.9900` hist) and mean OOD (`0.9600` / `0.9622`), because total spike count is inherently scale-invariant for a zero-bias linear classifier. However, `Comb_BC_Redundant_RateNorm` achieves a **smaller generalization gap** (`0.0144` vs `0.0367` confirm; `0.0183` vs `0.0278` hist) and higher `dropout_30pct` accuracy on confirmation seeds (`0.9050` vs `0.8900`).
- **vs `Conv_GRU_230p_MeanPool_Audited` (230p, raw temporal spikes):** The audited GRU achieves strong ID (`0.9867` confirm / `0.9817` hist) and `rate_scale_1_5x` (`0.9950` / `0.9817`), but is notably more vulnerable to `dropout_30pct` (`0.8317` confirm / `0.8500` hist), yielding a larger generalization gap (`0.0483` confirm / `0.0456` hist) than `Comb_BC_Redundant_RateNorm` (`0.0144` / `0.0183`) despite using 14.4x more parameters.

---

## 6. Open Questions & Remaining Limitations

1. **Open question (no new rule set):** `Comb_BC_Redundant_RateNorm` clears the frozen Cap 6 threshold (`mean_ood >= 0.80` and `gap <= ParamMatched_Linear_8p gap`) on both fresh confirmation (`301..310`) and historical (`101..110`) seeds, but uses **16 trainable parameters** vs the 8-parameter linear baseline, while the strictly 8-parameter `C_RateNorm` does not close the gap (`0.0772` vs `0.0367`). Should Phase 5 / release scoring accept the 16-parameter `Comb_BC_Redundant_RateNorm` as passing Cap 6, or require a 16-parameter linear reference?
2. **Absolute accuracy ceiling:** Even with `Comb_BC_Redundant_RateNorm`, online A5 STDP ID accuracy (`0.9467` confirm, `0.9283` hist) remains ~4–6 percentage points below offline backprop linear (`0.9967`) and audited GRU (`0.9867`) baselines.
3. **Trial-level rate normalization scope:** `C_RateNorm` uses a trial-local total spike count `r_trial` (equivalent to fast feedforward divisive inhibition across a trial window). Streaming/real-time continuous operation in Phase 5 will need a causal sliding-window estimate of `r_trial` rather than a full-trial sum.
4. **Cap 7 remains partial (Phase 3B):** As noted in Section 1, `partial_conflict` continual learning remains below the linear joint benchmark (`0.8187` vs `0.8500` on `301..310`).
5. **Scope boundary:** These results cover synthetic 4-channel temporal spike benchmarks (Cap 6) and do not establish general-purpose capability.

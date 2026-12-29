# v0.8.0 Phase 4 — Generalization & GRU Baseline Audit Protocol (Frozen)

**Status:** Frozen prior to Phase 4 candidate evaluation  
**Date:** 2026-12-28  
**Precision Mode:** Verified `cpu_float64` for all UAN / `Integrated_Core` runs (Phase 1 `PrecisionPolicy` enforced); `cpu_float32` for PyTorch linear and GRU baselines on the same CPU  
**Baseline Commit:** `10f8d0b056a1fca92fa5e99e2c3d16d53da2f587` (Phase 3B; releases v0.1.0–v0.7.2, Phase 1/2/3/3B reports, and ledger lines 1–50 preserved untouched)

---

## 1. Immutable Historical Baselines & Frozen Threshold

From `docs/validation/V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json` (historical seeds `101..110`, 80 clean train, 60 test per regime):

| Condition | Trainable Params | Directed Edges | ID Acc | rate_scale_1_5x | dropout_30pct | jitter_4ms | Mean OOD | Gap (ID - OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `UAN_Full_Compartmental_A5` (v0.7.2 best UAN) | 8 | 8 | 0.9183 | 0.8033 | 0.8600 | 0.8983 | 0.8539 | 0.0644 |
| `UAN_ThreeFactor_STDP_A5` | 8 | 8 | 0.9217 | 0.8233 | 0.8400 | 0.8900 | 0.8511 | 0.0706 |
| `ParamMatched_Linear_8p` | 8 | 8 | 0.9900 | 0.9967 | 0.8933 | 0.9967 | 0.9622 | 0.0278 |
| `Conv_MLP_130p` | 128 | 108 | 0.9867 | 0.9950 | 0.9000 | 0.9967 | 0.9639 | 0.0228 |
| `Conv_GRU_230p` (historical) | 230 | 72 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.0000 |

**Frozen Cap 6 Threshold (reused verbatim from v0.7.0 / v0.7.2; no new gates or tolerances added):**
- `mean_ood_acc >= 0.80` **AND** `degradation_gap <= ParamMatched_Linear_8p degradation_gap`.
- `degradation_gap = id_acc - mean_ood_acc`.
- Held-out OOD streams (`_gen_gen_trials` in `scripts/run_v070_caps_3_5_6_7.py`) are unchanged.
- If any decision requires a new rule or tolerance, it will be recorded as an open question in the report rather than added unilaterally.

---

## 2. Generalization Evaluation Order

Per Phase 4 instructions, OOD regimes are analyzed in order of baseline vulnerability:
1. `rate_scale_1_5x` (v0.7.2 UAN: `0.8033`, largest drop)
2. `dropout_30pct` (v0.7.2 UAN: `0.8600`)
3. `jitter_4ms` (v0.7.2 UAN: `0.8983`)

Every condition reports per-seed and mean values for: `id_acc`, `ood_rate_scale_1_5x`, `ood_dropout_30pct`, `ood_jitter_4ms`, `mean_ood_acc`, `degradation_gap`, `trainable_params`, `total_params`, `extra_state`, and `directed_edges`.

---

## 3. Seed Plan & Leakage Prevention

- **Development / Selection seeds:** `201..205` (5 seeds). Used solely to evaluate the 4 independent ablations against `B0_Integrated_Core_A5` and select whether a principled combination of individually winning ablations is warranted.
- **Fresh Confirmation seeds:** `301..310` (10 seeds). **Never touched during selection or tuning.** Evaluated once on the frozen baseline, selected candidate(s), `ParamMatched_Linear_8p`, historical `Conv_GRU_230p`, and the audited GRU baseline.
- **Historical Reference seeds:** `101..110` (10 seeds). Evaluated for exact reproducibility against v0.7.2 baselines and direct comparison of the selected candidate and audited GRU baseline.
- **Leakage prevention:**
  - All training and training-only augmentation use strictly `tr` (80 clean trials per seed).
  - Rate normalization reference `r_ref` is computed strictly as the mean total spike count per trial over `tr` only, and frozen before evaluation. Each evaluation trial is normalized using only its own spike count.
  - Validation/test streams (`te_id`, `te_rate`, `te_drop`, `te_jit`) are never read during training, augmentation, normalization calibration, or routing selection.

---

## 4. Controlled Ablation Candidates

All UAN candidates use `IntegratedLearningNetwork` (`src/unified_neuron_synapse/network/integrated_core.py`) via opt-in configurations only, preserving default `Integrated_Core` behavior for Caps 3–5. No unrelated biological neuron mechanisms are added.

1. **`B0_Integrated_Core_A5` (Baseline):**
   - Matches `UAN_Full_Compartmental_A5` (K2 v0.6.1 calibrated 2-dendrite AdEx profile, `modulo` routing, `delays_ms=(1.0,)`, `g_bar_nS=55.0`, `tau_decay_ms=6.0`, STP `u_baseline=0.35, tau_d=150 ms, tau_f=100 ms`, A5 STDP `eta_eff=0.04, tau_e=120 ms, w in [0.05, 2.0]`, `spike_count` readout with `tie_break_membrane=True`).
   - Accounting: `8` trainable params, `8` total params, `8` directed edges, `0` extra state.

2. **`A_TimingTolerant` (Ablation a — Timing-Tolerant Representation):**
   - Widens AMPA synaptic decay window `tau_decay_ms: 6.0 -> 14.0` ms with charge-matched conductance `g_bar_nS: 55.0 -> 35.0` nS so jittered spikes integrate constructively without saturating dendrites.
   - Accounting: `8` trainable params, `8` total params, `8` directed edges, `0` extra state.

3. **`B_RedundantRep` (Ablation b — Redundant Representation):**
   - Dual-delay redundant pathways per channel (`delays_ms=(1.0, 5.0)`) with Phase 3B per-channel dendrite isolation (`num_dendrites=4`, `dendrite_routing='one_per_dendrite'`, `g_bar_nS=32.0` nS) to cushion 30% spike dropout and remove single-dendrite channel collisions.
   - Accounting: `16` trainable params, `16` total params, `16` directed edges, `+8` extra synapse state tuples and `+2` dendrite voltage states per output neuron.

4. **`C_RateNorm` (Ablation c — Rate Normalization):**
   - Trial-local feedforward divisive gain normalization: `g_bar_eff = g_bar_base * clip(r_ref / max(r_trial, 1.0), 0.5, 1.5)`, where `r_ref` is the mean total spike count per trial on `tr` only (frozen during eval) and `r_trial` is the current trial's total input spike count. Counteracts dendritic/soma saturation under 1.5x rate scaling and under-drive under 30% dropout.
   - Accounting: `8` trainable params, `8` total params, `8` directed edges, `1` extra scalar state (`r_ref`).

5. **`D_TrainAugment` (Ablation d — Training-Only Augmentation):**
   - Trains `B0_Integrated_Core_A5` on 3 passes over `tr` only (240 presentations): Pass 1 clean `tr`; Pass 2 mild spike thinning (`p=0.20`) + local timing jitter (`+-2.0 ms`); Pass 3 mild local spike burst duplication (`p=0.35`, `+-1.5 ms`). Uses a deterministic seed `seed + 9000` and never reads any OOD/test stream.
   - Accounting: `8` trainable params, `8` total params, `8` directed edges, `0` extra state.

6. **Principled Combination (only if >= 2 independent ablations improve over `B0` on dev seeds `201..205`):**
   - Combine only mechanisms that individually reduce `degradation_gap` (or improve `rate_scale_1_5x` and `mean_ood_acc` without collapsing `id_acc`) on dev seeds `201..205`. Freeze the winning candidate prior to confirmation on `301..310`.

---

## 5. GRU Baseline Audit (`Conv_GRU_230p`)

1. Reproduce historical `Conv_GRU_230p` (`_run_gru_baseline`, `hidden=6`, `h[-1]` readout, Adam `lr=0.03`, `epochs=35`, 230 params) on historical seeds `101..110`.
2. Verify input equivalence (`(N, 80, 4)` temporal spike tensor), inspect epoch-by-epoch loss curves, gradient norms, and hidden-state class separation at end-of-cue (step 45) vs end-of-trial (step 79, after 30 trailing zero steps), and test extended epochs (up to 300) with `h[-1]`.
3. If misconfigured, evaluate a **separate, newly labeled baseline** `Conv_GRU_230p_MeanPool_Audited` (exact same `(N, 80, 4)` temporal input, exact same 230 parameters, `out.mean(dim=1)` temporal pooling readout, Adam `lr=0.01`, `epochs=150`, CPU float32) on both historical seeds `101..110` and fresh confirmation seeds `301..310`.
4. Never overwrite historical `Conv_GRU_230p` results; keep `ParamMatched_Linear_8p` and GRU comparisons strictly separate.

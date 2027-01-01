# Phase 6 SHD v2 — Corrected Refinement and Powered Head-to-Head Results (2027-01-01)

**Source:** [V0_8_0_PHASE6_SHD_V2_REFINEMENT_62009_62013.json](V0_8_0_PHASE6_SHD_V2_REFINEMENT_62009_62013.json), compared with [the earlier benchmark](V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.json). The design is the [preregistration and its Amendment 1](V0_8_0_PHASE6_SHD_V2_REFINEMENT_PREREG_20270101.md). The run finished at 3:55 PM ET on 2027-01-01. Protocol: 600 train / 600 test, 12 epochs, batch size 32, CPU float64. This write-up uses saved data only; no training was launched for it.

## Summary

- **Observation:** No refinement improved on the Anchor. On the same seeds 62009–62011, the Anchor averaged **59.33%**, RefA **56.33%** (−3.00 pp), RefB **53.28%** (−6.06 pp), and RefAB **54.06%** (−5.28 pp). The frozen RefAB control averaged **35.56%**. RefB's loss is significant after Holm correction (p_holm = 0.0401).
- **Observation:** Across 8 seeds, the Anchor averaged **62.00%** (SD 3.52 pp), versus Transformer 58.23% and LSTM 54.29%. The Anchor is ahead of the Transformer by +3.77 pp, which is not significant (p_holm = 0.1734). It is ahead of the LSTM by +7.71 pp, which is significant (p_holm = 0.0098).
- **Decision:** Keep the Anchor, `Step4_AdEx_RecPV_NMDA_DivNorm_Eprop`, as the best model. The default engine is unchanged. No Hugging Face sync was performed.
- **Observation:** All 8 Anchor configurations in the head-to-head are identical field by field to the 62001 benchmark best arm; the merger excluded no seeds. Across all 17 fresh-run arms there were 0 out-of-bounds events and 0 non-finite events, and spikes-zeroed accuracy was exactly 5.00%.
- Seeds 62004–62008 remain consumed by the [invalid-anchor side run](V0_8_0_PHASE6_SHD_V2_ANCHOR_MISCONFIG_SIDE_FINDING_20270101.md) and are excluded from every result below.

## 1. The Anchor on its own

**Observation:** The earlier **65.39%** was a 3-seed estimate on 62001–62003 (SD 1.42 pp). The **8-seed Anchor mean is 62.00%** (SD 3.52 pp, 95% CI 59.06–64.94%).

| Seeds | Anchor | Anchor SD | Transformer | LSTM | Anchor spikes |
|---|---|---|---|---|---|
| 62001–62003 | 65.39% | 1.42 pp | 61.11% | 52.72% | 68.58 |
| 62009–62011 (refinement seeds) | 59.33% | 3.28 pp | 58.56% | 55.06% | 70.40 |
| 62009–62013 (all fresh) | 59.97% | 2.63 pp | 56.50% | 55.23% | 68.91 |
| All 8 | 62.00% | 3.52 pp | 58.23% | 54.29% | 68.79 |

**Interpretation:** The Anchor configuration did not change between the two runs, and the merger verified this for every seed. Each seed changes both the network initialization and the sampled recordings. The difference between 65.39% and 62.00% is therefore explained as seed variation: the first three seeds happened to be unusually consistent and high, and the 3-seed value overstated the typical accuracy of this model.

**Observation about that comparison:** All five fresh Anchor seeds scored below all three original ones. An exploratory Welch test, not preregistered, gives p = 0.009 for 62001–62003 versus the five fresh seeds, and p = 0.069 versus 62009–62011 only. The Transformer also fell between groups (61.11% to 56.50%), while the LSTM rose (52.72% to 55.23%). The saved records show no configuration or numerical cause for the drop.

**Interpretation:** The 8-seed mean should replace 65.39% as the reference estimate. Refinement effects must be measured only against the Anchor on the same seeds. For example, RefA's 56.33% is 9.06 pp below the old 65.39%, but only 3.00 pp below its same-seed Anchor.

## 2. Head-to-head against baselines

### Per-seed test accuracy

| Seed | Anchor | Transformer | Anchor − Transformer (pp) | LSTM | Anchor − LSTM (pp) | Linear timing | Linear count |
|---|---|---|---|---|---|---|---|
| 62001 | 67.00% | 61.83% | +5.17 | 51.33% | +15.67 | 35.33% | 10.83% |
| 62002 | 64.33% | 62.50% | +1.83 | 57.17% | +7.17 | 38.00% | 12.50% |
| 62003 | 64.83% | 59.00% | +5.83 | 49.67% | +15.17 | 31.33% | 10.33% |
| 62009 | 60.33% | 54.50% | +5.83 | 57.67% | +2.67 | 35.33% | 10.17% |
| 62010 | 62.00% | 55.50% | +6.50 | 53.33% | +8.67 | 35.33% | 9.00% |
| 62011 | 55.67% | 65.67% | -10.00 | 54.17% | +1.50 | 31.83% | 11.83% |
| 62012 | 59.67% | 44.83% | +14.83 | 56.33% | +3.33 | 35.50% | 11.50% |
| 62013 | 62.17% | 62.00% | +0.17 | 54.67% | +7.50 | 32.67% | 9.33% |

### Combined n = 8

Seeds: 62001, 62002, 62003, 62009, 62010, 62011, 62012, 62013.

| Model | Mean ± SD | 95% CI |
|---|---|---|
| Anchor | 62.00% ± 3.52 pp | 59.06% – 64.94% |
| Transformer | 58.23% ± 6.57 pp | 52.74% – 63.72% |
| LSTM | 54.29% ± 2.80 pp | 51.95% – 56.64% |
| Linear timing | 34.42% ± 2.26 pp | 32.53% – 36.31% |
| Linear count | 10.69% ± 1.22 pp | 9.67% – 11.70% |

| Contrast | n | Per-seed diffs (fractions) | Mean diff | SD | 95% CI | JSON t_stat | p_raw | p_holm | Computed t |
|---|---|---|---|---|---|---|---|---|---|
| Anchor_vs_Transformer | 8 | [0.051667, 0.018333, 0.058333, 0.058333, 0.065, -0.1, 0.148333, 0.001667] | +0.037708 | 0.070373 | [-0.021124, +0.096541] | 0.037708 | 0.17340497819837314 | 0.17340497819837314 | 1.516 |
| Anchor_vs_LSTM | 8 | [0.156667, 0.071667, 0.151667, 0.026667, 0.086667, 0.015, 0.033333, 0.075] | +0.077083 | 0.053894 | [+0.032027, +0.122139] | 0.077083 | 0.004899043666799936 | 0.009798087333599872 | 4.045 |
| Anchor_vs_LinearTiming | 8 | [0.316667, 0.263333, 0.335, 0.25, 0.266667, 0.238333, 0.241667, 0.295] | +0.275833 | 0.035890 | [+0.245829, +0.305838] | 0.275833 | 1.0999665000700682e-07 | 3.299899500210205e-07 | 21.738 |
| Anchor_vs_LinearCount | 8 | [0.561667, 0.518333, 0.545, 0.501667, 0.53, 0.438333, 0.481667, 0.528333] | +0.513125 | 0.038969 | [+0.480546, +0.545704] | 0.513125 | 2.6160687077844483e-09 | 1.0464274831137793e-08 | 37.243 |

### Fresh seeds only, n = 5

Seeds: 62009, 62010, 62011, 62012, 62013.

| Model | Mean ± SD | 95% CI |
|---|---|---|
| Anchor | 59.97% ± 2.63 pp | 56.70% – 63.23% |
| Transformer | 56.50% ± 7.99 pp | 46.58% – 66.42% |
| LSTM | 55.23% ± 1.75 pp | 53.06% – 57.40% |
| Linear timing | 34.13% ± 1.75 pp | 31.97% – 36.30% |
| Linear count | 10.37% ± 1.27 pp | 8.79% – 11.94% |

| Contrast | n | Per-seed diffs (fractions) | Mean diff | SD | 95% CI | JSON t_stat | p_raw | p_holm | Computed t |
|---|---|---|---|---|---|---|---|---|---|
| Anchor_vs_Transformer_fresh | 5 | [0.058333, 0.065, -0.1, 0.148333, 0.001667] | +0.034667 | 0.091685 | [-0.079173, +0.148507] | 0.034667 | 0.44545626603176725 | 0.44545626603176725 | 0.845 |
| Anchor_vs_LSTM_fresh | 5 | [0.026667, 0.086667, 0.015, 0.033333, 0.075] | +0.047333 | 0.031548 | [+0.008162, +0.086505] | 0.047333 | 0.028439042628917797 | 0.056878085257835595 | 3.355 |
| Anchor_vs_LinearTiming_fresh | 5 | [0.25, 0.266667, 0.238333, 0.241667, 0.295] | +0.258333 | 0.023244 | [+0.229473, +0.287194] | 0.258333 | 1.5561456297142996e-05 | 4.668436889142899e-05 | 24.852 |
| Anchor_vs_LinearCount_fresh | 5 | [0.501667, 0.53, 0.438333, 0.481667, 0.528333] | +0.496000 | 0.037962 | [+0.448865, +0.543135] | 0.496000 | 8.17137331863499e-06 | 3.268549327453996e-05 | 29.216 |

**Reading the contrasts:** Differences, p-values and Holm values are taken directly from the JSON. The JSON field `t_stat` stores the mean difference rather than Student's t. The "Computed t" column is calculated here as mean / (SD / √n). Recomputing the paired tests from the per-seed differences reproduces every raw p-value in the JSON, so the probabilities and conclusions are unaffected. The JSON has not been changed.

**Observation:** In the combined n = 8 test, the Anchor beat the Transformer on 7 of 8 seeds but lost by 10.00 pp on 62011; this is not significant after Holm correction. It beat the LSTM on 8 of 8 seeds, which is significant, as are both linear-baseline contrasts. On the fresh 5 seeds alone, only the two linear contrasts are Holm-significant; Anchor versus LSTM is +4.73 pp with p_holm = 0.0569.

**Observed paired variance:** The power analysis in the preregistration assumed the paired SD of 2.14 pp seen on 62001–62003 for Anchor minus Transformer. Across 8 seeds that SD is 7.04 pp, which explains why the planned 8 seeds did not settle this comparison.

**Baseline context required by the preregistration:** The earlier larger-budget old-architecture dev baselines (1000 train / 400 test, 25 epochs, seeds 61001–61005, ledger entry 73) were Transformer 64.80% and LSTM 64.00%. Those used a different budget and data split. The 8-seed Anchor mean of 62.00% is below both of those earlier values.

## 3. Refinement results on seeds 62009–62011

All values in this section compare each arm with the Anchor on the same seed. The saved configurations show that each refinement arm differs from its Anchor only in its own preregistered fields.

- **RefA:** stronger auditory short-term depression; `stp_u_baseline` 0.25 → 0.50, `stp_tau_d_ms` 200 → 450, `stp_tau_f_ms` 50 → 20.
- **RefB:** soft weight bounds and homeostatic scaling enabled together.
- **RefAB:** RefA and RefB together.
- **RefAB frozen:** RefAB with synaptic learning off.

### Per-seed diagnostics

| Seed | Arm | Test acc. | Δ vs Anchor (pp) | Unseen acc. | Cross-language error fraction | Mean spikes | Silent trials | w_in mean abs dw | w_in max abs dw | w_ee mean abs dw | Wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 62009 | Anchor | 60.33% | +0.00 | 62.01% | 0.6008 | 63.24 | 0.0000 | 0.9112 | 3.6501 | 0.6419 | 2874.0 |
| 62009 | RefA | 57.83% | -2.50 | 58.73% | 0.7312 | 60.51 | 0.0000 | 1.0141 | 3.8418 | 0.7441 | 2937.4 |
| 62009 | RefB | 55.50% | -4.83 | 56.26% | 0.7079 | 57.77 | 0.0033 | 1.1234 | 3.6501 | 0.5382 | 2839.9 |
| 62009 | RefAB | 53.50% | -6.83 | 54.62% | 0.6667 | 59.53 | 0.0017 | 1.0405 | 3.6099 | 0.5359 | 2674.4 |
| 62009 | RefAB frozen | 38.00% | -22.33 | 37.37% | 0.6398 | 20.04 | 0.0567 | 0.0000 | 0.0000 | 0.0000 | 2428.0 |
| 62010 | Anchor | 62.00% | +0.00 | 62.80% | 0.6096 | 82.75 | 0.0000 | 0.8849 | 3.8287 | 0.6437 | 2872.5 |
| 62010 | RefA | 55.00% | -7.00 | 55.40% | 0.5556 | 72.78 | 0.0000 | 0.9913 | 3.6614 | 0.7681 | 2933.9 |
| 62010 | RefB | 55.33% | -6.67 | 56.40% | 0.5634 | 65.64 | 0.0000 | 1.1691 | 3.8531 | 0.6184 | 2833.4 |
| 62010 | RefAB | 55.67% | -6.33 | 57.20% | 0.5789 | 66.77 | 0.0000 | 1.0804 | 3.5567 | 0.6145 | 2670.4 |
| 62010 | RefAB frozen | 33.50% | -28.50 | 33.60% | 0.6316 | 19.00 | 0.0500 | 0.0000 | 0.0000 | 0.0000 | 2427.6 |
| 62011 | Anchor | 55.67% | +0.00 | 57.46% | 0.6165 | 65.22 | 0.0000 | 0.9861 | 3.6394 | 0.6037 | 2875.7 |
| 62011 | RefA | 56.17% | +0.50 | 58.28% | 0.6312 | 65.06 | 0.0000 | 1.0349 | 3.6394 | 0.6570 | 2931.9 |
| 62011 | RefB | 49.00% | -6.67 | 50.31% | 0.6569 | 60.19 | 0.0000 | 1.1708 | 3.5906 | 0.5568 | 2838.4 |
| 62011 | RefAB | 53.00% | -2.67 | 54.60% | 0.6454 | 62.94 | 0.0000 | 1.0726 | 3.4430 | 0.5490 | 2675.2 |
| 62011 | RefAB frozen | 35.17% | -20.50 | 36.81% | 0.6298 | 17.97 | 0.0317 | 0.0000 | 0.0000 | 0.0000 | 2430.7 |

### Means and changes from the same-seed Anchor

| Arm | Test acc. (Δ) | Unseen acc. | Cross-language error fraction (Δ) | Mean spikes (Δ) | w_in mean abs dw (Δ) | w_in max abs dw (Δ) | w_ee mean abs dw (Δ) |
|---|---|---|---|---|---|---|---|
| Anchor | 59.33% (+0.00 pp) | 60.76% | 0.6090 (+0.0000) | 70.40 (+0.0%) | 0.9274 (+0.0000) | 3.7061 (+0.0000) | 0.6297 (+0.0000) |
| RefA | 56.33% (-3.00 pp) | 57.47% | 0.6393 (+0.0303) | 66.11 (-6.1%) | 1.0134 (+0.0860) | 3.7142 (+0.0081) | 0.7231 (+0.0934) |
| RefB | 53.28% (-6.06 pp) | 54.32% | 0.6427 (+0.0337) | 61.20 (-13.1%) | 1.1544 (+0.2270) | 3.6979 (-0.0082) | 0.5712 (-0.0586) |
| RefAB | 54.06% (-5.28 pp) | 55.47% | 0.6303 (+0.0213) | 63.08 (-10.4%) | 1.0645 (+0.1371) | 3.5366 (-0.1695) | 0.5665 (-0.0633) |
| RefAB frozen | 35.56% (-23.78 pp) | 35.93% | 0.6337 (+0.0247) | 19.00 (-73.0%) | 0.0000 (-0.9274) | 0.0000 (-3.7061) | 0.0000 (-0.6297) |

### Holm contrasts

| Contrast | n | Per-seed diffs (fractions) | Mean diff | SD | 95% CI | JSON t_stat | p_raw | p_holm | Computed t |
|---|---|---|---|---|---|---|---|---|---|
| RefA_AuditorySTD_vs_Anchor | 3 | [-0.025, -0.07, 0.005] | -0.030000 | 0.037749 | [-0.123775, +0.063775] | -0.030000 | 0.3025141675370842 | 0.3025141675370842 | -1.376 |
| RefB_SoftBoundsHomeo_vs_Anchor | 3 | [-0.048333, -0.066667, -0.066667] | -0.060556 | 0.010585 | [-0.086850, -0.034261] | -0.060556 | 0.010031341706617177 | 0.04012536682646871 | -9.909 |
| RefAB_Combined_vs_Anchor | 3 | [-0.068333, -0.063333, -0.026667] | -0.052778 | 0.022751 | [-0.109294, +0.003739] | -0.052778 | 0.056720507837042924 | 0.11344101567408585 | -4.018 |
| RefAB_Combined_Eprop_vs_Frozen | 3 | [0.155, 0.221667, 0.178333] | +0.185000 | 0.033830 | [+0.100962, +0.269038] | 0.185000 | 0.010963317853541215 | 0.04012536682646871 | 9.472 |

**Observation:** RefB lost on all 3 seeds and its loss is Holm-significant. RefAB lost on all 3 seeds, and RefA lost on 2 of 3 and gained 0.50 pp on 62011; neither of those two is significant after correction. RefAB still beat its frozen control by +18.50 pp (p_holm = 0.0401), so synaptic learning remained necessary, but the combined refinement learned less usefully than the Anchor. Unseen-speaker accuracy was lower than the Anchor's mean for every refinement.

## 4. Why the refinements hurt

Code references in this section are to `src/unified_neuron_synapse/experimental/phase6_shd_v2.py` at commit `c3b6627`, the code used for this run.

### 4.1 Pattern shared by all three refinements

- **Observation:** In all 9 refinement-by-seed comparisons, output spikes decreased and the mean absolute input-weight change increased relative to the same-seed Anchor. Accuracy decreased in 8 of the 9.
- **Observation:** Across those 9 comparisons, the change in accuracy correlates with the change in spikes (r = +0.66) and with the change in mean absolute input-weight change (r = −0.66). Across the 8 unchanged Anchor runs, mean absolute input-weight change also correlates negatively with accuracy (r = −0.56), while spikes correlate only weakly (r = +0.18). The nine comparisons share seeds and arms, so these correlations are descriptive.
- **Observation:** The earlier benchmark showed the same direction between its related arms. Adding NMDA and divisive normalization to the recurrent PV arm raised spikes from 43.76 to 68.58 and accuracy from 57.67% to 65.39%, and lowered mean absolute input-weight change from 1.005 to 0.896. That earlier comparison bundled two changes.
- **Interpretation:** The refinements did not fail because learning stopped. Their input weights moved farther from initialization, while the network produced fewer spikes for the spike-only readout. Larger weight changes were not accompanied by better classification.
- **Hypothesis:** A less informative input, or an extra force on the weights, changed the learned representation in directions that reduced spiking and discrimination, while the Adam-style update continued to produce large weight movements.

### 4.2 Error breakdown by language

**Observation:** The cross-language value is the fraction of errors, not of all trials. Multiplying by the error rate gives the number of cross-language errors out of 600 test trials per seed.

| Arm | All errors (62009/62010/62011) | Cross-language errors | Within-language errors | Mean cross-language | Mean within-language |
|---|---|---|---|---|---|
| Anchor | 238/228/266 | 143/139/164 | 95/89/102 | 148.7 | 95.3 |
| RefA | 253/270/263 | 185/150/166 | 68/120/97 | 167.0 | 95.0 |
| RefB | 267/268/306 | 189/151/201 | 78/117/105 | 180.3 | 100.0 |
| RefAB | 279/266/282 | 186/154/182 | 93/112/100 | 174.0 | 101.7 |
| RefAB frozen | 372/399/389 | 238/252/245 | 134/147/144 | 245.0 | 141.7 |

### 4.3 RefA — stronger auditory short-term depression

- **Observation:** Accuracy −3.00 pp. The cross-language error fraction rose from 0.6090 to 0.6393 on average. Cross-language errors rose from 148.7 to 167.0 per 600 trials, while within-language errors stayed essentially flat (95.3 versus 95.0). The cross-language fraction fell on 62010 only.
- **Observation:** Spikes fell from 70.40 to 66.11. Mean absolute input-weight change rose from 0.9274 to 1.0134, and recurrent weight change rose from 0.6297 to 0.7231 on all 3 seeds.
- **Observation:** The Anchor already had short-term plasticity enabled. Evaluating the implemented release equation for an illustrative train of 20 unit spikes (not a training run) gives:
  - Anchor (U = 0.25, recovery 200 ms): first release 0.438; at 20 ms intervals the 20th release is 0.090; summed release over 20 spikes is 2.573.
  - RefA (U = 0.50, recovery 450 ms): first release 0.750; at 20 ms intervals the 20th release is 0.043; summed release is 1.793, which is 30% lower.
- **Interpretation:** RefA traded sustained transmission for a stronger onset, on top of depression that was already present. The intended reduction in cross-language confusion did not occur; nearly all of RefA's additional errors were cross-language.
- **Hypothesis:** The sustained portion of a spoken digit carries language-relevant information, and suppressing it made the two language groups harder to separate. Input and recurrent weights then changed more in response. Saved outputs contain no per-window spike counts, so this cannot be confirmed here.
- **Preregistered follow-up note:** RefA's cross-language error fraction is 0.639, above the 0.55 level mentioned in the preregistration as a condition for considering SST dendritic targeting. That mention is not evidence that STD helped. Any SST arm should still pass a separate screening run.

### 4.4 RefB — soft weight bounds plus homeostatic scaling

- **Observation:** Accuracy −6.06 pp, lower on 3 of 3 seeds. Spikes fell most among the learning refinements, from 70.40 to 61.20 (−13.1%). Mean absolute input-weight change rose most, from 0.9274 to 1.1544 (+24.5%), while recurrent weight change fell from 0.6297 to 0.5712 on 3 of 3 seeds. The maximum input-weight change barely moved, from 3.7061 to 3.6979.
- **Interpretation:** Judged by the maximum weight change, RefB did not clearly achieve its preregistered aim of reducing proximity to the upper bound. It also increased the average amount of input-weight change.
- **Observation (code):** Soft bounds multiply upward steps by `(4 − w) / 4` and downward steps by `w / 4`. Input weights start around 1.0 (SD 0.25). At w = 1, an upward step keeps 75% of its size and a downward step keeps 25%. The two become equal at w = 2.
- **Hypothesis:** Because the initial weights are well below the midpoint, the soft bound favors upward movement and lets input weights drift upward. The saved data do not include signed weight changes, so the direction of the average change is unknown.
- **Observation (code):** Homeostatic scaling is applied after every training batch (19 batches per epoch, 228 batches in 12 epochs), toward 1.0 spike per neuron per trial, with factors limited to 0.95–1.05. At evaluation, the Anchor averaged 70.40 / 64 = 1.10 spikes per excitatory neuron, and RefB averaged 61.20 / 64 = 0.956. These are population averages and hide differences between neurons.
- **Interpretation:** The Anchor was already close to the homeostatic target on average. Applying scaling every batch is much faster than biological synaptic scaling, which acts over hours to days (Turrigiano 2008, *Cell* 135:422–435).
- **Hypothesis:** Per-batch homeostatic scaling repeatedly modified input weights during task learning, adding weight movement unrelated to the class signal and reducing spikes. Homeostasis acts only on `w_in`, so recurrent weights received a different input, which may explain why recurrent weights changed less.
- **Limitation:** RefB enabled two mechanisms together. The saved data cannot separate the effect of soft bounds from the effect of homeostatic scaling.

### 4.5 RefAB — combined

- **Observation:** Accuracy −5.28 pp, lower on 3 of 3 seeds. Spikes 63.08; mean absolute input-weight change 1.0645; recurrent weight change 0.5665; cross-language error fraction 0.6303. It had the lowest maximum input-weight change of the learning arms, 3.5366.
- **Observation:** The sum of the separate effects would be −9.06 pp. The observed combined effect is −5.28 pp, an interaction of +3.78 pp (+0.50, +7.33 and +3.50 pp on the three seeds).
- **Interpretation:** The two refinements overlap in harm rather than adding fully. RefAB resembles RefB in its reduced recurrent weight change, but it is slightly better than RefB.
- **Hypothesis:** Both mechanisms remove part of the same useful activity, so applying the second adds less additional damage.
- **Observation:** The frozen RefAB control scored 35.56% with 19.00 spikes, still far below the learning RefAB arm.

### 4.6 Test of the hypothesis: saturated input weights carry the learned signal

- **Observation:** The training function returns only `w_in_mean_abs_dw`, `w_in_max_abs_dw`, `w_in_frac_zero_dw` and `w_ee_mean_abs_dw` about weights. No final weight tensors, predictions or confusion matrices were saved for this run. Therefore the fraction of `w_in` at `w_max = 4.0`, and any breakdown of saturation by class or neuron selectivity, **cannot be computed from saved outputs**.
- **Observation:** All learning arms report `w_in_frac_zero_dw = 0.0`, meaning every input synapse changed from its initial value. That does not measure saturation.
- **Observation:** Initial weights are drawn from a normal distribution with mean 1.0 and SD 0.25, clipped to [0, 4]. The maximum absolute changes, about 3.44–3.93, are almost certainly increases, because an initial weight near 1 can decrease by only about 1 before reaching 0. Since initial weights are non-negative, if the largest change was an increase, the largest final weight is at least the recorded maximum change. Thus at least one weight in every Anchor run ended near the upper bound, at or above 3.64 under that assumption. This bounds only one weight per run.
- **Observation:** In two pairs the maximum change is exactly equal between a refinement and its Anchor: RefB and Anchor on 62009 (3.6501), and RefA and Anchor on 62011 (3.6394). Runs with the same initial weights ending with the same maximum change are consistent with both reaching the same ceiling from the same initial synapse, but the saved data do not prove it.
- **Observation:** The maximum change does not track accuracy well. Across the 8 Anchor runs, r = −0.04. Within this round, RefA had a slightly larger maximum change than the Anchor (3.7142 vs 3.7061) and still lost 3.00 pp. Across the 9 refinement comparisons, r = +0.32 between changes in maximum weight change and changes in accuracy.
- **Interpretation:** The saturation hypothesis is **untested**. The available evidence does not clearly support it: RefB barely changed the maximum weight change yet had the largest accuracy loss, and RefA lost accuracy without reducing the maximum. It is also not ruled out, because the maximum says nothing about how many weights are saturated or whether those weights are selective.
- **Hypothesis:** A testable version is that Anchor weights at or near 4.0 are concentrated on language- or digit-selective synapses. To test it, a future short run should save the final input weights and per-neuron class responses, then (1) report the fraction of weights at 4.0 and at 0, (2) compare class selectivity of neurons with many such weights against neurons with few, and (3) reset only the saturated weights, and separately an equal number of random unsaturated weights, to measure the accuracy drop.

## 5. Proposed next candidates (not run)

These proposals follow only from the diagnosis above. Prior history reviewed: old-architecture R1–R4 (ledger 69, 70, 72), the audit (71), old baselines (73), the v2 rebuild (74), the invalid-anchor side finding, this round, and the credit-assignment wiring findings. No candidate repeats stronger short-term depression or adds another weight-limiting or homeostatic mechanism.

**Common pre-launch procedure:** Before any long run, compare the Anchor field by field with the saved 62001 best-arm config, and run wiring tests showing that the changed mechanism is active and that the candidate differs from the Anchor only in the named variable. Wait until the credit-assignment job releases the CPU. Use one fresh smoke seed, checked against the seed inventory, with the same seed for Anchor and candidate: 200 train / 200 test for 3 epochs on CPU. Save final weights, per-epoch weight and spike summaries, per-window spikes, and predictions, and use those saved weights for the saturation test in section 4.6. A candidate proceeds only if its target diagnostic moves in the predicted direction and its accuracy is not below the same-seed Anchor. Long runs use fresh seeds and report the Anchor's own score separately.

### Candidate 1 — Longer NMDA integration (tau 60 ms → 100 ms)

- **Measured target:** RefA, RefB and RefAB reduced output spikes in 9 of 9 comparisons alongside accuracy losses. Diagnostic: mean output spikes should increase, especially in later readout windows.
- **Change:** Change only `tau_nmda_decay_ms` from 60 to 100. Keep divisive normalization and the Anchor's existing short-term plasticity unchanged.
- **Predicted effect:** The earlier v2 change that raised both spikes and accuracy was adding NMDA plus divisive normalization: spikes 43.76 → 68.58, accuracy +7.72 pp. A secondary increase in NMDA duration is predicted to raise spikes by about 5–10% and accuracy by about +0.5 to +2 pp on the same seeds. Caution: the misconfigured Anchor used slightly stronger NMDA (10 nS, 65 ms) together with four other changes and scored lower; its AIS settings differed, so that run does not isolate NMDA.
- **Biological justification:** Slow NMDA currents integrate inputs over tens to hundreds of milliseconds and support sustained cortical activity (Wang 1999, *Journal of Neuroscience* 19:9587–9603).
- **Screening:** Run Anchor and candidate under the common procedure. Check that NMDA conductance decays more slowly in a wiring test. Pass only if total and later-window spikes increase, silent trials stay near zero, and accuracy is at least the Anchor's.

### Candidate 2 — Lower synaptic learning rate (eta_syn 0.03 → 0.02)

- **Measured target:** Every refinement increased mean absolute input-weight change (Anchor 0.9274; RefA 1.0134; RefB 1.1544; RefAB 1.0645), and larger changes accompanied lower accuracy (r = −0.66 across the 9 refinement comparisons; r = −0.56 across 8 Anchor runs). Diagnostic: `w_in` mean absolute dw should decrease while output spikes stay at or above the Anchor.
- **Change:** Change only `eta_syn` from 0.03 to 0.02. This changes the size of learning steps and does not add weight bounds or homeostatic scaling.
- **Predicted effect:** A one-third reduction in the Adam step is predicted to reduce mean absolute input-weight change by roughly 10–25%, to about 0.70–0.84, and to change same-seed accuracy by about 0 to +2 pp. Too little learning is harmful: the frozen RefAB control scored 35.56%, and the old audited network barely changed its weights and matched a frozen copy.
- **Biological justification:** Synaptic memory benefits from graded learning that avoids repeatedly overwriting stored patterns with large changes (Fusi, Drew and Abbott 2005, *Neuron* 45:599–611).
- **Screening:** Run Anchor and candidate under the common procedure. Because a lower learning rate may look worse after only 3 epochs, record the per-epoch trajectory; if the candidate is below the Anchor, do not launch a long run on that result alone. Pass only if mean absolute input-weight change and the saved upper-bound fraction decrease, spikes are no lower than the Anchor's, and accuracy is at least the Anchor's.

### Candidate 3 — Readout with additional temporal resolution (5 → 10 readout windows)

- **Measured target:** Cross-language errors are the largest error group for the Anchor, 148.7 of 600 trials (24.78%) on 62009–62011, and increased to 167.0 with RefA. Diagnostic: the number of cross-language errors per test set should decrease.
- **Change:** Change only `readout_windows` from 5 to 10, leaving synaptic dynamics and weight-update rules unchanged. This adds readout parameters, so any later baseline comparison must report the new parameter count or rematch baselines.
- **Predicted effect:** This candidate does not reduce transmission or rescale input weights, the two features common to the losing refinements. The earlier failure trace found a readout-underuse gap of 17–19 pp on the old architecture, which suggests room in the readout but was measured on a different model. Predicted: Anchor-like spike counts within about 5%, cross-language errors down by about 5–15 trials per 600, and same-seed accuracy +0.5 to +2 pp. Drop it if screening accuracy falls below the Anchor.
- **Biological justification:** Speech recognition in auditory cortex uses temporal structure at several timescales, including phonemic and syllabic windows (Giraud and Poeppel 2012, *Nature Neuroscience* 15:511–517, "Cortical oscillations and speech processing: emerging computational principles and operations").
- **Screening:** Run Anchor and candidate under the common procedure. Verify that all 10 windows receive spikes and contribute to the learning gradients. Pass only if cross-language errors decrease and accuracy is at least the Anchor's.

# Phase 5C.9 criteria addendum, version 1

Additive diagnostic addendum to the Phase 5C.9 report. It uses only the existing per-seed results. Gates 1–6, ledger rules, earlier results, and earlier records are unchanged. No neuron, synapse, or readout mechanism was changed and no new simulation was run. Confirmation seeds 901–910 remain untouched.

These are diagnostic interpretations, not proof of a biological mechanism. The three explanations can overlap. Behavioral retention, internal representation preservation, and retrieval remain separate, as do diagnostic decoders and online behavior. The 5C.7 minimal_na+NMDA configuration remains a hybrid engineering configuration, not a validated human synapse.

## What the literature establishes

The reviewed neuroscience studies do not define one universal accuracy cutoff for decoder recovery or readout underuse. They measure stability and decoding as continuous quantities and compare them with chance or shuffled controls and with within-session or baseline performance. This addendum therefore reports three complementary options and applies a graded description; no new fixed biological cutoff is asserted.

| Option | Meaning | Evidence | Use here |
|---|---|---|---|
| Above chance | The decoder retains information relative to chance or shuffled labels. | (Driscoll et al. 2017; Ziv et al. 2013; Rule et al. 2020; Schoonover et al. 2021; Combrisson & Jerbi 2015) | Necessary, not sufficient, for recovery. |
| Baseline comparison | Compare the decoder with performance before the change or within the reference session. | (Driscoll et al. 2017; Ziv et al. 2013; Marks & Goard 2021; Deitch et al. 2021; Schoonover et al. 2021) | Applied graded criterion, using paired tests across seeds. |
| Strict noninferiority | Establish that any loss versus the reference is smaller than a stated margin. | (Lakens 2017); neuroscience studies reviewed here do not supply a common margin. | Reported as sensitivity only. |

## Data and statistical unit

Task A has **40 identical held-out test examples per seed**, balanced 20/20, after fitting diagnostic decoders on 60 training examples. A cohort has 10 seeds and 400 examples; pooling has 20 seeds and 800 examples. The nominal chance accuracy is 0.5. The binomial standard error at chance is 0.0791 for one seed (one example = 0.025 accuracy), 0.025 for 400 examples, and 0.0177 for 800 examples if those examples were treated as independent. At least 26/40 correct answers are needed for a single seed to exceed chance by an exact one-sided binomial test at 0.05.

The independent analysis unit is the seed, the analogue of an animal, because the 40 examples within a seed are nested observations (Aarts et al. 2014). Every decoder comparison is paired by seed. The observed between-seed variability includes the variability associated with sampling test examples. Cohort-level above-chance tests compare the seed accuracies with 0.5 using a two-sided one-sample t test. The conventional significance level 0.05 is a probability threshold; it is unrelated to the earlier descriptive accuracy margin of 0.05.

## Primary and secondary verdicts: multiple comparisons

**The primary reported verdict is the Holm-corrected verdict.** Primary reported verdicts are Holm-corrected at family-wise alpha 0.05. Each explanation is an intersection-union test: its p-value is the largest p-value among its required directional components, with a component in the wrong direction contributing 1. The cohort family contains all 36 explanation verdicts (12 condition-cohorts x 3 explanations). Pooled verdicts form a separate family of up to 18 (6 conditions x 3 explanations). Uncorrected verdicts use the same criteria at nominal p < 0.05 and are reported alongside as exploratory diagnostics. Decoder recovery has separate Holm families: 3 decoders x 2 tests (above chance and change from pre-B) x 12 condition-cohorts = 72, and 36 for pooled conditions.

Deitch et al. used Holm–Bonferroni correction for comparisons across visual areas and repeated stimuli; Kafashan et al. also used a Bonferroni correction for multiple comparisons (Deitch et al. 2021; Kafashan et al. 2021). This addendum evaluates 36 explanations across six conditions and two cohorts, and its criteria were formulated after the original 5C.9 results were recorded. Holm correction controls the probability of any false positive within a family, is valid under arbitrary dependence among tests, and is no less powerful than the single-step Bonferroni procedure. Arbitrary dependence matters here because the same seeds are reused across conditions and the same decoders enter several contrasts.

Each explanation requires all of its component tests to succeed. Using the maximum component p-value is a valid intersection-union test and avoids correcting repeatedly within one conjunction. Correcting the 36 reported explanation verdicts as one family matches the set of cohort-level claims. Pooled results are secondary analyses of the same seeds and are corrected within their own family; error control is stated within each family, not jointly across cohort and pooled families.

Uncorrected verdicts are fully reported as exploratory diagnostics, consistent with the nominal 95% intervals in the original 5C.9 report. They retain more sensitivity but allow more false positives. The JSON also reports uncorrected Wilcoxon signed-rank tests. Per-seed flags and inner-stage analyses remain descriptive.

## 1. Decoder recovery

**Direct evidence.** Ziv et al. compared time-lapse and same-day hippocampal decoders with shuffled activity; time-lapse decoding remained informative even as place-coding subsets changed. Driscoll et al. used shuffled labels to establish significant decoding and followed changes across days. Schoonover et al. described fixed-classifier decline as a trajectory toward chance. Marks & Goard normalized between-session change by within-session stability (Ziv et al. 2013; Driscoll et al. 2017; Schoonover et al. 2021; Marks & Goard 2021; Deitch et al. 2021). Fixed decoders can retain useful task information despite changing neural activity (Rule et al. 2019; Rule et al. 2020).

**Engineering extrapolation applied here.** For both the frozen pre-B decoder under frozen pre-B normalization and the post-B refit, report the following relative to the pre-B decoder reference:

- **No information detected:** the decoder is not significantly above chance.
- **Partial retention:** the decoder is above chance but significantly below the pre-B reference.
- **Consistent with recovery:** the decoder is above chance and no significant loss versus pre-B is detected. This is not proof of equality.
- **Recovered within test-sampling resolution:** also above chance, and the lower 90% confidence bound of decoder minus pre-B is greater than minus the sampling resolution.

The category consistent with recovery does not demonstrate full restoration. The separate refit-minus-frozen contrast asks whether a new mapping improves decoding.

- **Scaling:** supported if frozen pre-B normalization significantly improves the frozen decoder over live normalization, and the decoder under frozen normalization is above chance. If it remains significantly below pre-B, the restoration is marked partial.
- **Reorganization:** supported if the frozen decoder under frozen normalization is significantly below pre-B, the refit significantly improves on that frozen decoder, and the refit is above chance.

The normalization analysis applies to stage8a readout features. The recovery categories above are applied separately with uncorrected and corrected tests. Inner-stage results are included in the JSON as uncorrected descriptive sensitivity analyses.

## 2. Readout underuse

**Direct evidence.** Britten et al. compared neural and behavioral sensitivity in the same animals and on the same trials and found most MT neurons similar to the animals' sensitivity. Stringer et al. decoded orientation with a neural threshold near 0.34 degrees, nearly 100 times smaller than reported behavioral thresholds; their 75% decoding point defines a discrimination threshold, not a universal underuse cutoff. Encoded information is an upper bound relevant to behavior (Kafashan et al. 2021), and correlated variability can limit that information (Moreno-Bote et al. 2014). Sources: (Britten et al. 1992; Stringer et al. 2021). None of these studies gives a fixed accuracy difference that defines underuse.

**Engineering extrapolation applied here.** Readout underuse (readout_learning_failure in the original records) is supported when the refit decoder is significantly more accurate than the online readout on the same post-B held-out examples and the refit is above chance. The refit is a supervised diagnostic decoder and can have training advantages over the online readout, so a gap does not prove a specific learning failure. Online post-B minus online pre-B is reported separately as behavioral retention change.

## Negative evidence and test-sampling resolution

If the required pattern is not detected, the verdict is **not supported** only when a required contrast is significant in the opposite direction, or when the favorable one-sided 95% bound (the end of the two-sided 90% interval) for a required contrast is below the sampling resolution. The preceding negative-evidence rule describes the uncorrected verdicts. Corrected negative evidence uses one-sided Bonferroni bounds, because a nominal interval would not control multiple comparisons. The Bonferroni family contains four required contrast positions per group: 48 for 12 condition-cohorts and 24 for six pooled conditions. Otherwise the verdict is **inconclusive**: the existing data do not settle that explanation. Inconclusive no longer means that the criterion itself is undecided.

The sampling resolution is sqrt(2 × mean(p_pre × (1 − p_pre)) / (n_seeds × 40)), where p_pre is each seed's pre-B reference accuracy. It is one standard error for the difference between two accuracies under an independent-binomial working model. Using this measurement scale as a negative-evidence and noninferiority margin is an **engineering extrapolation**. It shrinks as more seeds are added and is not a biological limit. Equivalence claims require an independently justified margin (Lakens 2017). The JSON also gives detection-only verdicts, which label every undetected pattern 'not supported' without implying absence.

## 3. Per-seed flags

**Direct evidence.** Driscoll et al. tested individual neurons against shuffled labels, and Driscoll et al., Ziv et al., Rule et al., and Marks & Goard considered variation across animals or reported animal-level results (Driscoll et al. 2017; Ziv et al. 2013; Rule et al. 2020; Marks & Goard 2021). Small classification samples can exceed nominal chance by accident (Combrisson & Jerbi 2015).

**Engineering extrapolation applied here.** For this and later diagnostic reporting, replace the descriptive 0.05 per-seed accuracy-margin flags with statistical flags. With 40 examples, a 0.05 margin is only two examples.

- An exact one-sided binomial test determines whether each decoder exceeds chance within a seed.
- Within-seed differences use a two-sided normal approximation with the sum of two binomial variances, add-half smoothing for the variance estimate only, and a continuity correction of one example. The committed per-seed JSON stores accuracies but not the number of trial-level disagreements, so an exact paired McNemar test cannot be reconstructed from it. This approximation does not model covariance between decoders.
- Replacement flags mark an original mapping consistent with preservation, a normalization contribution, recovery after refitting, online underuse, and cases where neither diagnostic decoder is above chance.
- A separate descriptive flag marks a seed whose contrast lies outside the 95% prediction interval estimated from the other seeds of the same condition-cohort.

All per-seed flags are descriptive and are not multiplicity-adjusted across seeds. No seed is excluded and per-seed flags do not determine cohort verdicts. The original flags, code, and records remain intact for reproducibility.

## Pooling

Pool primary and replication only within the same condition: disjoint seeds, identical protocol. For each of the 20 unique seeds, compute the paired decoder differences; run one-sample t tests on those 20 seed-level differences (19 degrees of freedom), giving each seed equal weight. The 800 test examples are not treated as 800 independent observations. Report Welch tests across cohorts; do not pool if any of six contrasts differs at Holm-adjusted p < 0.05. Never pool different conditions, which reuse seeds. A nonsignificant heterogeneity test does not prove that cohorts are identical; the primary justification is the matched protocol and disjoint seed sets. Cohort results remain visible alongside pooled results.

## Verdicts

Order in each verdict cell: scaling / reorganization / readout underuse. The Holm-corrected column is the primary reported verdict. The uncorrected column is exploratory.

| Condition-cohort | Previous | Holm-corrected (primary) | Uncorrected (exploratory) |
|---|---|---|---|
| primary: P2 adex | pending / pending / not supported | inconclusive / inconclusive / inconclusive | inconclusive / supported / inconclusive |
| primary: P2 minimal_na | pending / not supported / not supported | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / inconclusive |
| primary: P3 adex | supported / not supported / supported | inconclusive / inconclusive / supported | supported / inconclusive / supported |
| primary: P3 minimal_na | supported / not supported / pending | inconclusive / inconclusive / inconclusive | supported / inconclusive / inconclusive |
| primary: P3-H adex | pending / pending / supported | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / supported |
| primary: P3-H minimal_na | pending / not supported / pending | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / inconclusive |
| replication: P2 adex | pending / pending / not supported | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / inconclusive |
| replication: P2 minimal_na | pending / not supported / not supported | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / inconclusive |
| replication: P3 adex | supported / not supported / supported | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / supported |
| replication: P3 minimal_na | supported / not supported / pending | inconclusive / inconclusive / inconclusive | supported / inconclusive / inconclusive |
| replication: P3-H adex | pending / pending / supported | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / supported |
| replication: P3-H minimal_na | pending / not supported / pending | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / supported |

| Pooled condition (20 seeds) | Pooling | Holm-corrected (primary) | Uncorrected (exploratory) |
|---|---|---|---|
| P2 adex | yes | inconclusive / inconclusive / inconclusive | inconclusive / supported / inconclusive |
| P2 minimal_na | yes | inconclusive / inconclusive / inconclusive | inconclusive / inconclusive / inconclusive |
| P3 adex | yes | supported / inconclusive / supported | supported / inconclusive / supported |
| P3 minimal_na | yes | supported / inconclusive / inconclusive | supported / inconclusive / supported |
| P3-H adex | yes | inconclusive / inconclusive / supported | inconclusive / supported / supported |
| P3-H minimal_na | yes | inconclusive / inconclusive / supported | inconclusive / inconclusive / supported |

### Explanation-level p-values

Each cell shows the uncorrected intersection-union p-value / the Holm-adjusted p-value.

| Condition-cohort | Scaling | Reorganization | Readout underuse |
|---|---|---|---|
| primary: P2 adex | 0.2509 / 1 | 0.01872 / 0.5616 | 0.086 / 1 |
| primary: P2 minimal_na | 0.05049 / 1 | 1 / 1 | 0.1114 / 1 |
| primary: P3 adex | 0.008905 / 0.3028 | 0.9193 / 1 | 8.444e-05 / 0.00304 |
| primary: P3 minimal_na | 0.02814 / 0.816 | 0.1636 / 1 | 0.06078 / 1 |
| primary: P3-H adex | 0.214 / 1 | 0.1106 / 1 | 0.00897 / 0.3028 |
| primary: P3-H minimal_na | 0.4269 / 1 | 0.3867 / 1 | 0.05886 / 1 |
| replication: P2 adex | 0.5599 / 1 | 0.1789 / 1 | 0.5628 / 1 |
| replication: P2 minimal_na | 0.6783 / 1 | 1 / 1 | 1 / 1 |
| replication: P3 adex | 0.06623 / 1 | 1 / 1 | 0.01358 / 0.4346 |
| replication: P3 minimal_na | 0.03509 / 0.9826 | 0.5744 / 1 | 0.1216 / 1 |
| replication: P3-H adex | 0.6567 / 1 | 0.1479 / 1 | 0.005699 / 0.1995 |
| replication: P3-H minimal_na | 0.1149 / 1 | 0.7711 / 1 | 0.01722 / 0.5339 |
| pooled: P2 adex | 0.1864 / 1 | 0.03826 / 0.4209 | 0.1441 / 1 |
| pooled: P2 minimal_na | 0.06658 / 0.6658 | 1 / 1 | 0.481 / 1 |
| pooled: P3 adex | 0.00122 / 0.01952 | 1 / 1 | 7.659e-06 / 0.0001379 |
| pooled: P3 minimal_na | 0.001765 / 0.02648 | 0.1105 / 0.894 | 0.01344 / 0.1613 |
| pooled: P3-H adex | 0.1841 / 1 | 0.01074 / 0.1396 | 7.854e-05 / 0.001335 |
| pooled: P3-H minimal_na | 0.09934 / 0.894 | 0.4086 / 1 | 0.001869 / 0.02648 |

## Decoder and readout measurements

Differences are mean paired accuracy differences with uncorrected 95% t intervals across seeds.

| Condition-cohort | Pre-B | Frozen i | Frozen ii | Refit | Online | Frozen i − pre-B | Refit − pre-B | Refit − online | Sampling resolution |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| primary: P2 adex | 0.9600 | 0.9300 | 0.8925 | 0.9525 | 0.9150 | -0.0300 [-0.0485, -0.0115] | -0.0075 [-0.0196, +0.0046] | +0.0375 [-0.0065, +0.0815] | 0.0136 |
| primary: P2 minimal_na | 0.9775 | 0.9525 | 0.8900 | 0.9475 | 0.9325 | -0.0250 [-0.0419, -0.0081] | -0.0300 [-0.0550, -0.0050] | +0.0150 [-0.0042, +0.0342] | 0.0103 |
| primary: P3 adex | 0.8000 | 0.7975 | 0.6800 | 0.8350 | 0.6050 | -0.0025 [-0.0568, +0.0518] | +0.0350 [-0.0288, +0.0988] | +0.2300 [+0.1528, +0.3072] | 0.0271 |
| primary: P3 minimal_na | 0.9100 | 0.8775 | 0.8100 | 0.9125 | 0.8400 | -0.0325 [-0.0810, +0.0160] | +0.0025 [-0.0347, +0.0397] | +0.0725 [-0.0041, +0.1491] | 0.0200 |
| primary: P3-H adex | 0.7275 | 0.6700 | 0.6150 | 0.7350 | 0.6000 | -0.0575 [-0.1310, +0.0160] | +0.0075 [-0.0459, +0.0609] | +0.1350 [+0.0430, +0.2270] | 0.0307 |
| primary: P3-H minimal_na | 0.8250 | 0.8050 | 0.7800 | 0.8275 | 0.7750 | -0.0200 [-0.0697, +0.0297] | +0.0025 [-0.0491, +0.0541] | +0.0525 [-0.0024, +0.1074] | 0.0265 |
| replication: P2 adex | 0.9475 | 0.8700 | 0.8625 | 0.9100 | 0.8900 | -0.0775 [-0.1318, -0.0232] | -0.0375 [-0.0955, +0.0205] | +0.0200 [-0.0553, +0.0953] | 0.0154 |
| replication: P2 minimal_na | 0.9550 | 0.9175 | 0.9075 | 0.9175 | 0.9175 | -0.0375 [-0.0754, +0.0004] | -0.0375 [-0.0839, +0.0089] | -0.0000 [-0.0438, +0.0438] | 0.0145 |
| replication: P3 adex | 0.8850 | 0.8900 | 0.8375 | 0.9150 | 0.8100 | +0.0050 [-0.0454, +0.0554] | +0.0300 [-0.0175, +0.0775] | +0.1050 [+0.0274, +0.1826] | 0.0221 |
| replication: P3 minimal_na | 0.9375 | 0.9100 | 0.8625 | 0.9200 | 0.8850 | -0.0275 [-0.0606, +0.0056] | -0.0175 [-0.0364, +0.0014] | +0.0350 [-0.0113, +0.0813] | 0.0167 |
| replication: P3-H adex | 0.7550 | 0.7050 | 0.6925 | 0.7400 | 0.5775 | -0.0500 [-0.0930, -0.0070] | -0.0150 [-0.0565, +0.0265] | +0.1625 [+0.0605, +0.2645] | 0.0296 |
| replication: P3-H minimal_na | 0.8375 | 0.8300 | 0.7925 | 0.8375 | 0.7800 | -0.0075 [-0.0641, +0.0491] | +0.0000 [-0.0446, +0.0446] | +0.0575 [+0.0129, +0.1022] | 0.0258 |
| pooled: P2 adex | 0.9537 | 0.9000 | 0.8775 | 0.9313 | 0.9025 | -0.0537 [-0.0820, -0.0255] | -0.0225 [-0.0501, +0.0051] | +0.0288 [-0.0107, +0.0683] | 0.0103 |
| pooled: P2 minimal_na | 0.9663 | 0.9350 | 0.8988 | 0.9325 | 0.9250 | -0.0312 [-0.0502, -0.0123] | -0.0338 [-0.0575, -0.0100] | +0.0075 [-0.0143, +0.0293] | 0.0089 |
| pooled: P3 adex | 0.8425 | 0.8438 | 0.7588 | 0.8750 | 0.7075 | +0.0013 [-0.0322, +0.0347] | +0.0325 [-0.0033, +0.0683] | +0.1675 [+0.1098, +0.2252] | 0.0175 |
| pooled: P3 minimal_na | 0.9237 | 0.8938 | 0.8363 | 0.9163 | 0.8625 | -0.0300 [-0.0565, -0.0035] | -0.0075 [-0.0269, +0.0119] | +0.0537 [+0.0125, +0.0950] | 0.0130 |
| pooled: P3-H adex | 0.7412 | 0.6875 | 0.6538 | 0.7375 | 0.5887 | -0.0537 [-0.0921, -0.0154] | -0.0037 [-0.0347, +0.0272] | +0.1487 [+0.0866, +0.2109] | 0.0213 |
| pooled: P3-H minimal_na | 0.8313 | 0.8175 | 0.7863 | 0.8325 | 0.7775 | -0.0138 [-0.0478, +0.0203] | +0.0013 [-0.0295, +0.0320] | +0.0550 [+0.0231, +0.0869] | 0.0185 |

Decoder recovery below is shown as Holm-corrected (primary) and uncorrected (exploratory). Corrected strict recovery uses simultaneous one-sided Bonferroni bounds across three decoders and 12 condition-cohorts (36 comparisons), or three decoders and six pooled conditions (18 comparisons). Online behavioral change is reported separately with an uncorrected interval.

| Condition-cohort | Frozen decoder, frozen normalization: corrected | Frozen decoder, frozen normalization: uncorrected | Refit decoder: corrected | Refit decoder: uncorrected | Online behavioral change, post-B − pre-B |
|---|---|---|---|---|---|
| primary: P2 adex | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | -0.0425 [-0.0752, -0.0098] |
| primary: P2 minimal_na | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | -0.0250 [-0.0503, +0.0003] |
| primary: P3 adex | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | recovered within test-sampling resolution | +0.0500 [-0.0013, +0.1013] |
| primary: P3 minimal_na | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | -0.0275 [-0.0988, +0.0438] |
| primary: P3-H adex | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0325 [-0.0145, +0.0795] |
| primary: P3-H minimal_na | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0025 [-0.0630, +0.0680] |
| replication: P2 adex | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | -0.0300 [-0.0895, +0.0295] |
| replication: P2 minimal_na | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0300 [-0.0120, +0.0720] |
| replication: P3 adex | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | recovered within test-sampling resolution | +0.0700 [+0.0027, +0.1373] |
| replication: P3 minimal_na | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | -0.0175 [-0.0553, +0.0203] |
| replication: P3-H adex | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0025 [-0.0657, +0.0707] |
| replication: P3-H minimal_na | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0000 [-0.0590, +0.0590] |
| pooled: P2 adex | above chance, loss versus pre-B detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | -0.0362 [-0.0670, -0.0055] |
| pooled: P2 minimal_na | above chance, loss versus pre-B detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | +0.0025 [-0.0232, +0.0282] |
| pooled: P3 adex | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | recovered within test-sampling resolution | +0.0600 [+0.0216, +0.0984] |
| pooled: P3 minimal_na | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | -0.0225 [-0.0589, +0.0139] |
| pooled: P3-H adex | consistent with recovery; no loss detected | above chance, loss versus pre-B detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0175 [-0.0205, +0.0555] |
| pooled: P3-H minimal_na | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | consistent with recovery; no loss detected | +0.0013 [-0.0385, +0.0410] |

## Changes from the previous table

35 of 36 cohort-level verdicts changed under the primary Holm-corrected analysis; 29 of 36 changed under the uncorrected analysis.

| Condition-cohort | Explanation | Previous | Holm-corrected (primary) | Uncorrected |
|---|---|---|---|---|
| primary: P2 adex | scaling_change | pending | inconclusive | inconclusive |
| primary: P2 adex | representation_reorganization | pending | inconclusive | supported |
| primary: P2 adex | readout_learning_failure | not supported | inconclusive | inconclusive |
| primary: P2 minimal_na | scaling_change | pending | inconclusive | inconclusive |
| primary: P2 minimal_na | representation_reorganization | not supported | inconclusive | inconclusive |
| primary: P2 minimal_na | readout_learning_failure | not supported | inconclusive | inconclusive |
| primary: P3 adex | scaling_change | supported | inconclusive | supported |
| primary: P3 adex | representation_reorganization | not supported | inconclusive | inconclusive |
| primary: P3 minimal_na | scaling_change | supported | inconclusive | supported |
| primary: P3 minimal_na | representation_reorganization | not supported | inconclusive | inconclusive |
| primary: P3 minimal_na | readout_learning_failure | pending | inconclusive | inconclusive |
| primary: P3-H adex | scaling_change | pending | inconclusive | inconclusive |
| primary: P3-H adex | representation_reorganization | pending | inconclusive | inconclusive |
| primary: P3-H adex | readout_learning_failure | supported | inconclusive | supported |
| primary: P3-H minimal_na | scaling_change | pending | inconclusive | inconclusive |
| primary: P3-H minimal_na | representation_reorganization | not supported | inconclusive | inconclusive |
| primary: P3-H minimal_na | readout_learning_failure | pending | inconclusive | inconclusive |
| replication: P2 adex | scaling_change | pending | inconclusive | inconclusive |
| replication: P2 adex | representation_reorganization | pending | inconclusive | inconclusive |
| replication: P2 adex | readout_learning_failure | not supported | inconclusive | inconclusive |
| replication: P2 minimal_na | scaling_change | pending | inconclusive | inconclusive |
| replication: P2 minimal_na | representation_reorganization | not supported | inconclusive | inconclusive |
| replication: P2 minimal_na | readout_learning_failure | not supported | inconclusive | inconclusive |
| replication: P3 adex | scaling_change | supported | inconclusive | inconclusive |
| replication: P3 adex | representation_reorganization | not supported | inconclusive | inconclusive |
| replication: P3 adex | readout_learning_failure | supported | inconclusive | supported |
| replication: P3 minimal_na | scaling_change | supported | inconclusive | supported |
| replication: P3 minimal_na | representation_reorganization | not supported | inconclusive | inconclusive |
| replication: P3 minimal_na | readout_learning_failure | pending | inconclusive | inconclusive |
| replication: P3-H adex | scaling_change | pending | inconclusive | inconclusive |
| replication: P3-H adex | representation_reorganization | pending | inconclusive | inconclusive |
| replication: P3-H adex | readout_learning_failure | supported | inconclusive | supported |
| replication: P3-H minimal_na | scaling_change | pending | inconclusive | inconclusive |
| replication: P3-H minimal_na | representation_reorganization | not supported | inconclusive | inconclusive |
| replication: P3-H minimal_na | readout_learning_failure | pending | inconclusive | supported |

### Replication P3 AdEx scaling

The original report marked scaling as supported in both P3 AdEx cohorts on the basis of a qualitative interpretation across cohorts: restoring frozen normalization brought the frozen decoder back to approximately its pre-B reference. In replication, the frozen decoder under frozen normalization scored 0.8900, compared with 0.8850 before Task B and 0.8375 under live normalization. Thus preservation of the frozen decoder itself remains consistent with the data.

The addendum requires a detected paired improvement of frozen normalization over live normalization within that cohort before attributing performance to scaling. In replication this difference is +0.0525 [-0.0043, +0.1093], with between-seed SD 0.0795; 6 of 10 seeds improved and 3 worsened. The uncorrected p-value is 0.0662 (Wilcoxon p = 0.0966), and the Holm-adjusted explanation p-value is 1.0000. The primary cohort difference was larger: +0.1175 [+0.0375, +0.1975]. The change from supported to inconclusive is therefore correct under the new criterion and applies even before multiple-comparison correction. It does not show that scaling had no effect.

Across the 20 pooled seeds, frozen normalization improved accuracy by +0.0850 [+0.0381, +0.1319]; pooled scaling is supported after Holm correction (adjusted p = 0.0195).

## Per-seed flag counts

| Flag | Count | Denominator |
|---|---:|---:|
| Replacement: original_mapping_consistent_with_preserved | 112 | 120 |
| Replacement: normalization_contribution | 7 | 120 |
| Replacement: recoverable_only_after_refit | 1 | 120 |
| Replacement: online_underuse | 16 | 120 |
| Replacement: neither_decoder_above_chance | 3 | 120 |
| Replacement: outside at least one between-seed prediction interval | 34 | 120 |
| Historical: original_mapping_remains_usable | 89 | 120 |
| Historical: recoverable_through_changed_mapping_or_feature_scale | 31 | 120 |
| Historical: diagnostic_succeeds_online_underuses | 63 | 120 |
| Historical: both_fail_at_stage_earlier_stages_decodable | 0 | 120 |

The denominator counts condition-seed observations; the same 20 seeds were used in each of six conditions.

## Recommendation

For explanations that remain inconclusive, an optional future study using additional independent development seeds and/or more held-out examples would increase precision. Saving trial-level paired correctness would allow exact McNemar tests within seeds. Neither is performed here. No intervention or mechanism change follows automatically from this addendum.

## Reproduction

`python scripts/run_v080_phase5c9_criteria_addendum.py` regenerates this addendum, its JSON, and its separate checksum manifest. Add `--check` to verify that the committed outputs match recomputation. Sources and atomic findings are in `docs/validation/V0_8_0_PHASE5C9_CRITERIA_SOURCES.json`.

## Sources

All sources were accessed through open pages on 2026-12-31. Access level records what was read.

- **Driscoll et al. 2017.** Dynamic Reorganization of Neuronal Activity Patterns in Parietal Cortex. *Cell*. [doi:10.1016/j.cell.2017.07.021](https://doi.org/10.1016/j.cell.2017.07.021), [PMC5718200](https://pmc.ncbi.nlm.nih.gov/articles/PMC5718200/). Access: open full text.
- **Ziv et al. 2013.** Long-term dynamics of CA1 hippocampal place codes. *Nature neuroscience*. [doi:10.1038/nn.3329](https://doi.org/10.1038/nn.3329), [PMC3784308](https://pmc.ncbi.nlm.nih.gov/articles/PMC3784308/). Access: open full text.
- **Rule et al. 2019.** Causes and consequences of representational drift. *Current opinion in neurobiology*. [doi:10.1016/j.conb.2019.08.005](https://doi.org/10.1016/j.conb.2019.08.005), [PMC7385530](https://pmc.ncbi.nlm.nih.gov/articles/PMC7385530/). Access: open full text.
- **Deitch et al. 2021.** Representational drift in the mouse visual cortex. *Current biology : CB*. [doi:10.1016/j.cub.2021.07.062](https://doi.org/10.1016/j.cub.2021.07.062). Access: open preprint; preprint read: [doi:10.1101/2020.10.05.327049](https://doi.org/10.1101/2020.10.05.327049).
- **Marks & Goard 2021.** Stimulus-dependent representational drift in primary visual cortex. *Nature communications*. [doi:10.1038/s41467-021-25436-3](https://doi.org/10.1038/s41467-021-25436-3), [PMC8397766](https://pmc.ncbi.nlm.nih.gov/articles/PMC8397766/). Access: open full text.
- **Schoonover et al. 2021.** Representational drift in primary olfactory cortex. *Nature*. [doi:10.1038/s41586-021-03628-7](https://doi.org/10.1038/s41586-021-03628-7). Access: open preprint; preprint read: [doi:10.1101/2020.09.24.312132](https://doi.org/10.1101/2020.09.24.312132).
- **Stringer et al. 2021.** High-precision coding in visual cortex. *Cell*. [doi:10.1016/j.cell.2021.03.042](https://doi.org/10.1016/j.cell.2021.03.042). Access: open preprint; preprint read: [doi:10.1101/679324](https://doi.org/10.1101/679324).
- **Britten et al. 1992.** The analysis of visual motion: a comparison of neuronal and psychophysical performance. *The Journal of neuroscience : the official journal of the Society for Neuroscience*. [doi:10.1523/jneurosci.12-12-04745.1992](https://doi.org/10.1523/jneurosci.12-12-04745.1992), [PMC6575768](https://pmc.ncbi.nlm.nih.gov/articles/PMC6575768/). Access: open abstract only.
- **Kafashan et al. 2021.** Scaling of sensory information in large neural populations shows signatures of information-limiting correlations. *Nature communications*. [doi:10.1038/s41467-020-20722-y](https://doi.org/10.1038/s41467-020-20722-y), [PMC7817840](https://pmc.ncbi.nlm.nih.gov/articles/PMC7817840/). Access: open full text.
- **Moreno-Bote et al. 2014.** Information-limiting correlations. *Nature neuroscience*. [doi:10.1038/nn.3807](https://doi.org/10.1038/nn.3807), [PMC4486057](https://pmc.ncbi.nlm.nih.gov/articles/PMC4486057/). Access: open full text; full text read: [arXiv](https://arxiv.org/pdf/1412.4190).
- **Lakens 2017.** Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. *Social psychological and personality science*. [doi:10.1177/1948550617697177](https://doi.org/10.1177/1948550617697177), [PMC5502906](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/). Access: open full text.
- **Rule et al. 2020.** Stable task information from an unstable neural population. *eLife*. [doi:10.7554/elife.51121](https://doi.org/10.7554/elife.51121), [PMC7392606](https://pmc.ncbi.nlm.nih.gov/articles/PMC7392606/). Access: open full text.
- **Aarts et al. 2014.** A solution to dependency: using multilevel analysis to accommodate nested data. *Nature neuroscience*. [doi:10.1038/nn.3648](https://doi.org/10.1038/nn.3648). Access: open abstract only.
- **Combrisson & Jerbi 2015.** Exceeding chance level by chance: The caveat of theoretical chance levels in brain signal classification and statistical assessment of decoding accuracy. *Journal of neuroscience methods*. [doi:10.1016/j.jneumeth.2015.01.010](https://doi.org/10.1016/j.jneumeth.2015.01.010). Access: open abstract only.

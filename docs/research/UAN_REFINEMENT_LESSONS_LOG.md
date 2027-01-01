# UAN Refinement Lessons Log

This log is append-only. Add new entries at the end; do not rewrite or delete earlier entries. Record both wins and losses, and keep observation, interpretation and hypothesis separate. Corrections are added as new entries that refer to the earlier entry.

Review this log and all prior results for the current model before proposing a refinement. Each candidate needs a named measured target, a predicted effect extrapolated from past runs, and a cited biological justification. Run a cheap screening run before any long run, check the Anchor config field by field, and test wiring. Always report the Anchor's own score on new seeds separately from refinement effects.

## L001 — 2027-01-01 — Loss: old-architecture R1–R4, no significant gains

- **Source:** Ledger entries 69, 70 and 72.
- **Predicted:** Feedforward inhibition (R1), homeostatic gain (R2), readout divisive normalization (R3), and their combination (R4) would improve the old Phase 6 SHD network.
- **Observation:** On seeds 61012–61014, minimal_na baseline was 33.89%; R1 32.22%, R2 31.11%, R3 34.44%, R4 27.78%. AdEx baseline was 30.56%; R1, R2 and R3 were each 35.00%, and R4 was 31.67%. R1 at ratio 0.85 made 100% of trials silent in both neuron modes. R2 reduced minimal_na silent trials from 32.8% to 8.9% but reduced accuracy by 2.78 pp. No accuracy gain reached Holm significance. Recalibrated R1 on 61015–61017 also produced no Holm-significant accuracy gain and increased minimal_na silence (R1b 0.25 plus R3: minimal_na 35.56% vs baseline 33.89%; AdEx 28.33% vs 33.89%).
- **Interpretation:** Inhibition and homeostatic changes altered activity substantially without reliably improving classification. A refinement that fixes one diagnostic can still reduce accuracy.
- **Hypothesis:** The earlier homeostatic loss may share a cause with RefB in L006: repeated homeostatic rescaling interferes with task-driven synaptic learning.
- **Lesson:** Check accuracy and silence together, and review earlier homeostatic results before proposing another homeostatic arm.

## L002 — 2026-12-31 to 2027-01-01 — Loss, then win: audit and v2 rebuild

- **Source:** Ledger entries 71–74; commit eb65c3e.
- **Observation:** The audit found that the old network's synapses barely learned; the readout used subthreshold voltage, and the speech code had replaced the stable solver. In the rebuilt v2 benchmark on 62001–62003, learning beat frozen controls by +24.50 pp and +35.17 pp. Adding NMDA and divisive normalization to the recurrent PV arm added +7.72 pp (p_holm = 0.03400), raising spikes from 43.76 to 68.58.
- **Interpretation:** Fixing the underlying learning and readout disconnection mattered more than adding individual tuning mechanisms.
- **Hypothesis:** Preserving informative spiking together with effective local credit assignment is a better starting point than changing several neuron or synapse parameters.

## L003 — 2027-01-01 — Loss: invalid Anchor misconfiguration

- **Source:** docs/validation/V0_8_0_PHASE6_SHD_V2_ANCHOR_MISCONFIG_SIDE_FINDING_20270101.md; fixed in c3b6627.
- **Predicted:** The Anchor of the first refinement run would reproduce the benchmark best arm.
- **Observation:** The Anchor on 62004–62006 averaged 59.17% with 36.87 mean spikes, versus 65.39% and 68.58 spikes on 62001–62003. Five settings differed: adex_substeps 4 → 8; use_v061_gate_a_ais true → false; g_bar_nmda_total_nS 8 → 10 nS; tau_nmda_decay_ms 60 → 65 ms; lr_readout 0.01 → 0.02. The run was stopped and seeds 62004–62008 were marked consumed.
- **Interpretation:** The refinement worker had rewritten the configuration by hand and fallen back to defaults. Because the five settings changed together, this run does not isolate which one caused the drop.
- **Hypothesis:** The default AIS settings reduced firing; doubling AdEx substeps increased runtime.
- **Lesson:** Build every arm from one shared configuration and compare the Anchor field by field before launch.

## L004 — 2027-01-01 — Loss: credit-assignment code disconnections

- **Source:** docs/validation/V0_8_0_PHASE6_SHD_V2_CREDIT_ASSIGNMENT_PREREG_20270101.md; commits 3a14b55, 9ed84d7 and e89d3c7.
- **Observation — feedback buffer:** fb_delay_ms was initially a dead parameter (weight difference 0.0). Reading fb_buf returned a view that was overwritten in place when the current feedback was written. Fixed by cloning the delayed value.
- **Observation — AMPA/GABA drift:** Equal AMPA and GABA_A feedback conductances produced a 94% positive DC bias because the AMPA driving force is about +70 mV and the GABA_A driving force about 10 mV. Cosine between true and shuffled feedback weight changes was 0.918. Voltage-matched push-pull balance reduced it to 0.222.
- **Observation — soma-control confound:** Control_SomaDelivered differed from D1 not only in feedback injection site but also in apical segregation, input synapses, conductances, axial coupling and teaching signal. Commit 9ed84d7 matched the control so that only the injection site differs.
- **Observation — burst classification and BAC:** Legacy burst classification labeled about 88–93% of spikes as bursts in a synthetic audit, and BAC had little or no visible effect on some saved weights; the pipeline also discarded training-time telemetry. Commit e89d3c7 aligned burst plasticity with Payeur's criteria and saved BAC training telemetry. A later wiring rerun on a different synthetic seed recorded one unchanged DC-ratio assertion failure (0.457 against <0.45), identical to the previous implementation.
- **Interpretation:** A mechanism can appear to be enabled in the configuration while being disconnected, biased, or tested against an unmatched control.
- **Hypothesis:** Structural tests that perturb each new parameter and compare every control field by field will catch similar disconnections before long runs.
- **Lesson:** Run a wiring audit and structural tests on every new arm and control.

## L005 — 2027-01-01 — Loss: optimism from three seeds

- **Source:** Ledger entry 74; docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_RESULTS_20270101.md.
- **Observation:** The unchanged best model scored 65.39% ± 1.42 pp on 62001–62003. On fresh seeds 62009–62011 it scored 59.33%; on all five fresh seeds 59.97%; across all 8 valid seeds 62.00% ± 3.52 pp. The Anchor's advantage over the Transformer went from +4.28 pp (p_raw = 0.074) to +3.77 pp (p_holm = 0.1734). The paired SD against the Transformer was 7.04 pp across 8 seeds, versus 2.14 pp assumed from the first three.
- **Interpretation:** With identical configurations, the earlier 3-seed estimate was an optimistic sample of seed variation. Part of the apparent distance between refinements and 65.39% is this baseline shift.
- **Hypothesis:** Both initialization and the sampled 600 training and test recordings contribute to the variance; the saved runs do not separate them.
- **Lesson:** Report multi-seed means with spread, and compare each candidate only with the Anchor on the same seeds.

## L006 — 2027-01-01 — Loss: RefA, stronger auditory short-term depression

- **Source:** docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_RESULTS_20270101.md.
- **Predicted:** Stronger depression would emphasize onsets and reduce cross-language errors and/or improve accuracy.
- **Observation:** Seeds 62009–62011: Anchor 59.33%, RefA 56.33% (−3.00 pp; per seed −2.50, −7.00, +0.50 pp; p_holm = 0.3025). Cross-language error fraction rose from 0.6090 to 0.6393; spikes fell from 70.40 to 66.11; mean absolute input-weight change rose from 0.9274 to 1.0134.
- **Interpretation:** The Anchor already had short-term plasticity. RefA strengthened the first release and suppressed sustained transmission, and almost all additional errors were cross-language.
- **Hypothesis:** Sustained transmission carries information needed to distinguish the two languages.

## L007 — 2027-01-01 — Loss: RefB, soft weight bounds plus homeostatic scaling

- **Source:** docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_RESULTS_20270101.md.
- **Predicted:** Soft bounds would eliminate hard upper-bound saturation, and homeostatic scaling would stabilize firing, improving accuracy or generalization.
- **Observation:** Seeds 62009–62011: Anchor 59.33%, RefB 53.28% (−6.06 pp; per seed −4.83, −6.67, −6.67 pp; p_holm = 0.0401). Spikes fell from 70.40 to 61.20. Mean absolute input-weight change rose from 0.9274 to 1.1544; maximum input-weight change was nearly unchanged (3.7061 to 3.6979); recurrent weight change fell from 0.6297 to 0.5712.
- **Interpretation:** RefB increased average input-weight movement and reduced spiking. The two mechanisms were enabled together and cannot be separated with these data. Final weights were not saved, so whether saturated weights carry the learned signal remains untested.
- **Hypothesis:** Soft bounds favor upward steps near the initial weight of 1, and per-batch homeostatic scaling interferes with task learning.

## L008 — 2027-01-01 — Loss: RefAB combined, with learning-versus-frozen control retained

- **Source:** docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_RESULTS_20270101.md.
- **Predicted:** Combining RefA and RefB would combine their benefits.
- **Observation:** Seeds 62009–62011: Anchor 59.33%, RefAB 54.06% (−5.28 pp; per seed −6.83, −6.33, −2.67 pp; p_holm = 0.1134). Frozen RefAB scored 35.56%; RefAB beat frozen by +18.50 pp (p_holm = 0.0401). Across all three learning refinements, 9 of 9 seed comparisons had fewer spikes and larger mean input-weight changes than the same-seed Anchor.
- **Interpretation:** The harms overlapped rather than fully adding. Synaptic learning remains necessary. No refinement won; the default engine stays unchanged.
- **Hypothesis:** Monitoring spike counts and the size of weight changes in a short screening run may flag harmful candidates before a long run. This diagnostic link is correlational.
- **Lesson:** Save final weights and per-window diagnostics so that losses can be diagnosed without retraining.

## L009 — 2027-01-01 — Inconclusive: underpowered paired screen on seed 62014

- **Source:** docs/validation/V0_8_0_PHASE6_SHD_V2_SCREEN_62014_RESULTS.md; ledger entry for V0_8_0_PHASE6_SHD_V2_SCREEN_62014. Seed 62014 is consumed.
- **Predicted:** C1 (NMDA decay 100 ms): spikes +5% to +10%, accuracy +0.5 to +2 pp. C2 (eta_syn 0.02): input-weight change -10% to -25% without fewer spikes, accuracy 0 to +2 pp. C3 (10 readout windows): fewer cross-language errors, accuracy +0.5 to +2 pp; C3 increases readout parameters from 12,820 to 25,620 and cannot be credited as an architecture gain.
- **Observation:** With 200 train / 200 test and 3 epochs (21 updates), the Anchor scored 17.50%, versus 62.00% for the full-budget 8-seed Anchor (228 updates). C1 scored 16.50%, C2 17.00%, and C3 21.00%. All three candidates produced fewer output spikes than the Anchor (26.04). No arm had any input weight at w_max = 4.0. All changes were active according to runtime wiring checks.
- **Interpretation:** The screen did not reproduce the full-budget regime and cannot decide which candidates deserve further runs. No candidate passes or fails on this result. Whether saturated input weights are more class-selective remains untested.
- **Hypothesis:** Early in training, the readout and synaptic representation are still forming, so candidate effects may differ from those after full training.
- **Lesson:** A screen must reproduce the full-budget regime. Before comparing candidates, confirm that the Anchor itself reaches representative accuracy (about 55% or higher here) and that the diagnostic being tested, such as input-weight saturation, is present. Save per-epoch learning and weight curves.

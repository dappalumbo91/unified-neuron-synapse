# DRAFT — Phase 6 SSC v2 First Development Run Preregistration (2027-01-01)

**Status: DRAFT, NOT LAUNCHED.** Nothing in this draft runs until (1) the SHD v2 refinement round (fresh seeds 62004–62008) has finished and been analysed, and (2) Damian approves the design. All components are opt-in; the default engine, SHD behaviour, gates, thresholds and tolerances are unchanged. CPU float64 only (Damian decided to perfect the model on CPU before any GPU work).

## 1. Question

Does the rebuilt UAN v2 (core UnifiedNeuronV1, strictly spike-only readout, local three-factor e-prop) transfer from 20-class SHD to 35-class Spiking Speech Commands, and how does it compare with parameter-matched baselines on the same subset, budget and precision?

## 2. Data

- SSC v1.0, provenance and checksums in docs/validation/V0_8_0_PHASE6_SSC_DATA_REFERENCE.md.
- Development uses the official **train** split for training and the official **valid** split for evaluation. The official **test** split (20,382 samples) stays untouched until a later confirmation stage.
- Splits are speaker-disjoint (verified overlap 0), so every validation speaker is unseen during training.
- Subsets are class-stratified with the seed passed to load_ssc_split (same stratified rule as SHD).
- Binning: identical to SHD v2 (700 channels, 1 ms bins, 1000 ms window) through bin_ssc_spikes.
- Chance level and spikes-zeroed expectation: 1/35 = 0.02857.

## 3. Arms

| Arm | Role |
|---|---|
| Anchor_Step4_NMDA_DivNorm_Eprop | Best v2 arm on SHD 62001–62003 (65.39% mean), with num_classes=35 via make_ssc_v2_config |
| Refinement arm(s) supported by the 62004–62008 round | Included only if the preregistered SHD refinement contrasts support them; otherwise omitted and the reason recorded |
| Anchor_Frozen (eta_syn=0, credit_mode=frozen) | Frozen-vs-learning control |
| Frozen counterpart of any included refinement arm | Frozen-vs-learning control |
| Linear_Count, Linear_Timing | Non-spiking linear baselines |
| LSTM_ParamMatched, Transformer_ParamMatched | BPTT baselines, parameter-matched to the SSC anchor's stored trainable parameter count, same epochs |

Every UAN arm records test_acc_spikes_zeroed, unseen-speaker accuracy, mean output spikes, silent-trial rate, weight-change statistics, oob_events and nonfinite_events. The SHD-specific cross_language_error_frac (labels // 10) is **not interpretable on SSC** and will not be used; a per-class confusion table will be recorded instead.

## 4. Seeds

- Fresh block **63001–63008** (8 seeds). Never reused: 901–910 locked; 61006–61010 reserved; 61001–61005, 61015–61017, 62001–62008 already used.
- Seeds are the unit of analysis.

## 5. Sample Size and Power

Planning prior from SHD 62001–62003 paired differences (best arm − parameter-matched Transformer): [+5.17, +1.83, +5.83] pp, mean +4.28 pp, paired SD 2.14 pp, d_z = 1.99. SSC effect size is unknown, so power is also shown for smaller effects. Two-sided paired t-test, seeds as unit:

| n seeds | d_z=1.99 (a=.05 / .025) | d_z=1.50 (a=.05 / .025) | d_z=1.25 (a=.05) | d_z=1.00 (a=.05) |
|---|---|---|---|---|
| 5 | 0.907 / 0.778 | 0.711 / 0.530 | 0.562 | 0.401 |
| 6 | 0.970 / 0.908 | 0.833 / 0.688 | 0.689 | 0.507 |
| 8 | 0.998 / 0.989 | 0.951 / 0.885 | 0.856 | 0.681 |

- **Seeds:** 8 (63001–63008) gives >= 95% power at a = 0.05 if the SSC effect is at least d_z = 1.5, and >= 85% at d_z = 1.25.
- **Evaluation samples:** 1,050 validation samples (30 per class) gives binomial SE 1.54 pp at p = 0.5 and 1.41 pp at p = 0.3, below the observed SHD paired SD of 2.14 pp, so seed-level variance is not dominated by evaluation noise. 600 samples would give SE 2.04 pp at p = 0.5.
- **Training samples:** 1,050 (30 per class), matching the evaluation subset; 35 classes need more samples per class than 20-class SHD to keep every class represented.

## 6. Budget

12 epochs, batch size 32, CPU float64, identical to the SHD v2 benchmark. No hyperparameter tuning on SSC in this first run; SHD v2 settings are carried over unchanged apart from num_classes=35.

## 7. Runtime Estimate (measured v2 throughput)

Measured wall time per anchor arm (600 train / 600 test, 12 epochs, 4 threads, 3 workers in parallel): 2,494 s in the 62001–62003 run and 4,011 s in the current refinement run (about 1.6x slower, recorded as observed). Trial-passes per arm = 12 x 1,050 + 1,050 = 13,650 versus 7,800 for 600/600, a factor of 1.75.

| Condition | Hours per UAN arm per seed |
|---|---:|
| Earlier throughput | 1.21 |
| Current refinement throughput | 1.95 |

- Full design: 8 seeds x (anchor + anchor frozen) = 16 arm-runs, plus each supported refinement and its frozen counterpart (5 seeds each if limited to 63001–63005).
- With 3 parallel seed workers: anchor + frozen alone is about 6.5–10.5 h wall; each added refinement pair adds about 3–5 h. Baselines take well under 5 min per seed.
- SSC samples carry about 8.3k input spikes on average; the v2 network processes dense binned input per time step, so cost is expected to be close to SHD, but this is unverified until a timing smoke run.

## 8. Analysis

- Paired t-tests with seeds as unit, Holm-Bonferroni across: anchor vs Transformer, anchor vs LSTM, anchor vs Linear Timing, anchor vs Linear Count; separately, anchor vs anchor frozen, and each included refinement vs anchor.
- Report per-seed values, mean, SD, 95% CI, and both the fresh-seed results and negative findings.
- Report baseline context: parameter-matched baselines here use 12 epochs on 1,050 samples and are not comparable to larger-budget published SSC BPTT results without stating the budget.

## 9. Stop / Record Rules

- Any oob_events or nonfinite_events are recorded and reported, never silently clamped.
- Spikes-zeroed accuracy differing from 1/35 is recorded as a spike-only readout violation.
- No gates, thresholds, tolerances or default engine are changed.

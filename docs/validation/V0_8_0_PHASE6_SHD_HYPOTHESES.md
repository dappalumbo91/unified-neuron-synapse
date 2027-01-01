# v0.8.0 Phase 6 (Stage 1) — Preregistered Hypotheses for SHD Real-Speech Proof of Concept

- **Status:** Preregistered before any SHD training or evaluation run (dev-only scope).
- **Baseline commit:** `4a7b831` (`main`, Phase 5C.9 criteria addendum).
- **Scope:** Opt-in experimental Phase 6 SHD speech module. Existing v0.7.2 / Phase 5 defaults, Gates 1–6, thresholds, and locked confirmation seeds `901–910` are strictly untouched.
- **Methodology:** Per Damian's directive (2026-12-31), open design questions are derived from past UAN experimental data (Phase 4B, Phase 5, Phase 5C.5–5C.9, AMPA normalization correction, and the local neural research evidence DB) combined with cited neuroscience literature and direct empirical inspection of SHD v1.0. Every hypothesis separates **past-run evidence**, **direct biological evidence**, and **engineering extrapolation**.
- **Scientific boundaries:** No claims of biological fidelity or general capability. Published surrogate-gradient/BPTT SNN accuracies on SHD are Track B context, not targets or gates. Negative findings are preserved.

---

## 0. Empirical Baseline from SHD v1.0 Inspection (WP-L0)

Direct inspection of the verified Zenke Lab SHD v1.0 HDF5 files (`shd_train.h5.gz` MD5 `d47c9825dee33347913e8ce0f2be08b0`, `shd_test.h5.gz` MD5 `3062a80ec0c5719404d5b02e166543b1`) establishes:

| Property | SHD Train | SHD Test |
|---|---:|---:|
| Samples (actual HDF5 rows; README lists 8332/2088) | 8,156 | 2,264 |
| Classes | 20 (393–421 / class) | 20 (102–123 / class) |
| Speakers | 10 (`0,1,2,3,6,7,8,9,10,11`) | 12 (speakers `4` [900] and `5` [940] exclusive to test = 81.3% unseen-speaker) |
| Duration (s): min / p50 / p90 / p95 / p99 / max | 0.233 / 0.705 / 0.899 / 0.958 / 1.093 / 1.369 | 0.316 / 0.699 / 0.865 / 0.902 / 0.999 / 1.170 |
| Spikes per sample: p50 / mean / p95 / max | 7,605 / 7,846.2 / 12,183 / 14,917 | 8,008 / 8,229.4 / 12,229 / 16,257 |
| Active channels / sample (of 700): p50 / mean / max | 561 / 564.8 / 680 | 574 / 570.2 / 669 |
| Same-channel bin collision rate (first 500 samples) | `dt=0.5 ms`: 0.0000; `dt=1.0 ms`: 0.0000; `dt=2.0 ms`: 0.0009 | `dt=0.5 ms`: 0.0000; `dt=1.0 ms`: 0.0000; `dt=2.0 ms`: 0.0006 |

---

## H1. Input Channel Width — Keep All 700 Channels Direct (No Tokenizer)

- **Default choice:** Feed all `C_in = 700` cochlear channels directly as spike events, with no tokenizer and no learned front-end.
- **Justification:**
  - *Past-run evidence:* Phase 5C.9 WP1 showed that when input channels are preserved without upstream collapse, Stage 1→Stage 2 decodability remains `0.985–0.9925` on P2/P3 and `0.8775–0.9250` on P3-H.
  - *Direct biological evidence:* The cochlea maps frequency tonotopically along the basilar membrane (Greenwood 1990, doi:10.1121/1.399052), auditory nerve fibers phase-lock to low-frequency structure (Rose et al. 1967, doi:10.1152/jn.1967.30.4.769), and SHD's 700 channels come from a hydrodynamic basilar membrane + hair-cell + bushy-cell model (Cramer et al. 2022, doi:10.1109/TNNLS.2020.3044364). Empirically, `~565/700` channels are active per trial.
  - *Engineering extrapolation:* Keeping all 700 channels avoids discarding spectral detail before UAN's dendrites see it; sparse tonotopic fan-in keeps synapse count tractable.
- **Confirmation / refutation:** Confirmed if 700-channel UAN achieves higher held-out speaker-independent validation and test accuracy (or higher S3/S8a decodability) than tonotopic pooling under paired Holm-corrected tests across seeds. Refuted if tonotopic pooling (`140` or `70` channels) matches or exceeds 700 channels within test-sampling resolution while lowering compute.
- **Ablation:** Tonotopic pooling `700 -> 140` (5:1) and `700 -> 70` (10:1) on matched seeds and parameter budgets.

---

## H2. Population Width, Dendritic Fan-In, Depth, and AIS Mode

- **Default choice:** Single UAN population of `N = 64` multi-compartment units, `K = 4` area-conserved dendrites per unit, sparse tonotopic fan-in `F = 32` input channels per dendrite (`128` input synapses/unit; `8,192` synaptic weights total), with `minimal_na` AIS as primary and `adex` AIS as paired comparison.
- **Justification:**
  - *Past-run evidence:*
    - Phase 5C.5–5C.9 established that AdEx AIS loses temporal order information at spike initiation (requires `~+5.6 mV` beyond `V_T` for runaway), producing `0.312–0.485` silent-trial rates on P3/P3-H, whereas `minimal_na` reduced Dend→AIS loss (`0.0175` vs `0.0650` on P3) and lifted spike-timing decodability (`0.7875–0.8450` vs `0.6250–0.6450`).
    - Commit `814c279` (AMPA normalization correction) proved synaptic conductance must be normalized once by convergence (`g_bar / F`) to prevent dendritic saturation.
    - Evidence DB (`V0_8_0_PHASE5C9_CRITERIA_POOLED_*`) records `minimal_na` reducing readout underuse gap relative to AdEx on P3 (`+0.0537` vs `+0.1675`) and P3-H (`+0.0550` vs `+0.1487`).
  - *Direct biological evidence:* Neocortical pyramidal neurons receive hundreds to thousands of excitatory synapses (Markram et al. 2015, doi:10.1016/j.cell.2015.09.029; Shapson-Coe et al. 2024, doi:10.1126/science.adk4858), and STG speech representations are distributed across populations (Mesgarani et al. 2014, doi:10.1126/science.1245994).
  - *Engineering extrapolation:* `N = 64, K = 4, F = 32` fits comfortably in `float64` on a shared RTX 5070 / CPU while giving 256 dendritic branches to span 700 cochlear channels and 20 digit classes (consistent with sparse dendritic connectivity in Zheng et al. 2024, doi:10.1038/s41467-023-44614-z).
- **Confirmation / refutation:** Confirmed if `minimal_na` preserves higher S3→S5→S7 decodability than `adex` on SHD and `N = 64` outperforms `N = 32` on held-out accuracy. Refuted if `adex` matches `minimal_na` at S5–S7 or if `N = 64` fails to exceed linear spike-count baselines.
- **Ablation:** `ais_mode in {minimal_na, adex}`; width `N in {32, 64, 128}`; depth `1 layer` vs `2 layers` (deferred to WP-L3b if 1-layer S3–S5 saturates).

---

## H3. Multi-Class Online Readout Design (Temporal Features + EMA Centering)

- **Default choice:** 20-class online softmax readout over centered, scaled multi-window temporal features (`W = 4` equal time windows over the trial: per-unit mean dendritic depolarization, peak somatic voltage, and window spike count, giving `3 * W * N` features, EMA-centered and scaled strictly on training trials with L2 regularization). All readout parameters (`feat_dim * 20 + 20`) are explicitly counted in `stored_trainable_params` and `functional_dof`.
- **Justification:**
  - *Past-run evidence:*
    - Phase 5 remediation (`7f78b56`, ledger #54) proved uncentered positive features + `lr=0.05` cause complete single-class collapse; training-only EMA centering + lower LR (`0.02`) was the only single fix that eliminated collapse.
    - Phase 5 remediation + 5C.9 WP2 proved spike-count-only coding fails temporal tasks (`0.51–0.59` on P3/P3-H), while multi-window subthreshold+spike features reached `0.80–0.97`, with the online readout placing `86–98%` of its weight on temporal features.
    - Phase 4B (`V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_REPORT.md`) established that readout parameters must never be excluded from parameter accounting or credited as an architecture gain.
  - *Direct biological evidence:* Speech perception integrates spectrotemporal cues over tens to hundreds of milliseconds (Mesgarani et al. 2014; Ding et al. 2016, doi:10.1038/nn.4186).
  - *Engineering extrapolation:* 4 equal windows over 1000 ms (250 ms/window) capture onset, nucleus, offset, and tail of spoken digits without adding a learned recurrent decoder.
- **Confirmation / refutation:** Confirmed if 4-window temporal readout beats spike-count-only readout on SHD by a Holm-significant margin across seeds without single-class collapse. Refuted if count-only matches 4-window or if online readout collapses.
- **Ablation:** Spike-count-only readout vs 2-window vs 4-window temporal readout; EMA centering on vs off; compare against parameter-matched linear, LSTM, and Transformer baselines.

---

## H4. Will 5C.9 Readout Underuse and Normalization Scaling Shift Appear on Real Speech?

- **Hypothesis:** **Yes.** Both (a) **readout underuse** (train-only batch Ridge probe on `stage8a` beating the online readout) and (b) **normalization scaling shift** (between seen training speakers and unseen test speakers 4 & 5) are predicted to appear on SHD.
- **Justification:**
  - *Past-run evidence:* In Phase 5C.9 (Holm-corrected, 20 pooled seeds), readout underuse was supported in P3 AdEx (`+0.1675`), P3-H AdEx (`+0.1487`), and P3-H `minimal_na` (`+0.0550`), and scaling change was supported in P3 AdEx and P3 `minimal_na`. Moving from 2 classes to 20 classes with larger feature vectors increases the optimization difficulty for online SGD relative to closed-form Ridge.
  - *Direct biological evidence:* Neural population decoders commonly outperform animal behavior because behavior may underuse encoded sensory information (Stringer et al. 2021; Kafashan et al. 2021; cited in 5C.9 criteria addendum).
  - *Engineering extrapolation:* Speaker shift between the 10 training speakers and the 2 exclusive test speakers (speakers 4 and 5, 81.3% of SHD test) is a natural analogue of distribution shift that can alter feature scales without reorganizing internal representations.
- **Confirmation / refutation:** Tested directly with the 5C.9 three-decoder protocol (frozen train-speaker decoder with frozen vs live normalization, refit decoder, online readout) and Holm-corrected paired tests across seeds (seed as unit of analysis). Refuted if `refit - online` is not significantly positive after Holm correction (or falls below sampling resolution).
- **Ablation:** Compare seen-speaker test subset (424 samples) vs unseen-speaker test subset (speakers 4 & 5, 1,840 samples); compare online readout vs train-only Ridge probe on identical `stage8a` features.

---

## H5. Encoding Details — Direct Event-Driven Spikes & Conductance Scaling

- **Default choice:** Direct binned cochlear spikes (no rate-smoothing front-end), with per-synapse AMPA conductance scaled once as `g_bar_total / F` (`F = fan_in_per_dendrite`).
- **Justification:**
  - *Past-run evidence:* Commit `814c279` showed double-dividing or failing to normalize AMPA conductance by convergence distorts dendritic voltage regimes.
  - *Direct biological evidence:* Cramer et al. 2022 showed count-only SVMs achieve only `56.0 ± 0.4%` (linear) and `60.0 ± 0.3%` (RBF) on SHD, whereas temporal models reach `89–92%`. Empirical inspection shows `0.0000` bin collision rate at `dt <= 1.0 ms`.
  - *Engineering extrapolation:* Scaling conductance by `1 / F` keeps total dendritic current in the biophysical operating range when fan-in grows from 1 (Phase 5) to 32 (Phase 6).
- **Confirmation / refutation:** Confirmed if direct spikes significantly outperform time-shuffled spike controls (same per-channel spike counts, randomized spike times) on both S3/S8a decodability and S9 online accuracy. Refuted if time-shuffled controls match intact spikes.
- **Ablation:** Intact spike times vs time-shuffled control (preserving exact per-channel spike counts).

---

## H6. Trial Duration and Simulation Time Step

- **Default choice:** `DURATION_MS = 1000.0 ms`, `DT_MS = 1.0 ms` (`1000` steps/trial) for SHD development sweeps, with `DT_MS = 0.5 ms` (`2000` steps/trial) as a preregistered timing-precision ablation.
- **Justification:**
  - *Past-run evidence:* Phase 5 used `DURATION_MS = 80.0 ms, DT_MS = 0.5 ms` (160 steps). Extending to 1000 ms at `dt = 0.5 ms` is 12.5× more steps; `dt = 1.0 ms` cuts wall-clock compute by 2× while preserving `0.0000` bin collision rate in SHD.
  - *Direct biological evidence:* Spoken words unfold over `~0.3–1.1 s` (empirical SHD: p50 = `0.705 s`, p95 = `0.958 s` train, p99 = `0.999 s` test), requiring cortical-scale integration windows (Murray et al. 2014, doi:10.1038/nn.3862; Hasson et al. 2008, doi:10.1523/JNEUROSCI.5487-07.2008; Ding et al. 2016). Published dendritic SNN benchmarks on SHD also use `dt = 1.0 ms` (Zheng et al. 2024).
  - *Engineering extrapolation:* Truncating/padding at 1000 ms covers >95% of training samples and 99% of test samples without wasting compute on long silent tails.
- **Confirmation / refutation:** Confirmed if `dt = 1.0 ms` matches `dt = 0.5 ms` within sampling resolution on S3/S8a/S9 accuracy at ~2× lower runtime. Refuted if `dt = 0.5 ms` yields a Holm-significant accuracy gain.
- **Ablation:** `dt = 1.0 ms` vs `dt = 0.5 ms` on matched seeds; `T = 1000 ms` vs `T = 1200 ms`.

---

## Seed Allocation & Preregistered Controls

- **Fresh development seed range:** `61001–61100` (verified unused in repo and WP0 folders, including derived `SeedBundle` offsets `+10000` and `+20000`).
- **Initial smoke & dev cohort:** Smoke check on `61001` (subset); initial development cohort on `61001–61005` (5 seeds), expandable to `61001–61010` (primary) and `61011–61020` (replication).
- **Locked seeds untouched:** Confirmation seeds `901–910` remain strictly locked.
- **Validation split discipline:** SHD has no official validation split. Hold out 2 training speakers (speakers `3` and `6`, 1,169 samples = 14.3% of train) as a speaker-independent validation set for hyperparameter/ablation selection. Never select hyperparameters on the SHD test set.

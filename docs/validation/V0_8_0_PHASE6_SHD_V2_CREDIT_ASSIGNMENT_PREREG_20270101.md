# Phase 6 SHD v2 — Biological Credit-Assignment Preregistration (D1 Dendritic Error & Burst-Dependent Plasticity, 2027-01-01)

**Status:** Preregistered BEFORE launching any training on fresh seed block `64001+`. All changes are strictly opt-in under `src/unified_neuron_synapse/experimental/`. Core `UnifiedNeuronV1`, legacy `phase6_shd.py`, default engine, gates, thresholds, locked confirmation seeds `901–910`, reserved seeds `61006–61010`, and consumed dev seeds `62001–62013` remain strictly untouched. CPU `float64` and the implicit Backward Euler Schur-complement solver with loud OOB/non-finite guard are enforced on every arm. Zero dopamine, norepinephrine, attention, or importance scalars appear anywhere in code.

Companion literature foundation: `docs/research/BIOLOGICAL_CREDIT_ASSIGNMENT_20270101.md`.

---

## 1. Scientific Objective & Separation of Observation, Interpretation, and Hypothesis

- **Observation (code & prior benchmark):** UAN v2 (`Step4_AdEx_RecPV_NMDA_DivNorm_Eprop`) achieved `65.39% ± 1.42%` on the `600 tr / 600 te`, 12-epoch SHD development benchmark (`62001–62003`, Ledger Entry 74) using local e-prop eligibility traces (`tau_e = 200 ms`) and per-neuron symmetric readout-weight feedback. All four dendrites (`dend_0..dend_3`) are currently symmetric basal siblings around the soma, with no segregated apical feedback compartment and no burst-dependent plasticity rule.
- **Observation (neuroscience):** Direct *in vivo* recordings show vectorized, neuron-specific instructive signals in cortical layer-5 apical dendrites whose perturbation disrupts learning (Francioni et al. 2026, *Nature* 652:1254–1263, doi:10.1038/s41586-026-10190-7). Cortical pyramidal neurons electrotonically segregate basal sensory inputs from distal apical feedback, and coincident back-propagating somatic spikes with apical depolarization trigger high-frequency bursts (BAC firing; Larkum et al. 1999, *Nature* 398:338–341).
- **Interpretation:** Segregated dendritic feedback (Urbanczik & Senn 2014; Guerguiev et al. 2017; Sacramento et al. 2018) and burst-dependent plasticity / multiplexing (Naud & Sprekeler 2018; Payeur et al. 2021) are the two highest-ranked biological credit-assignment mechanisms compatible with UAN's existing multi-compartment AdEx + NMDA + PV microcircuit.
- **Hypotheses (to be tested against the preregistered Anchor and controls):**
  - **H1 (Dendritic segregation — Test D1):** Repurposing one existing dendrite branch (`dend_3`) as an electrotonically attenuated feedback compartment with local dendritic-vs-predicted-somatic voltage error (`D1_DendriticError`) will exceed `Control_Frozen`, `Control_D1_ShuffledFeedback`, and `Control_SomaDelivered`, and will be directly compared against `Anchor_Eprop_Symmetric`.
  - **H2 (Neuron-specific targeting):** `D1_DendriticError` will outperform `Control_D1_ShuffledFeedback` (where the same feedback conductances are permuted across neurons), testing whether vectorized per-neuron targeting is causally necessary.
  - **H3 (Electrotonic compartment segregation):** `D1_DendriticError` (feedback onto attenuated `dend_3`) will differ from and be tested against `Control_SomaDelivered` (identical feedback conductance injected directly onto `soma`).
  - **H4 (Burst-dependent plasticity — Test B1):** Local Payeur-style burst-dependent plasticity `(b_i - p_bar_i * e_i) * elig_ij` (`Burst_Payeur`) will exceed `Control_Frozen` while maintaining sparse, non-pathological bursting, and will be tested against `Anchor_Eprop_Symmetric`.
  - **H5 (D1 + Burst synergy):** Combining apical feedback segregation with BAC-driven burst plasticity (`D1_Burst_Combined`) will be tested against `Anchor_Eprop_Symmetric`, `D1_DendriticError`, and `Burst_Payeur`.
  - **H6 (Weight-transport control):** `Control_Eprop_RandomFA` (fixed random feedback alignment, Lillicrap et al. 2016) will be compared against `Anchor_Eprop_Symmetric` to quantify the contribution of symmetric readout-weight feedback.

---

## 2. Anchor Selection Rule

- **Anchor definition:** Built from the shared canonical definition `make_shd_v2_benchmark_best_arm_config` (`SHD_V2_BENCHMARK_BEST_ARM_NAME = "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop"`).
- **Refinement-winner rule:** If an opt-in refinement arm from the concurrent `62009–62013` refinement run beats `65.39%` with Holm-Bonferroni significance (`p_holm < 0.05`), that winning profile (`ref_a`, `ref_b`, or `ref_ab`) becomes the Anchor via `--anchor-profile <winner>`. Otherwise, `--anchor-profile benchmark_best` (the `65.39%` benchmark best arm) is the Anchor.
- Every experimental and control arm differs from the chosen Anchor **only** in its own preregistered fields, enforced by unit tests (`test_credit_arm_configs_field_by_field_isolation`) and runtime config verification inside the worker and merger.

---

## 3. Experimental Arms & Biologically Derived Parameters

All 8 arms use the same `UnifiedNeuronV1` star topology (no new neuron category), implicit Backward Euler Schur-complement solver, loud OOB/non-finite guard (`[-120, +80] mV`), 64 E + 16 PV microcircuit, NMDA (`8 nS, tau 60 ms`), divisive normalization, and strictly spike-only 5-window readout (`12,820` readout params, counted separately).

| # | Arm Name | Role | Differs from Anchor in | Stored Params (Readout / Synaptic) |
|---|---|---|---|---|
| 1 | `Anchor_Eprop_Symmetric` | Anchor | None (bit-identical when flags off) | 21,630 (12,820 / 8,810) |
| 2 | `Control_Frozen` | Reservoir-only control | `credit_mode="frozen"`, `eta_syn=0.0` | 21,630 (12,820 / 8,810 frozen) |
| 3 | `Control_Eprop_RandomFA` | Weight-transport control | `credit_mode="eprop_random_fa"` | 21,630 (12,820 / 8,810) |
| 4 | `Control_D1_ShuffledFeedback` | Vectorized-targeting control | `D1_PARAMS` + `feedback_shuffle=True` | 19,582 (12,820 / 6,762) |
| 5 | `Control_SomaDelivered` | Segregation-location control | `D1_PARAMS` + `feedback_target="soma"` | 21,630 (12,820 / 8,810) |
| 6 | `D1_DendriticError` | Test D1 (apical feedback) | `D1_PARAMS` | 19,582 (12,820 / 6,762) |
| 7 | `Burst_Payeur` | Test B1 (burst plasticity) | `BURST_PARAMS` | 21,630 (12,820 / 8,810) |
| 8 | `D1_Burst_Combined` | Combined D1 + BAC burst | `D1_PARAMS` + `BURST_PARAMS` | 19,582 (12,820 / 6,762) |

*Note on parameter count:* Repurposing `dend_3` as the feedback-only compartment removes its `64 × 32 = 2,048` feedforward cochlear synapses (`6,144` active basal input synapses instead of `8,192`), so `D1_DendriticError`, `Control_D1_ShuffledFeedback`, and `D1_Burst_Combined` have **fewer** trainable parameters than the Anchor (`19,582` vs `21,630`), preventing any parameter-count advantage. No arm is redundant: each isolates a distinct scientific control.

### Biologically Derived Parameters & Citations

| Parameter | Value | Biological Observation / Literature Range | Citation | Justification / Hypothesis |
|---|---|---|---|---|
| `apical_axial_scale` | `0.20` (`1.2 nS` vs `6.0 nS` basal) | Distal apical tuft is strongly attenuated vs proximal basal dendrites (~10–25% coupling in segregated-dendrite models) | Larkum et al. 1999 (*Nature* 398:338); Guerguiev et al. 2017 (*eLife* 6:e22901); Sacramento et al. 2018 (arXiv:1810.11393) | Weak enough to avoid hijacking forward spiking, strong enough for electrotonic coupling in the implicit Schur solver |
| `fb_delay_ms` | `5.0 ms` | Cortical inter-areal feedback conduction latency ~5–15 ms | Schmolesky et al. 1998 (*J. Neurophysiol.* 79:3272); Bullier 2001 (*Brain Res. Rev.* 36:96) | Lower end of literature range so feedback acts promptly within 200 ms SHD windows |
| `tau_fb_ms` | `20.0 ms` | Layer-1 feedback AMPA+NMDA EPSP decay ~15–30 ms | Larkum et al. 1999; Doron et al. 2020 (*Science* 370:eaaz3136) | Midpoint of cortical L1 feedback integration range |
| `fb_gain_nS` | `4.0 nS` | Physiological apical feedback conductances produce ~5–20 mV deflections without depolarization block | Francioni et al. 2026 (*Nature* 652:1254) | Bounded via `tanh` drive inside `[0, 4.0] nS` with physiological reversals `E_exc=0 mV`, `E_inh=-75 mV` |
| `dend_error_v_scale_mV` | `10.0 mV` | Dendritic plasticity scales over ~5–15 mV dendritic voltage deflections | Urbanczik & Senn 2014 (*Neuron* 81:521) | Midpoint of range for smooth `tanh((V_apical - V_pred)/10 mV)` local error |
| `burst_isi_ms` | `16.0 ms` | Cortical pyramidal intra-burst ISI <= 10–20 ms (>= 50–100 Hz) | Larkum et al. 1999; Naud & Sprekeler 2018 (*PNAS* 115:E6329); Payeur et al. 2021 (*Nat. Neurosci.* 24:1010) | Midpoint of 10–20 ms window; well above `t_ref_ms = 2.0 ms` |
| `tau_bac_ms` | `10.0 ms` | BAC firing back-propagating spike + apical coincidence window ~5–15 ms | Larkum et al. 1999 (*Nature* 398:338) | Midpoint of BAC coincidence window; gated strictly on event spikes to prevent runaway loops |
| `bac_gain_nS` | `18.0 nS` | Somatic/AIS burst-recruitment inward conductance (`E_rev = 0 mV`) | Larkum et al. 1999; calibrated via wiring audit | Conductance-based so membrane voltage stays bounded below `0 mV`; verified against runaway bursting |
| `burst_p_init` / `burst_baseline_alpha` | `0.20` / `0.05` | Sparse cortical bursts occur at ~10–30% burst fraction | Naud & Sprekeler 2018; Payeur et al. 2021 | Neuron-local EMA tracks baseline burst probability `p_bar_i` so `(b_i - p_bar_i * e_i)` is zero-mean at baseline |

---

## 4. Dataset, Seeds, Metrics & Statistical Plan

- **Dataset & budget:** Spiking Heidelberg Digits (SHD), `600 tr / 600 te` development subset, `12 epochs`, `batch_size = 32`, `dt = 1.0 ms`, `T = 1000 ms`, CPU `float64`.
- **Fresh seed block:** `64001, 64002, 64003, 64004, 64005` (`n = 5` paired seeds). Verified unused across the entire repository (`docs/`, `src/`, `scripts/`, `tests/`, and `SCIENTIFIC_RESULTS_LEDGER.md`). Worker refuses any seed `< 64001` or in `901–910`, `61001–61019`, `62001–62013`.
- **Recorded metrics per seed & arm:**
  - `test_acc` (primary), `unseen_speaker_acc`, `cross_language_error_frac`
  - `test_acc_spikes_zeroed` (must equal exact `1/20 = 0.0500` on every arm)
  - `mean_output_spikes`, `silent_trial_rate`
  - `w_in_mean_abs_dw`, `w_in_max_abs_dw`, `w_in_frac_zero_dw`, `w_ee_mean_abs_dw`
  - `oob_events`, `nonfinite_events` (must be `0`)
  - Burst arms additionally record `mean_burst_fraction`, `pathological_burst_fraction` (runs of >= 5 consecutive burst spikes), and `mean_event_spikes`.
- **Statistical analysis:** Two-sided paired `t`-tests with **seeds as the unit of analysis** and **Holm-Bonferroni correction** across the 11 preregistered paired contrasts:
  1. `D1_DendriticError` vs `Anchor_Eprop_Symmetric`
  2. `D1_DendriticError` vs `Control_D1_ShuffledFeedback`
  3. `D1_DendriticError` vs `Control_SomaDelivered`
  4. `D1_DendriticError` vs `Control_Frozen`
  5. `Burst_Payeur` vs `Anchor_Eprop_Symmetric`
  6. `Burst_Payeur` vs `Control_Frozen`
  7. `D1_Burst_Combined` vs `Anchor_Eprop_Symmetric`
  8. `D1_Burst_Combined` vs `D1_DendriticError`
  9. `D1_Burst_Combined` vs `Burst_Payeur`
  10. `Control_Eprop_RandomFA` vs `Anchor_Eprop_Symmetric`
  11. `Anchor_Eprop_Symmetric` vs `Control_Frozen`
- **No gate or threshold changes:** Existing project gates and thresholds are untouched; results are reported as observed means, 95% CIs, and Holm-adjusted `p`-values for Damian's decision.

---

## 5. Smoke Run, Wiring Audit & Runtime / RAM Estimate

*(Populated from the `40/40`, 1-epoch, 1-thread smoke run on seed `64000` and the wiring audit — see below.)*

### 5.1 Tiny Real-SHD Smoke Run (Seed `64000` — **CONSUMED**, 40 train / 40 test, 1 epoch, 1 thread)

> **Seed registry note:** Seed `64000` is **consumed** by the smoke run and wiring audit and must never be reused for evaluation. The 5 preregistered production seeds `64001–64005` remain completely unused and untouched.

- **Wall time (all 8 arms, 1 thread):** `499.18 s` (~60–64 s per arm)
- **Peak RSS (1 worker process):** `1,238.4 MB` (~1.24 GB/worker)
- **OOB / non-finite counts:** `0 / 0` across all 8 arms
- **Readout spike-zeroing causality check (`test_acc_spikes_zeroed`):** `0.0500` exact (1/20 chance) across all 8 arms
- **Off-switch bit-identity:** verified by `test_off_switch_bit_identical` (weights, spikes, voltages, logits bit-identical when new flags are off; `StarDendriteFeedbackNeuron` bit-identical to `UnifiedNeuronV1` at `apical_axial_scale=1.0`).

| Arm | Smoke Test Acc (40/40, 1 ep) | Spikes/sample | Silent frac | `mean|dw_in|` | `mean|dw_ee|` | Burst frac (test) | Pathological | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Anchor_Eprop_Symmetric` | 0.1250 | 16.3 | 0.075 | 0.04841 | 0.03517 | — | — | 60.2 |
| `Control_Frozen` | 0.0750 | 17.0 | 0.075 | 0.00000 | 0.00000 | — | — | 59.8 |
| `Control_Eprop_RandomFA` | 0.0750 | 17.9 | 0.050 | 0.04823 | 0.03221 | — | — | 61.3 |
| `Control_D1_ShuffledFeedback` | 0.0500 | 12.7 | 0.050 | 0.08467 | 0.04667 | — | — | 63.9 |
| `Control_SomaDelivered` | 0.1000 | 12.4 | 0.125 | 0.07607 | 0.05034 | — | — | 59.6 |
| `D1_DendriticError` | 0.0500 | 12.9 | 0.050 | 0.08449 | 0.04697 | — | — | 63.9 |
| `Burst_Payeur` | 0.1000 | 17.1 | 0.050 | 0.03864 | 0.01820 | 12.90% | 0.00% | 62.1 |
| `D1_Burst_Combined` | 0.0750 | 11.4 | 0.075 | 0.03885 | 0.01659 | 4.37% | 0.00% | 63.8 |

### 5.2 Wiring Audit Results (Real SHD `16/16`, `N=64`, `T=1000 ms`, seed `64000`, plus 11 `pytest` checks)

**Two real bugs caught and fixed by the Wiring Audit:**
1. **Check 7 (PyTorch view aliasing):** `test_wiring_audit_7` detected that `fb_delay_ms` was initially a dead parameter (`w_diff=0.0`) because `L_del = fb_buf[fb_idx]` returned a view overwritten in-place by `fb_buf[fb_idx] = L_now`. Fixed via `L_del = fb_buf[fb_idx].clone()`.
2. **Check 8 (AMPA vs GABA_A 7:1 driving-force DC bias & passive `v_pred` lag):** Comparing `D1_DendriticError` vs `Control_D1_ShuffledFeedback` revealed that equal AMPA/GABA_A feedback conductance produced a 94% positive DC bias (`cos(dw_true, dw_shuf) = 0.918`) because `E_AMPA - V ≈ +70 mV` vs `V - E_GABA_A ≈ 10 mV`. Fixed from first principles (Ohm's law local voltage-matched push-pull E/I balance `(E_AMPA - v_pred) / (v_pred - E_GABA_A)` + exact Backward-Euler `v_pred`), dropping `cos(dw_true, dw_shuf)` from `0.918 -> 0.222` and `cos(dw_true, dw_flip)` from `0.911 -> 0.282`. All 12 tests in `tests/test_phase6_shd_v2_credit.py` now pass.

| # | Audit Check | Status | Measured Values (Real SHD `16/16`, `N=64`, `T=1000 ms`, seed `64000`) |
|---|---|---|---|
| 1 | Feedback reaches `dend_3` in D1 & absent on soma; reversed in `Control_SomaDelivered` | **PASS** | `D1_DendriticError`: `fb_g_apical=0.2966 nS`, `fb_g_soma=0.0000 nS`, `apical_v_err=3.759 mV`, `soma_v_err=0.000 mV`. `Control_SomaDelivered`: `fb_g_apical=0.0000 nS`, `fb_g_soma=0.2982 nS`, `apical_v_err=0.000 mV`, `soma_v_err=0.634 mV`. `Anchor`: all `0.0000`. |
| 2 | Dendrite-vs-soma/AIS error nonzero, drives `|dw_in|` & `|dw_ee|`, differs from e-prop | **PASS** | `D1`: `teach_abs=0.2955`, `mean|dw_in|=0.05573`, `mean|dw_ee|=0.03062` vs `Anchor`: `mean|dw_in|=0.03974`, `mean|dw_ee|=0.02656`, `max|w_D1 - w_Anchor|=0.12008`. |
| 3 | Burst detector fires at plausible rate & BAC gate changes plasticity | **PASS** | `Burst_Payeur`: `28` bursts / `182` events (`13.3%`), BAC ON vs OFF: `28` vs `19` bursts, `max|w_on - w_off|=0.12008`. `D1_Burst_Combined`: `48` bursts / `114` events (`29.6%`), BAC ON vs OFF: `48` vs `0` bursts, `max|w_on - w_off|=0.12007`. |
| 4 | Every ON arm differs from Anchor; shuffled & random FA differ from true feedback | **PASS** | vs Anchor `max|dw|` / `max|dlogit|`: `RandomFA 0.12008 / 0.09843`, `SomaDelivered 0.12007 / 0.10773`, `D1 0.12008 / 0.15984`, `Burst 0.12008 / 0.09822`, `Combined 0.12005 / 0.18426`. vs D1: `Shuffled 0.11916 / 0.04864`, `SomaDelivered 0.12008 / 0.15209`, `Combined 0.12004 / 0.10095`. |
| 5 | Mid-run ablation (zeroing new bio signal at `t >= 250 ms`, mid-digit) changes outcome | **PASS** | `D1`: `max|dw|=0.12007`, `max|dlogit|=0.08462`; `Burst`: `max|dw|=0.11339`, `max|dlogit|=0.05963`; `Combined`: `max|dw|=0.12003`, `max|dlogit|=0.06206`. |
| 6 | Saved config matches spec field-by-field & worker logs/asserts resolved config at runtime | **PASS** | `test_wiring_audit_6_config_exact_diff_and_worker_assert` passes; worker calls `assert_arm_config_matches_spec()` before every arm and logs exact resolved diffs from anchor. |
| 7 | Static + dynamic disconnection audit (no unread flags, no dead solver knobs) | **PASS** | All 15 new `Phase6SHDV2Config` fields referenced in solver/network; every D1 & Burst parameter (`apical_axial_scale`, `fb_gain_nS`, `fb_delay_ms`, `tau_fb_ms`, `dend_error_v_scale_mV`, `burst_isi_ms`, `tau_bac_ms`, `bac_gain_nS`, `burst_p_init`, `burst_baseline_alpha`) verified causally active by perturbation. |
| 8 | Feedback content & label causality (true vs shuffled vs label-flipped, E/I balance) | **PASS** | (a) `L_true` vs `L_shuf`: `cos=0.0103`, `max|diff|=0.1056`, `1/64` fixed pts. (b) `corr(dw_t, L_t)=+0.468`, `corr(dw_s, L_s)=+0.520` vs `corr(dw_s, L_t)=-0.009`, `corr(dw_f, L_f)=+0.693`. (c) `dw_true` vs `dw_shuf`: `w_in cos=0.222`, `w_ee cos=0.174`, `max=0.0600`. (d) `dw_true` vs `dw_flip`: `w_in cos=0.282`, `w_ee cos=0.138`, `max=0.0600`. |

### 5.3 Full 5-Seed Runtime & RAM Estimate (NOT YET LAUNCHED)

- **RAM:** `~1.24 GB/worker`. Running **3 workers × 4 threads** (matching current refinement layout) uses `~3.7 GB` total RAM (well within the 13.5–20+ GB available after the refinement workers finish).
- **Runtime:** Full SHD (`8,156` train / `2,264` test, 2 epochs) is ~`350×` the smoke sample-epochs, with ~`2.5–3×` speedup from 4 threads + batch size 32 -> estimated `~45–55 min/arm`, `~6.5 hr/seed` (8 arms), and **`~13–14 hr` wall time** for all 5 seeds (`64001–64005`) across 3 parallel workers (2 seeds + 2 seeds + 1 seed).
- **Wait until current refinement workers finish**, then pick `--anchor-profile` (`benchmark_best` or winning refinement profile `ref_a` / `ref_b` / `ref_ab`) and launch in **PowerShell 7**:

```powershell
# Run from the repository root in PowerShell 7:
$profile = "benchmark_best" # or ref_a / ref_b / ref_ab once refinement finishes
Start-Process pwsh -ArgumentList "-NoExit","-Command","python scripts/run_v080_phase6_shd_v2_credit_worker.py --seeds 64001,64002 --anchor-profile $profile --threads 4"
Start-Process pwsh -ArgumentList "-NoExit","-Command","python scripts/run_v080_phase6_shd_v2_credit_worker.py --seeds 64003,64004 --anchor-profile $profile --threads 4"
Start-Process pwsh -ArgumentList "-NoExit","-Command","python scripts/run_v080_phase6_shd_v2_credit_worker.py --seeds 64005 --anchor-profile $profile --threads 4"
Start-Process pwsh -ArgumentList "-NoExit","-Command","python scripts/watch_and_merge_v2_credit.py --seeds 64001,64002,64003,64004,64005 --anchor-profile $profile"
```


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
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python314\python.exe"
$profile = "benchmark_best" # or ref_a / ref_b / ref_ab once refinement finishes
$root = (Get-Location).Path
$logDir = Join-Path (Split-Path $root -Parent) "_phase6_shd_v2_credit_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Start-Process -FilePath $python -ArgumentList @("-u", "scripts/run_v080_phase6_shd_v2_credit_worker.py", "--seeds", "64001,64002", "--anchor-profile", $profile, "--threads", "4") -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir "worker1.out.log") -RedirectStandardError (Join-Path $logDir "worker1.err.log")
Start-Process -FilePath $python -ArgumentList @("-u", "scripts/run_v080_phase6_shd_v2_credit_worker.py", "--seeds", "64003,64004", "--anchor-profile", $profile, "--threads", "4") -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir "worker2.out.log") -RedirectStandardError (Join-Path $logDir "worker2.err.log")
Start-Process -FilePath $python -ArgumentList @("-u", "scripts/run_v080_phase6_shd_v2_credit_worker.py", "--seeds", "64005", "--anchor-profile", $profile, "--threads", "4") -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir "worker3.out.log") -RedirectStandardError (Join-Path $logDir "worker3.err.log")
Start-Process -FilePath $python -ArgumentList @("-u", "scripts/watch_and_merge_v2_credit.py", "--seeds", "64001,64002,64003,64004,64005", "--anchor-profile", $profile) -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir "merger.out.log") -RedirectStandardError (Join-Path $logDir "merger.err.log")
```


---

## Amendment 2027-01-01 — Matched soma-delivered feedback control

This amendment was made before any full training on seeds `64001–64005`. No hypotheses, gates, thresholds, or statistical contrasts were changed.

### Confound and fix

Before this amendment, `use_apical_segregation` required `feedback_target == "apical"`. `Control_SomaDelivered` therefore differed from `D1_DendriticError` in injection site and in three additional ways, contrary to the H3 description of identical feedback conductance. Now every arm with `dendritic_error_enabled=True` uses the same segregated `dend_3`, the same basal scaling and axial coupling, and the same teaching-signal computation. `feedback_target` only selects where the excitatory and inhibitory feedback conductances are injected.

| Property (full-size network, initialization seed 707) | D1 (before and after) | Soma control before | Soma control after |
|---|---|---|---|
| Apical segregation; basal dendrites `K_basal` | On; 3 | Off; 4 | On; 3 |
| Nonzero feedforward synapses on `dend_3` | 0 | 2,048 | 0 |
| Active input synapses; total stored trainable parameters | 6,144; 19,574 | 8,192; 21,622 | 6,144; 19,574 |
| Per-synapse input AMPA / NMDA conductance (nS) | 2.0 / 0.3333 | 1.5 / 0.25 | 2.0 / 0.3333 |
| E→E distribution and `dend_3` masking | Basal `dend_0..2`; masked | All 4 dendrites | Basal `dend_0..2`; masked |
| Effective axial coupling of `dend_3` | 0.20 | 1.0 | 0.20 |
| Teaching signal | `tanh((V_dend3 - V_pred) / 10 mV)` | Soma vs. basal-mean error | `tanh((V_dend3 - V_pred) / 10 mV)` |
| Feedback injection site | `dend_3` | Soma | Soma |

The recurrent synapse count varies slightly with the initialization seed; the two arms now differ by exactly the feedback injection site, whereas previously the soma control also had 2,048 additional input synapses. This supersedes row 5 of the arm table: `Control_SomaDelivered` now has the same parameter count as `D1_DendriticError`. The soma-control smoke and audit results in Section 5 are historical measurements of the confounded control.

### Why the same teaching signal was retained, and its limitation

D1's teaching signal is defined at `dend_3`. That branch is passive: its voltage follows the soma, and the predictor models that passive response. Consequently, feedback injected into the soma moves both the dendrite and its prediction and largely cancels out of the difference. Giving the soma control a separate somatic error calculation would make that arm learn from its feedback, but would reintroduce a second differing variable. The cleanest single-variable control keeps the identical calculation in both arms. H3 therefore tests whether feedback must arrive at the segregated apical compartment to generate D1's apical teaching signal; it does not test whether a separate error signal computed locally at the soma could support learning.

In the post-fix audit below, the soma control's mean absolute teaching signal was `0.00457`, comparable to `0.00465` with feedback disabled and far below D1's `0.48663`. Adam still produces full-size weight updates from these small residual errors, including when feedback is disabled (mean `|dw_in|` ≈ `0.03` in all three cases). The soma control should therefore be interpreted primarily as a control in which somatic feedback changes somatic activity but conveys little of the feedback content to the apical plasticity signal. Results should consider this limitation, alongside the frozen and shuffled controls.

### Post-fix wiring audit (synthetic data only)

Synthetic spikes, seed `707`, 4 training and 4 test samples, 16 excitatory neurons, 200 ms, one batch, single thread, below-normal priority. No new real-SHD seed was used; `64006` remains unused and `64000` remains consumed. Diagnostic shuffled, label-flipped, random-feedback, and zero-feedback variants were applied to copies of each arm.

| # | Check | Status | Result |
|---|---|---|---|
| 1 | Injection site | **PASS** | Mean feedback conductance, apical / soma (nS): D1 `1.5635 / 0`; soma control `0 / 1.6038`; anchor `0 / 0`. Actual solver inputs at the first delayed feedback step carry the same conductance to different compartments. |
| 2 | Error and weight updates | **PASS for D1; limited for soma control** | D1: apical error `6.267 mV`, teaching signal `0.4866`, mean `|dw_in| / |dw_ee| = 0.03000 / 0.01050`. Soma control: apical error `0.0457 mV`, teaching signal `0.00457`, mean `|dw_in| / |dw_ee| = 0.03000 / 0.00600`. Both differ from e-prop; the soma control's teaching signal is mostly residual (see above). |
| 3 | Burst detection and gate | **PASS on unaffected burst tests** | Burst-only and combined D1 burst arms are unchanged. Their existing test detects events and bursts and verifies that the BAC gate changes plasticity. All 23 tests in `tests/test_phase6_shd_v2.py` and `tests/test_phase6_shd_v2_credit.py` passed, including this test and the off-switch bit-identity test. In the separate synthetic audit above, the combined arm's BAC on/off weights were identical; the existing standard synthetic burst test is the one that verifies this gate. |
| 4 | Difference from anchor and controls | **PASS** | Maximum weight / test-logit differences vs anchor: D1 `0.0600 / 0.8732`; soma control `0.0600 / 0.8812`. Soma control vs D1: weight-update cosine `0.2344`, maximum weight difference `0.0600`, maximum logit difference `0.0530`. D1 vs shuffled: `0.0600 / 0.0698`; D1 vs random feedback: `0.0600 / 0.0728`. E-prop random-feedback control vs anchor: `0.0600 / 0.0445`. |
| 5 | Mid-run ablation at 100 ms | **PASS** | Maximum weight / logit differences: D1 `0.0600 / 0.0175`; soma control `0.0600 / 0.0584`. |
| 6 | Runtime configuration | **PASS after strengthening** | The worker previously logged configuration differences but asserted only the anchor against itself; the merger verified saved configurations at the end. The earlier reference to `test_wiring_audit_6_config_exact_diff_and_worker_assert` and `assert_arm_config_matches_spec()` was inaccurate. The worker now logs and asserts every field before and after each arm, records the resolved structure and implementation version, and rejects incompatible checkpoints. The merger also rejects results from the previous implementation. A new worker test verifies 32 full-size arm/profile combinations, rejects mismatches, and checks saved synthetic worker output. |
| 7 | Disconnection audit | **PASS** | Static search shows `feedback_target` is now used only for the injection site within the network. Perturbing `apical_axial_scale`, `fb_delay_ms`, `tau_fb_ms`, `fb_gain_nS`, and `dend_error_v_scale_mV` changed weights in both D1 and the soma control. For the soma control, changing `dend_error_v_scale_mV` to 2.0 changed the mean teaching signal from `0.004570` to `0.022771`, with a maximum weight change of only `0.000009`. |
| 8 | Feedback content and labels | **PASS for D1; soma control largely insensitive, as expected** | See details below. |

Check 8 details (actual feedback vectors recorded during the run):

- **(a)** Cosine between true and shuffled feedback: D1 `0.0174`, soma control `0.0175`; maximum absolute differences `0.5568` and `0.5537`.
- **(b)** Correlation across neurons between mean signed `dw_in` and assigned mean feedback: D1 true `+0.912`, D1 shuffled `+0.813` with its shuffled feedback (`-0.457` with true feedback); soma control true `+0.533`, soma control shuffled `-0.019` with its shuffled feedback (`+0.504` with true feedback). Correlation across all steps between the teaching signal and delayed feedback: D1 true `+0.635`, D1 shuffled `+0.634`; soma control true `+0.001`, soma control shuffled `-0.003`.
- **(c)** True vs shuffled `dw_in`: D1 cosine `-0.370`, maximum absolute difference `0.0600`; soma control cosine `0.828`, maximum absolute difference `0.0600`. True vs shuffled `dw_ee`: cosine D1 `-0.286`, soma control `0.756`.
- **(d)** Changing labels on identical inputs changed the feedback (cosine D1 `-0.269`, soma control `-0.277`). True vs changed-label `dw_in`: D1 cosine `0.844`, maximum absolute difference `0.0600`; soma control cosine `0.922`, maximum absolute difference `0.0600`. The corresponding `dw_ee` cosines were `0.429` and `0.756`.

The structural test `test_soma_control_matches_d1_structure_except_injection_site` checks all initial tensors for all four anchor profiles, masks, accounting, basal scaling, actual solver axial conductances, injection sites, and the teaching signal reconstructed at every time step. With feedback disabled, the two arms are bit-identical.

---

## Amendment 2027-01-01 — Burst detection, BAC drive, and training wiring telemetry

This amendment was made before any full training on seeds `64001–64005`. No hypotheses, project gates, statistical contrasts, or existing success thresholds were changed. The anchor profile for the credit run is `benchmark_best`, because the refinement round lost and Section 2 therefore retains the benchmark best arm. Use `--anchor-profile benchmark_best` for all workers and the merger.

### Root cause of the earlier synthetic finding

The earlier synthetic audit (seed `707`, 4 samples, 200 ms, 16 neurons) used independent input spikes with probability 0.08 per channel per ms. With BAC on/off, the legacy fraction of spikes classified as bursts was 88.05% / 87.97% for `Burst_Payeur` and 92.82% / 92.23% for `D1_Burst_Combined`. Maximum input-weight differences were 0.06 and approximately `2e-12`, respectively.

The configuration did propagate in both arms (`bac_gain_nS` 18 vs. 0). BAC conductance was nonzero only when enabled, and the spikes differed. In the combined arm, the input gradients before Adam differed (maximum difference 0.735), but none of the 512 gradient signs changed. The first Adam step is approximately proportional to the gradient sign, so it hid that difference in the resulting weights. The unit test used shorter, clustered synthetic input and did show a weight difference. The pipeline also discarded training-time wiring telemetry, so the saved results recorded only test-time burst statistics, when BAC is disabled.

### Evidence-derived criterion

- **Timing:** Naud & Sprekeler (2018), *PNAS* 115(27):E6329–E6338, doi:10.1073/pnas.1720995115, define bursts using interspike intervals smaller than 16 ms. Payeur et al. (2021), *Nature Neuroscience* 24:1010–1019, doi:10.1038/s41593-021-00857-x, use the same threshold of 16 ms (Methods, "Event and burst detection", in the open preprint doi:10.1101/2020.03.30.015511). The threshold therefore remains 16 ms, with the published strict inequality: ISI < 16 ms.
- **Events:** The first spike of a burst, or an isolated spike, is an event. Only the second spike of a burst marks one burst event for plasticity; later spikes in the same burst belong to that burst but do not generate additional burst learning signals (Payeur et al. 2021; Naud & Sprekeler 2018).
- **Expected burst probability:** F = number of burst events / number of events. Naud & Sprekeler (2018) report 10–30% in the quiet awake state in sensory cortex and other regions. Payeur et al. report in vivo values of 15–25%, while their simulated stationary burst probabilities were 10–50%. This biological reference range is checked by the new synthetic pipeline test; it is not a new gate for the credit experiment.
- De Kock & Sakmann (2008), *Journal of Physiology* 586:3353–3364, used a different, stricter criterion (≥100 Hz, ISI <10 ms) and reported that about 15% of action potentials occurred in high-frequency bursts. That is a fraction of spikes, not F, and is consistent with most cortical spikes being isolated.

### Past-run firing data

- Real-SHD smoke run, consumed seed `64000`: test legacy burst fraction was 12.90% for `Burst_Payeur` (17.05 spikes/sample) and 4.37% for `D1_Burst_Combined` (11.45 spikes/sample), with no pathological bursts. The upper bounds on event-based F are 2.20/14.85 = 14.81% and 0.50/10.95 = 4.57%. Thus the combined arm was below the biological reference range at evaluation in that one-epoch smoke run.
- Earlier real-SHD wiring audit, seed `64000`: `Burst_Payeur` had 28 burst spikes and 182 events; `D1_Burst_Combined` had 48 burst spikes and 114 events.
- The benchmark best model fired sparsely: 63.22–82.75 spikes per 64-neuron, 1000 ms trial across seeds `62001–62003` and `62009–62011` (about 1.0–1.3 Hz). The earlier dense synthetic input drove 16–23 Hz. Saved benchmark results do not contain individual spike times, so their interspike intervals cannot be reconstructed.

### Changes

1. The burst timer was one simulation step behind: a spike 8 ms after the previous spike saw a stored elapsed time of 7 ms. At 1 ms steps, the old detector counted intervals up to 17 ms as bursts. The detector now uses the actual elapsed time and ISI < 16 ms.
2. In both burst arms, burst plasticity and the running baseline `burst_p_bar` now count each burst once, at its second spike.
3. The combined arm previously converted apical voltage error into BAC drive using `dend_error_v_scale_mV = 10 mV`, D1's plasticity scale. On repeated synthetic training this produced increasingly frequent bursts: with full-size 64-neuron networks and synthetic SHD-like input, combined F rose from 50.0% to 93.55% over four epochs, while the same arm with BAC off remained at 0%. The combined BAC drive is now the positive apical deviation divided by the steady-state apical deviation produced by maximum excitatory feedback at rest, clipped to [0, 1]:
   `ΔV_max = fb_gain_nS / (g_leak_dend_nS + apical_axial_scale * g_axial_dend_soma_nS + fb_gain_nS) * (E_AMPA − E_leak)`.
   For the benchmark configuration, `ΔV_max ≈ 45.08 mV`. BAC still depends on the apical compartment and its feedback. No new parameter was added. D1's own plasticity signal is unchanged.
4. `train_eval_shd_v2` now returns per-epoch `training_bio_wiring` for biological credit arms, including BAC conductance, active batches, gradient magnitudes before optimization, and burst counts. The worker saves and logs this summary. New fields `training_burst_probability` and `mean_burst_probability` report F for training and testing. Existing `mean_burst_fraction` and `pathological_burst_fraction` retain their spike-based definitions, now using the corrected timer.
5. Worker and merger implementation identifier: `2027-01-01-payeur-burst-events`.

### Synthetic before/after audit

Fresh synthetic seed `731904`; 8 training samples, 8 neurons, 70 input channels, 1000 ms, two batches of 4, one epoch. The existing synthetic generator spreads its 65 input spikes over the full trial.

| Arm | Training F before | Training F after, BAC on | Training F after, BAC off | Legacy spike fraction before → after, BAC on | Max input-weight difference on/off before → after | Max recurrent-weight difference on/off before → after |
|---|---:|---:|---:|---:|---:|---:|
| `Burst_Payeur` | 8/60 = 13.33% | 8/60 = 13.33% | 5/60 = 8.33% | 14.49% → 13.04% | 0.10185 → 0.10185 | 0.05010 → 0.05010 |
| `D1_Burst_Combined` | 25/51 = 49.02% | 16/57 = 28.07% | 9/57 = 15.79% | 48.31% → 24.00% | 0.11765 → 0.11539 | 0.10020 → <0.000001 |

The new test `tests/test_phase6_shd_v2_bac_pipeline.py` runs both arms through `worker.run_seed` → `train_eval_shd_v2` → saved JSON, with BAC on and off. It independently reconstructs bursts from solver spikes and checks saved configuration, BAC conductance, pre-optimizer gradients, final input weights, and training F in 10–30%. Test data use synthetic seed `842917`.

Limitations: Adam is unchanged, so a particular single batch can still produce nearly identical weights even when pre-optimizer gradients differ. In the pipeline test above, the combined arm's input weights differed by 0.11839, but its recurrent weights differed by only `2.96e-7`; after three epochs in a separate synthetic run, the recurrent-weight difference was larger. Burst probability also rose over repeated epochs on the small synthetic datasets, reaching 43.33% in the third epoch for the corrected combined arm. Input and evaluation on very sparse full-size synthetic data produced few bursts in both arms. These synthetic checks establish wiring activity, not accuracy on real SHD. The saved per-epoch telemetry will show whether bursting remains within the biological range during the credit run.

### Wiring-audit rerun

Existing credit-assignment and SHD v2 tests were rerun on fresh synthetic seeds `853102–853111` through a temporary in-memory remapping; the committed existing tests retain their original synthetic test seeds for CI. 22 of 23 passed, covering off-switch identity, configuration isolation, feedback injection, dendritic error, burst detection, differences between arms, mid-run ablation, disconnection checks, soma-control structure, and worker configuration verification. Check 8 failed on fresh seed `853105`: D1 DC ratio was 0.457 against the existing test assertion <0.45. The previous implementation gives exactly the same values on that seed (DC ratio 0.45703; cosine with shuffled feedback 0.13672; cosine with flipped labels 0.02995). The assertion was not changed.

A separate before/after comparison showed bit-identical weights and logits for the anchor, frozen control, random-feedback control, shuffled D1 control, soma control, and D1. In both corrected burst arms, mid-run ablation, label changes, and changes to `tau_bac_ms`, `burst_isi_ms`, and `burst_p_init` changed gradients and weights.

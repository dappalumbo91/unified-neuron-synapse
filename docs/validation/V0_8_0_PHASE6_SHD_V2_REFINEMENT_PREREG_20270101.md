# Phase 6 SHD v2 — Powered Head-to-Head & Refinement Preregistration (2027-01-01)

**Status:** Preregistered BEFORE running seeds `62004–62008`. All changes are strictly opt-in; default engine, legacy `phase6_shd.py`, gates, thresholds, and locked evaluation seeds `901–910` (plus reserved `61006–61010`) remain untouched. CPU `float64` strictly enforced.

---

## 1. Power Calculation & Powered Head-to-Head Design

### Observed `n = 3` Effect (`62001–62003`, `600 tr / 600 te`, `12 epochs`, param-matched `~21.6k` params)
- Best UAN v2 arm (`Step4_AdEx_RecPV_NMDA_DivNorm_Eprop`): `[0.6700, 0.6433, 0.6483]`, mean `65.39% ± 1.42%`.
- Parameter-matched Transformer (BPTT, 12 ep): `[0.6183, 0.6250, 0.5900]`, mean `61.11% ± 1.86%`.
- Paired differences (UAN v2 − Transformer): `[+0.0517, +0.0183, +0.0583]`, mean `+4.28 pp`, paired SD `2.14 pp`, Cohen's `d_z = 1.994`, `p_raw = 0.074`.

### Exact Non-Central `t` Power Analysis (Two-Sided Paired `t`-Test)
| Total Paired Seeds `n` | Power at `d_z = 2.00` (`a = 0.05` / `0.025` / `0.0125`) | Power at Conservative `d_z = 1.50` (`a = 0.05` / `0.025` / `0.0125`) | Power at Conservative `d_z = 1.25` (`a = 0.05`) |
|---|---|---|---|
| `n = 5` | `0.907 / 0.778 / 0.604` | `0.711 / 0.530 / 0.360` | `0.562` |
| `n = 6` | `0.970 / 0.908 / 0.795` | `0.833 / 0.688 / 0.523` | `0.689` |
| `n = 7` | `0.991 / 0.966 / 0.909` | `0.908 / 0.806 / 0.668` | `0.786` |
| **`n = 8` (chosen)** | **`0.998 / 0.989 / 0.964`** | **`0.951 / 0.885 / 0.781`** | **`0.856`** |

- **Decision:** Add **5 fresh dev seeds (`62004, 62005, 62006, 62007, 62008`)** for the Anchor arm (`Step4_AdEx_RecPV_NMDA_DivNorm_Eprop`) and all 4 parameter-matched baselines (`Linear_Count`, `Linear_Timing`, `LSTM_ParamMatched`, `Transformer_ParamMatched`), yielding **`n = 8` total paired seeds (`62001–62008`)**.
- **Anti-peeking rule:** We preregister reporting **both** the fresh-only `n = 5` (`62004–62008`) paired contrasts and the combined `n = 8` (`62001–62008`) paired contrasts, with **seeds as the unit of analysis** and **Holm-Bonferroni correction** across the 4 baseline contrasts.
- **Baseline context rule (preventing overstatement):** Results will explicitly report both the parameter-matched `600 tr / 600 te, 12-epoch` baselines AND the earlier larger-budget old-architecture dev baselines (`1000 tr / 400 te, 25 epochs` on `61001–61005`, Ledger Entry 73: `Transformer 64.80%`, `LSTM 64.00%`).

---

## 2. Preregistered Refinements Derived From Observed Failure Data

Tested on **3 fresh dev seeds (`62004, 62005, 62006`)**, alone and combined, against the Anchor (`Step4_AdEx_RecPV_NMDA_DivNorm_Eprop`), preserving frozen-vs-learning (`RefAB_Combined_Frozen`, `eta = 0`) and spikes-zeroed controls (`test_acc_spikes_zeroed == 0.0500`) on every arm.

### Refinement A — Auditory-Cortex Short-Term Synaptic Depression (`RefA_AuditorySTD_Eprop`)
- **Failure trace:** On `62001–62003`, `63.75%` of remaining errors on the best arm were cross-language confusions (English vs German digits), whereas unseen-speaker generalization (`67.18%`) already exceeded overall accuracy (`65.39%`). Sustained vowel/spectral energy masks sharp consonant/phoneme-onset and syllable-transition boundaries.
- **Neuroscience basis & cited parameters:**
  - Tsodyks & Markram (1997), *PNAS* 94(2):719–723 (PMID 9012851) — dynamic depressing synapses emphasize temporal transients and firing-rate changes.
  - Abbott, Varela, Sen & Nelson (1997), *Science* 275(5297):220–224 (PMID 8985017) — synaptic depression as cortical gain control enhancing sensitivity to stimulus onsets/changes.
  - Wehr & Zador (2005), *Neuron* 47(3):437–445 (PMID 16055066) & Bayazitov et al. (2013), *J. Neurosci.* 33(44):17504–17513 — auditory cortex thalamocortical synapses exhibit strong short-term depression with release probability `U ≈ 0.45–0.60` and recovery `tau_d ≈ 400–600 ms`.
- **Minimalism / cell-type justification:** We test strong thalamocortical STD (`stp_u_baseline = 0.50`, `stp_tau_d_ms = 450.0 ms`, `stp_tau_f_ms = 20.0 ms` vs Anchor's `0.25 / 200 ms / 50 ms`) BEFORE adding a new SST interneuron population. Only if cross-language error fraction remains `> 0.55` after STD will SST dendritic targeting (Tremblay et al. 2016, PMID 27477017) be justified in a subsequent round.
- **Preregistered hypothesis:** `RefA_AuditorySTD_Eprop` reduces `cross_language_error_frac` and/or improves `test_acc` vs Anchor on `62004–62006`.

### Refinement B — Multiplicative Soft Weight Bounds + Homeostatic Synaptic Scaling (`RefB_SoftBounds_Homeostasis_Eprop`)
- **Failure trace:** On `62001–62003`, `w_in_max_abs_dw` reached `3.65–3.85` (approaching the hard `w_max = 4.0` clip) while `w_in_mean_abs_dw = 0.896`, showing a subset of input synapses saturating against the hard upper bound.
- **Neuroscience basis & cited parameters:**
  - van Rossum, Bi & Turrigiano (2000), *J. Neurosci.* 20(23):8812–8821 (PMID 11102489) — multiplicative soft bounds (`dw_+ ∝ (w_max - w)`, `dw_- ∝ (w - w_min)`) prevent bimodal hard-clip saturation and preserve a stable unimodal weight distribution.
  - Turrigiano et al. (1998), *Nature* 391:892–896 & Turrigiano (2008), *Cell* 135(3):422–435 (PMID 18984155) — multiplicative postsynaptic homeostatic synaptic scaling preserves relative synaptic weights while stabilizing each neuron's mean firing rate around its biological set point (`r_target = 1.0` spike/trial/neuron ≈ 1 Hz cortical mean rate, `eta_homeo = 0.01`).
- **Preregistered hypothesis:** `RefB_SoftBounds_Homeostasis_Eprop` eliminates hard upper-bound weight saturation (lower `w_in_max_abs_dw` with non-zero learning across synapses) and improves or stabilizes generalization vs Anchor on `62004–62006`.

### Combined & Controls
- `RefAB_Combined_Eprop`: Refinement A + Refinement B combined.
- `RefAB_Combined_Frozen`: Identical to `RefAB_Combined_Eprop` with `credit_mode = "frozen", eta_syn = 0.0` (verifies synaptic learning gain on the refined architecture).
- **Holm-Bonferroni correction** across the 3 refinement-vs-Anchor contrasts (`RefA vs Anchor`, `RefB vs Anchor`, `RefAB vs Anchor`) plus `RefAB_Eprop vs RefAB_Frozen`.

---

## 3. Compute & Safety Budget
- Host: `fsothub` (16 logical cores, 31.6 GB total RAM, 23.8 GB free RAM).
- Workers: 3 parallel Python processes at `torch.set_num_threads(4)` (12/16 cores used → **4 cores free**; ~2.5 GB/worker → **~16 GB RAM free**).
- Single final marker: `<work_dir>/_phase6_shd_v2/V0_8_0_PHASE6_SHD_V2_REFINEMENT_62004_62008.DONE`.


---

## Amendment 1 (2027-01-01, 10:48 AM ET): invalid first refinement run, consumed seeds, Anchor config fix

This amendment records a deviation. It does not change any gate, threshold, tolerance, hypothesis, correction procedure, or decision rule in sections 1-3. The original text above is preserved as preregistered.

### Deviation observed
- The refinement run launched at 9:13 AM ET on seeds 62004-62008. Its Anchor arm (Anchor_Step4_NMDA_DivNorm_Eprop) was intended to be the benchmark best arm Step4_AdEx_RecPV_NMDA_DivNorm_Eprop from seeds 62001-62003.
- The saved configs show it was not. The refinement worker built the Anchor from dataclass defaults plus explicit NMDA and readout values, and left out two settings the benchmark set explicitly. Field-by-field differences (benchmark best arm -> run Anchor):
  - adex_substeps: 4 -> 8 (default)
  - use_v061_gate_a_ais: true -> false (default; canonical AIS instead of the v0.6.1 K2 calibrated AIS)
  - g_bar_nmda_total_nS: 8.0 -> 10.0
  - tau_nmda_decay_ms: 60.0 -> 65.0
  - lr_readout: 0.01 -> 0.02
- g_bar_pve_total_nS was 14.0 in both, and stp_enabled was true in both, so neither caused the difference. The model code changes in the refinement commit are opt-in and inert when off: with the benchmark config, the new code reproduced the old code at 717b5d4 exactly.
- Cause: scripts/run_v080_phase6_shd_v2_refinement_worker.py defined its own Anchor kwargs instead of reusing the benchmark arm definition.

### Disposition of seeds
- Seeds 62004-62008 were used by the invalid run and are marked **consumed**. They are not rerun. The worker now refuses 62004-62008, the locked seeds 901-910, and the reserved seeds 61006-61010.
- Seeds 62001-62003 remain valid for the head-to-head.
- Fresh replacement seeds: **62009, 62010, 62011** run the full refinement matrix (Anchor, RefA, RefB, RefAB, RefAB frozen, plus baselines); **62012, 62013** run the Anchor plus baselines only (head-to-head).
- Powered head-to-head: combined n = 8 is 62001-62003 plus 62009-62013; fresh-only is 62009-62013. The refinement contrasts use 62009-62011.
- Note: 62009 is also the seed of a synthetic smoke dataset inside a unit test. That test does not use SHD data and does not evaluate the benchmark, so 62009 is used here as the parent-specified next block.
- The finished Anchor results on 62004-62006 are kept as a side finding only: docs/validation/V0_8_0_PHASE6_SHD_V2_ANCHOR_MISCONFIG_SIDE_FINDING_20270101.md. They are not part of the preregistered contrasts.

### Fix
- One shared definition, SHD_V2_BENCHMARK_ARM_SPECS and make_shd_v2_benchmark_best_arm_config in src/unified_neuron_synapse/experimental/phase6_shd_v2.py, now supplies the benchmark runner, the parallel seed worker, and the refinement worker. The shared specs were checked to be identical to the previous hardcoded benchmark specs.
- The Anchor is make_shd_v2_benchmark_best_arm_config(name="Anchor_Step4_NMDA_DivNorm_Eprop"). Each refinement arm is that config plus only its own preregistered change (RefA: STD parameters; RefB: soft bounds and homeostatic scaling; RefAB: both; RefAB frozen: both plus credit_mode frozen and eta_syn 0).
- The refinement worker now bins and stores inputs exactly as the benchmark seed worker does (clip to uint8). On these data the two methods were already identical because the largest bin count is 1.
- A test asserts field by field that the Anchor equals the benchmark best-arm config, with only the arm label "name" allowed to differ, and that each refinement arm differs from the Anchor only in its own fields.
- A tiny check (seed 62004, 40 train / 40 test, 1 epoch, 1 thread, CPU float64) found the fixed worker Anchor equal to the old code at 717b5d4 running the benchmark best-arm config on every reported metric, including mean output spikes 15.475 and the weight-change statistics.
- The merger (scripts/watch_and_merge_v2_refinement.py) now includes a seed in the head-to-head only if its Anchor or best-arm config equals the 62001 benchmark best-arm config field by field, ignoring the arm label and treating opt-in fields absent from older records as their defaults. Excluded seeds are listed in the merged output. Final marker: _phase6_shd_v2/V0_8_0_PHASE6_SHD_V2_REFINEMENT_62009_62013.DONE.

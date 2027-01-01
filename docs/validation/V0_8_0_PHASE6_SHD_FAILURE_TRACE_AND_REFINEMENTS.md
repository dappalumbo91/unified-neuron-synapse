# Phase 6 SHD Failure-Trace & Preregistered Refinements (v0.8.0-dev)

**Status:** Preregistered before any refinement code or evaluation run.
**Scope:** Development only (opt-in experimental module `src/unified_neuron_synapse/experimental/phase6_shd.py`). Existing v0.7.2 / Phase 5 defaults, Gates 1–6, thresholds, and locked confirmation seeds `901–910` remain strictly unchanged.
**Seed discipline:** Failure trace used fresh seed `61011` (zero mechanism changes). Refinement ablations use fresh seeds `61012–61014` (`61001–61005` running in overnight dev cohort; `61006–61010` reserved for dev-cohort extension; `901–910` locked).
**Claims boundary:** Track A (biological correspondence) and Track B (AI utility) are reported separately. Observations, interpretations, and hypotheses are kept strictly separate. Negative findings are preserved. No claims of biological fidelity or general capability.

---

## Part 1 — Failure-Trace Observations (Seed `61011`, Unmodified Network)

Artifact: `docs/validation/V0_8_0_PHASE6_SHD_FAILURE_TRACE_61011.json` (`cpu_float64`, `n_train=200`, `n_test=100`, 20 classes, 5.0% chance, 1 online epoch for UAN, 15 epochs BPTT for parameter-matched Transformer).

### 1.1 Overall & Confusion by Digit / Language
- **Observations:**
  - Parameter-matched Transformer (`23,348` params: `22,368` backbone + `980` readout): **45.0%** test accuracy.
  - UAN `minimal_na` (`23,572` params: `8,192` synaptic + `15,380` readout): **34.0%** test accuracy (English `42.0%`, German `26.0%`). Of `66` errors, `44` (`66.7%`) are cross-language and `22` (`33.3%`) are within-language; `15` errors (`22.7%` of all errors) are **same-digit cross-language cognates** (top confusions: `en_3 -> en_4` [4], `de_8 -> en_8` [4], `de_2 -> en_7` [3], `de_9 -> en_9` [3], `de_5 -> de_2` [3], `de_4 -> en_4` [3]).
  - UAN `adex` (`23,572` params): **35.0%** test accuracy (English `30.0%`, German `40.0%`). Of `65` errors, `50` (`76.9%`) are cross-language and `15` (`23.1%`) are within-language; `12` are same-digit cross-language (top confusions: `de_5 -> en_4` [5], `en_3 -> en_4` [4], `de_0 -> en_3` [4], `de_9 -> en_9` [4]).
- **Interpretation:** Acoustic cognates (*acht/eight*, *neun/nine*, *vier/four*) and cross-language confusions dominate errors; in `minimal_na`, the 16 pp English-over-German gap coincides with `31/47` silent trials occurring on German digits.

### 1.2 Per-Speaker Accuracy (Seen vs Unseen Speakers)
- **Observations:**
  - Unseen test speakers dominate the split: Speaker 4 (`n=45`: `minimal_na 37.8%`, `adex 33.3%`), Speaker 5 (`n=40`: `minimal_na 27.5%`, `adex 30.0%`), Speaker 3 (held-out val speaker, `n=3`: `minimal_na 66.7%`, `adex 100.0%`).
  - Seen speakers in test (`n=12` total across speakers 0, 1, 2, 8, 9): `minimal_na 33.3%` (`4/12`), `adex 41.7%` (`5/12`).

### 1.3 `minimal_na` Silent Trials (47/100 on Seed `61011`, 25/100 on Smoke `61001`)
- **Observations:**
  - Silent test trials (`n=47`) achieve **27.7%** accuracy vs **39.6%** on firing trials (`n=53`) — a **-12.0 pp** accuracy drop.
  - Silent trials have **HIGHER** input spike counts (`9,268.5` vs `7,325.9` spikes/trial) and **HIGHER** dendritic depolarization (`+29.47 mV` vs `+27.11 mV`), with comparable active channels (`561.9` vs `573.1`) and recording length (`715.7 ms` vs `694.9 ms`).
  - Silent trials reach `max_soma_depol = +42.11 mV` and `max_ais_v = -15.53 mV` (vs `-7.39 mV` on firing trials) without crossing the spike-detection threshold.
  - Across the 4 time windows (`0–250`, `250–500`, `500–750`, `750–1000 ms`), mean input spikes are `[4403.0, 3251.7, 552.8, 31.4]`, while mean `minimal_na` output spikes are **`[5.37, 0.03, 0.00, 0.00]`** — essentially zero firing after `250 ms` despite `3,252` input spikes arriving in `w1`.
  - Readout weight L2 energy on `spike_count` is only **6.1%** (`w0=5.51%`, `w1=0.16%`, `w2=0.40%`, `w3=0.00%`), compared to `soma_peak` (`55.2%`) and `dend_mean` (`38.7%`).
- **Interpretation:** Silent trials in `minimal_na` are **NOT** caused by weak input; they are caused by **Nav depolarization block** (`h_na -> 0`). Because the network currently has unopposed excitatory AMPA drive and zero GABAergic inhibition, dense speech onsets clamp `v_soma`/`v_ais` continuously depolarized, inactivating Na⁺ channels so the AIS cannot repolarize or fire during `w1–w3` (and on the densest 47% of trials, never crosses the spike peak at all).

### 1.4 `adex` Overfiring (186.8 spikes/trial on Seed `61011`, 191.8 on Smoke `61001`)
- **Observations:**
  - `mean_post_speech_output_spikes = 0.0` (`0.0%` of spikes occur after speech ends) — there is **no** background/spontaneous post-speech firing.
  - Output spikes by window are **`[171.38, 15.45, 0.00, 0.00]`** (`91.7%` of all spikes occur in `0–250 ms`, `max=295`, `p90=250.4`), followed by complete silence in `w2–w3`.
- **Interpretation:** Unopposed excitatory AMPA drive triggers an early high-frequency burst in `w0`, which accumulates large `w_adex` adaptation current and suppresses `w1–w3`.

### 1.5 Stage-by-Stage & Per-Window `dend -> soma -> ais` Loss
- **Observations:**
  - `minimal_na`: `S1=0.23, S2=0.25, S3=0.29, S4=0.24, S5=0.25, S6=0.16, S7=0.18, S8a=0.36, S8b=0.51, S9=0.34` (`dend->soma = +0.05`, `ais->spk_count = +0.09`). Per-window `S7` spike timing: `w0=0.16, w1=0.05, w2=0.05, w3=0.05` (chance after `w0`).
  - `adex`: `S1=0.23, S2=0.25, S3=0.23, S4=0.15, S5=0.14, S6=0.22, S7=0.28, S8a=0.46, S8b=0.54, S9=0.35` (`dend->soma = +0.08`, `dend->ais = +0.09`). Per-window `S7` spike timing: `w0=0.17, w1=0.17, w2=0.05, w3=0.05`.
- **Interpretation:** In `minimal_na`, the main drop occurs at `AIS -> spike` (`+0.09`) because depolarization block silences `w1–w3`. In `adex`, `dend -> soma` (`+0.08`) loses separability during the `w0` burst.

### 1.6 Readout Diagnostics (`S8a` vs `S8b` vs `S9`, Drift & Weight Usage)
- **Observations:**
  - Both modes show a large **`S8b -> S9` online readout underuse gap**: `minimal_na` `S8b=0.51` vs `S9=0.34` (`+0.17`), `adex` `S8b=0.54` vs `S9=0.35` (`+0.19`, and `S8a=0.46` already beats the `0.45` Transformer!).
  - On unseen speakers (3-decoder split): `minimal_na` `refit=0.523` vs `online=0.318` (`readout_underuse_gap = +0.205`); `adex` `frozen=0.500` vs `online=0.432` (`+0.068`).
  - Feature L2 norm shifts between seen and unseen test speakers: `minimal_na` `seen=18.99` vs `unseen=21.92` (`+15.4%`); `adex` `seen=20.98` vs `unseen=24.65` (`+17.5%`).
  - Readout weight energy concentrates in early windows: `w0 ~40.5%`, `w1 ~26.5%`, `w2 ~19.8%`, `w3 ~13.0%`.

### 1.7 Overlap with Parameter-Matched Transformer
- **Observations:**
  - `minimal_na` (`34%`) vs Transformer (`45%`): `both_right=15`, `uan_only=19`, `tf_only=30`, `both_wrong=36`. Of the `30` `tf_only` trials, **17 (56.7%) are `minimal_na` silent trials**, and **27 (90.0%) are unseen speakers**.
  - `adex` (`35%`) vs Transformer (`45%`): `both_right=13`, `uan_only=22`, `tf_only=32`, `both_wrong=33` (`29/32` unseen speakers).
- **Interpretation:** UAN and the Transformer solve substantially non-overlapping subsets (`19–22` trials UAN-only). Over half of Transformer's advantage over `minimal_na` coincides directly with silent (depolarization-blocked) trials and unseen-speaker gain shift.

---

## Part 2 — Preregistered Biologically Grounded Refinements

All refinements are strictly **opt-in flags** (default `False`), add **zero** readout parameters (readout remains `15,380` params; total stored trainable params remain `23,572`), add **no** neuromodulators/attention scalars, **no** new neuron categories, and **no** unverified AIS subtypes.

### Refinement R1 — Balanced Feedforward Shunting GABA_A Inhibition (`ei_inhibition_enabled: bool = False`)
- **Neuroscience Evidence (Open Sources):**
  - Wehr & Zador (2003), *Balanced inhibition underlies tuning and sharpens spike timing in auditory cortex*, **Nature** 426:442–446, DOI `10.1038/nature02116` (https://www.nature.com/articles/nature02116). Demonstrated that excitatory drive in A1 is rapidly followed (1–4 ms) by balanced, co-tuned GABA_A shunting inhibition, preventing depolarization saturation and preserving temporal precision throughout a stimulus.
  - Carandini & Heeger (2012), *Normalization as a canonical neural computation*, **Nature Reviews Neuroscience** 13:51–62, DOI `10.1038/nrn3136` (https://www.nature.com/articles/nrn3136). Formalizes shunting inhibition as divisive gain control across cortical sensory circuits.
- **Mechanism:** Delayed feedforward shunting conductance `g_gaba` on each neuron's soma (`E_inh = -70.0 mV`, `tau_gaba = 10.0 ms`, delay `2 ms`, driven by pooled dendritic excitatory conductance `g_ampa.sum(dim=1) * ei_inh_ratio` with default `ei_inh_ratio = 0.85`). Zero new trainable parameters.
- **Preregistered Predictions:**
  1. Eliminates or sharply reduces `minimal_na` depolarization block (silent rate drops from `25–47%` toward `<15%`, restoring `w1–w2` spiking).
  2. Reduces `adex` `w0` overfiring burst (`~187` spikes/trial toward `<90` spikes/trial) and reduces `dend -> soma` loss.
  3. Improves `S6/S7` spike-level decoding and online test accuracy `S9`.
- **Ablation:** Paired comparison vs unmodified baseline on fresh seeds `61012–61014`.

### Refinement R2 — Homeostatic Synaptic Scaling (`homeostatic_gain_enabled: bool = False`)
- **Neuroscience Evidence (Open Sources):**
  - Turrigiano (2012), *Homeostatic synaptic plasticity: Local and global mechanisms for stabilizing neuronal function*, **Cold Spring Harbor Perspectives in Biology** 4:a005736, DOI `10.1101/cshperspect.a005736`.
  - Desai, Rutherford & Turrigiano (1999), *Plasticity in the intrinsic excitability of cortical pyramidal neurons*, **Nature Neuroscience** 2:515–520, DOI `10.1038/9165` (https://www.nature.com/articles/nn0699_515).
- **Mechanism:** Per-neuron multiplicative excitatory gain `gain_exc[i]` (initialized to `1.0`, bounded `[0.2, 4.0]`) updated locally at the end of each **training** trial only (`learn=True`): `gain_exc[i] *= exp(eta_homeo * clamp(r_target - spk_i, -5, 5))`, with `r_target = 3.0` spikes/trial and `eta_homeo = 0.02`. Frozen during evaluation (`learn=False`). Preserves relative synaptic weights and adds zero readout parameters.
- **Preregistered Predictions:**
  1. Moves both `minimal_na` and `adex` firing rates toward the sparse `~3–15` spikes/trial target regime without changing readout capacity.
  2. Reduces silent-trial rate in `minimal_na` and moderates `adex` burst rate.
- **Ablation:** Paired comparison vs unmodified baseline on fresh seeds `61012–61014`.

### Refinement R3 — Within-Trial Population Divisive Normalization at Readout (`readout_divisive_norm: bool = False`)
- **Neuroscience Evidence (Open Sources):**
  - Carandini & Heeger (2012), *Normalization as a canonical neural computation*, **Nature Reviews Neuroscience** 13:51–62, DOI `10.1038/nrn3136`. Population activity vectors are divisively normalized by pooled population L2 energy, conferring invariance to global stimulus intensity / speaker loudness shifts.
- **Mechanism:** After train-only EMA centering and scaling, divide each trial's readout feature vector by `||norm_feat||_2 / sqrt(d) + 1e-6`. Strictly causal (single-trial only, zero test-set statistics), **exact same `15,380` readout parameters**.
- **Preregistered Predictions:**
  1. Eliminates unseen-speaker L2 norm drift (`seen` vs `unseen` feature L2 norms equalized).
  2. Narrows the `S8b - S9` online readout underuse gap (`+0.17` / `+0.19` on seed `61011`) and improves online test accuracy `S9` on unseen speakers.
- **Ablation:** Paired comparison vs unmodified baseline on fresh seeds `61012–61014`.

### Refinement R4 — Combined E/I Shunting Inhibition + Homeostatic Scaling + Divisive Readout Normalization
- **Mechanism:** Enables R1 + R2 + R3 simultaneously (`ei_inhibition_enabled=True, homeostatic_gain_enabled=True, readout_divisive_norm=True`), exact same `23,572` stored trainable params (`8,192` synaptic + `15,380` readout).
- **Preregistered Prediction:** Tests whether fixing upstream depolarization block / burst saturation (R1 + R2) and downstream unseen-speaker readout calibration (R3) combine additively to lift both spike-stage decoding (`S6/S7`) and online test accuracy (`S9`).
- **Statistical Plan:** Paired differences vs unmodified baseline across fresh seeds `61012–61014` with Holm-Bonferroni correction across the 4 refinement contrasts per AIS mode; negative or null results preserved in full.

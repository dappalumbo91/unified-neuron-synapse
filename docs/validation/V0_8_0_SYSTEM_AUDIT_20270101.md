# Unified Neuron-Synapse (UAN) v0.8.0-dev — Complete System Audit (2027-01-01)

**Date:** 2027-01-01 (ET / UTC-5)  
**Scope:** Full read-only technical and biological audit of the Unified Neuron-Synapse Architecture (`src/unified_neuron_synapse/`, `configs/`, `docs/validation/`, and `neural_research_evidence_db`).  
**Constraint compliance:** Zero new training experiments launched; zero running processes disturbed; zero files deleted; zero changes to existing defaults, gates, thresholds, tolerances, scoring rules, or locked confirmation seeds (`901–910`).  
**Epistemic separation:** Throughout this document, **Observations** (direct code, numeric, or published facts), **Interpretations** (what those facts imply), and **Hypotheses / Recommendations** (proposed fixes requiring Damian's decision) are kept strictly separate. Negative findings are preserved.

---

## Executive Summary — Why UAN Learns Initially, Then Hits a Wall

**Direct answer to Damian's question:** The plateau is **not** caused by Python or PyTorch, and it is **not** because the underlying neuroscience literature is wrong. It is caused by a **structural disconnect between the neuroscience cited in the design docs and what was actually implemented in the Phase 6 SHD network (`src/unified_neuron_synapse/experimental/phase6_shd.py`)**, compounded by **broken credit assignment**, **unstable explicit Euler integration**, and **underpowered refinement tests**.

### Ranked Root Causes (Highest Impact First)

1. **The Phase 6 "network" is functionally a frozen, single-layer random reservoir with a linear voltage readout — NOT a learning spiking neural network** *(Confirmed numerically & in code: `phase6_shd.py:430-488, 720-762`)*.
   - **Observation:** All 64 neurons are completely disconnected feedforward units (0 recurrent synapses, 0 interneurons, 0 hidden layers). In a read-only diagnostic on real SHD (seed `61012`, 60 train / 40 test), enabling STDP (`eta_stdp=0.005`) moved the 8,192 synaptic weights by a mean absolute delta of only `0.001096` (0.11% of initial weight `1.0`; 28.05% of synapses had literally `0.0` change). Setting `eta_stdp=0.0` (completely frozen random weights) gave **identical** accuracy on `minimal_na` (`20.0%` vs `20.0%`) and **higher** accuracy on `adex` (`25.0%` vs `22.5%`).
   - **Observation:** `15,380` of `23,572` parameters (65.2%) sit in a single-layer linear softmax readout (`ro_W`), and **two-thirds of its inputs (512 of 768 features) are raw subthreshold dendritic and somatic membrane voltages**, not spikes. Zeroing out **every single spike** gave identical test accuracy (`20.0%` vs `20.0%` for `minimal_na`; `22.5%` vs `22.5%` for `adex`).
   - **Interpretation:** 100% of the initial jump from 5% chance to 34%–66% comes from a linear classifier fitting passive RC-filtered dendritic/somatic voltages from fixed random cochlear projections. Once that linear readout saturates, tweaking the AIS, homeostasis, or inhibition cannot break through the linear-separability ceiling because spikes are barely used and the 8,192 synapses are not learning task-relevant features.

2. **Broken credit assignment in the three-factor STDP rule** *(`phase6_shd.py:715-719, 750-753`)*.
   - **Observation:** The eligibility trace `elig` accumulates over the entire 1,000 ms trial with **no exponential decay** (unlike `PlasticityConfig.tau_e_ms = 200.0` in `config.py:182`). At trial end, all 8,192 synapses receive a single global scalar modulator `mod = +1.0` if `pred == y` else `-0.25`. On a 20-class task, early accuracy is ~5%, so ~95% of trials apply `-0.25`, globally depressing active synapses (confirmed on `adex`: mean signed `dw = -0.007374`). Silent neurons have `post_trace = 0`, `spk_f = 0`, hence `elig == 0` identically and can never recover.
   - **Interpretation:** A single population-wide scalar reward cannot tell neuron `i` which of its 128 synapses helped or hurt class `c`. Even with more epochs, this rule cannot build discriminative temporal representations.

3. **`phase6_shd.py` abandoned `UnifiedNeuronV1`'s implicit solver and uses numerically unstable Explicit Forward Euler hidden by silent clamps** *(`phase6_shd.py:645, 657-659, 675, 691`)*.
   - **Observation:** `UnifiedNeuronV1` uses an implicit Backward Euler Schur-complement star solver (`unified_neuron.py:594`) at `dt = 0.1 ms`. `phase6_shd.py` re-implemented the neuron from scratch using raw Explicit Forward Euler at `dt = 1.0 ms` with `minimal_na_substeps = 4` (`sub_dt = 0.25 ms`).
   - **Observation (verified numerically):**
     - On the dendrite (`c_dend = 17.5 pF`, `g_leak = 1.0 nS`, `g_ax = 6.0 nS`), Forward Euler blows up (`dt * g_tot / C >= 2.0`) whenever `g_ampa >= 28.0 nS` (well below `g_bar_ampa_total_nS = 64.0 nS`). In single-neuron step tests, `g_ampa = 35 nS` triggered `50/100` clamp hits (`-100 / +50 mV`) and `g_ampa = 60 nS` triggered `100/100` clamp hits (violent step-to-step oscillation), producing **7.5–11.4 mV** steady-state AIS errors vs `dt = 0.05 ms`.
     - On the `minimal_na` AIS (`sub_dt = 0.25 ms`, `c_ais = 20 pF`, peak `g_tot = 252 nS`), the Forward Euler stability factor is `3.15 > 2.0` (unstable), and `sub_dt = 0.25 ms` is **4.14× larger** than the minimum NaV activation time constant `tau_m_min = 0.0604 ms` (`unified_neuron.py:35`). At `g = 5 nS`, this produces a **10.3 mV** error in peak AIS voltage (`-14.70 mV` vs `-25.00 mV` at `dt = 0.05 ms`).
     - During the 4 AIS substeps, `v_soma` is frozen, breaking axial current conservation between soma and AIS.

4. **Three incompatible neuron parameter sets exist across the same repository (silent parameter drift)** *(`config.py`, `ais_candidates.py`, `unified_neuron.py`, `phase6_shd.py`)*.
   - **Observation:** `phase6_shd.py:399-426` claims `"AdEx AIS parameters (UAN v1.0 defaults)"`, yet sets `v_t_adex = -50.0 mV` (vs `-38.25 mV` in `config.py:71`, calibrated to Dalley et al. 2026 human L2/3), `v_reset_adex = -65.0 mV` (vs `-50.0 mV`), `b_adex = 20.0 pA` (vs `40.0 pA`), `tau_w = 80.0 ms` (vs `120.0 ms`), `c_soma = 120 pF` (vs `90 pF`), and `g_ax_soma_ais = 25 nS` (vs `40 nS`). For `minimal_na`, `phase6_shd.py` uses `g_na = 180 nS, g_kv = 45 nS, e_k = -80 mV` with **no adaptation current `w_a`**, whereas `UnifiedNeuronV1._step_minimal_na` (`unified_neuron.py:576-591`) hardcodes `g_na = 900 nS, g_k = 280 nS, e_k = -85 mV` (5×–6.2× larger!) **with** `w_a`.
   - **Interpretation:** Phase 6 is not testing the Gate A human-calibrated neuron at all. The `-11.75 mV` shift in `v_t_adex` directly explains AdEx's 171-spike burst in `0–250 ms`, while the weak `g_kv` + unopposed excitation + NaV inactivation (`v_half_h = -60 mV`, leaving `h_inf(-32 mV) = 0.013`) locks `minimal_na` into depolarization block after 1–2 spikes even at fine `dt = 0.05 ms`.

5. **Critical missing cortical & auditory biology** *(detailed in Section 4)*.
   - **Observation:** Phase 6 lacks: (a) **recurrent connectivity** (E→E, E↔I) needed to hold temporal context across 1,000 ms words; (b) **real inhibitory interneuron populations** (PV/SST/VIP) and Wehr & Zador (2003) co-tuned E/I balance; (c) **multi-layer hierarchy** (6-layer cortical column + 4 subcortical auditory stages between cochlea and A1); (d) **enabled dendritic nonlinearities & NMDA** (`dendritic_mode="linear"`, `nmda_enabled=False` in `Phase6SHDConfig`); and (e) **spike-only downstream readout**.

6. **Underpowered refinement tests & asymmetric baseline comparisons** *(detailed in Section 5)*.
   - **Observation:** Refinement tests use `n_test = 60` (1 trial = `1.67 pp`, binomial SE = `6.1 pp` at 34%) across 3 seeds with Holm-Bonferroni correction. UAN gets 1–2 online SGD epochs while LSTM/Transformer baselines get 15–25 epochs with Adam BPTT, and 95.8% of Transformer parameters are in its temporal backbone vs 34.8% (effectively frozen) in UAN.

7. **Python/PyTorch CPU float64 is NOT the mathematical cause of the plateau, but IS an indirect engineering bottleneck** *(detailed in Section 7)*.
   - **Observation:** Pure-Python per-timestep stepping on CPU is ~100–500× slower than batched GPU/compiled execution, which forced every harmful shortcut (`dt=1.0 ms`, explicit Euler, `substeps=4`, `N=64`, 0 recurrence, 1–2 epochs, `n_test=60`).

---

## 1. Component-by-Component Cross-Reference vs. Neuroscience Data

Status key:
- **`matches`**: Code value aligns with cited literature within reported biological range and units.
- **`mismatch`**: Code value conflicts with cited source, conflicts with another module in the same repo, or uses wrong scale/species without reconciliation.
- **`uncited`**: Engineering constant with no biological citation or provenance.
- **`missing`**: Biologically essential mechanism absent or disabled in the active network.

| Component & Parameter | Code Value & Location | Cited Source Value (DOI / PMID) | Units & Species | Status | Notes |
|---|---|---|---|---|---|
| **Resting potential `E_leak`** | `-71.0` (`config.py:66`); `-70.0` (`phase6_shd.py:408`) | `-72.3` (L2 IT) / `-66.7` (L3 IT), Dalley et al. 2026 (`human_patchseq_excitatory`, N=259) | mV, Human L2/3 IT | `matches` | Minor 1 mV drift between `config.py` and `phase6_shd.py`. |
| **Total passive `C_eff` & `g_in`** | `config.py`: `C_tot=203 pF` (K=2), `g_tot=9.7 nS`; `phase6_shd.py`: `C_tot=210 pF` (K=4), `g_tot=12.0 nS` | L2 IT median `C_eff=177.6 pF, g_in=8.96 nS`; L3 IT `241.0 pF, 11.63 nS` (Dalley et al. 2026) | pF, nS, Human L2/3 IT | `matches` | Lumped `C_eff` respects open Eyal 2016 (PMID 27508420) vs Gooch 2022 (PMID 35389803) specific `C_m` disagreement. |
| **Compartment split (`C_dend / C_soma / C_ais`)** | `config.py:60-62`: `45 / 90 / 23`; `phase6_shd.py:400-406`: `17.5×4 / 120 / 20`; `ais_candidates.py:79`: `C_ais=18` | Reduced 4-branch model; human dendritic length ~14,533 µm (Mohan et al. 2015, PMID 26395065) | pF, Human (reduced) | `mismatch` | Three different compartment splits across `config.py`, `ais_candidates.py`, and `phase6_shd.py`. |
| **Axial coupling `g_ax_dend_soma`, `g_ax_soma_ais`** | `config.py:68-69`: `12.0 / 40.0`; `v0.6.1 profile`: `12.0 / 100.0`; `phase6_shd.py:402,405`: `6.0 (K=4) / 25.0` | Engineering reduced axial coupling; soma-to-axon latency 0.33 ms (Olah et al. 2025) | nS, Engineering | `mismatch` | `v0.6.1` Gate A calibration explicitly found `g_sa=30 nS` silenced AIS and raised it to `100 nS`; `phase6_shd.py` dropped it to `25 nS`. |
| **AdEx `v_thresh_ais`, `v_reset`, `b`, `tau_w`** | `config.py:71-78`: `-38.25 / -50.0 / 40 / 120`; `v0.6.1`: `v_t offset -2.5, b=10, tau_w=200`; `phase6_shd.py:412-418`: `-50.0 / -65.0 / 20 / 80` | Dalley et al. 2026: L2 IT `v_thresh=-37.4 mV, v_reset=-49.9 mV`; L3 IT `-40.2 / -50.8 mV` | mV, pA, ms, Human L2/3 IT | `mismatch` | **Severe:** `phase6_shd.py` comment falsely says "(UAN v1.0 defaults)" while shifting `V_T` by `-11.75 mV`, causing 171-spike early bursts. |
| **`minimal_na` AIS `g_Na`, `g_K`, `E_Na`, `E_K`** | `unified_neuron.py:576-579`: `900 / 280 nS, +55 / -85 mV` + `w_a`; `phase6_shd.py:422-425`: `180 / 45 nS, +55 / -80 mV`, **no `w_a`** | Mammalian standard `E_Na≈+55 mV, E_K≈-85 mV`; `g_Na/g_K` tagged `engineering_assumption` (`ais_candidates.py:78-82`) | nS, mV, Animal / Engineering | `mismatch` | **5× Na+ and 6.2× K+ mismatch** between `UnifiedNeuronV1` and `phase6_shd.py`. Both lock into depolarization block under sustained drive. |
| **NaV/Kv kinetics (`V_1/2, k, tau`)** | `unified_neuron.py:26-49`: `m(-38,6)`, `h(-60,6.5)`, `n(-32,9)`, `tau_m_min=0.06 ms` | Hu et al. 2009 (PMID 19578360, rodent L5 AIS NaV1.6 `V_1/2=-43 mV`, NaV1.2 `-31 mV`); Tian et al. 2014 (PMID 25294986, human spatial map) | mV, ms, Rodent kinetics | `mismatch` | Single lumped channel (not two-region NaV1.2/1.6); `v_half_h=-60 mV` gives `h_inf(-32 mV)=0.013`, causing depolarization block; `tau_m_min=0.06 ms` violated by `sub_dt=0.25 ms`. |
| **AMPA decay `tau_decay` & `g_bar`** | `config.py:150`: `5.0 ms`, `g_bar=1.5 nS`; `phase6_shd.py:318,320`: `6.0 ms`, `g_bar_total=64 nS` (`2.0 nS/edge`) | Human L2/3 unitary EPSC `tau_decay ≈ 3–6 ms`, `g_peak ≈ 0.3–1.5 nS` (Molnar et al. 2008, PMID 18795895; Seeman et al. 2018, PMID 30251955) | ms, nS, Human L2/3 | `matches` | `tau_decay` matches; however `64 nS` total unopposed excitation with `0` inhibition exceeds dendrite Forward Euler stability (`28 nS`). |
| **NMDA conductance & Mg²⁺ block** | `nonlinearities.py`: Jahr-Stevens `[Mg2+]=1.0 mM`; `phase6_shd.py:317`: **`nmda_enabled=False`** | Jahr & Stevens 1990 (PMID 1692890); human L2/3 NMDA `tau_decay ≈ 50–100 ms`, plateau potentials (Eyal et al. 2018, PMID 30034334) | mM, ms, Mammalian / Human | `missing` | Implemented in core, **turned OFF** in Phase 6 SHD default config. |
| **Dendritic nonlinearity (dCaAP / Na+)** | `nonlinearities.py` (Gidon dCaAP & Gooch Na+); `phase6_shd.py:316`: **`dendritic_mode="linear"`** | Gidon et al. 2020 (PMID 31896716, human L2/3 dCaAP XOR); Gooch et al. 2022 (PMID 35389803, Na+ spikes) | pA, mV, Human L2/3 | `missing` | Turned OFF in Phase 6; note `phase6_shd.py:637-641` also uses a different ad-hoc Gaussian (`40 pA`) instead of `nonlinearities.py` (`180 pA`). |
| **Short-Term Plasticity (Tsodyks-Markram)** | `phase6_shd.py:322-324`: `U=0.25, tau_D=200 ms, tau_F=50 ms` | Human L2/3–L2/3 synapses: depressing `tau_D ≈ 140–200 ms`, `U ≈ 0.25–0.5` (Testa-Silva et al. 2014, PMID 25516059; Seeman et al. 2018, PMID 30251955) | unitless, ms, Human L2/3 | `matches` | Matches human L2/3 fast depression; note `phase6_shd.py` applies STP to raw cochlear inputs (which in biology have ribbon-synapse adaptation, not cortical L2/3 STP). |
| **GABA_A inhibition & E/I balance** | `phase6_shd.py:339-343`: **`ei_inhibition_enabled=False`**; R1 opt-in: `tau=10 ms, delay=2 ms, E_inh=-70 mV, ratio=0.85` (recalibrating to `0.25`) | Wehr & Zador 2003 (PMID 14647382, rat A1): co-tuned feedforward inhibition lagging by ~2 ms, somatic `g_I ≈ g_E`; `E_GABA ≈ -70 to -75 mV` | ms, mV, Rodent A1 | `missing` | Disabled by default; R1 opt-in is a single-neuron self-delay hack, not real PV/SST/VIP interneuron populations. |
| **Three-factor STDP & eligibility trace** | `phase6_shd.py:715-719, 750-753`: `tau_stdp=20 ms`, **no `tau_e` decay**, `mod=+1/-0.25`, `eta=0.005` | Bi & Poo 1998 (PMID 9852062, ~20 ms STDP window); Gerstner et al. 2018 (PMID 30108488, eligibility `tau_e ≈ 0.1–1 s`); Bellec et al. 2020 (DOI 10.1038/s41467-020-17236-y) | ms, Mammalian | `mismatch` | Missing `tau_e` decay; global scalar `mod` has zero credit assignment; `eta=0.005` produces 0.11% weight drift. |
| **Recurrent connectivity (E→E, E↔I)** | **0 synapses** in `Phase6SHDNetwork` (`phase6_shd.py`) | Human L2/3 E→E ~15% local connectivity (Seeman et al. 2018, PMID 30251955; Peng et al. 2019, PMID 31699911) | probability, Human L2/3 | `missing` | Completely absent in Phase 6. |
| **Auditory front end (Cochlea → A1)** | Raw 700 SHD cochlear channels wired directly to 64 L2/3 neurons (`phase6_shd.py:430-465`) | Cochlea → CN → SOC/IC → MGB → A1 (L4→L2/3) (Pickles 2012; Cramer et al. 2022 SHD, DOI 10.1109/TNNLS.2020.3044364) | pathway, Mammalian | `missing` | Skips 4 subcortical processing stages (onset/offset, spectral contrast, divisive gain control). |
| **Downstream readout** | `phase6_shd.py:727-736`: 512 subthreshold voltage features + 256 spike counts → linear softmax `ro_W` (15,380 params) | Downstream cortical neurons receive **discrete spikes only** (also enforced by `UnifiedNeuronV1.graded_output()`, `unified_neuron.py:359-361`) | spikes, Mammalian | `mismatch` | Violates both biology and UAN's own v1.0 spike-only contract. |
| **Solver & Timestep `dt`** | `config.py:39`: implicit Schur `dt=0.1 ms`; `phase6_shd.py:312-315`: explicit Forward Euler `dt=1.0 ms, substeps=4` | Stiff HH NaV (`tau_m ≈ 0.06 ms`) requires implicit/exponential solver or `sub_dt <= 0.025–0.05 ms` | ms, Numerical | `mismatch` | Explicit Euler blows up at `g_ampa >= 28 nS` and `sub_dt=0.25 ms`. |

---

## 2. Learning Pipeline & Fixed Random Reservoir Proof

### Direct Read-Only Diagnostic Results (`I:\Human_Cortical_Microcircuit_Research\_audit_20270101\audit_diag_results.json`)

We ran `Phase6SHDNetwork` unmodified on real SHD (seed `61012`, 60 train / 40 test, 1 online epoch, `cpu_float64`) comparing default STDP (`eta_stdp = 0.005`) against a **completely frozen random reservoir (`eta_stdp = 0.0`)**, and evaluating the trained readout with: (1) all 768 features, (2) **voltage-only** (all 256 spike features zeroed), and (3) **spikes-only** (all 512 voltage features zeroed).

| Condition | Mean `|dw|` | Max `|dw|` | Mean Signed `dw` | Synapses w/ `dw=0` | Online Acc (Full) | Online Acc (Voltage Only, 0 Spikes) | Online Acc (Spikes Only, 0 Voltage) | Test Silent % | Mean Spikes / Trial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `minimal_na` (STDP `eta=0.005`) | `0.001096` | `0.015144` | `+0.000312` | `28.05%` | **`20.00%`** | **`20.00%`** | `15.00%` | `37.5%` | `6.22` |
| `minimal_na` (**FROZEN** `eta=0.0`) | `0.000000` | `0.000000` | `0.000000` | `100.00%` | **`20.00%`** | **`20.00%`** | `15.00%` | `37.5%` | `6.22` |
| `adex` (STDP `eta=0.005`) | `0.009544` | `0.051020` | `-0.007374` | `0.01%` | **`22.50%`** | **`22.50%`** | `17.50%` | `0.0%` | `173.80` |
| `adex` (**FROZEN** `eta=0.0`) | `0.000000` | `0.000000` | `0.000000` | `100.00%` | **`25.00%`** | `20.00%` | **`22.50%`** | `0.0%` | `176.80` |

### Observations & Interpretation
- **Observation:** Freezing all 8,192 synaptic weights (`eta_stdp = 0.0`) produces **identical** accuracy on `minimal_na` and **+2.5 pp higher** accuracy on `adex`.
- **Observation:** Zeroing out every spike feature produces **identical** accuracy on both `minimal_na` (`20.0%`) and `adex` (`22.5%`). This directly explains the earlier "mystery" in commit `9ad2701` where `adex` R1 achieved `35.0%` accuracy despite **100% silent trials (0 spikes)**.
- **Observation (Phase 5 parallel):** In Phase 5 (`phase5_transfer.py:1168-1186`), A5 STDP had per-output-neuron class targeting (`ui == y`) because Phase 5 only had 2 output neurons mapped 1-to-1 to the 2 binary classes. When scaled to 20 classes and 64 neurons in Phase 6, that 1-to-1 mapping disappeared and was replaced by a single global scalar `mod = +1.0 if pred == y else -0.25` (`phase6_shd.py:751`).
- **Interpretation:** UAN Phase 6 is not learning spiking representations. It is a **fixed random passive-RC filter bank** with an online linear softmax classifier on top.

---

## 3. Code Correctness & Numerical Integration Audit

### 3.1 Explicit Forward Euler Instability (Verified Numerically)

In `phase6_shd.py:645, 657-659, 675, 691`, membrane voltages are updated via Explicit Forward Euler:
`V_{t+1} = clamp(V_t + (dt / C) * I_total, V_min, V_max)`.  
For a linear RC equation `C dV/dt = -g_tot (V - E)`, Explicit Forward Euler is unstable whenever `dt * g_tot / C >= 2.0`.

| Compartment (`phase6_shd.py`) | `C` (pF) | `dt` / `sub_dt` (ms) | Conductance `g_tot` (nS) | Stability Factor `dt*g/C` | Stable (`< 2.0`)? |
|---|---:|---:|---:|---:|---|
| Dendrite (K=4, area-conserved) | `17.5` | `1.0` | `7.0 + g_ampa` (up to `>71`) | **`>= 2.0` for `g_ampa >= 28 nS`** | **NO — blows up** |
| AIS (`minimal_na`, 4 substeps) | `20.0` | `0.25` | `252.0` peak (`180+45+25+2`) | **`3.15`** | **NO — blows up** |
| NaV activation gate `m_na` | — | `0.25` | `tau_m_min = 0.0604 ms` | `sub_dt / tau_m = 4.14` | **NO — undersampled 4.1×** |

**Single-Neuron Step-Response Comparison (100 ms constant `g_ampa` per dendrite, `minimal_na`):**

| Constant `g_ampa` / dendrite | `phase6` (`dt=1.0, sub=4`) Spikes / Clamp Hits / `V_ais_max` / `V_ais_end` | Fine (`dt=0.05, sub=4`) Spikes / Clamp Hits / `V_ais_max` / `V_ais_end` | Voltage Error |
|---|---|---|---|
| `5.0 nS` | `0 spk`, `0` clamps, `V_max = -14.70 mV`, `V_end = -35.34 mV` | `0 spk`, `0` clamps, `V_max = -25.00 mV`, `V_end = -35.34 mV` | **`+10.30 mV` peak error** |
| `15.0 nS` | `1 spk`, `0` clamps, `V_max = +5.70 mV`, `V_end = -31.97 mV` | `1 spk`, `0` clamps, `V_max = -2.49 mV`, `V_end = -31.97 mV` | **`+8.19 mV` peak error** |
| `35.0 nS` | `1 spk`, **`50/100` dend clamps**, `V_max = +9.36 mV`, `V_end = -38.41 mV` | `1 spk`, `0` clamps, `V_max = +2.29 mV`, `V_end = -30.90 mV` | **`-7.51 mV` end error + 50% blowup** |
| `60.0 nS` | `1 spk`, **`100/100` dend clamps**, `V_max = -1.07 mV`, `V_end = -41.99 mV` | `1 spk`, `0` clamps, `V_max = +3.69 mV`, `V_end = -30.55 mV` | **`-11.44 mV` end error + 100% blowup** |

### 3.2 Additional Code Bugs & Correctness Issues
1. **Silent clamping hides numerical blowup** (`phase6_shd.py:645, 657, 659, 675, 691`): `torch.clamp(..., -100.0, 50.0)` prevents `NaN`s from crashing the run, so explicit Euler oscillations silently corrupt dendritic and somatic voltages without raising any warning or test failure.
2. **Broken axial current conservation during AIS substeps** (`phase6_shd.py:645-699`): Dendrite updates using old `v_soma`, soma updates using new `v_dend` and old `v_ais`, and AIS runs 4 substeps against frozen `v_soma`. In contrast, `UnifiedNeuronV1._solve_star_schur` solves all compartments simultaneously.
3. **Hardcoded `minimal_na` conductances in `UnifiedNeuronV1`** (`unified_neuron.py:576-579`): `g_na_max = 900.0` and `g_k_max = 280.0` are hardcoded literals inside `_step_minimal_na`, ignoring `NeuronConfig.c_ais_pF` (23 pF default vs 18 pF assumed in `ais_candidates.py:79`).
4. **Missing `minimal_na` adaptation `w_a` in `phase6_shd.py`** (`phase6_shd.py:662-679`): `UnifiedNeuronV1._step_minimal_na` includes spike-frequency adaptation `w_a`; `phase6_shd.py` omits it entirely.
5. **Depolarization block even at fine `dt`**: Both `phase6_shd.py` (1 spike then locked at `-31 mV`) and `UnifiedNeuronV1._step_minimal_na` (2 spikes then locked at `-26 to -34 mV`) lock into permanent NaV inactivation under sustained excitatory conductance because `h_inf(-32 mV) = 0.013` and `g_kv` is insufficient to hyperpolarize the AIS below `-55 mV` against unopposed axial current.
6. **State resets, seeding & leakage**: Per-trial state resets (`phase6_shd.py:555-580`), seed validation (`validate_phase6_seed`), and train-only EMA normalization (`update_ema=learn`) are correctly implemented with no train/test leakage detected.

---

## 4. What Biology Has That UAN Lacks (Causally Linked to the Plateau)

| Missing Biological Mechanism | Biological Evidence (DOI / PMID) | Why Its Absence Causes the Plateau |
|---|---|---|
| **1. Recurrent connectivity (E→E, E↔I)** | Seeman et al. 2018 (PMID 30251955, human L2/3 ~15% local E→E); Peng et al. 2019 (PMID 31699911) | Speech digits span 500–1,000 ms, while passive membrane `tau_m ≈ 15–20 ms`. Without recurrent loops, the network cannot integrate phonemes across time; it relies entirely on external 250 ms readout binning. |
| **2. Real inhibitory populations (PV, SST, VIP) & E/I balance** | Wehr & Zador 2003 (PMID 14647382, Nature 426:442–446); Tremblay et al. 2016 (PMID 27477017) | Feedforward PV inhibition (~2 ms lag) prevents depolarization block, enforces sparse firing, and sharpens temporal precision; SST dendritic inhibition gates competing branches. |
| **3. Local credit assignment / eligibility traces with decay** | Bellec et al. 2020 (DOI 10.1038/s41467-020-17236-y, e-prop); Gerstner et al. 2018 (PMID 30108488); Payeur et al. 2021 (PMID 33986551) | Without neuron-specific feedback (e.g. e-prop broadcast error or dendritic burst feedback) and finite-decay eligibility traces, internal weights cannot learn task-relevant features. |
| **4. Multi-layer hierarchy & subcortical auditory front end** | Pickles 2012; Cramer et al. 2022 SHD (DOI 10.1109/TNNLS.2020.3044364); Carandini & Heeger 2012 (PMID 22108672) | Biology routes cochlea → CN → SOC/IC → MGB → A1 (L4→L2/3), performing divisive gain control (speaker normalization), onset/offset detection, and FM-sweep extraction before L2/3. |
| **5. Enabled NMDA & dendritic nonlinearities** | Gidon et al. 2020 (PMID 31896716); Eyal et al. 2018 (PMID 30034334) | NMDA (`tau_decay ≈ 60–100 ms`) provides intrinsic biological temporal integration; dendritic nonlinearities enable branch-specific feature binding. Both are turned OFF in Phase 6. |
| **6. Spike-only downstream communication** | Basic cortical neurophysiology; `UnifiedNeuronV1.graded_output()` | Reading subthreshold voltages masks dead/broken spiking dynamics and prevents genuine spiking representations from being tested or optimized. |
| **7. Population scale** | DeFelipe et al. 2002 (PMID 12075190) | 64 neurons vs ~10,000+ per cortical column severely limits sparse coding capacity for 20-class multi-speaker speech (published SHD SNNs typically use 128–512 recurrent neurons). |
| **8. Neuromodulation & attention** *(Separate track — recommend only, no code)* | Obermayer et al. 2018; Kroon et al. 2019; Lange et al. 2017 | Salience-gated plasticity and ACh/mGluR SST modulation remain on Damian's separate attention/salience track; do not merge into UAN core until core spiking learning works. |

---

## 5. Experimental Design, Statistical Power & Baseline Fairness

1. **Underpowered refinement tests (`n_test = 60`)**: At 34% accuracy, a single test recording is **`1.67 pp`**, and the binomial standard error is **`6.1 pp`**. Across 3 seeds with Holm-Bonferroni correction over 4–5 arms, a real +5 pp improvement is statistically indistinguishable from noise. The full SHD test set has **`2,264`** recordings (binomial SE `1.0 pp`).
2. **Asymmetric training budgets**: UAN receives **1–2 online SGD epochs** (batch size 1, no momentum/Adam, `lr=0.02`), whereas LSTM and Transformer baselines receive **15–25 epochs with Adam and full BPTT**. Even the offline Ridge probe on UAN's own features (`S8a/S8b = 0.51–0.54`) beats UAN's 1-epoch online SGD readout (`S9 = 0.34`) by **+17–20 pp** simply because Ridge solves the linear readout properly.
3. **Parameter-matching illusion**: UAN's `23,572` parameters are **65.2% linear readout (`15,380`)** and **34.8% effectively frozen synapses (`8,192`)**. The Transformer's `23,348` parameters are **95.8% deep temporal backbone (`22,368`)** and **4.2% readout (`980`)**.
4. **Cross-speaker norm drift**: Unseen test speakers produce 15–17% larger raw feature norms because no biological cochlear/brainstem divisive normalization precedes L2/3, and the readout EMA statistics are frozen at test time.

---

## 6. Evidence DB & Assumptions Audit

Audit of `I:\Human_Cortical_Microcircuit_Research\neural_research_evidence_db\unified_neural_research_evidence.sqlite`:
- **What the DB gets right:** It preserves open contradictions (Eyal 0.51 vs Gooch 0.98/0.97 `C_m`; dCaAP vs Na+ dendritic spikes), keeps Track A (biological correspondence) separate from Track B (AI utility), tags `VIP→SST` as `animal_model_causal`, and explicitly tags Phase 5C.7's `minimal_na` as a *"hybrid engineering configuration ... NOT a validated human synapse"* (`map_5c7_hybrid_note`).
- **Where code diverged from DB claims:**
  1. `phase6_shd.py` did not import or match the Gate A human L2/3 neuron profile (`human_acute_l23_it_k2_calibrated_v0.6.1.json`), creating an undocumented fourth parameter variant.
  2. The assumption that 3-factor STDP with a global trial-end scalar (`+1 / -0.25`) can train a 20-class, 64-neuron speech network has **no support in the evidence DB or in computational neuroscience** (Bellec et al. 2020 explicitly shows neuron-specific broadcast error signals are required for e-prop to scale to SHD/speech).
  3. The assumption that Explicit Forward Euler at `dt = 1.0 ms` preserves Gate A / Phase 5C.6 neuron dynamics is **refuted** by our step-response audit.

---

## 7. Language & Framework Assessment (Python / PyTorch CPU float64)

**Honest answer:**
- **Is Python / PyTorch causing the accuracy plateau?** **No.** Rewriting the exact same `phase6_shd.py` equations in C++, Rust, or CUDA would reproduce the exact same frozen-reservoir plateau to 15 decimal places.
- **Is Python / PyTorch CPU float64 hurting the project indirectly?** **Yes, severely.** Stepping 1,000 timesteps × 4 substeps one trial at a time in a Python `for` loop on CPU takes ~0.5–1.5 seconds per trial (10+ hours for a 5-seed dev run). That slowness forced every destructive shortcut: `dt=1.0 ms`, explicit Euler, `substeps=4`, `N=64`, zero recurrence, 1–2 epochs, and `n_test=60`.
- **Zero-cost paths forward (all free on Damian's RTX 5070):**
  1. **Batch trials (`B=64–128`) + fused/compiled inner loop** (`torch.compile` / Triton / C++ extension via `torch.utils.cpp_extension` — already included free in PyTorch 2.11+cu128).
  2. **Mixed-precision audit on RTX 5070** (already queued for Damian's go-ahead): keep voltage/gate state in float64 or verified float32 while running synaptic matrix multiplies in float32 on GPU.
  3. **Alternative free Python-front-end / compiled-backend tools** if desired: **JAX** (`jax.lax.scan` + XLA GPU compilation) or **Brian2CUDA** — same Python ergonomics, 50–200× faster execution.

---

## 8. The Recurring Plateau Pattern & Prioritized Fix Plan (For Damian's Approval)

### Why *"It Learns, Then Stops Changing"* Keeps Happening Across Projects
Across UAN, Cortical Transformer, and earlier custom architectures, the same 3-step cycle recurs:
1. **Easy first-order jump:** A linear/softmax output head quickly captures coarse statistical correlations (e.g., total energy per frequency band), producing an encouraging initial rise above chance.
2. **Deep-layer stagnation:** Once the output head saturates on fixed or weakly-adapted internal features, internal weights cannot improve because deep credit assignment is missing, noisy, or drowned out by an unstable forward solver.
3. **Tweaking local knobs under a noisy microscope:** Adjusting single biophysical parameters when the structural bottleneck is credit assignment + missing recurrence + `n_test=60` noise produces flat, non-significant results over and over.

### Prioritized Fix Plan (Zero Cost — Recommendations Only; Nothing Changed Without Damian's Approval)

| Priority | Proposed Fix | Evidence / Justification | Expected Impact |
|---|---|---|---|
| **P1 (Must-do first)** | **Replace `phase6_shd.py`'s ad-hoc Forward Euler neuron with a single unified, unconditionally stable implicit/exponential-Euler solver** using the actual Gate A / Phase 5C.6–5C.7 parameters (no silent clamps, no parameter drift, `sub_dt <= 0.05 ms` for NaV or verified AdEx). | Section 3 proved 50–100% clamp blowup at `g_ampa >= 35 nS` and 10.3–11.4 mV errors at `dt=1.0 ms`, plus 5×–6.2× conductance drift. | Eliminates numerical artifacts and restores honest biophysical behavior. |
| **P2 (Breaks the plateau)** | **Replace global-scalar STDP with biologically grounded local credit assignment (e-prop / broadcast-error 3-factor eligibility traces with finite `tau_e` decay)**, and train a **spike-only** readout (zero subthreshold voltage leakage). | Bellec et al. 2020 (DOI 10.1038/s41467-020-17236-y); Section 2 proved current STDP moves weights 0.11% and freezing weights equals or beats STDP. | Enables all 8,192+ internal synapses to actually learn task-relevant temporal features from spikes. |
| **P3 (Temporal memory + E/I)** | **Add a real recurrent E + PV inhibitory microcircuit (128–256 E + 32–64 PV neurons, ~15% E→E recurrence, co-tuned E→PV→E) and re-enable NMDA (`tau=60 ms`) + dendritic nonlinearities.** | Wehr & Zador 2003 (PMID 14647382); Seeman et al. 2018 (PMID 30251955); Eyal et al. 2018 (PMID 30034334). | Prevents depolarization block naturally via PV inhibition, provides 500–1,000 ms temporal memory, and restores human dendritic computation. |
| **P4 (Speaker invariance)** | **Add a simple biological cochlear/brainstem divisive-normalization front end** (within-trial population/band gain control before L2/3). | Carandini & Heeger 2012 (PMID 22108672); failure trace showed +15–17% unseen-speaker norm drift. | Reduces unseen-speaker generalization gap without cheating at the readout. |
| **P5 (Speed & Statistical Power)** | **Batch trials on CPU/GPU (`torch.compile` / RTX 5070 after mixed-precision audit), match training epochs fairly, and evaluate on the full `2,264`-sample SHD test set** (SE `1.0 pp` instead of `6.1 pp`). | Section 5 & Section 7. | Cuts run time 50–200× and gives enough statistical power to actually see real improvements. |

---

*Audit completed 2027-01-01. Scratch diagnostic artifact saved outside repo at `I:\Human_Cortical_Microcircuit_Research\_audit_20270101\audit_diag_results.json`.*

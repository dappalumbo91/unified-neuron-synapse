# Phase 5C.5 WP5 — Competing Hypotheses Matrix, Human Constraints, Two-Region AIS Candidate Spec, & Research Maturity Assessment

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development-only diagnosis (measurement first; **no mechanism merged or tuned**; confirmation seeds 901–910 locked).
**Supporting artifacts:**
- WP1: `V0_8_0_PHASE5C5_WP1_EVAL_ISOLATION.json`
- WP2+WP3: `V0_8_0_PHASE5C5_WP2_WP3_PATHWAY_TELEMETRY.json`
- WP4 (Human Evidence Dossier & DANDI:002018 Audit): `PHASE5C5_HUMAN_EVIDENCE_DOSSIER.md`, `PHASE5C5_HUMAN_EVIDENCE_CLAIMS.json` (26 structured claims), `PHASE5C5_DANDI002018_AUDIT.md` (CC-BY-4.0, 163 NWB files, 59 subjects; raw NWBs NOT committed).
- WP5: `V0_8_0_PHASE5C5_WP5_ISOLATION_EXPERIMENTS.json`

---

## 1. Competing Explanations: Hypothesis-versus-Measurement Matrix (H1–H6)

| Hypothesis | Distinguishing Measurement | WP2 / WP5 Measured Evidence | WP4 Human Biological Constraint | Verdict |
|---|---|---|---|---|
| **H1: AIS spike-initiation abstraction inadequate** | Stage 5→6 decoding cliff; AIS threshold margin on silent trials; isolated soma-step rheobase & brief-pulse overshoot | **Massive Stage 5→6 cliff:** `s5_ais_v_4w` = 0.87–0.995 → `s6_ais_timing_pop` = 0.50–0.70. Fixed-routing silent trials crossed `v_thresh_ais_mV` by **+1.7 to +2.9 mV** without spiking. **Isolated Exp 5A:** Rheobase = **275.0 pA**; brief pulses (20 ms @ 400 pA, 40 ms @ 300 pA) reached **+5.86 mV and +4.70 mV ABOVE `v_thresh_ais_mV`** with **0 spikes** (sub-runaway AdEx failure). | **Tian et al. 2014** (human cortex): proximal AIS NaV1.2 (9–14 µm) vs distal AIS NaV1.6 (25–29 µm). **Mittermaier et al. 2024**: human axonal Kv1 repolarization. **Oláh et al. 2025**: human soma-to-axon latency **0.33 ms**, velocity **0.85 m/s**. | **STRONGLY SUPPORTED (Primary Bottleneck)** |
| **H2: Somatodendritic-to-AIS coupling wrong** | Voltage attenuation `ΔV_soma/ΔV_dend` and `ΔV_ais/ΔV_soma` in network (WP2) and single-branch replay (Exp 5B) | Soma→AIS coupling is nearly lossless (`ΔV_ais/ΔV_soma = 0.972` isolated; `1.02–1.11` in WP2) and `s5_ais_v_4w` retains 0.90–0.995 accuracy. However, **single-branch dend→soma attenuation is steep (`0.233–0.244` in Exp 5B)**: even a 20 nS single-dendrite pulse yields only +10.93 mV at AIS (margin -16.07 mV, 0 spikes) due to passive load of the other 3 branches. | **Mohan et al. 2015**: human L2/3 total dendritic length (~14,533 µm) imposes strong dendritic load shaping AIS AP onset rapidness. | **PARTIALLY SUPPORTED (Single-branch passive attenuation; soma→AIS is NOT the loss point)** |
| **H3: Missing regenerative dendritic propagation** | Controlled AB/BA order replay across `linear`, `static_dcaap`, `dcaap_m` (Exp 5C) + single-branch 20 nS drive (Exp 5B) | **Exp 5C:** `static_dcaap` and `dcaap_m` amplify somatic/AIS AB-vs-BA order contrast from **0.04–0.92 mV** (linear) to **11.69–12.41 mV** (13–270×!), proving Ca²⁺ dCaAP generates strong internal order contrast — yet **both AB and BA produce 0 spikes** because Gidon Ca²⁺ dCaAP is graded/nonmonotonic and cannot substitute for regenerative forward-propagating Na⁺ spikes. | **Gidon et al. 2020** (human L2/3 Ca²⁺ dCaAP: graded, nonmonotonic) vs **Gooch et al. 2022** (human L2/3 Na⁺ dendritic spikes: regenerative forward propagation). | **SUPPORTED AS CO-FACTOR (Distinct from Gidon Ca²⁺ dCaAP)** |
| **H4: Output event representation too restrictive** | Single-neuron (`n0`) vs population (`all num_out`) spike-count and spike-timing decoders on identical WP2 trials | Population spike timing improves decoding over single-neuron by **+0.045** on P3-H (`0.625 → 0.670`) and up to **+0.100** on original P3 (`0.575 → 0.675`), but still leaves a **25–40 percentage-point deficit** below `s5_ais_v_4w`. | Biological circuits use population + timing codes, not single-spike rate alone; however, population readout cannot recover information when 30–59% of trials are silent. | **PARTIALLY SUPPORTED (Secondary; insufficient alone)** |
| **H5: Downstream synaptic transmission independently insufficient** | Isolated `DynamicSynapseV1` + receiving `UnifiedNeuronV1` unitary EPSP, latency, PPR, and 10–80 Hz convergent trains (Exp 5D) | **Isolated Exp 5D:** Unitary somatic EPSP = **2.724 mV** (onset latency **1.5 ms**, rise 10–90% **7.0 ms**, half-width **29.0 ms**), **NMDA inactive** in Phase 5 default. Heavy depression: **PPR = 0.54 (10 ms), 0.60 (20 ms), 0.70 (50 ms), 0.79 (100 ms), 0.89 (200 ms)**. Even **8 convergent synapses at 80 Hz** peak at +15.69 mV somatic EPSP with **0 receiving spikes** (depression + 275 pA rx rheobase). | **Planert et al. 2025/2026** (human L2/3): unitary EPSP **0.31–1.14 mV**, PPR **0.87–1.33**. **Oláh et al. 2025**: synaptic latency **1.1 ms**. **Hunt et al. 2023**: 0% failure rate, **~23% NMDA** amplitude contribution. | **NUANCED / MIXED (Not dead on single spike, but over-depressing, lacks NMDA, and fails multi-synapse recruitment)** |
| **H6: Routing or inhibition blocking signals** | Audit of `g_gaba_a` in Phase 5 network + WP2 fixed-vs-learned routing AIS margins & silent fractions | **Inhibition:** `g_gaba_a ≡ 0.0` in Phase 5 network (**falsified** as cause of silence). **Learned routing:** shifts silent-trial AIS margin from **+2.0..+2.9 mV** (fixed) down to **-4.6..-6.2 mV** (learned) on P3-H, raising silence from 28.5% to 42.5–55.5% and cutting downstream EPSP from ~14.6 mV to ~2.4 mV. | **Shapson-Coe et al. 2024** (H01) & **Peng et al. 2024**: human L2/3 connectivity is sparse, directed, and distinct from synaptic efficacy; aggressive unconstrained routing destabilizes functional scaffolds. | **INHIBITION FALSIFIED; LEARNED ROUTING CONFIRMED AS CO-FACTOR** |

---

### 1.1 Mechanistic Audit: Why Fixed-Routing Silent Trials Cross `v_thresh_ais_mV` (+1.7 to +2.9 mV) Without Spiking

**Measured facts (Exp 5A convergence & current-balance audit; no default-path changes):**
1. **Not a numerical, integration-step, detection-cutoff, or refractory/reset bug:** Re-running the two isolated sub-runaway pulses across a **25× finer time step** (`dt = 0.25 ms, substeps = 4` → `dt = 0.05 ms, substeps = 4` → `dt = 0.01 ms, substeps = 10`) converges smoothly to **0 spikes** at every resolution:
   - `20 ms @ 400 pA`: `V_ais_max = -38.10 → -37.90 → -37.86 mV` (`+5.90 → +6.10 → +6.14 mV` above `V_T`), **0 spikes**.
   - `40 ms @ 300 pA`: `V_ais_max = -39.30 → -39.25 → -39.24 mV` (`+4.70 → +4.75 → +4.76 mV` above `V_T`), **0 spikes**.
2. **Exact AdEx ODE current balance at `V_T = -44.0 mV`:** With `E_L = -71.0 mV`, `g_L,ais = 1.0 nS`, `ΔT = 2.0 mV`, at `V_ais = V_T`:
   - `I_leak = -g_L (V_T - E_L) = -27.00 pA`
   - `I_exp = +g_L ΔT exp(0) = +2.00 pA`
   - Net intrinsic current at `V_T` (even with `w_a = 0`) is **`-25.00 pA`**.
3. **Autonomous runaway point & opposing currents:** Zero-input autonomous runaway (`I_exp >= |I_leak|`, `w_a = 0`, `I_axial = 0`) does not occur until **`V_ais >= -38.40 mV` (`+5.60 mV` above `V_T`)**. In addition, adaptation `w_a` opposes depolarization by `-4.5 to -8.9 pA`, and once `V_ais > V_soma` the soma (`g_axial = 40.0 nS`) acts as an axial sink (`I_axial = -4.5 to -14.0 pA` at peak on the `20 ms @ 400 pA` pulse).

**Interpretation (kept strictly separate from measurement):**
In the AdEx equations, `v_thresh_ais_mV` (`V_T`) is the exponential-slope reference point rather than a hard spike threshold. Brief synaptic transients that exceed `V_T` by `+1.7 to +2.9 mV` remain below the `+5.60 mV` autonomous runaway separatrix and therefore legitimately repolarize under leak, `w_a`, and somatic axial load. This confirms the solver and spike detector are numerically sound (no patch warranted) while reinforcing **H1** as a biological modeling limitation of single-compartment AdEx relative to fast distal-AIS NaV1.6 initiation.

---

## 2. Mathematical Specification Only: Two-Region Conductance-Based AIS Comparison Candidate

> **Governance note:** Specified mathematically for Phase 5C.6 review **only**. **Not implemented, not merged, not tuned.** Default AdEx AIS remains completely unchanged.

To test H1 directly against human L2/3 electrophysiology (Tian et al. 2014; Mittermaier et al. 2024; Oláh et al. 2025; DANDI:002018 current-clamp waveforms), a candidate opt-in two-region AIS replaces the single AdEx compartment with two coupled axonal compartments:
- **Proximal AIS (`p`, 9–14 µm from soma, Tian et al. 2014):** enriched in higher-threshold **NaV1.2** (supporting somatic backpropagation and somatic AP shape).
- **Distal AIS (`d`, 25–29 µm from soma, Tian et al. 2014):** enriched in lower-threshold **NaV1.6** (primary spike-initiation zone) + **Kv1** potassium channels (Mittermaier et al. 2024) for rapid repolarization and temporal precision, plus an explicit optional inhibitory conductance slot `g_GABA,d` for future axo-axonic PV cartridge modeling (Shapson-Coe et al. 2024; off by default).

### Governing Equations
For somatic voltage `V_s`, proximal AIS voltage `V_p`, and distal AIS voltage `V_d`:
```text
C_p dV_p/dt = -g_L,p (V_p - E_L) + g_ax,sp (V_s - V_p) + g_ax,pd (V_d - V_p)
              - g_Na12 m_12^3 h_12 (V_p - E_Na) - g_K,p n_p^4 (V_p - E_K)

C_d dV_d/dt = -g_L,d (V_d - E_L) + g_ax,pd (V_p - V_d)
              - g_Na16 m_16^3 h_16 (V_d - E_Na) - g_Kv1 n_Kv1^4 h_Kv1 (V_d - E_K)
              - g_GABA,d (V_d - E_GABA)
```
with standard Hodgkin–Huxley first-order gating kinetics `dx/dt = (x_∞(V) - x) / τ_x(V)` where:
- **NaV1.6 half-activation** `V_{1/2, Na16}` is hyperpolarized by **~8–15 mV** relative to **NaV1.2** `V_{1/2, Na12}` (human/cortical literature range; to be constrained against DANDI:002018 training-partition waveforms only, preserving donor splits).
- **Spike event emission:** Upward crossing of `V_d >= V_detect` (e.g., 0 mV) with natural Na⁺ inactivation + Kv1 repolarization (eliminating artificial sub-runaway AdEx failures on brief transients), propagating downstream with human-grounded axonal + synaptic latency (Oláh et al. 2025: 0.33 ms soma-to-axon + 1.1 ms synaptic).

---

## 3. Architecture Research Maturity Standard Assessment (Post-Phase 5C.5)

Assessed under Damian's 5-level **Architecture Research Maturity Standard** (evidence levels, not deadlines; publication at the level actually demonstrated, preserving negative findings), keeping **Track A (Biological Correspondence)** and **Track B (AI Utility)** strictly separate.

**Overall Standing:** **Level 2 achieved (Functional Proof of Concept); Level 3 emerging (Integrated Experimental Architecture)** — Phase 5C.5 materially advances reproducibility, instrumentation, and failure-mode characterization without prematurely claiming Level 3 integrated transmission or consolidation.

| Evaluation Dimension | Track A: Biological Correspondence | Track B: AI Utility | Evidence Basis (Phase 5C.5) |
|---|---|---|---|
| **1. Architectural novelty** | Demonstrated under controlled conditions | Demonstrated under controlled conditions | Configurable multi-compartment neuron + DynamicSynapse + passive EEG/ECG-inspired telemetry + snapshot-isolated eval. |
| **2. Mathematical validity** | Demonstrated under controlled conditions | Demonstrated under controlled conditions | Bitwise scalar/batched parity, 0.0 default-path diff vs `c6c8ea0`, Rayleigh spectral guard, verified snapshot SHA-256. |
| **3. Functional capability** | Exploratory evidence | Demonstrated under controlled conditions | Dendritic dCaAP amplifies AB/BA order contrast 13–270× (Exp 5C); AIS spike initiation fails brief transients (Exp 5A). |
| **4. Integration** | Failed or inconclusive | Failed or inconclusive | Internal dendritic/somatic/AIS-voltage computation does not yet propagate through spikes to downstream neurons (0.00 rx spikes). |
| **5. Learning & adaptation** | Exploratory evidence | Demonstrated under controlled conditions | Online readout and dendritic representations learn P2/P3/P3-H; learned routing degrades AIS margin (-4.6 to -6.2 mV). |
| **6. Transfer & generalization** | Not investigated | Demonstrated under controlled conditions | P2 B2_1 positive ΔAULC (+0.0617, 13/15 seeds, CI > 0) confirmed under independent mode. |
| **7. Retention** | Exploratory evidence | Failed or inconclusive | Independent mode proves P2 forgetting (+0.0300, 6/15 > 0.03, fresh +0.0700) is genuine, not an eval-order artifact. |
| **8. Efficiency** | Not investigated | Demonstrated under controlled conditions | WP3 telemetry measures wall-clock latency, throughput, RAM/allocations, spikes per useful trial, and outcome correlations; energy honestly flagged unavailable without hardware sensor. |
| **9. Reproducibility** | Demonstrated under controlled conditions | Demonstrated under controlled conditions | Append-only ledger, SHA-256 manifests, locked confirmation seeds 901–910, donor-grouped DANDI:002018 audit (raw NWBs excluded), deterministic replay tests. |
| **10. Biological correspondence** | Exploratory evidence | *(Track A primary)* | WP4 26-claim human dossier + DANDI:002018 audit + WP5 synapse audit expose exact gaps: AdEx sub-runaway, over-depressing PPR (0.54–0.79 vs 0.87–1.33), missing NMDA, missing Na⁺ dendritic spikes. |

---

## 4. Recommended Next-Experiment Order (For Damian's Review — Not Implemented)

1. **First priority (H1):** Prototype the opt-in two-region conductance AIS (NaV1.2 / NaV1.6 + Kv1) and validate against DANDI:002018 training-partition waveforms (Track A) and P3-H Stage 5→6 transmission (Track B).
2. **Second priority (H5):** Calibrate an opt-in human-L2/3-grounded `DynamicSynapse` profile (Planert EPSP/PPR + Hunt NMDA contribution + Oláh 1.1 ms latency) and re-test isolated multi-synapse recruitment.
3. **Third priority (H3 & H6):** Evaluate opt-in regenerative Na⁺ dendritic propagation (Gooch 2022) separately from Gidon Ca²⁺ dCaAP, and constrain learned routing with a stable connectivity scaffold.

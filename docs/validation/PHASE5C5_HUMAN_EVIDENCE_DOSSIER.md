# Phase 5C.5 WP4 — Human biological evidence dossier (AIS, dendrite, axon)

**Status:** research only, development context. The repository was not modified. Seeds 901–910 remain locked; nothing is frozen or tagged.
**Companion files:** `PHASE5C5_HUMAN_EVIDENCE_CLAIMS.json` (one record per claim), `PHASE5C5_DANDI002018_AUDIT.md`.
**Date:** 2026-12-30 (America/Indianapolis).

## How to read this dossier

- **Direct human** findings are kept apart from **rodent/other animal** findings.
- **Established** = reported by the source. **Competing interpretation** = published findings that disagree; no side is chosen. **Engineering hypothesis** = an idea for the model, not a biological result.
- **Read depth** is stated. Where only an abstract was read, it says so, and numbers not in the abstract are marked unavailable.
- Citation note: the brief calls the 2014 human AIS paper "Zhang et al. 2014" (PMID 25294986). The paper's authors are Tian, Wang, Ke, Guo and Shu. It is cited here as Tian et al. 2014.

## Model reference used for "can it constrain the model"

From `docs/mathematical_specifications/Unified_Artificial_Neuron_v1.0_Mathematical_Specification.md` at `d5248b6`: default K=2 gives four compartments (`dend_0`, `dend_1`, `soma`, `ais`) with symmetric coupling dendrites ↔ soma ↔ AIS. Spike initiation is an AdEx equation at the AIS only, with reset, spike-triggered adaptation and a refractory clamp; the soma is not reset and dendritic backpropagation is off by default. Dendritic modes: `linear`, `gidon_dcaap`, `gooch_na`. Output is a discrete spike. DynamicSynapse uses deterministic Tsodyks–Markram STP (u, x) with AMPA/NMDA/GABA_A interfaces.

## Topic 1 — Proximal vs distal AIS organization (direct human)

Tian et al. 2014 (full text). In human L3 pyramidal cells, Pan-NaV staining was strong along the whole AIS except at the two ends: the proximal end (0–7 µm from the soma) and the distal end (41–45 µm), where intensity was 50–80% of peak (n=113 AIS, five epileptic subjects; n=62, four non-epileptic subjects, similar profile). No Na+ channel signal was detected at the soma or proximal dendrites. This supports treating the AIS as a specialized compartment about 40–45 µm long in these cells. Limitation: fluorescence, not channel density.

## Topic 2 — NaV1.2 vs NaV1.6

**Direct human (Tian et al. 2014, full text).** In L3b pyramidal cells both subtypes were present along the AIS, but NaV1.2 peaked 9–14 µm from the soma (n=57, five epileptic subjects) and NaV1.6 peaked 25–29 µm from the soma (n=62). The same segregation was seen in non-epileptic tissue. NaV1.1 was not detected at pyramidal AIS. At nodes of Ranvier, 81.6 ± 4.5% were NaV1.6-positive and 28.7 ± 2.3% NaV1.2-positive (three subjects); co-expression could not be tested. Anatomy only: no human recording of the initiation site was reported.

**Rodent (abstract only).** Hu et al. 2009 (rat prefrontal L5 pyramidal): half-activation voltage fell by up to 14 mV with distance from the soma along the AIS; distal low-threshold NaV1.6 promotes initiation, proximal high-threshold NaV1.2 promotes backpropagation. Kole et al. 2008: AIS Na+ channel density about 50 times proximal dendrites; models needed about 2,500 pS/µm² at the AIS. These are not human L2/3 measurements.

**Engineering hypothesis:** a configurable two-region AIS (proximal and distal effective dynamics) is a comparison candidate only. Nothing here justifies changing the default engine.

## Topic 3 — Potassium channels in AIS repolarization

**Gap.** No Kv1 or Kv7 source was read. A search hit, "Axons of human layer 2 & 3 pyramidal neurons contain Kv1 potassium channels that show slow inactivation in the subthreshold voltage range" (Nature Communications, doi prefix s41467-024-53901-2), was seen but not opened. No values are recorded. The AdEx AIS represents repolarization only through reset and adaptation, so this topic remains unconstrained.

## Topic 4 — Dendrite → soma → AIS coupling

**Direct human, Mohan et al. 2015 (full text).** Human temporal L2/3 pyramidal total dendritic length median 14,533 µm (IQR 12,595–16,570, n=60) vs mouse 5,317 µm (n=15). Passive modeling found larger forward and backward attenuation in human, about 1.5-fold more dendritic-to-soma attenuation. The paper notes that dendritic load modulates AP onset shape at the AIS (citing Eyal et al. 2014).

**Direct human, Goriounova et al. 2018 (partial full text).** Larger dendrites are associated with faster AP onset; the text states human pyramidal neurons have faster AP onsets than rodent. Quantitative onset values were not extracted.

**Competing interpretation — membrane capacitance, preserved without choosing a side:**
- Eyal et al. 2016 (full text): human L2/3 Cm 0.51 ± 0.11 µF/cm² (mean ± SD, n=5 nucleated patches); mouse 0.83 ± 0.34 (n=7).
- Gooch et al. 2022 (preprint full text): human L2/3 Cm 0.98 ± 0.03 µF/cm²; rat 0.97 ± 0.04; P=0.91.

The project's lumped C_eff (median 203 pF) does not resolve this.

**Model constraint:** these constrain the effective dendritic load and axial coupling of the reduced dendrites, and make AP onset rapidness a waveform target. They do not fix coupling conductances.

## Topic 5 — Human dendritic Na+ and Ca2+ spikes (distinct mechanisms, disagreement preserved)

**Gidon et al. 2020 (abstract only).** Human L2/3 dendrites showed calcium-mediated dendritic APs (dCaAPs) that were graded: amplitude maximal at threshold-level stimuli and dampened for stronger stimuli. They supported classification of linearly nonseparable inputs. Sample size and amplitudes: unavailable (full text not accessed).

**Gooch et al. 2022 (preprint full text).** Dendritic sites >200 µm from the soma produced threshold dendritic spikes in 22 of 35 human L2/3 neurons (dendrite rheobase 0.56 ± 0.03 nA, soma rheobase 0.50 ± 0.03 nA). With EPSP-shaped input, somatic AP threshold was −62.8 ± 1.1 mV when driven by dendritic spikes vs −50.6 ± 0.6 mV for somatic drive. Over sEPSP trains, 2021 of 2414 APs were driven by dendritic spikes; in <25% of neurons the first dendritic spike failed to drive output. TTX blocked the spikes. In TTX plus 4-AP, Ca2+ electrogenesis appeared and was blocked by Cd2+ (n=5); the authors say this resembles the previously reported dCaAPs and that K+ channels suppress it under control conditions.

Both are direct human findings on different mechanisms. Gidon's dCaAPs were recorded without K+ blockade; Gooch's interpretation does not by itself overturn them. No side is chosen. The model's `gidon_dcaap` and `gooch_na` modes should be evaluated separately.

## Topic 6 — Axonal propagation and output coding

**Gap.** Only nodal Na channel identity (Topic 2) was read. Gooch reports backpropagation (antidromic) velocities of 0.23 m/s human (n=65) and 0.21 m/s rat (n=37); these are not orthodromic output propagation. Orthodromic human axonal conduction velocity: unavailable. The model has no axon; output is a discrete event, and delay appears only as synaptic delay.

## Topic 7 — Human pyramidal excitability and firing patterns

**Planert et al. 2025/2026 (partial full text).** Human middle temporal gyrus L2/3: 1,479 neurons recorded, 1,214 passed QC; 901 neurons from 22 patients in the cellular-property analysis (LowRin 293, DoubSpk 27, FastAP 136, SlowAP 445). Mean connection probability 15.8% (1,094 of 6,911). The brief's type-pair ranges (7–26% connectivity, EPSP 0.31–1.14 mV, PPR 0.87–1.33) were not re-verified here.

**Allen human patch-seq / Dalley et al. 2026.** Project cohort: 259 acute L2/3 IT cells, 67 donors; feature medians include rest −71.014 mV, Rin 103.123 MΩ, tau_m 19.558 ms, AP threshold −38.250 mV, AP width 0.940 ms. Feature-level only so far.

**Downstream synapse context, Hunt et al. (partial full text).** Human pyramidal connections: 0% vs 25% failure (human vs mouse); AP5 reduced EPSP amplitude in all 7 human connections, on average 23%. Relevant to H5 and to DynamicSynapse, whose deterministic STP does not produce trial-level failures.

**Peng et al. 2024:** not read in this pass.

## Topic 8 — AIS-targeted inhibition

**H01, Shapson-Coe et al. 2024 (full text).** Of 133,704,881 synapses with identified postsynaptic component, dendrites 99.4%, AIS 0.197%, soma 0.394%. Detection miss rates 11% excitatory and 35% inhibitory; false discovery 3.2% and 2.7%. Inhibitory counts are therefore undercounted.

**Tian et al. 2014 (full text).** PV-positive cartridges (presumed chandelier) innervated the distal NaV1.6-enriched AIS, not the proximal NaV1.2 region (n=367 AIS, three subjects; L4 PV peak 16 µm vs NaV1.6 peak 15 µm, n=142). Anatomical only; the physiological effect of human chandelier input was not read.

AIS inhibition is a structural feature to investigate, not an explanation for underfiring.

## Relevance to the transmission bottleneck

The evidence supports that the human AIS is spatially and molecularly specialized and that dendritic load shapes AP onset. It does not show that the AdEx AIS is the cause of the 5C.5 silence (41–67% silent trials), and it does not support forcing spikes or lowering thresholds. Distinguishing H1–H6 needs the instrumented pathway measurements and waveform-level comparison with human traces.

## Gaps

- Topic 3 potassium channels: not read.
- Topic 6 orthodromic propagation: not found.
- Gidon 2020 full text not accessed.
- Peng 2024 not read.
- Human chandelier physiology not read.
- DANDI:002018 files not downloaded or opened (see audit).


---

## Follow-up update (2026-12-30): literature gaps

Human and animal evidence stay separate. Both open disagreements are unchanged: membrane capacitance (Eyal 2016 0.51 ± 0.11 µF/cm² vs Gooch 2022 preprint 0.98 ± 0.03 µF/cm²) and human L2/3 dendritic spikes (Gidon 2020 dCaAPs vs Gooch 2022 Na+ spikes).

**Topic 3, potassium channels.**
- Human, axonal (full text): Mittermaier et al. 2024, Nat Commun, doi:10.1038/s41467-024-53901-2, PMC11638263. Axonal bleb voltage clamp in human L2/3 pyramidal neurons. The outward K+ current had half-maximal activation at −7 mV (slope 24) and half-maximal inactivation at −43 mV (slope 13). These voltages are not corrected for the −15 mV liquid junction potential. Dendrotoxin-I reduced the peak current by 55% ± 6% (n=5), which points to Kv1-containing channels. Inactivation τ1 = 120 ms and τ2 = 1.3 s. Subthreshold depolarization reduced the axonal AP overshoot by 15 ± 4% (n=13). This is axonal, not AIS-localized.
- Human, AIS, interneurons only (abstract only): human fast-spiking interneurons have a lower AP threshold than mouse, attributed to fewer Kv1.1/Kv1.2 channels at the AIS (PLoS Biol 2025, doi:10.1371/journal.pbio.3003549, PMID 41370321). This is not pyramidal evidence.
- Human, AIS, other molecule (partial full text): LRRC37B, a hominid-specific receptor, sits selectively at the AIS of human cortical pyramidal neurons and is associated with lower excitability (Libé-Philippot et al. 2023, Cell, doi:10.1016/j.cell.2023.11.028). It is not a potassium channel.
- Rodent: Kole, Letzkus and Stuart 2007, Neuron, "Axon initial segment Kv1 channels control axonal action potential waveform and synaptic efficacy" (PMID 17698015), was not read. It is listed only as a lead.
- Kv7/KCNQ at the human pyramidal AIS: no source found.

**Topic 4, Goriounova et al. 2018 (full text, partial).** Onset rapidity is the slope of the AP derivative at 10 mV/ms. In model APs, onset rapidity correlated with total dendritic length (r = 0.4, R² = 0.16; the figure legend gives R² = 0.36). In recordings (31 subjects, 129 neurons), maximum rise speed correlated with onset rapidity (r = 0.79, n = 60). At 20–40 Hz, rise speed was 338.4 ± 26.03 mV/ms for IQ > 100 and 268.1 ± 12.20 mV/ms for IQ < 100. No absolute onset-rapidity value in ms⁻¹ was found in the text.

**Topic 5, Gidon et al. 2020.** Still abstract only. The Science page shows only the abstract, and the Zenodo author manuscript returned HTTP 403.

**Topic 6, axonal conduction (full text).** Oláh et al. 2025, eLife, doi:10.7554/eLife.93781, PMC12021416. Axonal AP propagation speed was 0.851 ± 0.387 m/s in human L2/3 pyramidal cells (n=9) and 0.848 ± 0.291 m/s in rat (n=8), p = 0.282. Soma-to-axon latency was 0.327 ± 0.123 ms in human and 0.333 ± 0.211 ms in rat. Pyramidal-to-pyramidal synaptic latency was 1.102 ± 0.408 ms in human (n=5) and 1.09 ± 0.375 ms in rat (n=6). The measurements cover short local axon segments recorded at cut-end blebs.

**Topic 8, human chandelier/axo-axonic cells.** Kisvárday et al. 1986 (abstract only, PMID 3029627) is anatomy only: two human axo-axonic cells with 269 and 86 bouton rows on pyramidal AIS. No human paired-recording physiology of axo-axonic cells was found, including searches for Szegedi, Molnár and Tamás. This remains unresolved.

**Peng et al. 2024** (abstract only, doi:10.1126/science.adg8828). In human temporal L2/3, reciprocity was randomly distributed, synaptic strength was independent of connection probability, and the topology was directed and mostly acyclic. The full text was not accessible.

**DANDI sample and donor mapping:** see PHASE5C5_DANDI002018_AUDIT.md.

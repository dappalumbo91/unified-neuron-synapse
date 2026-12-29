# Adaptive Maintenance, Self-Diagnosis and Structural Refinement

**Project:** Unified Neuron-Synapse Architecture (UAN)
**Author of the research direction:** Damian Arthur Palumbo
**Track:** B (adaptive maintenance and refinement), run in parallel with Track A (Phase 5 transfer learning)
**Status:** Research and design only. This document does not authorize implementation of any self-modifying mechanism. No core code, tests, protocols, reports or ledger records were changed to produce it.
**Date:** 2026-12-28

> **Governing objective.** Continue development toward a unified general-purpose AI architecture capable of learning, transferring knowledge, adapting, retaining information, and ultimately providing an alternative to conventional neural-network architectures. Biological mechanisms inform the computational design. The ultimate objective remains general-purpose intelligence.

> **Rule status.** Every threshold, gate, window length, persistence criterion or acceptance rule that appears in this document is a **proposal only**. None of them is adopted. Proposed rules are collected in [Section 6](#6-open-questions-for-damian), and each one needs Damian's decision before it is used.

---

## 0. Purpose and scope

So far the project has studied how neurons process information (K2 compartments, AdEx adaptation), how synapses learn (STP, three-factor STDP with the A5 guards, consolidation hooks) and how circuits coordinate (context-gated columns, dendritic routing). A growing learning system needs one more capability: it must be able to **monitor the condition of its own learned organization, recognize when that organization has become ineffective, work out why, and improve or reorganize it without destroying useful knowledge**.

Damian's key requirement shapes the whole design:

> The system needs to understand the difference between a problem with a connection, a problem with a neuron, a problem with a representation, and a problem with the overall network organization. Otherwise, an automatic repair mechanism might respond to a representational problem by modifying perfectly healthy synaptic weights.

The project's own history shows why this matters. In the Phase 3B partial-conflict case, A5 STDP had learned clean weight separation, yet the network still failed because of how inputs were routed to dendrites and how the readout was formed ([Phase 3B report](../validation/V0_8_0_PHASE3B_ROUTING_REPORT.md), Section 2). A controller that reacted to the errors by changing weights would have been acting on healthy synapses.

This document covers:

1. Biological foundations, with verified citations and each claim labeled by evidence category (Section 1).
2. A failure taxonomy built from the project's observed failures (Section 2).
3. A proposed seven-stage refinement-controller architecture, with a mathematical sketch of each stage (Section 3).
4. Experimental requirements for testing the controller on the observed failures (Section 4).
5. Research priority relative to Phase 5 (Section 5).
6. Open questions for Damian (Section 6).

---

## 1. Biological foundations

### 1.1 Evidence categories

Every biological or design claim below carries one of four labels:

| Label | Meaning |
|---|---|
| **[EO] Established observation** | A finding reported by the cited experimental or theoretical source and widely treated as established for the preparation studied. "Established" is always limited to the species, age, brain region and method of that source. |
| **[CI] Competing interpretation / open question** | A point where sources disagree, where the mechanism is unsettled, or where a finding in one setting (for example development or disease) has not been shown to hold in another (for example healthy adult circuits). |
| **[CA] Computational abstraction** | A mathematical or algorithmic formalization of a biological idea, whether from the cited literature or from this project's existing model. |
| **[EH] Engineering hypothesis** | A proposal for this architecture that has not been tested. It is not a biological claim and not a result. |

Citations were checked against Europe PMC records (title, authors, journal, year, DOI, PMID, PMCID where available) on 2026-12-28. Claim summaries are based on the abstracts retrieved from those records. Where a record had no abstract, that is noted.

### 1.2 Homeostatic synaptic scaling and intrinsic excitability regulation

- **[EO]** In cultured neocortical neurons, chronically blocking activity increased the amplitude of miniature excitatory postsynaptic currents, and blocking inhibition first raised firing and then, over about 48 hours, was followed by a decrease in miniature EPSC amplitudes and a return of firing toward control. The changes were at least partly postsynaptic and appeared to scale each synapse in proportion to its initial strength. Turrigiano GG, Leslie KR, Desai NS, Rutherford LC, Nelson SB (1998). *Activity-dependent scaling of quantal amplitude in neocortical neurons.* Nature 391:892–896. DOI [10.1038/36103](https://doi.org/10.1038/36103); [PubMed 9495341](https://pubmed.ncbi.nlm.nih.gov/9495341/).
- **[EO]** Cultured cortical pyramidal neurons deprived of activity for two days became more sensitive to current injection through selective regulation of voltage-dependent conductances, which promotes stability of firing. Desai NS, Rutherford LC, Turrigiano GG (1999). *Plasticity in the intrinsic excitability of cortical pyramidal neurons.* Nature Neuroscience 2:515–520. DOI [10.1038/9165](https://doi.org/10.1038/9165); [PubMed 10448215](https://pubmed.ncbi.nlm.nih.gov/10448215/).
- **[EO]** Synaptic scaling adjusts the strength of a neuron's excitatory synapses up or down to stabilize firing. Evidence suggests neurons sense their own firing through calcium-dependent sensors that regulate glutamate-receptor trafficking. Turrigiano GG (2008). *The self-tuning neuron: synaptic scaling of excitatory synapses.* Cell 135:422–435. DOI [10.1016/j.cell.2008.10.008](https://doi.org/10.1016/j.cell.2008.10.008); [PubMed 18984155](https://pubmed.ncbi.nlm.nih.gov/18984155/); [PMC2834419](https://pmc.ncbi.nlm.nih.gov/articles/PMC2834419/).
- **[CI]** Homeostatic mechanisms operate over different temporal and spatial scales, including local synaptic and network-wide excitation/inhibition adjustments. Dozens of molecular pathways have been implicated, but a clear picture of how homeostatic feedback is organized at the molecular level has not emerged. Turrigiano G (2012). *Homeostatic synaptic plasticity: local and global mechanisms for stabilizing neuronal function.* Cold Spring Harbor Perspectives in Biology 4:a005736. DOI [10.1101/cshperspect.a005736](https://doi.org/10.1101/cshperspect.a005736); [PubMed 22086977](https://pubmed.ncbi.nlm.nih.gov/22086977/); [PMC3249629](https://pmc.ncbi.nlm.nih.gov/articles/PMC3249629/).
- **[EO]** Review of homeostatic plasticity during development. Turrigiano GG, Nelson SB (2004). *Homeostatic plasticity in the developing nervous system.* Nature Reviews Neuroscience 5:97–107. DOI [10.1038/nrn1327](https://doi.org/10.1038/nrn1327); [PubMed 14735113](https://pubmed.ncbi.nlm.nih.gov/14735113/). This record has no abstract in Europe PMC, so no specific claim is drawn from it here.
- **[CA]** Multiplicative scaling of all excitatory inputs to a neuron, and a slow shift of intrinsic excitability or spike threshold toward a target activity level, are standard abstractions of these findings.
- **[EH]** A surveillance process could track per-neuron and per-compartment firing, inactivity, saturation and excitation/inhibition balance over long windows, and could recommend slow, bounded corrections only when a deviation persists. The project's own record is a caution here: in v0.7.1, the threshold-homeostasis variant `A4_HomeostasisOnly` did **not** clear the Cap 3 deadlock (0/10 seeds above 0.75; [v0.7.1 remediation report](../validation/V0_7_1_REMEDIATION_REPORT.md), Section 2.2). Homeostatic correction is therefore not assumed to be the right repair for every activity failure.

### 1.3 Metaplasticity and adaptive plasticity thresholds

- **[EO]** Metaplasticity is persistent plasticity that is induced by activity but expressed as a change in the ability to induce later plasticity such as LTP or LTD, rather than necessarily as a change in transmission. It complicates the interpretation of phenomena such as saturation. Abraham WC, Bear MF (1996). *Metaplasticity: the plasticity of synaptic plasticity.* Trends in Neurosciences 19:126–130. DOI [10.1016/S0166-2236(96)80018-X](https://doi.org/10.1016/S0166-2236(96)80018-X); [PubMed 8658594](https://pubmed.ncbi.nlm.nih.gov/8658594/).
- **[EO]** Plasticity needs tight regulation so that it occurs to the proper extent at the proper time, and activity-dependent metaplasticity helps implement these constraints. Abraham WC (2008). *Metaplasticity: tuning synapses and networks for plasticity.* Nature Reviews Neuroscience 9:387. DOI [10.1038/nrn2356](https://doi.org/10.1038/nrn2356); [PubMed 18401345](https://pubmed.ncbi.nlm.nih.gov/18401345/).
- **[CA]** The BCM theory makes the change in a synapse depend on instantaneous pre- and postsynaptic activity and on a slowly varying time average of postsynaptic activity, with a nonlinear dependence that yields selectivity. This sliding modification threshold is a model, not a direct observation. Bienenstock EL, Cooper LN, Munro PW (1982). *Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex.* Journal of Neuroscience 2:32–48. DOI [10.1523/JNEUROSCI.02-01-00032.1982](https://doi.org/10.1523/JNEUROSCI.02-01-00032.1982); [PubMed 7054394](https://pubmed.ncbi.nlm.nih.gov/7054394/); [PMC6564292](https://pmc.ncbi.nlm.nih.gov/articles/PMC6564292/).
- **[CI]** Which molecular mechanisms implement metaplasticity in which circuits, and how metaplasticity interacts with saturation, remain under study (Abraham & Bear 1996; Abraham 2008).
- **[EH]** The controller could regulate *when* a synapse or pathway is plastic: stabilizing connections that carry consolidated knowledge, and reopening plasticity where learning has stalled for reasons other than representation. This bears on the two opposing project failures of excessive updates (Cap 3 deadlock) and rigidity (Cap 7 plasticity-rigidity). Whether a metaplastic rule helps either case is untested.

### 1.4 Inhibitory plasticity and excitation/inhibition regulation

- **[EO]** Vogels and colleagues showed in models that plasticity at inhibitory synapses can establish and maintain a balance of excitatory and inhibitory currents in an experience-dependent manner. In their recurrent networks it acted as a homeostatic mechanism producing asynchronous irregular states, and it could accommodate synaptic memories. Vogels TP, Sprekeler H, Zenke F, Clopath C, Gerstner W (2011). *Inhibitory plasticity balances excitation and inhibition in sensory pathways and memory networks.* Science 334:1569–1573. DOI [10.1126/science.1211095](https://doi.org/10.1126/science.1211095); [PubMed 22075724](https://pubmed.ncbi.nlm.nih.gov/22075724/). Note that the balance mechanism itself is a modeling result supported by experimental observations cited in that paper.
- **[CI]** How inhibitory plasticity, excitatory scaling and intrinsic excitability share the work of stabilizing activity is not settled (see Turrigiano 2012 on nested mechanisms).
- **[CA]** An inhibitory STDP rule that drives a postsynaptic neuron toward a target firing rate is a computational abstraction of inhibitory plasticity.
- **[EH]** Excitation/inhibition balance could be one surveillance signal and one candidate repair at the neuronal or population level. The current UAN learning benchmarks are small excitatory circuits, so this mechanism is a longer-term item and is not proposed for near-term experiments.

### 1.5 Experience-dependent structural plasticity: spine formation, stabilization and elimination

- **[EO]** Long-term in vivo imaging shows that although overall axon and dendrite morphology is remarkably stable, experience-dependent plasticity in somatosensory and visual cortex involves cell-type-specific structural plasticity: some boutons and spines appear and disappear, with synapse formation and elimination. Holtmaat A, Svoboda K (2009). *Experience-dependent structural synaptic plasticity in the mammalian brain.* Nature Reviews Neuroscience 10:647–658. DOI [10.1038/nrn2699](https://doi.org/10.1038/nrn2699); [PubMed 19693029](https://pubmed.ncbi.nlm.nih.gov/19693029/).
- **[EO]** In mouse motor cortex, forelimb reaching training led to rapid spine formation (within an hour). New spines induced during learning were preferentially stabilized and endured after training, while selective elimination of earlier spines returned overall density toward baseline. Different motor skills were encoded by different sets of synapses. Xu T, Yu X, Perlik AJ, Tobin WF, Zweig JA, Tennant K, Jones T, Zuo Y (2009). *Rapid formation and selective stabilization of synapses for enduring motor memories.* Nature 462:915–919. DOI [10.1038/nature08389](https://doi.org/10.1038/nature08389); [PubMed 19946267](https://pubmed.ncbi.nlm.nih.gov/19946267/); [PMC2844762](https://pmc.ncbi.nlm.nih.gov/articles/PMC2844762/).
- **[EO]** Learning and novel sensory experience led to spine formation and elimination over a protracted period, and the extent of remodeling correlated with behavioral improvement. A small fraction of new spines, together with most spines formed early in development that survived elimination, were preserved over the animal's life. Yang G, Pan F, Gan WB (2009). *Stably maintained dendritic spines are associated with lifelong memories.* Nature 462:920–924. DOI [10.1038/nature08577](https://doi.org/10.1038/nature08577); [PubMed 19946265](https://pubmed.ncbi.nlm.nih.gov/19946265/); [PMC4724802](https://pmc.ncbi.nlm.nih.gov/articles/PMC4724802/).
- **[CI]** How stable spines relate to memory storage, and which rules decide which new spines are kept, are interpretations supported by correlation, not fully settled mechanisms (Holtmaat & Svoboda 2009 list open questions).
- **[CA]** Structural plasticity can be abstracted as adding, removing or reassigning edges and compartments, separate from changing the weights on existing edges.
- **[EH]** When an existing structure repeatedly limits learning, the controller could *propose* new pathways, redistributed routing or added compartments, and test them in a sandbox. The Phase 3B result is relevant: changing routing (`R2_K4_OnePerDendrite_Raw`) improved partial-conflict Task 2 acquisition but lowered Task 1 accuracy before Task 2, so a structural change can trade one capability for another ([Phase 3B report](../validation/V0_8_0_PHASE3B_ROUTING_REPORT.md), Section 1).

### 1.6 Microglial activity sensing, complement-mediated tagging and pruning

- **[EO]** In vivo two-photon imaging showed that "resting" microglia in adult neocortex continually survey their surroundings with highly motile processes, and switch to shielding behavior after blood-brain barrier disruption. Nimmerjahn A, Kirchhoff F, Helmchen F (2005). *Resting microglial cells are highly dynamic surveillants of brain parenchyma in vivo.* Science 308:1314–1318. DOI [10.1126/science.1110647](https://doi.org/10.1126/science.1110647); [PubMed 15831717](https://pubmed.ncbi.nlm.nih.gov/15831717/).
- **[EO]** C1q is expressed by postnatal neurons and localized to synapses in the postnatal CNS and retina. Mice lacking C1q or C3 showed large, sustained defects in retinogeniculate synapse elimination. Neuronal C1q is normally downregulated in the adult CNS but was upregulated and relocated to synapses early in a mouse glaucoma model. Stevens B, Allen NJ, Vazquez LE, Howell GR, Christopherson KS, Nouri N, Micheva KD, Mehalow AK, Huberman AD, Stafford B, Sher A, Litke AM, Lambris JD, Smith SJ, John SW, Barres BA (2007). *The classical complement cascade mediates CNS synapse elimination.* Cell 131:1164–1178. DOI [10.1016/j.cell.2007.10.036](https://doi.org/10.1016/j.cell.2007.10.036); [PubMed 18083105](https://pubmed.ncbi.nlm.nih.gov/18083105/).
- **[EO]** Microglia engulfed presynaptic inputs during peak postnatal retinogeniculate pruning, and engulfment depended on neural activity and on CR3/C3 signaling. Disrupting CR3/C3 caused sustained deficits in synaptic connectivity. Schafer DP, Lehrman EK, Kautzman AG, Koyama R, Mardinly AR, Yamasaki R, Ransohoff RM, Greenberg ME, Barres BA, Stevens B (2012). *Microglia sculpt postnatal neural circuits in an activity and complement-dependent manner.* Neuron 74:691–705. DOI [10.1016/j.neuron.2012.03.026](https://doi.org/10.1016/j.neuron.2012.03.026); [PubMed 22632727](https://pubmed.ncbi.nlm.nih.gov/22632727/); [PMC3528177](https://pmc.ncbi.nlm.nih.gov/articles/PMC3528177/).
- **[EO]** Review: complement proteins localize to developing CNS synapses during elimination and are required for normal wiring; the proposed function is clearance of material tagged for elimination, possibly by microglia expressing complement receptors. Stephan AH, Barres BA, Stevens B (2012). *The complement system: an unexpected role in synaptic pruning during development and disease.* Annual Review of Neuroscience 35:369–389. DOI [10.1146/annurev-neuro-061010-113810](https://doi.org/10.1146/annurev-neuro-061010-113810); [PubMed 22715882](https://pubmed.ncbi.nlm.nih.gov/22715882/).
- **[EO]** In Alzheimer mouse models, inhibiting C1q, C3 or microglial CR3 reduced early synapse loss, and adult microglia engulfed synaptic material in a CR3-dependent way when exposed to soluble amyloid-beta oligomers. Hong S, Beja-Glasser VF, Nfonoyim BM, Frouin A, Li S, Ramakrishnan S, Merry KM, Shi Q, Rosenthal A, Barres BA, Lemere CA, Selkoe DJ, Stevens B (2016). *Complement and microglia mediate early synapse loss in Alzheimer mouse models.* Science 352:712–716. DOI [10.1126/science.aad8373](https://doi.org/10.1126/science.aad8373); [PubMed 27033548](https://pubmed.ncbi.nlm.nih.gov/27033548/); [PMC5094372](https://pmc.ncbi.nlm.nih.gov/articles/PMC5094372/).
- **[CI]** The developmental role of complement and microglia in synapse elimination is well supported. Whether, and by which mechanisms, the same pathway carries out normal maintenance pruning in **healthy adult** circuits is still debated. The adult evidence cited above comes mainly from disease models, and Stevens et al. 2007 report that neuronal C1q is normally downregulated in the adult CNS. The signals that decide which synapses are tagged are also not fully settled.
- **[CA]** Surveillance, tagging of candidates, evaluation, and removal can be abstracted as separate steps, so that a "tag" is a proposal for examination and not a removal.
- **[EH]** A maintenance process could flag persistently ineffective, redundant or harmful connections for examination. Damian's qualification applies: biological pruning is not the same as repair, and inappropriate pruning can damage circuits. Removal is treated as a controlled maintenance action that must pass sandbox validation, never as an automatic improvement. No microglia-like cell type is proposed.

### 1.7 Astrocytes: synaptic maintenance, ion regulation and neurotransmitter clearance

- **[EO]** Astrocytes regulate brain development and physiology through dynamic, often bidirectional interactions with synapses, and are important for establishing and maintaining synaptic connectivity. Mechanistic understanding is still incomplete. Allen NJ, Eroglu C (2017). *Cell biology of astrocyte-synapse interactions.* Neuron 96:697–708. DOI [10.1016/j.neuron.2017.09.056](https://doi.org/10.1016/j.neuron.2017.09.056); [PubMed 29096081](https://pubmed.ncbi.nlm.nih.gov/29096081/); [PMC5687890](https://pmc.ncbi.nlm.nih.gov/articles/PMC5687890/).
- **[EO]** Astrocytes respond to synaptic activity and regulate synaptic transmission and plasticity, which is the basis of the "tripartite synapse" concept. Perea G, Navarrete M, Araque A (2009). *Tripartite synapses: astrocytes process and control synaptic information.* Trends in Neurosciences 32:421–431. DOI [10.1016/j.tins.2009.05.001](https://doi.org/10.1016/j.tins.2009.05.001); [PubMed 19615761](https://pubmed.ncbi.nlm.nih.gov/19615761/).
- **[EO]** Glutamate transporters in glial and neuronal membranes are the only significant mechanism for removing glutamate from extracellular fluid, and they are important for keeping extracellular glutamate low. They can also shape synaptic transmission. Danbolt NC (2001). *Glutamate uptake.* Progress in Neurobiology 65:1–105. DOI [10.1016/S0301-0082(00)00067-8](https://doi.org/10.1016/S0301-0082(00)00067-8); [PubMed 11369436](https://pubmed.ncbi.nlm.nih.gov/11369436/).
- **[EO]** Extracellular potassium is buffered by diffusion and by cellular uptake; the best-studied brain mechanism is spatial buffering through the glial syncytium. Kofuji P, Newman EA (2004). *Potassium buffering in the central nervous system.* Neuroscience 129:1045–1056. DOI [10.1016/j.neuroscience.2004.06.008](https://doi.org/10.1016/j.neuroscience.2004.06.008); [PubMed 15561419](https://pubmed.ncbi.nlm.nih.gov/15561419/); [PMC2322935](https://pmc.ncbi.nlm.nih.gov/articles/PMC2322935/).
- **[CI]** The extent to which astrocytes take part in information processing, as opposed to maintaining operating conditions, is an emerging view rather than a settled one (Perea et al. 2009; Allen & Eroglu 2017).
- **[CA]** Clearance and buffering can be abstracted as local regulation of the conditions in which computation happens (resource levels, accumulation of state, numerical range), separate from the learned weights.
- **[EH]** A resource and operating-condition monitor could track local conditions such as state accumulation, saturation of dynamic variables, precision mode and compute budget, instead of expecting neurons and synapses to manage every maintenance duty. This is the loosest biological analogy in this document.

### 1.8 Synaptic tagging and capture, consolidation and replay

- **[EO]** Weak tetanic stimulation, which normally produces only early LTP, produced protein-synthesis-dependent late LTP when another input to the same neuronal population had already received repeated tetanization. The proposed synaptic tag decays in less than three hours. The persistence of LTP depends on local induction events and on the neuron's prior activity. Frey U, Morris RG (1997). *Synaptic tagging and long-term potentiation.* Nature 385:533–536. DOI [10.1038/385533a0](https://doi.org/10.1038/385533a0); [PubMed 9020359](https://pubmed.ncbi.nlm.nih.gov/9020359/).
- **[EO]** Hippocampal place-cell pairs that fired together during behavior tended to fire together more often during subsequent slow-wave sleep, consistent with re-expression of recent experience during sleep. Wilson MA, McNaughton BL (1994). *Reactivation of hippocampal ensemble memories during sleep.* Science 265:676–679. DOI [10.1126/science.8036517](https://doi.org/10.1126/science.8036517); [PubMed 8036517](https://pubmed.ncbi.nlm.nih.gov/8036517/).
- **[EO]** Consolidation covers synaptic consolidation (minutes to hours) and system consolidation (much longer, with reorganization of hippocampus-dependent memories). Whether consolidation happens once or is renewed when memories are reactivated is debated. Dudai Y (2004). *The neurobiology of consolidations, or, how stable is the engram?* Annual Review of Psychology 55:51–86. DOI [10.1146/annurev.psych.55.090902.142050](https://doi.org/10.1146/annurev.psych.55.090902.142050); [PubMed 14744210](https://pubmed.ncbi.nlm.nih.gov/14744210/).
- **[EO]** Sleep supports memory consolidation; the review describes slow-wave sleep as supporting system consolidation through reactivation and redistribution, and REM sleep as possibly favoring later synaptic consolidation. Diekelmann S, Born J (2010). *The memory function of sleep.* Nature Reviews Neuroscience 11:114–126. DOI [10.1038/nrn2762](https://doi.org/10.1038/nrn2762); [PubMed 20046194](https://pubmed.ncbi.nlm.nih.gov/20046194/).
- **[CA]** The project's `FastSlowWeightsHook` (`w_eff = clip(w_slow + w_fast, w_min, w_max)`), `ImportanceProtectionHook` (`omega`) and `BudgetedReplayHook` are engineering abstractions inspired by consolidation and replay, not models of tagging and capture ([Phase 3 report](../validation/V0_8_0_PHASE3_CONTINUAL_LEARNING_REPORT.md), Section 2).
- **[EH]** Before changing or removing a connection, the controller could estimate whether it contributes to an established memory or a transferable capability, using consolidation state (`w_slow`, `omega`), replay and protected-task evaluation. Phase 3 showed that consolidation mechanisms interact: unscoped fast/slow boundary consolidation combined with context gating weakened inactive-column Task 1 weights (`T1_after` 0.8350 to 0.7625). Protection itself therefore needs checking.

### 1.9 Longer-term: activity-dependent myelination (oligodendrocytes)

- **[EO]** Optogenetic stimulation of premotor cortex in awake mice promoted oligodendrogenesis and increased myelination, and this was associated with improved motor function of the corresponding limb; blocking oligodendrocyte differentiation prevented the behavioral improvement. Gibson EM, Purger D, Mount CW, Goldstein AK, Lin GL, Wood LS, Inema I, Miller SE, Bieri G, Zuchero JB, Barres BA, Woo PJ, Vogel H, Monje M (2014). *Neuronal activity promotes oligodendrogenesis and adaptive myelination in the mammalian brain.* Science 344:1252304. DOI [10.1126/science.1252304](https://doi.org/10.1126/science.1252304); [PubMed 24727982](https://pubmed.ncbi.nlm.nih.gov/24727982/); [PMC4096908](https://pmc.ncbi.nlm.nih.gov/articles/PMC4096908/).
- **[CI]** The idea that conduction velocity is adjusted through myelin to optimize timing in circuits is presented as a developing concept. Fields RD (2015). *A new mechanism of nervous system plasticity: activity-dependent myelination.* Nature Reviews Neuroscience 16:756–767. DOI [10.1038/nrn4023](https://doi.org/10.1038/nrn4023); [PubMed 26585800](https://pubmed.ncbi.nlm.nih.gov/26585800/); [PMC6310485](https://pmc.ncbi.nlm.nih.gov/articles/PMC6310485/).
- **[CA]** Adaptive delays on connections are a possible abstraction.
- **[EH]** Longer term, adjustable conduction delays (`delay_ms` in the synapse configuration) could become a target for coordination and temporal routing. This is not proposed for near-term work.

### 1.10 From cell types to coordinated supervisory functions

Damian asked that we not create one artificial neuron type per supporting cell type, and instead ask whether their useful computational functions can be represented as coordinated supervisory mechanisms. The mapping below is an **[EH]** organizing proposal:

| Biological source | Computational function (abstraction) | Controller stage or level it informs |
|---|---|---|
| Homeostatic scaling and intrinsic excitability | Slow, bounded stabilization of activity | Surveillance (activity), candidate repair at neuronal level |
| Metaplasticity | Regulating when and how much plasticity is allowed | Candidate repair at synaptic level; protection of consolidated knowledge |
| Inhibitory plasticity | Balancing excitation and inhibition | Surveillance (E/I), population-level repair |
| Structural plasticity | Forming, stabilizing and removing connections | Candidate repair at pathway and architecture levels |
| Microglia and complement | Surveillance, tagging candidates for examination, controlled removal | Surveillance, detection, candidate repair (removal only after validation) |
| Astrocytes | Maintaining operating conditions and resources | Surveillance (operating conditions, numerical stability) |
| Synaptic tagging, consolidation, replay | Deciding what is worth preserving; re-expressing prior knowledge | Sandbox validation (replay of protected tasks), commit/rollback |
| Myelination (longer term) | Adjusting timing of transmission | Pathway-level timing, longer term |

The open question is whether these functions need separate modules or can share one surveillance record, one diagnosis step and one validation loop. This document proposes the shared design as a hypothesis to test, not a decision.

---
## 2. Failure taxonomy from observed project failures

### 2.1 Sources

The causes below are taken from the project's own reports and ledger:

- STDP silent-output deadlock: [v0.7.1 remediation report](../validation/V0_7_1_REMEDIATION_REPORT.md), Section 2; [v0.7.0 campaign report](../validation/V0_7_0_CAMPAIGN_REPORT.md); ledger record `v071_wp2_cap3_stdp_deadlock_remediation`.
- Adaptation failure: [v0.7.1 remediation report](../validation/V0_7_1_REMEDIATION_REPORT.md), Section 3.1.
- Partial-conflict ceiling: [Phase 3 report](../validation/V0_8_0_PHASE3_CONTINUAL_LEARNING_REPORT.md), Section 1; [Phase 3B routing report](../validation/V0_8_0_PHASE3B_ROUTING_REPORT.md), Sections 1–2.
- Float32 discrepancies: [v0.7.2 validation report](../validation/V0_7_2_VALIDATION_REPORT.md), Sections 1.2 and 5; [Phase 1 precision report](../validation/V0_8_0_PHASE1_PRECISION_REPORT.md), Sections 1 and 4.
- Continual-learning interference: [v0.7.2 validation report](../validation/V0_7_2_VALIDATION_REPORT.md), executive summary (Cap 7); [Phase 3 report](../validation/V0_8_0_PHASE3_CONTINUAL_LEARNING_REPORT.md), Sections 1, 4 and 5.
- Plasticity-rigidity trade-off: [v0.7.0 campaign report](../validation/V0_7_0_CAMPAIGN_REPORT.md), Cap 7; [Phase 3 report](../validation/V0_8_0_PHASE3_CONTINUAL_LEARNING_REPORT.md), Section 5 (`M2_Importance`).
- Generalization gap: [v0.7.2 validation report](../validation/V0_7_2_VALIDATION_REPORT.md) (Cap 6); [Phase 4 report](../validation/V0_8_0_PHASE4_GENERALIZATION_REPORT.md); [Phase 4B report](../validation/V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_REPORT.md); [Phase 4B review addendum](../validation/V0_8_0_PHASE4B_REVIEW_ADDENDUM.md).

### 2.2 Taxonomy

| Observed failure | Actual cause (as recorded) | Class | Secondary class |
|---|---|---|---|
| STDP silent-output deadlock (Cap 3) | Excessive plasticity updates: one negative teaching signal produced a single-trial weight step (mean max `abs(dw)` 0.841) that pinned weights to `w_min` on trial 0; the output then stopped spiking (mean 72.0 dead trials), and with no postsynaptic spikes the eligibility stayed at zero (`r = 0 => e = 0 => dw = 0`), an absorbing state. | **Synaptic dynamics** | Neuronal dynamics (loss of output activity is the symptom) |
| Adaptation failure (Cap 4, v0.7.0 pre-shift collapse) | Interaction of synaptic depression and firing threshold: strong STP depression (`u = 0.45`, `tau_rec = 120 ms`) collapsed effective EPSPs by more than 11x, and the AIS threshold was `-48.0 mV`, `4 mV` above `UAN_Fixed`'s `-52.0 mV`. Peak somatic voltage stayed below threshold, so there were zero spikes on 100% of trials and accuracy was exactly 0.500. | **Neuronal dynamics** | Synaptic dynamics (STP) |
| Partial-conflict learning ceiling (Cap 7) | Dendritic routing/representation bottleneck: default modulo routing sends channels 0 and 2 to dendrite 0 and channels 1 and 3 to dendrite 1, so on partial-conflict Task 2 both active channels of each class collide on one dendrite. A5 STDP still learned clean weight separation, but 55% of test trials ended in spike-count ties (90% of errors), and the readout never received per-dendrite voltages. | **Routing** | Representation (readout collapse) |
| Float32 learning discrepancies (precision) | Numerical precision: pure float32 kept spikes, event timing, STP, eligibility, final weights and accuracy identical to float64, but produced 179 weight-bound hit discrepancies (rate 0.0559375, above the 0.02 limit) and large reset-window voltage excursions (up to 64.96 mV) with spike-time shifts up to 0.384 ms. | **Numerical** | — |
| Continual-learning interference (Cap 7 full reversal) | Insufficient separation of competing memories: Task 2 reversed the labels of the same inputs, and shared synapses were overwritten (v0.7.2 A5 forgetting 0.5900, `T1_after` 0.2450). Separating the tasks into context-gated columns removed the forgetting (`M3_ContextGated`, `F = 0.0000`). | **Memory interference** | Routing (context-to-column assignment) |
| Plasticity-rigidity trade-off (Cap 7) | Two opposite forms. Too rigid: in v0.7.0, zero forgetting came only from failing to acquire Task 2; in Phase 3, uniform importance protection (`M2_Importance`) kept Task 1 but held Task 2 below 0.70. Too plastic: unprotected A5 acquired Task 2 on full reversal but forgot Task 1. | **Memory interference** | Synaptic dynamics |
| Generalization gap (Cap 6) | Input representation not robust enough: the baseline's largest drop was on the 1.5x rate shift. Rate normalization and a redundant dual-delay representation reduced the gap. Phase 4B then showed that a 16-parameter linear classifier given the same dual-delay representation outperformed the 16-parameter UAN, so the gain came from the representation. | **Representation** | — |

**Capacity** does not yet have a confirmed observed failure in the project record. It is kept as a class because the controller must be able to tell "the representation is adequate but there are not enough units or compartments" apart from "the representation is wrong". Whether any past failure was really a capacity limit is an open question (Section 6).

### 2.3 Details and diagnostic signals

For each failure, the signals below are ones that **would have distinguished it** from the other classes. They are candidate signals for surveillance, not adopted detectors.

**F1. STDP silent-output deadlock — synaptic dynamics.**
- Recorded chain: large single-trial `abs(dw)` → weights at `w_min` → output silent → eligibility zero → no further updates.
- Distinguishing signals: the fraction of weights sitting at `w_min` or `w_max`; the distribution of per-trial `abs(dw)` relative to the weight range; eligibility `e` at zero while the teaching signal `delta` is nonzero; output spike count falling to zero *after* weights reach a bound.
- Distinguished from F2 (adaptation): in F1 the weights moved to a bound first and silence followed; in F2 there were no spikes from the start and no learning updates were involved.
- Distinguished from F3 (routing): weights in F3 separated cleanly and outputs were active; the errors came from ties.

**F2. Adaptation failure — neuronal dynamics interacting with STP.**
- Recorded chain: depressed STP `x` plus a higher AIS threshold → peak soma voltage below threshold → no spikes.
- Distinguishing signals: zero spikes from the first trial; peak `v_soma` and `v_ais` (mV) relative to `v_thresh_ais_mV`; STP `x` well below 1 during high-rate input; weights unchanged from initialization.
- Distinguished from F1: no bound hits and no weight movement.
- Distinguished from numerical failure: the same silence appears in float64.

**F3. Partial-conflict ceiling — routing, with readout representation.**
- Recorded chain: class inputs collide on one dendrite → dendritic saturation and an idle dendrite acting as a leak sink → spike-count ties → errors, even though weights are correct.
- Distinguishing signals: per-dendrite input occupancy (which channels drive which dendrite, and how often a dendrite is idle on a class); per-dendrite peak voltage `v_dend[k]` (mV) carrying class information that the scalar spike count loses; fraction of spike-count ties; weight separation between active and inactive edges remaining clean.
- Distinguished from synaptic failure: weights are healthy. **This is the case where changing synaptic weights would be the wrong response.** The recorded fixes were routing (`R2`) and a branch-aware readout (`R1`), not weight changes.
- Distinguished from memory interference: the fresh, interference-free column of `M3_ContextGated` still reached only 0.6800 on partial-conflict Task 2, while reaching 0.8400 on full-reversal Task 2.

**F4. Float32 discrepancies — numerical.**
- Recorded: identical decisions but different bound-hit counts, and reset-window voltage differences.
- Distinguishing signals: disagreement between the run's precision mode and a float64 reference on bound hits, reset-window voltage or spike times; the recorded dtype of plasticity state; presence of NaN or Inf; drift that grows with the number of updates.
- Distinguished from all others: rerunning the same seed and inputs in `cpu_float64` removes the discrepancy.

**F5. Continual-learning interference — memory interference.**
- Recorded: Task 1 accuracy collapses after Task 2 on shared synapses; context separation preserves it.
- Distinguishing signals: Task 1 accuracy before versus after Task 2; overlap between the synapses changed by Task 2 and those that carried Task 1 (for example, sign changes or large `abs(dw)` on previously important edges); consolidation state (`w_slow`, `omega`) on those edges; whether a context signal separates the tasks.
- Distinguished from rigidity: here Task 2 *is* acquired and Task 1 is lost.

**F6. Plasticity-rigidity trade-off — memory interference, with synaptic dynamics.**
- Distinguishing signals: Task 2 acquisition low *and* Task 1 retained; weights or `omega` indicating suppressed updates; learning progress on Task 2 flat while eligibility is nonzero.
- Distinguished from F3: on a fresh column, rigidity from protection would still show suppressed weight change, whereas F3 showed clean weight separation.

**F7. Generalization gap — representation.**
- Recorded: ID accuracy high, but accuracy drops under a systematic input shift, most on the 1.5x rate change.
- Distinguishing signals: the pattern of the drop across shift types (rate, dropout, jitter); sensitivity of internal features to the shift (for example total spike count per trial); ID performance near its ceiling, so the gap reflects lost OOD performance rather than failed learning.
- Distinguished from synaptic failure: training succeeds; the loss appears only under shifted inputs.
- Note from Phase 4B: a smaller gap can come from lower ID accuracy rather than better OOD accuracy. Gap alone is not a sufficient diagnostic.

### 2.4 Design principle: match the repair to the class

**[EH]** The controller should choose candidate repairs from the diagnosed class, and should treat "change synaptic weights" as a candidate only when the diagnosis is synaptic dynamics (or a synaptic contribution to another class). For a routing or representation diagnosis, weight changes are not a candidate repair. For a numerical diagnosis, the candidate is a precision or execution change, not a learning change. For memory interference, the candidates are separation, consolidation or replay, checked against new-task acquisition.

A diagnosis is a hypothesis. The sandbox stage (Section 3) tests it: if the least-invasive repair for the diagnosed class does not help, the diagnosis is reconsidered rather than escalated to broader changes.

---
## 3. Proposed refinement-controller architecture

All of Section 3 is an **[EH]** design proposal. Nothing here is implemented.

### 3.1 Overview

The controller is a supervisory capability of the network, not a new neuron type. It reads existing model state, forms a diagnosis, proposes a candidate change, tests that change on a copy of the network, and records the outcome. It starts in **observation and recommendation mode only**: it writes reports and recommendations, and it does not modify the running network. Automatic modification would be enabled only for specific intervention types that have passed independent repeatability and regression tests, and only if Damian approves that step.

```
Surveillance -> Detection -> Diagnosis -> Candidate repair -> Sandbox validation -> Commit or rollback
                                                                 |
                                                                 v
                                                           Repair memory
                                                                 |
                                                                 +--> feeds back into Diagnosis and Candidate repair
```

Each stage has its own inputs, outputs and tests, so it can be evaluated on its own (for example, diagnosis accuracy can be measured without running any repair).

### 3.2 Levels coordinated

| Level | What can change | Examples from existing model quantities |
|---|---|---|
| Synaptic | Connection strength and plasticity | `w`, `eta`, `e_clip`, `w_min`/`w_max`, STP `u`, `x` |
| Neuronal | Intrinsic excitability and compartment behavior | `v_thresh_ais_mV`, AdEx `a_ais_nS`, `b_ais_pA`, `tau_w_ais_ms`, dendritic nonlinearities |
| Pathway | Information routing and connection patterns | `dendrite_routing` (`modulo`, `one_per_dendrite`, `all_dendrites`), `delay_ms`, edge assignment |
| Population | Which groups of neurons cooperate | columns, context-to-column map, inhibitory balance |
| Memory | What is retained and consolidated | `w_slow`, `omega`, replay buffer, consolidation scope |
| Architecture | How computational capacity is organized | `num_dendrites`, number of columns, readout mode |

Changes higher in this list are generally less invasive than changes lower down, but invasiveness also depends on how many protected tasks a change can affect. The ordering is a proposal (Section 6).

### 3.3 Existing quantities used in the sketches

| Quantity | Meaning | Unit |
|---|---|---|
| `v_dend[k]`, `v_soma`, `v_ais` | compartment membrane voltages | mV |
| `v_thresh_ais_mV` | AIS spike threshold | mV |
| `w_ais` | AdEx adaptation current | pA |
| `a_ais_nS`, `b_ais_pA` | AdEx subthreshold and spike-triggered adaptation | nS, pA |
| `c_dend_pF`, `c_soma_pF`, `c_ais_pF` | compartment capacitances | pF |
| `g_leak_*_nS`, `g_axial_*_nS`, `g_bar_nS` | leak, axial and synaptic conductances | nS |
| `u`, `x` | STP utilization and available resources | dimensionless |
| `p`, `r`, `e` | presynaptic trace, postsynaptic trace, eligibility | dimensionless |
| `delta` | trial-end teaching signal | dimensionless |
| `eta`, `e_clip` | learning rate, eligibility bound (A5) | dimensionless |
| `w`, `w_min`, `w_max` | synaptic weight and bounds | dimensionless |
| `w_slow`, `w_fast` | consolidated and labile weight components | dimensionless |
| `omega` | importance estimate per synapse | dimensionless |
| `context_to_column` | routing map from context to column | index |
| `dt_ms`, `delay_ms`, `tau_*_ms` | time step, delay, time constants | ms |

Weights and eligibility in this model are dimensionless factors on conductance; synaptic strength enters the membrane equation through conductances in nS.

### 3.4 Stage 1 — Surveillance

Collect local and network-wide measurements into a read-only record `S(t)` over windows of trials. Candidate signals:

- **Activity and firing rates:** spikes per trial per neuron and output; fraction of trials with zero output spikes; peak `v_soma`, `v_ais` and `v_dend[k]` relative to `v_thresh_ais_mV` (mV); AdEx `w_ais` (pA).
- **Synaptic state:** STP `x` and `u` during input; distribution of `w`; fraction of weights at `w_min` or `w_max`; per-trial `abs(dw)`.
- **Learning progress:** eligibility `e` when `delta` is nonzero; change in training accuracy or error over a window; fraction of updates clipped by `e_clip` or by bounds.
- **Routing utilization:** for each dendrite `k`, the fraction of trials on which it receives input, per class; idle-dendrite fraction; occupancy of columns in `context_to_column`.
- **Representation quality:** spike-count tie fraction; separability of classes using per-dendrite voltages versus scalar spike counts; sensitivity of internal features to input shifts.
- **Memory interference:** accuracy on earlier tasks before and after learning a new task; overlap of synapses changed by the new task with synapses important for earlier tasks (`omega`, `w_slow`).
- **Numerical stability:** precision mode and dtypes of plasticity state; NaN/Inf counts; bound-hit counts compared with a `cpu_float64` reference when a reference run is available; reset-window voltage excursions (mV).
- **Operating conditions and cost:** compute time, state size, parameter and edge counts.

Surveillance must not change the network. Its test is that it records the signals above without altering any trajectory (bit-identical outputs with surveillance on and off).

### 3.5 Stage 2 — Detection

Detection looks for **persistent** patterns, not isolated errors. For a signal `s` and a reference level `s_ref` (for example the value during successful learning on development data), a persistence statistic over a window of `N` trials is

`P_s = (1/N) * sum_{n in window} 1[ deviation(s_n, s_ref) ]`

and a pattern is flagged only if `P_s` stays high across several consecutive windows. Single-trial errors, single bound hits or one silent trial are recorded but do not trigger diagnosis by themselves. The values of `N`, the number of windows and the deviation definitions are proposals for Damian (Section 6).

Detection output: a list of persistent patterns, each with the signals involved, the window, and the seeds and conditions.

### 3.6 Stage 3 — Diagnosis

Diagnosis maps persistent patterns to one or more classes: **neuronal dynamics, synaptic dynamics, representation, routing, capacity, memory interference, numerical**, or **another identified class / undetermined**.

A sketch is a scoring function per class `c`:

`score(c) = sum_j  a_{c,j} * f_j(S)`

where `f_j` are normalized features built from surveillance signals, for example:

- synaptic: fraction of weights at bounds; large `abs(dw)` relative to `w_max - w_min`; `e = 0` while `delta != 0` after the output went silent.
- neuronal: zero spikes from the start; peak `v_ais` below `v_thresh_ais_mV`; low STP `x` during input.
- routing: class inputs concentrated on one dendrite; high idle-dendrite fraction for a class; clean weight separation together with many spike-count ties.
- representation: tie fraction high while per-dendrite voltages separate the classes; OOD drop concentrated on a specific shift type while ID is high.
- capacity: learning curves flat across several routing and readout variants, with representation features not separable even with more readout information. (No confirmed project case yet.)
- memory interference: earlier-task accuracy falling after new-task learning, with overlap between changed synapses and synapses important for the earlier task.
- numerical: disagreement with the float64 reference, or precision-dependent bound hits, with identical inputs and seeds.

The output is a ranked list of classes with scores, plus the evidence used. "Undetermined" is a valid output; the controller should not be forced to pick a class. The weights `a_{c,j}` must be set on development data only, and how they are set is an open question.

**Safeguard at diagnosis:** if the evidence shows healthy weights (clean separation, no bound pinning) together with routing or readout signals, the diagnosis must not be synaptic, and weight changes must not be proposed.

### 3.7 Stage 4 — Least-invasive candidate repair

For the top diagnosed class, list candidate interventions ordered from least to most invasive, and propose the first one that is allowed for that class. Illustrative candidates, drawn from interventions the project has already tested:

| Diagnosed class | Less invasive candidates | More invasive candidates |
|---|---|---|
| Synaptic dynamics | bound the update (`e_clip`, as in A1); subthreshold eligibility (A3) | change `eta`, bounds, or plasticity rule |
| Neuronal dynamics | check threshold and STP settings against the input regime | adjust excitability or adaptation parameters |
| Routing | change `dendrite_routing` | add dendrites or pathways; learned routing |
| Representation | branch-aware readout; redundant or normalized input features | new feature construction |
| Memory interference | scope consolidation to the active context; replay of protected tasks | context-separated columns |
| Numerical | use `cpu_float64` / `cuda_float64` for online plasticity | mixed precision only after separate verification |
| Capacity | — | add units, compartments or columns |

Each candidate is described as a reversible change record: what changes, at which level, which parameters or structures are affected, and how to undo it.

### 3.8 Stage 5 — Sandbox validation

The candidate is applied to a **copy** of the network, never to the running network. The copy is evaluated on:

- development data for the task where the failure was detected;
- **replay of protected tasks**: earlier tasks and capabilities that must be preserved (for example Caps 3–5 defaults, Task 1 in continual learning);
- new-task evaluation, to check that the change does not block later learning;
- generalization conditions, where applicable;
- numerical checks in the reference precision.

Seeds: development seeds only. Confirmation seeds stay reserved for final evaluation and are not used to choose or tune repairs. Model-initialization, data-generation and environment seeds are recorded separately, following Damian's Phase 5 seed decision.

### 3.9 Stage 6 — Commit or rollback

**Safeguard (Damian):** an improvement on the newest task is not the same as a genuine improvement. Every change is checked against four aspects:

1. **Prior knowledge:** performance on protected earlier tasks and capabilities.
2. **New learning:** ability to acquire the current and later tasks.
3. **Generalization:** performance under shifted or unseen conditions.
4. **Stability:** behavior across seeds, over continued learning, and across precision modes.

A sketch of the comparison between the candidate copy and the unchanged copy, for aspect `m`:

`D_m = M_m(candidate) - M_m(unchanged)`

A candidate is recommended for commit only if it improves the diagnosed problem and no aspect `m` regresses beyond what Damian decides is acceptable. Otherwise it is rolled back, and the next candidate is tried or the diagnosis is reconsidered. The acceptable regression margins, and whether aspects are combined or checked separately, are open questions (Section 6). In observation mode, "commit" means "recommend commit" in a report.

Every commit record keeps the previous state so the change can be undone.

### 3.10 Stage 7 — Repair memory

Each completed cycle stores:

- **failure signature:** the persistent patterns and surveillance features;
- **diagnosis:** class or classes, scores, evidence;
- **intervention:** the change record and its level;
- **validation conditions:** tasks, seeds (with seed types labeled), precision mode, protected tasks replayed;
- **outcome:** improvement on the diagnosed problem;
- **side effects:** regressions or trade-offs on any aspect (for example the Phase 3B Task 1 drop under `R2`);
- **repeatability:** how many independent validations agreed.

Later, when a similar signature appears, repair memory can suggest a previously validated intervention. A stored repair is reused as a *candidate*, and still goes through sandbox validation. Reuse never bypasses validation. How similarity is measured, and how many independent validations are needed before a repair is treated as reliable, are open questions.

### 3.11 Operating modes

1. **Observation and recommendation (initial):** all seven stages run, but stages 4–6 only produce recommendations and reports.
2. **Automatic modification (later, restricted):** enabled only for intervention types that have passed independent repeatability and regression tests, and only with Damian's approval. Interventions that change structure (pathway, population, architecture) would be expected to need stronger evidence than small synaptic changes, but this is a proposal.

### 3.12 Independent tests per stage

| Stage | Example test |
|---|---|
| Surveillance | Outputs bit-identical with surveillance on and off; recorded signals match direct instrumentation. |
| Detection | Persistent failures flagged; isolated errors not flagged, on recorded project runs. |
| Diagnosis | Class predicted for each observed failure compared with the recorded cause, with the controller not told the answer. |
| Candidate repair | Proposed repair belongs to the diagnosed class; no weight change proposed for routing or representation diagnoses. |
| Sandbox | Running network unchanged; copy evaluated on development data and protected tasks. |
| Commit/rollback | Candidates that improve the newest task but harm protected tasks are rejected. |
| Repair memory | Records complete; reused repairs still pass through validation. |

---

## 4. Experimental requirements

### 4.1 Diagnostic cases

Use the observed failures as diagnostic cases, replayed from their recorded configurations:

| Case | Source configuration | Recorded class |
|---|---|---|
| STDP silent-output deadlock | v0.7.0 `A0_v070_Baseline` Cap 3 | Synaptic dynamics |
| Adaptation-induced loss of activity | v0.7.0 `UAN_STP_AdEx` Cap 4 | Neuronal dynamics (with STP) |
| Partial-conflict dendritic-routing ceiling | Phase 3 `M3_ContextGated` / Phase 3B `R0` | Routing (with representation) |
| Plasticity-rigidity trade-off | v0.7.0 Cap 7; Phase 3 `M2_Importance` | Memory interference (with synaptic dynamics) |
| Generalization under rate scaling and temporal perturbation | v0.7.2 / Phase 4 `B0` Cap 6 | Representation |
| Precision-induced discrepancy | v0.7.2 pure float32 Probe 1B | Numerical |

Held-out cases should include failures the controller design did not see, for example combinations (the Phase 3 `C3` interaction) or healthy controls where no repair is needed. Healthy controls test whether the controller proposes unnecessary changes.

### 4.2 Question

Can **one shared controller** identify the right problem class and select an effective correction **without being told the answer**? The case label and recorded cause are hidden from the controller and used only for scoring.

### 4.3 Measures

- **Diagnosis accuracy:** fraction of cases whose top-ranked class matches the recorded class; confusion matrix across classes; rate of "undetermined" outputs.
- **Intervention success:** fraction of cases where the selected candidate fixes the diagnosed problem on development data.
- **Wrong-level interventions:** count of cases where a representational, routing or numerical problem led to a synaptic-weight change. The design goal is zero, but no threshold is adopted here.
- **Regressions:** change on protected tasks, new learning, generalization and stability after each candidate.
- **Unnecessary interventions:** changes proposed on healthy controls.
- **Repeatability:** agreement of diagnosis and outcome across independent seeds.
- **Cost:** surveillance overhead, sandbox runs, wall time, and added state or parameters.
- **Repair-memory reuse:** whether a stored repair helps on a later similar case, and whether reuse causes regressions.

### 4.4 Controls

- A controller that always proposes the same repair (for example a weight change), to show whether diagnosis adds value.
- Diagnosis given the true class, as an upper bound on intervention selection.
- Conventional checks: rerunning in float64 for numerical cases; linear baselines with equivalent information for representation cases.

### 4.5 Seeds

Phase 5 uses development seeds 601–605 and confirmation seeds 701–710. Track B experiments must not use Phase 5 confirmation seeds for design or tuning. Which seeds Track B uses is an open question (Section 6). Historical failures can be replayed on their original recorded seeds as diagnostic evidence.

---

## 5. Research priority

- **Do not interrupt Phase 5.** Track A (transfer learning, learned routing, branch-aware readout, context inference) proceeds as decided. Track B stays research and design.
- Develop the biological review, failure taxonomy, mathematical requirements and controller design in parallel, as this document begins to do.
- Use Phase 5 results to decide which maintenance mechanisms are most urgent. For example: if learned routing produces unstable routes, routing surveillance and repair become urgent; if transfer causes interference, memory-level maintenance becomes urgent; if inferred context fails, representation and context diagnostics become urgent.
- Any later implementation would start with read-only surveillance and offline diagnosis on recorded failures, in observation and recommendation mode.
- **Long-term objective:** a learning system that can improve its own internal organization as its knowledge, capabilities and complexity grow, while preserving previously acquired useful knowledge. It should learn not only task knowledge but also reusable maintenance strategies.

---

## 6. Open questions for Damian

None of the following is adopted. Each is a proposal or a question for Damian's decision.

1. **Failure classes.** Are the seven classes (neuronal dynamics, synaptic dynamics, representation, routing, capacity, memory interference, numerical) the right set? Should "another identified class" and "undetermined" be kept as explicit outputs?
2. **Secondary classes.** Should mixed failures (adaptation: neuronal with STP; partial conflict: routing with readout representation; rigidity: memory with synaptic) carry a primary and a secondary class, as in Section 2.2?
3. **Capacity.** Is there any past project failure that should be classified as capacity, or should capacity stay a class without a confirmed case for now?
4. **Persistence.** How should "persistent" be defined for detection (window length in trials, number of consecutive windows, deviation size)? No values are proposed as adopted.
5. **Diagnosis scoring.** How should diagnosis features and scores be set, and only on which development data?
6. **Invasiveness ordering.** Is the level order synaptic → neuronal → pathway → population → memory → architecture a suitable default for "least invasive", or should invasiveness be judged by the number of protected tasks a change can affect?
7. **Acceptance of a repair.** Should the four aspects (prior knowledge, new learning, generalization, stability) be checked separately, with any unacceptable regression causing rollback, or combined into one score? What regression margins are acceptable?
8. **Protected tasks.** Which tasks and capabilities count as protected knowledge for replay during sandbox validation?
9. **Repeatability before automation.** How many independent validations, and what regression record, should an intervention type need before automatic modification is even considered?
10. **Repair-memory reuse.** How should similarity between failure signatures be measured, and should reused repairs always be revalidated?
11. **Track B seeds.** Which seed ranges should Track B use so that they do not overlap Phase 5 development (601–605) or confirmation (701–710) seeds, or any previously used seeds?
12. **Ledger.** Should this design document be recorded in the scientific ledger, and if so under what decision label? No ledger entry was made.
13. **Structural removal.** Should removal of connections or compartments be allowed as a candidate repair at all in early versions, given that pruning can damage circuits?
14. **Biological scope.** Should inhibitory plasticity, astrocyte-inspired resource monitoring and activity-dependent myelination stay on the longer-term list, as placed here?

---

## 7. References

Biological sources (verified against Europe PMC records on 2026-12-28):

1. Turrigiano GG, Leslie KR, Desai NS, Rutherford LC, Nelson SB (1998). Nature 391:892–896. DOI 10.1038/36103.
2. Desai NS, Rutherford LC, Turrigiano GG (1999). Nature Neuroscience 2:515–520. DOI 10.1038/9165.
3. Turrigiano GG, Nelson SB (2004). Nature Reviews Neuroscience 5:97–107. DOI 10.1038/nrn1327.
4. Turrigiano GG (2008). Cell 135:422–435. DOI 10.1016/j.cell.2008.10.008.
5. Turrigiano G (2012). Cold Spring Harbor Perspectives in Biology 4:a005736. DOI 10.1101/cshperspect.a005736.
6. Abraham WC, Bear MF (1996). Trends in Neurosciences 19:126–130. DOI 10.1016/S0166-2236(96)80018-X.
7. Abraham WC (2008). Nature Reviews Neuroscience 9:387. DOI 10.1038/nrn2356.
8. Bienenstock EL, Cooper LN, Munro PW (1982). Journal of Neuroscience 2:32–48. DOI 10.1523/JNEUROSCI.02-01-00032.1982.
9. Vogels TP, Sprekeler H, Zenke F, Clopath C, Gerstner W (2011). Science 334:1569–1573. DOI 10.1126/science.1211095.
10. Holtmaat A, Svoboda K (2009). Nature Reviews Neuroscience 10:647–658. DOI 10.1038/nrn2699.
11. Xu T et al. (2009). Nature 462:915–919. DOI 10.1038/nature08389.
12. Yang G, Pan F, Gan WB (2009). Nature 462:920–924. DOI 10.1038/nature08577.
13. Nimmerjahn A, Kirchhoff F, Helmchen F (2005). Science 308:1314–1318. DOI 10.1126/science.1110647.
14. Stevens B et al. (2007). Cell 131:1164–1178. DOI 10.1016/j.cell.2007.10.036.
15. Schafer DP et al. (2012). Neuron 74:691–705. DOI 10.1016/j.neuron.2012.03.026.
16. Stephan AH, Barres BA, Stevens B (2012). Annual Review of Neuroscience 35:369–389. DOI 10.1146/annurev-neuro-061010-113810.
17. Hong S et al. (2016). Science 352:712–716. DOI 10.1126/science.aad8373.
18. Allen NJ, Eroglu C (2017). Neuron 96:697–708. DOI 10.1016/j.neuron.2017.09.056.
19. Perea G, Navarrete M, Araque A (2009). Trends in Neurosciences 32:421–431. DOI 10.1016/j.tins.2009.05.001.
20. Danbolt NC (2001). Progress in Neurobiology 65:1–105. DOI 10.1016/S0301-0082(00)00067-8.
21. Kofuji P, Newman EA (2004). Neuroscience 129:1045–1056. DOI 10.1016/j.neuroscience.2004.06.008.
22. Frey U, Morris RG (1997). Nature 385:533–536. DOI 10.1038/385533a0.
23. Wilson MA, McNaughton BL (1994). Science 265:676–679. DOI 10.1126/science.8036517.
24. Dudai Y (2004). Annual Review of Psychology 55:51–86. DOI 10.1146/annurev.psych.55.090902.142050.
25. Diekelmann S, Born J (2010). Nature Reviews Neuroscience 11:114–126. DOI 10.1038/nrn2762.
26. Gibson EM et al. (2014). Science 344:1252304. DOI 10.1126/science.1252304.
27. Fields RD (2015). Nature Reviews Neuroscience 16:756–767. DOI 10.1038/nrn4023.

Project sources: the validation reports and ledger listed in Section 2.1.

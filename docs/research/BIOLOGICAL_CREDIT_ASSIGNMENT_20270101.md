# UAN Biological Credit Assignment: how the brain assigns credit for learning (2027-01-01)

Research only. No UAN code, config, rule, gate, threshold or result was changed. Every proposal below is for Damian's decision. Companion to `docs/research/RELATED_WORK_AND_NOVELTY_TRACE_20270101.md`, which covers engineered spiking systems; this document covers the neuroscience of credit assignment.

Damian's request (2027-01-01): "the brain doesn't use back propagation it's not a biological operation so we need to find the equivalent that the brain actually [uses]... finding the mechanism that replaces back propagation and feed forward would be awesome."

Conventions: **Observation** = what a source or the code shows. **Interpretation** = what it means. **Hypothesis** = a testable guess. Citations were checked against Europe PMC, arXiv or Crossref metadata on 2027-01-01 (titles, authors, journals, DOIs). Where only an abstract was read, the text says so.

## 1. Summary

- The brain does not run backpropagation, but it does send teaching information backwards through feedback connections. The leading biological candidates all deliver that teaching signal to a **separate dendritic compartment** (usually the apical dendrite) rather than as one global broadcast.
- The strongest direct evidence is recent and in vivo: Francioni et al. (Nature 2026) recorded vectorized, neuron-specific instructive signals in the apical dendrites of mouse cortex during learning, and perturbing them disrupted learning. Yaeger et al. (Nature 2026) showed dendritic plateau potentials drive rapid, single-shot plasticity in neocortical layer 5. Both support dendritic teaching signals; neither proves a specific algorithm.
- **Observation from the UAN code:** UAN's current e-prop learning signal is already neuron-specific (the readout error is sent back through the readout weights, per neuron and per readout window). What it lacks is a dendritic place to put that signal: the four dendrites are symmetric siblings on a star around the soma, there is no apical compartment, no feedback synapses, no burst detector, and the best arm runs linear dendrites.
- Ranking (biological evidence x fit with UAN x expected accuracy gain, see section 6):
  1. **Dendritic error learning** (segregated feedback compartment; Urbanczik & Senn 2014, Guerguiev 2017, Sacramento 2018).
  2. **Burst-dependent plasticity / burst multiplexing** (Payeur 2021, Naud & Sprekeler 2018, BurstCCN 2022), which pairs naturally with 1.
  3. **Inhibitory gating of dendritic plasticity** (SST/VIP disinhibition, dendrite-targeting inhibition), best used as a control gate on 1 or 2 rather than alone.
  4. **BTSP / plateau potentials** (Bittner 2017, Milstein 2021, Yaeger 2026): strong biology, but it is mainly a one-shot memory mechanism, and its instructive input is not yet identified.
  5. Predictive coding / prospective configuration, target propagation, equilibrium propagation, forward-forward, feedback alignment: useful comparisons or controls, weaker as "what the brain uses".
- Neuromodulatory three-factor rules (dopamine and similar) have good slice evidence for eligibility traces, but they are held out of the code. They are covered as evidence and listed as open questions only.
- Honest comparison bars: on full SHD, local rules reach about 63% feed-forward and about 81% recurrent (e-prop), and a forward-forward spiking network reached 77.87%. No published SHD, SSC or TIMIT result was found for dendritic-error, burst-dependent or BTSP learning rules, so their accuracy on UAN's task is unknown until tested.

## 2. What "credit assignment" means, and what UAN does now

**Plain language.** When the network gets a digit wrong, every synapse needs to know whether it helped cause the mistake and by how much. Backpropagation answers this by sending the error backwards through the exact same weights, layer by layer and back in time. Biology needs an answer that uses only signals a real synapse can see locally.

**Observation (UAN code, `src/unified_neuron_synapse/experimental/phase6_shd_v2.py`):**
- Neuron: UnifiedNeuronV1 with `num_dendrites = 4`, plus soma and AIS ("dend_0..dend_3", "soma", "ais"), coupled as a symmetric star (dendrites <-> soma <-> AIS). `dendritic_mode` defaults to `"linear"`; `"gidon_dcaap"` and `"gooch_na"` are opt-in.
- Learning: per-synapse e-prop eligibility traces, `tau_e_ms = 200`, `tau_pre_ms = 20`, with a fast-sigmoid surrogate derivative taken at the AIS voltage.
- Learning signal: `err = y - p` (one-hot label minus softmax) is multiplied by the readout weights (`eprop_symmetric`) or by a fixed random matrix (`eprop_random_fa`), giving a per-neuron, per-window signal `L_wn`. The code comment states: no global scalar modulator, no dopamine/NE/attention scalars.
- Readout: spike-only, 5 windows, fast (15 ms) and slow (80 ms) filtered spike traces.
- Circuit: best arm = recurrent E->E (p 0.15) + 16 PV interneurons, NMDA on (8 nS total, tau 60 ms), input divisive normalization on.
- Best result: 65.39% on the 600/600 development subset, 12 epochs.

**Interpretation.** UAN already solves part of the spatial credit problem the way e-prop does: each neuron gets its own signed learning signal. The signal is delivered to the whole neuron at once and is computed from the readout, which sits after the spikes. The biological proposals differ mainly in *where* the teaching signal arrives (a dendrite), *how* the neuron reports it (burst vs single spike, plateau), and *when* it acts (eligibility traces of hundreds of ms to seconds).

**Note on "feed forward".** Feed-forward sensory flow (input to cortex) is biological and not in question. What is not biological is training by a separate backward pass. The biological candidates keep the forward flow and add feedback connections that carry context, predictions or errors.

## 3. Mechanisms

### 3.1 Dendritic error learning (segregated compartments)

**How it works.** A pyramidal neuron has two input zones: basal dendrites near the soma receive feed-forward input, and the apical tuft in layer 1 receives feedback. If the apical compartment holds the feedback (target or error) and the soma holds the neuron's own output, the difference between them is a local error. Synapses change to reduce that difference. Because the error is computed inside the cell, no backward pass is needed.

**Key sources.**
- Urbanczik R, Senn W (2014). Learning by the dendritic prediction of somatic spiking. Neuron 81:521-528. doi:10.1016/j.neuron.2013.11.030. Theory: plasticity at dendritic synapses is modulated by a local dendritic potential, and the rule minimizes the mismatch between the dendrite's prediction and somatic spiking.
- Guerguiev J, Lillicrap TP, Richards BA (2017). Towards deep learning with segregated dendrites. eLife 6:e22901. doi:10.7554/eLife.22901. Model with apical/basal segregation learns image categories better than one layer and builds higher-order representations. Uses separate phases.
- Sacramento J, Costa RP, Bengio Y, Senn W (2018). Dendritic cortical microcircuits approximate the backpropagation algorithm. NeurIPS 31. arXiv:1810.11393. Apical dendrites compare top-down feedback with predictions from lateral interneurons; learning is continuous in time, with no separate phases. (Earlier version: arXiv:1801.00062.)
- Francioni V, Tang VD, Toloza EHS, Ding Z, Brown NJ, Harnett MT (2026). Vectorized instructive signals in cortical dendrites. Nature 652:1254-1263. doi:10.1038/s41586-026-10190-7. PMC13112360.
- Gillon CJ et al. (2021). Learning from unexpected events in the neocortical microcircuit. bioRxiv. doi:10.1101/2021.01.15.426915. Preprint.
- Doron G et al. (2020). Perirhinal input to neocortical layer 1 controls learning. Science 370:eaaz3136. doi:10.1126/science.aaz3136.

**Evidence for.**
- Observation (Francioni 2026, direct in vivo, abstract read): in a brain-computer-interface task, the relative size of somatic and distal apical dendritic signals in layer 5 neurons carried reward and error information; the sign depended on each neuron's causal role in the task and predicted later activity changes; optogenetic perturbation of these signals disrupted learning. Interpretation: the cortex can carry neuron-specific (vectorized) teaching signals through semi-independent dendritic computation.
- Observation (Gillon 2021, in vivo, preprint, abstract read): distal apical dendrites and somata of L2/3 and L5 neurons showed distinct unexpected-event signals that changed over days, in opposite directions in soma and dendrite.
- Observation (Doron 2020, in vivo, abstract read): perirhinal input to layer 1, onto L5 tuft dendrites, controlled associative learning; learning correlated with burst firing and increased dendritic excitability, and disrupting dendritic activity suppressed learning.

**Evidence against / limits.**
- These experiments show that dendrites carry instructive information. They do not show that the signal equals a backpropagated gradient, or that the circuit computes it the way Sacramento's model does.
- Sacramento and Guerguiev are rate-based models; Guerguiev needs separate phases. Whether spiking multi-compartment neurons keep the same behavior is untested in those papers.
- Sacramento needs lateral interneurons that predict the top-down feedback. UAN has PV interneurons, which target the soma and AIS area, not the dendrites.

**UAN fit.**
- Exists: multiple dendrites, soma/AIS separation, NMDA (voltage-dependent, slow), optional dendritic spikes (dCaAP, Gooch Na+), a per-neuron error signal from the readout.
- Missing: a distinct apical (feedback) compartment separated from the feed-forward dendrites; feedback synapses onto it; a dendritic prediction from inhibitory interneurons; a plasticity rule that reads the dendrite-soma difference.
- Note: the dendrites in UAN are four symmetric siblings on a star. Segregation would need one compartment (or a branch group) designated as the feedback target, with weaker coupling to the soma. Whether that counts as a new neuron category or a wiring change is Damian's call.

**Known ML performance.** Image classification in rate models (Guerguiev 2017; Sacramento 2018). No SHD/SSC/TIMIT result found for this rule.

### 3.2 Burst-dependent plasticity and burst multiplexing

**How it works.** Pyramidal neurons fire single spikes or short high-frequency bursts. In these models a single spike carries the neuron's normal message, while a burst signals that the neuron should change. Feedback to the apical dendrite, combined with a spike coming back up from the soma (BAC firing), triggers bursts. Higher areas can therefore steer learning in lower areas by controlling how often they burst. "Multiplexing" means one neuron carries both signals at once.

**Key sources.**
- Payeur A, Guerguiev J, Zenke F, Richards BA, Naud R (2021). Burst-dependent synaptic plasticity can coordinate learning in hierarchical circuits. Nature Neuroscience 24:1010-1019. doi:10.1038/s41593-021-00857-x.
- Naud R, Sprekeler H (2018). Sparse bursts optimize information transmission in a multiplexed neural code. PNAS 115:E6329-E6338. doi:10.1073/pnas.1720995115.
- Larkum ME, Zhu JJ, Sakmann B (1999). A new cellular mechanism for coupling inputs arriving at different cortical layers. Nature 398:338-341. doi:10.1038/18686.
- Larkum M (2013). A cellular mechanism for cortical associations: an organizing principle for the cerebral cortex. Trends in Neurosciences 36:141-151. doi:10.1016/j.tins.2012.11.006.
- Greedy W, Zhu HW, Pemberton J, Mellor J, Ponte Costa R (2022). Single-phase deep learning in cortico-cortical networks (BurstCCN). NeurIPS 2022. arXiv:2206.11769.
- Stuck R, Wang X, Naud R (2025). A burst-dependent algorithm for neuromorphic on-chip learning of spiking neural networks. Neuromorphic Computing and Engineering 5:014010. doi:10.1088/2634-4386/adb511.
- Capone C et al. (2023). Beyond spiking networks: the computational advantages of dendritic amplification and input segregation. PNAS 120:e2220743120. doi:10.1073/pnas.2220743120.

**Evidence for.**
- Observation (Larkum 1999, slice): a back-propagating spike coinciding with distal dendritic input within a few milliseconds triggers a dendritic calcium spike and a burst of axonal spikes; dendritic inhibition can block it.
- Observation (Doron 2020, in vivo): bursts, but not regular spike trains, were sufficient to retrieve learned behavior.
- Observation (Naud & Sprekeler 2018, modeling constrained by data): cortical neurons can carry two streams if bursts are short and sparse, consistent with in vivo firing.

**Evidence against / limits.**
- Payeur 2021 and BurstCCN are simulations. Payeur needs short-term synaptic dynamics, regenerative apical activity and plastic feedback pathways.
- Capone 2023 argues that propagating finely structured errors to dendrites is unlikely in biology and proposes burst-based target learning instead. Interpretation: bursts may carry targets rather than signed errors.
- Whether burst probability in cortex is actually controlled by top-down error is not directly shown by the sources read here.

**UAN fit.**
- Exists: AIS spike initiation with adaptation (AdEx `b_ais`), NMDA, optional dendritic spikes, STP.
- Missing: apical compartment and feedback input; a burst detector (for example, counting AIS spikes within a short window); a plasticity rule that treats bursts differently from single spikes.
- Caution: the Step 4 PV circuit was added partly because of "early runaway bursts" (code header). A burst-based rule must distinguish instructive bursts from pathological ones.

**Known ML performance.** Spiking Burstprop reached low MNIST error comparable to BPTT on the same architecture (Stuck 2025, abstract). BurstCCN learned MNIST and CIFAR-10 (rate model). No SHD/SSC/TIMIT result found.

### 3.3 Behavioral-timescale synaptic plasticity (BTSP) and plateau potentials

**How it works.** In hippocampal CA1, a long dendritic plateau potential (a calcium spike lasting tens to hundreds of ms) acts as an instructive event. Inputs that arrived seconds before or after the plateau are strengthened, even if they were not active at the same moment. One plateau can create a new place field in a single trial. The rule is bidirectional: weak inputs potentiate and strong inputs depress (Milstein 2021).

**Key sources.**
- Bittner KC et al. (2017). Behavioral time scale synaptic plasticity underlies CA1 place fields. Science 357:1033-1036. doi:10.1126/science.aan3846.
- Bittner KC et al. (2015). Conjunctive input processing drives feature selectivity in hippocampal CA1 neurons. Nature Neuroscience 18:1133-1142. doi:10.1038/nn.4062.
- Milstein AD et al. (2021). Bidirectional synaptic plasticity rapidly modifies hippocampal representations. eLife 10:e73046. doi:10.7554/eLife.73046.
- Magee JC, Grienberger C (2020). Synaptic Plasticity Forms and Functions. Annual Review of Neuroscience 43:95-117. doi:10.1146/annurev-neuro-090919-022842.
- Magee JC (2026). Behavioral timescale synaptic plasticity: properties, elements and functions. Nature Neuroscience 29:520-534. doi:10.1038/s41593-026-02214-2.
- Madar AD et al. (2025). Behavioral Timescale Synaptic Plasticity: A Burst in the Field of Learning and Memory. Journal of Neuroscience 45:e1332252025. doi:10.1523/JNEUROSCI.1332-25.2025.
- Yaeger CE, Mojica Soto-Albors R, Liu W, Beltramini A, Harnett MT (2026). Dendritic plateau potentials drive rapid plasticity and learning in the neocortex. Nature. doi:10.1038/s41586-026-11327-4. PMID 43234965.
- Rolotti SV et al. (2022). Local feedback inhibition tightly controls rapid formation of hippocampal place fields. Neuron 110:783-794.e6. doi:10.1016/j.neuron.2021.12.003.
- Vaasjo LO et al. (2026). Dendritic Inhibition Terminates Plateau Potentials in CA1 Pyramidal Neurons. Journal of Neuroscience 46:e1540252026. doi:10.1523/JNEUROSCI.1540-25.2026.

**Evidence for.**
- Observation (Bittner 2017, in vivo and slice): place fields formed in one trial; inputs seconds away from complex spiking were potentiated; in slices, five pairings of plateau potentials with presynaptic activity gave large potentiation over a seconds-long window.
- Observation (Yaeger 2026, in vivo, slice, behavior; abstract read): L5 neurons in mouse V1 show prevalent plateau potentials that drive single-shot changes in sensory representations; optogenetic manipulation of plateaus disrupted rapid learning of a sensory-reward association.
- Observation (Magee 2026 review, abstract read): plateau initiation is controlled partly by local feedback inhibition and an instructive input from a higher-order region.

**Evidence against / limits.**
- BTSP explains rapid memory formation. It is not yet shown to compute the signed, graded error needed for supervised classification.
- The identity and content of the instructive input that triggers plateaus is still open (Magee 2026 describes it as potentially linking plasticity to current experience).
- UAN's dCaAP model (Gidon 2020) is a graded, milliseconds-scale human L2/3 dendritic calcium spike, and the Gidon vs Gooch disagreement is still open. It should not be assumed to be the same event as a CA1 plateau.

**UAN fit.**
- Exists: dendrites, NMDA (slow, regenerative when unblocked), optional dCaAP kinetics.
- Missing: plateau generation with the right duration; a seconds-long eligibility trace (current `tau_e` is 200 ms); a rule linking plateaus to weight change; an instructive trigger.
- Most relevant to retention and one-shot learning, which overlaps the held memory-maintenance work.

**Known ML performance.** No SHD/SSC/TIMIT result found for BTSP-based supervised learning.

### 3.4 Three-factor / neo-Hebbian rules and eligibility traces (evidence only; open questions)

**How it works.** Pre- and postsynaptic activity leaves a temporary "eligibility trace" at the synapse. The synapse changes only if a third factor (reward, novelty, surprise) arrives while the trace is still there. This bridges milliseconds of spikes and seconds of behavior.

**Key sources.**
- Gerstner W, Lehmann M, Liakoni V, Corneil D, Brea J (2018). Eligibility traces and plasticity on behavioral time scales. Frontiers in Neural Circuits 12:53. doi:10.3389/fncir.2018.00053.
- Yagishita S et al. (2014). A critical time window for dopamine actions on the structural plasticity of dendritic spines. Science 345:1616-1620. doi:10.1126/science.1255514.
- He K et al. (2015). Distinct eligibility traces for LTP and LTD in cortical synapses. Neuron 88:528-538. doi:10.1016/j.neuron.2015.09.037.
- Brzosko Z et al. (2017). Sequential neuromodulation of Hebbian plasticity offers mechanism for effective reward-based navigation. eLife 6:e27756. doi:10.7554/eLife.27756.
- Bellec G et al. (2020). A solution to the learning dilemma for recurrent networks of spiking neurons. Nature Communications 11:3625. doi:10.1038/s41467-020-17236-y.

**Evidence.**
- Observation (Yagishita 2014, slice, striatum): dopamine enlarged spines only 0.3-2 s after glutamatergic input.
- Observation (He 2015, slice, cortex): separate eligibility traces for LTP and LTD, converted into lasting change by monoamine receptors.
- Observation (Brzosko 2017, slice, hippocampus): acetylcholine biased STDP toward depression; later dopamine converted it to potentiation.
- Observation (Bellec 2020): e-prop combines local eligibility traces with neuron-specific top-down learning signals; the paper notes dopamine signals can be specific to target populations rather than global, and top-down signals can also be neural firing.

**Interpretation.** UAN's e-prop is already a three-factor rule whose third factor is a neuron-specific, dendritically deliverable feedback signal, not a neuromodulator. The neuromodulatory version is a separate design choice.

**Open questions for Damian (no change proposed):**
- Should neuromodulatory third factors stay excluded entirely, or may they be studied as literature only?
- If ever considered, would a neuron-specific third factor carried by feedback firing (not a scalar) be acceptable? This is only a question.

### 3.5 Feedback alignment, target propagation, predictive coding, equilibrium propagation, forward-forward

**Feedback alignment (Lillicrap 2016) and direct feedback alignment (Nokland 2016).**
- Lillicrap TP et al. (2016). Random synaptic feedback weights support error backpropagation for deep learning. Nature Communications 7:13276. doi:10.1038/ncomms13276. Fixed random feedback weights can carry useful error signals because the forward weights learn to align with them.
- Nokland A (2016). Direct Feedback Alignment Provides Learning in Deep Neural Networks. arXiv:1609.01596. Fixed random feedback straight from the output to each hidden layer.
- UAN already has `eprop_random_fa`. Interpretation: this is a control for whether symmetric feedback matters, not a biological mechanism by itself. Direct biological evidence for random feedback alignment was not found in this pass.
- Bellec 2020 reports that random and adaptive e-prop gave similar TIMIT results to symmetric e-prop, and warns that random feedback can struggle in deep feed-forward networks.

**Target propagation.**
- Lee DH et al. (2015). Difference Target Propagation. arXiv:1412.7525. Each layer gets a target activity instead of a gradient; feedback paths learn to invert the forward path.
- Capone 2023 links burst-based dendritic learning to target-based learning.

**Predictive coding and prospective configuration.**
- Whittington JCR, Bogacz R (2017). An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity. Neural Computation 29:1229-1262. doi:10.1162/neco_a_00949.
- Whittington JCR, Bogacz R (2019). Theories of error back-propagation in the brain. Trends in Cognitive Sciences 23:235-250. doi:10.1016/j.tics.2018.12.005.
- Song Y et al. (2024). Inferring neural activity before plasticity as a foundation for learning beyond backpropagation. Nature Neuroscience 27:348-358. doi:10.1038/s41593-023-01514-1. Prospective configuration: the network first settles into the activity it should have, then weights change to keep it. The paper reports matches to human and rat learning data.
- Mikulasch FA et al. (2022). Dendritic predictive coding: a theory of cortical computation with spiking neurons. arXiv:2205.05303. Prediction errors computed in dendritic compartments.
- Limit: classical predictive coding needs separate error neurons; inference requires settling.

**Equilibrium propagation.**
- Scellier B, Bengio Y (2017). Equilibrium Propagation. Frontiers in Computational Neuroscience 11:24. doi:10.3389/fncom.2017.00024. Two phases; outputs are nudged toward the target and the change propagates through the same recurrent dynamics.
- O'Connor P, Gavves E, Welling M (2019). Training a spiking neural network with equilibrium propagation. AISTATS, PMLR 89:1516-1523.
- Limit: needs two phases and settling to equilibrium; hard to reconcile with online speech input.

**Forward-forward.**
- Hinton GE (2022). The Forward-Forward Algorithm: Some Preliminary Investigations. arXiv:2212.13345.
- Ghader M, Kheradpisheh SR, Farahani B, Fazlali M (2025). Backpropagation-free Spiking Neural Networks with the Forward-Forward Algorithm. arXiv:2502.20411. Two forward passes with positive and negative samples made by embedding labels; 77.87% on SHD with a 700-500-500 recurrent LIF network.
- Limit: needs labels embedded in the input and positive/negative passes; biological support for that procedure is weak.

**Generalized Latent Equilibrium (GLE).**
- Ellenberger B et al. Backpropagation through space, time and the brain. arXiv:2403.16933. Fully local spatio-temporal credit assignment using dendritic compartments; 91.44% on Google Speech Commands (12 classes, not SSC), close to BPTT-trained references. Rate-based neurons.

**Critique.**
- Lillicrap TP, Santoro A, Marris L, Akerman CJ, Hinton G (2020). Backpropagation and the brain. Nature Reviews Neuroscience 21:335-346. doi:10.1038/s41583-020-0277-3. Argues feedback connections are unlikely to deliver the exact error signals strict backpropagation needs, and that feedback may instead drive activity whose differences approximate them locally. This supports activity-difference and dendritic-difference mechanisms over literal gradient transport.

### 3.6 Inhibitory interneurons gating plasticity

**How it works.** Interneurons decide which compartments can learn. SST (Martinotti) cells inhibit apical dendrites and can block dendritic calcium spikes; VIP cells inhibit SST cells, which disinhibits the dendrite and opens a window for plasticity. PV cells mostly control the soma and spike output.

**Key sources.**
- Letzkus JJ et al. (2011). A disinhibitory microcircuit for associative fear learning in the auditory cortex. Nature 480:331-335. doi:10.1038/nature10674.
- Fu Y et al. (2014). A cortical circuit for gain control by behavioral state. Cell 156:1139-1152. doi:10.1016/j.cell.2014.01.050.
- Adler A et al. (2019). Somatostatin-expressing interneurons enable and maintain learning-dependent sequential activation of pyramidal neurons. Neuron 102:202-216.e7. doi:10.1016/j.neuron.2019.01.036.
- Wilmes KA, Clopath C (2019). Inhibitory microcircuits for top-down plasticity of sensory representations. Nature Communications 10:5055. doi:10.1038/s41467-019-12972-2. Model.
- Rolotti 2022 and Vaasjo 2026 (above): feedback and dendritic inhibition control plateau initiation and termination.
- Larkum 1999: inhibitory dendritic input can block dendritic calcium spikes.

**Evidence.**
- Observation (Letzkus 2011, in vivo): fear learning depended on layer 1 interneurons inhibiting L2/3 PV cells; blocking pyramidal disinhibition abolished learning.
- Observation (Adler 2019, in vivo): manipulating SST interneurons during motor learning prevented or reversed learning-induced sequences, and the effect required synaptic plasticity.
- Observation (Fu 2014, in vivo): VIP neurons disinhibit cortex during locomotion, partly through nicotinic input. Note: this route involves acetylcholine, a modulator.

**Interpretation.** Inhibition looks like a gate that decides when and where dendritic teaching signals take effect, not a source of the error itself. It fits best as an add-on to dendritic error or burst learning.

**UAN fit.** Exists: 16 PV interneurons with feed-forward, feedback and PV-PV connections. Missing: SST and VIP populations, dendrite-targeting inhibition. Adding cell types needs demonstrated need and Damian's decision.

## 4. Comparison table

| Mechanism | Teaching signal | Evidence strength | UAN has | UAN missing | Known speech/SHD result |
|---|---|---|---|---|---|
| Dendritic error (segregated compartments) | Feedback vs local prediction in apical dendrite | Direct in vivo (Francioni 2026); theory (Urbanczik 2014, Guerguiev 2017, Sacramento 2018) | Dendrites, soma/AIS split, NMDA, per-neuron error | Apical compartment, feedback synapses, dendritic inhibitory prediction | None found |
| Burst-dependent plasticity | Burst vs single spike, driven by apical feedback | Slice (Larkum 1999); in vivo bursts tied to learning (Doron 2020); theory (Payeur 2021) | AIS spikes, adaptation, NMDA, STP | Apical feedback, burst detector, burst-specific rule | MNIST only (Stuck 2025) |
| Inhibitory gating | Gate on dendritic plasticity (SST/VIP) | Direct in vivo (Letzkus 2011, Adler 2019, Rolotti 2022); slice (Vaasjo 2026) | PV interneurons | SST/VIP, dendrite-targeting inhibition | None found |
| BTSP / plateaus | Plateau potential as instructive event | Direct in vivo hippocampus (Bittner 2017) and neocortex (Yaeger 2026) | Dendrites, NMDA, optional dCaAP | Plateau generator, seconds-long trace, instructive trigger | None found |
| Three-factor neuromodulatory | Eligibility trace + modulator | Slice (Yagishita 2014, He 2015, Brzosko 2017) | Eligibility traces (e-prop) | Held out of code | e-prop results (below) |
| Feedback alignment | Random feedback weights | ML only | `eprop_random_fa` option | n/a | Used as control |
| Predictive coding / prospective configuration | Prediction errors, activity settling | Theory plus behavioral fits (Song 2024) | Recurrent circuit | Error units or dendritic prediction, settling | None found on SHD |
| Target propagation | Target activities via learned feedback | ML / theory | Feedback weights | Learned inverse feedback | None found |
| Equilibrium propagation | Two-phase nudging | Theory / ML | Recurrent circuit | Two phases, settling | MNIST-type only |
| Forward-forward | Positive vs negative pass goodness | ML only | Spiking neurons | Label embedding, two passes | 77.87% SHD (Ghader 2025) |

## 5. Comparison bars on SHD / SSC / TIMIT

| System | Learning | SHD | Notes |
|---|---|---:|---|
| BPTT state of the art | BPTT | about 96% | From the related-work trace |
| Pes et al. 2025, recurrent BPTT | BPTT | 83.23% | 450 neurons, 100 epochs |
| Pes et al. 2025, recurrent Traces Propagation | fully local | 81.80% | |
| Pes et al. 2025, recurrent e-prop | local in time | 80.79% | |
| Pes et al. 2025, feed-forward e-prop | local in time | 63.04% | |
| Ghader et al. 2025, forward-forward SNN | two forward passes | 77.87% | 700-500-500 recurrent LIF |
| UAN v2 best arm | local e-prop, symmetric feedback | 65.39% | 600/600 subset, 12 epochs, not directly comparable |

Bellec et al. 2020 report e-prop close to BPTT on TIMIT phoneme recognition, with random and adaptive feedback similar to symmetric feedback (figure caption; exact error rates not extracted here). GLE reached 91.44% on Google Speech Commands (12 classes), which is not SSC.

**Observation:** no published SHD, SSC or TIMIT accuracy was found for dendritic-error, burst-dependent, BTSP or inhibitory-gating learning rules.
**Interpretation:** their expected accuracy gain for UAN cannot be taken from the literature; it has to be measured.
**Hypothesis:** because UAN has one hidden population feeding a readout, the spatial credit problem is shallow. The bigger gaps may be temporal credit (200 ms traces vs about 1 s digits) and the spike-only readout. A dendritic teaching signal helps most if it also carries timing.

## 6. Ranking

Scores are judgments on a 1-5 scale, made from the evidence above. They are not measurements.

| Rank | Mechanism | Biological evidence | Fit with UAN | Expected accuracy gain | Product |
|---:|---|---:|---:|---:|---:|
| 1 | Dendritic error (segregated feedback compartment) | 4 | 3 | 3 | 36 |
| 2 | Burst-dependent plasticity / multiplexing | 3 | 3 | 3 | 27 |
| 3 | Inhibitory gating of dendritic plasticity | 4 | 2 | 2 | 16 |
| 4 | BTSP / plateau potentials | 5 | 2 | 1.5 | 15 |
| 5 | Predictive coding / prospective configuration | 3 | 2 | 2 | 12 |
| 6 | Target propagation | 2 | 2 | 2 | 8 |
| 7 | Forward-forward | 1 | 3 | 2 | 6 |
| 8 | Equilibrium propagation | 1 | 2 | 2 | 4 |
| - | Neuromodulatory three-factor | 4 (slice) | held out | not scored | open question |

Feedback alignment is not ranked as a candidate; it is a control already in the code.

Why this order:
- Dendritic error has the most direct in vivo support for vectorized teaching signals in dendrites, and UAN already computes a per-neuron error. The main missing piece is a place to deliver it.
- Burst-dependent plasticity is the spike-level way to report a dendritic teaching signal, so it is a natural partner to rank 1 rather than a rival.
- Inhibitory gating is well supported but controls learning rather than supplying credit.
- BTSP has the strongest biology but is a memory mechanism whose instructive input is not identified, and it fits retention better than SHD classification.

## 7. Preregisterable test designs (proposals only)

Common setup for all tests: UAN v2 benchmark best-arm configuration, CPU float64, same 600/600 development subset and 12 epochs as the 65.39% anchor, spike-only readout unchanged, parameter counts reported with the readout counted separately. Seeds: assigned by Damian from fresh ranges; none are chosen or consumed here. Each arm should get the same seed list.

Common controls:
- C0 frozen synapses (readout trained only).
- C1 current e-prop with symmetric feedback (anchor).
- C2 current e-prop with fixed random feedback (`eprop_random_fa`).
- C3 shuffled teaching signal: the candidate's dendritic signal permuted across neurons, to test whether neuron-specific targeting matters.

Common metrics: test accuracy (mean and spread across seeds), learning curve per epoch, spikes per neuron per trial, silent-neuron and silent-trial fraction, burst fraction (if bursts are measured), weight change distribution, alignment between each neuron's learning signal and the loss gradient (diagnostic only), numerical guard events, parameter count.

### Test D1: dendritic error compartment
- Change: designate one dendritic branch group as the feedback compartment with weaker coupling to the soma; deliver the existing per-neuron learning signal there through fixed feedback synapses; plasticity uses the difference between feedback-compartment and soma/AIS activity, in the spirit of Urbanczik & Senn 2014.
- Arms: C0, C1, C2, D1, D1 with shuffled feedback (C3), D1 with feedback delivered to the soma instead (tests whether the dendritic location matters).
- Success reading (for Damian to set): D1 above C1 across seeds, with D1 above its shuffled and soma-delivery controls. No threshold is proposed here.

### Test B1: burst-dependent plasticity
- Change: add a burst detector on AIS spikes; weight updates use burst events as the teaching indicator and single spikes as the activity indicator, in the spirit of Payeur 2021.
- Arms: C0, C1, B1, B1 combined with D1, B1 with burst labels shuffled in time.
- Extra metric: fraction of bursts that are pathological (runaway) vs short and sparse.

### Test G1: inhibitory gating
- Change: let PV (existing) or a proposed dendrite-targeting inhibitory population modulate when the D1 or B1 teaching signal can change weights.
- Arms: C1, best of D1/B1, same plus gating, same plus gating with shuffled timing.
- Only if Damian agrees to consider additional interneuron types; otherwise test gating with existing PV.

### Test P1: BTSP-like plateau rule (later)
- Change: opt-in plateau events on a dendrite, seconds-scale eligibility, bidirectional weight change by current weight (Milstein 2021).
- Best suited to retention or one-shot tasks; overlaps held memory-maintenance work, so it waits for Damian.

## 8. Uncertainties

- Francioni 2026 and Yaeger 2026 were read from abstracts and metadata, not full text.
- Gillon 2021 is a preprint.
- The search for SHD/SSC/TIMIT results with these rules was not exhaustive.
- Whether a dendritic teaching signal improves a shallow, one-hidden-layer spiking classifier is unknown.
- Scores in section 6 are judgments.
- The dCaAP vs Gooch disagreement and the C_m disagreement stay open; nothing here resolves them.

## 9. Questions only Damian can decide

1. May a dendritic branch group be designated as a feedback (apical-like) compartment, or would that count as a new neuron category?
2. Should the first test be dendritic error (D1), burst-dependent plasticity (B1), or both together?
3. May SST or VIP interneurons be considered later for gating, or should gating use only the existing PV cells?
4. Should BTSP be studied now, or kept with the held memory-maintenance work?
5. Do neuromodulatory third factors stay fully excluded, including as literature-only comparisons?
6. Which fresh seed range should be used for any credit-assignment test, and should it run on the 600/600 subset or the full SHD test set?
7. Should the refinement run's outcome decide the anchor before any credit-assignment test starts?

## 10. Sources

- Urbanczik R, Senn W (2014). Neuron 81:521-528. doi:10.1016/j.neuron.2013.11.030
- Guerguiev J, Lillicrap TP, Richards BA (2017). eLife 6:e22901. doi:10.7554/eLife.22901. https://elifesciences.org/articles/22901
- Sacramento J, Costa RP, Bengio Y, Senn W (2018). NeurIPS 31. https://arxiv.org/abs/1810.11393
- Francioni V et al. (2026). Nature 652:1254-1263. doi:10.1038/s41586-026-10190-7. https://pmc.ncbi.nlm.nih.gov/articles/PMC13112360/
- Gillon CJ et al. (2021). bioRxiv. doi:10.1101/2021.01.15.426915
- Doron G et al. (2020). Science 370:eaaz3136. doi:10.1126/science.aaz3136
- Payeur A et al. (2021). Nature Neuroscience 24:1010-1019. doi:10.1038/s41593-021-00857-x
- Naud R, Sprekeler H (2018). PNAS 115:E6329-E6338. doi:10.1073/pnas.1720995115
- Larkum ME, Zhu JJ, Sakmann B (1999). Nature 398:338-341. doi:10.1038/18686
- Larkum M (2013). Trends in Neurosciences 36:141-151. doi:10.1016/j.tins.2012.11.006
- Greedy W et al. (2022). NeurIPS 2022. https://arxiv.org/abs/2206.11769
- Stuck R, Wang X, Naud R (2025). Neuromorphic Computing and Engineering 5:014010. doi:10.1088/2634-4386/adb511
- Capone C et al. (2023). PNAS 120:e2220743120. doi:10.1073/pnas.2220743120
- Bittner KC et al. (2017). Science 357:1033-1036. doi:10.1126/science.aan3846
- Bittner KC et al. (2015). Nature Neuroscience 18:1133-1142. doi:10.1038/nn.4062
- Milstein AD et al. (2021). eLife 10:e73046. doi:10.7554/eLife.73046
- Magee JC, Grienberger C (2020). Annual Review of Neuroscience 43:95-117. doi:10.1146/annurev-neuro-090919-022842
- Magee JC (2026). Nature Neuroscience 29:520-534. doi:10.1038/s41593-026-02214-2
- Madar AD et al. (2025). Journal of Neuroscience 45:e1332252025. doi:10.1523/JNEUROSCI.1332-25.2025
- Yaeger CE et al. (2026). Nature. doi:10.1038/s41586-026-11327-4
- Rolotti SV et al. (2022). Neuron 110:783-794.e6. doi:10.1016/j.neuron.2021.12.003
- Vaasjo LO et al. (2026). Journal of Neuroscience 46:e1540252026. doi:10.1523/JNEUROSCI.1540-25.2026
- Gerstner W et al. (2018). Frontiers in Neural Circuits 12:53. doi:10.3389/fncir.2018.00053
- Yagishita S et al. (2014). Science 345:1616-1620. doi:10.1126/science.1255514
- He K et al. (2015). Neuron 88:528-538. doi:10.1016/j.neuron.2015.09.037
- Brzosko Z et al. (2017). eLife 6:e27756. doi:10.7554/eLife.27756
- Bellec G et al. (2020). Nature Communications 11:3625. doi:10.1038/s41467-020-17236-y
- Lillicrap TP et al. (2016). Nature Communications 7:13276. doi:10.1038/ncomms13276
- Nokland A (2016). arXiv:1609.01596
- Lee DH et al. (2015). arXiv:1412.7525
- Whittington JCR, Bogacz R (2017). Neural Computation 29:1229-1262. doi:10.1162/neco_a_00949
- Whittington JCR, Bogacz R (2019). Trends in Cognitive Sciences 23:235-250. doi:10.1016/j.tics.2018.12.005
- Song Y et al. (2024). Nature Neuroscience 27:348-358. doi:10.1038/s41593-023-01514-1
- Mikulasch FA et al. (2022). arXiv:2205.05303
- Scellier B, Bengio Y (2017). Frontiers in Computational Neuroscience 11:24. doi:10.3389/fncom.2017.00024
- O'Connor P, Gavves E, Welling M (2019). AISTATS, PMLR 89:1516-1523. https://proceedings.mlr.press/v89/o-connor19a.html
- Hinton GE (2022). arXiv:2212.13345
- Ghader M et al. (2025). arXiv:2502.20411
- Ellenberger B et al. arXiv:2403.16933
- Lillicrap TP et al. (2020). Nature Reviews Neuroscience 21:335-346. doi:10.1038/s41583-020-0277-3
- Letzkus JJ et al. (2011). Nature 480:331-335. doi:10.1038/nature10674
- Fu Y et al. (2014). Cell 156:1139-1152. doi:10.1016/j.cell.2014.01.050
- Adler A et al. (2019). Neuron 102:202-216.e7. doi:10.1016/j.neuron.2019.01.036
- Wilmes KA, Clopath C (2019). Nature Communications 10:5055. doi:10.1038/s41467-019-12972-2
- Pes L et al. (2025). Traces Propagation. arXiv:2509.13053

# UAN Related Work and Novelty Trace (2027-01-01)

Research only. No UAN code, rules, gates, thresholds or results were changed. Proposals below are for Damian's decision. This is a technical novelty assessment, not legal advice.

Page version: see the project page "UAN related work and novelty trace".

## 1. Summary

- Many groups train spiking networks on speech (SHD, SSC). Several use biology-inspired parts: adaptive neurons, per-neuron time constants, learned delays, dendrite-like compartments, excitatory/inhibitory balance, and local rules such as e-prop.
- No system found combines what UAN v2 combines: multi-compartment AdEx neuron with an AIS gate, implicit Backward Euler solver with a loud failure guard, NMDA synapses, PV interneurons (64 E + 16 PV), divisive normalization, local e-prop (tau_e 200 ms), spike-only readout, and parameters drawn from a neuroscience evidence database.
- Accuracy: UAN v2 best is 65.39% on a 600/600 development subset, 12 epochs, seeds 62001-62003 (21,630 stored parameters, of which 12,820 are readout). Published full-test SHD results reach 96.26% with BPTT. Recurrent networks trained with local e-prop reach about 80.79%. UAN is close to feed-forward e-prop (63.04%).
- Novelty verdict: the individual parts are not new. The specific combination, especially local learning inside a biophysically detailed, evidence-derived neuron and circuit, looks new. Confidence: moderate. The search was broad but not exhaustive, and no patent database was searched.

## 2. Why this did not come up earlier

The earlier research built a neuroscience evidence database about how real neurons, synapses and circuits behave. It did not survey engineered systems trained on tasks. Papers on SHD/SSC-trained spiking networks and on local learning rules were outside that scope. This is a coverage gap, not evidence that such work is absent.

## 3. UAN v2 reference numbers (repo benchmark, commit 4cc2c52)

| Arm | Test accuracy (mean) |
|---|---:|
| Step 2: AdEx, spike-only, frozen | 34.39% |
| Step 3: AdEx, spike-only, e-prop | 58.89% |
| Step 4: recurrent + PV, frozen | 22.50% |
| Step 4: recurrent + PV, e-prop | 57.67% |
| Step 4: recurrent + PV + NMDA + divisive norm, e-prop | 65.39% |
| LSTM, parameter-matched | 52.72% |
| Transformer, parameter-matched | 61.11% |

All on the 600/600 development subset, 12 epochs, CPU float64.

## 4. SHD / SSC results landscape

Published numbers are on the full test sets unless noted. Leaderboards: https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/

| System | Learning | Params | SHD | SSC |
|---|---|---|---:|---:|
| Sun et al. 2025, parameter-free attention for delay SNNs | BPTT | n/r | 96.26% | n/r |
| Schone et al. 2024, event-based linear state space model | BPTT | n/r | 95.9% | n/r |
| Baronig et al. 2025, SE-adLIF | BPTT | 0.45M (1 layer 37.5k: 94.59%) | 95.81% | 80.44% |
| Hammouamri et al. 2023, DCLS learned delays | BPTT | 0.2M | 95.07% | 80.69% |
| Bittar & Garner 2022, RadLIF | BPTT | 3.9M | 94.62% | 77.4% |
| Bittar & Garner 2022, sparse non-recurrent adLIF | BPTT | ~21.2k | 91.59% | n/r |
| Yin et al. 2021, adaptive SRNN | BPTT | n/r | 84.4% | 74.2% |
| Perez-Nieves et al. 2021, heterogeneous time constants | BPTT | n/r | 82.7% | 56.6% |
| Cramer et al. 2022, recurrent SNN | BPTT | n/r | 71.4% | 50.9% |
| Cramer et al. 2022, recurrent SNN best effort | BPTT | n/r | 83.2% | n/r |
| Pes et al. 2025 table, recurrent e-prop | local in time | 450 neurons | 80.79% | n/r |
| Pes et al. 2025, recurrent Traces Propagation | fully local | 450 neurons | 81.80% | n/r |
| Pes et al. 2025 table, recurrent BPTT | BPTT | 450 neurons | 83.23% | n/r |
| Pes et al. 2025 table, feed-forward e-prop | local in time | 450 neurons | 63.04% | n/r |
| Pes et al. 2025, feed-forward Traces Propagation | fully local | 400 neurons | 67.06% | n/r |
| Stan & Rhodes 2026, SpikingADPTNet | BPTT | n/r | n/r | 83.56% |
| Queant et al. 2025, DelRec | BPTT | n/r | n/r | 82.6% |
| UAN v2 best arm | local e-prop | 21.6k (12.8k readout) | 65.39% (600/600 subset) | not run yet |

"n/r" = not recorded in this pass.

Caution: Liu et al., iScience 2025 (doi 10.1016/j.isci.2025.112491) reports 93.7% on "SHD", but its text describes Google Speech Commands (12 categories, about 105,000 samples). It is not counted as an SHD result.

### Observation, interpretation, hypothesis

- Observation: UAN's 65.39% is on a subset with 12 epochs; published results use the full test set and usually far more epochs (the local-learning table used 100).
- Interpretation: UAN is far below BPTT state of the art and below recurrent local learning, and near feed-forward local learning.
- Hypothesis: part of the gap comes from the stricter spike-only readout, the short training, the small recurrent population (80 neurons), and the subset. Each needs its own measurement before the architecture is credited or blamed.

## 5. Closest projects and what they solved

| Project | What they built | Maps to UAN problem |
|---|---|---|
| Bellec et al. 2020, e-prop | Local eligibility traces with broadcast learning signals; symmetric, random and adaptive feedback; E/I network obeying Dale's law; TIMIT phoneme recognition close to BPTT | Credit assignment |
| Pes et al. 2025, Traces Propagation | Fully local forward-only rule; compares e-prop and other local rules on SHD | Credit assignment |
| Korcsak-Gorzo et al. 2025, event-driven e-prop | e-prop updated only at spikes for large sparse networks; silent neurons cause trace history to grow, handled with a cutoff | Speed, spike silence |
| Perez-Nieves et al. 2021 | Heterogeneous, partly learned time constants; more stable learning | Plateaus |
| Yin et al. 2021; Baronig et al. 2025 | Adaptive neurons with learned time constants; symplectic Euler avoids forward-Euler instability | Plateaus, numerics |
| Hammouamri et al. 2023, DCLS; Mesaros et al. 2025 | Learnable delays | Plateaus, temporal memory |
| E/I balance study, arXiv 2404.15627 | 80:20 E/I SNNs on SHD; low initial firing and varied inhibition help training | PV circuit, silence |
| Chen, Scherr & Maass 2022 | Data-based Allen V1 model (Billeh et al. 2020) trained on visual tasks | Biological circuit trained on tasks |
| DeepDendrite 2023; Dendrify 2023 | Detailed / reduced dendritic neurons; DeepDendrite trains detailed models on image classification | Multi-compartment neurons |
| Wybo, Tsai et al., PNAS 2023 | Dendritic NMDA spikes as context modulation with Hebbian error-modulated learning | NMDA, local learning |
| Ellenberger et al., GLE, arXiv 2403.16933 | Fully local spatio-temporal credit assignment using dendrites in cortical microcircuit models; Google Speech Commands | Local learning, dendrites |
| Bittar & Garner 2022 | Compared readout types; used summed membrane potential | Readout design |

Frameworks and hardware: Brian2, NEST, NEURON, Norse, snnTorch, SpikingJelly, BindsNET and Lava are simulators or training tools, not competing designs. Intel Loihi, IBM TrueNorth, SpiNNaker and BrainScaleS are neuromorphic hardware with large patent portfolios, mostly on circuits and on-chip learning; they bear on novelty only if a claim covers hardware. e-prop has been ported to SpiNNaker and Loihi-class systems.

## 6. Techniques worth testing (proposals only)

1. Heterogeneous or learnable time constants (Perez-Nieves 2021; Yin 2021): plateaus.
2. Learnable synaptic delays (Hammouamri 2023): plateaus and temporal credit.
3. Longer training, e.g. toward the 100 epochs used by local-learning SHD studies: plateaus (hypothesis: under-training).
4. Low initial firing rates with varied inhibition (arXiv 2404.15627): spike silence and PV circuit. Must respect the rule never to force firing just to raise accuracy.
5. Event-driven e-prop and trace-history cutoffs (Korcsak-Gorzo 2025): CPU speed and silent neurons.
6. Compare implicit Backward Euler against symplectic Euler stability analysis (Baronig 2025): numerics.
7. Readout ablation that keeps spike-only as the reference but measures how much information the spike-only constraint costs: readout design.

## 7. Novelty matrix

| UAN feature | Prior art | Closest work |
|---|---|---|
| AdEx / biophysical neuron | Exists | AdEx models; SE-adLIF; DeepDendrite |
| Multi-compartment trainable neuron | Exists | DeepDendrite; Dendrify; dendritic SNNs |
| Explicit AIS spike gate | Partial | AIS modeling in neuroscience; not found in trained task SNNs in this pass |
| NMDA synapses in a trained network | Partial | NMDA dendritic modulation, PNAS 2023 |
| PV interneurons, 80/20 E/I | Exists | E/I balance study 2024; Dale-constrained e-prop |
| Divisive normalization | Partial | Canonical cortical computation; little found in trained SNNs |
| Implicit solver with loud failure guard | Partial | Stable discretizations (SE-adLIF); the guard itself not found |
| Local e-prop credit assignment | Exists | Bellec 2020; Traces Propagation 2025 |
| Spike-only readout | Partial | Spike-count readouts exist; many models use membrane readouts |
| Parameter-matched baselines | Exists | Common practice; a reporting choice |
| Design derived from an evidence database | Not found | Data-based V1 model is similar in spirit |
| Application: SHD / SSC speech | Exists | All leaderboard entries |
| Planned NLP path | Exists | Spiking language models exist |
| Continual learning | Exists | SHD continual-learning studies exist |
| Whole combination with local learning | Not found | No single system found with all parts |

## 8. Gaps and next steps

- Run UAN on the full SHD test set for a like-for-like comparison.
- Add a locally trained recurrent baseline (recurrent e-prop, about 81%).
- Measure the effect of subset, epochs, readout and learning rule separately.
- Patent search: none done here. A clinic or USPTO search should check claims before any provisional filing (US grace deadline about 2027-12-27).
- Coverage not completed in depth: AIS in trained networks, divisive normalization in trained SNNs, patents.

## 9. Sources

- Cramer B, Stradmann Y, Schemmel J, Zenke F (2022). The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks. IEEE TNNLS 33(7):2744-2757. doi:10.1109/TNNLS.2020.3044364. arXiv:1910.07407.
- Zenke Lab SHD/SSC leaderboards. https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/
- Perez-Nieves N, Leung VCH, Dragotti PL, Goodman DFM (2021). Neural heterogeneity promotes robust learning. Nature Communications. doi:10.1038/s41467-021-26022-3.
- Yin B, Corradi F, Bohté SM (2021). Accurate and efficient time-domain classification with adaptive spiking recurrent neural networks. Nature Machine Intelligence. arXiv:2005.11633.
- Bittar A, Garner PN (2022). A surrogate gradient spiking baseline for speech command recognition. Frontiers in Neuroscience. doi:10.3389/fnins.2022.865897.
- Hammouamri I, Khalfaoui-Hassani I, Masquelier T (2023). Learning Delays in Spiking Neural Networks using Dilated Convolutions with Learnable Spacings. arXiv:2306.17670.
- Baronig M, Ferrand R, Sabathiel S, Legenstein R (2025). Advancing spatio-temporal processing through adaptation in spiking neural networks. Nature Communications. doi:10.1038/s41467-025-60878-z. arXiv:2408.07517.
- Mészáros B, Knight JC, Nowotny T (2025). Efficient event-based delay learning in spiking neural networks. Nature Communications. doi:10.1038/s41467-025-65394-8. arXiv:2501.07331.
- Queant et al. (2025). DelRec: learning delays in recurrent spiking neural networks. arXiv:2509.24852.
- Stan and Rhodes (2026). SpikingADPTNet. arXiv:2609.34034.
- Bellec G et al. (2020). A solution to the learning dilemma for recurrent networks of spiking neurons. Nature Communications. doi:10.1038/s41467-020-17236-y.
- Pes L, Yin B, Stuijk S, Corradi F (2025). Traces Propagation: Memory-Efficient and Scalable Forward-Only Learning in Spiking Neural Networks. arXiv:2509.13053.
- Korcsak-Gorzo A et al. (2025). Event-driven eligibility propagation in large sparse networks: efficiency shaped by biological realism. arXiv:2511.21674.
- Yin Y, Chen X, Ma C et al. (2024). Efficient Online Learning for Networks of Two-Compartment Spiking Neurons. arXiv:2402.15969.
- Biologically-Informed Excitatory and Inhibitory Balance for Robust Spiking Neural Network Training (2024). arXiv:2404.15627.
- Chen G, Scherr F, Maass W (2022). A data-based large-scale model for primary visual cortex enables brain-like robust and versatile visual processing. Science Advances. doi:10.1126/sciadv.abq7592.
- Billeh YN et al. (2020). Systematic integration of structural and functional data into multi-scale models of mouse primary visual cortex. Neuron 106:388-403.
- DeepDendrite: A GPU-based computational framework that bridges neuron simulation and artificial intelligence (2023). Nature Communications. doi:10.1038/s41467-023-41553-7.
- Pagkalos M, Chavlis S, Poirazi P (2023). Introducing the Dendrify framework for incorporating dendrites to spiking neural networks. Nature Communications. doi:10.1038/s41467-022-35747-8.
- NMDA-driven dendritic modulation enables multitask representation learning in hierarchical sensory processing pathways (2023). PNAS. doi:10.1073/pnas.2300558120.
- Ellenberger B et al. Backpropagation through space, time and the brain (GLE). arXiv:2403.16933.
- Huang Y et al. Scalable Dendritic Modeling Advances Expressive and Robust Deep Spiking Neural Networks. arXiv:2412.06355.
- D'Agostino S et al. DenRAM: Neuromorphic Dendritic Architecture with RRAM for Efficient Temporal Processing with Delays. arXiv:2312.08960.
- Liu Y et al. (2025). Learning-efficient spiking neural networks with multi-compartment spatio-temporal backpropagation. iScience. doi:10.1016/j.isci.2025.112491. (See caution in section 4.)

# UAN Minimal Functional Graph and Computer-Efficient Substitutes (2027-01-01)

Design and analysis only (Track B, AI utility). No training runs were done, no engine code or defaults were changed, and no seeds were picked or consumed. The biologically faithful UAN v2 stays untouched as the reference. Every substitution below is a proposal for Damian to decide on.

## 1. Summary

- **What was done.** The forward pass and the learning pass of the best UAN v2 arm (`Step4_AdEx_RecPV_NMDA_DivNorm_Eprop`, 65.39% on SHD 600/600, 12 epochs, 21,630 stored parameters) were traced line by line in `phase6_shd_v2.py` and `neuron/unified_neuron.py`. A tiny single-thread profile (8 SHD training samples, batch 8, CPU float64, lowest process priority, on a separate analysis machine) measured where the time goes.
- **Minimal core (current evidence).** Measured as needed: local e-prop learning of the synapses (+24.5 pp over frozen), the spike-only output (zeroing spikes drops accuracy to chance, 5.00%), and the NMDA + divisive-normalization pair (+7.7 pp, the two were switched on together). Likely needed: short-term synaptic plasticity (STP) as gain control, and the calibrated AIS spike trigger. Possibly removable for accuracy: the recurrent E-to-E plus PV loop (-1.2 pp versus no loop, not significant). Untested on their own: the four dendrite compartments, divisive normalization alone, NMDA alone, STP alone, and the readout windows.
- **Where the time goes (measured, learning on).** Neuron solver (`step_fast`) about 47%, of which the compartment solve alone is about 23%. PV step about 2.5%, voltage guard about 2%. Everything else in the per-step loop (input gather, STP, synapses, recurrence, readout traces, eligibility traces, updates) about 48%. The cost is mostly Python and PyTorch overhead on many small operations, not arithmetic.
- **Top substitutions (estimates, untested).** (1) Replace the implicit AdEx solve with 4 substeps by an adaptive LIF with exact exponential integration or symplectic Euler at 1 step per ms: measured 1 substep was 29% faster end to end. (2) Compute STP, presynaptic traces and eligibility only when a synapse receives a spike (event-driven, with lazy decay): input is 1.13% non-zero, and turning STP off saved about 26%, so the ceiling is roughly 15-30%. (3) Compile or fuse the per-step loop (`torch.compile` or a vectorized kernel): plausibly 1.5-3x, because most of the time is per-operation overhead.
- **Proposed first validation step.** An implementation-only change that keeps the math identical: a compiled or fused loop, checked for bit-level or tight-tolerance agreement with the reference on the same inputs. It changes no mechanism, so it is the safest first step. It needs no new seeds for the equivalence check, which compares outputs, not accuracy across seeds.

## 2. Frame: Marr's three levels

| Level | Question | UAN v2 answer |
|---|---|---|
| Computation | What problem is solved? | Turn a 1-second stream of cochlear spike events (700 channels) into one of 20 spoken digits, using only spikes as the output signal. |
| Algorithm | What method solves it? | Sparse tonotopic sampling, gain control, leaky temporal integration at several time scales, a threshold nonlinearity that emits spikes, competition through inhibition, a spike-trace memory read out over 5 time windows, and local credit assignment with eligibility traces. |
| Implementation | How is it physically realized? | In the brain: ion channels, NMDA receptors, vesicle depletion, PV interneurons, dendrites. In UAN v2: multi-compartment AdEx neurons, implicit Backward Euler, STP variables, 16 PV model neurons, float64 tensors. |

Damian's point maps onto this directly: the computation and the algorithm (the layout) are what matter for a computer. The implementation can change, as long as each box in the layout still does its job. Track A keeps the biological implementation as the reference. Track B asks which cheaper implementation does the same job.

## 3. The workflow traced from the code

Best-arm settings (from the saved benchmark config): 700 input channels, 1 ms bins, 1000 steps, 64 excitatory neurons with 4 dendrites each, 32 input synapses per dendrite (8,192 input synapses), 16 PV interneurons, E-to-E recurrence at about 15% (598-618 synapses depending on seed), AdEx AIS with 4 substeps and the v0.6.1 K2 calibrated AIS, linear dendrites, AMPA (tau 5 ms) plus NMDA (tau 60 ms, 8 nS), STP on (U 0.25, tau_d 200 ms, tau_f 50 ms), input divisive normalization on, spike-only readout with fast (15 ms) and slow (80 ms) traces over 5 windows (640 features), e-prop with symmetric feedback, tau_pre 20 ms, tau_e 200 ms, Adam updates, hard bounds [0, 4]. Batch 32 in the benchmark.

### 3.1 Forward path, stage by stage

Shapes use B = batch, T = 1000, N = 64, K = 4, F = 32, C = 700.

| # | Stage | State variables | Per-timestep operations | Shapes | Cost per step per neuron (approx.) |
|---|---|---|---|---|---|
| F1 | Input binning (once per sample) | none | Count events per 1 ms bin and channel | [T, C] | outside the loop |
| F2 | Input divisive normalization (once per sample) | none | Multiply the whole trial by 7500 / (trial total + 500) | [B, T, C] | outside the loop |
| F3 | Sparse input gather | fixed connection table | `index_select` of N*K*F = 8,192 entries | [B, N, K, F] | memory gather of 128 entries; about 5% of runtime (profile) |
| F4 | Short-term plasticity (STP) | u (release probability), x (available resources) per synapse | Decay both toward baseline; on a presynaptic spike release p*u_eff*x and deplete x | [B, N, K, F] each | about 12 FLOPs x 128 synapses; measured: STP off was about 26% faster |
| F5 | Input synapses AMPA + NMDA | g_AMPA, g_NMDA per dendrite | Weighted sum over F; exponential decay plus input | [B, N, K] | about 2 x 128 FLOPs for the sums, plus a few per dendrite |
| F6 | E-to-E recurrence | previous E spikes | Dense matmul of previous spikes with w_ee, spread equally over the 4 dendrites, 1-step delay | [B, N] x [N, N] | about 2N = 128 FLOPs |
| F7 | PV loop | v_pv, w_pv, ref_pv, g_exc_pv, g_inh_pv, 2-step input delay buffer, previous PV spikes | Input-to-PV (delayed 2 ms), E-to-PV, PV-to-PV; implicit Backward Euler PV step; PV-to-E GABA on the soma (tau 6 ms) | [B, 16] | about 2.5% of runtime |
| F8 | Dendrite, soma and AIS compartments | v for 6 compartments (4 dendrites, soma, AIS), adaptation w_a, refractory timer | NMDA Mg block from the previous voltage; per substep (x4): AdEx exponential current at the AIS, implicit Backward Euler star solve, second solve with AIS clamped if it overshoots, adaptation update, threshold crossing, reset | [B*N, 6] | about 47% of runtime; 8 star solves per ms (4 substeps x 2) |
| F9 | Spike generation | refractory timer | Spike if AIS crosses v_peak outside the refractory period; AIS reset; w_a += b | [B, N] | inside F8 |
| F10 | Readout traces | r_fast, r_slow; window sums | Decay and add spike; add to the current window's sum | [B, N] | a few FLOPs |
| F11 | Readout (once per sample) | ro_W, ro_b | Window means, concatenate fast and slow (640 features), linear layer, softmax, argmax | [B, 640] | outside the loop |

### 3.2 Learning path, stage by stage

| # | Stage | State variables | Operations | Shapes | Cost |
|---|---|---|---|---|---|
| L1 | Output error (once per sample) | none | err = one-hot label - softmax probabilities | [B, 20] | tiny |
| L2 | Readout update (once per sample) | Adam moments for ro_W, ro_b | Gradient err^T feat / B minus L2; Adam step | [20, 640] | tiny |
| L3 | Feedback / per-neuron learning signal (once per sample) | fixed or symmetric feedback matrix (the readout weights, transposed) | err x feedback matrix, split into fast and slow halves, summed per window and neuron, scaled by window length | [B, 5, N] | tiny |
| L4 | Surrogate derivative | none | fast-sigmoid slope from AIS voltage distance to threshold | [B, N] | small, every step |
| L5 | Presynaptic traces | z_pre per input synapse; z_pre per recurrent presynaptic neuron | Decay (tau 20 ms) plus released input (or previous spike) | [B, N, K, F], [B, N] | every step, all 8,192 synapses |
| L6 | Eligibility traces | elig per synapse; window sums of eligibility | Decay (tau 200 ms) plus psi x z_pre; add to window sum | [B, N, K, F]; window sums [B, 5, N, K, F] and [B, 5, N, N] | every step; learning adds about 13-15% over frozen credit |
| L7 | Synaptic gradient (once per sample) | none | Sum over batch and windows of learning signal x window eligibility | [N, K, F], [N, N] | tiny |
| L8 | Weight update, bounds, homeostasis | Adam moments for w_in, w_ee | Adam step; optional soft bounds; hard clip to [0, 4]; optional homeostatic scaling (off in best arm) | [N, K, F], [N, N] | tiny |

Observation from the code: the legacy e-prop path is not online. It stores eligibility summed per window for the whole trial, then applies one learning signal per window at the end. The opt-in dendritic and burst credit modes (not part of the best arm) do compute an online signal.

### 3.3 Memory (float64, batch 32)

| Tensor | Size |
|---|---:|
| STP u and x, [B, N, K, F] x2 | 4.2 MB |
| Presynaptic trace and eligibility, [B, N, K, F] x2 | 4.2 MB |
| Window eligibility, input synapses [B, 5, N, K, F] | 10.5 MB |
| Window eligibility, recurrent [B, 5, N, N] | 5.2 MB |
| Neuron voltages [B*N, 6] | 0.1 MB |
| Stored trainable parameters (21,630 x 8 bytes, plus Adam moments x2) | about 0.5 MB |

The learning traces dominate memory, not the parameters. About 59% of the stored parameters (12,820 of 21,630) are the readout.

### 3.4 Profile (measured)

Tiny run: 8 SHD training samples, batch 8, 1 thread, lowest priority, CPU float64. Timing only; untrained or 1-epoch networks; no accuracy claim.

| Variant | Learning | Median time | E spikes per trial |
|---|---|---:|---:|
| Best arm | off | 2.89 s | 16.6 |
| Best arm | on | 3.23 s | 18.6 |
| Best arm, credit frozen (readout still learns) | on | 2.80 s | 16.6 |
| Best arm, STP off | on | 2.38 s | 1,009.9 |
| Best arm, recurrence + PV off | on | 2.88 s | 49.3 |
| Best arm, NMDA off | on | 3.17 s | 8.4 |
| Best arm, 8 AdEx substeps | on | 4.65 s | 18.9 |
| Best arm, 1 AdEx substep | on | 2.29 s | 17.0 |
| Best arm, batch 1 (1 sample) | on | 1.69 s | 16.0 |

Stage shares with learning on: neuron `step_fast` 47% (star solve 23%), PV step 2.5%, voltage guard 2.1%, rest of loop 48%. With learning off: neuron 54%, rest 41%.

Other measured facts from the same tiny run:
- Input density: 1.13% of input bins are non-zero; the mean count in a non-zero bin is 1.00.
- STP: mean release per presynaptic spike 0.111, against a baseline U of 0.25, so STP roughly halves transmission on average. Each synapse sees on average 11.2 presynaptic spikes per trial; 21% see none.
- Untrained best arm: 16.6 E spikes per trial, about 0.26 per neuron; PV 32.8 spikes per trial.
- Going from batch 1 to batch 8 cuts time per sample from 1.69 s to about 0.40 s (about 4x), so batching is already a large win and per-sample overhead is high.

## 4. Workflow graph

```mermaid
flowchart TD
  subgraph FWD["Forward path (every 1 ms step)"]
    IN["SHD spike events<br/>700 channels"] --> BIN["F1 Bin at 1 ms<br/>[T, 700]"]
    BIN --> DN["F2 Divisive normalization<br/>trial gain 7500/(total+500)"]
    DN --> GATH["F3 Sparse tonotopic gather<br/>[B, 64, 4, 32]"]
    GATH --> STP["F4 STP: release u, resources x"]
    STP --> SYN["F5 AMPA (5 ms) + NMDA (60 ms, Mg block)<br/>per dendrite [B, 64, 4]"]
    SYN --> DEND["F8a 4 linear dendrites"]
    DEND --> SOMA["F8b Soma"]
    SOMA --> AIS["F8c/F9 AIS AdEx, implicit BE,<br/>4 substeps, spike + reset"]
    AIS -- "E spikes (1-step delay)" --> REC["F6 E-to-E recurrence ~15%"]
    REC --> DEND
    AIS -- "E spikes" --> EPV["F7 E-to-PV"]
    DN -- "delayed 2 ms" --> INPV["F7 Input-to-PV"]
    INPV --> PV["F7 16 PV interneurons<br/>implicit BE, PV-to-PV"]
    EPV --> PV
    PV -- "GABA on soma" --> SOMA
    AIS -- "E spikes" --> TR["F10 Spike traces fast 15 ms / slow 80 ms"]
    TR --> WIN["F10 Sum into 5 windows<br/>640 features"]
    WIN --> RO["F11 Linear readout + softmax<br/>20 classes"]
  end
  subgraph LRN["Learning path"]
    RO --> ERR["L1 Error = label - probability"]
    ERR --> ROU["L2 Readout update (Adam)"]
    ERR --> FB["L3 Feedback matrix -><br/>per-neuron, per-window signal"]
    AIS -. "AIS voltage" .-> PSI["L4 Surrogate slope"]
    STP -. "released input" .-> ZPRE["L5 Presynaptic trace 20 ms"]
    PSI --> EL["L6 Eligibility trace 200 ms<br/>summed per window"]
    ZPRE --> EL
    FB --> GRAD["L7 Gradient = signal x eligibility"]
    EL --> GRAD
    GRAD --> UPD["L8 Adam update, clip [0, 4]<br/>(optional soft bounds, homeostasis)"]
    UPD -. "new w_in, w_ee" .-> SYN
    UPD -.-> REC
  end
```

## 5. Mechanism roles and evidence

Labels: **measured** = from a recorded UAN run; **inferred** = reasoned from code or from a tiny diagnostic; **untested** = no measurement yet. Observation, interpretation and hypothesis are kept apart.

| Mechanism | Functional role (computational) | Evidence | Status |
|---|---|---|---|
| Sparse tonotopic input wiring | Sparse feature sampling; limits fan-in | Not ablated | untested |
| Input divisive normalization | Gain control: puts trials with different loudness on a common scale | NMDA + DivNorm together +7.72 pp over RecPV e-prop (Holm p 0.034) | measured only as a pair |
| STP | Gain control and change detection: weakens repeated input, emphasizes onsets | Tiny diagnostic: STP off raised untrained firing from about 19 to about 1,010 spikes per trial. Refinement A (stronger depression) tests a related question | inferred |
| AMPA synapses | Fast input drive (5 ms) | Not ablated; basic input path | inferred essential |
| NMDA synapses | Slow temporal integration (60 ms) and voltage-dependent coincidence detection (Mg block) | Pair result above | measured only as a pair |
| 4 linear dendrites | Parallel input streams that are summed at the soma; with linear dendrites there is no branch nonlinearity | Not ablated in v2 | untested |
| Soma + AIS AdEx with adaptation | Temporal integration (membrane), spike threshold nonlinearity, spike-frequency adaptation (tau_w 200 ms) | Misconfigured AIS/substeps set: -6.22 pp and -46% spikes, but 5 fields changed together | measured, confounded |
| Implicit Backward Euler + substeps + loud guard | Numerical stability; not a computational function | 0 out-of-bounds events in all benchmark runs; 8 substeps about 44% slower, 1 substep about 29% faster | measured (cost) |
| E-to-E recurrence | Recurrent temporal memory | RecPV e-prop 57.67% vs Step3 e-prop 58.89% (-1.22 pp, Holm p 0.17), loop and PV together | measured, not separable |
| PV interneurons | Competition, sparsification, stability | Same contrast; frozen RecPV 22.50% vs frozen no-PV 34.39%, with spikes 9.8 vs 27.9 per trial | measured, not separable |
| Spike-only readout traces, fast + slow | Temporal memory at two scales; forces information through spikes | Spikes-zeroed accuracy 5.00% in every arm | measured |
| 5 readout windows | Coarse time resolution for the classifier | Linear timing 34.89% vs linear count 11.22% shows timing matters; window count not ablated | inferred |
| e-prop eligibility + learning signal | Credit assignment: which synapse contributed, and whether to strengthen or weaken it | e-prop vs frozen +24.50 pp (Holm p 0.0004); RecPV e-prop vs RecPV frozen +35.17 pp (Holm p 0.011) | measured |
| Adam on local updates | Step-size scaling | Not ablated | untested |
| Hard bounds [0, 4] | Keeps weights in range; sign constraint | w_in max abs change 3.65-3.74 on the best arm, near the 4.0 ceiling; Refinement B tests soft bounds | measured (saturation), effect untested |

Interpretation:
- Learning is the largest single measured contributor. Without it the network is at or below the linear timing baseline.
- The second measured gain is the NMDA + divisive-normalization pair, which adds slow integration and gain control.
- The spike trigger settings matter, but the side finding cannot say which of the five changed fields caused it.
- The recurrent/PV loop did not help accuracy in this setup, although it lowered firing.

Hypotheses to test:
- STP is doing much of the gain control, and divisive normalization may overlap with it.
- With linear dendrites, four compartments may act mostly as one summed compartment plus filtering.
- The PV loop may matter more for stability and spike sparsity than for accuracy on SHD.

## 6. Minimal core verdict

| Mechanism | Verdict | Why |
|---|---|---|
| Synaptic learning by e-prop (eligibility + per-neuron signal) | Essential (measured) | +24.5 pp and +35.2 pp over frozen |
| Spike generation and spike-only output | Essential (measured) | Zeroing spikes gives chance (5.00%) |
| Temporal memory in readout traces and windows | Likely essential | Timing baseline far above count baseline; readout design not ablated |
| NMDA + divisive normalization | Likely essential (measured as a pair) | +7.7 pp together |
| STP | Likely essential | Strong gain-control effect in the tiny diagnostic; accuracy untested |
| AIS calibration / spike-trigger settings | Likely essential | -6.2 pp when misconfigured, confounded |
| Adaptation (w_a) | Untested | Part of the confounded set |
| AMPA input synapses | Essential (inferred) | Only input path |
| 4 dendrite compartments | Untested, possibly removable | Linear dendrites; no ablation |
| E-to-E recurrence + PV loop | Possibly removable for accuracy | -1.2 pp, not significant |
| Implicit solver, substeps, float64 | Implementation, not function | Cost measured; accuracy effect of fewer substeps untested |
| Adam, hard bounds | Implementation / untested | Refinement B pending |

### 6.1 Cheap ablation plan (proposal; Damian assigns seeds)

Same protocol as the benchmark: 600/600, 12 epochs, batch 32, CPU float64. Each arm changes one thing from the anchor (best arm). Controls on every arm: frozen synapses (eta 0) and spikes-zeroed readout (must stay 5.00%). Report accuracy, unseen-speaker accuracy, cross-language error fraction, spikes per trial, silent-trial rate and wall time.

| Arm | Change | Question |
|---|---|---|
| A0 | Anchor | Reference |
| A1 | STP off | Is STP needed for accuracy? |
| A2 | NMDA off, DivNorm on | NMDA alone |
| A3 | NMDA on, DivNorm off | DivNorm alone |
| A4 | 1 dendrite (area-conserved) vs 4 | Do separate dendrites matter? |
| A5 | Recurrence off, PV on | Split the loop |
| A6 | Recurrence on, PV off | Split the loop |
| A7 | Readout: 1 window; fast only; slow only | How much temporal readout is needed? |
| A8 | Adaptation b = 0 | Does adaptation matter? |
| A9 | 1 AdEx substep | Does the substep count matter for accuracy? |

Seeds: use a fresh block assigned by Damian. Used or reserved ranges include 401-405, 501-510, 701-710, 801-835, 2841-2890, 4101-4115, 61001-61017, 62001-62013, 63001+ (SSC) and 64000-64005 (credit assignment). No seed is proposed here.

## 7. Computer-efficient substitutes

Gains are estimates unless marked measured. "Risk" is the chance that the functional role is lost.

| Mechanism | Substitute | Keeps role by | Estimated gain | Risk | Source |
|---|---|---|---|---|---|
| AdEx + implicit BE, 4 substeps, 6 compartments | Adaptive LIF, exact exponential integration or symplectic Euler, 1 step per ms | Adaptation + threshold + reset kept | Measured: 1 substep is 29% faster end to end; with a cheaper neuron model perhaps 30-45% | Medium: AIS calibration mattered | Baronig et al. 2025; Brette & Gerstner 2005 |
| 4 dendrites + soma + AIS | 2-compartment (dendrite + soma/AIS) or 1 compartment | Summation and filtering | Fewer compartments in the solve; perhaps 10-20% of neuron time | Low-medium if dendrites are linear; check A4 first | Yin et al. 2024 (two-compartment online learning) |
| NMDA with Mg block | Slow synaptic state (60 ms) plus a multiplicative coincidence gate, or keep Mg block (cheap: NMDA off saved only about 2%) | Slow integration, coincidence | Small speed gain | Low | Jahr & Stevens 1990 (Mg block as used in code) |
| PV loop (16 model neurons) | k-winners-take-all or divisive inhibition across the E population, or drop if A5/A6 show no loss | Competition / sparsification | About 3-10% (PV step 2.5%, loop off saved about 11%) | Low for accuracy if ablations agree | Carandini & Heeger 2011 |
| STP per synapse | Event-driven STP updated only on presynaptic spikes with lazy decay; or one STP state per input channel | Same release rule | Ceiling about 26% (STP off, measured); realistic 15-25% | Low if equations are unchanged | Tsodyks & Markram 1997; Korcsak-Gorzo et al. 2025 |
| e-prop window storage | Online e-prop: accumulate signal x eligibility each step; store presynaptic traces per input channel and gather | Same gradient if the signal is window-constant | Memory: window buffers about 15.7 MB at batch 32 removed; small speed gain | Low | Bellec et al. 2020; Pes et al. 2025 (Traces Propagation) |
| Symmetric feedback | Keep; or random feedback (already an option) | Credit assignment | None | Random feedback may cost accuracy | Lillicrap et al. 2016 |
| Dense per-step updates | Event-driven / sparse compute for input, STP, traces | Same results if decay is handled lazily | Input 1.13% non-zero; large on paper, overhead-bound in Python | Low-medium | Korcsak-Gorzo et al. 2025 |
| Python per-step loop | `torch.compile`, fused kernel, or vectorized scan over time for linear parts | Identical math | Plausibly 1.5-3x | Low (implementation only) | engineering |
| float64 | float32 or mixed precision | Same math | Memory halved; CPU speed modest | Medium: earlier audit found float32 failed the bound-hit gate for online plasticity; GPU use needs Damian's precision audit first | repo precision audits v0.7.2 and v0.8.0 phase 1 |
| Batching | Keep batch 32 or larger | Same math | Measured: batch 8 is about 4x faster per sample than batch 1 | Low | profile |
| Fixed time constants | Heterogeneous or learnable time constants; learnable delays | Adds temporal diversity | Not a speed gain; possible accuracy gain | Medium | Perez-Nieves et al. 2021; Hammouamri et al. 2023 |

## 8. UAN-Lite proposal

Same layout, substituted implementations:

| Layout position | UAN v2 (reference) | UAN-Lite (proposal) |
|---|---|---|
| Input | 1 ms bins, trial divisive normalization | unchanged |
| Input synapses | STP per synapse, AMPA + NMDA | event-driven STP (same rule), AMPA + slow NMDA state with Mg block kept |
| Dendrites | 4 linear compartments | 1-2 compartments, pending A4 |
| Spike trigger | AIS AdEx, implicit BE, 4 substeps | adaptive LIF, exponential integration or symplectic Euler, 1 step, guard kept |
| Inhibition / recurrence | 16 PV neurons + E-to-E | k-WTA or divisive inhibition, or dropped, pending A5/A6 |
| Readout | spike traces fast/slow, 5 windows | unchanged (spike-only kept) |
| Learning | e-prop, window storage, symmetric feedback | online e-prop, same rule, factorized storage |
| Engine | Python loop, float64 | compiled/fused loop; precision per audit |

### 8.1 Migration and validation plan

Change one thing at a time. Each step must pass an equivalence check against the biological reference before the next step.

Order:
1. Compiled or fused loop, identical math (implementation only).
2. Online e-prop with factorized storage, identical rule.
3. Event-driven STP, identical rule.
4. Adaptive LIF with 1 step instead of AdEx with 4 substeps.
5. Dendrite reduction (after A4).
6. PV loop replacement or removal (after A5/A6).
7. Precision change last, only after Damian's precision audit.

Equivalence metrics, reference vs Lite, same seed and same inputs:
- Output agreement: spike trains per neuron, logits, predicted class.
- Accuracy and unseen-speaker accuracy (paired by seed).
- Spike statistics: spikes per trial, silent-trial rate, per-neuron rate distribution.
- Error structure: cross-language error fraction and confusion matrix.
- Learning curve: accuracy per epoch.
- Weight statistics: mean and max absolute change, fraction at bounds.
- Speed and memory: wall time per epoch, peak memory.

Proposed tolerances are for Damian to set; none are set here.

### 8.2 Maturity

Under Damian's Architecture Research Maturity Standard (proposal, proof of concept, integrated, validated, competitive):
- This document is a **proposal** on Track B (AI utility).
- Track A (biological correspondence) is unchanged; the biological UAN remains the reference.
- A Lite version becomes proof of concept only after one substitute passes equivalence, integrated after the full swap chain runs, validated after paired seed comparisons, competitive only against published results on the full test set.
- Publish at the level actually demonstrated, and keep negative results.

## 9. Sources

- Cramer et al. 2022, The Heidelberg Spiking Data Sets. arXiv:1910.07407.
- Bellec et al. 2020, e-prop. doi:10.1038/s41467-020-17236-y.
- Pes et al. 2025, Traces Propagation. arXiv:2509.13053.
- Korcsak-Gorzo et al. 2025, Event-driven eligibility propagation. arXiv:2511.21674.
- Baronig et al. 2025, Adaptation in spiking neural networks (SE-adLIF). doi:10.1038/s41467-025-60878-z. arXiv:2408.07517.
- Brette & Gerstner 2005, Adaptive exponential integrate-and-fire model. doi:10.1152/jn.00686.2005.
- Bohnstingl et al. 2023, Online Spatio-Temporal Learning in Deep Neural Networks. doi:10.1109/tnnls.2022.3153985.
- Yin et al. 2024, Efficient Online Learning for Networks of Two-Compartment Spiking Neurons. arXiv:2402.15969.
- Perez-Nieves et al. 2021, Neural heterogeneity promotes robust learning. doi:10.1038/s41467-021-26022-3.
- Hammouamri et al. 2023, Learning delays with DCLS. arXiv:2306.17670.
- Bittar & Garner 2022, Surrogate gradient spiking baseline for speech command recognition. doi:10.3389/fnins.2022.865897.
- Lillicrap et al. 2016, Random synaptic feedback weights. doi:10.1038/ncomms13276.
- Carandini & Heeger 2011, Normalization as a canonical neural computation. doi:10.1038/nrn3136.
- Tsodyks & Markram 1997, The neural code between neocortical pyramidal neurons depends on neurotransmitter release probability. doi:10.1073/pnas.94.2.719.
- Repo evidence: `docs/validation/V0_8_0_PHASE6_SHD_V2_BENCHMARK_62001_62003.json`, `docs/validation/V0_8_0_PHASE6_SHD_V2_ANCHOR_MISCONFIG_SIDE_FINDING_20270101.md`, `docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_PREREG_20270101.md`, `docs/research/RELATED_WORK_AND_NOVELTY_TRACE_20270101.md`, `docs/research/BIOLOGICAL_CREDIT_ASSIGNMENT_20270101.md`.

# Frozen Benchmark Protocol — v0.7.0 Seven-Capability Campaign

**Status:** **FROZEN** in `v0.6.1` (predeclared prior to running any `v0.7.0` capability benchmark).  
**Objective:** Determine empirically which biological mechanisms in Unified Neuron-Synapse Architecture genuinely earn their computational overhead against parameter-matched and conventional reference baselines.

---

## 1. Universal Measurement & Fairness Rules

1. **Identical Tasks & Data Splits:** Every model family (`UAN_Fixed`, `UAN_STP_Only`, `UAN_ThreeFactor_STDP`, `UAN_Full_Compartmental`, `ParamMatched_Baseline`, `Conventional_Reference`) receives the exact same trial generator, train/validation/test split, stopping criteria, and training budget (fixed number of trials/epochs; no extra hyperparameter tuning on test splits).
2. **Parameter & Edge Transparency:** Every run logs exact trainable parameter count, total parameter count, and directed edge count before scoring. Every capability MUST include:
   - A **parameter-matched baseline** (within +/-15% of UAN's parameter count), AND
   - A **conventional reference baseline** (e.g., MLP / GRU / TCN, explicitly labeled as larger-capacity reference).
3. **Multi-Seed Plan:** All seven capabilities run across **10 deterministic seeds (`[101..110]`)** (strictly > 3 seeds), reporting mean, SD, min, max, and per-seed outcomes. Negative and null results are logged identically to positive results in `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl`.
4. **Hardware-Normalized Runtime & Energy Boundaries:**
   - **CPU-vs-CPU** comparisons run on the same CPU with identical thread count.
   - **GPU-vs-GPU** comparisons run on the same RTX 5070 GPU.
   - **Energy rule:** Never compare unmeasured CPU energy against GPU-only board energy (`nvidia-smi`). Only compare energy when both models are measured under the same power boundary on the same device.
5. **Decision Labels (Predeclared):**
   - **`Retain`:** Meets predeclared primary acceptance threshold AND demonstrates a consistent benefit across 10 seeds.
   - **`Refine`:** Functional mechanism verified, above chance, but falls below acceptance threshold or exhibits diagnosed failure mode.
   - **`Reject`:** Mechanism adds overhead with zero or negative benefit across seeds after verified implementation.
   - **`Inconclusive`:** Variance or missing measurement prevents a definitive determination.

---

## 2. `v0.6.1` Profiling Findings Guiding `v0.7.0` Execution

Profiling `MicrocircuitNetworkV1` (`scripts/profile_uan_v061.py`, `docs/validation/UAN_PROFILE_v0.6.1.json`) established:
- Scalar Python `MicrocircuitNetworkV1` on CPU runs at `2.520 ms/step` (`2,381 neuron-steps/s`), with **75.9%** of wall time in `UnifiedNeuronV1.step()`, **9.2%** in `torch.linalg.solve`, **7.3%** in `nmda_mg_block`, **6.1%** in `torch.zeros` allocations, and **5.3%** in `ThreeFactorSTDP.step_events`.
- **Same-CPU batching (`B = 256`):** `159,838 neuron-steps/s` in `float64` (**67.1x speedup**) and `177,834 neuron-steps/s` in `float32` (**74.7x speedup**).
- **Naive step-by-step CUDA (`B = 256`):** `17,021 neuron-steps/s` (**9.4x slower than batched CPU**) due to Python-loop host-device syncs (`torch.any`) and small `4x4` kernel launch overhead.
- **`v0.7.0` Engineering Rule:** Use **CPU-batched trial execution** (or fused sync-free kernels before GPU batching) rather than naive per-step GPU loops at small batch sizes.

---

## 3. Predeclared Seven-Capability Benchmark Matrix

| # | Capability | Task Definition | Dataset / Split / Budget | Parameter-Matched & Conventional Baselines | Primary Metric | Acceptance Threshold (`Retain`) |
|---|---|---|---|---|---|---|
| **1** | **Signal Integration** | Spatially segregated dendritic coincidence & branch-specific shunting classification (clustered vs distributed AMPA+NMDA; on- vs off-branch `GABA_A`) | Synthetic deterministic generator; 80 train / 40 val / 80 test; 10 seeds `[101..110]` | `P0_AdEx` (point neuron), `ParamMatched_MLP` (~8-16 p), `Conv_MLP` (128 p) | Test accuracy & branch-selectivity margin (mV) | `K2` accuracy >= 0.85 AND beats `P0_AdEx` by >= +0.15 |
| **2** | **Selective Processing** | Context-gated target vs distractor stream using `OP-4a` / VIP->SST->Pyr disinhibition (context cue selects attended dendritic branch) | Synthetic 2-stream noisy spike trains; 60 train / 30 val / 60 test; 10 seeds | `UAN_No_Modulation`, `ParamMatched_GatedLinear`, `Conv_GRU` | Distractor-rejection accuracy & SNR gain (dB) | Accuracy >= 0.85 AND >= +0.10 over unmodulated UAN |
| **3** | **Temporal Learning** | Multi-delay sequence order & inter-spike-interval discrimination (`A->B` vs `B->A`, variable ISI) with delayed-arrival STDP + homeostasis | Deterministic spike sequences; 80 train / 40 val / 80 test (incl. shifted-onset OOD); 10 seeds | `UAN_Fixed`, `UAN_STP_Only`, `ParamMatched_Linear_8p`, `Conv_GRU` | Held-out & shifted-onset accuracy | Mean accuracy >= 0.85 across 10 seeds (>= 8/10 seeds > 0.75) |
| **4** | **Adaptation** | Non-stationary input-rate / contrast shift (3x step change in firing rate mid-episode) testing STP + AdEx firing-rate adaptation | Streaming rate-shift trials; 40 pre-shift / 40 post-shift test; 10 seeds | `P0_LIF` (no adaptation), `UAN_Fixed` (no STP), `ParamMatched_MLP`, `Conv_GRU` | Post-shift accuracy recovery & adaptation time (ms) | Post-shift accuracy >= 0.80 AND >= +0.10 over `P0_LIF`/`UAN_Fixed` |
| **5** | **Associative Learning** | Delayed credit assignment across variable silent gaps (`25 ms, 50 ms, 100 ms`) with explicit trial-end teaching signal `delta` | 4-ch noisy cue + silent gap; 60 train / 30 val / 60 test per gap; 10 seeds | `UAN_Fixed`, `UAN_STP_Only`, `ParamMatched_Linear`, `Conv_GRU` | Held-out accuracy at 50 ms & 100 ms gaps | Mean accuracy >= 0.85 at 50 ms AND >= 0.75 at 100 ms |
| **6** | **Generalization** | Out-of-distribution jitter, spike-dropout (20-40%), and novel donor/input-rate scaling without retraining | Trained on clean distribution; evaluated on 3 OOD stress regimes (60 trials each); 10 seeds | `ParamMatched_Linear`, `Conv_MLP`, `Conv_GRU` | Mean OOD accuracy & ID->OOD degradation gap | OOD accuracy >= 0.80 AND degradation <= parameter-matched baseline |
| **7** | **Stability** | Sequential two-task learning under genuine shared-synapse interference (partial conflict & full reversal) with zero replay, measuring plasticity-stability trade-off | Task 1 (60 tr) -> Task 2 (60 tr); 40 test each; 10 seeds | `ParamMatched_Linear`, `Conv_MLP`, `Conv_GRU` (online, zero replay) | Joint `0.5*(Acc_T1_after + Acc_T2)` AND `Forgetting` with `Acc_T2 >= 0.70` gate | `Acc_T2 >= 0.70` (no rigidity deadlock) AND joint score > parameter-matched baseline |

---

## 4. Freeze Sign-Off

This protocol is frozen as part of **`v0.6.1`**. Any modification to task definitions, seed plans, baselines, or acceptance thresholds in `v0.7.0` must be explicitly documented as a versioned protocol amendment before executing the affected benchmark.

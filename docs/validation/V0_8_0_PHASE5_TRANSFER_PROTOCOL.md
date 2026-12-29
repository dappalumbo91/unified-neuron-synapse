# v0.8.0 Phase 5 — Transferable Learning, Routing, Readouts, and Context Inference Protocol (Frozen)

**Status:** Frozen prior to any Phase 5 candidate evaluation  
**Date:** 2026-12-28  
**Authoritative Precision Mode:** `cuda_float64` (primary Phase 5 learning mode), with `cpu_float64` as the scientific reference (Decision Q9, Section 13B)  
**Baseline Commit:** `b237ab46fc25d57e761566b421c328654a96f0ef` (v0.1.0–v0.7.2, Phase 1–4B reports/protocols/results, review addendum, ledger lines 1–52, and Section 13 questions 1–9 preserved untouched)

---

## 1. Purpose and Governing Objective

This protocol governs v0.8.0 Phase 5 (Track A: transferable learning), implementing the decisions recorded in Sections 13A and 13B of `docs/architecture/V0_8_0_PHASE5_SCALE_OUT_DESIGN.md`.

- **Governing objective:** Develop a unified general-purpose AI architecture capable of learning, transferring knowledge, adapting, retaining information, and ultimately offering an alternative to conventional neural networks. Biological mechanisms inform the design; general-purpose intelligence is the objective.
- **Carry-forward from Phase 4B:** Cap 6 is readily solved by a linear classifier and is not the primary proof of compartmental computational advantage. Phase 5 therefore evaluates genuinely **nonlinear**, **temporally dependent**, **context-dependent**, and **transfer-oriented** task pairs, giving conventional baselines equivalent raw spike-train information.
- **Accounting discipline:** Every experiment reports **stored trainable parameters** and **effective functional degrees of freedom (DoF)** separately, and reports UAN **one-pass online float64** runtime separately from conventional **multi-epoch full-batch float32** runtime.

---

## 2. Seed Plan and Provenance Separation

Per Section 13A.1 and Section 13B.2 (Q2):

| Split | Seed Range | Allowed Use |
|---|---|---|
| **Development** | `601, 602, 603, 604, 605` (5 seeds) | Debugging, candidate comparison, Pareto selection, and freezing numerical acceptance criteria |
| **Fresh Confirmation** | `701..710` (10 seeds) | Final evaluation only, strictly untouched until development selection is complete and the numerical acceptance amendment is frozen and committed |
| **Historical / Consumed (Disjoint)** | `101..110`, `201..205`, `301..310`, `401..405`, `501..510` | Historical reference only; never reused for Phase 5 confirmation |

Every run records three separate seed fields:
- `model_init_seed`: network initial weights, randomized routing permutation, readout initialization.
- `data_gen_seed`: source and target spike-train generation and train/test splits.
- `env_seed`: trial presentation order, context-transition schedule, and stochastic background/jitter perturbations.

For standard sweep seed `s`, the deterministic mapping is `model_init_seed = s`, `data_gen_seed = s + 10000`, `env_seed = s + 20000`, all stored explicitly in every result record so variance sources can be decomposed independently.

---

## 3. Task Suite (Nonlinear, Temporally Dependent, and Context-Dependent Transfer Pairs)

All tasks share the unified 4-channel spike-train interface (`dt = 0.25 ms`, `duration_ms = 120.0`, `480` steps) so UAN variants and conventional baselines receive identical raw temporal inputs.

### 3.1 Pair 1 — `P1_NonlinearXOR_TemporalShift` (Nonlinear Coincidence Reuse)
- **Why:** Every channel `(0, 1, 2, 3)` has identical marginal firing rate in Class 0 and Class 1. A linear classifier over total channel spike counts has a mathematical 50% chance ceiling.
- **Source Task A (`xor_pair_early`):**
  - Class 0: co-active pair `(0, 1)` OR `(2, 3)` firing at `120 Hz` in `[10, 40] ms` (`5 Hz` background on inactive channels).
  - Class 1: co-active pair `(0, 2)` OR `(1, 3)` firing at `120 Hz` in `[10, 40] ms` (`5 Hz` background on inactive channels).
- **Target Task B (`xor_pair_delayed_noisy`):**
  - Same pairwise coincidence structure (`(0, 1) | (2, 3)` vs `(0, 2) | (1, 3)`), shifted to `[30, 60] ms` with elevated background noise (`12 Hz`) and `2.0 ms` Gaussian spike-time jitter.
- **Reuse hypothesis:** Pairwise dendritic coincidence and branch-aware readout representations learned on Task A transfer forward to the delayed, noisier Task B.

### 3.2 Pair 2 — `P2_Cap7_PartialConflict_Reuse` (Context-Dependent Partial Conflict; T5 & T6)
- **Why:** Directly targets the unresolved Cap 7 `partial_conflict` bottleneck while testing whether consistent channels (`0` and `3`) transfer across conflicting contexts (`1` and `2` flip).
- **Source Task A (`partial_t1`):** Class 0 = `(0, 1)`, Class 1 = `(2, 3)`, active channels `120 Hz` in `[10, 40] ms`, background `5 Hz`.
- **Target Task B (`partial_t2`):** Class 0 = `(0, 2)`, Class 1 = `(1, 3)`, active channels `120 Hz` in `[10, 40] ms`, background `5 Hz`.
- **Reuse & context hypothesis:** Tests both forward reuse of consistent channels (T5) and context-dependent switching under oracle context, inferred context, unknown context, and mid-stream context transitions (T6, Q6, Q7).

### 3.3 Pair 3 — `P3_TemporalSequence_OrderTransfer` (Temporally Dependent Order Reuse)
- **Why:** Both classes deliver identical total spike counts per channel; only temporal order distinguishes Class 0 from Class 1. A single-window channel-count linear classifier has a 50% chance ceiling.
- **Source Task A (`seq_order_pair01`):**
  - Class 0: `ch0` burst (`120 Hz`, `[10, 30] ms`) followed by `ch1` burst (`120 Hz`, `[35, 55] ms`).
  - Class 1: `ch1` burst (`120 Hz`, `[10, 30] ms`) followed by `ch0` burst (`120 Hz`, `[35, 55] ms`).
  - Channels `2, 3` carry `5 Hz` background.
- **Target Task B (`seq_order_coupled_4ch`):**
  - Class 0: `(0, 2)` in `[10, 30] ms` followed by `(1, 3)` in `[35, 55] ms`.
  - Class 1: `(1, 3)` in `[10, 30] ms` followed by `(0, 2)` in `[35, 55] ms`.
- **Reuse hypothesis:** Temporal order sensitivity learned on `(0, 1)` transfers forward to the 4-channel coupled sequence `(0, 2) <-> (1, 3)`.

---

## 4. Experimental Conditions (Aligned with T1–T6 and Q3, Q5–Q9)

### 4.1 Transfer Controls (per architecture and task pair)
1. **`A_to_B` (Forward Transfer; T1/T2):** Train on Source Task A (`60` trials), evaluate A (`40` trials), then train on Target Task B (`60` trials) with held-out B evaluation checkpoints at `t in {0, 10, 20, 30, 40, 50, 60}`, then re-evaluate A (`40` trials) for retention.
2. **`B_from_scratch` (Scratch Control; T2):** Identical architecture initialized with the same `model_init_seed`, trained only on Task B (`60` trials) with identical data, order, and checkpoints.
3. **`A_to_B_reset` (Representation-Reset Control; Q3):** Train on Task A, then explicitly reset/disable the learned A representations (synaptic weights, eligibility, consolidation anchors, learned routing gates, and trained readout weights reset to initial values) before training on Task B. Verifies that any `A_to_B` advantage arises from learned representations rather than simulator or RNG state.
4. **`A_to_B_frozen_shared` (Frozen-Shared Diagnostic; T3):** Train on Task A, freeze shared synaptic weights, and train only the readout head on Task B. Measures representation reuse fraction without synaptic retraining.

### 4.2 UAN Mechanism Factors (All Opt-In; v0.7.2 Defaults Preserved)

**Dendritic Routing (Q8 — no hand-coded input-class-to-branch assignments):**
- `R_fixed_modulo`: existing default `ch i -> dend_(i % K)` (`K=2`).
- `R_fixed_one_per_dendrite`: area-conserved `K=4` (`c_dend=17.5 pF`, `g_leak_dend=1.0 nS`, `g_axial=6.0 nS`), `ch i -> dend_i`.
- `R_randomized`: task-agnostic random permutation of channel-to-dendrite assignment drawn from `model_init_seed` (recorded in result metadata).
- `R_learned`: trainable soft-gated routing weights `alpha[ch, dend]` over candidate dendritic branches (`K=4`, initialized uniformly, updated online via reward-modulated local gradient / eligibility without class-to-branch hand-coding; parameter and state counts explicitly accounted).

**Readout Heads (Q5 — all learned readout parameters counted):**
- `H0_spike_count`: existing default spike count with soma tie-break (`0` trainable readout params).
- `H1_branch_tiebreak`: existing `branch_aware_spike_count` (`0` trainable readout params).
- `H3_shared_linear`: trainable linear readout over shared soma/spike features `[spike_count, v_soma_peak]` trained online via local delta rule on the exact same trial feedback.
- `H3_branch_concat`: trainable linear readout over concatenated per-neuron branch features `[spike_count, v_soma_peak, v_dend_0..K-1, early_spikes, late_spikes]` (standardized by fixed physical scales, no test leakage).
- `H3_branch_specific`: context-modulated branch-specific readout (per-context linear weights modulated by the internal context state vector `c`).

**Context Representation and Evaluation Without Labels (Q6 & Q7):**
- Context is represented as an internal distributed state vector `c in R^M` (`M = 2` for 2-task pairs, extensible to `M > num_columns` without one-task-per-column assignment) that modulates shared pathway gains and readout gating.
- Every context-dependent evaluation tests four conditions:
  1. `oracle_context`: externally supplied context label (upper-bound diagnostic only).
  2. `inferred_context`: no external context label; `c` is inferred online from input-statistics / dendritic-response prototypes accumulated during training (zero test-label leakage).
  3. `unknown_context`: evaluation on perturbed / out-of-distribution inputs where neither prototype matches strongly (measures graceful fallback vs collapse).
  4. `context_transition`: interleaved stream switching `A -> B -> A` without external boundary labels (measures adaptation latency and transition accuracy).

### 4.3 Conventional Baselines (Equivalent Raw Spike-Train Information)
All baselines receive the exact same train/test trials, data splits, and trial exposure (`60` train / `40` test per task) on the same `data_gen_seed`:
1. **`Baseline_Linear_Count_8p`:** `nn.Linear(4, 2, bias=False)` over per-channel spike counts (`8` stored params, `4` functional DoF for binary decision boundary).
2. **`Baseline_Linear_TwoWindow_16p`:** `nn.Linear(8, 2, bias=False)` over early `[0, 35) ms` and late `[35, 120] ms` per-channel spike counts (`16` stored params, `8` functional DoF).
3. **`Baseline_MLP_TwoWindow`:** `Linear(8, 8) -> ReLU -> Linear(8, 2)` (`8*8 + 8 + 8*2 + 2 = 90` stored params; `81` functional DoF after binary output-difference reduction).
4. **`Baseline_GRU_MeanPool_Audited`:** Single-layer `GRU(4, 8)` over 24 temporal bins (`5 ms` each) with mean pooling over time + `Linear(8, 2)` (`354` stored params; audited mean-pool architecture per Phase 4).

Baselines are evaluated under the exact same `A_to_B`, `B_from_scratch`, `A_to_B_reset`, and `A_to_B_frozen_shared` protocols using predeclared hyperparameters: `Adam(lr=1e-2)`, `50` full-batch epochs per checkpoint, `float32`, deterministic seed.

---

## 5. Predeclared Budgets, Hyperparameters, and Stopping Rules

- **Trial budgets:** `N_train_A = 60`, `N_test_A = 40`, `N_train_B = 60`, `N_test_B = 40` (balanced 50/50 classes).
- **Learning-curve checkpoints (Target Task B):** `t in {0, 10, 20, 30, 40, 50, 60}` training trials.
- **Stopping rule:** Fixed trial budget (`60` online trials for UAN; `50` epochs on the `t` available trials for conventional baselines). No early stopping on test or confirmation data.
- **UAN online learning:** One-pass online A5 three-factor STDP (`eta = 0.05` default) + online delta-rule readout (`lr_readout = 0.05`, L2 decay `1e-3`, bounded weights `[-5, 5]`) + online learned routing (`lr_route = 0.05`, softmax temperature `1.0`) in `float64`.
- **Precision policy (Q9):**
  - Primary execution mode: `cuda_float64`.
  - Reference audit: `cpu_float64` vs `cuda_float64` agreement verified on sample seeds in unit tests before development sweeps (checking membrane voltages, spike counts, synaptic weights, learned routing state, readout weights, and context state).
  - Pure `float32` online plasticity is prohibited.

---

## 6. Metrics and Learning-Curve Threshold Method

For every candidate, baseline, task pair, and seed:
- **Target learning curve:** `Acc_B(t)` at `t in {0, 10, 20, 30, 40, 50, 60}`.
- **Area Under Learning Curve (`AULC_B`):** Mean of `Acc_B(t)` over `t in {10, 20, 30, 40, 50, 60}`.
- **Examples to threshold (`E_tau`):** Smallest `t in {10, 20, 30, 40, 50, 60}` such that `Acc_B(t) >= tau` and `Acc_B(60) >= tau`, reported at `tau = 0.70` and `tau = 0.80` (recorded as `null` / censored if not reached).
- **Forward transfer:** `Delta_B_final = Acc_B(A->B) - Acc_B(B_scratch)`, `Delta_AULC = AULC_B(A->B) - AULC_B(B_scratch)`, and `Delta_E_tau = E_tau(B_scratch) - E_tau(A->B)`.
- **Representation-reset check:** `Delta_vs_Reset = AULC_B(A->B) - AULC_B(A->B_reset)`.
- **Source retention & backward transfer:** `Acc_A_before`, `Acc_A_after`, `Forgetting = Acc_A_before - Acc_A_after`.
- **Joint performance:** `Joint = 0.5 * (Acc_A_after + Acc_B_final)`.
- **Negative transfer:** Flagged whenever `Delta_B_final < -0.02` or `Delta_AULC < -0.02`.
- **Context inference metrics:** `Acc_oracle`, `Acc_inferred`, `Context_ID_accuracy`, `Acc_unknown`, `Acc_transition`.
- **Routing metrics (Q8):** Route entropy / utilization, stability across tasks (L1 change in routing distribution), parameter and state overhead.
- **Accounting:** Stored trainable parameters, effective functional DoF, directed edges, plastic edges, compartments, extra state scalars, training wall time (s), inference time per trial (ms), precision mode, and device.

---

## 7. Development Selection Procedure and Acceptance-Criteria Freeze

1. **Stage 1 — Development Sweep (`601..605`):** Evaluate declared UAN candidates and conventional baselines across the task suite on development seeds `601..605`.
2. **Pareto Selection (Q2):** Rank candidates on the Pareto frontier of:
   - Target acquisition and forward transfer (`Acc_B_final`, `Delta_AULC`, `E_tau`),
   - Source retention and joint score (`Acc_A_after`, `Joint`),
   - Inferred-context performance (`Acc_inferred`),
   - Parsimony (stored parameters, effective DoF, extra state, compute/memory).
   Select the **simplest** mechanism combination that satisfies the required capabilities.
3. **Acceptance-Criteria Amendment (Pre-Confirmation):** Before running any confirmation seed `701..710`, freeze numerical acceptance criteria derived from the development analysis in a separate versioned amendment file `docs/validation/V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` (with its own SHA-256 recorded and committed). No numerical pass thresholds are invented prior to inspecting development results.
4. **Stage 2 — Fresh Confirmation (`701..710`):** Run the selected UAN candidate(s), controls (`B_from_scratch`, `A_to_B_reset`), and conventional baselines on `701..710` with zero hyperparameter or rule changes.
5. **Non-Regression:** Verify v0.7.2 defaults on Cap 3, Cap 4, and Cap 5 remain unchanged whenever core code is touched.

---

## 8. Open Questions for Damian

The following items are left explicitly open and are **not** decided by this protocol:

1. **Numerical transfer acceptance thresholds:** Exact numeric pass/fail cutoffs for forward transfer (`Delta_AULC`, `Delta_E_tau`, `Delta_B_final`) and inferred-context accuracy will be proposed from the `601..605` development sweep for Damian's approval before freezing `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` and running `701..710`.
2. **Role of `T3_FrozenShared`:** Should frozen-shared reuse fraction be a required gate or remain a diagnostic metric alongside `T1/T2`?
3. **Mixed-precision audit for Phase 5 state:** Should `mixed_f32_f64` be audited for the new learned-routing, trained-readout, and context-state variables in Phase 5, or deferred to a post-Phase-5 performance pass while keeping `cuda_float64` / `cpu_float64` authoritative?

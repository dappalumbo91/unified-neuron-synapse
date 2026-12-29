# v0.8.0 Phase 5 — Scale-Out, Routing, Readouts, and Cross-Task Reuse: Integration Design

**Status:** Design only. No experiments were run, no core code was changed, and no tag was created for this document.
**Baseline commit:** `10f8d0b` (v0.8.0 Phase 3B)
**Parent design:** `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md` (step 5 of its proposed implementation order: "Scale-out: multi-layer / multi-column routing and modular readouts across task families")
**Evidence base:** `docs/validation/V0_8_0_PHASE1_PRECISION_REPORT.md`, `docs/validation/V0_8_0_PHASE2_INTEGRATED_CORE_REPORT.md`, `docs/validation/V0_8_0_PHASE3_CONTINUAL_LEARNING_REPORT.md`, `docs/validation/V0_8_0_PHASE3B_ROUTING_PROTOCOL.md`, `docs/validation/V0_8_0_PHASE3B_ROUTING_REPORT.md`
**Phase 4 status:** Phase 4 (generalization, Cap 6, and the GRU baseline audit) is running separately. Every place where a Phase 4 finding feeds into this design is marked **[PHASE 4 PENDING]**. No Phase 4 numbers appear in this document.
**Date:** 2026-12-28

> **Rule status.** This document proposes designs and experiments. It does not set, change, or relax any gate, threshold, tolerance, scoring rule, seed assignment, or selection rule. Every proposed new rule is listed in Section 13 as an **OPEN QUESTION FOR DAMIAN**. Where an existing gate applies (Capabilities 3–7), that gate is reused unchanged.

---

## 0. Governing Objective

The objective is a **unified general-purpose AI architecture** that learns across task families, forms reusable representations, adapts, generalizes, and retains knowledge, and that can eventually be evaluated as a replacement for conventional neural networks under matched parameter and training budgets. Biological mechanisms (compartmental dendrites, STP-AdEx adaptation, OP4a/OP4b coordination, reward-modulated pair-based STDP, consolidation) are **computational tools** toward that objective. Phase 5 adds no new neuron categories; every proposed component reuses the existing unified neuron, dynamic synapse, and column structure, and any addition would need a demonstrated computational need and Damian's decision.

The approved UAN v1.0 decisions stay fixed throughout Phase 5: conductance handoff; one non-negative weight with independent STP `(u, x)`; AIS-only spike/reset; spike output; `K` dendrites (`K=2` default); Jahr–Stevens Mg block; units mV, ms, nS, pF, pA; SciPy reference solver plus fixed-step hybrid production solver; reward-modulated pair-based STDP eligibility.

Phase 5 scope as authorized: scale-out to multiple layers, columns, routing patterns, and readouts, with cross-task transfer and reuse, followed by the full v0.8.0 release (tag, SHA-256 manifest, CHANGELOG, Hugging Face snapshot).

---

## 1. Evidence Carried Into Phase 5

| Source | Finding (as reported) | Consequence for Phase 5 |
|---|---|---|
| Phase 1 | `cpu_float64` is the default scientific reference; `cuda_float64` is the verified GPU learning path; `mixed_f32_f64` passed every applicable frozen gate on CPU and CUDA (only passive synaptic receptor buffers in `float32`); `float32_inference_only` is blocked for online learning. | Scale-out keeps the same policy (Section 9). |
| Phase 2 | Configuration-driven core supports arbitrary layers, columns per layer, units per column, `num_dendrites in {1, 2, 4}`, and routing patterns `all_to_all`, `one_to_one`, `feed_forward`, `lateral`, `recurrent`, `skip` with explicit delays. Cap 3, Cap 4, and Cap 5 reproduced v0.7.2 exactly. | Multi-layer and multi-column structure already exists and is covered by a determinism test; Phase 5 evaluates it on learning tasks rather than building it from scratch. |
| Phase 3 | `M3_ContextGated` (2 columns, discrete `context_id`) gave `full_reversal` T2 `0.8400`, joint `0.8375`, forgetting `0.0000` (seeds `101`–`110`). `M1_FastSlow` was the only context-free mechanism to lift `partial_conflict` T2 (`0.6200 -> 0.7325`). `M2_Importance` protected Task 1 but suppressed Task 2 (`partial_conflict` T2 `0.5500`). `M4_BudgetedReplay` halved `partial_conflict` forgetting (`0.2500 -> 0.1250`) but opposed Task 2 on `full_reversal`. `C3` (context gating + unscoped fast/slow boundary consolidation) lowered inactive-column T1 after from `0.8350` to `0.7625`. | Composition rules at scale must scope consolidation to the active context (Section 6). |
| Phase 3B | `pre_id % 2` (`modulo`) routing put both active `partial_t2` channels of a class on one dendrite; 22/40 seed-101 test trials tied in spike count. Dev selection (seeds `201`–`205`) chose `R2_K4_OnePerDendrite_Raw`. Confirmation seeds `301`–`310`: `partial_conflict` R2 T2 `0.7975` (9/10), joint `0.8187` < same-seed linear `0.8500` (**FAIL**); `full_reversal` R2 joint `0.8300` > linear `0.5038` (**PASS**). R2 lowered T1 before Task 2 (confirmation `0.8825 -> 0.8400` vs R0). The readout received only scalar AIS spike counts and soma peaks; per-dendrite voltages were not used except by the `R1` tie-breaker. Dev-seed joint (`0.8825`) did not fully transfer to confirmation (`0.8187`). | Routing and readout are representation-level levers; Task 1 accuracy under balanced routing is the open Cap 7 gap (Sections 3–4). |
| Phase 3B | `R1` (branch-aware tie-break), `R3` (area-conserved `K=4`), `R4` (`R3` + branch readout), and `R5` (dual-dendrite fan-out) were evaluated on development seeds only. | These are candidates to re-enter Phase 5 selection on new development seeds, not confirmed results. |
| v0.7.2 WP3 | Cap 6 best UAN mean OOD `0.8539`, gap `0.0644` vs `ParamMatched_Linear_8p` gap `0.0278` (**Refine**). `Conv_GRU_230p` stayed at chance on Cap 5, Cap 6, and most Cap 7 seeds under the campaign budget. | **[PHASE 4 PENDING]** Phase 4 generalization results and the GRU baseline audit decide which generalization mechanisms and which conventional baselines Phase 5 compares against. |

**Code observations relevant to scale-out** (read from `src/unified_neuron_synapse/network/integrated_core.py` and `src/unified_neuron_synapse/plasticity/consolidation.py` at `10f8d0b`; not experimental findings):

1. **Hidden-layer credit is a global scalar.** In `run_trial`, a plastic edge whose postsynaptic neuron is in the active readout gets the usual A5 output-specific `delta`; any other plastic edge (for example, an edge into an earlier layer) gets `delta = +0.25` if the trial prediction is correct and `-0.25` otherwise. Multi-layer learning therefore currently relies on a single global reward sign for hidden edges.
2. **`linear_projection` readout weights are fixed at random initialization.** They are drawn once from the seed and are not updated by any learning rule in the core, so this mode is a random projection, not a trained linear head.
3. **Per-dendrite peaks are recorded only when a head uses `branch_aware_spike_count`.** `v_dend_max_t` is collected only if some readout mode is `branch_aware_spike_count`, and that mode uses only `max_k v_dend[k]` and only to break spike-count ties.
4. **Context gating is scoped to one layer.** `ContextGatedSubpopulationHook` takes a single `layer_index` (default 0), maps each `context_id` to a column of that layer (round-robin when more contexts than columns arrive), and selects a per-column readout head. Edges are assigned to a column by their postsynaptic neuron in that layer.
5. **Dendrite routing modes** are `modulo` (default), `one_per_dendrite`, and `all_dendrites` (fan-out at `g_bar / K`), set per `RoutingConnectionConfig`.

---

## 2. Layer and Column Composition

### 2.1 Building blocks (all existing)

- **Unit:** the unified neuron with `K` dendrites (`K=2` default; `K=1` or `K=4` configurable), AIS-only spike/reset, spike output, STP `(u, x)` and AdEx adaptation as configured.
- **Column:** `units_per_column` units (2 in the Cap 3–7 configurations) plus optional OP4a/OP4b coordination neurons. A column is the unit of modularity and the unit that context gating addresses.
- **Layer:** `num_columns` columns sharing one `UnitMechanismConfig` (`LayerConfig`).
- **Connection:** `RoutingConnectionConfig` from `(src_layer, src_column)` to `(dst_layer, dst_column)`, with a pattern, delays, plasticity flag, target compartments, and dendrite routing mode. `src_layer = -1` is the input population.

### 2.2 Proposed composition patterns to evaluate

| Pattern | Structure | Intended role | Notes |
|---|---|---|---|
| `S0_SingleLayer` | 1 layer, 1–2 columns (Phase 2/3/3B configurations) | Reference; must reproduce earlier results exactly with default settings | Backwards-compatibility anchor |
| `S1_TwoLayer_Shared` | Layer 0 shared feature columns; layer 1 task columns with per-task heads | Test whether a shared first layer forms representations reusable across tasks | Hidden edges into layer 0 receive the global-scalar `delta` (observation 1) |
| `S2_TwoLayer_ColumnPaired` | Layer 0 columns paired one-to-one with layer 1 columns (`one_to_one`), lateral connections optional | Keep context separation through depth | Context gating would need to cover both layers (Section 6) |
| `S3_ParallelColumns` | 1 layer, `N` columns in parallel, each with its own head, combined by a head selector | Scale context-gated sub-populations beyond 2 tasks | Column count vs number of contexts is an open question (Section 13) |
| `S4_SkipInput` | Input also connected directly to layer 1 (`skip`), optionally non-plastic | Give deeper readouts direct access to input features | Skip edges already supported |

No pattern introduces a new neuron type. Depth, width, and routing are configuration choices over the existing unit.

### 2.3 Accounting

Every configuration reports, from `accounting()` plus consolidation `budget_summary()`: neurons (input / column / coordination), total compartments, directed edges, plastic edges, coordination edges, readout parameters, trainable parameters, total parameters, consolidation state parameters, replay buffer size and extra replay trials, and whether a context signal is used at training and at evaluation. Physical synapse counts and unique directed cell-pair counts stay reported separately.

---

## 3. Routing Options

Routing has two levels: **inter-column routing** (which column output reaches which column input) and **dendritic routing** (which input lands on which dendrite of the receiving unit). Phase 3B showed the dendritic level can decide whether a task is learnable.

### 3.1 Structured (fixed) dendritic routing

| Option | Definition | Status |
|---|---|---|
| `modulo` | `pre_id % 2` style assignment (default) | Known to cause same-dendrite collisions for `partial_t2` |
| `one_per_dendrite` | `ch i -> dend_(i mod K)` | Phase 3B selected `R2` (`K=4`); raised Task 2, lowered Task 1 |
| `all_dendrites` | every input to every dendrite at `g_bar / K` | `R5`, dev seeds only |
| Area-conserved `K=4` | `one_per_dendrite` with per-dendrite capacitance, leak, and axial coupling scaled by `2/K` | `R3`/`R4`, dev seeds only; candidate for recovering Task 1 |
| Balanced assignment | assign channels to dendrites so that no class of any evaluated task places all its active channels on one dendrite, chosen without using labels at run time (for example, a fixed permutation or stride) | Proposed candidate; must be task-agnostic and declared before selection |

The hypothesis that the `R2` Task 1 drop comes from doubled dendritic load and single-input dendrites was reported in Phase 3B as consistent with the audit but not separately isolated. Area-conserved geometry is the direct test of the load part of that hypothesis.

### 3.2 Structured inter-column routing

`feed_forward`, `one_to_one`, `all_to_all`, `lateral`, `recurrent`, and `skip` are already implemented. Phase 5 compares sparse (`one_to_one`) against dense (`all_to_all` / `feed_forward`) inter-column connections, and lateral or recurrent connections only where a measured benefit justifies their extra edges and delays.

### 3.3 Learned or context-driven routing

| Option | Mechanism | Parameter cost | Risk |
|---|---|---|---|
| Context-driven column selection | Existing `M3` map from `context_id` to column | One map entry per context | Depends on a discrete context signal; withholding it collapsed `full_reversal` T2 to `0.1850` in Phase 3 |
| OP4a/OP4b gating | Existing coordination circuit driven by context or modulatory input | Coordination edges (Phase 3 `C4`: 22 directed edges vs 16) | `C4` matched `M3` exactly in Phase 3; benefit at scale untested |
| Learned dendritic assignment | Slow, reward-modulated choice of target dendrite per input, restricted to existing synapses | State per candidate assignment; no new weights if it only selects among existing edges | Could become task-specific fitting; must be declared task-agnostic and selected on development seeds only |
| Activity-dependent routing | Route by recent column activity (for example, which column responds most), without an external context signal | Small state | Could provide context inference when `context_id` is unavailable; untested |

Learned routing is evaluated only if it is declared before selection, adds no new neuron category, and is counted in parameter and budget accounting.

---

## 4. Branch-Aware and Multi-Readout Design

### 4.1 Motivation

Phase 3B found that the readout collapsed per-dendrite voltages into scalar spike counts and soma peaks, and that reading dendritic peaks on the same trained `modulo` network lifted seed-101 `partial_t2` from `0.750` to `0.875`. The branch-aware tie-breaker `R1` improved dev `partial_conflict` T2 (`0.7500 -> 0.8200`) without changing routing, but was not confirmed.

### 4.2 Readout feature vector

Proposed readout input per source unit, all already computed by the solver:

- AIS spike count (existing spike output; unchanged as the primary output);
- soma peak voltage;
- per-dendrite peak voltages `v_dend[0..K-1]`;
- optionally, spike count within sub-windows of the trial.

The spike output of the neuron is not changed; the readout only reads additional internal state that the solver already produces.

### 4.3 Candidate readout heads

| Head | Description | Trainable readout parameters |
|---|---|---:|
| `H0_spike_count` | Existing default with soma tie-break | 0 |
| `H1_branch_tiebreak` | Existing `branch_aware_spike_count` (`branch_weight = 0.5`) | 0 |
| `H2_branch_score` | Decision from a fixed, declared combination of spike counts and per-dendrite peaks (not only on ties) | 0 |
| `H3_trained_linear_branch` | Linear head over the branch feature vector, trained by the same reward-modulated rule or a declared local delta rule | `num_outputs * feature_dim + num_outputs` |
| `H4_fixed_random_projection` | Existing `linear_projection` (fixed random weights) | counted as currently reported |

`H3` would turn the currently untrained `linear_projection` into a trained head; its training rule, and whether its parameters count toward parameter matching, must be declared before selection. Any comparison with `ParamMatched_Linear_8p` reports readout parameters separately and in the total.

### 4.4 Multi-readout organization

- One head per task or task family, attached to designated layer/column subsets (already supported by `ReadoutHeadConfig`).
- A head selector chooses the active head by `context_id` (existing `resolve_readout_name`), or by an inferred context when no signal is given (Section 3.3).
- Shared columns below the heads are the candidate site of reusable representations (Section 5).
- Heads are evaluated independently and recorded in `all_readouts`, so cross-head interference can be measured.

---

## 5. Cross-Task Transfer and Representation-Reuse Experiments

These experiments test the governing objective directly: whether representations learned for one task help another task or task family.

### 5.1 Task families available

The seven capability benchmarks already in the repository: signal integration, selective processing, temporal learning (Cap 3), adaptation (Cap 4), delayed association (Cap 5), generalization (Cap 6), and stability (Cap 7, `partial_conflict` and `full_reversal`). Input adapters map each family to the same spike-train interface.

**[PHASE 4 PENDING]** Which Cap 6 generalization mechanisms (timing-tolerant encoding, redundancy, rate normalization, train-only augmentation) and which readout choices Phase 4 retains, and the outcome of the GRU baseline audit, determine the Cap 6 configuration and the conventional baselines used in the transfer comparisons below.

### 5.2 Proposed experiments

| ID | Experiment | Procedure | What it measures |
|---|---|---|---|
| `T1_SequentialFamilies` | Learn family A, then family B, with shared columns | Train on A; record A accuracy; train on B; re-test A and B | Retention of A and acquisition of B across families |
| `T2_TransferInit` | Pretrain on A, then train B from the pretrained weights vs from scratch | Compare B learning curves and final B accuracy, same B training budget | Forward transfer (reuse) |
| `T3_FrozenShared` | Freeze shared columns after A; train only a new head (and optionally task columns) on B | Compare with full fine-tuning | Whether shared features are reusable without retraining |
| `T4_SharedVsSeparate` | Shared columns vs context-separated columns for A and B | Compare joint accuracy and parameter counts | Cost/benefit of sharing |
| `T5_WithinCap7Reuse` | `partial_conflict`: channels 0 and 3 keep their labels across tasks | Measure whether the consistent channels' learned weights are reused by Task 2 | Reuse under partial conflict |
| `T6_ContextUnavailable` | Evaluate transfer tasks with `context_id` withheld | Compare with context provided | Dependence on the context signal |

Transfer is reported in both directions where meaningful, and every experiment reports the from-scratch control on the same seeds.

### 5.3 Transfer metrics

- **Forward transfer:** B accuracy after pretraining on A minus B accuracy from scratch, at matched B training trials; and trials needed to reach the B reference accuracy, if reached.
- **Backward transfer / retention:** A accuracy after learning B minus A accuracy before B.
- **Joint score** across tasks, as in Cap 7, where two tasks are involved.
- **Reuse fraction:** share of B performance retained when shared columns are frozen (`T3`) relative to full fine-tuning.
- Parameter, edge, compartment, and replay budgets for every condition.

No transfer threshold is proposed here. Whether transfer results are judged against any numeric criterion is an **OPEN QUESTION FOR DAMIAN** (Section 13).

---

## 6. Composing the Phase 3 Mechanisms at Scale

| Mechanism | Phase 3 result | Scale-out composition proposal |
|---|---|---|
| `M3_ContextGated` | Solved `full_reversal` retention; best `partial_conflict` joint in Phase 3 | Extend column assignment from one `layer_index` to a **column stack** across layers (same context selects the paired column in every layer), so separation survives depth. Keep the no-context control. |
| `M1_FastSlow` | Helped Task 2 acquisition; unscoped boundary consolidation hurt inactive columns in `C3` | Scope consolidation and boundary decay to the active context's column stack; inactive columns are not consolidated or decayed at another context's boundary. |
| `M2_Importance` | Protected Task 1 but suppressed Task 2 | Keep as an ablation only; if combined, compute importance per column stack and apply protection only within the active context. |
| `M4_BudgetedReplay` | Halved `partial_conflict` forgetting; opposed Task 2 on `full_reversal` | Replay stored with its `context_id`, and replayed only into the column stack of that context; replay trials counted in the budget. |
| `OP4a/OP4b` | `C4` matched `M3` | Candidate gating for learned or activity-dependent routing (Section 3.3). |
| Routing/readout (`R1`–`R5`) | `R2` fixed Task 2 acquisition, lowered Task 1 | Combine balanced routing with area-conserved geometry and branch-aware or branch-score readouts, to test recovering Task 1 while keeping Task 2. |

Composition order within a trial: routing and gating select the active pathway; A5 writes fast weights on active plastic edges; consolidation hooks filter updates (`filter_weight_update`) and act at trial end and task boundaries, scoped to the active context; the selected readout head produces the decision.

Context assignment when there are more contexts than columns currently wraps round-robin, which would make two contexts share a column. How to handle that case (more columns, shared columns with consolidation protection, or another policy) is an **OPEN QUESTION FOR DAMIAN**.

---

## 7. Credit Assignment Across Layers

Observation 1 in Section 1 means hidden-layer edges learn from a single global reward sign. Candidate approaches, all using the existing reward-modulated pair-based STDP eligibility:

1. **Keep the global scalar** (current behavior) as the reference.
2. **Per-column reward:** use the error of the readout head attached to the edge's column stack, so columns serving different heads get their own feedback.
3. **Top-down feedback routing:** fixed feedback connections from readout units to earlier layers that modulate local eligibility, using existing synapse types and delayed arrival.

Backpropagation through time is not proposed. Which approach is adopted is decided by development-seed results and Damian's decision; none changes the A5 rule itself.

---

## 8. Compute Budget (One RTX 5070 or CPU)

Recorded wall times from earlier phases, used only as planning references:

| Run | Recorded wall time |
|---|---:|
| Phase 2 Cap 3–5 regressions, 10 seeds, `cpu_float64` | `1538.5 s` |
| Phase 3 continual-learning ablations, 5 workers | `1738.8 s` |
| Phase 3B full run (dev, confirmation, historical, Cap 3–5 non-regression) | `5981.9 s` |
| Phase 1 precision audit | `7640.9 s` (timings not a controlled throughput benchmark; GPU shared) |

Planning approach:

- Cost grows with compartments, edges, layers, and trials. Multi-layer candidates add compartments and edges roughly in proportion to units and connections; `K=4` adds dendritic compartments.
- Before the development sweep, run a short timing probe (one seed, one candidate per composition pattern) and record wall time per seed, to estimate the full sweep cost. This probe records timing only and is not used for selection.
- CPU `cpu_float64` with process workers is the default for scientific results. `cuda_float64` is available as the verified GPU path for larger sweeps, with results checked against `cpu_float64` on a sample of seeds before use.
- Throughput and energy figures are recorded only under verified idle GPU conditions, with idle power logged, because earlier GPU timings were affected by contention.
- Everything runs locally on the RTX 5070 or CPU; no paid compute.
- Long runs checkpoint after each stage (as Phase 3B did before its regression step) so an interrupted run resumes without recomputation.

---

## 9. Precision Policy

Unchanged from Phase 1:

| Mode | Phase 5 use |
|---|---|
| `cpu_float64` | Default scientific reference for all reported results |
| `cuda_float64` | Verified GPU learning path; allowed after sample-seed agreement with `cpu_float64` is recorded |
| `mixed_f32_f64` | Explicit opt-in only; verified for the tested allocation and probes, which does not approve moving more state to `float32` |
| `float32_inference_only` | Blocked for online learning |

New Phase 5 state (consolidation state, routing state, trained readout weights if `H3` is adopted, replay buffers) is kept in `float64`, consistent with master weights, A5 updates, and bound checks. Scale-out configurations have not been precision-audited; if a reduced-precision mode is proposed for them, it would need an audit against the existing frozen precision gates first.

---

## 10. Candidate and Seed Protocol (Phase 3B Style)

The protocol below follows the Phase 3B structure. It is a proposal until frozen; the seed ranges and selection rule are **OPEN QUESTIONS FOR DAMIAN** (Section 13).

1. **Protocol freeze.** Write `docs/validation/V0_8_0_PHASE5_SCALE_OUT_PROTOCOL.md` listing candidates, budgets, selection rule, and seeds; record its SHA-256 before any candidate is evaluated.
2. **Stage 1 — development selection.** Evaluate all declared candidates on development seeds that have not been used for selection or confirmation before. Proposed ranges: development `401`–`405`. Apply the frozen selection rule and select one winner before Stage 2. **[Note added 2026-12-28: the proposed development seeds 401–405 are superseded by Section 13A.]**
3. **Stage 2 — fresh confirmation.** Evaluate the reference configuration, the selected winner, and the parameter-matched baselines on fresh confirmation seeds, proposed `501`–`510`. Also report historical seeds `101`–`110` for comparison only, never for selection. Seeds `201`–`205` and `301`–`310` were used in Phase 3B and are not proposed as fresh confirmation seeds. **[Note added 2026-12-28: the proposed confirmation seeds 501–510 are superseded by Section 13A.]**
4. **Non-regression.** Re-run Cap 3, Cap 4, and Cap 5 on default settings for seeds `101`–`110` and compare with the v0.7.2 baselines, as in Phase 3B; evaluate the winner on those capabilities as well, reported separately.
5. **No post-hoc changes.** No candidate, hyperparameter, or selection rule changes after confirmation or historical seeds are inspected. Unsuccessful candidates stay in the raw JSON and report.

Proposed selection rule, mirroring Phase 3B: (1) keep candidates that meet the existing acquisition conditions of the tasks involved (for Cap 7, mean `Acc_T2 >= 0.70` on both regimes, and the Phase 3B forgetting condition as used there); (2) maximize the minimum joint score across the evaluated regimes or task pairs; (3) within `0.005`, prefer fewer parameters/directed edges, then fewer compartments. Reusing the Phase 3B rule unchanged is the default proposal.

**[PHASE 4 PENDING]** If Phase 4 selects a generalization configuration, it is added as a fixed component of every Phase 5 candidate or as a declared candidate factor, decided before the protocol is frozen.

---

## 11. Metrics to Report

- **Cap 7 (both regimes):** T1 before, T2 acquisition, seeds with `T2 >= 0.70`, T1 after, joint score, forgetting, and the regime verdict against the unchanged Cap 7 gate and the same-seed `ParamMatched_Linear_8p` joint.
- **Cap 3, Cap 4, Cap 5:** the existing regression metrics and gates, unchanged.
- **Cap 6:** ID, per-shift OOD (`jitter_4ms`, `dropout_30pct`, `rate_scale_1_5x`), mean OOD, and gap, against the existing Cap 6 rule. **[PHASE 4 PENDING]**
- **Transfer (Section 5):** forward transfer, backward transfer/retention, joint score, reuse fraction, from-scratch controls.
- **Representation diagnostics:** spike-count tie rate, per-dendrite peak separation between classes, and per-column activity by context, to explain routing and readout effects.
- **Budgets:** neurons, compartments, directed edges, plastic edges, trainable parameters, readout parameters, consolidation state, replay trials, context-signal use, wall time, and precision mode.
- **Baselines:** `ParamMatched_Linear_8p`, `Conv_MLP_130p`, `Conv_GRU_230p` under matched budgets. **[PHASE 4 PENDING]** GRU baseline adequacy from the Phase 4 audit.
- **Per-seed tables** for every condition and seed set, plus means and standard deviations.

---

## 12. Full v0.8.0 Release Checklist (After Phase 5)

1. Phase 4 and Phase 5 reports and raw JSON committed, with honest verdicts for every capability, including any that remain partial or failed.
2. Defaults reproduce v0.7.2 on Cap 3, Cap 4, and Cap 5 (10 seeds, `cpu_float64`).
3. Scientific Results Ledger appended; all earlier ledger lines verified byte-identical.
4. Releases `v0.1.0`–`v0.7.2`, their tags, and manifests unchanged.
5. Full `pytest` suite passes locally; `python scripts/check_hygiene.py` passes (no local absolute paths, raw human recordings, credentials, or personal information).
6. `CHANGELOG.md` entry for `v0.8.0` summarizing Phases 1–5 with verdicts.
7. `README.md` updated with the v0.8.0 status and reproduction commands.
8. `manifests/RELEASE_v0.8.0_SHA256.json` built with `scripts/build_manifest.py v0.8.0` and verified.
9. Commit and push to `main`; all CI jobs checked and green.
10. Annotated tag `v0.8.0` on the release commit; tag CI checked and green.
11. Hugging Face snapshot uploaded to the existing model repository linked from `README.md`, containing only releasable artifacts, then verified against the manifest.
12. Damian's approval of the release contents and verdict wording before tagging and upload.

---

## 13. Open Questions for Damian

Each item below is an **OPEN QUESTION FOR DAMIAN**. None is adopted by this document.

1. **OPEN QUESTION FOR DAMIAN — Phase 5 seed ranges.** Should Phase 5 use development seeds `401`–`405` and fresh confirmation seeds `501`–`510`, with `101`–`110` as historical comparison only?
2. **OPEN QUESTION FOR DAMIAN — selection rule.** Should Phase 5 reuse the Phase 3B development selection rule unchanged, or use a rule that also includes transfer metrics?
3. **OPEN QUESTION FOR DAMIAN — transfer criteria.** Should cross-task transfer and reuse experiments be judged against any numeric criterion, or reported descriptively alongside the existing Cap 3–7 gates?
4. **OPEN QUESTION FOR DAMIAN — Cap 7 status at release.** If `partial_conflict` still fails the unchanged Cap 7 joint gate after Phase 5, should v0.8.0 be released with Cap 7 recorded as partial?
5. **OPEN QUESTION FOR DAMIAN — trained readout heads.** May a trained linear readout over branch features (`H3`) be introduced, and do its parameters count toward parameter matching with `ParamMatched_Linear_8p`?
6. **OPEN QUESTION FOR DAMIAN — more contexts than columns.** When contexts outnumber columns, should the network add columns, share columns with consolidation protection, or use another policy, instead of the current round-robin wrap?
7. **OPEN QUESTION FOR DAMIAN — context signal.** Should evaluations without `context_id` be required for any claim, given that `full_reversal` success currently depends on the discrete context signal?
8. **OPEN QUESTION FOR DAMIAN — learned routing.** May learned or activity-dependent routing be included as candidates, provided they are declared before selection and fully budget-accounted?
9. **OPEN QUESTION FOR DAMIAN — GPU use for scientific results.** May `cuda_float64` be used for Phase 5 scientific results after sample-seed agreement with `cpu_float64`, or should all reported results stay on `cpu_float64`?

---

## 13A. Decisions Recorded (2026-12-28)

On 2026-12-28 (10:37 PM ET), Damian Arthur Palumbo made the following decisions. The nine questions in Section 13 are kept word for word as originally written. See also the [Phase 4B review addendum](../validation/V0_8_0_PHASE4B_REVIEW_ADDENDUM.md).

### 13A.1 Answer to Question 1 — Phase 5 seed ranges

- **Development seeds:** `601`–`605` (five seeds for development, debugging, and candidate selection).
- **Fresh confirmation seeds:** `701`–`710` (ten seeds).
- Confirmation seeds remain unavailable for configuration selection and tuning until the configurations and evaluation rules are frozen.
- Record model-initialization, task/data-generation, and environment seeds as separate fields wherever applicable.
- Phase 4B consumed seeds `401`–`405` and `501`–`510` (not every integer from `401` to `510`). None of these Phase 4B seeds may be reused for Phase 5 confirmation.
- All previously used seed results are preserved as historical or diagnostic evidence.

Questions 2–9 in Section 13 remain open.

### 13A.2 Reporting requirements

- **Stored parameters and functional degrees of freedom:** Report stored parameter count and effective functional degrees of freedom separately in future comparisons. For example, the Phase 4B binary `nn.Linear(8, 2, bias=False)` baseline stores 16 trainable weights, but only 8 independent weight differences govern its class decision boundary; full feature rank and nonzero gradients do not establish 16 independent decision-function degrees of freedom. See the [Phase 4B review addendum](../validation/V0_8_0_PHASE4B_REVIEW_ADDENDUM.md).
- **Runtime:** Keep the distinction between training procedures and precision in all runtime reporting. In Phase 4B, the UAN used one-pass online STDP in float64, while the linear and GRU baselines used multi-epoch full-batch Adam in float32. Those measurements are end-to-end implementation costs, not a matched training-budget comparison. See the [Phase 4B review addendum](../validation/V0_8_0_PHASE4B_REVIEW_ADDENDUM.md).

### 13A.3 Research direction

Cap 6 is not the primary proof of compartmental computational advantage. Phase 5 retains its existing research questions and investigates whether compartmental structure and dynamic synaptic learning help on nonlinear, temporally dependent, context-dependent, and transfer-oriented problems. Establish what each task requires, give conventional baselines equivalent information, and do not add arbitrary complexity to make the UAN win.

---

## 13B. Decisions on Questions 2–9 (2026-12-28)

On 2026-12-28 (10:54 PM ET), Damian Arthur Palumbo resolved Questions 2–9 in Section 13 and authorized proceeding with Phase 5 (Track A: transferable learning) in parallel with the adaptive maintenance and structural refinement research design (Track B). All nine original questions in Section 13 remain word for word as originally written.

### 13B.1 Governing objective

Continue development toward a unified general-purpose AI architecture capable of learning, transferring knowledge, adapting, retaining information, and ultimately providing an alternative to conventional neural-network architectures. Biological mechanisms inform the computational design; the ultimate objective remains general-purpose intelligence.

### 13B.2 Answers to Questions 2–9

- **Question 2 — Mechanism selection:** Use development seeds `601`–`605` for candidate selection and reserve fresh confirmation seeds `701`–`710` for final evaluation only. Select the simplest combination of mechanisms that meets the required task, transfer, retention, and generalization gates, using Pareto comparisons across capability, parameter count, state, computation, and memory. Never tune against the confirmation seeds.
- **Question 3 — Transfer criterion:** Measure forward transfer. Train on source task A, then introduce target task B. Compare against an identical architecture trained on B from scratch, against a control where the learned A representations are disabled or reset, and against an appropriate conventional baseline. Measure:
  - target learning curves and the number of examples required to reach a predefined threshold;
  - target final performance;
  - source-task retention;
  - joint performance;
  - negative transfer;
  - computational and parameter cost.
  A transfer benefit must be reproducible and must not depend on supplying more target-task information. Freeze numerical acceptance criteria from development experiments before confirmation.
- **Question 4 — Release with partial-conflict failure:** A research release may proceed with Cap 7 marked `Refine` or `Fail`, provided software verification, reproducibility, documentation, and release requirements pass. Never describe continual learning as solved while `partial_conflict` acquisition fails. Preserve negative results and known limitations.
- **Question 5 — Trained branch readout:** Test a trainable branch-aware readout alongside the existing shared and fixed readouts. Compare branch concatenation, shared readout, and branch-specific alternatives. Document routing, feature construction, and information access. Count all learned readout parameters and include them in baseline comparisons. Never hand-encode target classes into dendritic branch assignments.
- **Question 6 — Contexts beyond columns:** Treat context as a separate internal network state rather than permanently assigning one task to one column. Allow context representations to coordinate distributed populations, columns, and pathways while preserving shared computation across contexts.
- **Question 7 — Evaluation without context labels:** Evaluation must include conditions with no externally supplied context label. Retain oracle-context evaluation only as an upper-bound diagnostic. Test inferred context, unknown context, and transitions between contexts.
- **Question 8 — Learned routing:** Compare fixed routing, randomized routing, and trainable routing as separate experimental configurations. Measure route utilization, stability, transfer, task acquisition, parameter and state overhead, and generalization. Avoid fixed input-class-to-branch assignments; test whether routing can be learned from data and task feedback.
- **Question 9 — GPU precision:** Use `cuda_float64` as the primary Phase 5 learning execution mode, with `cpu_float64` as the scientific reference. Allow verified mixed-precision execution as a separate performance configuration only. Audit all new consolidation, routing, and context state before assuming the Phase 1 mixed-precision verification generalizes to them. Do not enable pure float32 online plasticity without a separate successful precision gate.

### 13B.3 Carry-forward accounting and research direction

Carried forward from Section 13A and the [Phase 4B review addendum](../validation/V0_8_0_PHASE4B_REVIEW_ADDENDUM.md):

- Report **stored parameter count** and **effective functional degrees of freedom** separately in all comparisons.
- Report UAN **one-pass online float64** runtime separately from conventional **multi-epoch full-batch float32** runtime.
- Cap 6 is not the primary proof of compartmental computational advantage. Phase 5 targets genuinely nonlinear, temporally dependent, context-dependent, and transfer-oriented problems, with conventional baselines given equivalent information.
- Do not add arbitrary complexity to make the UAN win.

---

## 14. Next Steps

- Wait for Phase 4 results and fill the **[PHASE 4 PENDING]** items from its report.
- Present Section 13 to Damian for decisions.
- After decisions, freeze the Phase 5 protocol, then implement and evaluate the declared candidates.


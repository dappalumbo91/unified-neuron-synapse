# v0.8.0 Integrated Learning Architecture — Design (WP4 of v0.7.2)

**Status:** Design only. No `v0.8.0` implementation code is added in `v0.7.2`; `src/` is unchanged relative to `v0.7.1`.
**Release:** `v0.7.2` Pre-v0.8.0 Validation Release
**Protocol:** `docs/validation/V0_7_2_VALIDATION_PROTOCOL.md` (frozen, SHA-256 `ce75431707d10d1a15f4fd356921630abead10b342a81d05167dc41568b33c9d`)
**Evidence base:** `docs/validation/V0_7_2_WP1_FLOAT32_AUDIT.json`, `docs/validation/V0_7_2_WP2_REGRESSION_CAP3_CAP4.json`, `docs/validation/V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json`, plus the retained `v0.7.1` results in `docs/validation/V0_7_1_REMEDIATION_REPORT.md`.
**Date:** 2026-12-28

> **Naming note:** The frozen protocol (§4–§5) names this artifact `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md`. The execution brief referred to `docs/architecture/V0_8_0_INTEGRATED_LEARNING_DESIGN.md`. The protocol name is used as the canonical file; `docs/architecture/V0_8_0_INTEGRATED_LEARNING_DESIGN.md` is a byte-identical copy so either reference resolves.

---

## 0. Governing Objective

The objective is a **unified general-purpose AI architecture** that learns across different task families, forms reusable representations, adapts, generalizes, and retains knowledge, and that can be compared head-to-head with conventional neural networks under controlled parameter and training budgets. The biological mechanisms below (compartmental dendrites, VIP/SST disinhibitory gating, three-factor STDP, STP and AdEx adaptation) are **engineering tools** used because they supply useful computational primitives: nonlinear subunit computation, input-dependent routing, local credit assignment across delays, fast gain control, and state-dependent plasticity. They are not the goal, and `v0.8.0` is not a narrowly scoped neuroscience simulator. Every mechanism is kept, modified, or dropped strictly according to measured task performance against the parameter-matched and conventional baselines.

---

## 1. Evidence Carried Into the Design

| Capability / audit | v0.7.2 result (verbatim source JSON) | Design consequence |
|---|---|---|
| WP1 precision | `CUDA float64` passed all 15 Probe 1B gates. `CPU float32` and `CUDA float32` each failed exactly one gate, `bound_hit_diff` (rate `0.0559375` vs `<= 0.02`), with identical accuracy (mean abs diff ID/OOD `0.0`). Probe 1A `float32` reset-window max `\|ΔV\| = 64.96 mV` (`step`) / `21.33 mV` (`step_fast`) and max spike-time shift `0.364` / `0.384 ms`. `mixed_precision_required = true`. | Online plasticity and bound checks run in `float64` until a mixed-precision mode is implemented and audited (§7). |
| WP2 Cap 3 regression | `A5` STDP fresh ID `0.91625`, fresh OOD `0.8925`, `8/10` seeds `> 0.75`; `float32` identical to `float64`. Passed. | `A5` is the default local learning rule. |
| WP2 Cap 4 regression | `UAN_STP_AdEx` pre-shift `0.9875`, steady-state post-shift `0.99833`, `10/10` seeds recovered; `UAN_Fixed` steady-state `0.5`. Passed. | `STP-AdEx` fast adaptation is kept as the input-statistics adaptation stage. |
| WP3 Cap 5 | `UAN_ThreeFactor_STDP_A5` `0.9617` / `0.9517` / `0.9467` at 25 / 50 / 100 ms, `10/10` seeds `≥ 0.75` at every delay. **Retain**. | Delayed associative credit assignment works with `A5`; reuse as the association primitive. |
| WP3 Cap 6 | Best UAN `UAN_Full_Compartmental_A5`: ID `0.9183`, mean OOD `0.8539` (`≥ 0.80` met), gap `0.0644` vs `ParamMatched_Linear_8p` gap `0.0278`. **Refine**. | Generalization gap is an open weakness; needs representation-level mechanisms (§5). |
| WP3 Cap 7 | `partial_conflict`: `A5` T2 `0.62` (`< 0.70`), joint `0.6025` vs `0.8900`. `full_reversal`: `A5` T2 `0.7625`, joint `0.50375` vs `0.5`, but T1 after `0.245`, forgetting `0.59`. Overall **Refine**. | Continual-learning / consolidation is the primary bottleneck (§6). |

---

## 2. Target Architecture Overview

```
 input streams (task-family adapters)
        │
        ▼
 [Input encoding] ──► spike / event trains or rate codes, per modality
        │
        ▼
 [Column layer ℓ = 1..L]  each column =
     K2 compartmental units (dendritic subunits, nonlinear integration)
   + OP4a/OP4b coordination (input-dependent gating / routing)
   + STP-AdEx fast adaptation (gain control on input statistics)
   + dynamic synapses with delayed arrival
   + local A5 three-factor STDP (bounded step, subthreshold eligibility)
   + consolidation state (fast weights, slow weights, importance / protection mask)
        │  inter-column routing (configurable topology: feed-forward, recurrent, lateral)
        ▼
 [Modular readouts]  one or more task heads; task-context signal selects / gates heads
        │
        ▼
 [Memory & consolidation controller]  replay buffer of compressed traces, task-boundary detection,
                                      consolidation schedule, protection of consolidated weights
```

All blocks are configuration-driven: number of layers, columns per layer, units per column, dendritic subunits, routing pattern, readout heads, and which learning mechanisms are enabled are declared in a network-organization config rather than hard-coded.

---

## 3. Component Specifications

### 3.1 `K2` compartmental processing (dendritic nonlinearity / spatial selectivity)

- **Role:** Provide nonlinear subunit computation inside each unit, so that a unit can implement feature conjunctions and branch-specific selectivity that a point neuron cannot. `v0.7.1` Cap 1 retained `K2_v061_Calibrated` at `1.000 ± 0.000` against parameter-matched MLPs (`0.779`, `0.762`).
- **Integration:** Use the `v0.6.1` calibrated `K2` profile (`num_dendrites = 2`, `spike_mode = "adex"`) as the default unit in every column. Expose `num_dendrites` and per-branch input assignment as configuration so branch count can scale with task complexity.
- **Evidence link to Cap 6:** `UAN_Full_Compartmental_A5` (the `K2` profile) was the best UAN variant on Cap 6 (mean OOD `0.8539`, `10/10` seeds mean OOD `≥ 0.80`, gap `0.0644`) versus `UAN_ThreeFactor_STDP_A5` (mean OOD `0.8511`, `8/10`, gap `0.0706`). The compartmental variant is slightly more reliable across seeds, but it does not close the gap to the baseline; dendritic nonlinearity alone is not a generalization solution.

### 3.2 `OP4a/OP4b` circuit coordination (verified `2×2` factorial interaction)

- **Role:** Input-dependent routing and gating between populations, used as an attention / selection primitive.
- **Evidence (`v0.7.1` Cap 2):** `OP4b` main effect `+0.178` accuracy (`p = 1.09e-6`); `OP4a` main effect `+0.025` (`p = 2.56e-4`); interaction `+0.050` (`p = 6.14e-3`); `OP4a` alone with `OP4b` off has `0.000` effect (`p = 1.00`); combined cell `0.977`.
- **Integration:** Implement coordination as a configurable gating block whose control signals can come from (a) modulatory context (task or stream identity), (b) top-down feedback from readouts, or (c) a learned routing head. Because `OP4a` only helps when `OP4b` is active, the two are enabled together by default; `OP4a`-only configurations are allowed but not default.
- **Use for continual learning:** The same gating can select which sub-population is plastic for the current context (§6.3), which is the proposed route to reducing interference in `partial_conflict`.

### 3.3 Remediated three-factor `A5` STDP (bounded-step + subthreshold eligibility)

- **Role:** Local, event-driven credit assignment across delays, without backpropagation through time.
- **Definition (frozen from `v0.7.1`/`v0.7.2`):** bounded step `eta_eff = 0.04`, `e_clip = 2.0`, and voltage-gated subthreshold eligibility `0.5 * p_peak * dep_frac` when `out_count == 0` and `delta > 0`; weight bounds `w_min = 0.05`, `w_max = 2.0`.
- **Evidence:** WP2 Cap 3 fresh ID `0.91625`, OOD `0.8925` (`8/10`); WP3 Cap 5 `0.9617` / `0.9517` / `0.9467` at 25 / 50 / 100 ms with delay sensitivity `0.0150`.
- **Integration:** `A5` is the default plasticity kernel on plastic synapses. It is extended, not replaced, by the consolidation mechanisms in §6: the `A5` update writes to **fast weights**; consolidation moves reliable changes into **slow weights**.
- **Known limit:** `A5` learns Task 1 well (T1 before `0.835`) but Task 2 acquisition under `partial_conflict` reaches only `0.62`, and under `full_reversal` Task 2 is learned (`0.7625`) by overwriting Task 1 (T1 after `0.245`). The rule itself has no mechanism to protect earlier knowledge.

### 3.4 `STP-AdEx` fast adaptation

- **Role:** Fast, unsupervised gain control that tracks input statistics, stabilizing activity when the input distribution shifts.
- **Evidence:** WP2 Cap 4 `UAN_STP_AdEx` pre-shift `0.9875`, immediate post-shift `0.9`, steady-state `0.99833`, mean recovery `24.0 ms`, `10/10` seeds recovered, vs `UAN_Fixed` steady-state `0.5`.
- **Integration:** Keep as a per-unit / per-synapse front-end adaptation stage in every column. It is a candidate contributor to OOD robustness for rate and statistics shifts, but Cap 6 shows the `rate_scale_1_5x` shift is the weakest OOD condition for `UAN_Full_Compartmental_A5` (`0.8033`) versus `ParamMatched_Linear_8p` (`0.9967`); whether adding `STP-AdEx` to the Cap 6 circuit reduces that specific drop is an experiment for `v0.8.0`, not an established result.

### 3.5 Persistent learning, memory and consolidation

See §6. This is the new component that `v0.8.0` must add; nothing in `v0.7.x` provides retention across conflicting tasks.

### 3.6 Configurable network organization

- **Network config** declares: `layers`, `columns_per_layer`, `units_per_column`, `dendrites_per_unit`, `routing` (feed-forward / recurrent / lateral / skip), `coordination` (`OP4a`, `OP4b` on/off), `adaptation` (`STP`, `AdEx` on/off), `plasticity` (`A5` parameters), `consolidation` (on/off and schedule), `readouts` (list of heads with input columns), and `precision_policy`.
- **Multi-layer / multi-column routing:** columns are the unit of modularity; routing tables connect column outputs to column inputs with explicit delays, reusing the delayed-arrival event semantics already validated in `v0.6.1`.
- **Modular readouts:** each task family gets a readout head over designated columns; a context signal selects the active head. Shared columns below the heads are where reusable representations form.
- **Task-family generality:** input adapters convert each task family (temporal sequences, delayed associations, distribution-shifted inputs, sequential tasks) into the same event/feature interface, so the same core is evaluated on all seven capability families without per-task rewrites of the core.
- **Parameter accounting:** every configuration reports trainable and total parameters and directed edges, as the `v0.7.0`–`v0.7.2` benchmarks do, so comparisons with `ParamMatched_Linear_8p`, `Conv_MLP_130p` and `Conv_GRU_230p` stay controlled.

---

## 4. Learning Pathways

1. **Fast local learning:** `A5` three-factor updates on fast weights during a trial, modulated by the task feedback signal (`delta`).
2. **Fast adaptation:** `STP-AdEx` adjusts gains on the timescale of tens of ms (WP2 mean recovery `24.0 ms`) without changing learned weights.
3. **Coordination:** `OP4a/OP4b` gating selects which pathways are active for the current context.
4. **Consolidation:** at detected boundaries or scheduled intervals, fast-weight changes that are consistent and useful are transferred to slow weights; importance estimates protect consolidated synapses from later overwriting.
5. **Recall / replay:** compressed activity traces of earlier tasks are replayed during consolidation so that shared representations remain compatible with earlier tasks.

---

## 5. Addressing the Cap 6 Generalization Gap

Observed (WP3): `UAN_Full_Compartmental_A5` ID `0.9183`, mean OOD `0.8539`, gap `0.0644`; `ParamMatched_Linear_8p` ID `0.9900`, mean OOD `0.9622`, gap `0.0278`; `Conv_MLP_130p` gap `0.0228`. Per shift for `UAN_Full_Compartmental_A5`: `jitter_4ms` `0.8983`, `dropout_30pct` `0.8600`, `rate_scale_1_5x` `0.8033`. The baseline is near-perfect on jitter (`0.9967`) and rate scaling (`0.9967`) and drops mainly on dropout (`0.8933`).

Design responses (to be tested, not assumed):

1. **Timing-tolerant encoding:** represent inputs with temporal pooling windows or dendritic coincidence windows wider than the `4 ms` jitter, so small timing shifts do not move spikes across decision boundaries.
2. **Redundant distributed codes:** spread each feature across several synapses / branches so `30%` dropout removes less information; `dropout_30pct` is the one shift where the baseline also drops, so redundancy helps both.
3. **Rate normalization:** use `STP-AdEx` adaptation and per-column activity normalization so a `1.5x` rate scaling changes spike counts less at the readout; `rate_scale_1_5x` is the weakest UAN shift (`0.8033`).
4. **Train-time augmentation within the training budget:** expose the learner to jittered / dropped / rescaled variants generated from training data only (never from test streams), keeping budgets matched.
5. **Readout robustness:** compare spike-count readouts with membrane-potential / integrated readouts, which are less sensitive to single-spike timing.

Acceptance for `v0.8.0` should reuse the frozen Cap 6 rule: mean OOD `≥ 0.80` AND gap `≤ ParamMatched_Linear_8p`, reported per shift. Any new threshold is Damian's decision.

---

## 6. Addressing the Cap 7 Stability Bottleneck

Observed (WP3):

- `partial_conflict`: `A5` T1 before `0.835`, T2 `0.62` (`0/10` seeds `≥ 0.70`), T1 after `0.585`, forgetting `0.25`, joint `0.6025` vs `ParamMatched_Linear_8p` joint `0.8900` (T2 `0.9425`). Task 2 is **not** acquired, so the `0.25` forgetting is not interpretable as stability.
- `full_reversal`: `A5` T2 `0.7625` (`6/10` seeds `≥ 0.70`), T1 after `0.245`, forgetting `0.59`, joint `0.50375` vs `ParamMatched_Linear_8p` `0.5`. The regime flag passed, but only narrowly, and Task 1 is largely overwritten: catastrophic forgetting.
- `UAN_ThreeFactor_STDP_A5_Homeostatic` did not solve either regime (partial T2 `0.5825`, full-reversal T2 `0.65`).

Design responses:

### 6.1 Fast / slow weight consolidation
Each plastic synapse holds `w_fast` (written by `A5`) and `w_slow` (consolidated). Effective weight `w = w_fast + w_slow`. After Task 1, consistent fast changes are consolidated into `w_slow`; `w_fast` is then free to learn Task 2. Readout uses both.

### 6.2 Importance-protected plasticity
Estimate per-synapse importance for previously learned tasks (e.g., accumulated magnitude of consolidated updates or sensitivity of the Task 1 readout). Scale later `A5` updates by `(1 - protection)` on important synapses, so Task 2 is learned preferentially on synapses that Task 1 does not rely on.

### 6.3 Context-gated sub-populations
Use `OP4a/OP4b` coordination driven by a task-context signal to route different tasks to partially separated sub-populations or dendritic branches. For `partial_conflict`, where Task 2 acquisition fails (`0.62`), separation reduces direct competition between the two mappings; for `full_reversal`, separation plus slow weights protects Task 1.

### 6.4 Replay / rehearsal
Keep a bounded buffer of compressed traces (spike-count or eligibility summaries) from earlier tasks and interleave brief replay during consolidation. Replay must be counted in the training budget.

### 6.5 Evaluation discipline
Report T1 before, T2 acquisition, T1 after, joint score and forgetting separately, and never interpret low forgetting as stability unless `Acc_T2 ≥ 0.70`. `UAN_Fixed` shows zero forgetting with T2 `≈ 0.52`, which is rigidity, not retention. Compare against `ParamMatched_Linear_8p`, `Conv_MLP_130p`, `Conv_GRU_230p` under the same budgets.

---

## 7. Precision Policy (Grounded in WP1)

| Mode | WP1 finding | Policy for `v0.8.0` |
|---|---|---|
| `CPU float64` | Reference. | Reference for all validation and scientific results. |
| `CUDA float64` | All 15 Probe 1B gates passed; accuracy identical per seed; max final-weight diff `2.99e-14`. | Safe for forward simulation and online plasticity. |
| `CPU float32` | Failed `bound_hit_diff` only (`179` hit-count discrepancies, rate `0.0559375` `> 0.02`); accuracy identical; Probe 1B spike-time max diff `0.00187 ms`. | Not approved for online plasticity / bound checks. |
| `CUDA float32` | Failed `bound_hit_diff` only (same `179`, rate `0.0559375`); accuracy identical; Probe 1B spike-time max diff `0.00337 ms`. | Not approved for online plasticity / bound checks. |

- **AdEx spike resets:** Probe 1A `float32` reset-window max `|ΔV|` reached `64.9618 mV` (`step`) and `21.3302 mV` (`step_fast`), with `4` / `2` spike-step mismatches and max spike-time shifts of `0.3640` / `0.3841 ms` (`CPU`) — above the `0.10 ms` spike-time tolerance used for `float32` in Probe 1B — even though total spike counts matched (`185/185`). Keep AdEx reset and substep integration in `float64` for sensitive runs.
- **Plasticity master weights and bound checks:** the only failed `float32` gate is the weight-bound hit discrepancy. Keep master weights, `A5` updates and `w_min`/`w_max` bound checks in `float64`.
- **Mixed precision (recommended, not yet implemented):** `float32` for forward state where event timing is verified, `float64` for AdEx reset/substep state and plasticity master weights / bound checks. The protocol's mixed-precision contingency required implementing and auditing such a mode against the same thresholds; **this audit has not been run in `v0.7.2`**, so until it passes, `v0.8.0` learning experiments use `float64` (WP3 ran in `cpu_float64_verified_reference`).
- **Throughput reconciliation:** Probe 1C under clean idle conditions measured `B=256 float32` at `448,867`–`451,688` nsteps/s across single-replay, 50-iteration batched, per-sync, 3 s unpolled and 3 s `nvidia-smi`-polled windows, and `B=1024 float32` at `1,811,979`–`1,843,683` nsteps/s. The `v0.7.1` long-window energy run recorded an idle baseline of `51.86 W` versus the `v0.7.2` start telemetry of `14.24 W`; the audit attributes the drop to `63,147` nsteps/s (`B=256 float32`) to concurrent GPU contention. Throughput comparisons must record idle power and confirm the GPU is otherwise idle.

---

## 8. Proposed `v0.8.0` Implementation Order (Design Proposal Only)

1. Precision: implement the mixed-precision mode and audit it against the WP1 thresholds; otherwise keep `float64`.
2. Core: configuration-driven columns with `K2` units, `A5` plasticity, `STP-AdEx` adaptation and `OP4a/OP4b` coordination, with no regression on Cap 3, Cap 4 and Cap 5.
3. Consolidation: fast/slow weights, importance protection, context-gated sub-populations, budgeted replay; target Cap 7 `partial_conflict` Task 2 acquisition first, then `full_reversal` retention.
4. Generalization: timing-tolerant encoding, redundancy, rate normalization, train-only augmentation; target the Cap 6 gap.
5. Scale-out: multi-layer / multi-column routing and modular readouts across task families, compared with conventional baselines under matched budgets.

This order is a proposal. No `v0.8.0` rule, gate or threshold is set here; acceptance criteria for `v0.8.0` are Damian's decision.

---

## 9. Open Problems Entering `v0.8.0`

1. `float32` fails the weight-bound discrepancy gate; mixed precision is required but not yet implemented or audited.
2. `float32` AdEx reset-window voltage excursions and spike-time shifts (`0.364`–`0.384 ms`) in Probe 1A.
3. Cap 6 generalization gap `0.0644` vs `0.0278` for the parameter-matched baseline.
4. Cap 7 `partial_conflict` Task 2 acquisition failure (`0.62`) and `full_reversal` catastrophic forgetting (`0.59`).
5. Homeostatic variant did not repair Cap 7.
6. `Conv_GRU_230p` stayed at chance (`0.5`) on Cap 5, Cap 6 and most Cap 7 seeds under the campaign training budget; baseline training adequacy for the GRU should be checked before strong comparative claims.
7. `v0.7.1` GPU energy figures from the contended long-window run should be re-measured under verified idle conditions before being cited.

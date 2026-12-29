# v0.8.0 Phase 3B — Partial-Conflict Routing & Readout Representation Report

**Date:** 2026-12-28  
**Precision mode:** Verified `cpu_float64` (Phase 1 `PrecisionPolicy` enforced; float32 online learning disabled)  
**Frozen protocol:** `docs/validation/V0_8_0_PHASE3B_ROUTING_PROTOCOL.md` (SHA-256 `8BC1B99C3C2C5E3BF82DF443F676B54653AA41493EC73E084983427574B8AE36`, unchanged)  
**Baseline commit preserved:** `2557d460e4db1e65cb96815c8edeeccc4e94fb02` (Phase 3 report, `v0.7.2` baselines, and ledger lines 1–49 untouched)  
**Phase 3B raw data:** `docs/validation/V0_8_0_PHASE3B_ROUTING_RESULTS.json`  
**Code & tests:** `src/unified_neuron_synapse/network/integrated_core.py`, `tests/test_phase3b_routing.py`, `scripts/run_v080_phase3b_routing_fix.py`

---

## 1. Executive Summary & Honest Gate Verdict

**Overall Cap 7 Gate Verdict: PARTIAL — `full_reversal` PASSES for the tested conditions; `partial_conflict` FAILS Cap 7.**

The frozen Cap 7 gate is unchanged: mean `Acc_T2 >= 0.70` **and** mean `joint_score = 0.5 * (Acc_T1_after + Acc_T2)` strictly above the parameter-matched linear baseline (`ParamMatched_Linear_8p`) on the same seeds. Low forgetting alone is never a pass.

The frozen development-seed selection rule (seeds `201`–`205`) selected **`R2_K4_OnePerDendrite_Raw`**: each of the 4 input channels is routed to its own dendrite (`K=4`, raw per-dendrite geometry), with the original scalar `spike_count` readout. It adds no trainable parameters (16 weights / 16 directed edges, 0 readout parameters).

- **`partial_conflict`, fresh confirmation seeds `301`–`310` — FAIL.** `R2` raised Task 2 acquisition from `R0` `0.6925` (5/10 seeds `>= 0.70`) to **`0.7975` (9/10)**, so the acquisition half of the gate is now met. Its joint score is **`0.8187`**, below the same-seed linear joint **`0.8500`** (and below the frozen `0.8900` reference). Zero forgetting (`F = 0.0000`) does not change this verdict.
- **`partial_conflict`, historical seeds `101`–`110` — FAIL.** `R0` reproduced Phase 3 `M3_ContextGated` exactly (`T2 = 0.6800`, 6/10, `J = 0.7575`). `R2` reached `T2 = 0.8075` (7/10) and `J = 0.8013`, below the frozen linear reference `0.8900`.
- **`full_reversal` — PASS for the tested conditions on both seed sets.** Confirmation: `R2` `T2 = 0.8200` (10/10), `J = 0.8300` vs linear `0.5038`. Historical: `R2` `T2 = 0.7900` (8/10), `J = 0.7925` vs `0.5000`. `R0` also still passes (`J = 0.8850` confirmation, `0.8375` historical).
- **Trade-off found:** `R2` improves `partial_conflict` Task 2 acquisition but lowers Task 1 accuracy before Task 2 starts (`T1_before`: confirmation `0.8825 -> 0.8400`, historical `0.8350 -> 0.7950`, relative to `R0`). Because forgetting stays `0`, `T1_after = T1_before`, and this lower Task 1 level caps the joint score. The routing fix therefore removes the Task 2 acquisition deficit without closing the joint-score gap to the linear baseline.

No candidate, hyperparameter, or selection rule was changed after the confirmation or historical seeds were inspected.

---

## 2. Signal-Path & Readout Branch-Identity Audit

The audit recorded in the frozen protocol traced the Phase 3 `partial_conflict` bottleneck to dendritic routing and readout collapse, not to consolidation:

1. **Channel-to-dendrite mapping (`_append_routed_edge`).** Default `modulo` routing sends channels `0, 2 -> dend_0` and channels `1, 3 -> dend_1`. On `t1` (`(0,1)` vs `(2,3)`) and `full_t2` (`(2,3)` vs `(0,1)`), each class's two active channels split across both dendrites. On `partial_t2` (`(0,2)` vs `(1,3)`), **both active channels of each class collide on one dendrite** while the other dendrite is idle.
2. **Compartmental dynamics.** Both dendrites are electrically symmetric (`c_dend = 35 pF`, `g_leak_dend = 2.0 nS`, `g_axial_dend_soma = 12.0 nS`). Two co-active inputs on one dendrite drive conductance shunting (`I_syn = g_ampa * (E_exc - V_d)`) toward saturation, while the idle dendrite acts as a passive leak sink on the soma.
3. **Seed-101 diagnostic.** A5 STDP still learned clean weight separation on `partial_t2` (`w ≈ 0.79–1.00` on active edges vs `0.05–0.10` on inactive edges), yet **55% of test trials (22/40) ended in spike-count ties**, accounting for **90% (9/10) of test errors**. Swapping the 2-dendrite pairing to `(0,1)->dend_0, (2,3)->dend_1` inverted the failure (`partial_t2` `0.750 -> 0.850`; `t1` `0.875 -> 0.650`; `full_t2` `0.975 -> 0.850`), confirming a routing-induced single-dendrite collision rather than a consolidation failure.
4. **Readout collapse.** `ModularReadoutHead` received only scalar AIS spike counts and soma peak voltages; per-dendrite voltages were never passed to it. On the same trained `modulo` network (seed 101), reading dendritic peak voltage (`max_k V_dend[k]`) lifted `partial_t2` from `0.750 -> 0.875` (`0.850` as a spike-count tie-breaker), while `v_soma` remained stronger on split-dendrite `t1` (`0.925` vs `0.700`). Branch-aware readout and balanced routing therefore address complementary aspects of the bottleneck.

---

## 3. Candidate Configurations & Explicit Budget Accounting

All candidates preserve `M3_ContextGated` (2 context-gated columns, unmodified A5 STDP, unmodified STP-AdEx, unmodified consolidation equations) and differ only in dendritic routing, compartment geometry, and/or readout branch awareness. All are task-agnostic. Defaults (`dendrite_routing="modulo"`, `readout_mode="spike_count"`, `num_dendrites=2`) are unchanged, so earlier configurations are backwards compatible.

| ID | Description | Dendrites `K` | Dendrite Routing | Readout Mode | Trainable Params | Directed Edges | Total Compartments | Readout Params | Extra State |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `R0_Baseline_Modulo` | Control (exact Phase 3 `M3_ContextGated`) | 2 (35 pF, 2 nS, 12 nS) | `modulo` (`0,2->d0; 1,3->d1`) | `spike_count` (`v_soma` tie-break) | 16 | 16 | 20 | 0 | 2 |
| `R1_BranchAware_Readout` | Readout-only fix | 2 (35 pF, 2 nS, 12 nS) | `modulo` | `branch_aware_spike_count` (`0.5*v_soma + 0.5*max_k v_dend` tie-break) | 16 | 16 | 20 | 0 | 2 |
| `R2_K4_OnePerDendrite_Raw` | Routing-only fix: 1 input per dendrite (raw `K=4`) | 4 (35 pF, 2 nS, 12 nS) | `one_per_dendrite` (`ch i -> dend_i`) | `spike_count` | 16 | 16 | 28 | 0 | 2 |
| `R3_K4_OnePerDendrite_AreaConserved` | 1 input per dendrite, total dendritic area matched to `K=2` | 4 (17.5 pF, 1 nS, 6 nS) | `one_per_dendrite` | `spike_count` | 16 | 16 | 28 | 0 | 2 |
| `R4_K4_AreaConserved_BranchReadout` | `R3` routing + `R1` readout | 4 (17.5 pF, 1 nS, 6 nS) | `one_per_dendrite` | `branch_aware_spike_count` | 16 | 16 | 28 | 0 | 2 |
| `R5_K2_DualDendrite_Fanout` | Each input projects to both dendrites at `g_bar/2` | 2 (35 pF, 2 nS, 12 nS) | `all_dendrites` | `spike_count` | 32 | 32 | 20 | 0 | 2 |
| `ParamMatched_Linear_8p` | Linear benchmark | — | — | — | 8 | 8 | 0 | 0 | 0 |

Readout changes: `branch_aware_spike_count` keeps the spike-count decision and, only on a spike-count tie, breaks it with `(1 - branch_weight) * v_soma + branch_weight * max_k v_dend` (`branch_weight = 0.5`). It adds no trainable readout parameters. The `K=4` candidates add dendritic compartments (state, not trainable parameters); `R5` doubles the plastic synapses (32 weights / 32 directed edges).

---

## 4. Stage 1 — Development Selection (seeds `201`–`205`)

Frozen selection rule: (1) keep candidates with `partial_conflict` `T2 >= 0.70`, `full_reversal` `T2 >= 0.70`, and forgetting `<= 0.05` on both regimes; (2) maximize `min(joint_partial, joint_full)`; (3) within `0.005`, prefer fewer parameters/directed edges, then fewer compartments.

| Candidate | Qualifies | partial T2 | partial Joint | full T2 | full Joint | min Joint | Params | Edges | Compartments |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_Baseline_Modulo` | Yes | 0.7500 (3/5) | 0.8275 | 0.8650 (5/5) | 0.8850 | 0.8275 | 16 | 16 | 20 |
| `R1_BranchAware_Readout` | Yes | 0.8200 (4/5) | 0.8525 | 0.9000 (5/5) | 0.8925 | 0.8525 | 16 | 16 | 20 |
| **`R2_K4_OnePerDendrite_Raw`** (selected) | Yes | 0.8900 (5/5) | 0.8825 | 0.8650 (5/5) | 0.8700 | 0.8700 | 16 | 16 | 28 |
| `R3_K4_OnePerDendrite_AreaConserved` | Yes | 0.8700 (5/5) | 0.8750 | 0.8200 (5/5) | 0.8500 | 0.8500 | 16 | 16 | 28 |
| `R4_K4_AreaConserved_BranchReadout` | Yes | 0.8050 (5/5) | 0.8050 | 0.8100 (5/5) | 0.8075 | 0.8050 | 16 | 16 | 28 |
| `R5_K2_DualDendrite_Fanout` | Yes | 0.8450 (5/5) | 0.8300 | 0.7750 (4/5) | 0.7950 | 0.7950 | 32 | 32 | 20 |

All six candidates qualified. `R2_K4_OnePerDendrite_Raw` had the highest `min_joint` (`0.8700`); the runner-up `R1_BranchAware_Readout` (`0.8525`) was more than `0.005` behind, so the tie-breaker was not invoked. Development seeds are selection data only and are not a gate evaluation.

---

## 5. Stage 2 — Fresh Confirmation (seeds `301`–`310`)

### 5.1 `partial_conflict`

Task 1: `(0,1)->0, (2,3)->1`. Task 2: `(0,2)->0, (1,3)->1`. Gate: `Acc_T2 >= 0.70` AND `joint >` same-seed `ParamMatched_Linear_8p` joint (`0.8500`).

| Condition | T1 Before | T2 Acq | Seeds `T2 >= 0.70` | T1 After | Joint Score | Forgetting | T2 >= 0.70 | Beats Linear | Regime Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `ParamMatched_Linear_8p` | 0.9575 | 0.9200 | 10/10 | 0.7800 | 0.8500 | 0.1775 | Yes | No | FAIL |
| `R0_Baseline_Modulo` | 0.8825 | 0.6925 | 5/10 | 0.8825 | 0.7875 | 0.0000 | No | No | FAIL |
| **`R2_K4_OnePerDendrite_Raw`** | 0.8400 | **0.7975** | 9/10 | 0.8400 | **0.8187** | 0.0000 | Yes | No | FAIL |

Per-seed results:

| Seed | ParamMatched_Linear_8p T1b | T2 | T1a | J | F | R0_Baseline_Modulo T1b | T2 | T1a | J | F | R2_K4_OnePerDendrite_Raw T1b | T2 | T1a | J | F |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 301 | 0.9750 | 0.9500 | 0.9250 | 0.9375 | 0.0500 | 0.9500 | 0.8000 | 0.9500 | 0.8750 | 0.0000 | 0.9500 | 0.8000 | 0.9500 | 0.8750 | 0.0000 |
| 302 | 1.0000 | 0.9750 | 0.7500 | 0.8625 | 0.2500 | 0.7500 | 0.5750 | 0.7500 | 0.6625 | 0.0000 | 0.8500 | 0.7000 | 0.8500 | 0.7750 | 0.0000 |
| 303 | 0.9750 | 0.9250 | 0.9000 | 0.9125 | 0.0750 | 0.9500 | 0.8250 | 0.9500 | 0.8875 | 0.0000 | 0.9000 | 0.9500 | 0.9000 | 0.9250 | 0.0000 |
| 304 | 0.9000 | 0.8000 | 0.5500 | 0.6750 | 0.3500 | 0.8500 | 0.5250 | 0.8500 | 0.6875 | 0.0000 | 0.8000 | 0.7000 | 0.8000 | 0.7500 | 0.0000 |
| 305 | 1.0000 | 0.9750 | 0.8000 | 0.8875 | 0.2000 | 0.9750 | 0.6250 | 0.9750 | 0.8000 | 0.0000 | 0.9250 | 0.8000 | 0.9250 | 0.8625 | 0.0000 |
| 306 | 0.9250 | 0.9500 | 0.8250 | 0.8875 | 0.1000 | 0.8500 | 0.7750 | 0.8500 | 0.8125 | 0.0000 | 0.7250 | 0.8750 | 0.7250 | 0.8000 | 0.0000 |
| 307 | 0.9750 | 0.8750 | 0.7250 | 0.8000 | 0.2500 | 0.7500 | 0.6750 | 0.7500 | 0.7125 | 0.0000 | 0.7250 | 0.9500 | 0.7250 | 0.8375 | 0.0000 |
| 308 | 0.8750 | 0.9500 | 0.8000 | 0.8750 | 0.0750 | 0.9500 | 0.6250 | 0.9500 | 0.7875 | 0.0000 | 0.6750 | 0.7250 | 0.6750 | 0.7000 | 0.0000 |
| 309 | 1.0000 | 0.8500 | 0.7500 | 0.8000 | 0.2500 | 0.9000 | 0.7000 | 0.9000 | 0.8000 | 0.0000 | 0.9000 | 0.6250 | 0.9000 | 0.7625 | 0.0000 |
| 310 | 0.9500 | 0.9500 | 0.7750 | 0.8625 | 0.1750 | 0.9000 | 0.8000 | 0.9000 | 0.8500 | 0.0000 | 0.9500 | 0.8500 | 0.9500 | 0.9000 | 0.0000 |
| **Mean** | **0.9575** | **0.9200** (10/10) | **0.7800** | **0.8500** | **0.1775** | **0.8825** | **0.6925** (5/10) | **0.8825** | **0.7875** | **0.0000** | **0.8400** | **0.7975** (9/10) | **0.8400** | **0.8187** | **0.0000** |

### 5.2 `full_reversal`

Task 1: `(0,1)->0, (2,3)->1`. Task 2: `(2,3)->0, (0,1)->1`. Gate: `Acc_T2 >= 0.70` AND `joint >` same-seed `ParamMatched_Linear_8p` joint (`0.5038`).

| Condition | T1 Before | T2 Acq | Seeds `T2 >= 0.70` | T1 After | Joint Score | Forgetting | T2 >= 0.70 | Beats Linear | Regime Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `ParamMatched_Linear_8p` | 0.9575 | 0.9325 | 10/10 | 0.0750 | 0.5038 | 0.8825 | Yes | No | FAIL |
| `R0_Baseline_Modulo` | 0.8825 | 0.8875 | 10/10 | 0.8825 | 0.8850 | 0.0000 | Yes | Yes | PASS |
| **`R2_K4_OnePerDendrite_Raw`** | 0.8400 | **0.8200** | 10/10 | 0.8400 | **0.8300** | 0.0000 | Yes | Yes | PASS |

Per-seed results:

| Seed | ParamMatched_Linear_8p T1b | T2 | T1a | J | F | R0_Baseline_Modulo T1b | T2 | T1a | J | F | R2_K4_OnePerDendrite_Raw T1b | T2 | T1a | J | F |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 301 | 0.9750 | 0.7750 | 0.1750 | 0.4750 | 0.8000 | 0.9500 | 0.9000 | 0.9500 | 0.9250 | 0.0000 | 0.9500 | 0.9250 | 0.9500 | 0.9375 | 0.0000 |
| 302 | 1.0000 | 0.9750 | 0.0500 | 0.5125 | 0.9500 | 0.7500 | 0.7250 | 0.7500 | 0.7375 | 0.0000 | 0.8500 | 0.7500 | 0.8500 | 0.8000 | 0.0000 |
| 303 | 0.9750 | 0.8750 | 0.3000 | 0.5875 | 0.6750 | 0.9500 | 0.9000 | 0.9500 | 0.9250 | 0.0000 | 0.9000 | 0.8250 | 0.9000 | 0.8625 | 0.0000 |
| 304 | 0.9000 | 0.9500 | 0.0500 | 0.5000 | 0.8500 | 0.8500 | 0.9500 | 0.8500 | 0.9000 | 0.0000 | 0.8000 | 0.7750 | 0.8000 | 0.7875 | 0.0000 |
| 305 | 1.0000 | 0.9250 | 0.0250 | 0.4750 | 0.9750 | 0.9750 | 0.9250 | 0.9750 | 0.9500 | 0.0000 | 0.9250 | 0.7750 | 0.9250 | 0.8500 | 0.0000 |
| 306 | 0.9250 | 0.9750 | 0.0000 | 0.4875 | 0.9250 | 0.8500 | 0.9750 | 0.8500 | 0.9125 | 0.0000 | 0.7250 | 0.9000 | 0.7250 | 0.8125 | 0.0000 |
| 307 | 0.9750 | 1.0000 | 0.0500 | 0.5250 | 0.9250 | 0.7500 | 0.8250 | 0.7500 | 0.7875 | 0.0000 | 0.7250 | 0.7750 | 0.7250 | 0.7500 | 0.0000 |
| 308 | 0.8750 | 0.9000 | 0.0750 | 0.4875 | 0.8000 | 0.9500 | 0.9250 | 0.9500 | 0.9375 | 0.0000 | 0.6750 | 0.8750 | 0.6750 | 0.7750 | 0.0000 |
| 309 | 1.0000 | 0.9750 | 0.0250 | 0.5000 | 0.9750 | 0.9000 | 0.8250 | 0.9000 | 0.8625 | 0.0000 | 0.9000 | 0.7750 | 0.9000 | 0.8375 | 0.0000 |
| 310 | 0.9500 | 0.9750 | 0.0000 | 0.4875 | 0.9500 | 0.9000 | 0.9250 | 0.9000 | 0.9125 | 0.0000 | 0.9500 | 0.8250 | 0.9500 | 0.8875 | 0.0000 |
| **Mean** | **0.9575** | **0.9325** (10/10) | **0.0750** | **0.5038** | **0.8825** | **0.8825** | **0.8875** (10/10) | **0.8825** | **0.8850** | **0.0000** | **0.8400** | **0.8200** (10/10) | **0.8400** | **0.8300** | **0.0000** |

---

## 6. Historical Seeds `101`–`110` (comparison only; never used for selection)

### 6.1 `partial_conflict`

Gate: `Acc_T2 >= 0.70` AND `joint > 0.8900` (frozen `ParamMatched_Linear_8p` reference: T1 before `0.9225`, T2 `0.9425`, T1 after `0.8375`, joint `0.8900`, forgetting `0.0850`).

| Condition | T1 Before | T2 Acq | Seeds `T2 >= 0.70` | T1 After | Joint Score | Forgetting | T2 >= 0.70 | Beats Linear | Regime Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `R0_Baseline_Modulo` | 0.8350 | 0.6800 | 6/10 | 0.8350 | 0.7575 | 0.0000 | No | No | FAIL |
| **`R2_K4_OnePerDendrite_Raw`** | 0.7950 | **0.8075** | 7/10 | 0.7950 | **0.8013** | 0.0000 | Yes | No | FAIL |

Per-seed results:

| Seed | R0_Baseline_Modulo T1b | T2 | T1a | J | F | R2_K4_OnePerDendrite_Raw T1b | T2 | T1a | J | F |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 0.8750 | 0.7000 | 0.8750 | 0.7875 | 0.0000 | 0.8000 | 0.8750 | 0.8000 | 0.8375 | 0.0000 |
| 102 | 0.7250 | 0.5250 | 0.7250 | 0.6250 | 0.0000 | 0.7250 | 0.6250 | 0.7250 | 0.6750 | 0.0000 |
| 103 | 0.8500 | 0.6000 | 0.8500 | 0.7250 | 0.0000 | 0.7500 | 0.8000 | 0.7500 | 0.7750 | 0.0000 |
| 104 | 0.9750 | 0.7500 | 0.9750 | 0.8625 | 0.0000 | 0.9250 | 0.9500 | 0.9250 | 0.9375 | 0.0000 |
| 105 | 0.7500 | 0.8000 | 0.7500 | 0.7750 | 0.0000 | 0.7000 | 0.8750 | 0.7000 | 0.7875 | 0.0000 |
| 106 | 0.7250 | 0.7250 | 0.7250 | 0.7250 | 0.0000 | 0.7000 | 0.8750 | 0.7000 | 0.7875 | 0.0000 |
| 107 | 0.7000 | 0.6000 | 0.7000 | 0.6500 | 0.0000 | 0.6750 | 0.7500 | 0.6750 | 0.7125 | 0.0000 |
| 108 | 1.0000 | 0.7500 | 1.0000 | 0.8750 | 0.0000 | 0.9250 | 0.6500 | 0.9250 | 0.7875 | 0.0000 |
| 109 | 0.8500 | 0.6250 | 0.8500 | 0.7375 | 0.0000 | 0.9250 | 0.6750 | 0.9250 | 0.8000 | 0.0000 |
| 110 | 0.9000 | 0.7250 | 0.9000 | 0.8125 | 0.0000 | 0.8250 | 1.0000 | 0.8250 | 0.9125 | 0.0000 |
| **Mean** | **0.8350** | **0.6800** (6/10) | **0.8350** | **0.7575** | **0.0000** | **0.7950** | **0.8075** (7/10) | **0.7950** | **0.8013** | **0.0000** |

### 6.2 `full_reversal`

Gate: `Acc_T2 >= 0.70` AND `joint > 0.5000` (frozen `ParamMatched_Linear_8p` reference: T2 `0.9450`, T1 after `0.0550`, joint `0.5000`, forgetting `0.8675`).

| Condition | T1 Before | T2 Acq | Seeds `T2 >= 0.70` | T1 After | Joint Score | Forgetting | T2 >= 0.70 | Beats Linear | Regime Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `R0_Baseline_Modulo` | 0.8350 | 0.8400 | 9/10 | 0.8350 | 0.8375 | 0.0000 | Yes | Yes | PASS |
| **`R2_K4_OnePerDendrite_Raw`** | 0.7950 | **0.7900** | 8/10 | 0.7950 | **0.7925** | 0.0000 | Yes | Yes | PASS |

Per-seed results:

| Seed | R0_Baseline_Modulo T1b | T2 | T1a | J | F | R2_K4_OnePerDendrite_Raw T1b | T2 | T1a | J | F |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 0.8750 | 0.9000 | 0.8750 | 0.8875 | 0.0000 | 0.8000 | 0.9750 | 0.8000 | 0.8875 | 0.0000 |
| 102 | 0.7250 | 0.8750 | 0.7250 | 0.8000 | 0.0000 | 0.7250 | 0.7500 | 0.7250 | 0.7375 | 0.0000 |
| 103 | 0.8500 | 0.8250 | 0.8500 | 0.8375 | 0.0000 | 0.7500 | 0.8250 | 0.7500 | 0.7875 | 0.0000 |
| 104 | 0.9750 | 0.8250 | 0.9750 | 0.9000 | 0.0000 | 0.9250 | 0.7750 | 0.9250 | 0.8500 | 0.0000 |
| 105 | 0.7500 | 0.8000 | 0.7500 | 0.7750 | 0.0000 | 0.7000 | 0.6250 | 0.7000 | 0.6625 | 0.0000 |
| 106 | 0.7250 | 0.8250 | 0.7250 | 0.7750 | 0.0000 | 0.7000 | 0.7250 | 0.7000 | 0.7125 | 0.0000 |
| 107 | 0.7000 | 0.8000 | 0.7000 | 0.7500 | 0.0000 | 0.6750 | 0.9250 | 0.6750 | 0.8000 | 0.0000 |
| 108 | 1.0000 | 0.8750 | 1.0000 | 0.9375 | 0.0000 | 0.9250 | 0.8000 | 0.9250 | 0.8625 | 0.0000 |
| 109 | 0.8500 | 0.6750 | 0.8500 | 0.7625 | 0.0000 | 0.9250 | 0.6750 | 0.9250 | 0.8000 | 0.0000 |
| 110 | 0.9000 | 1.0000 | 0.9000 | 0.9500 | 0.0000 | 0.8250 | 0.8250 | 0.8250 | 0.8250 | 0.0000 |
| **Mean** | **0.8350** | **0.8400** (9/10) | **0.8350** | **0.8375** | **0.0000** | **0.7950** | **0.7900** (8/10) | **0.7950** | **0.7925** | **0.0000** |

`R0_Baseline_Modulo` on historical seeds reproduces the Phase 3 `M3_ContextGated` record exactly (`partial_conflict` `T2 = 0.6800`, `J = 0.7575`; `full_reversal` `T2 = 0.8400`, `J = 0.8375`).

---

## 7. Diagnosis

1. **The audit's routing cause is confirmed on held-out seeds.** Giving each input channel its own dendrite removes the `partial_t2` single-dendrite collision. `partial_conflict` Task 2 acquisition rose above `0.70` on both seed sets (confirmation `0.6925 -> 0.7975`, 5/10 -> 9/10; historical `0.6800 -> 0.8075`, 6/10 -> 7/10).
2. **Task 1 acquisition drops under `K=4` raw geometry.** With four raw dendrites, each dendrite keeps the `K=2` capacitance, leak, and axial coupling, so total dendritic load on the soma doubles and each dendrite receives only one input channel. Task 1 accuracy before Task 2 fell (confirmation `0.8825 -> 0.8400`; historical `0.8350 -> 0.7950`). The same drop appears on `full_reversal`, where `R2` joint fell from `0.8850` to `0.8300` (confirmation) and `0.8375` to `0.7925` (historical), though it remained well above the linear baseline.
3. **Retention is not the limiting factor.** Forgetting is `0.0000` for `R0` and `R2` on every regime and seed set, because context gating routes Task 2 to a separate column. The remaining `partial_conflict` gap is initial task accuracy (representation and readout), not interference.
4. **Development-seed performance did not fully transfer.** On dev seeds, `R2` reached `partial_conflict` joint `0.8825`, close to the `0.8900` reference; on confirmation seeds it reached `0.8187`, and on historical seeds `0.8013`. This is reported as observed and was not used to revise the selection.
5. **Unsuccessful candidates are preserved.** `R1`, `R3`, `R4`, and `R5` dev results remain in the raw JSON and in Section 4. Notably, the readout-only `R1` improved dev `partial_conflict` T2 (`0.7500 -> 0.8200`) without changing routing, consistent with the audit's finding that readout collapse contributes independently.

---

## 8. Cap 3–5 Non-Regression Check

The check re-runs the frozen Phase 2 Cap 3, Cap 4, and Cap 5 regression workers on the default `IntegratedNetworkConfig` (routing `modulo`, readout `spike_count`, `K=2`) for seeds `101`–`110` and compares the means with the published `v0.7.2` float64 baselines. It also records an informational single-seed probe (seed `101`) with the `R2` routing applied to the Cap 3 / Cap 5 configs.

| Check | Observed (defaults) | `v0.7.2` baseline | Exact match |
|---|---:|---:|:---:|
| `cap3_fresh_id` | 0.916250 | 0.916250 | Yes |
| `cap3_fresh_ood` | 0.892500 | 0.892500 | Yes |
| `cap4_steady_state` | 0.998333 | 0.998333 | Yes |
| `cap4_recovery_time_ms` | 24.000000 | 24.000000 | Yes |
| `cap5_25ms` | 0.961667 | 0.961667 | Yes |
| `cap5_50ms` | 0.951667 | 0.951667 | Yes |
| `cap5_100ms` | 0.946667 | 0.946667 | Yes |

**Defaults reproduce `v0.7.2`: Yes.**

Informational winner probe (`R2_K4_OnePerDendrite_Raw` routing applied to Cap 3 / Cap 5, seed `101`): Cap 3 fresh ID `1.0000`, fresh OOD `1.0000`; Cap 5 accuracy 25 ms `0.9500`, 50 ms `0.9667`, 100 ms `0.9167`. Note: informational single-seed probe; Cap 3/5 inputs have 2 channels, so one_per_dendrite with K=4 leaves dend_2/dend_3 uninnervated. This probe is informational only and is not a gate.

---

## 9. Limitations

- `partial_conflict` remains below the Cap 7 joint gate on both confirmation and historical seeds. The routing fix addresses Task 2 acquisition only.
- The `K=4` raw geometry changes the passive dendritic load; the observed Task 1 drop is reported as measured, and its mechanism (doubled dendritic load, single input per dendrite) is a hypothesis consistent with the audit, not separately isolated here.
- The branch-aware readout (`R1`) and area-conserved variants (`R3`, `R4`) were evaluated only on development seeds, per the frozen protocol; they were not confirmed on seeds `301`–`310`.
- `full_reversal` success depends on the discrete `context_id` signal, as documented in Phase 3.
- Results are specific to the 4-channel Cap 7 stability task in verified `cpu_float64`.

## 10. Next Steps

- Proceed to Phase 4 as planned. Candidate directions suggested by these results, subject to decision before adoption, and without changing any frozen rule: recover Task 1 accuracy under balanced routing (for example, combining one-input-per-dendrite routing with area-conserved geometry or the branch-aware readout, which were not confirmed), and test whether the readout can use per-dendrite information beyond tie-breaking.
- Keep `R0`/`M3_ContextGated` as the reference for `full_reversal`, which it passes with a higher joint score than `R2`.

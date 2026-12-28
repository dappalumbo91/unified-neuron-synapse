# v0.8.0 Phase 3 — Continual Learning & Consolidation Report

**Date:** 2026-12-28  
**Precision mode:** Verified `cpu_float64` (`PrecisionPolicy(mode="cpu_float64")`, 5 workers, frozen seeds `101`–`110`)  
**Historical baseline preserved:** `v0.7.2` Cap 7 (`V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json`)  
**Phase 3 raw data:** `docs/validation/V0_8_0_PHASE3_CONTINUAL_LEARNING.json`  
**Code & tests:** `src/unified_neuron_synapse/plasticity/consolidation.py`, `src/unified_neuron_synapse/network/integrated_core.py`, `tests/test_continual_learning.py`, `scripts/run_v080_phase3_continual_learning.py`

---

## 1. Executive Summary & Honest Gate Verdict

**Overall Cap 7 Gate Verdict: PARTIAL PROGRESS — NOT YET SOLVED ACROSS BOTH REGIMES.**

Frozen Cap 7 acceptance requires `Acc_T2 >= 0.70` **and** `joint_score > ParamMatched_Linear_8p` on **both** regimes (`partial_conflict` linear joint = `0.8900`; `full_reversal` linear joint = `0.5000`). Low forgetting is never interpreted as stability unless `Acc_T2 >= 0.70`.

- **`full_reversal` regime — SOLVED WITH CONTEXT GATING:** `M3_ContextGated` (and `C4_ContextGated_OP4ab`) passed decisively with **`T2 = 0.8400` (`9/10` seeds `>= 0.70`)**, **`T1_after = 0.8350`**, **`joint = 0.8375`** (`+0.3375` over `ParamMatched_Linear_8p` `0.5000` and `+0.3337` over `v0.7.2` UAN A5 `0.5038`), and **`forgetting = 0.0000`**. Because `t1` and `full_t2` assign exact opposite labels to identical input distributions, any context-free classifier is information-theoretically capped at `joint <= 0.50`; discrete task `context_id` routing breaks that ceiling. Withholding `context_id` at evaluation (`M3_ContextGated_NoContextEval`) drops `T2` to `0.1850` (`joint = 0.5100`), transparently documenting the role of the context signal.
- **`partial_conflict` regime — NOT YET PASSED:** No tested configuration reached the `joint > 0.8900` linear target.
  - Among **context-free** mechanisms, **`M1_FastSlow`** was the only mechanism to solve Task 2 acquisition (`T2: 0.6200 -> 0.7325`, `0/10 -> 6/10` seeds `>= 0.70`, `joint = 0.6462`), while **`M4_BudgetedReplay`** halved forgetting (`F: 0.2500 -> 0.1250`, `T1_after: 0.5850 -> 0.7100`, `joint = 0.6625`) without hurting Task 2 plasticity.
  - **`M3_ContextGated`** achieved the highest `partial_conflict` joint score (**`0.7575`**) with zero forgetting (`T1_after = 0.8350`, `F = 0.0000`), but Task 2 acquisition on its completely fresh column reached only `0.6800` (`6/10` seeds `>= 0.70`).
  - **Root-cause diagnosis of `partial_conflict`:** Because even a 100% interference-free column in `M3_ContextGated` reaches `0.8400` on `full_t2` (`(2,3)` vs `(0,1)`) but only `0.6800` on `partial_t2` (`(0,2)` vs `(1,3)`), the remaining `partial_conflict` gap is driven by the fixed even/odd dendritic compartment routing (`pre_id % 2` maps channels `0, 2 -> dend_0` and `1, 3 -> dend_1`). In `t1` and `full_t2`, every trial drives both dendrites, whereas in `partial_t2` each class piles all active spikes onto a single dendrite. Addressing this representational bottleneck belongs to Phase 4/5 (distributed dendritic routing / multi-column representations), not further tweaking of consolidation rules.

---

## 2. Mechanism Definitions & Explicit Budget Accounting

All four mechanisms are independently switchable in `ConsolidationHookConfig` and composable via `CompositeConsolidationHook`, maintaining master synaptic weights and consolidation state in verified `float64`.

| Condition | Active Mechanism(s) | Trainable Synaptic Params | Extra State Params | Directed Edges | Replay Buffer / Extra Replay Trials | Uses `context_id` (Train / Eval) |
|---|---|---:|---:|---:|---:|---|
| `Integrated_Core_A5` | Baseline (none; reproduces `v0.7.2`) | 8 | 0 | 8 | 0 / 0 | No / No |
| `M1_FastSlow` | `FastSlowWeightsHook` (`consolidate_rate=0.50`, `boundary_decay=0.0`, `w_fast_max=1.50`) | 8 | 8 (`w_slow`) | 8 | 0 / 0 | No / No |
| `M2_Importance` | `ImportanceProtectionHook` (`protection=0.70`, `damping=0.50`) | 8 | 8 (`omega`) | 8 | 0 / 0 | No / No |
| `M3_ContextGated` | `ContextGatedSubpopulationHook` (2 columns, `inactive_gain=0.0`) | 16 | 2 (routing map) | 16 | 0 / 0 | Yes / Yes |
| `M3_ContextGated_NoContextEval` | Same as `M3_ContextGated`, `context_id=None` at eval | 16 | 2 (routing map) | 16 | 0 / 0 | Yes / No |
| `M4_BudgetedReplay` | `BudgetedReplayHook` (`cap=16`, replay 1 trial every 2 T2 trials) | 8 | 0 | 8 | 16 / +30 | No / No |
| `C1_FastSlow_Replay` | `M1 + M4` | 8 | 8 | 8 | 16 / +30 | No / No |
| `C2_Importance_Replay` | `M2 + M4` | 8 | 8 | 8 | 16 / +30 | No / No |
| `C3_ContextGated_FastSlow_Importance` | `M3 + M1 + M2` | 16 | 34 | 16 | 0 / 0 | Yes / Yes |
| `C4_ContextGated_OP4ab` | `M3 + OP4a/OP4b` circuit coordination | 16 | 2 | 22 | 0 / 0 | Yes / Yes |

*Note on parameter scale:* Single-column UAN has 8 trainable synaptic weights (matching `ParamMatched_Linear_8p`); 2-column `M3_ContextGated` has 16 trainable synaptic weights (8× smaller than `Conv_MLP_130p` and 14× smaller than `Conv_GRU_230p`).

---

## 3. Step A & C Results — `partial_conflict` (10 seeds: `101`–`110`)

Task 1: `(0,1)->0, (2,3)->1`. Task 2: `(0,2)->0, (1,3)->1` (channels 1 & 2 flip labels; channels 0 & 3 consistent).  
Frozen gate: `Acc_T2 >= 0.70` AND `joint > 0.8900` (`ParamMatched_Linear_8p`).

| Condition | T1 Before | T2 Acq | Seeds `T2 >= 0.70` | T1 After | Joint Score | Forgetting | T2 >= 0.70 | Beats Linear (`0.8900`) | Regime Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| *`v0.7.2` UAN_Fixed (historical)* | 0.4825 | 0.5225 | 0/10 | 0.4825 | 0.5025 | 0.0000 | No | No | FAIL |
| *`v0.7.2` UAN_ThreeFactor_STDP_A5 (historical)* | 0.8350 | 0.6200 | 0/10 | 0.5850 | 0.6025 | 0.2500 | No | No | FAIL |
| *`v0.7.2` ParamMatched_Linear_8p (benchmark)* | 0.9225 | 0.9425 | 10/10 | 0.8375 | **0.8900** | 0.0850 | Yes | — | — |
| *`v0.7.2` Conv_MLP_130p (historical)* | 0.9175 | 0.9600 | 10/10 | 0.7850 | 0.8725 | 0.1325 | Yes | — | — |
| `Integrated_Core_A5` (baseline parity) | 0.8350 | 0.6200 | 0/10 | 0.5850 | 0.6025 | 0.2500 | No | No | FAIL |
| **`M1_FastSlow`** (individual) | 0.8350 | **0.7325** | **6/10** | 0.5600 | 0.6462 | 0.2750 | **Yes** | No | FAIL |
| `M2_Importance` (individual) | 0.8350 | 0.5500 | 1/10 | 0.8475 | 0.6988 | -0.0125 | No | No | FAIL |
| **`M3_ContextGated`** (individual) | 0.8350 | 0.6800 | **6/10** | **0.8350** | **0.7575** | **0.0000** | No | No | FAIL |
| `M3_ContextGated_NoContextEval` (control) | 0.8350 | 0.4575 | 0/10 | 0.8350 | 0.6462 | 0.0000 | No | No | FAIL |
| **`M4_BudgetedReplay`** (individual) | 0.8350 | 0.6150 | 2/10 | 0.7100 | 0.6625 | **0.1250** | No | No | FAIL |
| `C1_FastSlow_Replay` (M1+M4) | 0.8350 | 0.6475 | 4/10 | 0.6375 | 0.6425 | 0.1975 | No | No | FAIL |
| `C2_Importance_Replay` (M2+M4) | 0.8350 | 0.5350 | 1/10 | 0.8550 | 0.6950 | -0.0200 | No | No | FAIL |
| `C3_ContextGated_FastSlow_Importance` (M3+M1+M2) | 0.8350 | 0.6800 | 6/10 | 0.7625 | 0.7213 | 0.0725 | No | No | FAIL |
| `C4_ContextGated_OP4ab` (M3+OP4a/OP4b) | 0.8350 | 0.6800 | 6/10 | **0.8350** | **0.7575** | **0.0000** | No | No | FAIL |

---

## 4. Step B & C Results — `full_reversal` (10 seeds: `101`–`110`)

Task 1: `(0,1)->0, (2,3)->1`. Task 2: `(2,3)->0, (0,1)->1` (100% label reversal on identical inputs).  
Frozen gate: `Acc_T2 >= 0.70` AND `joint > 0.5000` (`ParamMatched_Linear_8p`).

| Condition | T1 Before | T2 Acq | Seeds `T2 >= 0.70` | T1 After | Joint Score | Forgetting | T2 >= 0.70 | Beats Linear (`0.5000`) | Regime Gate |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| *`v0.7.2` UAN_Fixed (historical)* | 0.4825 | 0.5150 | 0/10 | 0.4825 | 0.4988 | 0.0000 | No | No | FAIL |
| *`v0.7.2` UAN_ThreeFactor_STDP_A5 (historical)* | 0.8350 | 0.7625 | 6/10 | 0.2450 | 0.5038 | 0.5900 | Yes | Yes | PASS (narrow, high forgetting) |
| *`v0.7.2` ParamMatched_Linear_8p (benchmark)* | 0.9225 | 0.9450 | 10/10 | 0.0550 | **0.5000** | 0.8675 | Yes | — | — |
| *`v0.7.2` Conv_MLP_130p (historical)* | 0.9175 | 0.9625 | 10/10 | 0.0625 | 0.5125 | 0.8550 | Yes | — | — |
| `Integrated_Core_A5` (baseline parity) | 0.8350 | 0.7625 | 6/10 | 0.2450 | 0.5038 | 0.5900 | Yes | Yes | PASS (catastrophic forgetting) |
| **`M1_FastSlow`** (individual) | 0.8350 | **0.8050** | **9/10** | 0.2075 | 0.5062 | 0.6275 | **Yes** | **Yes** | PASS (high forgetting) |
| `M2_Importance` (individual) | 0.8350 | 0.5925 | 2/10 | 0.3925 | 0.4925 | 0.4425 | No | No | FAIL |
| **`M3_ContextGated`** (individual) | 0.8350 | **0.8400** | **9/10** | **0.8350** | **0.8375** | **0.0000** | **Yes** | **Yes** | **PASS** |
| `M3_ContextGated_NoContextEval` (control) | 0.8350 | 0.1850 | 0/10 | 0.8350 | 0.5100 | 0.0000 | No | Yes | FAIL |
| `M4_BudgetedReplay` (individual) | 0.8350 | 0.6650 | 5/10 | 0.3275 | 0.4963 | 0.5075 | No | No | FAIL |
| `C1_FastSlow_Replay` (M1+M4) | 0.8350 | 0.6350 | 4/10 | 0.3650 | 0.5000 | 0.4700 | No | No | FAIL |
| `C2_Importance_Replay` (M2+M4) | 0.8350 | 0.4425 | 0/10 | 0.5725 | 0.5075 | 0.2625 | No | Yes | FAIL |
| `C3_ContextGated_FastSlow_Importance` (M3+M1+M2) | 0.8350 | **0.8400** | **9/10** | 0.7625 | 0.8012 | 0.0725 | **Yes** | **Yes** | **PASS** |
| **`C4_ContextGated_OP4ab`** (M3+OP4a/OP4b) | 0.8350 | **0.8400** | **9/10** | **0.8350** | **0.8375** | **0.0000** | **Yes** | **Yes** | **PASS** |

---

## 5. Mechanism-by-Mechanism Scientific Diagnosis

1. **Baseline parity verified:** `Integrated_Core_A5` reproduced `v0.7.2` Cap 7 to 4 decimal places on both regimes (`partial_conflict` `J=0.6025, T2=0.6200`; `full_reversal` `J=0.5038, T2=0.7625, F=0.5900`).
2. **Which mechanism improves new-task acquisition? — `M1_FastSlow`:** Consolidating 50% of `w_fast` into `w_slow` and resetting `w_fast -> 0` at the task boundary un-saturated Task 1 synapses, lifting Task 2 acquisition on **both** regimes (`partial_conflict`: `0.6200 -> 0.7325`, `0/10 -> 6/10`; `full_reversal`: `0.7625 -> 0.8050`, `6/10 -> 9/10`). It does not protect Task 1 on its own (`F` rises slightly: `0.2500 -> 0.2750` partial, `0.5900 -> 0.6275` full reversal).
3. **Which mechanism harms learning plasticity? — `M2_Importance`:** Uniform diagonal importance protection across all 8 shared synapses preserved Task 1 (`F = -0.0125` partial, `0.4425` full reversal), but suppressed Task 2 plasticity below the `0.70` gate on **both** regimes (`T2 = 0.5500` partial, `0.5925` full reversal). Combining with replay (`C2_Importance_Replay`) compounded this rigidity (`T2 = 0.5350` / `0.4425`).
4. **Which mechanism protects Task 1 without hurting `partial_conflict` plasticity? — `M4_BudgetedReplay`:** With a 16-trial class-balanced buffer and `+30` interleaved replay trials, `M4_BudgetedReplay` halved `partial_conflict` forgetting (`0.2500 -> 0.1250`, `T1_after: 0.5850 -> 0.7100`) while keeping `T2` essentially unchanged (`0.6150` vs `0.6200`). On `full_reversal`, replaying opposite labels directly opposed Task 2 (`T2: 0.7625 -> 0.6650`).
5. **Which mechanism solves catastrophic forgetting on `full_reversal`? — `M3_ContextGated`:** Routing `task_1` and `task_2` to separate columns via discrete `context_id` achieved `F = 0.0000` on both regimes and `J = 0.8375` (`T2 = 0.8400`, `9/10`) on `full_reversal`, and composed identically with `OP4a/OP4b` (`C4_ContextGated_OP4ab`).
6. **Negative / interaction finding preserved (`C3_ContextGated_FastSlow_Importance`):** Combining unscoped `FastSlow` boundary consolidation (`consolidate_rate=0.50`, `boundary_decay=0.0`) with `ContextGated` attenuated inactive Column 0's Task 1 weights at the task boundary, causing `T1_after` to drop from `0.8350` to `0.7625` (`F = 0.0725`). Any future combination of fast/slow weights with context-gated columns must scope boundary consolidation to the active context's column.

---

## 6. Cap 3 Non-Regression Sanity Check

Single-seed Cap 3 check (seed `101`, `cpu_float64`) confirmed exact parity when consolidation hooks are attached:
- `Cap3_NoConsolidation`: `ID = 0.8625`, `OOD = 0.8750`
- `Cap3_M1_FastSlow`: `ID = 0.8625`, `OOD = 0.8750`
- `Cap3_M3_ContextGated_1col`: `ID = 0.8625`, `OOD = 0.8750`


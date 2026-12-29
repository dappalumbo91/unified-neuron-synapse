# v0.8.0 Phase 3B — Partial-Conflict Routing & Readout Representation Protocol (Frozen)

**Status:** Frozen prior to candidate evaluation  
**Date:** 2026-12-28  
**Precision Mode:** Verified `cpu_float64` (Phase 1 `PrecisionPolicy` enforced; float32 online learning disabled)  
**Baseline Commit:** `2557d460e4db1e65cb96815c8edeeccc4e94fb02` (Phase 3 report, v0.7.2 baselines, and ledger lines 1–49 preserved untouched)

---

## 1. Signal-Path & Readout Branch-Identity Audit

End-to-end inspection of `IntegratedLearningNetwork` (`src/unified_neuron_synapse/network/integrated_core.py`), `MicrocircuitNetworkV1`, and `UnifiedNeuronV1._solve_star_schur` establishes the exact cause of the Phase 3 `partial_conflict` bottleneck:

1. **Preserved Phase 3 baseline (`M3_ContextGated`, seeds 101–110):**
   - `full_reversal`: `T1_before = 0.8350`, `T2_acq = 0.8400` (9/10 seeds >= 0.70), `T1_after = 0.8350`, `Joint = 0.8375`, `Forgetting = 0.0000` (**PASS** vs `0.5000` linear joint benchmark).
   - `partial_conflict`: `T1_before = 0.8350`, `T2_acq = 0.6800` (6/10 seeds >= 0.70), `T1_after = 0.8350`, `Joint = 0.7575`, `Forgetting = 0.0000` (**FAIL** vs `T2 >= 0.70` and `0.8900` linear joint benchmark).

2. **Channel-to-dendrite mapping (`_append_routed_edge`):**
   - Existing `modulo` routing assigns `dend_0` when `d_idx == 0 and pre_local % 2 == 0`, else `dend_1`:
     - Channels `0, 2 -> dend_0`; Channels `1, 3 -> dend_1`.
   - On `t1` (`(0,1)` vs `(2,3)`) and `full_t2` (`(2,3)` vs `(0,1)`), each class's two active channels split across both dendrites.
   - On `partial_t2` (`(0,2)` vs `(1,3)`), **both active channels of each class collide on a single dendrite** while the second dendrite sits idle.

3. **Compartmental dynamics (`_solve_star_schur`):**
   - Both dendrites are electrically symmetric (`c_dend = 35 pF`, `g_leak_dend = 2.0 nS`, `g_axial_dend_soma = 12.0 nS`, `E_exc = 0 mV`).
   - When both active channels hit one dendrite, conductance shunting (`I_syn = g_ampa * (E_exc - V_d)`) saturates that branch while the idle dendrite acts as a passive leak sink on the soma and halves parallel axial coupling (`12 nS` vs `24 nS`).
   - Seed-101 diagnostic confirmed that **A5 STDP still learns clean weight separation** on `partial_t2` (`w ≈ 0.79–1.00` on active edges vs `0.05–0.10` on inactive edges), yet training spikes drop (`151` vs `197` on `t1` and `212` on `full_t2`) and **55% of test trials (22/40) end in spike-count ties**, accounting for **90% (9/10) of all test errors**.
   - Swapping the 2-dendrite pairing to `(0,1)->dend_0, (2,3)->dend_1` inverted the failure (`partial_t2` rose `0.750 -> 0.850`, while `t1` fell `0.875 -> 0.650` and `full_t2` fell `0.975 -> 0.850`), proving the bottleneck is routing-induced single-dendrite collision rather than a consolidation failure.

4. **Readout branch-identity audit (`ModularReadoutHead`):**
   - `UnifiedNeuronV1` sums symmetric dendritic currents into one scalar soma voltage `v_s` -> AIS voltage `v_a` -> scalar spike count.
   - `run_trial` records only `counts_all[nid]` and `v_max_all[nid]` (`v_soma` peak); **per-dendrite voltages are never passed to `ModularReadoutHead`**. Thus the existing readout collapses symmetric dendritic branch outputs into an indistinguishable scalar.
   - On the exact same trained `modulo` network (seed 101), reading dendritic peak voltage (`max_k V_dend[k]`) lifted `partial_t2` from `0.750 -> 0.875` (`0.850` as spike-count tie-breaker), while `v_soma` remained stronger on split-dendrite `t1` (`0.925` vs `0.700`), showing branch-aware readout and balanced routing address complementary aspects of the bottleneck.

---

## 2. Candidate Configurations (Minimal, Controlled Set)

All candidates preserve `M3_ContextGated` (2 context-gated columns, unmodified A5 STDP, unmodified STP-AdEx, unmodified consolidation equations) and differ **only** in dendritic routing, compartment geometry, and/or readout branch awareness:

| ID | Description | Dendrites `K` | Dendrite Routing | Readout Mode | Plastic Weights / Edges (2 cols) | Readout Params | Extra State |
|---|---|---:|---|---|---:|---:|---:|
| `R0_Baseline_Modulo` | Control (exact Phase 3 `M3_ContextGated`) | 2 (35 pF, 2 nS, 12 nS) | `modulo` (`0,2->d0; 1,3->d1`) | `spike_count` (`v_soma` tie-break) | 16 / 16 | 0 | 2 |
| `R1_BranchAware_Readout` | Minimal readout-only fix (preserves branch peaks) | 2 (35 pF, 2 nS, 12 nS) | `modulo` (`0,2->d0; 1,3->d1`) | `branch_aware_spike_count` (`0.5*v_soma + 0.5*max_k v_dend` tie-break) | 16 / 16 | 0 | 2 |
| `R2_K4_OnePerDendrite_Raw` | Minimal routing-only fix: 1 input per dendrite (raw `K=4`) | 4 (35 pF, 2 nS, 12 nS) | `one_per_dendrite` (`ch i -> dend_i`) | `spike_count` (`v_soma` tie-break) | 16 / 16 | 0 | 2 |
| `R3_K4_OnePerDendrite_AreaConserved` | 1 input per dendrite with total dendritic capacitance/leak/axial matched to `K=2` | 4 (17.5 pF, 1 nS, 6 nS) | `one_per_dendrite` (`ch i -> dend_i`) | `spike_count` (`v_soma` tie-break) | 16 / 16 | 0 | 2 |
| `R4_K4_AreaConserved_BranchReadout` | Combined `R3` routing + `R1` branch-aware readout | 4 (17.5 pF, 1 nS, 6 nS) | `one_per_dendrite` (`ch i -> dend_i`) | `branch_aware_spike_count` | 16 / 16 | 0 | 2 |
| `R5_K2_DualDendrite_Fanout` | Balanced `K=2` fanout: each input projects to both `dend_0` & `dend_1` at `g_bar/2 = 27.5 nS` | 2 (35 pF, 2 nS, 12 nS) | `all_dendrites` (`ch i -> d0, d1`) | `spike_count` (`v_soma` tie-break) | 32 / 32 | 0 | 2 |

All candidates are 100% task-agnostic (no knowledge of which channel pairs belong to Task 1 or Task 2). All unsuccessful candidates will be preserved in the raw results and final report.

---

## 3. Seed Plan & Selection Procedure (No Confirmation Leakage)

1. **Stage 1 — Development Selection (5 fresh dev seeds: `201, 202, 203, 204, 205`):**
   - Run all 6 candidates (`R0`–`R5`) on both `partial_conflict` and `full_reversal`.
   - **Frozen selection rule:**
     1. Filter to candidates meeting `partial_conflict` `Acc_T2 >= 0.70` AND `full_reversal` `Acc_T2 >= 0.70` AND `forgetting <= 0.05` on dev seeds (if none meet all three, rank all candidates without filtering).
     2. Among qualifying candidates, maximize the **minimum of the two regime joint scores**, `min(joint_partial, joint_full)`.
     3. Tie-breaker (within `0.005`): prefer fewer total parameters/directed edges, then fewer total compartments (minimal correction principle).
   - Select **one** winning candidate from Stage 1 before running Stage 2. Do NOT tune hyperparameters or alter selection after inspecting confirmation seeds.

2. **Stage 2 — Fresh Confirmation Evaluation (10 completely unseen seeds: `301..310`):**
   - Evaluate `R0_Baseline_Modulo`, the Stage 1 selected winner, and `ParamMatched_Linear_8p` on the exact same fresh seeds `301..310` across both `partial_conflict` and `full_reversal`.
   - Also evaluate the selected winner on the historical benchmark seeds `101..110` for direct comparison against Phase 3 / v0.7.2 records (reported in a separate table; never used for selection).
   - Run a Cap 3–5 single-seed non-regression check on the winning routing/readout mechanism to confirm no regression on earlier validated capabilities.

---

## 4. Unchanged Cap 7 Acceptance Thresholds

The frozen Cap 7 gate is **not altered**:
- **Per-regime acquisition gate:** Mean `Acc_T2 >= 0.70`.
- **Per-regime joint gate:** Mean `joint_score = 0.5 * (Acc_T1_after + Acc_T2)` must **strictly exceed** the applicable `ParamMatched_Linear_8p` baseline:
  - Historical seeds `101..110`: `partial_conflict > 0.8900`, `full_reversal > 0.5000`.
  - Fresh confirmation seeds `301..310`: strictly exceed `ParamMatched_Linear_8p` evaluated on the exact same seeds `301..310` (and also compared against the frozen `0.8900 / 0.5000` reference).
- **Low forgetting alone is never a pass.** Both acquisition and joint performance must pass.
- **Honest completion rule:** If the selected winner passes both regimes on confirmation seeds, mark Cap 7 passed for the tested context-gated conditions; if `partial_conflict` remains below the gate, record the outcome honestly without concealing it and proceed to Phase 4.

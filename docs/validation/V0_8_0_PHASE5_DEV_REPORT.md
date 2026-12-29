# v0.8.0 Phase 5 (Track A) — Development-Stage Transfer Report (Seeds 601–605)

- **Status:** Development-Stage Analysis Complete (**Dev Seeds `601–605` Only**; Confirmation Seeds `701–710` **UNTOUCHED**)
- **Date:** 2026-12-29 (America/Indianapolis, ET)
- **Frozen Protocol:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` (SHA-256 `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`, verified unchanged)
- **Execution Amendment:** `docs/validation/V0_8_0_PHASE5_BATCHED_EXECUTION_AMENDMENT.md` (Option B — opt-in batched `cuda_float64`)
- **Primary Data:** `docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json` (165 records: 60 conventional baselines + 105 UAN candidates)
- **Scientific Reference:** `docs/validation/V0_8_0_PHASE5_DEV_CPU_REF.json` (`cpu_float64`, 8 overlapping UAN runs verified)
- **Read-Only Diagnostic:** `docs/validation/V0_8_0_PHASE5_DEV_DIAGNOSTIC.json` (`scripts/diagnose_v080_phase5_readout.py`)

---

## 1. Executive Summary (Honest Assessment)

1. **Batched `cuda_float64` Execution Passed Scientific Parity:** Across all **8 overlapping UAN runs** (`P1 / U0` seeds `601–605` and `P1 / U3` seeds `601–603`), batched `cuda_float64` matches the `cpu_float64` scientific reference with **0.000e+00 maximum difference** on every accuracy, learning-curve, context-inference, and routing metric, while running **20–27× faster** than single-process `cpu_float64` (`34.7–37.8 s/exp` vs `661.8–929.5 s/exp`).
2. **Critical Flagged Diagnostic — H3 Readout Constant-Class Collapse & U6 Routing Symmetry Trap:** Before treating the `0.500` scores of `U2`–`U6` as capability rejections, a read-only diagnostic on dev seed `601` revealed three concrete implementation artifacts:
   - **H3 Readout Constant-Class Collapse (`0/40` vs `40/40`):** Uncentered strictly-positive voltage features (`(v_max + 70)/30 ∈ [+1.0, +1.8]`, `||feat||^2 ≈ 20–30`) combined with online cross-entropy SGD (`lr_readout = 0.05`) cause step-size overshoot (`2 * lr * |err| * ||feat||^2 ≈ 1.0–1.5` per trial). Short end-of-training class runs shift all 40 test logits strictly to one side of zero, producing exact `0.500` accuracy. On `P2` seed `601`, `U2`'s UAN core actually learned the task (`featDiff = 0.5888`, `85%` active trials), yet the H3 readout still collapsed to `0/40` Class 0 / `40/40` Class 1.
   - **Low Firing & Feature-Space Bottlenecks on P1 and P3:** On `P1` Task A and `P3` Task A, `72%–82%` of trials are silent (`counts = [0, 0]`). Moreover, `v_dend_max` collapses time over the full 80 ms window (losing temporal order on `P3`), and a linear readout over marginal per-dendrite peaks cannot compute pairwise XOR coincidence on `P1`.
   - **Learned Routing Symmetry Trap (`U6`):** Zero-initialized `routing_logits` produce uniform `1/4` weights across all 4 dendrites, yielding identical dendritic voltages across branches and near-zero symmetry-breaking gradient (`entropy = 1.386 = ln(4)`, `L1 shift = 0.0002`).
   - **Classification:** Per scientific discipline, `U2`–`U6` are marked **invalid / needs investigation** on affected pairs rather than **Reject**, and all candidate fixes are deferred as proposals for Damian's approval.
3. **Honest Comparison Against Conventional Baselines:**
   - **`P1_NonlinearXOR_TemporalShift`:** No UAN candidate solves P1 (`B_ab = 0.490–0.500`, `Joint = 0.480–0.527`). Conventional `Baseline_MLP_TwoWindow` (`90p / 81 DoF`, `B_ab = 0.860`, `ΔAULC = +0.063`, `Joint = 0.810`) and `Baseline_GRU_MeanPool_Audited` (`354p / 345 DoF`, `B_ab = 0.775`, `ΔAULC = +0.117`, `Joint = 0.813`) solve P1 and demonstrate clear positive forward transfer. Linear baselines sit at chance (`0.500`), confirming P1's nonlinearity.
   - **`P2_Cap7_PartialConflict_Reuse`:** Non-H3 `U1_FixedK4_H1_BranchTie` (`8p / 8 DoF`) reaches `B_ab = 0.950`, `Joint = 0.927`, `CtxInf = 0.927` (close to conventional baselines' `Joint = 0.943–0.968`), and `U4_FixedK4_H3_BranchSpecific` (`76p / 42 DoF`) achieves **zero forgetting** (`A0 = 0.920`, `A1 = 0.920`, `B_frozen = 0.865`, `ΔAULC = +0.002`, `1/5` negative transfer vs `3/5–4/5` for all conventional baselines). However, no UAN candidate exceeds conventional baselines on absolute joint accuracy on P2.
   - **`P3_TemporalSequence_OrderTransfer`:** No UAN candidate solves P3 (`B_ab = 0.380–0.500`, `Joint = 0.402–0.500`). Conventional `Baseline_Linear_TwoWindow_16p` (`16p / 8 DoF`, `Joint = 0.990`), `Baseline_MLP_TwoWindow` (`Joint = 0.993`), and `Baseline_GRU_MeanPool_Audited` (`Joint = 0.885`, `ΔAULC = +0.057`) solve P3 cleanly, while `Baseline_Linear_Count_8p` sits at chance (`0.485`), confirming P3's temporal-order requirement.
4. **Scope & Non-Claims:** Cap 6 is not used as proof of compartmental advantage. General-purpose capability is **not** claimed. No confirmation seeds (`701–710`) were executed or inspected.

---

## 2. Flagged Diagnostic: Exact-0.500 H3 Readout Collapse & U6 Routing Symmetry Trap

Read-only inspection (`scripts/diagnose_v080_phase5_readout.py`, dev seed `601`, `cpu_float64`, zero modifications to equations, update order, inputs, or frozen protocol) recorded synaptic weights, output spike counts, soma/dendrite peak voltages, readout feature separability, readout weight norms, logit margins `dL = logits[0] - logits[1]`, and class prediction counts across 40 balanced test trials (20 Class 0 / 20 Class 1):

| Candidate | Pair (Seed 601) | Task A Silent % | Task A Pred (0/1) | Task B Silent % | Task B Pred (0/1) | Task B `dL` Range | `||ro_W||` (Init -> B) | `featDiff` (B) | Diagnosis |
|---|---|---:|---|---:|---|---|---:|---:|---|
| `U2_FixedK4_H3_Shared` | P1 | 75% | `0 / 40` | 45% | `0 / 40` | `[-0.602, -0.359]` | `0.128 -> 0.180` | `0.2019` | Constant-class collapse + low firing / XOR linear limit |
| `U2_FixedK4_H3_Shared` | P2 | 20% | `0 / 40` | 15% | `0 / 40` | `[-0.733, -0.119]` | `0.128 -> 0.594` | `0.5888` | **Pure readout collapse** (core learned P2: `w_B ∈ [0.15, 2.00]`) |
| `U2_FixedK4_H3_Shared` | P3 | 82% | `0 / 40` | 17% | `0 / 40` | `[-0.547, -0.290]` | `0.128 -> 0.192` | `0.0642` | Constant-class collapse + time-collapsed features |
| `U3_FixedK4_H3_BranchConcat` | P1 | 72% | `7 / 33` | 47% | `0 / 40` | `[-3.062, -1.833]` | `0.141 -> 0.515` | `0.3998` | Severe pedestal overshoot (`dL ≈ -2.5`) + XOR linear limit |
| `U3_FixedK4_H3_BranchConcat` | P3 | 82% | `0 / 40` | 23% | `0 / 40` | `[-3.080, -1.969]` | `0.141 -> 0.567` | `0.4313` | Severe pedestal overshoot (`dL ≈ -2.5`) + time-collapsed `v_dend_max` |
| `U4_FixedK4_H3_BranchSpecific` | P1 | 72% | `7 / 33` | 47% | `0 / 40` | `[-2.909, -1.619]` | `0.196 -> 0.525` | `0.3998` | Severe pedestal overshoot (`dL ≈ -2.3`) + XOR linear limit |
| `U4_FixedK4_H3_BranchSpecific` | P3 | 82% | `0 / 40` | 23% | `0 / 40` | `[-2.988, -1.958]` | `0.196 -> 0.560` | `0.4313` | Severe pedestal overshoot (`dL ≈ -2.5`) + time-collapsed `v_dend_max` |

### Root-Cause Mechanisms
1. **Uncentered Positive Voltage Pedestal + Overshooting Online SGD (Readout Bug):** `_build_readout_features` scales peak voltages as `(v_max + 70.0) / 30.0`, which is strictly positive (`+1.0` to `+1.8`) across all soma and dendritic compartments, yielding `||feat||^2 ≈ 20–30`. With `lr_readout = 0.05`, a single online SGD step shifts `logits[0] - logits[1]` by `2 * lr * |err| * ||feat||^2 ≈ 1.0–1.5`. Seed `601` `train_b` ends with five consecutive Class-1 trials (`[0, 1, 1, 1, 1, 1]`), driving all 40 test logits deeply negative (`0/40` Class 0, `40/40` Class 1 -> exact `0.500`). On `P2` seed `601`, this artifact completely masked a working UAN core (`U2` synaptic weights separated cleanly, `featDiff = 0.5888`).
2. **Low Output Firing & Representation Bottlenecks on P1 and P3:** Task A on P1 and P3 is `72%–82%` silent. On P1 (XOR), marginal per-dendrite peaks under `ch i -> dend_i` have identical class means, so a linear readout cannot separate XOR without nonlinear dendritic interaction or a nonlinear head. On P3 (temporal order), `v_dend_max` takes the max over the full 80 ms trial, erasing early-vs-late order while `early_counts`/`late_counts` are mostly zero.
3. **Learned Routing Symmetry Trap (`U6`):** Zero-initialized `routing_logits` assign equal `1/4` gain to all 4 dendrites, so all 4 dendrites receive identical currents and `branch_act - mean(branch_act) ≈ 0`. Across all 3 pairs, `U6` routing entropy remains `1.386 = ln(4)` with `L1 shift = 0.0002`.

### Candidate Validity Classification (Not "Reject")
- `U0_FixedModulo_H0`, `U1_FixedK4_H1_BranchTie`: **Valid** (spike-count/branch-tiebreak readouts; unaffected by H3 readout overshoot).
- `U2_FixedK4_H3_Shared`, `U3_FixedK4_H3_BranchConcat`, `U4_FixedK4_H3_BranchSpecific`, `U5_RandomK4_H3_BranchConcat`: **Invalid / Needs Investigation** on P1 and P3 (and `U2` on P2) due to H3 readout constant-class collapse. (`U3`, `U4`, `U5` produced non-collapsed learning on P2.)
- `U6_LearnedK4_H3_BranchSpecific`: **Invalid / Needs Investigation** on all three pairs due to both the `U6` uniform-routing symmetry trap and H3 readout collapse.

### Proposed Fixes for Damian's Approval (None Applied Here)
1. **H3 Readout Stabilization:** Center features online (running EMA mean subtraction, zero test leakage) and normalize the online delta-rule step by `1 / (1 + ||feat||^2)` (normalized LMS / AdaGrad-style bounded step), preventing single-trial pedestal overshoot.
2. **P3 Temporal Feature Preservation:** Split `v_dend_max` into early `[0, 35) ms` and late `[35, 80] ms` dendritic peak voltages (matching the exact information provided to `Baseline_Linear_TwoWindow_16p`) and verify firing threshold / input drive so Task A is not 82% silent.
3. **P1 Nonlinear Coincidence Capacity:** Investigate either multi-channel dendritic convergence (allowing pairwise coincidence on shared dendritic branches) or a minimal 2-layer / hidden dendritic-interaction readout (with full parameter and DoF accounting).
4. **U6 Symmetry Breaking:** Initialize `routing_logits` with small deterministic Gaussian perturbations (`sigma = 0.1` from `model_init_seed`) so dendritic branches start differentiated and receive non-zero routing gradients.

---

## 3. Section 13B Development Selection & Pareto Analysis

Per Section 13B (Q2), candidates are ranked on the Pareto front of capability (`B_ab`, `ΔAULC`, `Joint`, `Acc_inferred`) vs parsimony (`stored_params`, `functional_dof`, `extra_state_scalars`), selecting the simplest mechanism combination meeting all task, transfer, retention, and generalization requirements:

- **Raw Cross-Pair Pareto Front:** `U1_FixedK4_H1_BranchTie` (`8p / 8 DoF`), `U2_FixedK4_H3_Shared` (`18p / 13 DoF`), `U3_FixedK4_H3_BranchConcat` (`42p / 25 DoF`), and `U4_FixedK4_H3_BranchSpecific` (`76p / 42 DoF`). Dominated: `U0` (dominated by `U1` at equal `8p / 8 DoF`), `U5` (dominated by `U3` at equal `42p / 25 DoF`), and `U6` (dominated by `U1`–`U4` across all capability and parsimony axes).
- **Development Selection Recommendation:** **HOLD confirmation seeds `701–710` and Refine on dev seeds `601–605` first.**
  - No UAN candidate currently meets task acquisition or transfer requirements on `P1` or `P3`, and 5 of 7 candidates (`U2`–`U6`) are confounded by the flagged H3 readout / U6 symmetry artifacts.
  - On `P2` alone, `U1_FixedK4_H1_BranchTie` (`8p / 8 DoF`, `B_ab = 0.950`, `Joint = 0.927`) is the simplest valid candidate, while `U4_FixedK4_H3_BranchSpecific` (`76p / 42 DoF`, `Forgetting = 0.000`, `B_frozen = 0.865`, `ΔAULC = +0.002`, `1/5` negative transfer) demonstrates the best context-gated retention.
  - Advancing to `701–710` before fixing the diagnosed H3 readout overshoot and U6 symmetry trap would waste fresh confirmation seeds on known implementation artifacts.

---

## Automated Cross-Check Table (Batched `cuda_float64` vs `cpu_float64` Reference)

- Overlapping UAN records: **8**, exact matches: **8/8**, max scalar diff: `0.000e+00`, max context diff: `0.000e+00`, max routing diff: `0.000e+00`.

| Pair | Candidate | Seed | Exact Match | Max Diff | Batched CUDA Wall (s) | CPU f64 Wall (s) |
|---|---|---:|---|---:|---:|---:|
| `P1_NonlinearXOR_TemporalShift` | `U0_FixedModulo_H0` | 601 | YES | `0.000e+00` | 37.8 | 725.5 |
| `P1_NonlinearXOR_TemporalShift` | `U0_FixedModulo_H0` | 602 | YES | `0.000e+00` | 37.8 | 661.8 |
| `P1_NonlinearXOR_TemporalShift` | `U0_FixedModulo_H0` | 603 | YES | `0.000e+00` | 37.8 | 807.4 |
| `P1_NonlinearXOR_TemporalShift` | `U0_FixedModulo_H0` | 604 | YES | `0.000e+00` | 37.8 | 733.4 |
| `P1_NonlinearXOR_TemporalShift` | `U0_FixedModulo_H0` | 605 | YES | `0.000e+00` | 37.8 | 837.0 |
| `P1_NonlinearXOR_TemporalShift` | `U3_FixedK4_H3_BranchConcat` | 601 | YES | `0.000e+00` | 34.7 | 929.5 |
| `P1_NonlinearXOR_TemporalShift` | `U3_FixedK4_H3_BranchConcat` | 602 | YES | `0.000e+00` | 34.7 | 922.4 |
| `P1_NonlinearXOR_TemporalShift` | `U3_FixedK4_H3_BranchConcat` | 603 | YES | `0.000e+00` | 34.7 | 884.0 |

## Pair Summary: `P1_NonlinearXOR_TemporalShift` (Dev Seeds 601-605, Mean +/- SD)

### Transfer, Retention, and Learning-Curve Metrics

| Model | Stored Params | Func DoF | A0 (Before B) | A1 (After B) | B (A->B) | B (Scratch) | B (Reset) | B (Frozen) | Delta B_final | Delta AULC | Delta vs Reset | E_70 (A->B / Sc) | E_80 (A->B / Sc) | Joint | NegT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `Baseline_Linear_Count_8p` | 8 | 4 | 0.4850 +/- 0.0627 | 0.5100 +/- 0.0627 | 0.5000 +/- 0.1132 | 0.5500 +/- 0.0884 | 0.5500 +/- 0.0884 | 0.5000 +/- 0.1132 | -0.0500 +/- 0.0791 | -0.0283 +/- 0.0402 | -0.0283 +/- 0.0402 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5050 +/- 0.0743 | 3/5 |
| `Baseline_Linear_TwoWindow_16p` | 16 | 8 | 0.4850 +/- 0.1009 | 0.5450 +/- 0.0542 | 0.5000 +/- 0.1335 | 0.5000 +/- 0.1275 | 0.5000 +/- 0.1275 | 0.5000 +/- 0.1335 | +0.0000 +/- 0.0395 | -0.0200 +/- 0.0286 | -0.0200 +/- 0.0286 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5225 +/- 0.0768 | 2/5 |
| `Baseline_MLP_TwoWindow` | 90 | 81 | 0.9100 +/- 0.0602 | 0.7600 +/- 0.0742 | 0.8600 +/- 0.0762 | 0.8150 +/- 0.1294 | 0.8150 +/- 0.1294 | 0.6900 +/- 0.0978 | +0.0450 +/- 0.1316 | +0.0633 +/- 0.1237 | +0.0633 +/- 0.1237 | 5/5 (mean 24.0) / 4/5 (mean 35.0) | 4/5 (mean 30.0) / 4/5 (mean 45.0) | 0.8100 +/- 0.0479 | 2/5 |
| `Baseline_GRU_MeanPool_Audited` | 354 | 345 | 0.6800 +/- 0.0411 | 0.8500 +/- 0.0306 | 0.7750 +/- 0.0637 | 0.6650 +/- 0.0945 | 0.6650 +/- 0.0945 | 0.6650 +/- 0.0675 | +0.1100 +/- 0.0802 | +0.1167 +/- 0.0761 | +0.1167 +/- 0.0761 | 4/5 (mean 25.0) / 2/5 (mean 50.0) | 2/5 (mean 20.0) / 0/5 (censored) | 0.8125 +/- 0.0385 | 0/5 |
| `U0_FixedModulo_H0` | 8 | 8 | 0.5350 +/- 0.0548 | 0.4650 +/- 0.1270 | 0.4950 +/- 0.0209 | 0.5150 +/- 0.0335 | 0.5150 +/- 0.0335 | 0.5350 +/- 0.0576 | -0.0200 +/- 0.0371 | +0.0017 +/- 0.0231 | +0.0017 +/- 0.0231 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.4800 +/- 0.0665 | 3/5 |
| `U1_FixedK4_H1_BranchTie` | 8 | 8 | 0.4800 +/- 0.0647 | 0.5150 +/- 0.0285 | 0.4900 +/- 0.0454 | 0.4200 +/- 0.0622 | 0.4200 +/- 0.0622 | 0.5100 +/- 0.0894 | +0.0700 +/- 0.0873 | +0.0033 +/- 0.0326 | +0.0033 +/- 0.0326 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5025 +/- 0.0358 | 2/5 |
| `U2_FixedK4_H3_Shared` | 18 | 13 | 0.5050 +/- 0.0112 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0033 +/- 0.0075 | +0.0033 +/- 0.0075 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |
| `U3_FixedK4_H3_BranchConcat` | 42 | 25 | 0.5500 +/- 0.0919 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0067 +/- 0.0199 | +0.0067 +/- 0.0199 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |
| `U4_FixedK4_H3_BranchSpecific` | 76 | 42 | 0.5500 +/- 0.0919 | 0.5550 +/- 0.0942 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0017 +/- 0.0037 | +0.0017 +/- 0.0037 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5275 +/- 0.0471 | 0/5 |
| `U5_RandomK4_H3_BranchConcat` | 42 | 25 | 0.5500 +/- 0.0919 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0083 +/- 0.0236 | +0.0083 +/- 0.0236 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |
| `U6_LearnedK4_H3_BranchSpecific` | 116 | 78 | 0.5000 +/- 0.0000 | 0.4900 +/- 0.0224 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.4950 +/- 0.0112 | 0/5 |

### Context Inference & Routing Utilization (UAN Candidates)

| Candidate | Acc A Oracle | Acc B Oracle | Acc A Inferred | Acc B Inferred | CtxID A | CtxID B | Acc Unknown | Acc Transition | CtxID Trans | Route Entropy | Route L1 (A->B) | Route L1 (Init) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `U0_FixedModulo_H0` | 0.4650 | 0.4950 | 0.4650 | 0.4950 | 0.8750 | 0.9200 | 0.5400 | 0.4933 | 0.7000 | 0.0000 | 0.0000 | 0.0000 |
| `U1_FixedK4_H1_BranchTie` | 0.5150 | 0.4900 | 0.5150 | 0.4900 | 0.8750 | 0.9200 | 0.4900 | 0.5067 | 0.7000 | 0.0000 | 0.0000 | 0.0000 |
| `U2_FixedK4_H3_Shared` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.8750 | 0.9200 | 0.5000 | 0.4867 | 0.7000 | 0.0000 | 0.0000 | 0.0000 |
| `U3_FixedK4_H3_BranchConcat` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.8750 | 0.9200 | 0.5000 | 0.5000 | 0.7000 | 0.0000 | 0.0000 | 0.0000 |
| `U4_FixedK4_H3_BranchSpecific` | 0.5550 | 0.5000 | 0.5000 | 0.5000 | 0.8750 | 0.9200 | 0.5000 | 0.4933 | 0.7000 | 0.0000 | 0.0000 | 0.0000 |
| `U5_RandomK4_H3_BranchConcat` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.8750 | 0.9200 | 0.5000 | 0.5000 | 0.7000 | 0.0000 | 0.0000 | 0.0000 |
| `U6_LearnedK4_H3_BranchSpecific` | 0.4900 | 0.5000 | 0.5050 | 0.5000 | 0.8750 | 0.9200 | 0.5000 | 0.5000 | 0.7000 | 1.3863 | 0.0002 | 0.0003 |

### Per-Seed Breakdown (Seeds 601-605)

| Model | Seed | A0 | A1 | B_ab | B_sc | B_rst | B_frz | dAULC | Joint | E70_ab/sc | E80_ab/sc | NegT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `Baseline_Linear_Count_8p` | 601 | 0.525 | 0.450 | 0.500 | 0.500 | 0.500 | 0.500 | +0.008 | 0.475 | None/None | None/None | N |
| `Baseline_Linear_Count_8p` | 602 | 0.375 | 0.600 | 0.600 | 0.700 | 0.700 | 0.600 | -0.042 | 0.600 | None/None | None/None | Y |
| `Baseline_Linear_Count_8p` | 603 | 0.500 | 0.550 | 0.475 | 0.525 | 0.525 | 0.475 | -0.017 | 0.513 | None/None | None/None | Y |
| `Baseline_Linear_Count_8p` | 604 | 0.500 | 0.475 | 0.600 | 0.550 | 0.550 | 0.600 | +0.000 | 0.538 | None/None | None/None | N |
| `Baseline_Linear_Count_8p` | 605 | 0.525 | 0.475 | 0.325 | 0.475 | 0.475 | 0.325 | -0.092 | 0.400 | None/None | None/None | Y |
| `Baseline_Linear_TwoWindow_16p` | 601 | 0.375 | 0.500 | 0.350 | 0.375 | 0.375 | 0.350 | -0.058 | 0.425 | None/None | None/None | Y |
| `Baseline_Linear_TwoWindow_16p` | 602 | 0.425 | 0.525 | 0.700 | 0.675 | 0.675 | 0.700 | +0.008 | 0.612 | None/None | None/None | N |
| `Baseline_Linear_TwoWindow_16p` | 603 | 0.625 | 0.625 | 0.550 | 0.550 | 0.550 | 0.550 | +0.000 | 0.588 | None/None | None/None | N |
| `Baseline_Linear_TwoWindow_16p` | 604 | 0.550 | 0.500 | 0.475 | 0.525 | 0.525 | 0.475 | -0.042 | 0.487 | None/None | None/None | Y |
| `Baseline_Linear_TwoWindow_16p` | 605 | 0.450 | 0.575 | 0.425 | 0.375 | 0.375 | 0.425 | -0.008 | 0.500 | None/None | None/None | N |
| `Baseline_MLP_TwoWindow` | 601 | 0.925 | 0.725 | 0.850 | 0.600 | 0.600 | 0.525 | +0.242 | 0.788 | 20/None | 20/None | N |
| `Baseline_MLP_TwoWindow` | 602 | 0.975 | 0.875 | 0.775 | 0.800 | 0.800 | 0.750 | +0.042 | 0.825 | 40/60 | None/60 | Y |
| `Baseline_MLP_TwoWindow` | 603 | 0.825 | 0.675 | 0.800 | 0.900 | 0.900 | 0.700 | -0.100 | 0.738 | 20/20 | 60/40 | Y |
| `Baseline_MLP_TwoWindow` | 604 | 0.875 | 0.775 | 0.925 | 0.850 | 0.850 | 0.700 | +0.100 | 0.850 | 20/40 | 20/40 | N |
| `Baseline_MLP_TwoWindow` | 605 | 0.950 | 0.750 | 0.950 | 0.925 | 0.925 | 0.775 | +0.033 | 0.850 | 20/20 | 20/40 | N |
| `Baseline_GRU_MeanPool_Audited` | 601 | 0.675 | 0.800 | 0.725 | 0.625 | 0.625 | 0.550 | +0.100 | 0.763 | 40/None | None/None | N |
| `Baseline_GRU_MeanPool_Audited` | 602 | 0.650 | 0.850 | 0.775 | 0.750 | 0.750 | 0.675 | +0.092 | 0.812 | 20/60 | None/None | N |
| `Baseline_GRU_MeanPool_Audited` | 603 | 0.650 | 0.875 | 0.700 | 0.550 | 0.550 | 0.725 | +0.083 | 0.787 | None/None | None/None | N |
| `Baseline_GRU_MeanPool_Audited` | 604 | 0.675 | 0.875 | 0.825 | 0.775 | 0.775 | 0.675 | +0.058 | 0.850 | 20/40 | 20/None | N |
| `Baseline_GRU_MeanPool_Audited` | 605 | 0.750 | 0.850 | 0.850 | 0.625 | 0.625 | 0.700 | +0.250 | 0.850 | 20/None | 20/None | N |
| `U0_FixedModulo_H0` | 601 | 0.550 | 0.425 | 0.525 | 0.500 | 0.500 | 0.500 | -0.008 | 0.475 | None/None | None/None | N |
| `U0_FixedModulo_H0` | 602 | 0.450 | 0.500 | 0.475 | 0.500 | 0.500 | 0.525 | -0.017 | 0.487 | None/None | None/None | Y |
| `U0_FixedModulo_H0` | 603 | 0.600 | 0.650 | 0.500 | 0.575 | 0.575 | 0.625 | +0.042 | 0.575 | None/None | None/None | Y |
| `U0_FixedModulo_H0` | 604 | 0.550 | 0.300 | 0.475 | 0.500 | 0.500 | 0.475 | -0.008 | 0.387 | None/None | None/None | Y |
| `U0_FixedModulo_H0` | 605 | 0.525 | 0.450 | 0.500 | 0.500 | 0.500 | 0.550 | +0.000 | 0.475 | None/None | None/None | N |
| `U1_FixedK4_H1_BranchTie` | 601 | 0.550 | 0.525 | 0.500 | 0.325 | 0.325 | 0.450 | +0.025 | 0.512 | None/None | None/None | N |
| `U1_FixedK4_H1_BranchTie` | 602 | 0.425 | 0.500 | 0.500 | 0.475 | 0.475 | 0.450 | -0.050 | 0.500 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 603 | 0.550 | 0.475 | 0.425 | 0.475 | 0.475 | 0.650 | +0.000 | 0.450 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 604 | 0.425 | 0.550 | 0.550 | 0.425 | 0.425 | 0.450 | +0.008 | 0.550 | None/None | None/None | N |
| `U1_FixedK4_H1_BranchTie` | 605 | 0.450 | 0.525 | 0.475 | 0.400 | 0.400 | 0.550 | +0.033 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 602 | 0.525 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.017 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 601 | 0.575 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.008 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 603 | 0.700 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.042 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 605 | 0.475 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 601 | 0.575 | 0.600 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.550 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 603 | 0.700 | 0.700 | 0.500 | 0.500 | 0.500 | 0.500 | +0.008 | 0.600 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 605 | 0.475 | 0.475 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.487 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 601 | 0.575 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.008 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 603 | 0.700 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.050 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 605 | 0.475 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 602 | 0.500 | 0.450 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.475 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |

## Pair Summary: `P2_Cap7_PartialConflict_Reuse` (Dev Seeds 601-605, Mean +/- SD)

### Transfer, Retention, and Learning-Curve Metrics

| Model | Stored Params | Func DoF | A0 (Before B) | A1 (After B) | B (A->B) | B (Scratch) | B (Reset) | B (Frozen) | Delta B_final | Delta AULC | Delta vs Reset | E_70 (A->B / Sc) | E_80 (A->B / Sc) | Joint | NegT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `Baseline_Linear_Count_8p` | 8 | 4 | 0.9950 +/- 0.0112 | 0.9450 +/- 0.0481 | 0.9550 +/- 0.0481 | 0.9900 +/- 0.0224 | 0.9900 +/- 0.0224 | 0.9550 +/- 0.0481 | -0.0350 +/- 0.0285 | -0.0383 +/- 0.0280 | -0.0383 +/- 0.0280 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9500 +/- 0.0265 | 4/5 |
| `Baseline_Linear_TwoWindow_16p` | 16 | 8 | 1.0000 +/- 0.0000 | 0.9250 +/- 0.0395 | 0.9650 +/- 0.0285 | 0.9950 +/- 0.0112 | 0.9950 +/- 0.0112 | 0.9650 +/- 0.0285 | -0.0300 +/- 0.0326 | -0.0283 +/- 0.0331 | -0.0283 +/- 0.0331 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9450 +/- 0.0227 | 3/5 |
| `Baseline_MLP_TwoWindow` | 90 | 81 | 1.0000 +/- 0.0000 | 0.9150 +/- 0.0627 | 0.9700 +/- 0.0326 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 0.8200 +/- 0.1081 | -0.0300 +/- 0.0326 | -0.0333 +/- 0.0363 | -0.0333 +/- 0.0363 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9425 +/- 0.0288 | 4/5 |
| `Baseline_GRU_MeanPool_Audited` | 354 | 345 | 0.9950 +/- 0.0112 | 0.9850 +/- 0.0224 | 0.9500 +/- 0.0468 | 0.9800 +/- 0.0209 | 0.9800 +/- 0.0209 | 0.5550 +/- 0.0798 | -0.0300 +/- 0.0570 | -0.0367 +/- 0.0608 | -0.0367 +/- 0.0608 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9675 +/- 0.0190 | 3/5 |
| `U0_FixedModulo_H0` | 8 | 8 | 0.9950 +/- 0.0112 | 0.9750 +/- 0.0177 | 0.8800 +/- 0.0481 | 0.9100 +/- 0.0418 | 0.9100 +/- 0.0418 | 0.5250 +/- 0.2069 | -0.0300 +/- 0.0694 | -0.0300 +/- 0.0435 | -0.0300 +/- 0.0435 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 28.0) / 5/5 (mean 20.0) | 0.9275 +/- 0.0224 | 4/5 |
| `U1_FixedK4_H1_BranchTie` | 8 | 8 | 0.9900 +/- 0.0137 | 0.9050 +/- 0.0326 | 0.9500 +/- 0.0177 | 0.9600 +/- 0.0224 | 0.9600 +/- 0.0224 | 0.4850 +/- 0.1282 | -0.0100 +/- 0.0137 | -0.0300 +/- 0.0304 | -0.0300 +/- 0.0304 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9275 +/- 0.0224 | 3/5 |
| `U2_FixedK4_H3_Shared` | 18 | 13 | 0.7000 +/- 0.1829 | 0.6800 +/- 0.1832 | 0.7100 +/- 0.1989 | 0.6150 +/- 0.1537 | 0.6150 +/- 0.1537 | 0.4950 +/- 0.0112 | +0.0950 +/- 0.1124 | +0.0583 +/- 0.0546 | +0.0583 +/- 0.0546 | 3/5 (mean 40.0) / 1/5 (mean 60.0) | 2/5 (mean 60.0) / 1/5 (mean 60.0) | 0.6950 +/- 0.1901 | 0/5 |
| `U3_FixedK4_H3_BranchConcat` | 42 | 25 | 0.9200 +/- 0.0542 | 0.7900 +/- 0.0742 | 0.8900 +/- 0.0379 | 0.8750 +/- 0.0884 | 0.8750 +/- 0.0884 | 0.8450 +/- 0.0512 | +0.0150 +/- 0.0822 | -0.0400 +/- 0.0335 | -0.0400 +/- 0.0335 | 5/5 (mean 28.0) / 5/5 (mean 32.0) | 5/5 (mean 40.0) / 4/5 (mean 40.0) | 0.8400 +/- 0.0369 | 4/5 |
| `U4_FixedK4_H3_BranchSpecific` | 76 | 42 | 0.9200 +/- 0.0542 | 0.9200 +/- 0.0411 | 0.8750 +/- 0.1046 | 0.8700 +/- 0.0925 | 0.8700 +/- 0.0925 | 0.8650 +/- 0.0859 | +0.0050 +/- 0.0209 | +0.0017 +/- 0.0124 | +0.0017 +/- 0.0124 | 5/5 (mean 28.0) / 5/5 (mean 28.0) | 3/5 (mean 46.7) / 4/5 (mean 40.0) | 0.8975 +/- 0.0569 | 1/5 |
| `U5_RandomK4_H3_BranchConcat` | 42 | 25 | 0.9100 +/- 0.0518 | 0.7950 +/- 0.0694 | 0.8850 +/- 0.0602 | 0.8800 +/- 0.0758 | 0.8800 +/- 0.0758 | 0.8450 +/- 0.0512 | +0.0050 +/- 0.0873 | -0.0467 +/- 0.0423 | -0.0467 +/- 0.0423 | 5/5 (mean 28.0) / 5/5 (mean 28.0) | 5/5 (mean 40.0) / 5/5 (mean 36.0) | 0.8400 +/- 0.0409 | 4/5 |
| `U6_LearnedK4_H3_BranchSpecific` | 116 | 78 | 0.8250 +/- 0.2046 | 0.6400 +/- 0.1925 | 0.5200 +/- 0.0447 | 0.6750 +/- 0.2437 | 0.6750 +/- 0.2437 | 0.5000 +/- 0.0000 | -0.1550 +/- 0.2124 | -0.0700 +/- 0.0658 | -0.0700 +/- 0.0658 | 0/5 (censored) / 2/5 (mean 60.0) | 0/5 (censored) / 2/5 (mean 60.0) | 0.5800 +/- 0.0895 | 3/5 |

### Context Inference & Routing Utilization (UAN Candidates)

| Candidate | Acc A Oracle | Acc B Oracle | Acc A Inferred | Acc B Inferred | CtxID A | CtxID B | Acc Unknown | Acc Transition | CtxID Trans | Route Entropy | Route L1 (A->B) | Route L1 (Init) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `U0_FixedModulo_H0` | 0.9750 | 0.8800 | 0.9750 | 0.8800 | 0.5450 | 0.8950 | 0.7100 | 0.9467 | 0.6467 | 0.0000 | 0.0000 | 0.0000 |
| `U1_FixedK4_H1_BranchTie` | 0.9050 | 0.9500 | 0.9050 | 0.9500 | 0.5450 | 0.8950 | 0.7700 | 0.9400 | 0.6467 | 0.0000 | 0.0000 | 0.0000 |
| `U2_FixedK4_H3_Shared` | 0.6800 | 0.7100 | 0.6800 | 0.7100 | 0.5450 | 0.8950 | 0.6000 | 0.6867 | 0.6467 | 0.0000 | 0.0000 | 0.0000 |
| `U3_FixedK4_H3_BranchConcat` | 0.7900 | 0.8900 | 0.7900 | 0.8900 | 0.5450 | 0.8950 | 0.6200 | 0.8533 | 0.6467 | 0.0000 | 0.0000 | 0.0000 |
| `U4_FixedK4_H3_BranchSpecific` | 0.9200 | 0.8750 | 0.8000 | 0.8650 | 0.5450 | 0.8950 | 0.5600 | 0.8467 | 0.6467 | 0.0000 | 0.0000 | 0.0000 |
| `U5_RandomK4_H3_BranchConcat` | 0.7950 | 0.8850 | 0.7950 | 0.8850 | 0.5450 | 0.8950 | 0.6200 | 0.8467 | 0.6467 | 0.0000 | 0.0000 | 0.0000 |
| `U6_LearnedK4_H3_BranchSpecific` | 0.6400 | 0.5200 | 0.5050 | 0.5400 | 0.5450 | 0.8950 | 0.5100 | 0.5067 | 0.6467 | 1.3863 | 0.0002 | 0.0002 |

### Per-Seed Breakdown (Seeds 601-605)

| Model | Seed | A0 | A1 | B_ab | B_sc | B_rst | B_frz | dAULC | Joint | E70_ab/sc | E80_ab/sc | NegT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `Baseline_Linear_Count_8p` | 601 | 1.000 | 0.925 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 0.963 | 20/20 | 20/20 | N |
| `Baseline_Linear_Count_8p` | 602 | 1.000 | 0.975 | 0.875 | 0.950 | 0.950 | 0.875 | -0.075 | 0.925 | 20/20 | 20/20 | Y |
| `Baseline_Linear_Count_8p` | 603 | 0.975 | 1.000 | 0.975 | 1.000 | 1.000 | 0.975 | -0.025 | 0.988 | 20/20 | 20/20 | Y |
| `Baseline_Linear_Count_8p` | 604 | 1.000 | 0.875 | 0.975 | 1.000 | 1.000 | 0.975 | -0.042 | 0.925 | 20/20 | 20/20 | Y |
| `Baseline_Linear_Count_8p` | 605 | 1.000 | 0.950 | 0.950 | 1.000 | 1.000 | 0.950 | -0.050 | 0.950 | 20/20 | 20/20 | Y |
| `Baseline_Linear_TwoWindow_16p` | 601 | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 0.938 | 20/20 | 20/20 | N |
| `Baseline_Linear_TwoWindow_16p` | 602 | 1.000 | 0.975 | 0.975 | 0.975 | 0.975 | 0.975 | +0.000 | 0.975 | 20/20 | 20/20 | N |
| `Baseline_Linear_TwoWindow_16p` | 603 | 1.000 | 0.950 | 0.975 | 1.000 | 1.000 | 0.975 | -0.017 | 0.963 | 20/20 | 20/20 | Y |
| `Baseline_Linear_TwoWindow_16p` | 604 | 1.000 | 0.925 | 0.925 | 1.000 | 1.000 | 0.925 | -0.075 | 0.925 | 20/20 | 20/20 | Y |
| `Baseline_Linear_TwoWindow_16p` | 605 | 1.000 | 0.900 | 0.950 | 1.000 | 1.000 | 0.950 | -0.050 | 0.925 | 20/20 | 20/20 | Y |
| `Baseline_MLP_TwoWindow` | 601 | 1.000 | 0.975 | 1.000 | 1.000 | 1.000 | 0.825 | +0.000 | 0.988 | 20/20 | 20/20 | N |
| `Baseline_MLP_TwoWindow` | 602 | 1.000 | 0.900 | 0.950 | 1.000 | 1.000 | 0.950 | -0.042 | 0.925 | 20/20 | 20/20 | Y |
| `Baseline_MLP_TwoWindow` | 603 | 1.000 | 0.900 | 0.975 | 1.000 | 1.000 | 0.650 | -0.008 | 0.938 | 20/20 | 20/20 | Y |
| `Baseline_MLP_TwoWindow` | 604 | 1.000 | 0.975 | 0.925 | 1.000 | 1.000 | 0.850 | -0.092 | 0.950 | 20/20 | 20/20 | Y |
| `Baseline_MLP_TwoWindow` | 605 | 1.000 | 0.825 | 1.000 | 1.000 | 1.000 | 0.825 | -0.025 | 0.912 | 20/20 | 20/20 | Y |
| `Baseline_GRU_MeanPool_Audited` | 601 | 0.975 | 0.975 | 1.000 | 0.975 | 0.975 | 0.500 | +0.025 | 0.988 | 20/20 | 20/20 | N |
| `Baseline_GRU_MeanPool_Audited` | 602 | 1.000 | 1.000 | 0.900 | 0.975 | 0.975 | 0.500 | -0.067 | 0.950 | 20/20 | 20/20 | Y |
| `Baseline_GRU_MeanPool_Audited` | 603 | 1.000 | 1.000 | 0.975 | 1.000 | 1.000 | 0.500 | -0.083 | 0.988 | 20/20 | 20/20 | Y |
| `Baseline_GRU_MeanPool_Audited` | 604 | 1.000 | 1.000 | 0.900 | 1.000 | 1.000 | 0.600 | -0.092 | 0.950 | 20/20 | 20/20 | Y |
| `Baseline_GRU_MeanPool_Audited` | 605 | 1.000 | 0.950 | 0.975 | 0.950 | 0.950 | 0.675 | +0.033 | 0.963 | 20/20 | 20/20 | N |
| `U0_FixedModulo_H0` | 601 | 1.000 | 1.000 | 0.900 | 0.950 | 0.950 | 0.875 | -0.017 | 0.950 | 20/20 | 20/20 | Y |
| `U0_FixedModulo_H0` | 602 | 1.000 | 0.975 | 0.875 | 0.850 | 0.850 | 0.350 | -0.025 | 0.925 | 20/20 | 40/20 | Y |
| `U0_FixedModulo_H0` | 603 | 1.000 | 0.975 | 0.825 | 0.950 | 0.950 | 0.400 | -0.067 | 0.900 | 20/20 | 20/20 | Y |
| `U0_FixedModulo_H0` | 604 | 1.000 | 0.975 | 0.850 | 0.900 | 0.900 | 0.525 | -0.075 | 0.912 | 20/20 | 40/20 | Y |
| `U0_FixedModulo_H0` | 605 | 0.975 | 0.950 | 0.950 | 0.900 | 0.900 | 0.475 | +0.033 | 0.950 | 20/20 | 20/20 | N |
| `U1_FixedK4_H1_BranchTie` | 601 | 1.000 | 0.900 | 0.950 | 0.975 | 0.975 | 0.675 | -0.008 | 0.925 | 20/20 | 20/20 | Y |
| `U1_FixedK4_H1_BranchTie` | 602 | 0.975 | 0.875 | 0.925 | 0.925 | 0.925 | 0.425 | +0.000 | 0.900 | 20/20 | 20/20 | N |
| `U1_FixedK4_H1_BranchTie` | 603 | 1.000 | 0.950 | 0.950 | 0.950 | 0.950 | 0.550 | -0.017 | 0.950 | 20/20 | 20/20 | N |
| `U1_FixedK4_H1_BranchTie` | 604 | 0.975 | 0.875 | 0.950 | 0.975 | 0.975 | 0.350 | -0.067 | 0.912 | 20/20 | 20/20 | Y |
| `U1_FixedK4_H1_BranchTie` | 605 | 1.000 | 0.925 | 0.975 | 0.975 | 0.975 | 0.425 | -0.058 | 0.950 | 20/20 | 20/20 | Y |
| `U2_FixedK4_H3_Shared` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 602 | 0.850 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 603 | 0.825 | 0.675 | 0.775 | 0.600 | 0.600 | 0.500 | +0.117 | 0.725 | 20/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 604 | 0.500 | 0.900 | 0.925 | 0.875 | 0.875 | 0.475 | +0.092 | 0.913 | 40/60 | 60/60 | N |
| `U2_FixedK4_H3_Shared` | 605 | 0.825 | 0.825 | 0.850 | 0.600 | 0.600 | 0.500 | +0.083 | 0.837 | 60/None | 60/None | N |
| `U3_FixedK4_H3_BranchConcat` | 601 | 0.950 | 0.825 | 0.925 | 0.825 | 0.825 | 0.925 | -0.042 | 0.875 | 20/20 | 20/20 | Y |
| `U3_FixedK4_H3_BranchConcat` | 602 | 0.950 | 0.775 | 0.900 | 0.975 | 0.975 | 0.800 | -0.067 | 0.838 | 40/40 | 40/40 | Y |
| `U3_FixedK4_H3_BranchConcat` | 603 | 0.925 | 0.900 | 0.850 | 0.750 | 0.750 | 0.850 | -0.075 | 0.875 | 20/20 | 40/None | Y |
| `U3_FixedK4_H3_BranchConcat` | 604 | 0.825 | 0.725 | 0.850 | 0.900 | 0.900 | 0.800 | -0.025 | 0.787 | 20/40 | 40/40 | Y |
| `U3_FixedK4_H3_BranchConcat` | 605 | 0.950 | 0.725 | 0.925 | 0.925 | 0.925 | 0.850 | +0.008 | 0.825 | 40/40 | 60/60 | N |
| `U4_FixedK4_H3_BranchSpecific` | 601 | 0.950 | 0.925 | 0.775 | 0.800 | 0.800 | 0.800 | -0.017 | 0.850 | 20/20 | None/20 | Y |
| `U4_FixedK4_H3_BranchSpecific` | 602 | 0.950 | 0.950 | 0.975 | 0.975 | 0.975 | 0.950 | +0.000 | 0.962 | 20/20 | 40/40 | N |
| `U4_FixedK4_H3_BranchSpecific` | 603 | 0.925 | 0.925 | 0.750 | 0.750 | 0.750 | 0.750 | +0.000 | 0.838 | 20/20 | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 604 | 0.825 | 0.850 | 0.925 | 0.900 | 0.900 | 0.900 | +0.017 | 0.887 | 40/40 | 40/40 | N |
| `U4_FixedK4_H3_BranchSpecific` | 605 | 0.950 | 0.950 | 0.950 | 0.925 | 0.925 | 0.925 | +0.008 | 0.950 | 40/40 | 60/60 | N |
| `U5_RandomK4_H3_BranchConcat` | 601 | 0.900 | 0.825 | 0.925 | 0.800 | 0.800 | 0.925 | -0.025 | 0.875 | 20/20 | 20/20 | Y |
| `U5_RandomK4_H3_BranchConcat` | 602 | 0.950 | 0.775 | 0.900 | 0.950 | 0.950 | 0.800 | -0.075 | 0.838 | 40/20 | 40/40 | Y |
| `U5_RandomK4_H3_BranchConcat` | 603 | 0.925 | 0.900 | 0.850 | 0.800 | 0.800 | 0.850 | -0.100 | 0.875 | 20/20 | 40/20 | Y |
| `U5_RandomK4_H3_BranchConcat` | 604 | 0.825 | 0.750 | 0.800 | 0.900 | 0.900 | 0.800 | -0.042 | 0.775 | 20/40 | 40/40 | Y |
| `U5_RandomK4_H3_BranchConcat` | 605 | 0.950 | 0.725 | 0.950 | 0.950 | 0.950 | 0.850 | +0.008 | 0.837 | 40/40 | 60/60 | N |
| `U6_LearnedK4_H3_BranchSpecific` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 602 | 1.000 | 0.875 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.688 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 603 | 1.000 | 0.825 | 0.500 | 0.500 | 0.500 | 0.500 | -0.092 | 0.662 | None/None | None/None | Y |
| `U6_LearnedK4_H3_BranchSpecific` | 604 | 0.800 | 0.500 | 0.500 | 0.875 | 0.875 | 0.500 | -0.125 | 0.500 | None/60 | None/60 | Y |
| `U6_LearnedK4_H3_BranchSpecific` | 605 | 0.825 | 0.500 | 0.600 | 1.000 | 1.000 | 0.500 | -0.133 | 0.550 | None/60 | None/60 | Y |

## Pair Summary: `P3_TemporalSequence_OrderTransfer` (Dev Seeds 601-605, Mean +/- SD)

### Transfer, Retention, and Learning-Curve Metrics

| Model | Stored Params | Func DoF | A0 (Before B) | A1 (After B) | B (A->B) | B (Scratch) | B (Reset) | B (Frozen) | Delta B_final | Delta AULC | Delta vs Reset | E_70 (A->B / Sc) | E_80 (A->B / Sc) | Joint | NegT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `Baseline_Linear_Count_8p` | 8 | 4 | 0.4550 +/- 0.0694 | 0.5050 +/- 0.0209 | 0.4650 +/- 0.0285 | 0.5050 +/- 0.0837 | 0.5050 +/- 0.0837 | 0.4650 +/- 0.0285 | -0.0400 +/- 0.0783 | -0.0100 +/- 0.0522 | -0.0100 +/- 0.0522 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.4850 +/- 0.0105 | 2/5 |
| `Baseline_Linear_TwoWindow_16p` | 16 | 8 | 0.9800 +/- 0.0274 | 0.9800 +/- 0.0326 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9900 +/- 0.0163 | 0/5 |
| `Baseline_MLP_TwoWindow` | 90 | 81 | 0.9800 +/- 0.0274 | 0.9850 +/- 0.0224 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 0.9500 +/- 0.0866 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 5/5 (mean 20.0) / 5/5 (mean 20.0) | 0.9925 +/- 0.0112 | 0/5 |
| `Baseline_GRU_MeanPool_Audited` | 354 | 345 | 0.8550 +/- 0.0447 | 0.8150 +/- 0.0675 | 0.9550 +/- 0.0411 | 0.9650 +/- 0.0285 | 0.9650 +/- 0.0285 | 0.7550 +/- 0.1708 | -0.0100 +/- 0.0285 | +0.0567 +/- 0.0789 | +0.0567 +/- 0.0789 | 5/5 (mean 20.0) / 5/5 (mean 24.0) | 5/5 (mean 20.0) / 5/5 (mean 28.0) | 0.8850 +/- 0.0511 | 2/5 |
| `U0_FixedModulo_H0` | 8 | 8 | 0.4450 +/- 0.0855 | 0.4250 +/- 0.1250 | 0.3800 +/- 0.0716 | 0.4800 +/- 0.0209 | 0.4800 +/- 0.0209 | 0.4700 +/- 0.1022 | -0.1000 +/- 0.0586 | -0.0350 +/- 0.0602 | -0.0350 +/- 0.0602 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.4025 +/- 0.0912 | 4/5 |
| `U1_FixedK4_H1_BranchTie` | 8 | 8 | 0.4800 +/- 0.1780 | 0.4600 +/- 0.1154 | 0.4850 +/- 0.1069 | 0.5050 +/- 0.0647 | 0.5050 +/- 0.0647 | 0.5000 +/- 0.0884 | -0.0200 +/- 0.0447 | -0.0300 +/- 0.0398 | -0.0300 +/- 0.0398 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.4725 +/- 0.0998 | 5/5 |
| `U2_FixedK4_H3_Shared` | 18 | 13 | 0.4950 +/- 0.0112 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | -0.0050 +/- 0.0112 | -0.0050 +/- 0.0112 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 1/5 |
| `U3_FixedK4_H3_BranchConcat` | 42 | 25 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | -0.0017 +/- 0.0037 | -0.0017 +/- 0.0037 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |
| `U4_FixedK4_H3_BranchSpecific` | 76 | 42 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |
| `U5_RandomK4_H3_BranchConcat` | 42 | 25 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | -0.0033 +/- 0.0075 | -0.0033 +/- 0.0075 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |
| `U6_LearnedK4_H3_BranchSpecific` | 116 | 78 | 0.5100 +/- 0.0224 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.5000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | +0.0000 +/- 0.0000 | 0/5 (censored) / 0/5 (censored) | 0/5 (censored) / 0/5 (censored) | 0.5000 +/- 0.0000 | 0/5 |

### Context Inference & Routing Utilization (UAN Candidates)

| Candidate | Acc A Oracle | Acc B Oracle | Acc A Inferred | Acc B Inferred | CtxID A | CtxID B | Acc Unknown | Acc Transition | CtxID Trans | Route Entropy | Route L1 (A->B) | Route L1 (Init) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `U0_FixedModulo_H0` | 0.4250 | 0.3800 | 0.4250 | 0.3800 | 0.8500 | 0.9050 | 0.5000 | 0.3867 | 0.6667 | 0.0000 | 0.0000 | 0.0000 |
| `U1_FixedK4_H1_BranchTie` | 0.4600 | 0.4850 | 0.4600 | 0.4850 | 0.8500 | 0.9050 | 0.5300 | 0.5133 | 0.6667 | 0.0000 | 0.0000 | 0.0000 |
| `U2_FixedK4_H3_Shared` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.8500 | 0.9050 | 0.4800 | 0.4867 | 0.6667 | 0.0000 | 0.0000 | 0.0000 |
| `U3_FixedK4_H3_BranchConcat` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.8500 | 0.9050 | 0.5000 | 0.5000 | 0.6667 | 0.0000 | 0.0000 | 0.0000 |
| `U4_FixedK4_H3_BranchSpecific` | 0.5000 | 0.5000 | 0.5050 | 0.5000 | 0.8500 | 0.9050 | 0.5000 | 0.5000 | 0.6667 | 0.0000 | 0.0000 | 0.0000 |
| `U5_RandomK4_H3_BranchConcat` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.8500 | 0.9050 | 0.5000 | 0.5000 | 0.6667 | 0.0000 | 0.0000 | 0.0000 |
| `U6_LearnedK4_H3_BranchSpecific` | 0.5000 | 0.5000 | 0.5050 | 0.5000 | 0.8500 | 0.9050 | 0.5000 | 0.5000 | 0.6667 | 1.3863 | 0.0002 | 0.0003 |

### Per-Seed Breakdown (Seeds 601-605)

| Model | Seed | A0 | A1 | B_ab | B_sc | B_rst | B_frz | dAULC | Joint | E70_ab/sc | E80_ab/sc | NegT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `Baseline_Linear_Count_8p` | 601 | 0.425 | 0.475 | 0.500 | 0.500 | 0.500 | 0.500 | +0.033 | 0.487 | None/None | None/None | N |
| `Baseline_Linear_Count_8p` | 602 | 0.575 | 0.525 | 0.425 | 0.400 | 0.400 | 0.425 | +0.025 | 0.475 | None/None | None/None | N |
| `Baseline_Linear_Count_8p` | 603 | 0.425 | 0.500 | 0.475 | 0.450 | 0.450 | 0.475 | +0.025 | 0.487 | None/None | None/None | N |
| `Baseline_Linear_Count_8p` | 604 | 0.450 | 0.525 | 0.475 | 0.600 | 0.600 | 0.475 | -0.075 | 0.500 | None/None | None/None | Y |
| `Baseline_Linear_Count_8p` | 605 | 0.400 | 0.500 | 0.450 | 0.575 | 0.575 | 0.450 | -0.058 | 0.475 | None/None | None/None | Y |
| `Baseline_Linear_TwoWindow_16p` | 601 | 0.950 | 0.925 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 0.963 | 20/20 | 20/20 | N |
| `Baseline_Linear_TwoWindow_16p` | 602 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 1.000 | 20/20 | 20/20 | N |
| `Baseline_Linear_TwoWindow_16p` | 603 | 0.950 | 0.975 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 0.988 | 20/20 | 20/20 | N |
| `Baseline_Linear_TwoWindow_16p` | 604 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 1.000 | 20/20 | 20/20 | N |
| `Baseline_Linear_TwoWindow_16p` | 605 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 1.000 | 20/20 | 20/20 | N |
| `Baseline_MLP_TwoWindow` | 601 | 0.950 | 0.950 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 0.975 | 20/20 | 20/20 | N |
| `Baseline_MLP_TwoWindow` | 602 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | +0.000 | 1.000 | 20/20 | 20/20 | N |
| `Baseline_MLP_TwoWindow` | 603 | 0.950 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 1.000 | 20/20 | 20/20 | N |
| `Baseline_MLP_TwoWindow` | 604 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | 1.000 | 20/20 | 20/20 | N |
| `Baseline_MLP_TwoWindow` | 605 | 1.000 | 0.975 | 1.000 | 1.000 | 1.000 | 0.800 | +0.000 | 0.988 | 20/20 | 20/20 | N |
| `Baseline_GRU_MeanPool_Audited` | 601 | 0.850 | 0.875 | 0.975 | 0.975 | 0.975 | 0.725 | +0.167 | 0.925 | 20/40 | 20/60 | N |
| `Baseline_GRU_MeanPool_Audited` | 602 | 0.925 | 0.900 | 1.000 | 1.000 | 1.000 | 0.475 | +0.108 | 0.950 | 20/20 | 20/20 | N |
| `Baseline_GRU_MeanPool_Audited` | 603 | 0.850 | 0.750 | 0.925 | 0.975 | 0.975 | 0.900 | -0.017 | 0.838 | 20/20 | 20/20 | Y |
| `Baseline_GRU_MeanPool_Audited` | 604 | 0.800 | 0.775 | 0.900 | 0.925 | 0.925 | 0.800 | -0.008 | 0.837 | 20/20 | 20/20 | Y |
| `Baseline_GRU_MeanPool_Audited` | 605 | 0.850 | 0.775 | 0.975 | 0.950 | 0.950 | 0.875 | +0.033 | 0.875 | 20/20 | 20/20 | N |
| `U0_FixedModulo_H0` | 601 | 0.300 | 0.250 | 0.325 | 0.450 | 0.450 | 0.325 | +0.000 | 0.287 | None/None | None/None | Y |
| `U0_FixedModulo_H0` | 602 | 0.475 | 0.525 | 0.500 | 0.500 | 0.500 | 0.450 | +0.050 | 0.512 | None/None | None/None | N |
| `U0_FixedModulo_H0` | 603 | 0.475 | 0.450 | 0.375 | 0.500 | 0.500 | 0.525 | -0.050 | 0.412 | None/None | None/None | Y |
| `U0_FixedModulo_H0` | 604 | 0.525 | 0.550 | 0.375 | 0.475 | 0.475 | 0.450 | -0.075 | 0.463 | None/None | None/None | Y |
| `U0_FixedModulo_H0` | 605 | 0.450 | 0.350 | 0.325 | 0.475 | 0.475 | 0.600 | -0.100 | 0.338 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 601 | 0.250 | 0.375 | 0.325 | 0.400 | 0.400 | 0.500 | -0.075 | 0.350 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 602 | 0.600 | 0.300 | 0.475 | 0.500 | 0.500 | 0.550 | +0.033 | 0.387 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 603 | 0.700 | 0.550 | 0.500 | 0.525 | 0.525 | 0.575 | -0.042 | 0.525 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 604 | 0.475 | 0.550 | 0.625 | 0.575 | 0.575 | 0.350 | -0.042 | 0.588 | None/None | None/None | Y |
| `U1_FixedK4_H1_BranchTie` | 605 | 0.375 | 0.525 | 0.500 | 0.525 | 0.525 | 0.525 | -0.025 | 0.512 | None/None | None/None | Y |
| `U2_FixedK4_H3_Shared` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 602 | 0.475 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.025 | 0.500 | None/None | None/None | Y |
| `U2_FixedK4_H3_Shared` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U2_FixedK4_H3_Shared` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.008 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U3_FixedK4_H3_BranchConcat` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U4_FixedK4_H3_BranchSpecific` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.017 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 604 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U5_RandomK4_H3_BranchConcat` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 601 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 602 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 603 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 604 | 0.550 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |
| `U6_LearnedK4_H3_BranchSpecific` | 605 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | +0.000 | 0.500 | None/None | None/None | N |

## Accounting & Runtime Summary (Procedures Reported Separately)

| Model | Procedure & Precision | Stored Params | Func DoF | Directed Edges | Compartments | Extra State | Mean Wall/Seed (s) | Mean Inference (ms/trial) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_Linear_Count_8p` | `50_epoch_fullbatch_adam_float32` (`cpu_float32`) | 8 | 4 | 8 | 0 | 0 | 0.17 | 0.0015 |
| `Baseline_Linear_TwoWindow_16p` | `50_epoch_fullbatch_adam_float32` (`cpu_float32`) | 16 | 8 | 16 | 0 | 0 | 0.12 | 0.0015 |
| `Baseline_MLP_TwoWindow` | `50_epoch_fullbatch_adam_float32` (`cpu_float32`) | 90 | 81 | 90 | 0 | 0 | 0.21 | 0.0025 |
| `Baseline_GRU_MeanPool_Audited` | `50_epoch_fullbatch_adam_float32` (`cpu_float32`) | 354 | 345 | 354 | 0 | 0 | 1.55 | 0.0180 |
| `U0_FixedModulo_H0` | `one_pass_online_float64_batched` (`cuda_float64`) | 8 | 8 | 8 | 12 | 32 | 37.76 | 4.0447 |
| `U1_FixedK4_H1_BranchTie` | `one_pass_online_float64_batched` (`cuda_float64`) | 8 | 8 | 8 | 16 | 32 | 35.84 | 5.1376 |
| `U2_FixedK4_H3_Shared` | `one_pass_online_float64_batched` (`cuda_float64`) | 18 | 13 | 8 | 16 | 32 | 34.73 | 4.8439 |
| `U3_FixedK4_H3_BranchConcat` | `one_pass_online_float64_batched` (`cuda_float64`) | 42 | 25 | 8 | 16 | 32 | 34.73 | 5.3281 |
| `U4_FixedK4_H3_BranchSpecific` | `one_pass_online_float64_batched` (`cuda_float64`) | 76 | 42 | 8 | 16 | 32 | 36.80 | 5.0309 |
| `U5_RandomK4_H3_BranchConcat` | `one_pass_online_float64_batched` (`cuda_float64`) | 42 | 25 | 8 | 16 | 32 | 25.03 | 3.8827 |
| `U6_LearnedK4_H3_BranchSpecific` | `one_pass_online_float64_batched` (`cuda_float64`) | 116 | 78 | 32 | 16 | 48 | 34.76 | 4.9447 |

## Cross-Pair UAN Aggregate & Pareto Front (Section 13B)

| Candidate | Stored Params | Func DoF | Extra State | Mean B_ab | Mean Delta AULC | Mean Delta B | Mean A1 | Mean Joint | Mean Ctx Inferred | Total NegT (/15) | Pareto (Cross-Pair) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `U0_FixedModulo_H0` | 8 | 8 | 32 | 0.5850 | -0.0211 | -0.0500 | 0.6217 | 0.6033 | 0.6033 | 11 | no |
| `U1_FixedK4_H1_BranchTie` | 8 | 8 | 32 | 0.6417 | -0.0189 | +0.0133 | 0.6267 | 0.6342 | 0.6342 | 10 | YES |
| `U2_FixedK4_H3_Shared` | 18 | 13 | 32 | 0.5700 | +0.0189 | +0.0317 | 0.5600 | 0.5650 | 0.5650 | 1 | YES |
| `U3_FixedK4_H3_BranchConcat` | 42 | 25 | 32 | 0.6300 | -0.0117 | +0.0050 | 0.5967 | 0.6133 | 0.6133 | 4 | YES |
| `U4_FixedK4_H3_BranchSpecific` | 76 | 42 | 32 | 0.6250 | +0.0011 | +0.0017 | 0.6583 | 0.6417 | 0.6117 | 1 | YES |
| `U5_RandomK4_H3_BranchConcat` | 42 | 25 | 32 | 0.6283 | -0.0139 | +0.0017 | 0.5983 | 0.6133 | 0.6133 | 4 | no |
| `U6_LearnedK4_H3_BranchSpecific` | 116 | 78 | 48 | 0.5067 | -0.0233 | -0.0517 | 0.5433 | 0.5250 | 0.5092 | 3 | no |

Per-pair Pareto fronts:
- `P1_NonlinearXOR_TemporalShift`: `U0_FixedModulo_H0`, `U1_FixedK4_H1_BranchTie`, `U2_FixedK4_H3_Shared`, `U4_FixedK4_H3_BranchSpecific`, `U5_RandomK4_H3_BranchConcat`, `U6_LearnedK4_H3_BranchSpecific`
- `P2_Cap7_PartialConflict_Reuse`: `U1_FixedK4_H1_BranchTie`, `U2_FixedK4_H3_Shared`, `U4_FixedK4_H3_BranchSpecific`
- `P3_TemporalSequence_OrderTransfer`: `U1_FixedK4_H1_BranchTie`, `U2_FixedK4_H3_Shared`, `U3_FixedK4_H3_BranchConcat`, `U4_FixedK4_H3_BranchSpecific`

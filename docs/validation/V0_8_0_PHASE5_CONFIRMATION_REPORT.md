# v0.8.0 Phase 5 Confirmation Report (Seeds 701..710 — Frozen Protocol & Amendment)

- **Scope:** Confirmation campaign across all **10 locked confirmation seeds `701..710`** (420 records: 14 models × 3 pairs × 10 seeds), executed strictly after freezing `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` and `V0_8_0_PHASE5_CONFIRMATION_MANIFEST.json` (commit `8eaddca`, CI `52525243242` green).
- **Frozen Protocol SHA-256:** `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d` (`V0_8_0_PHASE5_TRANSFER_PROTOCOL.md`, unmodified; original nine Phase 5 questions preserved word for word)
- **Frozen Acceptance Amendment SHA-256:** `2c7473129fa0985597c5c6433d69233d859e9082af7d3e378086a14914b50221` (`V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md`)
- **Frozen Gate Evaluator SHA-256:** `8f243db9c823d0d83bbd8321a6ae7d77dee17e8a13cc9f6abb68ef721183f444` (`scripts/evaluate_v080_phase5_confirmation.py`, commit `cd4df28`, CI `52528634874` green)
- **Transparency Note on Gate Evaluator:** `scripts/evaluate_v080_phase5_confirmation.py` was executed once as a read-only preview on the completed `R4` and conventional-baseline records just prior to its freeze commit `cd4df28`; those numbers were not used to alter any rule or threshold, and the evaluator script remained byte-identical afterward.
- **Precision Policy Followed:** Entire confirmation campaign executed on batched `cuda_float64` (UAN) with 4/4 sampled `cpu_float64` reference parity checks (**all exact `0.000e+00`**) and `cpu_float32` for preregistered conventional baselines. No mixed precision used; mixed-precision audit remains deferred until after Phase 5.
- **Ledger Decision:** **`Refine`** — G3 (P1 dendritic XOR), G4 (U6 learned routing + strong P3 forward transfer), and G5 (numerical/hygiene) **PASS**, while G1 (P2 `R4`) and G2 (P3 `R4`) **PASS all 5 capability/retention/frozen-shared floors** but **FAIL the newly added forward-transfer `ΔAULC` gate**. No confirmation threshold was relaxed or retuned.

---

## 1. Independent Frozen Gate Verdicts (G1–G5)

| Gate | Target | Verdict | Exact Check Breakdown |
|---|---|---|---|
| **G1_P2_R4** | P2 (`R4_U4_BranchSpecific_2W`) | **FAIL** | `joint_ge_0.930`: ✓, `b_ab_ge_0.930`: ✓, `forgetting_le_0.030`: ✓, `neg_transfer_le_3_of_10`: ✓, `b_frozen_shared_ge_0.850`: ✓, `forward_transfer_mean_gt_0`: ✗, `forward_transfer_pos_ge_7_of_10`: ✗ |
| **G2_P3_R4** | P3 (`R4_U4_BranchSpecific_2W`) | **FAIL** | `joint_ge_0.900`: ✓, `a0_ge_0.880`: ✓, `b_ab_ge_0.920`: ✓, `forgetting_le_0.050`: ✓, `b_frozen_shared_ge_0.850`: ✓, `forward_transfer_mean_gt_0`: ✗, `forward_transfer_pos_ge_7_of_10`: ✗ |
| **G3_P1_R2C** | P1 Task A (`R2C_K2_GidonDCaAP_2W`) | **PASS** | `a0_ge_0.700`: ✓ |
| **G4_U6_Exploratory** | P2 & P3 (`R3E_U6_Combined_DCaAP_2W`, exploratory) | **PASS** | `p2_entropy_le_1.20`: ✓, `p3_entropy_le_1.20`: ✓, `p2_l1_shift_ge_0.04`: ✓, `p3_l1_shift_ge_0.04`: ✓, `p2_joint_ge_0.880`: ✓, `p3_delta_aulc_ge_0.030`: ✓ |
| **G5_Hygiene_Numeric** | All 420 records + 4/4 CPU ref + 21/21 default parity | **PASS** | `zero_nans`: ✓, `cpu_ref_checked`: ✓, `cpu_ref_max_diff_le_1e12`: ✓ |

### Key Scientific Interpretation (Capability vs Forward Transfer vs Architecture Comparison)
1. **G1 (P2, `R4_U4_BranchSpecific_2W`) — FAIL on forward transfer ONLY (5/7 pass):** `R4` passed every capability, retention, and frozen-shared floor (`Joint = 0.981 >= 0.930`, `B_ab = 0.970 >= 0.930`, `Forgetting = -0.017 <= 0.030`, `neg_transfer = 3/10 <= 3/10`, `B_frozen_shared = 0.972 >= 0.850`) and **exceeded every conventional baseline on P2 Joint** (`GRU 0.969`, `MLP 0.959`, `Linear_8p 0.959`, `Linear_2W 0.956`) with fewer negative-transfer seeds than any baseline (`3/10` vs `4/10..8/10`). However, it failed the frozen forward-transfer gate (`ΔAULC = -0.0058`, 95% CI `[-0.0125, +0.0008]`, `3/10` positive). Notably, **zero conventional baselines achieved positive forward transfer on P2 either** (`GRU -0.0300`, `MLP -0.0225`, `Linear_8p -0.0108`, `Linear_2W -0.0358`), and `R4` had the least negative `ΔAULC` of any model on P2.
2. **G2 (P3, `R4_U4_BranchSpecific_2W`) — FAIL on forward transfer ONLY (5/7 pass):** `R4` passed all 5 capability/retention/frozen-shared floors (`Joint = 0.970 >= 0.900`, `A0 = 0.943 >= 0.880`, `B_ab = 0.992 >= 0.920`, `Forgetting = -0.005 <= 0.050`, `B_frozen_shared = 0.992 >= 0.850`). Compared against baselines, `R4` outperformed `GRU` (`0.912`) with 6× fewer DoF (`58` vs `345`), but trailed `Linear_2W` (`0.990`) and `MLP` (`0.993`) — so this is strictly a **demonstrated UAN capability**, NOT architectural superiority. Like `Linear_2W` (`ΔAULC = -0.0017`, `0/10` pos) and `MLP` (`-0.0008`, `0/10` pos), `R4` reached Task B ceiling immediately from scratch (`B_sc = 0.990`) and therefore failed the forward-transfer gate (`ΔAULC = -0.0100`, 95% CI `[-0.0175, -0.0025]`, `0/10` pos).
3. **G3 (P1, `R2C_K2_GidonDCaAP_2W`) — PASS:** Native coincidence-dependent `gidon_dcaap` dendritic XOR under a linear readout achieved **`A0 = 0.713 >= 0.700`** across the 10 locked seeds (vs `Linear_8p 0.563` and `Linear_2W 0.520`; below `MLP 0.920` and `GRU 0.740`). **P1 Task B (temporally shifted XOR)** remains an **open architectural limit** (diagnostic `B_ab = 0.555`, `B_sc = 0.537`, `ΔAULC = +0.0242`, `6/10` pos vs `MLP 0.832` and `GRU 0.732`), deferred to a future phase.
4. **G4 (Exploratory Learned Routing, `R3E_U6_Combined_DCaAP_2W`) — FULL 6/6 PASS:** Achieved balanced routing specialization (`H = 1.00` on P2, `0.96` on P3 vs uniform `1.386`; `ΔL1 = 0.083` on P2, `0.098` on P3), `P2 Joint = 0.912 >= 0.880`, and **strong, statistically clear positive forward transfer on P3 (`ΔAULC = +0.1167`, 95% CI `[+0.0608, +0.1742]`, `9/10` positive seeds)** — nearly **3× higher** than `GRU` (`+0.0425`, `9/10` pos). **Frozen vs Adaptive Diagnostic:** Freezing shared routing + synaptic weights dropped `R3E_U6` to `B_frozen_shared = 0.670` (P2) and `0.685` (P3), compared to adaptive `B_ab = 0.958` (P2) and `0.940` (P3) — confirming that `U6` relies on adaptive routing during Task B.
5. **G5 (Numerical & Preservation Hygiene) — PASS:** `0` NaNs/Infs across 420 records; `4/4` sampled `cpu_float64` vs `cuda_float64` confirmation checks exact `0.000e+00`; `21/21` default-path `U0..U6` parity exact `0.0`.

---

## 2. Complete Head-to-Head Confirmation Tables (All 14 Models × 3 Pairs, Seeds 701..710)

### P1: Nonlinear XOR + Temporal Shift

| Model | Params / DoF | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC (95% Bootstrap CI) | Pos | NegTr | H / ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `R4_U4_BranchSpecific_2W` | 108 / 58 | 0.555 | 0.535 | +0.020 | 0.495 | 0.495 | 0.495 | **0.515** | -0.0083 `[-0.0250, +0.0075]` | 4/10 | 4/10 | 0.00 / 0.000 |
| `R2C_K2_GidonDCaAP_2W` | 42 / 25 | 0.713 | 0.580 | +0.133 | 0.555 | 0.537 | 0.573 | **0.568** | +0.0242 `[-0.0150, +0.0583]` | 6/10 | 4/10 | 0.00 / 0.000 |
| `R3E_U6_Combined_DCaAP_2W` | 148 / 94 | 0.525 | 0.495 | +0.030 | 0.542 | 0.485 | 0.505 | **0.519** | -0.0025 `[-0.0392, +0.0383]` | 5/10 | 5/10 | 1.22 / 0.041 |
| `Baseline_Linear_Count_8p` | 8 / 4 | 0.563 | 0.535 | +0.028 | 0.487 | 0.480 | 0.487 | **0.511** | -0.0092 `[-0.0367, +0.0167]` | 4/10 | 4/10 | 0.00 / 0.000 |
| `Baseline_Linear_TwoWindow_16p` | 16 / 8 | 0.520 | 0.492 | +0.028 | 0.482 | 0.457 | 0.482 | **0.487** | +0.0158 `[-0.0133, +0.0433]` | 7/10 | 3/10 | 0.00 / 0.000 |
| `Baseline_MLP_TwoWindow` | 90 / 81 | 0.920 | 0.773 | +0.148 | 0.832 | 0.782 | 0.710 | **0.803** | +0.0383 `[-0.0117, +0.0892]` | 6/10 | 3/10 | 0.00 / 0.000 |
| `Baseline_GRU_MeanPool_Audited` | 354 / 345 | 0.740 | 0.835 | -0.095 | 0.732 | 0.577 | 0.623 | **0.784** | +0.1208 `[+0.0758, +0.1642]` | 9/10 | 1/10 | 0.00 / 0.000 |
| `U0_FixedModulo_H0` | 8 / 8 | 0.505 | 0.552 | -0.048 | 0.515 | 0.512 | 0.497 | **0.534** | +0.0000 `[-0.0225, +0.0217]` | 6/10 | 6/10 | 0.00 / 0.000 |
| `U1_FixedK4_H1_BranchTie` | 8 / 8 | 0.455 | 0.522 | -0.068 | 0.497 | 0.560 | 0.525 | **0.510** | -0.0217 `[-0.0458, +0.0042]` | 3/10 | 9/10 | 0.00 / 0.000 |
| `U2_FixedK4_H3_Shared` | 18 / 13 | 0.500 | 0.500 | +0.000 | 0.502 | 0.500 | 0.500 | **0.501** | +0.0008 `[+0.0000, +0.0025]` | 1/10 | 0/10 | 0.00 / 0.000 |
| `U3_FixedK4_H3_BranchConcat` | 42 / 25 | 0.505 | 0.492 | +0.012 | 0.495 | 0.502 | 0.495 | **0.494** | +0.0025 `[-0.0042, +0.0100]` | 2/10 | 3/10 | 0.00 / 0.000 |
| `U4_FixedK4_H3_BranchSpecific` | 76 / 42 | 0.505 | 0.512 | -0.008 | 0.502 | 0.500 | 0.505 | **0.507** | +0.0033 `[+0.0000, +0.0083]` | 2/10 | 0/10 | 0.00 / 0.000 |
| `U5_RandomK4_H3_BranchConcat` | 42 / 25 | 0.510 | 0.497 | +0.013 | 0.495 | 0.500 | 0.495 | **0.496** | +0.0042 `[-0.0017, +0.0117]` | 2/10 | 2/10 | 0.00 / 0.000 |
| `U6_LearnedK4_H3_BranchSpecific` | 116 / 78 | 0.500 | 0.500 | +0.000 | 0.500 | 0.500 | 0.500 | **0.500** | -0.0042 `[-0.0125, +0.0000]` | 0/10 | 1/10 | 1.39 / 0.000 |

### P2: Cap 7 Partial-Conflict Reuse

| Model | Params / DoF | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC (95% Bootstrap CI) | Pos | NegTr | H / ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `R4_U4_BranchSpecific_2W` | 108 / 58 | 0.975 | 0.992 | -0.017 | 0.970 | 0.975 | 0.972 | **0.981** | -0.0058 `[-0.0125, +0.0008]` | 3/10 | 3/10 | 0.00 / 0.000 |
| `R2C_K2_GidonDCaAP_2W` | 42 / 25 | 0.983 | 0.902 | +0.080 | 0.925 | 0.955 | 0.870 | **0.914** | -0.0667 `[-0.0942, -0.0425]` | 0/10 | 9/10 | 0.00 / 0.000 |
| `R3E_U6_Combined_DCaAP_2W` | 148 / 94 | 0.938 | 0.868 | +0.070 | 0.958 | 0.973 | 0.670 | **0.912** | -0.0092 `[-0.0525, +0.0333]` | 5/10 | 7/10 | 1.00 / 0.083 |
| `Baseline_Linear_Count_8p` | 8 / 4 | 0.998 | 0.943 | +0.055 | 0.975 | 0.985 | 0.975 | **0.959** | -0.0108 `[-0.0250, +0.0025]` | 2/10 | 4/10 | 0.00 / 0.000 |
| `Baseline_Linear_TwoWindow_16p` | 16 / 8 | 0.998 | 0.955 | +0.043 | 0.958 | 0.990 | 0.958 | **0.956** | -0.0358 `[-0.0583, -0.0167]` | 1/10 | 8/10 | 0.00 / 0.000 |
| `Baseline_MLP_TwoWindow` | 90 / 81 | 0.995 | 0.945 | +0.050 | 0.973 | 0.993 | 0.852 | **0.959** | -0.0225 `[-0.0483, -0.0025]` | 3/10 | 5/10 | 0.00 / 0.000 |
| `Baseline_GRU_MeanPool_Audited` | 354 / 345 | 0.985 | 0.990 | -0.005 | 0.948 | 0.968 | 0.512 | **0.969** | -0.0300 `[-0.0517, -0.0075]` | 2/10 | 6/10 | 0.00 / 0.000 |
| `U0_FixedModulo_H0` | 8 / 8 | 0.985 | 0.978 | +0.007 | 0.843 | 0.915 | 0.453 | **0.910** | -0.0808 `[-0.1092, -0.0508]` | 1/10 | 10/10 | 0.00 / 0.000 |
| `U1_FixedK4_H1_BranchTie` | 8 / 8 | 0.978 | 0.917 | +0.060 | 0.953 | 0.953 | 0.417 | **0.935** | -0.0350 `[-0.0567, -0.0117]` | 2/10 | 6/10 | 0.00 / 0.000 |
| `U2_FixedK4_H3_Shared` | 18 / 13 | 0.557 | 0.693 | -0.135 | 0.703 | 0.605 | 0.522 | **0.698** | +0.0442 `[+0.0117, +0.0817]` | 6/10 | 2/10 | 0.00 / 0.000 |
| `U3_FixedK4_H3_BranchConcat` | 42 / 25 | 0.935 | 0.815 | +0.120 | 0.882 | 0.922 | 0.858 | **0.849** | -0.0067 `[-0.0458, +0.0342]` | 6/10 | 6/10 | 0.00 / 0.000 |
| `U4_FixedK4_H3_BranchSpecific` | 76 / 42 | 0.935 | 0.927 | +0.007 | 0.922 | 0.922 | 0.912 | **0.925** | -0.0017 `[-0.0092, +0.0050]` | 4/10 | 2/10 | 0.00 / 0.000 |
| `U5_RandomK4_H3_BranchConcat` | 42 / 25 | 0.935 | 0.807 | +0.127 | 0.890 | 0.922 | 0.858 | **0.849** | -0.0117 `[-0.0475, +0.0275]` | 5/10 | 7/10 | 0.00 / 0.000 |
| `U6_LearnedK4_H3_BranchSpecific` | 116 / 78 | 0.682 | 0.583 | +0.100 | 0.580 | 0.637 | 0.500 | **0.581** | -0.0242 `[-0.0617, +0.0050]` | 1/10 | 5/10 | 1.39 / 0.000 |

### P3: Temporal Sequence Order Transfer

| Model | Params / DoF | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC (95% Bootstrap CI) | Pos | NegTr | H / ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `R4_U4_BranchSpecific_2W` | 108 / 58 | 0.943 | 0.948 | -0.005 | 0.992 | 0.990 | 0.992 | **0.970** | -0.0100 `[-0.0175, -0.0025]` | 0/10 | 3/10 | 0.00 / 0.000 |
| `R2C_K2_GidonDCaAP_2W` | 42 / 25 | 0.787 | 0.777 | +0.010 | 0.985 | 0.963 | 0.980 | **0.881** | +0.0142 `[-0.0050, +0.0342]` | 5/10 | 1/10 | 0.00 / 0.000 |
| `R3E_U6_Combined_DCaAP_2W` | 148 / 94 | 0.660 | 0.583 | +0.077 | 0.940 | 0.895 | 0.685 | **0.761** | +0.1167 `[+0.0608, +0.1742]` | 9/10 | 3/10 | 0.96 / 0.098 |
| `Baseline_Linear_Count_8p` | 8 / 4 | 0.475 | 0.492 | -0.018 | 0.500 | 0.495 | 0.500 | **0.496** | +0.0075 `[-0.0192, +0.0417]` | 3/10 | 6/10 | 0.00 / 0.000 |
| `Baseline_Linear_TwoWindow_16p` | 16 / 8 | 0.985 | 0.983 | +0.002 | 0.998 | 1.000 | 0.998 | **0.990** | -0.0017 `[-0.0042, +0.0000]` | 0/10 | 1/10 | 0.00 / 0.000 |
| `Baseline_MLP_TwoWindow` | 90 / 81 | 0.993 | 0.985 | +0.007 | 1.000 | 1.000 | 0.988 | **0.993** | -0.0008 `[-0.0025, +0.0000]` | 0/10 | 0/10 | 0.00 / 0.000 |
| `Baseline_GRU_MeanPool_Audited` | 354 / 345 | 0.827 | 0.865 | -0.037 | 0.960 | 0.948 | 0.780 | **0.912** | +0.0425 `[+0.0150, +0.0733]` | 9/10 | 4/10 | 0.00 / 0.000 |
| `U0_FixedModulo_H0` | 8 / 8 | 0.473 | 0.490 | -0.017 | 0.458 | 0.463 | 0.482 | **0.474** | -0.0267 `[-0.0850, +0.0233]` | 4/10 | 6/10 | 0.00 / 0.000 |
| `U1_FixedK4_H1_BranchTie` | 8 / 8 | 0.550 | 0.492 | +0.058 | 0.500 | 0.508 | 0.497 | **0.496** | +0.0075 `[-0.0200, +0.0350]` | 6/10 | 4/10 | 0.00 / 0.000 |
| `U2_FixedK4_H3_Shared` | 18 / 13 | 0.490 | 0.492 | -0.002 | 0.500 | 0.500 | 0.497 | **0.496** | +0.0000 `[-0.0025, +0.0025]` | 1/10 | 0/10 | 0.00 / 0.000 |
| `U3_FixedK4_H3_BranchConcat` | 42 / 25 | 0.495 | 0.495 | +0.000 | 0.500 | 0.500 | 0.500 | **0.497** | +0.0008 `[+0.0000, +0.0025]` | 1/10 | 0/10 | 0.00 / 0.000 |
| `U4_FixedK4_H3_BranchSpecific` | 76 / 42 | 0.495 | 0.500 | -0.005 | 0.500 | 0.500 | 0.500 | **0.500** | +0.0000 `[+0.0000, +0.0000]` | 0/10 | 0/10 | 0.00 / 0.000 |
| `U5_RandomK4_H3_BranchConcat` | 42 / 25 | 0.492 | 0.497 | -0.005 | 0.497 | 0.500 | 0.500 | **0.497** | +0.0000 `[-0.0025, +0.0025]` | 1/10 | 1/10 | 0.00 / 0.000 |
| `U6_LearnedK4_H3_BranchSpecific` | 116 / 78 | 0.500 | 0.500 | +0.000 | 0.500 | 0.500 | 0.502 | **0.500** | +0.0000 `[+0.0000, +0.0000]` | 0/10 | 0/10 | 1.39 / 0.000 |

---

## 3. Per-Seed Confirmation Tables (Seeds 701..710, Primary & Companion Candidates)

### G1: R4_U4_BranchSpecific_2W on P2

| Seed | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC | NegTr | H_after_B | ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 701 | 1.000 | 1.000 | +0.000 | 0.950 | 0.950 | 0.950 | 0.975 | -0.0167 | No | 0.000 | 0.0000 |
| 702 | 1.000 | 1.000 | +0.000 | 0.950 | 0.975 | 0.950 | 0.975 | -0.0083 | Yes | 0.000 | 0.0000 |
| 703 | 0.975 | 0.975 | +0.000 | 1.000 | 1.000 | 1.000 | 0.988 | +0.0000 | No | 0.000 | 0.0000 |
| 704 | 1.000 | 1.000 | +0.000 | 0.950 | 0.950 | 0.950 | 0.975 | -0.0167 | No | 0.000 | 0.0000 |
| 705 | 0.900 | 0.950 | -0.050 | 0.975 | 0.975 | 0.975 | 0.962 | -0.0250 | Yes | 0.000 | 0.0000 |
| 706 | 1.000 | 1.000 | +0.000 | 0.950 | 0.950 | 0.950 | 0.975 | +0.0083 | No | 0.000 | 0.0000 |
| 707 | 0.950 | 1.000 | -0.050 | 1.000 | 1.000 | 1.000 | 1.000 | +0.0083 | No | 0.000 | 0.0000 |
| 708 | 1.000 | 1.000 | +0.000 | 0.975 | 0.975 | 1.000 | 0.988 | +0.0083 | No | 0.000 | 0.0000 |
| 709 | 0.925 | 1.000 | -0.075 | 0.975 | 1.000 | 1.000 | 0.988 | -0.0083 | Yes | 0.000 | 0.0000 |
| 710 | 1.000 | 1.000 | +0.000 | 0.975 | 0.975 | 0.950 | 0.988 | -0.0083 | No | 0.000 | 0.0000 |

### G2: R4_U4_BranchSpecific_2W on P3

| Seed | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC | NegTr | H_after_B | ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 701 | 0.825 | 0.900 | -0.075 | 0.975 | 0.975 | 0.975 | 0.938 | +0.0000 | No | 0.000 | 0.0000 |
| 702 | 0.975 | 0.900 | +0.075 | 1.000 | 1.000 | 1.000 | 0.950 | -0.0250 | Yes | 0.000 | 0.0000 |
| 703 | 1.000 | 0.975 | +0.025 | 1.000 | 1.000 | 1.000 | 0.988 | +0.0000 | No | 0.000 | 0.0000 |
| 704 | 0.950 | 0.975 | -0.025 | 1.000 | 1.000 | 1.000 | 0.988 | +0.0000 | No | 0.000 | 0.0000 |
| 705 | 0.875 | 0.900 | -0.025 | 1.000 | 1.000 | 1.000 | 0.950 | +0.0000 | No | 0.000 | 0.0000 |
| 706 | 0.975 | 0.925 | +0.050 | 0.975 | 0.975 | 0.975 | 0.950 | -0.0250 | Yes | 0.000 | 0.0000 |
| 707 | 1.000 | 1.000 | +0.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.0083 | No | 0.000 | 0.0000 |
| 708 | 0.875 | 0.925 | -0.050 | 1.000 | 0.975 | 1.000 | 0.963 | +0.0000 | No | 0.000 | 0.0000 |
| 709 | 0.950 | 0.975 | -0.025 | 1.000 | 1.000 | 1.000 | 0.988 | -0.0083 | No | 0.000 | 0.0000 |
| 710 | 1.000 | 1.000 | +0.000 | 0.975 | 0.975 | 0.975 | 0.988 | -0.0333 | Yes | 0.000 | 0.0000 |

### G3: R2C_K2_GidonDCaAP_2W on P1 (Task A Gate + Task B Diagnostic)

| Seed | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC | NegTr | H_after_B | ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 701 | 0.625 | 0.550 | +0.075 | 0.600 | 0.625 | 0.600 | 0.575 | +0.0167 | Yes | 0.000 | 0.0000 |
| 702 | 0.800 | 0.475 | +0.325 | 0.600 | 0.550 | 0.575 | 0.537 | +0.0167 | No | 0.000 | 0.0000 |
| 703 | 0.600 | 0.650 | -0.050 | 0.550 | 0.500 | 0.550 | 0.600 | +0.0917 | No | 0.000 | 0.0000 |
| 704 | 0.825 | 0.625 | +0.200 | 0.575 | 0.650 | 0.575 | 0.600 | -0.0000 | Yes | 0.000 | 0.0000 |
| 705 | 0.650 | 0.650 | +0.000 | 0.600 | 0.450 | 0.575 | 0.625 | +0.0667 | No | 0.000 | 0.0000 |
| 706 | 0.775 | 0.525 | +0.250 | 0.650 | 0.500 | 0.700 | 0.588 | +0.1083 | No | 0.000 | 0.0000 |
| 707 | 0.850 | 0.675 | +0.175 | 0.550 | 0.575 | 0.525 | 0.613 | +0.0000 | Yes | 0.000 | 0.0000 |
| 708 | 0.675 | 0.475 | +0.200 | 0.525 | 0.425 | 0.500 | 0.500 | +0.0667 | No | 0.000 | 0.0000 |
| 709 | 0.650 | 0.475 | +0.175 | 0.500 | 0.500 | 0.675 | 0.487 | -0.0167 | No | 0.000 | 0.0000 |
| 710 | 0.675 | 0.700 | -0.025 | 0.400 | 0.600 | 0.450 | 0.550 | -0.1083 | Yes | 0.000 | 0.0000 |

### G4: R3E_U6_Combined_DCaAP_2W on P2 (Adaptive vs Frozen & Routing)

| Seed | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC | NegTr | H_after_B | ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 701 | 0.925 | 0.925 | +0.000 | 0.975 | 1.000 | 0.675 | 0.950 | +0.0000 | Yes | 1.039 | 0.0856 |
| 702 | 0.950 | 0.900 | +0.050 | 0.900 | 1.000 | 0.600 | 0.900 | -0.1250 | Yes | 0.916 | 0.0984 |
| 703 | 0.950 | 0.900 | +0.050 | 1.000 | 0.925 | 0.800 | 0.950 | +0.1167 | No | 1.001 | 0.0898 |
| 704 | 0.975 | 0.925 | +0.050 | 0.925 | 0.975 | 0.625 | 0.925 | +0.0083 | Yes | 0.915 | 0.0953 |
| 705 | 0.900 | 0.875 | +0.025 | 0.900 | 1.000 | 0.700 | 0.887 | -0.1083 | Yes | 0.952 | 0.0875 |
| 706 | 1.000 | 0.925 | +0.075 | 0.950 | 0.975 | 0.600 | 0.938 | -0.0583 | Yes | 1.049 | 0.0599 |
| 707 | 0.925 | 0.750 | +0.175 | 1.000 | 0.975 | 0.700 | 0.875 | +0.0333 | No | 0.951 | 0.0960 |
| 708 | 1.000 | 0.875 | +0.125 | 1.000 | 0.975 | 0.575 | 0.938 | +0.0500 | No | 0.980 | 0.0729 |
| 709 | 0.775 | 0.800 | -0.025 | 0.975 | 0.925 | 0.675 | 0.887 | -0.0250 | Yes | 1.103 | 0.0762 |
| 710 | 0.975 | 0.800 | +0.175 | 0.950 | 0.975 | 0.750 | 0.875 | +0.0167 | Yes | 1.086 | 0.0719 |

### G4: R3E_U6_Combined_DCaAP_2W on P3 (Adaptive vs Frozen & Routing)

| Seed | A0 | A1 | Fgt | B_ab | B_sc | B_frz | Joint | ΔAULC | NegTr | H_after_B | ΔL1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 701 | 0.675 | 0.500 | +0.175 | 0.925 | 0.875 | 0.775 | 0.713 | +0.1583 | No | 0.995 | 0.1271 |
| 702 | 0.750 | 0.800 | -0.050 | 0.900 | 0.825 | 0.875 | 0.850 | +0.0167 | No | 0.921 | 0.0874 |
| 703 | 0.500 | 0.550 | -0.050 | 0.975 | 0.925 | 0.525 | 0.762 | +0.0667 | No | 1.011 | 0.0717 |
| 704 | 0.850 | 0.500 | +0.350 | 0.975 | 0.825 | 0.575 | 0.738 | +0.2667 | No | 0.926 | 0.1207 |
| 705 | 0.475 | 0.600 | -0.125 | 0.975 | 0.975 | 0.675 | 0.787 | +0.0500 | No | 1.096 | 0.0877 |
| 706 | 0.700 | 0.775 | -0.075 | 0.925 | 1.000 | 0.825 | 0.850 | -0.0417 | Yes | 0.850 | 0.1042 |
| 707 | 0.825 | 0.600 | +0.225 | 0.950 | 0.875 | 0.775 | 0.775 | +0.2250 | No | 0.948 | 0.1072 |
| 708 | 0.600 | 0.500 | +0.100 | 0.900 | 0.950 | 0.625 | 0.700 | +0.0833 | Yes | 0.970 | 0.0830 |
| 709 | 0.575 | 0.425 | +0.150 | 0.925 | 0.950 | 0.500 | 0.675 | +0.1250 | Yes | 0.962 | 0.1014 |
| 710 | 0.650 | 0.575 | +0.075 | 0.950 | 0.750 | 0.700 | 0.762 | +0.2167 | No | 0.912 | 0.0944 |

---

## 4. Sampled CPU `float64` vs Batched CUDA `float64` Confirmation Parity (G5)

| Pair | Candidate | Seed | CPU Joint | CUDA Joint | Max Abs Diff |
|---|---|---|---|---|---|
| P2 | `R4_U4_BranchSpecific_2W` | 701 | 0.9750 | 0.9750 | `0.000e+00` |
| P3 | `R4_U4_BranchSpecific_2W` | 701 | 0.9375 | 0.9375 | `0.000e+00` |
| P1 | `R2C_K2_GidonDCaAP_2W` | 701 | 0.5750 | 0.5750 | `0.000e+00` |
| P2 | `R3E_U6_Combined_DCaAP_2W` | 701 | 0.9500 | 0.9500 | `0.000e+00` |

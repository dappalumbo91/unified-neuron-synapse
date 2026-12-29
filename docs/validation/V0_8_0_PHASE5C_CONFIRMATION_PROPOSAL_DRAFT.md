# DRAFT — NOT ADOPTED: Proposed v0.8.0 Phase 5C Confirmation Protocol (Locked Seeds `901–910`)

> **STATUS: DRAFT — NOT ADOPTED.**
> Every candidate selection, training budget, threshold, gate, and scoring rule in this document is a **PROPOSAL ONLY** pending explicit approval by Damian Arthur Palumbo. Confirmation seeds `901–910` remain **LOCKED** and have never been executed.

---

## 1. Proposed Confirmation Candidates (Seeds `901–910`, P2 & P3)

10 models × 2 pairs × 10 seeds = **200 confirmation records**:
1. **`A_U4_Ref`** — Fixed-routing retention reference (`108p / 58 DoF / 8 edges`, linear).
2. **`B_U6_Ref`** — Unconsolidated learned-routing transfer reference (`148p / 94 DoF / 32 edges`, `gidon_dcaap`, `combined` grad).
3. **`C_U4_LearnedRouting`** — Linear learned-routing reference (`148p / 94 DoF / 32 edges`, linear).
4. **`E_U4_STCConsolidatedRouting`** — Linear + STC routing consolidation (`148p / 94 DoF / 32 edges + 32 state`).
5. **`F_U4_CtxGated_STCConsolidated`** — Linear + context gating + STC consolidation (`180p / 118 DoF / 32 edges + 64 state`).
6. **`G_U6_DCaAP_STCConsolidated`** *(post-hoc dev discovery; proposed primary transfer+stability candidate)* — `dCaAP` + learned routing + STC consolidation (`148p / 94 DoF / 32 edges + 32 state`).
7. **`H_U6_DCaAP_CtxGated_STCConsolidated`** *(post-hoc dev synergy candidate)* — `dCaAP` + context gating + STC consolidation (`180p / 118 DoF / 32 edges + 64 state`).
8. **3 Conventional Baselines:** `Baseline_Linear_TwoWindow_16p`, `Baseline_MLP_TwoWindow`, `Baseline_GRU_MeanPool_Audited`.

---

## 2. Proposed Transfer Difficulty Ladder & Data Exposure (DRAFT — NOT ADOPTED)

- **Tasks:** Original unmodified `P2_Cap7_PartialConflict_Reuse` and `P3_TemporalSequence_OrderTransfer` (`n_train_a=60, n_train_b=60, n_test_a=60, n_test_b=60`).
- **Ladder Budgets (chosen on dev `801–805` only):** `very_limited=6 (2,4,6)`, `limited=12 (4,8,12)`, `moderate=30 (10,20,30)`, `full=60 (20,40,60)`.
- **Scoring:** Paired normalized `ΔAULC` vs identical architecture from scratch with paired nonparametric bootstrap 95% CI (10,000 resamples, RNG seed `20261229`). Adaptive (`A_to_B`) and frozen-routing (`A_to_B_frozen_shared`) reported separately.
- **Seeds:** Fresh locked confirmation seeds `901–910` (`sweep_seed / model_init_seed / data_gen_seed / env_seed` separated).
- **Precision:** `cuda_float64` primary, 4-sample `cpu_float64` reference parity (`<= 1e-9`), no mixed precision.

---

## 3. Proposed Confirmation Gates & Thresholds (DRAFT — NOT ADOPTED)

Pre-written draft evaluator: `scripts/evaluate_v080_phase5c_confirmation.py` (marked `DRAFT — NOT ADOPTED`).

| Proposed Gate | Target Candidate(s) | Proposed Thresholds (NOT ADOPTED) |
|---|---|---|
| **G5C-1 (Retention)** | `A_U4_Ref`, `E`, `F` on P2 | `Joint >= 0.930`, `Forgetting <= 0.030`, `neg_transfer <= 3/10` |
| **G5C-2 (P2 Ladder Transfer)** | `A_U4_Ref`, `G`, `H` on P2 | `VL(B=6)` or `Lim(B=12)` mean `ΔAULC >= +0.020`, `>= 7/10` positive seeds, 95% CI lower bound `> 0` |
| **G5C-3 (P3 Transfer + Consolidation)** | `G_U6_DCaAP_STCConsolidated` (and `H`) on P3 | Full `ΔAULC >= +0.030`, `>= 7/10` positive seeds, `B_ab >= 0.920`, `neg_transfer <= 3/10` |
| **G5C-4 (Routing Stability)** | `E`, `F`, `G`, `H` vs unconsolidated `C`/`B` | `L1_ab` drift reduced `>= 35%`, `cosine_stability >= 0.970`, `top1_preservation >= 0.75` (P2), `effective_branches >= 2.50`, `Joint` drop vs adaptive `<= 0.015` |
| **G5C-5 (No-Oracle Context)** | `D`, `F`, `H` | P2 `|B_inferred - B_oracle| <= 0.030`, `|A_inferred - A_oracle| <= 0.050` |
| **G5C-6 (Numerical & Hygiene)** | All | `0` NaNs/Infs, `4/4` `cpu_float64` parity `<= 1e-9`, `21/21` default-path parity exact `0.0`, CI green |

---

## 4. Open Questions for Damian (Decisions Needed Before Freezing Confirmation)

1. **Promote post-hoc dev discoveries `G` and `H`?** Do you approve including `G_U6_DCaAP_STCConsolidated` (and `H_U6_DCaAP_CtxGated_STCConsolidated`) in the Phase 5C confirmation suite on locked seeds `901–910`?
2. **P2 forgetting trade-off on `dCaAP`:** `G`/`H` deliver strong positive transfer on both P2 and P3 + 68–84% lower routing drift, but `dCaAP` still has higher P2 forgetting (`0.060–0.065`) than linear `E`/`F` (`0.015–0.020`). Confirm `G`/`H` as-is, or add synaptic consolidation for `dCaAP` in dev first?
3. **P3 slow-scratch confound:** Even with `G`'s `+0.068` P3 transfer (`B_ab = 0.965`), `A_U4_Ref` reaches `1.000` from scratch on P3. Should P3 confirmation gate `G` strictly on self-relative `ΔAULC` + stability + retention, or also add a harder P3 variant?
4. **Proposed ladder budgets `(6, 12, 30, 60)` & thresholds `G5C-1..G5C-6`:** Do you approve, modify, or reject these before freezing the confirmation manifest?

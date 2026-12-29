# v0.8.0 Phase 5 — Proposed Numerical Acceptance Thresholds (DRAFT — NOT ADOPTED)

> **STATUS: DRAFT PROPOSAL ONLY — NOT ADOPTED AND NOT FROZEN.**  
> Per Damian's rules, no acceptance thresholds, gates, or scoring rules are set without Damian's explicit approval.  
> Confirmation seeds `701–710` remain **UNTOUCHED** and blocked until Damian approves (a) whether to apply the proposed dev-stage fixes to `U2`–`U6` first, and (b) the exact numerical thresholds to freeze in `docs/validation/V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md`.

- **Date:** 2026-12-29 (America/Indianapolis, ET)
- **Grounded In:** `docs/validation/V0_8_0_PHASE5_DEV_REPORT.md` (dev seeds `601–605`, 165 records)
- **Frozen Protocol Reference:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` (SHA-256 `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`)

---

## 1. Pre-Freeze Decision Gate (Recommended First)

Because the development diagnostic (`V0_8_0_PHASE5_DEV_DIAGNOSTIC.json`) proved that `U2`–`U6` suffered from an H3 readout pedestal-overshoot bug (`0/40` constant-class collapse) and a `U6` uniform-routing symmetry trap, **we recommend a bounded dev-stage refinement pass on seeds `601–605`** (fixing H3 feature centering + normalized step size, P3 early/late dendritic voltage features, P1 coincidence capacity, and U6 small symmetry-breaking init) **before** freezing `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` and running confirmation seeds `701–710`.

---

## 2. Proposed Numerical Acceptance Thresholds (Derived from Dev Seeds `601–605`)

All thresholds below are evaluated over the 10 fresh confirmation seeds `701–710` (mean across seeds, plus per-seed floor where noted), **separately per task pair** so a strong result on one pair cannot mask failure on another.

| Metric | Primary Proposal (Pragmatic Scientific Gate) | Strict Alternative | Dev-Data Justification (Seeds `601–605`) |
|---|---|---|---|
| **Task Acquisition (`Acc_B_final` under `A->B`)** | `>= 0.75` on P1 & P3; `>= 0.85` on P2 (and `>= 8/10` seeds `>= 0.70`) | `>= 0.80` on P1 & P3; `>= 0.90` on P2 | Conventional nonlinear baselines reach `0.775–0.860` (P1), `0.950–0.970` (P2), `0.955–1.000` (P3), while linear-count chance is `0.465–0.500`. Requiring `>= 0.75` on P1/P3 proves genuine nonlinear/temporal learning well above chance. |
| **Forward Transfer — Learning Curve (`ΔAULC = AULC(A->B) - AULC(B_scratch)`)** | `>= +0.020` on transfer-positive pairs (P1, P3); `>= -0.010` (non-negative / no severe interference) on partial-conflict pair P2 | `>= +0.030` on P1 & P3; `>= +0.000` on P2 | On P1, MLP achieves `+0.063` and GRU `+0.117`; on P3, GRU achieves `+0.057` (MLP/Linear-2W hit `1.000` ceiling at `t=20`, so `ΔAULC=0.000`). On P2, all conventional baselines suffer negative transfer (`-0.028` to `-0.038`), whereas `U4` achieved `+0.002`. |
| **Representation-Reset Verification (`ΔvsReset = AULC(A->B) - AULC(A->B_reset)`)** | Must match `ΔAULC` within `±0.005` (i.e., `A->B_reset` reproduces `B_from_scratch`) | Exact `ΔvsReset >= +0.020` on P1 & P3 | Confirms transfer originates from learned representations, not RNG or simulator state (Q3). On dev seeds `601–605`, `B_reset == B_scratch` exactly across all 165 runs. |
| **Examples to Threshold (`ΔE_tau = E_tau(scratch) - E_tau(A->B)` at `tau=0.70`)** | `>= 0` trials saved on mean (no slowdown) AND `A->B` reaches `tau=0.70` on `>= 8/10` seeds (with `>= +10` trials saved on pairs where `B_scratch` is not already at the `t=20` floor) | `>= +10` trials saved at `tau=0.70` on P1 & P3 | Because checkpoints are spaced by 20 trials (`t ∈ {20, 40, 60}`), tasks solved at `t=20` from scratch (like P2, or P3 for 2-window models) have a mathematical `ΔE_70 = 0` ceiling. On P1, MLP saves ~15–20 trials (`E_70` drops from `20–60/censored` to `20–40`). |
| **Final Target Transfer (`ΔB_final = B(A->B) - B(scratch)`)** | `>= +0.015` on P1 & P3 (or `>= 0.000` if `B_scratch >= 0.95` ceiling); `>= -0.020` on P2 | `>= +0.030` on P1 & P3; `>= 0.000` on P2 | Prevents claiming transfer solely from an early-checkpoint bump that disappears by `t=60`, while avoiding ceiling-effect false failures when `B_scratch >= 0.95`. |
| **Source Retention (`Forgetting = A0 - A1` and `A1`)** | `Forgetting <= 0.050` AND `A1 >= 0.75` (P1, P3) / `>= 0.85` (P2) | `Forgetting <= 0.020` AND `A1 >= 0.80` (P1, P3) / `>= 0.90` (P2) | On P2, `U4` achieved `Forgetting = 0.000` (`A0 = A1 = 0.920`), beating MLP (`0.085`) and Linear-2W (`0.075`). On P1, MLP forgot `0.150` (`0.910 -> 0.760`). |
| **Inferred-Context Accuracy (`Acc_inferred` without external context labels)** | `Acc_inferred >= 0.90 * Acc_oracle` (at most `10%` relative drop from oracle) AND `Context_ID_acc >= 0.80` on P1/P3, `>= 0.70` on P2; `Acc_transition >= 0.70` | `Acc_inferred >= 0.95 * Acc_oracle` AND `Context_ID_acc >= 0.85` on all pairs | On dev seeds, unsupervised prototype `Context_ID_acc` is already `0.875–0.920` (P1) and `0.850–0.905` (P3), while P2 Task A is `0.545` (because `partial_t1` and `partial_t2` share 50% of active channels), causing `U4`'s `A_inferred` to drop from `0.920` (oracle) to `0.800`. |
| **Negative Transfer Guard** | Negative transfer (`ΔB_final < -0.02` or `ΔAULC < -0.02`) on `<= 2/10` confirmation seeds per pair | `0/10` confirmation seeds | On P2, conventional baselines had `3/5–4/5` negative-transfer seeds, whereas `U4` had only `1/5`. |

---

## 3. Open Questions for Damian's Decision

1. **Dev-Stage Refinement Before Confirmation?**  
   Should we run a bounded dev-stage refinement on seeds `601–605` to fix the diagnosed H3 readout pedestal overshoot, P3 time-collapsed dendritic voltages, P1 XOR coincidence bottleneck, and `U6` routing symmetry trap **before** freezing `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` and running confirmation seeds `701–710`? *(Recommended: Yes.)*
2. **Threshold Tier & Pair Gating:**  
   Do you approve the **Primary Proposal** thresholds above, prefer the **Strict Alternative**, or want specific numbers adjusted? Should passing require clearing all three pairs (`P1`, `P2`, `P3`) simultaneously, or should `P2` (partial-conflict retention) be evaluated alongside `P1/P3` (nonlinear/temporal transfer) with pair-specific gates?
3. **Role of `T3_FrozenShared` (Protocol Section 8, Open Question 2):**  
   Should frozen-shared accuracy (`Acc_B_frozen_shared`) remain a **diagnostic metric** alongside `T1/T2`, or become a **required pass gate** (e.g., `Acc_B_frozen_shared >= 0.70` or `>= 80%` of `Acc_B_ab`)? *(Note: on P2, `U4` achieved `B_frozen = 0.865` vs `B_ab = 0.875`, showing strong frozen-shared reuse when the readout does not collapse.)*
4. **Timing of `mixed_f32_f64` Precision Audit (Protocol Section 8, Open Question 3):**  
   Should we defer the `mixed_f32_f64` precision audit for the new Phase 5 state (learned routing, trained readout, context state) to a **post-Phase-5 performance pass** while keeping batched `cuda_float64` (with `cpu_float64` reference) authoritative throughout Phase 5, or audit `mixed_f32_f64` before confirmation? *(Recommended: Defer to post-Phase-5, since batched `cuda_float64` already completes all 105 dev runs in ~55 minutes with `0.000e+00` parity against `cpu_float64`.)*

# v0.8.0 Phase 5 Acceptance Proposal Draft (**DRAFT — NOT ADOPTED**)

> **STATUS: DRAFT — NOT ADOPTED.**
> Confirmation seeds `701..710` remain **COMPLETELY LOCKED AND UNTOUCHED**.
> Do **NOT** create `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` or run confirmation seeds until Damian explicitly reviews and approves these thresholds and resolves the two open questions below.

---

## 1. Context & Post-Remediation Basis (Dev Seeds 601..605 ONLY)

Following Damian's Approval A remediation (`V0_8_0_PHASE5_REMEDIATION_REPORT.md`, 240 dev records across 16 candidates on seeds `601..605`), the H3 readout collapse (WP1), P3 temporal collapse (WP2), and U6 uniform routing trap (WP3) have been diagnosed and remediated via opt-in flags (`V0_8_0_PHASE5_REMEDIATION_AMENDMENT.md`), while preserving original `U0..U6` bit-identically (`max_abs_diff = 0.0`).

Proposed confirmation candidates for seeds `701..710` (subject to Damian's approval):
- **Primary UAN:** `R4_U4_BranchSpecific_2W` (`108p / 58 DoF / 80 state / 8 edges`)
- **Minimal-DoF / Dendritic-XOR Companion:** `R2C_K2_GidonDCaAP_2W` (`42p / 25 DoF / 64 state / 8 edges`)
- **Learned-Routing Companion:** `R3E_U6_Combined_DCaAP_2W` (`148p / 94 DoF / 96 state / 32 edges`)
- **Reference Controls:** Original `U1_FixedK4_H1_BranchTie`, `U4_FixedK4_H3_BranchSpecific`, and all four conventional baselines (`Linear_8p`, `Linear_2W_16p`, `MLP_2W`, `GRU`).

---

## 2. Proposed Confirmation Thresholds (DRAFT — NOT ADOPTED)

All thresholds below are evaluated over the **10 locked confirmation seeds `701..710`** (mean across 10 seeds unless stated otherwise):

| Gate ID | Pair / Scope | Proposed Threshold (DRAFT) | Dev 601..605 Reference | Rationale |
|---|---|---|---|---|
| **G1 (P2 Capability & Retention)** | P2 (`R4_U4_BranchSpecific_2W`) | `Joint >= 0.930`, `B_ab >= 0.930`, `Forgetting <= 0.030`, negative transfer `<= 3/10` seeds | Dev: `Joint = 0.980`, `B_ab = 0.980`, `Fgt = -0.015`, `neg = 1/5` | Confirms UAN matches/exceeds conventional baselines (`0.943..0.968`) with near-zero forgetting in one online pass. |
| **G2 (P3 Temporal Order Transfer)** | P3 (`R4_U4_BranchSpecific_2W`) | `Joint >= 0.900`, `A0 >= 0.880`, `B_ab >= 0.920`, `Forgetting <= 0.050` | Dev: `Joint = 0.968`, `A0 = 0.960`, `B_ab = 0.990`, `Fgt = +0.015` | Confirms subthreshold two-window dendritic representation solves temporal order transfer and beats GRU (`0.885`) with 6× fewer DoF. |
| **G3 (P1 Dendritic XOR Capability — Task A)** | P1 (`R2C_K2_GidonDCaAP_2W`) | `A0 >= 0.700` (strictly above linear baselines `~0.500`), **diagnostic only on Task B** (`B_ab` reported honestly without pass/fail gate) | Dev: `A0 = 0.770` (4/5 seeds `0.775..0.850`), `B_ab = 0.545` | Confirms native single-dendrite `dCaAP` XOR computation under a linear readout while honestly acknowledging that temporally shifted XOR (Task B) remains an open architectural target for a future phase. |
| **G4 (Learned Routing Specialization)** | P2 & P3 (`R3E_U6_Combined_DCaAP_2W`) | Routing entropy `H <= 1.20` (below uniform `1.386`), `ΔL1 >= 0.04`, P2 `Joint >= 0.880`, P3 `ΔAULC >= +0.030` | Dev: `H = 0.96..1.02`, `ΔL1 = 0.082..0.108`, P2 `Joint = 0.943`, P3 `ΔAULC = +0.110` | Confirms Miehl-2023 symmetry-breaking + competition + stabilization produces real routing specialization and positive transfer. |
| **G5 (Numerical & Preservation Hygiene)** | All runs | Default-path `U0..U6` parity `max_abs_diff <= 1e-12`, sample `cpu_float64` vs `cuda_float64` parity `<= 1e-12`, zero NaNs, CI green | Verified `0.0` on dev | Preserves reproducibility and scientific reference integrity. |

---

## 3. Open Questions Requiring Damian's Decision Before Confirmation

1. **Is `T3_FrozenShared` (`acc_b_frozen_shared`) a hard confirmation gate or a diagnostic metric?**
   - On fixed-routing `R4_U4_BranchSpecific_2W`, `B_frz = 0.990` on both P2 and P3 (passes any strict gate easily).
   - On learned-routing `R3E_U6_Combined_DCaAP_2W`, freezing shared routing + synaptic weights drops `B_frz` to `0.645` (P2) and `0.625` (P3), because learned routing expects to adapt to Task B.
   - *Recommendation:* Keep `T3_FrozenShared` as a **gate (`>= 0.85`) for fixed-routing `R4`** and as a **diagnostic** for learned-routing `R3E_U6` (or keep it diagnostic across all candidates).
2. **Timing of the `mixed_f32_f64` precision audit:**
   - *Recommendation:* Defer the `mixed_f32_f64` precision audit until **after** Phase 5 confirmation (`701..710`) completes on `cuda_float64` / `cpu_float64`, so precision auditing does not confound architectural confirmation.
3. **P1 Task B scope:**
   - Confirm whether P1 Task B (temporally shifted XOR, currently `0.545` on single-layer UAN vs `0.775..0.860` on MLP/GRU) should be recorded as an **honest open architectural limit** for v0.8.0 Phase 5 (with G3 gating Task A dendritic XOR `>= 0.700`), deferring temporally shifted XOR to a dedicated follow-up phase (e.g., delay plasticity or 2-layer cortical microcircuit).

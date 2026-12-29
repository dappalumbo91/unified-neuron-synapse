# v0.8.0 Phase 5 Acceptance Amendment (FROZEN — Confirmation Authorization)

- **Status:** **FROZEN** prior to accessing confirmation seeds `701..710`.
- **Authorization:** Damian Arthur Palumbo, `2026-12-29 07:50 AM ET` (Approval of Phase 5 confirmation with forward-transfer, frozen-shared, and capability-vs-architecture-comparison amendments).
- **Frozen Base Protocol Preserved:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` (SHA-256: `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`) — unmodified; original nine Phase 5 questions preserved word for word.
- **Opt-In Mechanism Amendment:** `docs/validation/V0_8_0_PHASE5_REMEDIATION_AMENDMENT.md`.
- **Prior Draft & Reports Preserved:** `V0_8_0_PHASE5_ACCEPTANCE_PROPOSAL_DRAFT.md`, `V0_8_0_PHASE5_DEV_REPORT.md`, and `V0_8_0_PHASE5_REMEDIATION_REPORT.md` are preserved unmodified.
- **Confirmation Seeds Unlocked After Freeze Commit + Green CI:** `701..710` (10 locked seeds, with separate `model_init_seed`, `data_gen_seed`, and `env_seed` recorded in `docs/validation/V0_8_0_PHASE5_CONFIRMATION_MANIFEST.json`). Confirmation results will **never** be used for candidate selection or threshold tuning.

---

## 1. Frozen Confirmation Candidate Selection & Reference Controls

This is a selection of candidates for confirmation testing, **not** a claim that any UAN candidate wins across every task family.

| Role | Candidate | What It Tests |
|---|---|---|
| **Primary** | `R4_U4_BranchSpecific_2W` (`108p / 58 DoF / 80 state / 8 edges`) | Transfer, shared-knowledge retention, and temporal-order processing |
| **XOR Companion** | `R2C_K2_GidonDCaAP_2W` (`42p / 25 DoF / 64 state / 8 edges`) | Coincidence-dependent dendritic computation under a linear readout |
| **Exploratory Companion** | `R3E_U6_Combined_DCaAP_2W` (`148p / 94 DoF / 96 state / 32 edges`) | Learned routing, specialization, and transfer |
| **Original UAN Controls** | `U0_FixedModulo_H0`, `U1_FixedK4_H1_BranchTie`, `U2_FixedK4_H3_Shared`, `U3_FixedK4_H3_BranchConcat`, `U4_FixedK4_H3_BranchSpecific`, `U5_RandomK4_H3_BranchConcat`, `U6_LearnedK4_H3_BranchSpecific` | Unmodified Phase 5 reference controls (all opt-in flags off) |
| **Conventional Baselines** | `Baseline_Linear_Count_8p` (`8p/4DoF`), `Baseline_Linear_TwoWindow_16p` (`16p/8DoF`), `Baseline_MLP_TwoWindow` (`90p/81DoF`), `Baseline_GRU_MeanPool_Audited` (`354p/345DoF`) | Preregistered conventional reference baselines under identical task data and exposure |

---

## 2. Exact Metric Definitions & Frozen Uncertainty Method

1. **Normalized Target-Task Learning-Curve Area (`AULC`) and Forward Transfer (`ΔAULC`):**
   - Verified in `src/unified_neuron_synapse/network/phase5_transfer.py::compute_aulc`:
     `AULC(curve) = mean(acc_B(20), acc_B(40), acc_B(60))` ∈ `[0, 1]`,
     normalized by the 3 equally spaced target-task exposure checkpoints `t ∈ {20, 40, 60}` on Task B.
   - For each confirmation seed `s ∈ {701..710}`, transfer (`A_to_B`) and from-scratch (`B_from_scratch`) use the **identical architecture**, **identical paired seed bundle** (`SeedBundle.from_sweep_seed(s)`), and **identical Task B exposure schedule**:
     `ΔAULC_s = AULC(A_to_B, s) - AULC(B_from_scratch, s)`.
   - **Forward-Transfer Gate Rule (frozen):** requires **BOTH** `mean_{s=701..710}(ΔAULC_s) > 0` **AND** strictly positive `ΔAULC_s > 0` on at least **`7 / 10`** paired confirmation seeds.
   - **Pre-Registration Context (Dev Seeds `601..605`, reporting only):** On dev seeds `601..605`, `R4_U4_BranchSpecific_2W` recorded P2 mean `ΔAULC = -0.0050` (`1/5` strictly positive) and P3 mean `ΔAULC = -0.0133` (`0/5` strictly positive). Thus the forward-transfer gate is a genuinely stringent, pre-registered test and will not be tuned after seeing confirmation results.
2. **Paired Uncertainty Method (Frozen, Reporting-Only — Not a Gate):**
   - **Paired nonparametric bootstrap 95% CI** over the 10 paired per-seed `ΔAULC_s` values using `10,000` resamples with fixed NumPy RNG seed `20261229` (2.5th and 97.5th percentiles), reported alongside exact sign counts `(n_pos, n_zero, n_neg)`, mean, median, and sample standard deviation.
3. **Capability Success vs Architecture-Comparison Success (Strict Separation):**
   - Every UAN candidate is compared directly against **every** preregistered conventional baseline on seeds `701..710`.
   - Passing an absolute capability gate (`G1`–`G4`) is reported as a **demonstrated UAN capability**, NEVER as architectural superiority unless directly supported by head-to-head comparison against the strongest preregistered conventional baseline.

---

## 3. Frozen Confirmation Gates (Seeds `701..710`)

Each gate is evaluated independently and reported verbatim (including any failures):

### G1 — P2 Transfer and Retention (`R4_U4_BranchSpecific_2W`)
- **Capability floors:**
  - Mean `joint >= 0.930`
  - Mean `acc_b_ab >= 0.930`
  - Mean `forgetting <= 0.030`
  - `negative_transfer` on at most `3 / 10` seeds
- **Frozen-shared hard gate (fixed-routing U4):**
  - Mean `acc_b_frozen_shared >= 0.850`
- **Explicit forward-transfer gate:**
  - Mean normalized `ΔAULC > 0` **AND** strictly positive `ΔAULC > 0` on `>= 7 / 10` paired seeds.
  - Report per-seed outcomes and paired bootstrap 95% CI.
- **Architecture comparison (separate from gate):** Report direct comparison against the strongest preregistered conventional baseline (`GRU`, `MLP`, `Linear_2W`, `Linear_8p`).

### G2 — P3 Temporal-Order Transfer (`R4_U4_BranchSpecific_2W`)
- **Capability floors:**
  - Mean `joint >= 0.900`
  - Mean `acc_a_before >= 0.880`
  - Mean `acc_b_ab >= 0.920`
  - Mean `forgetting <= 0.050`
- **Frozen-shared hard gate (fixed-routing U4):**
  - Mean `acc_b_frozen_shared >= 0.850` *(diagnostic only for learned-routing `R3E_U6`)*
- **Explicit forward-transfer gate:**
  - Mean normalized `ΔAULC > 0` **AND** strictly positive `ΔAULC > 0` on `>= 7 / 10` paired seeds.
  - Report per-seed outcomes and paired bootstrap 95% CI.
- **Architecture comparison (separate from gate):** Explicitly compare against `Linear_2W`, `MLP`, and `GRU`. If `R4` passes G2 but trails `Linear_2W` or `MLP`, classify it strictly as **demonstrated UAN capability**, not architectural superiority.

### G3 — P1 Dendritic XOR (`R2C_K2_GidonDCaAP_2W`)
- **Confirmation gate:** Mean `acc_a_before >= 0.700` on P1 Task A under a linear readout.
- **P1 Task B (temporally shifted XOR):** **Diagnostic only** for v0.8.0 Phase 5; recorded as an **open architectural limit** and reported alongside all conventional baselines without a pass/fail gate. A dedicated temporally robust XOR investigation is deferred to a future phase.

### G4 — Learned-Routing Specialization (`R3E_U6_Combined_DCaAP_2W`, Exploratory)
- **Confirmation gates:**
  - Mean routing entropy `H <= 1.20` (below uniform `ln(4) = 1.3863`) on P2 and P3
  - Mean routing shift `ΔL1 >= 0.04` on P2 and P3
  - P2 mean `joint >= 0.880`
  - P3 mean `ΔAULC >= +0.030`
- **Mandatory diagnostics (separate from gates):**
  - Report `acc_b_frozen_shared` (diagnostic only) separately from adaptive `acc_b_ab`.
  - Report per-route utilization, routing entropy over training, and evidence of useful specialization. Entropy reduction alone is not proof that learned routing is beneficial.

### G5 — Numerical, Precision & Preservation Hygiene
- Default-path `U0..U6` parity `max_abs_diff <= 1e-12` (already verified `0.0` across 21/21 runs on `8744784`).
- Sampled `cpu_float64` vs batched `cuda_float64` confirmation parity `max_abs_diff <= 1e-12`.
- Zero NaNs / Infs across all confirmation records.
- Full test suite and hygiene check green in CI.
- All confirmation configs and seed assignments frozen in `docs/validation/V0_8_0_PHASE5_CONFIRMATION_MANIFEST.json` before execution.

---

## 4. Precision Policy & Preservation Rules

- **Precision policy:** Run the entire confirmation campaign in `cuda_float64` (batched) with established `cpu_float64` reference parity checks. Do **not** change precision modes or introduce mixed precision during confirmation. The `mixed_f32_f64` audit is explicitly deferred until **after** confirmation completes.
- **Preservation:** Preserve all per-seed results, transfer learning curves, forgetting, routing metrics, numerical diagnostics, and conventional baselines. Append ledger entries without altering historical lines. Report every gate independently, including any failures.

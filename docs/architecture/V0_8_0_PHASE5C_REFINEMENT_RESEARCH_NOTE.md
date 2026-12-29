# v0.8.0 Phase 5C — Refinement Research Integration Note (WP6)

**Project:** Unified Neuron–Synapse Architecture (UAN)
**Links to:** `docs/architecture/V0_8_0_ADAPTIVE_MAINTENANCE_DESIGN.md`, `docs/validation/V0_8_0_PHASE5C_DESIGN_AND_AUDIT.md`, `docs/validation/V0_8_0_PHASE5C_DEV_REPORT.md`
**Status:** Design & research integration note only. Does NOT implement or authorize unrestricted autonomous structural changes. All thresholds or trigger rules mentioned are **PROPOSALS ONLY (NOT ADOPTED)** pending Damian Arthur Palumbo's approval.
**Date:** 2026-12-29

---

## 1. Purpose

Phase 5C investigated whether learned dendritic routing, context-gated routing, and Synaptic Tagging & Capture (STC) routing consolidation can provide both positive forward transfer and retention of prior knowledge. This note translates the empirical findings from Phase 5C (dev seeds `801–805`, plus historical reference `701–710`) into concrete design inputs for the future seven-stage self-refinement controller in `V0_8_0_ADAPTIVE_MAINTENANCE_DESIGN.md`.

---

## 2. Six Empirical Lessons for Adaptive Maintenance

### 2.1 Formation of Useful Routing Requires Nonlinear Dendritic Selectivity + Competitive Plasticity
- **Evidence (WP1 2×2 + grad-mode ablation):**
  - Uniform 32-edge fan-in without routing adaptation (`W4_U6_Linear_UniformFixed32e`) collapses P3 to chance (`Joint = 0.503`) and drops P2 frozen-shared accuracy to `0.505`.
  - Learned routing on **linear** dendrites (`C_U4_LearnedRouting`) rescues P3 (`B_ab = 0.765`) and P2 frozen-shared (`0.815`), but fails to achieve full-budget forward transfer (`ΔAULC = -0.033` P2, `-0.055` P3).
  - Neither `gidon_dcaap` alone on fixed routing (`W1_U4_DCaAP`: `ΔAULC = -0.023` P2, `-0.022` P3) nor `gidon_dcaap` + `default` routing gradient (`W5`: P3 `ΔAULC = -0.013`, `H_b = 1.34`) reproduces P3 forward transfer.
  - Only the **three-way interaction** (`gidon_dcaap` + 32-edge learned routing + Miehl-style `combined` competitive gradient in `B_U6_Ref`) produces positive P3 transfer (`+0.030` dev / `+0.117` historical) alongside positive P2 transfer across every ladder tier (`+0.065` to `+0.015`).
- **Implication for the Maintenance Controller:** When diagnosing poor routing specialization (high entropy `H ≈ log(K)` or collapsed utilization `effB → 1`), the controller must distinguish **insufficient dendritic nonlinearity** from **weak routing competition** rather than blindly increasing synaptic plasticity (`eta_stdp`).

### 2.2 Stabilization of Useful Pathways via STC Routing Consolidation
- **Evidence (WP2 Candidate E vs C & Frozen-Shared):**
  - Importance-weighted STC consolidation (`E_U4_STCConsolidatedRouting`) cuts Task B routing drift (`L1_ab`) by **66% on P2** (`0.070 → 0.024`, `cos = 0.996`, **`100%` top-1 dendrite preservation**) and **46% on P3** (`0.078 → 0.042`, `cos = 0.982`, `top1 = 0.80`), **without hurting Task B acquisition** (`B_ab = 0.970` P2 / `0.765` P3) and while reducing forgetting (`+0.025 → +0.020` P2, `+0.060 → +0.050` P3).
  - By contrast, hard-freezing all shared pathways (`A_to_B_frozen_shared`) severely limits learned-routing candidates on P2 (`0.765–0.815` vs adaptive `0.965–0.980`).
- **Implication for the Maintenance Controller:** **STC routing consolidation is validated as the first concrete structural-maintenance primitive.** Rather than binary freeze/unfreeze decisions, the controller should maintain per-pathway structural importance tags `omega[ch, k] in [0, 1]` and apply continuous elastic stabilization + plasticity damping at task/regime boundaries.

### 2.3 Context-Specific vs Transferable Organization
- **Evidence (WP2 Candidate D & F):**
  - Splitting routing into `z_eff(c) = z_shared + sum_m c_m * z_ctx[m]` (inferred purely from input spike signatures without labels) reduces routing drift by **37–41%** (`D`), and combined with STC consolidation (`F`) cuts drift by **73–76%** (`L1_ab = 0.017` P2 / `0.021` P3, `cos = 0.997 / 0.994`, effective branch utilization `3.84 / 3.82` out of `4.00`, P2 `Forgetting = +0.015`, `Joint = 0.963`).
  - Crucially, evaluation without oracle context labels (`use_oracle_context=False`) preserves P2 Task B accuracy identically (`B_inf = 0.970 == B_ora = 0.970`) and keeps P2 Task A within `0.025–0.035`.
- **Implication for the Maintenance Controller:** The controller can monitor the norm ratio `||z_ctx|| / (||z_shared|| + ||z_ctx||)` to diagnose whether a learned pathway is **context-specific** (protect via context gating) vs **transferable** (consolidate in `z_shared` for reuse).

### 2.4 Structural Adaptation vs Over-Parameterization (Fan-In & Slow-Scratch Cost)
- **Evidence (Confound Audit + W3/W4):**
  - Expanding from 8 fixed edges (`A_U4_Ref`) to 32 learned edges (`B_U6_Ref` / `C`) creates a **from-scratch learning speed penalty** (P3 `AULC_sc = 0.746` vs `0.987` on historical `701–710`).
  - Reducing `K=4 → 2` (`W3_U6_Linear_K2_16e`, 16 edges) degrades utilization (`effB = 1.75`) and P3 accuracy (`0.705`).
- **Implication for the Maintenance Controller:** Structural expansion (adding edges or unfreezing routing) should be **gated on detected representational insufficiency**, not enabled globally from step 0 when sparse fixed routing already solves the task.

### 2.5 Negative Transfer & Ceiling Effects
- **Evidence (WP3 Transfer Difficulty Ladder):**
  - On P2, every UAN candidate (`A–F`) shows strong positive transfer at very limited (`B=6`: `+0.055` to `+0.078`) and limited (`B=12`: `+0.030` to `+0.073`) budgets, whereas all three strong conventional baselines (`GRU`, `MLP`, `Linear_2W`) suffer **negative transfer across all four tiers** (`-0.012` to `-0.105`).
  - Negative transfer in UANs at full budget (`B=60`) on P2/P3 correlates with: (i) readout EMA feature-stat mismatch carried from Task A into early Task B, and (ii) routing drift when high-importance Task A branches are overwritten.
- **Implication for the Maintenance Controller:** Monitoring early-budget `ΔAULC` alongside Task A probe accuracy detects interference before catastrophic forgetting occurs.

### 2.6 Loss of Previously Learned Pathways
- **Evidence (WP4 Stability Telemetry):**
  - Unconsolidated `B_U6_Ref` loses **55% of its Task A top-1 channel-to-dendrite assignments** on P3 (`top1_preservation = 0.45`, `L1_ab = 0.101`), whereas STC-consolidated `E`/`F` preserve **80–100%** of top-1 assignments (`L1_ab = 0.017–0.042`).
- **Implication for the Maintenance Controller:** `top1_preservation_a_to_b`, `cosine_stability_a_to_b`, `effective_branches`, and `L1_shift` form a lightweight, label-free structural-health telemetry vector directly compatible with Stage 1 (Monitoring) and Stage 2 (Diagnosis) of `V0_8_0_ADAPTIVE_MAINTENANCE_DESIGN.md`.

---

## 3. Mapping to the Seven-Stage Refinement Controller (Design Only — Not Implemented)

| Controller Stage (`V0_8_0_ADAPTIVE_MAINTENANCE_DESIGN.md`) | Phase 5C Concrete Signal / Primitive |
|---|---|
| Stage 1: Telemetry & Health Monitoring | `H` (entropy), `effB` (effective branches), `L1_shift`, `cos_stability`, `top1_preservation`, `omega` tag distribution |
| Stage 2: Failure Classification | Distinguish *fan-in blurring* (`H ≈ log K`, low accuracy), *branch collapse* (`effB → 1`), and *pathway overwrite* (high `L1_shift`, dropping `top1_preservation`) |
| Stage 3–4: Intervention Selection (Bounded) | Candidate 1: **STC routing consolidation** (`consolidate_routing()`); Candidate 2: **Context-gated routing split** (`z_shared + c·z_ctx`); Candidate 3: dendritic nonlinearity toggle (`gidon_dcaap`) |
| Stage 5–7: Verification & Rollback | Require preserved Task A accuracy (`forgetting <= threshold`), stable routing (`cos >= threshold`), and non-degraded Task B acquisition before committing any structural update (all thresholds **DRAFT — NOT ADOPTED**) |
---

## 7. Dual-Timescale Maintenance Implication (Forgetting-Source Diagnostic)

Direct subsystem-restoration diagnostics on G_U6_DCaAP_STCConsolidated (P2, dev seeds 801-805) prove that structural routing consolidation and synaptic weight consolidation are orthogonal:
- Restoring post-A routing_logits alone recovers -23.1% of P2 forgetting (STC already stabilized routing: L1_ab = 0.029, cos = 0.994).
- Restoring post-A branch_specific readout alone recovers 0.0% of forgetting.
- Restoring post-A dendritic synaptic weights w alone recovers 115.4% of forgetting (0.9100 -> 0.9850, exceeding a_before_b = 0.9750).

Design takeaway for V0_8_0_ADAPTIVE_MAINTENANCE_DESIGN.md: A complete self-refinement / adaptive-maintenance controller must operate on two coupled structural levels -- (1) STC-style routing consolidation to stabilize branch topology and preserve reusable pathways, and (2) importance-weighted synaptic consolidation on w to prevent destructive interference in shared dendritic branches under nonlinear dCaAP computation.

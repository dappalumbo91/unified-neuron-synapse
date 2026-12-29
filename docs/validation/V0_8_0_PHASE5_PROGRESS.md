# v0.8.0 Phase 5 (Track A) — Transferable Learning Progress Log

- **Last Updated:** 2026-12-29 1:16 AM ET (America/Indianapolis, UTC-5)
- **Frozen Protocol:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` (SHA-256 `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`, verified unchanged)
- **Execution Amendment:** `docs/validation/V0_8_0_PHASE5_BATCHED_EXECUTION_AMENDMENT.md` (Option B — opt-in batched `cuda_float64`)
- **Dev Report:** `docs/validation/V0_8_0_PHASE5_DEV_REPORT.md`
- **Draft Acceptance Proposal (NOT ADOPTED):** `docs/validation/V0_8_0_PHASE5_ACCEPTANCE_PROPOSAL_DRAFT.md`
- **Confirmation Seeds (`701–710`):** **UNTOUCHED** (blocked until Owner sign-off on proposed dev-stage fixes and acceptance thresholds).

## Completed Milestones

1. **Full Phase 5 development grid (165/165 records = 60/60 baselines + 105/105 UAN runs, dev seeds `601–605`):** Complete and saved in `docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json`.
   - `U0`–`U6` batched `cuda_float64` wall times: `25.0–37.8 s/exp` (~55 min total for all 105 UAN runs).
2. **Batched `cuda_float64` vs `cpu_float64` reference cross-check (8/8 overlapping UAN runs):**
   - `P1 / U0` seeds `601–605` (5/5) + `P1 / U3` seeds `601–603` (3/3): **8/8 exact matches** (`max_scalar_diff = 0.000e+00`, `max_ctx_diff = 0.000e+00`, `max_route_diff = 0.000e+00`).
3. **Read-only diagnostic of exact-0.500 H3 candidates (`scripts/diagnose_v080_phase5_readout.py`):**
   - Confirmed constant-class collapse (`0/40` Class 0, `40/40` Class 1) driven by uncentered strictly-positive voltage features (`||feat||^2 ≈ 20–30`) + overshooting online SGD (`lr_readout = 0.05`), compounded by `72%–82%` silent trials on P1/P3 Task A, time-collapsed `v_dend_max` on P3, linear-readout XOR limit on P1, and a zero-init uniform-routing symmetry trap in `U6` (`entropy = 1.386 = ln(4)`, `L1 shift = 0.0002`).
   - Affected candidates (`U2`–`U6`) marked **invalid / needs investigation** rather than **Reject**; proposed fixes documented for Damian's approval without modifying code or protocol.
4. **Development selection, Pareto front, draft acceptance proposal, and ledger line 53 (`Refine`, dev-only scope):** Complete.

## Pending Owner Decisions (Before Freezing Acceptance Amendment or Running `701–710`)

1. Approve a bounded dev-stage refinement pass on seeds `601–605` to fix the diagnosed H3 readout overshoot, P1/P3 representation bottlenecks, and `U6` routing symmetry trap?
2. Approve (or adjust) the proposed numerical acceptance thresholds in `docs/validation/V0_8_0_PHASE5_ACCEPTANCE_PROPOSAL_DRAFT.md`.
3. Decide whether `T3_FrozenShared` is a required gate or a diagnostic metric.
4. Decide whether the `mixed_f32_f64` precision audit for Phase 5 state is deferred to a post-Phase-5 pass.

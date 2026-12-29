# v0.8.0 Phase 5 (Track A: Transferable Learning) — Progress Log

**Last Updated:** 2026-12-28 (ET)  
**Machine:** `fsothub` (RTX 5070 12 GB, 32 GB RAM, Python 3.14.4, PyTorch 2.11.0+cu128)

## Status Summary
- [x] **Step 1 (Decisions Recorded):** Added Section 13B (Decisions on Questions 2–9) to `docs/architecture/V0_8_0_PHASE5_SCALE_OUT_DESIGN.md`. Commit `b237ab4` (CI run `52445192532` green). All nine original questions in Section 13 verified byte-identical.
- [x] **Step 2 (Protocol Frozen):** Wrote and froze `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` (commit `952c231`, CI `52445497070` green), then aligned `dt = 0.5 ms, duration_ms = 80.0` (160 steps, matching verified Phase 1–4B solver) pre-experiment before any run (commit `c37bc86`).
  - **Frozen Protocol SHA-256:** `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`
- [x] **Step 3a (Implementation & Unit Tests):** Implemented opt-in Phase 5 transfer suite, routing variants (`fixed_modulo`, `fixed_one_per_dendrite`, `randomized`, `learned`), readout heads (`H0_spike_count`, `H1_branch_tiebreak`, `H3_shared_linear`, `H3_branch_concat`, `H3_branch_specific`), distributed internal context state (`oracle`, `inferred`, `unknown`, `transition`), conventional baselines, and resumable runner in:
  - `src/unified_neuron_synapse/network/phase5_transfer.py`
  - `scripts/run_v080_phase5_transfer.py`
  - `tests/test_phase5_transfer.py` (6 new tests, including live `cpu_float64` vs `cuda_float64` precision audit: max abs diff `1.11e-16` on synaptic weights, `9.37e-17` on readout weights, `2.78e-17` on routing logits, `0.0` on context state)
  - Full test suite: **117 / 117 passed**, hygiene **0 violations**. Commit `ad2026f` (CI run `52447099981` green).
  - Core `integrated_core.py` untouched (100% v0.7.2 non-regression guarantee on Caps 3–5).
- [~] **Step 3b (Development Sweep, Seeds `601..605`):**
  - All 4 conventional baselines completed across all 3 task pairs × 5 dev seeds (60 records).
  - UAN candidates are actively running in background processes with per-seed JSON checkpointing.
- [ ] **Step 3c (Pareto Selection & Acceptance Amendment):** Pending completion of dev sweep `601..605`. Confirmation seeds `701..710` remain strictly untouched.

## Completed Development Results — Conventional Baselines (Seeds `601..605`, 50-epoch full-batch Adam, float32)

| Task Pair | Baseline | Stored Params | Functional DoF | A0 | A1 (After B) | B (A->B) | B (Scratch) | dAULC | Joint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1_NonlinearXOR_TemporalShift` | `Baseline_Linear_Count_8p` | 8 | 4 | 0.485 | 0.510 | 0.500 | 0.550 | -0.028 | 0.505 |
| `P1_NonlinearXOR_TemporalShift` | `Baseline_Linear_TwoWindow_16p` | 16 | 8 | 0.485 | 0.545 | 0.500 | 0.500 | -0.020 | 0.522 |
| `P1_NonlinearXOR_TemporalShift` | `Baseline_MLP_TwoWindow` | 90 | 81 | 0.910 | 0.760 | 0.860 | 0.815 | +0.063 | 0.810 |
| `P1_NonlinearXOR_TemporalShift` | `Baseline_GRU_MeanPool_Audited` | 354 | 345 | 0.680 | 0.850 | 0.775 | 0.665 | +0.117 | 0.813 |
| `P2_Cap7_PartialConflict_Reuse` | `Baseline_Linear_Count_8p` | 8 | 4 | 0.995 | 0.945 | 0.955 | 0.990 | -0.038 | 0.950 |
| `P2_Cap7_PartialConflict_Reuse` | `Baseline_Linear_TwoWindow_16p` | 16 | 8 | 1.000 | 0.925 | 0.965 | 0.995 | -0.028 | 0.945 |
| `P2_Cap7_PartialConflict_Reuse` | `Baseline_MLP_TwoWindow` | 90 | 81 | 1.000 | 0.915 | 0.970 | 1.000 | -0.033 | 0.943 |
| `P2_Cap7_PartialConflict_Reuse` | `Baseline_GRU_MeanPool_Audited` | 354 | 345 | 0.995 | 0.985 | 0.950 | 0.980 | -0.037 | 0.968 |
| `P3_TemporalSequence_OrderTransfer` | `Baseline_Linear_Count_8p` | 8 | 4 | 0.455 | 0.505 | 0.465 | 0.505 | -0.010 | 0.485 |
| `P3_TemporalSequence_OrderTransfer` | `Baseline_Linear_TwoWindow_16p` | 16 | 8 | 0.980 | 0.980 | 1.000 | 1.000 | +0.000 | 0.990 |
| `P3_TemporalSequence_OrderTransfer` | `Baseline_MLP_TwoWindow` | 90 | 81 | 0.980 | 0.985 | 1.000 | 1.000 | +0.000 | 0.993 |
| `P3_TemporalSequence_OrderTransfer` | `Baseline_GRU_MeanPool_Audited` | 354 | 345 | 0.855 | 0.815 | 0.955 | 0.965 | +0.057 | 0.885 |

## Active Background Runs (on `fsothub`)
1. **Authoritative `cuda_float64` dev sweep (all 3 pairs, all 7 UAN candidates, seeds `601..605`):**
   - PID: `17164`
   - Log: `$env:TEMP\phase5_dev_cuda.log` (stderr: `$env:TEMP\phase5_dev_cuda.err.log`)
   - Checkpoint JSON: `docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json`
2. **Scientific-reference `cpu_float64` dev sweep (`P1_NonlinearXOR_TemporalShift`, `U0_FixedModulo_H0` and `U3_FixedK4_H3_BranchConcat`, seeds `601..605`):**
   - PID: `23824`
   - Log: `$env:TEMP\phase5_dev_cpu_ref.log` (stderr: `$env:TEMP\phase5_dev_cpu_ref.err.log`)
   - Checkpoint JSON: `docs/validation/V0_8_0_PHASE5_DEV_CPU_REF.json`

## Exact Resume Instructions
1. Check running PIDs and logs in PowerShell 7 from the repo root:
   ```powershell
   Get-Process -Id 17164,23824 -ErrorAction SilentlyContinue
   Get-Content (Join-Path $env:TEMP 'phase5_dev_cuda.log') -Tail 20
   Get-Content (Join-Path $env:TEMP 'phase5_dev_cpu_ref.log') -Tail 20
   ```
2. If either process stopped before finishing all dev seeds, resume safely from the existing JSON checkpoint (already-completed seeds are skipped automatically):
   ```powershell
   python scripts/run_v080_phase5_transfer.py --stage dev --precision cuda_float64 --resume
   ```
   (For faster scientific-reference development iteration on `cpu_float64`, verified identical to `cuda_float64` within `1.11e-16`, pass `--precision cpu_float64 --out docs/validation/V0_8_0_PHASE5_DEV_CPU_REF.json --resume`.)
3. Once dev seeds `601..605` finish, perform Pareto selection per Section 7 of `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md`, freeze numerical acceptance criteria in `docs/validation/V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` (with Damian's sign-off on Open Questions 1–3), and only then run `--stage confirm` on seeds `701..710`.

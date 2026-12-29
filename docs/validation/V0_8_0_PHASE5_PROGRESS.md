# v0.8.0 Phase 5 (Track A) — Transferable Learning Progress Log

- **Last Updated:** 2026-12-29 12:12 AM ET (America/Indianapolis, UTC-5)
- **Frozen Protocol:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` (SHA-256 `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`, verified unchanged)
- **Execution Amendment:** `docs/validation/V0_8_0_PHASE5_BATCHED_EXECUTION_AMENDMENT.md` (Option B — opt-in batched `cuda_float64`)
- **Verification & Profiling Report:** `docs/validation/V0_8_0_PHASE5_BATCHED_EXECUTION_REPORT.md`
- **Confirmation Seeds (`701–710`):** UNTOUCHED (blocked until development selection and Owner sign-off on `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md`).

## Completed Milestones

1. **Conventional baselines on dev seeds `601–605` (60/60 records):** Complete and preserved in `docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json` (backup also saved in `%TEMP%\phase5_dev_cuda_scalar_backup\`).
2. **Stopped unoptimized scalar CUDA dev sweep (PID `17164`):** Stopped cleanly per Owner Option B decision after backing up checkpoint and log.
3. **Implemented opt-in batched `cuda_float64` execution:**
   - `src/unified_neuron_synapse/network/phase5_transfer_batched.py` (`BatchedPhase5TransferNetwork`, `run_uan_transfer_batch`, chunked `evaluate_trials_batch`)
   - `scripts/run_v080_phase5_transfer.py` updated with `--batched` and `--batch-size N` (scalar path preserved as default)
   - `tests/test_phase5_transfer.py` expanded with 3 batched unit tests (**120/120 pytest tests pass**, hygiene 0 violations).
4. **Passed all numerical parity, isolation, and throughput profiling gates:**
   - Scalar CUDA vs Batched CUDA vs CPU float64: 100% prediction/context match, weights within `6.22e-15`, voltages within `4.59e-11 mV`.
   - Isolation & batch-order invariance: exact `0.0` across all state tensors.
   - Profiling: `98.67x` speedup at `B=60`, `158.79x` at `B=105`, `9.33 MB` PyTorch peak VRAM (coexisting safely with Ollama).

## Active Background Processes on `fsothub`

| PID | Role | Command | Log | Checkpoint JSON |
|---|---|---|---|---|
| `28880` | Full Phase 5 dev grid (batched `cuda_float64`, `--batch-size 15`, effective GPU `B=60`) | `python -u scripts\run_v080_phase5_transfer.py --stage dev --precision cuda_float64 --resume --batched --batch-size 15` | `%TEMP%\phase5_dev_cuda_batched.log` (err: `%TEMP%\phase5_dev_cuda_batched.err.log`) | `docs/validation/V0_8_0_PHASE5_DEV_RESULTS.json` |
| `23824` | `cpu_float64` scientific reference (`P1`, `U0` & `U3`, seeds `601–605`) | Started 2026-12-28 11:15 PM ET (3+ seeds of `U0` already complete) | `%TEMP%\phase5_dev_cpu_ref.log` | `docs/validation/V0_8_0_PHASE5_DEV_CPU_REF.json` |

## Exact Resume / Next-Step Instructions

1. **Check background processes & logs on `fsothub`:**
   ```powershell
   Get-Process -Id 28880,23824 -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,CPU,StartTime
   Get-Content "$env:TEMP\phase5_dev_cuda_batched.log" -Tail 25
   Get-Content "$env:TEMP\phase5_dev_cpu_ref.log" -Tail 15
   ```
2. **If PID `28880` exited early, resume safely (incremental checkpointing skips completed records):**
   ```powershell
   python -u scripts\run_v080_phase5_transfer.py --stage dev --precision cuda_float64 --resume --batched --batch-size 15
   ```
3. **Once all 165 dev records (60 baselines + 105 UAN) are in `V0_8_0_PHASE5_DEV_RESULTS.json`:**
   - Cross-check `P1 / U0` and `P1 / U3` batched `cuda_float64` results against `V0_8_0_PHASE5_DEV_CPU_REF.json`.
   - Perform development selection per Section 13B (simplest candidate meeting gates, Pareto across capability, params, state, compute, memory).
   - Draft proposed numerical acceptance thresholds for Owner sign-off (do **NOT** freeze `V0_8_0_PHASE5_ACCEPTANCE_AMENDMENT.md` and do **NOT** run seeds `701–710` until Damian approves).
   - Append ledger line 53 (keeping lines 1–52 byte-identical), run `pytest` + `scripts/check_hygiene.py`, commit, push, and verify CI.

# v0.8.0 Phase 5 — Batched CUDA float64 Verification & Profiling Report

- **Date:** 2026-12-29 (America/Indianapolis, UTC-5)
- **Hardware:** Windows PC `fsothub`, NVIDIA GeForce RTX 5070 (12,227 MiB VRAM, shared with Ollama `llama-server.exe`), 32 GB RAM
- **Software:** Python 3.14.4, PyTorch 2.11.0+cu128
- **Module:** `src/unified_neuron_synapse/network/phase5_transfer_batched.py`
- **Verification Scripts:** `scripts/verify_v080_phase5_batched.py`, `scripts/profile_v080_phase5_batched.py`
- **Frozen Protocol SHA-256 (verified unchanged):** `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`

## 1. Architecture Summary

`BatchedPhase5TransferNetwork` batches across `B` independent experiments (leading batch dimension `B`) on `float64` CUDA (or CPU) tensors with zero per-step CPU–GPU synchronization:

- Each member `b in 0..B-1` retains completely independent input LIF state (`[B, 4]`), output compartmental AdEx state (`[B, num_out, K+2]`), synaptic weights `w [B, E]`, STP `(u, x, last_stp_t_ms) [B, E]`, receptor buffers `[B, E]`, fixed-slot delayed arrival ring buffer `[B, E, Q]`, A5 STDP traces `(p, r, e) [B, E]`, channel permutation `[B, 4]`, learned routing logits `[B, 4, K]`, readout parameters `ro_W / ro_b`, and distributed context state/prototypes/counts.
- Per-neuron AdEx adaptive substepping (`n_sub = 4` when `v_AIS > v_thresh - 6*Delta_T`, else `n_sub = 1`) is evaluated per individual neuron via masked `torch.where`, eliminating `torch.any` cross-member coupling and CPU–GPU syncs while preserving exact scalar substepping semantics.
- `ThreeFactorSTDP` sub-step chronological event pairing (0, 1, or 2 events per step, including simultaneous `|t_pre - t_post| <= 1e-12` handling) is fully vectorized on `[B, E]`.
- During `evaluate_trials_batch` (`learn=False`), fixed-weight neural forward passes are independent across trials and executed in GPU chunks (`eval_chunk_size = 600`), while context EMA and readout predictions are applied in exact sequential trial order per member.

## 2. Numerical & Behavioral Parity Table

Comparison across **Scalar `cuda_float64`**, **Batched `cuda_float64` (`B=3`)**, and **Scalar `cpu_float64`** on identical configs and seeds (`601–603`, 3 `train_a` + 3 `train_b` + 2 inferred-context `test_b` trials per seed; `n_sc_gpu = 2` for 32-edge `U6`, `3` for `U0/U3/U5`):

| Task Pair | Config | Pred & Ctx Match (Sc/CPU) | Weight Bounds `[0.05, 2.0]` | Max `|dV|` Sc vs Bt (mV) | Max `|dV|` CPU vs Bt (mV) | Max `|dw|` Sc vs Bt | Max `|dw|` CPU vs Bt | Max `|de|` Sc vs Bt | Max `|du|` / `|dx|` Sc vs Bt | Max `|dro_W|` Sc vs Bt | Max `|droute|` / `|dctx|` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `P1_NonlinearXOR_TemporalShift` | `U0_FixedModulo_H0` | 100% / 100% | Pass | `3.27e-13` | `1.96e-12` | `5.33e-15` | `6.00e-15` | `1.00e-13` | `0.0` / `5.55e-17` | `0.0` | `0.0` / `0.0` |
| `P2_Cap7_PartialConflict_Reuse` | `U3_FixedK4_H3_BranchConcat` | 100% / 100% | Pass | `5.26e-13` | `6.25e-13` | `1.89e-15` | `2.22e-15` | `3.71e-14` | `1.11e-16` / `5.55e-17` | `4.40e-14` | `0.0` / `0.0` |
| `P3_TemporalSequence_OrderTransfer` | `U5_RandomK4_H3_BranchConcat` | 100% / 100% | Pass | `2.59e-11` | `4.59e-11` | `4.88e-15` | `6.22e-15` | `6.30e-13` | `0.0` / `0.0` | `6.29e-14` | `0.0` / `0.0` |
| `P1_NonlinearXOR_TemporalShift` | `U6_LearnedK4_H3_BranchSpecific` | 100% / 100% | Pass | `1.99e-13` | `1.85e-13` | `4.44e-16` | `7.77e-16` | `0.0` | `0.0` / `5.55e-17` | `1.25e-16` | `6.09e-17` / `0.0` |

**Explanation of residual differences:** All synaptic weights, readout weights, routing logits, STP states, STDP eligibility traces, and context states agree to `1e-13`–`1e-17` (float64 machine precision). The `2.59e-11`–`4.59e-11 mV` voltage difference on `P3/U5` arises from floating-point rounding between `torch.linalg.solve` (LU factorization) and the mathematically identical analytical Schur-complement solve during steep AdEx exponential upswings; it produces zero spike-time or classification divergence.

## 3. Cross-Member Isolation & Batch-Order Invariance

Tested on `U6_LearnedK4_H3_BranchSpecific` (`cuda_float64`, `B=4`, 5 online learning trials) by heavily perturbing member 0 (`w[0] = 1.99`, `routing_logits[0] = 2.5`, different input trial) and by reversing batch order:

| Test | Max Abs Diff on Unperturbed Members / Reversed Batch | Status |
|---|---|---|
| Perturb member 0 -> others `w` | `0.0` | PASS (bit-exact) |
| Perturb member 0 -> others `v_out` | `0.0` | PASS (bit-exact) |
| Perturb member 0 -> others `ro_W` | `0.0` | PASS (bit-exact) |
| Perturb member 0 -> others `routing_logits` | `0.0` | PASS (bit-exact) |
| Perturb member 0 -> others `context_state` | `0.0` | PASS (bit-exact) |
| Reverse batch order -> `w` | `0.0` | PASS (bit-exact) |
| Reverse batch order -> `ro_W` | `0.0` | PASS (bit-exact) |

## 4. Performance & Memory Profiling Table

Workload: `U3_FixedK4_H3_BranchConcat`, `P1_NonlinearXOR_TemporalShift`, 5 online `train_a` trials per experiment (`T=160` steps, 6 neurons = 4,800 neuron-steps/experiment), identical measurement boundaries with warmup + `torch.cuda.synchronize()`.

- **Idle GPU memory (Ollama `llama-server.exe` + Windows desktop):** `11,375 / 12,227 MiB` (idle GPU util `21%`).

| Mode | Batch Size `B` | Wall Total (s) | Wall / Exp (s) | Est. Full 1310-Trial Exp (s) | Exps / s | Neuron-Steps / s | PyTorch Peak Mem (MB) | `nvidia-smi` Used (MiB) | GPU Util (%) | Speedup vs Scalar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scalar_cuda_float64` | 1 | 22.038 | 22.038 | 5,774.0 | 0.045 | 217.8 | 8.248 | 11,644 | 30 | 1.00x |
| `batched_cuda_float64` | 1 | 17.306 | 17.306 | 4,534.1 | 0.058 | 277.4 | 8.255 | 11,642 | 30 | 1.27x |
| `batched_cuda_float64` | 5 | 17.100 | 3.420 | 896.0 | 0.292 | 1,403.5 | 8.282 | 11,636 | 25 | 6.44x |
| `batched_cuda_float64` | 10 | 16.972 | 1.697 | 444.7 | 0.589 | 2,828.1 | 8.335 | 11,640 | 10 | 12.98x |
| `batched_cuda_float64` | 15 | 13.737 | 0.916 | 239.9 | 1.092 | 5,241.4 | 8.371 | 11,642 | 11 | 24.06x |
| `batched_cuda_float64` | 21 | 13.572 | 0.646 | 169.3 | 1.547 | 7,427.1 | 8.439 | 11,642 | 11 | 34.10x |
| `batched_cuda_float64` | 35 | 13.565 | 0.388 | 101.5 | 2.580 | 12,384.8 | 8.595 | 11,642 | 9 | 56.86x |
| `batched_cuda_float64` | 60 | 13.402 | 0.223 | 58.5 | 4.477 | 21,490.0 | 8.846 | 11,642 | 11 | **98.67x** |
| `batched_cuda_float64` | 105 | 14.573 | 0.139 | 36.4 | 7.205 | 34,585.6 | 9.332 | 11,642 | 10 | **158.79x** |

**Scaling observation:** Throughput scales nearly linearly with `B` up to `B=105` (`158.79x` speedup) with only `+1.08 MB` additional PyTorch GPU memory (`8.25 -> 9.33 MB`), safely coexisting with Ollama on the 12 GB RTX 5070. Combined with chunked `learn=False` evaluation batching (`eval_chunk_size = 600`) and 4-condition batching (`B = 4 * 15 = 60` per candidate), each candidate's full 15-experiment sweep (3 pairs x 5 seeds) completes in ~7 minutes instead of ~24 hours.

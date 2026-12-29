# v0.8.0 Phase 5 — Batched CUDA float64 Execution Amendment

- **Date:** 2026-12-29 (America/Indianapolis, UTC-5)
- **Author:** Damian Arthur Palumbo (Decision Option B, 2026-12-28 11:32 PM ET)
- **Status:** Active Execution Implementation Amendment (does not modify frozen protocol)
- **Frozen Protocol Reference:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md`
- **Frozen Protocol SHA-256 (unchanged):** `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`

## 1. Purpose

Per Owner Decision Option B (2026-12-28 11:32 PM ET), Phase 5 retains `cuda_float64` as the primary learning execution mode and `cpu_float64` as the scientific reference, while introducing an opt-in batched `cuda_float64` execution implementation (`BatchedPhase5TransferNetwork` and `run_uan_transfer_batch`, enabled via `--batched --batch-size N`) to eliminate per-step Python/CUDA kernel-launch and synchronization overhead.

## 2. Preserved Protocol Invariants

The following frozen protocol commitments remain strictly unchanged:

1. **Disjoint Seed Groups:** Development seeds `601–605`; confirmation seeds `701–710` (untouched during development and batching optimization).
2. **Separate Seed Fields:** `model_init_seed`, `data_gen_seed`, and `env_seed` recorded separately per run.
3. **Precision Policy:** `cuda_float64` primary learning mode, `cpu_float64` scientific reference; pure `float32_inference_only` online learning remains prohibited (`PrecisionPolicyError`).
4. **Scalar Reference Preserved:** `src/unified_neuron_synapse/network/phase5_transfer.py` and all v0.7.2 default core modules remain unmodified and available as the scalar reference.
5. **Equation & Ordering Fidelity:** Identical Backward Euler compartmental neuron equations, per-neuron AdEx adaptive substepping (1 vs 4 substeps per individual neuron without cross-member coupling), Tsodyks–Markram STP release and release-time weight capture, single-delay arrival queue, chronological sub-step `ThreeFactorSTDP` event pairing, A5 modulator weight bounds `[0.05, 2.0]`, readout updates, learned routing updates, and distributed context inference.

## 3. Isolation & Verification Gates

Before executing the full development grid, the batched implementation passed all verification gates documented in `docs/validation/V0_8_0_PHASE5_BATCHED_EXECUTION_REPORT.md`:

- **Scalar CUDA vs Batched CUDA vs CPU float64 parity** across `P1`, `P2`, `P3` and `U0`, `U3`, `U5`, `U6`: 100% identical predictions and context decisions, synaptic weights within `6.22e-15`, readout weights within `8.11e-14`, routing logits within `6.09e-17`, voltages within `4.59e-11 mV`.
- **Cross-member isolation:** Perturbing batch member 0 (weights, routing logits, and input trial) produces exact `0.0` difference across all state tensors of members `1..B-1`.
- **Batch-order invariance:** Reversing batch order produces exact `0.0` difference for every member.
- **Throughput gain:** `98.67x` speedup at `B=60` and `158.79x` at `B=105` over scalar `cuda_float64`, plus chunked `learn=False` evaluation batching.

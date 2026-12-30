# Phase 5C.5 WP1 — Evaluation-State Isolation Report

**Date:** 2026-12-30 (America/Indianapolis)
**Status:** Development only (seeds 801–805, 811–815, 821–825; confirmation seeds **901–910 remain locked**; no freeze, no tag).
**Source artifacts:** `src/unified_neuron_synapse/network/eval_isolation.py`, `tests/test_phase5c5_eval_isolation.py`, `scripts/run_v080_phase5c5_wp1_eval_isolation.py`, `docs/validation/V0_8_0_PHASE5C5_WP1_EVAL_ISOLATION.json`.
**Default-path parity:** `phase5_transfer.py` and `phase5_transfer_batched.py` were **not modified** (0.0 diff vs `c6c8ea0` / `d5248b6`). All evaluation modes are opt-in.

## 1. Protocol Decision & Three Opt-In Evaluation Modes

Following Damian's decision not to blanket-reset `context_state` (which would erase legitimate learned context adaptation), `eval_isolation.py` distinguishes **persistent learned state**, **transient inference state**, and **independent evaluation episodes** via SHA-256-verified snapshots (`capture_network_snapshot` / `restore_network_snapshot`):

1. **Independent evaluation (`evaluate_independent`) — PRIMARY RETENTION MEASURE:**
   Every evaluation branch forks an identical post-training snapshot (weights, routing logits, consolidation anchors/tags, context prototypes/counts, feature EMA, and `context_state` EMA). Branches cannot contaminate one another's mutable runtime state, and evaluation order cannot change results.
2. **Continuous-stream evaluation (`evaluate_continuous_stream`):**
   `context_state` persists intentionally across a declared, fully recorded sequence of task/context transitions (e.g., `B -> A -> B`), measuring live adaptation to context switches. Repeating an identical stream under deterministic execution reproduces identical results.
3. **Oracle evaluation (`evaluate_oracle`):**
   Runs with oracle context supplied in its own independent post-training clone, measuring upper-bound context performance without contaminating any inferred-context branch.

**Why Independent Mode is the Primary Retention Measure:**
Retention asks how well Task A performance is preserved immediately after Task B training without confounding from how many or in what order diagnostic probes were run. Independent mode preserves the authentic post-Task-B `context_state` (no blanket reset) while guaranteeing branch-order invariance and zero oracle-to-inferred contamination. Historical 5C.3 evaluation order (`evaluate_historical_5c3_compat`) is preserved unchanged for compatibility auditing.

## 2. Required Unit Tests (`tests/test_phase5c5_eval_isolation.py`)

All 3 test suites (**3/3 passed**) verify:
- Branch-order invariance: `[A, B]` vs `[B, A]` produce identical independent results.
- Oracle isolation: running oracle evaluation before inferred evaluation cannot alter inferred results.
- Identical post-training snapshot SHA-256 before every independent branch.
- Continuous-stream state persistence, full sequence logging, and deterministic replay.
- Exact scalar (`Phase5TransferNetwork`) vs batched (`BatchedPhase5TransferNetwork`) parity.

## 3. Canonical 15-Seed P2 Results Under All Evaluation Modes

Canonical settings: `context_signature_mode="pair_focused"`, `context_infer_temp=0.05`, `weight_fast_clip=1.0` for full-plasticity variants, dev seeds `801–805, 811–815, 821–825` (runtime: 289.9s).

| Config | Joint (Indep) | Forgetting Indep (mean ± sd, >0.03) | Fresh 821–825 Indep | Forgetting Stream (B→A→B) | Forgetting Hist 5C.3 | Forgetting Oracle | ΔAULC [95% CI] (+/15) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B2_1_H_selective_tag_q50_p2` | 0.9492 | +0.0300 ± 0.0445 (6/15) | +0.0700 | +0.0283 | +0.0300 | +0.0167 | +0.0617 [+0.0315, +0.0918] (13/15) |
| `H_FullPlast_SelTag_dcaapM` | 0.9542 | +0.0233 ± 0.0458 (6/15) | +0.0450 | +0.0233 | +0.0233 | +0.0133 | +0.0583 [+0.0201, +0.0966] (11/15) |
| `H_FullPlast_SelTag` | 0.9483 | +0.0317 ± 0.0417 (6/15) | +0.0600 | +0.0333 | +0.0317 | +0.0184 | +0.0688 [+0.0365, +0.1010] (14/15) |
| `H_WC_CtxFastSlow_existing` | 0.9417 | +0.0267 ± 0.0334 (4/15) | +0.0500 | +0.0267 | +0.0267 | +0.0167 | +0.0446 [+0.0077, +0.0815] (12/15) |
| `H_SharedKB_SelTag` | 0.9317 | +0.0633 ± 0.0597 (10/15) | +0.1050 | +0.0650 | +0.0633 | +0.0634 | +0.0625 [+0.0288, +0.0962] (13/15) |
| `H_SharedKB_FullPlast_SelTag` | 0.9250 | +0.0750 ± 0.0582 (11/15) | +0.1100 | +0.0750 | +0.0750 | +0.0717 | +0.0675 [+0.0332, +0.1018] (14/15) |
| `H_SharedKB_SelTag_dcaapM` | 0.9358 | +0.0550 ± 0.0455 (10/15) | +0.0550 | +0.0500 | +0.0550 | +0.0417 | +0.0500 [+0.0041, +0.0959] (9/15) |
| `H_SharedKB_FullPlast_dcaapM` | 0.9350 | +0.0567 ± 0.0495 (11/15) | +0.0600 | +0.0550 | +0.0567 | +0.0533 | +0.0554 [+0.0116, +0.0992] (10/15) |
| `H_routing_only` | 0.9300 | +0.0717 ± 0.0462 (12/15) | +0.1000 | +0.0733 | +0.0717 | +0.0700 | +0.0783 [+0.0451, +0.1115] (14/15) |
| `G_routing_only` | 0.9317 | +0.0783 ± 0.0490 (11/15) | +0.1100 | +0.0783 | +0.0783 | +0.0717 | +0.0754 [+0.0379, +0.1129] (13/15) |
| `G_WeightOnly_CtxFS` | 0.9392 | +0.0283 ± 0.0604 (6/15) | +0.0700 | +0.0283 | +0.0283 | +0.0234 | +0.0442 [+0.0027, +0.0856] (10/15) |
| `H_WC_FastSlow_nonctx` | 0.9325 | +0.0167 ± 0.0309 (4/15) | +0.0250 | +0.0150 | +0.0167 | +0.0150 | +0.0308 [-0.0092, +0.0709] (9/15) |

## 4. Key Scientific Findings

- **Retention instability is genuine, not an evaluation-order artifact:** Independent mode matches the historical 5C.3 order across all 12 configs because Task B training ends at `context_state ≈ [0, 1]`.
- **`B2_1_H_selective_tag_q50_p2`:** Joint 0.9492, independent forgetting **+0.0300 ± 0.0445** (6/15 seeds > 0.030; fresh seeds 821–825 **+0.0700**), continuous-stream forgetting +0.0283, ΔAULC **+0.0617** [0.0315, 0.0918] (13/15 positive).
- **`H_FullPlast_SelTag_dcaapM`:** Joint 0.9542, independent forgetting **+0.0233 ± 0.0458** (6/15 > 0.030; fresh +0.0450), stream +0.0233.
- **SharedKB variants:** Independent forgetting remains **+0.0550 to +0.0750**.
- **Conclusion:** Consolidation candidates remain development research candidates; none is selected as final prior to resolving seed-to-seed retention stability.

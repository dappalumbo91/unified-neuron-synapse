# v0.8.0 Phase 2 — Integrated Core & Capabilities 3–5 Regression Report

**Status:** Complete — **Phase 2 Gate PASSED** (proceed to Phase 3: Continual Learning & Consolidation)
**Architecture Version:** `v0.8.0-phase2`
**Precision Path:** Verified `cpu_float64` scientific reference (`PrecisionPolicy(mode="cpu_float64")`)
**Design Specification:** `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md`
**Frozen Protocol & Baselines:** `docs/validation/V0_7_2_VALIDATION_PROTOCOL.md` (SHA-256 `ce75431707d10d1a15f4fd356921630abead10b342a81d05167dc41568b33c9d`)
**Raw Results Artifact:** `docs/validation/V0_8_0_PHASE2_REGRESSIONS.json`
**Date:** 2026-12-28

---

## 1. Architecture Summary

Phase 2 unites the validated `v0.7.2` computational mechanisms into a single configuration-driven implementation in `src/unified_neuron_synapse/network/integrated_core.py`:

- **Configuration & serialization:** `IntegratedNetworkConfig` composes `UnitMechanismConfig`, `AdaptationMechanismConfig`, `PlasticityMechanismConfig`, `CoordinationMechanismConfig`, `ConsolidationHookConfig`, `LayerConfig`, `RoutingConnectionConfig`, `ReadoutHeadConfig`, `SolverConfig`, and `precision_policy`. All configs validate on construction and round-trip cleanly via `to_json()` / `from_json()`.
- **Configurable organization:** supports arbitrary numbers of layers, columns per layer, units per column, dendritic subunits (`num_dendrites in {1, 2, 4}` or point-neuron `0`), and explicit routing patterns (`all_to_all`, `one_to_one`, `feed_forward`, `lateral`, `recurrent`, `skip`) with configurable synaptic delays.
- **Modular readouts:** `ModularReadoutHead` supports `spike_count`, `rate`, `membrane_peak`, and `linear_projection` heads attached to designated layer/column subsets and selectable by head name per trial.
- **Precision policy integration:** wired to Phase 1 `PrecisionPolicy` with `cpu_float64` as the default. Requesting `float32_inference_only` with online learning (`a5_enabled=True` or `learn=True`) raises `PrecisionPolicyError`; verified `mixed_f32_f64` remains available as an explicit opt-in mode.
- **Phase 3 extension hooks:** `ConsolidationHook` provides clean no-op lifecycle hooks (`on_network_init`, `filter_weight_update`, `on_trial_end`, `on_task_boundary`) so Phase 3 continual-learning mechanisms (fast/slow weights, importance protection, context-gated sub-populations, budgeted replay) plug into the core without rewriting it.

---

## 2. Independent Mechanism Switch Matrix

Every mechanism is independently switchable via configuration for controlled ablations:

| Mechanism | Config Flag | Default | Ablation Mode | Verified in Unit Tests |
|---|---|---:|---|---|
| `K2` compartmental units | `LayerConfig.unit.compartmental` | `True` (`num_dendrites=2`) | Point neuron `P0` (`num_dendrites=0`, soma routing) | `test_k2_compartmental_vs_point_p0_switch` |
| `A5` three-factor STDP | `plasticity.a5_enabled` | `True` (`eta_eff=0.04`, `e_clip=2.0`) | Fixed weights (`plastic_edges=0`) | `test_a5_plasticity_switch_on_and_off` |
| `STP` short-term plasticity | `adaptation.stp_enabled` | `True` (`u=0.35`, `tau_d=150ms`) | Fixed release (`u=1.0`, no facilitation) | `test_stp_and_adex_independent_switches` |
| `AdEx` spike-frequency adaptation | `adaptation.adex_enabled` | `True` (`b_ais>0`, `a_ais>0`) | Non-adapting (`b_ais=0`, `a_ais=0`) | `test_stp_and_adex_independent_switches` |
| `OP4a` neuromodulation | `coordination.op4a_enabled` | `True` (ACh + mGluR channels) | Zeroed channels / no-op setter | `test_op4a_and_op4b_coordination_switches` |
| `OP4b` VIP→SST→Pyr gating | `coordination.op4b_enabled` | `True` (VIP+SST per column) | No gating interneurons or SST edges | `test_op4a_and_op4b_coordination_switches` |
| Phase 3 consolidation | `consolidation.enabled` | `False` (hook only) | Custom `ConsolidationHook` subclass | `test_consolidation_hook_extension_interface` |

---

## 3. Explicit Parameter, Compartment, and Edge Accounting

Reported directly by `IntegratedLearningNetwork.accounting()`:

| Configuration | Neurons (In / Col / Coord) | Total Compartments | Directed Edges | Plastic Edges | Coord Edges | Readout Params | Trainable Params | Total Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cap 3 `Integrated_Core_A5` | 4 (2 / 2 / 0) | 10 | 8 | 8 | 0 | 0 | 8 | 8 |
| Cap 3 `Integrated_Core_A5_OP4ab` | 6 (2 / 2 / 2) | 16 | 11 | 8 | 3 | 0 | 8 | 11 |
| Cap 3 `Ablation_A5_Off` | 4 (2 / 2 / 0) | 10 | 8 | 0 | 0 | 0 | 0 | 8 |
| Cap 4 `Integrated_STP_AdEx` | 3 (2 / 1 / 0) | 6 | 2 | 0 | 0 | 0 | 0 | 2 |
| Cap 4 `Ablation_Fixed` | 3 (2 / 1 / 0) | 6 | 2 | 0 | 0 | 0 | 0 | 2 |
| Cap 5 `Integrated_Core_A5` | 6 (4 / 2 / 0) | 12 | 8 | 8 | 0 | 0 | 8 | 8 |
| Cap 5 `Ablation_STP_Only` | 6 (4 / 2 / 0) | 12 | 8 | 0 | 0 | 0 | 0 | 8 |
| Cap 5 `Ablation_Fixed` | 6 (4 / 2 / 0) | 12 | 8 | 0 | 0 | 0 | 0 | 8 |

---

## 4. Capabilities 3–5 Regression Results vs `v0.7.2` Baselines

All regressions ran in verified `cpu_float64` across the frozen 10-seed protocol (`seeds 101–110`, total wall time `1538.5 s`).

### 4.1 Capability 3 — `A5` STDP Delayed Sequence Regression (Fresh Held-Out Streams)

- **Gate:** Fresh ID `>= 0.85`, Fresh OOD `>= 0.80`, `>= 8/10` seeds `> 0.75` on both.

| Condition | Fresh ID Mean ± SD | Fresh OOD Mean ± SD | Seeds `> 0.75` (both) | Δ vs `v0.7.2` (ID / OOD) | Gate |
|---|---:|---:|---:|---:|---|
| `v0.7.2` baseline (`float64`) | `0.9163` | `0.8925` | `8/10` | — | Reference |
| **`Integrated_Core_A5`** | **`0.9163 ± 0.0547`** | **`0.8925 ± 0.0852`** | **`8/10`** | `+0.0000 / +0.0000` | **PASS** |
| `Integrated_Core_A5_OP4ab` | `0.9163 ± 0.0547` | `0.8925 ± 0.0852` | `8/10` | `+0.0000 / +0.0000` | **PASS** |
| `Ablation_A5_Off` | `0.5113 ± 0.0630` | `0.5288 ± 0.0457` | `0/10` | — | Ablation (expected chance) |

### 4.2 Capability 4 — `STP-AdEx` Fast Adaptation Regression (Fresh Streams)

- **Gate:** Pre-shift `>= 0.85`, steady-state `>= 0.80`, margin `>= +0.15` over fixed-synapse ablation, `>= 8/10` seeds recover.

| Condition | Pre-Shift Mean ± SD | Immediate Post-Shift | Steady-State Mean ± SD | Mean Recovery Time | Seeds Recovered (`>= 0.80`) | Gate |
|---|---:|---:|---:|---:|---:|---|
| `v0.7.2` baseline (`float64`) | `0.9875` | `0.9000` | `0.9983` | `24.0 ms` | `10/10` | Reference |
| **`Integrated_STP_AdEx`** | **`0.9875 ± 0.0049`** | **`0.9000 ± 0.0833`** | **`0.9983 ± 0.0035`** | **`24.0 ms`** | **`10/10`** | **PASS** |
| `Ablation_Fixed` | `0.9630 ± 0.0121` | `0.5000 ± 0.0000` | `0.5000 ± 0.0000` | `None` | `0/10` | Margin `+0.4983` |

### 4.3 Capability 5 — Delayed Association Regression (25 / 50 / 100 ms)

- **Gate:** Mean accuracy `>= 0.85` at 50 ms AND `>= 0.75` at 100 ms.

| Condition | 25 ms Mean ± SD | 50 ms Mean ± SD | 100 ms Mean ± SD | Seeds `>= 0.75` (25 / 50 / 100 ms) | Gate |
|---|---:|---:|---:|---:|---|
| `v0.7.2` baseline (`float64`) | `0.9617` | `0.9517` | `0.9467` | `10 / 10 / 10` | Reference |
| **`Integrated_Core_A5`** | **`0.9617 ± 0.0273`** | **`0.9517 ± 0.0319`** | **`0.9467 ± 0.0270`** | **`10 / 10 / 10`** | **PASS** |
| `Ablation_STP_Only` | `0.5217 ± 0.0653` | `0.5150 ± 0.0951` | `0.5117 ± 0.0676` | `0 / 0 / 0` | Ablation (chance) |
| `Ablation_Fixed` | `0.4633 ± 0.0684` | `0.4950 ± 0.0930` | `0.5083 ± 0.0806` | `0 / 0 / 0` | Ablation (chance) |

---

## 5. Phase 2 → Phase 3 Gate Verdict

- **Cap 3 Regression:** **PASS** (exact parity with `v0.7.2`, both with and without `OP4a/OP4b` enabled).
- **Cap 4 Regression:** **PASS** (exact parity with `v0.7.2`, `+0.4983` margin over fixed ablation, `24.0 ms` recovery, `10/10` seeds).
- **Cap 5 Regression:** **PASS** (exact parity with `v0.7.2` at 25, 50, and 100 ms, `10/10` seeds `>= 0.75`).
- **Precision Safety:** Verified `cpu_float64` default enforced; `float32_inference_only` online learning blocked by `PrecisionPolicyError`.
- **Verdict:** **Phase 2 Gate PASSED.** Proceed to **v0.8.0 Phase 3 — Continual Learning & Consolidation** (fast/slow weights, importance-protected plasticity, context-gated sub-populations, and budgeted replay targeting Cap 7 `partial_conflict` first, then `full_reversal`).

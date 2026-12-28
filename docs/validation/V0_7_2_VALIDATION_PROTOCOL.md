# v0.7.2 Pre-v0.8.0 Validation Protocol (Frozen Pre-Registration)

**Status:** Frozen prior to executing WP1–WP3 benchmarks  
**Target Version:** `v0.7.2`  
**Base Version (Immutable):** `v0.7.1` (commit `ae1e911b65a3313bd5c0a85dc10721c4823cc816`)  
**Repository:** `dappalumbo91/unified-neuron-synapse`  
**Hardware:** Local workstation `fsothub` (NVIDIA GeForce RTX 5070 12 GB VRAM, Python 3.14.4, PyTorch 2.11.0+cu128)  
**Governing Objective:** Validate numerical precision safety, regression stability, and associative/generalization/continual-learning behavior of the `v0.7.1` remediated learning mechanisms (`A5` bounded-step + subthreshold eligibility three-factor STDP and corrected `STP-AdEx` adaptation) before designing and entering the `v0.8.0` Integrated Learning Architecture phase toward a general-purpose AI architecture.

---

## 0. Strict Preservation & Integrity Rules

1. **Immutability of `v0.7.0` and `v0.7.1`:** Commit `ae1e911b65a3313bd5c0a85dc10721c4823cc816`, tags `v0.7.0` and `v0.7.1`, `manifests/RELEASE_v0.7.1_SHA256.json`, `docs/validation/V0_7_1_REMEDIATION_REPORT.md`, all `V0_7_0_*.json` and `V0_7_1_*.json` artifacts, and lines 1–40 of `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (SHA-256 `0edbbc23846073b39d000fe6865d9022d833b12dbe5d2adead7c5dd5f11d0d68`) MUST remain byte-identical.
2. **Pre-registration:** All acceptance thresholds, RNG seed streams, and evaluation budgets below are fixed before running WP1–WP3.
3. **Zero fabrication / negative findings preserved:** Every measured value, per-seed outcome, and failure is recorded verbatim. In Cap 7, low forgetting MUST NEVER be interpreted as successful stability unless Task 2 acquisition passes its preregistered threshold (`Acc_T2 >= 0.70`).
4. **Scope discipline:** No broad `v0.8.0` implementation or biological neuron catalogue expansion during `v0.7.2`. Only minimal, surgical precision-safety code changes are permitted if WP1 shows `float32` fails behavioral/learning gates.

---

## 1. WP1 — Four-Way Precision Numerical, Behavioral, and Throughput Audit

### 1.1 Configurations Compared
Identical configurations, inputs, initial states, event schedules, and simulation durations across:
1. `CPU float64` (**Reference**)
2. `CUDA float64`
3. `CPU float32`
4. `CUDA float32`

### 1.2 Audit Probes
- **Probe 1A (Compartmental Neuron & AdEx Spike-Reset Dynamics):** `K2` (`v0.6.1` calibrated profile, `num_dendrites=2`, `spike_mode="adex"`, `dt=0.5 ms`, `adex_substeps=4`), `B=16` diverse suprathreshold/near-threshold conductance drives, `T=200` steps (`100 ms`), comparing both `step()` and `step_fast()`. Measures: overall voltage MAE & max `|ΔV|`, reset-window (`±2` steps around any reference spike) max `|ΔV|`, spike count mismatch, individual spike-time `|Δt_spike|`, firing-rate diff (Hz), and adaptation `w_ais_pA` MAE & max `|Δw_a|`.
- **Probe 1B (Full Microcircuit + Dynamic Synapse + `A5` STDP Behavioral Audit):** 5 controlled seeds (`[201, 202, 203, 204, 205]`) on the Cap 3 temporal sequence task (80 online training trials, 80 fresh ID test trials, 80 fresh OOD test trials). Instruments every trial for:
  - Voltage error (soma max `|ΔV|` & MAE),
  - Output spike counts and individual spike-time `|Δt_spike|`,
  - Synaptic release count, release timing `|Δt_release|`, and delayed arrival timing `|Δt_arrival|`,
  - STP state differences (`|Δu|`, `|Δx|`),
  - Eligibility-trace differences (`|Δp|`, `|Δr|`, `|Δe|`),
  - Weight-update differences (`|Δ(Δw)|`, final `|Δw|`) and weight-bound hit discrepancies (`w_min` / `w_max`),
  - Firing-rate and adaptation `w_ais_pA` differences,
  - Final held-out ID and OOD accuracy and per-seed pass/fail agreement (`>= 0.75`).
- **Probe 1C (Throughput Discrepancy Reconciliation):** Controlled identical-window reproducibility benchmark on RTX 5070 to determine the exact cause of the `v0.7.1` `B=256 float32` CUDAGraph divergence (`458,272` nsteps/s in profiler vs `63,147` nsteps/s in long-window energy test, and `53,685.9` in `v0.7.0`). Tests single-replay vs N-replay loop, with vs without `GPUPowerSampler` (`nvidia-smi`/NVML polling), GPU clocks/temperature, and `cuda.Event` vs `perf_counter` timing across `B in {256, 1024}`, `T=100`, `dtype in {float64, float32}`.

### 1.3 Pre-Registered WP1 Acceptance Thresholds
Voltage agreement alone is explicitly NOT sufficient; event-driven learning must pass ALL behavioral gates:

| Metric | `CUDA float64` vs `CPU float64` | `float32` (CPU/CUDA) vs `CPU float64` |
|---|---|---|
| Overall voltage MAE | `<= 1e-6 mV` | `<= 0.05 mV` |
| Reset-window max `\|ΔV\|` | `<= 1e-5 mV` | Reported transparently (gated via downstream behavior) |
| Spike count mismatch rate | `0.0%` | `<= 0.5%` of reference spikes |
| Individual spike-time max `\|Δt_spike\|` | `<= 1e-6 ms` | `<= 0.10 ms` (`0.2 dt`) |
| Synaptic release / arrival max `\|Δt\|` | `<= 1e-6 ms` | `<= 0.10 ms` (event count diff `<= 0.5%`) |
| STP state max `\|Δu\|`, `\|Δx\|` | `<= 1e-6` | `<= 1e-3` |
| Eligibility trace MAE / max `\|Δe\|` | `<= 1e-6` / `<= 1e-6` | `<= 0.01` / `<= 0.05` |
| Final weight MAE / bound-hit diff | `<= 1e-6` / `0%` | `<= 0.01` / `<= 2.0%` |
| Firing-rate diff / `w_a` MAE | `<= 1e-5 Hz` / `<= 1e-5 pA` | `<= 0.5 Hz` / `<= 0.5 pA` |
| Mean `\|ΔAcc_ID\|` and `\|ΔAcc_OOD\|` | `0.000` | `<= 0.020` |
| Max per-seed `\|ΔAcc\|` | `0.000` | `<= 0.050` |
| Per-seed pass/fail agreement (`>= 0.75`) | `100% (5/5)` | `100% (5/5)` |

**Mixed-Precision Contingency:** If `CPU float32` or `CUDA float32` fails ANY behavioral/learning gate above, implement and audit a clean mixed-precision mode (retaining `float64` for sensitive AdEx reset/substep and/or plasticity/weight updates) against the exact same thresholds, and explicitly document which precision modes are safe for forward simulation vs online plasticity.

---

## 2. WP2 — Regression: Capabilities 3 and 4 (10 Seeds, Fresh Held-Out Trials)

- **Seeds:** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`.
- **Disjoint Fresh Held-Out RNG Streams** (strictly distinct from `v0.7.0` and `v0.7.1`):
  - **Cap 3 (`A5` STDP):** train `seed + 3100` (80 trials), val `seed + 3200` (40 trials), **fresh test ID** `seed + 20300` (80 trials), **fresh test OOD shifted** `seed + 20400` (80 trials).
  - **Cap 4 (`UAN_STP_AdEx`):** **fresh pre-shift calibration** `seed + 24100` (200 trials), **fresh pre+post shift test** `seed + 24200` (200 trials across 5 post-shift windows).
- **Precision Comparison:** Run verified `float64` reference vs `float32` (and mixed precision if introduced in WP1).
- **Acceptance Criteria:**
  - **Cap 3:** Mean fresh ID `>= 0.85`, mean fresh OOD `>= 0.80`, and `>= 8/10` seeds `> 0.75` on both ID and OOD.
  - **Cap 4:** Pre-shift `>= 0.85`, steady-state post-shift `>= 0.80`, beats `UAN_Fixed` null by `>= 0.15`, and `>= 8/10` seeds recover to `>= 0.80`.

---

## 3. WP3 — Retest Capabilities 5, 6, and 7 with Remediated `A5` STDP

Reuse the exact `v0.7.0` task definitions, splits, seeds (`[101..110]`), baselines, parameter accounting, training budgets, and preregistered thresholds, replacing `A0` STDP with `A5` bounded-step (`eta_eff = 0.04`, `e_clip = 2.0`) + voltage-gated subthreshold eligibility (`0.5 * p_peak * dep_frac` when `out_count == 0` and `delta > 0`). Precision mode follows WP1's verified safe precision recommendation for online plasticity.

- **Cap 5 (Associative Learning — 25, 50, 100 ms delays):**
  - Conditions: `UAN_Fixed`, `UAN_STP_Only`, `UAN_ThreeFactor_STDP_A5`, `ParamMatched_Linear_8p`, `Conv_GRU_230p`.
  - Split: 60 train / 30 val / 60 test per delay per seed.
  - Threshold: Mean test accuracy `>= 0.85` at `50 ms` AND `>= 0.75` at `100 ms`.
  - Report: accuracy at 25/50/100 ms, delay sensitivity (`acc_25 - acc_100`), and per-seed reliability (`seeds >= 0.75`).
- **Cap 6 (Generalization — ID & 3 OOD Shifts):**
  - Conditions: `UAN_ThreeFactor_STDP_A5`, `UAN_Full_Compartmental_A5` (`K2 v0.6.1` profile), `ParamMatched_Linear_8p`, `Conv_MLP_130p`, `Conv_GRU_230p`.
  - Split: 80 clean train / 40 clean val / 60 ID test / 60 each OOD (`jitter_4ms`, `dropout_30pct`, `rate_scale_1_5x`).
  - Threshold: Mean OOD accuracy `>= 0.80` AND generalization gap (`ID - OOD`) `<= ParamMatched_Linear_8p`.
  - Report: ID, mean OOD, generalization gap, and per-shift accuracy separately.
- **Cap 7 (Stability / Continual Learning — `partial_conflict` & `full_reversal`):**
  - Conditions: `UAN_Fixed`, `UAN_ThreeFactor_STDP_A5`, `UAN_ThreeFactor_STDP_A5_Homeostatic`, `ParamMatched_Linear_8p`, `Conv_MLP_130p`, `Conv_GRU_230p`.
  - Split: 60 Task 1 train / 60 Task 2 train / 40 Task 1 test / 40 Task 2 test per regime per seed.
  - Threshold: `Acc_T2 >= 0.70` (no rigidity deadlock) AND `joint_score > ParamMatched_Linear_8p` on BOTH regimes.
  - Strict rule: Report `Acc_T1_before`, `Acc_T2`, `Acc_T1_after`, `joint_score`, and `forgetting = Acc_T1_before - Acc_T1_after` separately. Low forgetting is NEVER counted as stability unless `Acc_T2 >= 0.70`.

---

## 4. WP4 — `v0.8.0` Integrated Learning Architecture Design

Author `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md` directly grounded in WP1–WP3 evidence, specifying how `K2` compartmental processing, `OP4a/OP4b` circuit coordination, remediated three-factor STDP, `STP-AdEx` adaptation, persistent memory/continual learning, and configurable network organization combine into a unified general-purpose AI architecture capable of learning across task families, forming reusable representations, transferring skills, and competing with conventional neural-network baselines under controlled budgets.

---

## 5. Planned Artifacts

- `docs/validation/V0_7_2_VALIDATION_PROTOCOL.md` (this file)
- `docs/validation/V0_7_2_WP1_FLOAT32_AUDIT.json`
- `docs/validation/V0_7_2_WP2_REGRESSION_CAP3_CAP4.json`
- `docs/validation/V0_7_2_WP3_CAP5_CAP6_CAP7_RETEST.json`
- `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md`
- `docs/validation/V0_7_2_VALIDATION_REPORT.md`
- `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (appended records only; lines 1–40 untouched)
- `manifests/RELEASE_v0.7.2_SHA256.json`

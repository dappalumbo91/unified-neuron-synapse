# v0.7.1 Staged Remediation Protocol

**Status:** Frozen prior to executing v0.7.1 evaluations (2026-12-28)
**Parent Baseline:** `v0.7.0` (commit `a2fdfca24f71f99507a3700f7a8cc1683e2739ad`, untouched)
**Scope:** Staged remediation (Option E) — validate the two retained capabilities (Cap 1, Cap 2), diagnose and remediate the two failed mechanisms (Cap 3 STDP silent-output deadlock, Cap 4 adaptation pre-shift collapse and task ceiling), and profile/optimize/re-measure batched CUDA performance and long-window synchronized GPU energy.
**Non-Scope:** Do NOT begin another seven-capability campaign. Do NOT add new biological neuron categories or unmotivated mechanisms.

---

## 0. Immutability & Scientific Integrity Contract

1. **Zero Modification of Historical Artifacts:**
   - Tag `v0.7.0` (`a2fdfca24f71f99507a3700f7a8cc1683e2739ad`), `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md`, `docs/validation/V0_7_0_CAMPAIGN_REPORT.md`, all `docs/validation/V0_7_0_*.json`, `manifests/RELEASE_v0.7.0_SHA256.json`, and all prior releases (`v0.1.0`–`v0.7.0`) remain byte-identical.
   - `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` lines 1–35 (SHA-256 `0a32c410c1024c391d829cdc26162e07c2b82e42193ff2a2b04db0bdd29c522d`) remain byte-identical. All `v0.7.1` experiments are appended as new 20-field JSONL records.
2. **Negative Results Preserved Separately:** Every failed ablation or negative diagnostic is recorded explicitly in JSON artifacts, reports, and ledger entries.
3. **Seed & Disjointness Contract:** Multi-seed evaluations use the 10-seed protocol `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`. Held-out test sets use disjoint RNG streams (`seed + 10000` offsets where fresh held-out instances are specified).

---

## 1. Work Package 1 — Validate Retained Capabilities

### 1.1 Capability 1 (Signal Integration) — Parameter-Matched Comparator Audit
- **Methodology Issue from `v0.7.0`:** `ParamMatched_MLP_16p` had `16` total parameters vs `K2_v061_Calibrated`'s `10` total parameters (`+60%`, outside the `±15%` band `[9, 11]`).
- **Task & Splits (unchanged from `v0.7.0`):** Clustered on-branch excitatory + off-branch inhibitory vs distributed excitatory / on-branch shunting (`80 train / 40 val / 80 test`, seeds `[101..110]`, RNG offsets `+100 / +200 / +300`).
- **Conditions:**
  1. `K2_v061_Calibrated` (`2` trainable / `10` total params / `4` directed edges).
  2. `P0_AdEx` (`2` trainable / `8` total params / `4` directed edges).
  3. `ParamMatched_MLP_10p` (**new, exact match `0.0%` delta**): `Linear(4, 2, bias=False) -> ReLU -> Linear(2, 1, bias=False)` trained with `BCEWithLogitsLoss` (`10` trainable / `10` total params / `10` directed edges).
  4. `ParamMatched_MLP_11p` (**new, `+10.0%` delta, within `±15%`**): `Linear(4, 2, bias=False) -> ReLU -> Linear(2, 1, bias=True)` trained with `BCEWithLogitsLoss` (`11` trainable / `11` total params / `10` directed edges).
  5. `LargerRef_MLP_16p` (preserved `v0.7.0` `ParamMatched_MLP_16p` explicitly relabeled as a larger reference: `16` trainable / `16` total params / `12` edges).
  6. `Conv_MLP_128p` (`128` trainable / `128` total params / `108` edges).
- **Predeclared Criterion:** `K2_v061_Calibrated` test accuracy `>= 0.85` AND `K2 - P0_AdEx >= +0.15`, with direct accuracy and margin comparison reported against both `ParamMatched_MLP_10p` and `ParamMatched_MLP_11p`.

### 1.2 Capability 2 (Selective Processing) — 2×2 Factorial Ablation
- **Methodology Issue from `v0.7.0`:** `v0.7.0` compared only combined modulation+disinhibition against neither, leaving individual contributions of `OP4a` neuromodulation and `OP4b` `VIP->SST->PYR` disinhibition unattributed.
- **Task & Splits (unchanged from `v0.7.0`):** Context-dependent dendritic routing (`60 train / 30 val / 60 test`, seeds `[101..110]`, RNG offsets `+1100 / +1200 / +1300`), holding `K2` pyramidal neurons constant.
- **2×2 Factorial Design:**
  - **Factor A — `OP4a` Receptor-Specific Neuromodulation** (via `NeuromodulatorState`, keeping `ach_nicotinic` and `mglur_group1` strictly distinct, `ModulationConfig(ach_sst_gain=0.5, mglur_sst_bias_pA=80.0)`):
    - `Off`: `ach_nicotinic = 0.0`, `mglur_group1 = 0.0` (`sst_inhibitory_gain = 1.0`, `sst_mglur1_bias_pA = 0.0 pA`).
    - `On`: `ach_nicotinic = 0.8`, `mglur_group1 = 0.6` (`sst_inhibitory_gain = 1.4`, `sst_mglur1_bias_pA = +48.0 pA`).
  - **Factor B — `OP4b` `VIP -> SST -> PYR` Disinhibition:**
    - `Off`: `g_vip_to_sst = 0.0 nS` (no context-gated VIP disinhibition).
    - `On`: `g_vip_to_sst = 40.0 nS` with context-gated VIP drive `280.0 pA` to the attended branch.
- **Cells Evaluated:** `(OP4a=Off, OP4b=Off)`, `(OP4a=On, OP4b=Off)`, `(OP4a=Off, OP4b=On)`, `(OP4a=On, OP4b=On)`.
- **Reported Statistics:** Per-cell mean ± SD for test accuracy and dendritic SNR (dB), main effect of `OP4a`, main effect of `OP4b`, interaction `I = (On,On) - (On,Off) - (Off,On) + (Off,Off)`, and paired per-seed t-statistics across the 10 seeds.

---

## 2. Work Package 2 — STDP Remediation (Cap 3 Silent-Output Deadlock)

### 2.1 Four-Level Root-Cause Diagnosis (Pre-Fix)
Before modifying any learning rule, diagnose `v0.7.0` `UAN_ThreeFactor_STDP` across all 10 seeds `[101..110]` at:
1. Presynaptic event arrival level (`p_max`, delayed arrival counts),
2. Postsynaptic firing & voltage level (spike counts, peak soma voltage, first silent trial),
3. Eligibility trace level (`r_max`, `e` distribution on active vs silent trials),
4. Weight update level (single-trial `|dw|` vs `[w_min, w_max]`, fraction of weights pinned at `w_min = 0.05`).

### 2.2 Independent Candidate Ablations & Fresh Held-Out Evaluation
- **Task:** Exact `v0.7.0` Cap 3 temporal sequence task (`A->B` vs `B->A`, `80 train / 40 val`, seeds `[101..110]`), evaluated on **fresh held-out trial instances** from disjoint RNG streams:
  - Fresh ID test: `80` trials from `seed + 10300`.
  - Fresh shifted-onset OOD test (`U[-2.0, +3.0] ms`): `80` trials from `seed + 10400`.
- **Task-Validity Check:** Compare `ParamMatched_Linear_8p` on `_seq_features_4` (two-half bin counts) vs strictly order-blind `BagOfEvents_Linear_4p` (total spikes per channel, expected `~0.500`) and strictly causal streaming `Conv_GRU_194p`.
- **Predeclared Independent Candidate Corrections (tested one at a time, plus combined only after independent measurement):**
  1. `A0_v070_Baseline`: exact `v0.7.0` (`eta=0.22`, unbounded `e`, hard clip `[0.05, 2.0]`).
  2. `A1_BoundedStep`: calibrated step size + bounded eligibility (`eta=0.04`, `e` clipped to `[-2.0, +2.0]`, capping single-trial `|dw| <= 0.08`).
  3. `A2_SoftBound`: multiplicative soft-bound update `dw = eta * delta * e * (w_max - w)` when `delta*e > 0` and `* (w - w_min)` when `delta*e < 0` (at `eta=0.22`).
  4. `A3_SubthresholdEligibility`: when postsynaptic output neuron is silent (`out_count == 0`) on a target trial (`delta > 0`), substitute voltage-gated subthreshold eligibility `e_sub = 0.5 * p_peak * clamp((v_soma_max - v_rest) / (v_thresh - v_rest), 0, 1)` (breaks the `e == 0` absorbing state without altering spike-driven STDP on active trials).
  5. `A4_HomeostasisOnly`: `v0.7.0` intrinsic threshold homeostasis alone.
  6. `A5_Combined_A1_A3`: `A1_BoundedStep` + `A3_SubthresholdEligibility`.
- **Predeclared Acceptance Criterion:** Mean fresh-ID AND fresh-OOD accuracy `>= 0.85` AND `>= 8/10` seeds `> 0.75` on BOTH fresh-ID and fresh-OOD.

---

## 3. Work Package 3 — Adaptation Remediation (Cap 4)

### 3.1 Pre-Shift Failure Diagnosis (Preserving `v0.7.0`)
Document why `v0.7.0` `UAN_STP_AdEx` scored `0.500` pre-shift (subthreshold silence due to `-48 mV` threshold + `11.8x` STP depression at 200 Hz -> 0 spikes -> deterministic tie-break to class `0`).

### 3.2 Redesigned Non-Saturated Background-Shift Sensory Adaptation Task (`v0.7.1`)
- **Physical Mechanism Tested:** Weber-Fechner tonic background adaptation with a fixed downstream readout threshold (calibrated exclusively on pre-shift training trials).
- **Trial Structure (`dt = 0.5 ms`, `T_pre = 200` steps = `100 ms`, `T_post = 400` steps = `200 ms`):**
  - Tonic background Poisson input on `dend_0` (or soma for `P0_LIF`): low pre-shift rate `p_bg_pre = 0.02` (40 Hz) shifting abruptly at `t = 100 ms` to high post-shift rate `p_bg_post = 0.20` (400 Hz, a `10x` background step).
  - Binary probe signal on `dend_1` (or soma for `P0_LIF`): `40 ms` (80-step) window with `y = 1` (`p_sig = 0.10`, 200 Hz) vs `y = 0` (`p_sig = 0.0`).
  - Pre-shift probe occurs at `[50 ms, 90 ms]`.
  - Post-shift recovery is evaluated cleanly across `5` non-overlapping `40 ms` probe windows (`w = 0..4`: `[0..40], [40..80], [80..120], [120..160], [160..200] ms` post-shift), using independent trial cohorts per window (`40` test trials per window = `200` test trials per seed; `100` pre-shift training trials to calibrate the fixed readout threshold) across seeds `[101..110]`.
- **Shared Operating Point (Fair Comparison):**
  - All compartmental UAN variants (`UAN_STP_AdEx`, `UAN_STP_Only`, `UAN_AdEx_Only`, `UAN_Fixed`) share identical `K2` geometry, `v_thresh_ais_mV = -52.0 mV`, `t_ref_ms = 3.0 ms`, and matched initial EPSP conductance (`g_bg_eff = 20.0 nS`, `g_sig = 22.0 nS`).
  - Adaptive parameters: `u_stp = 0.28`, `tau_rec = 120.0 ms` (STP on background synapse), `b_ais_pA = 25.0 pA`, `tau_w = 100.0 ms` (AdEx).
  - Baselines under identical inputs: `UAN_Fixed`, `P0_LIF`, `ParamMatched_MLP_7p` (trained on pre-shift window counts), and `Conv_GRU_194p` (trained on pre-shift window sequences).
- **Reported Metrics:**
  1. `pre_shift_acc` (held-out pre-shift accuracy),
  2. `immediate_post_shift_acc` (window `w = 0`, `0–40 ms` post-shift),
  3. `steady_state_post_shift_acc` (mean over `w = 2..4`, `80–200 ms` post-shift),
  4. `recovery_trajectory` (5-window accuracy curve),
  5. `recovery_time_ms` (midpoint of first post-shift window reaching `>= 0.80` accuracy, or `NaN` if unrecovered),
  6. `cumulative_post_shift_error` (`1 - mean(w=0..4)`).
- **Predeclared Mathematically Attainable Acceptance Criterion:**
  1. **Pre-Shift Performance Gate:** `UAN_STP_AdEx` mean `pre_shift_acc >= 0.85`.
  2. **Post-Shift Recovery Criterion:** `UAN_STP_AdEx` mean `steady_state_post_shift_acc >= 0.80` AND exceeds `max(UAN_Fixed, P0_LIF)` by `>= +0.15` AND reduces `cumulative_post_shift_error` by `>= 0.15` relative to `max(UAN_Fixed, P0_LIF)`.

---

## 4. Work Package 4 — CUDA Profiling, Optimization & Synchronized Energy Measurement

### 4.1 Profiling Breakdown (Pre-Optimization, RTX 5070)
Profile `UnifiedNeuronV1.step()` on `fsothub` (NVIDIA GeForce RTX 5070, `B = 256, T = 100` and `B = 1024, T = 200`, `float64` & `float32`), separating:
1. Python loop / dispatch overhead,
2. CPU–GPU synchronization (`torch.any` host sync points),
3. Host–device memory transfers,
4. Actual CUDA kernel execution time (CUDA events + `torch.profiler`).

### 4.2 Optimization & Numerical Equivalence Contract
- Optimize the batched path by removing per-step CPU–GPU synchronizations (branchless `torch.where`) and replacing generic `4x4` `torch.linalg.solve` with the exact analytical star-topology Schur-complement solver for compartmental `K2`/`K>=1` neurons (plus optional fused sequence runner `step_sequence`).
- **Equivalence Gate:** Optimized solver must match reference `UnifiedNeuronV1.step()` on identical inputs to `max_abs_diff_v_mV < 1e-10` (`float64`) and `< 1e-4` (`float32`), with `100%` spike-event identity.

### 4.3 Controlled Long-Window Same-Device Energy Comparison
- **Device:** NVIDIA GeForce RTX 5070 (GPU-vs-GPU only; CPU power stays `null`).
- **Protocol:**
  1. Measure `3.0 s` GPU idle baseline power (`P_idle_W`) via continuous high-frequency NVML/nvidia-smi polling before and after benchmarks.
  2. Warm up each kernel for `0.5 s`, synchronize, then execute enough repeated batches so EVERY measured condition runs for a **minimum active window of `>= 3.0 s`** (eliminating the `0.000427 s` `Conv_GRU` artifact from `v0.7.0`), repeated `N = 5` times.
  3. Report mean ± SD for throughput (`neuron-steps/s` and `trials/s`), mean active power (`W`), idle baseline power (`W`), gross energy per million neuron-steps (`J / 1e6`), and net above-idle energy per million neuron-steps (`J / 1e6`).

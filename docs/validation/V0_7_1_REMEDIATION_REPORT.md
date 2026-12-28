# v0.7.1 Staged Remediation Report

**Release:** `v0.7.1`
**Parent Baseline:** `v0.7.0` (commit `a2fdfca24f71f99507a3700f7a8cc1683e2739ad`, preserved byte-identical)
**Protocol:** `docs/validation/V0_7_1_REMEDIATION_PROTOCOL.md` (frozen prior to execution)
**Date:** 2026-12-28
**Scope:** Option E staged remediation — validate the two retained `v0.7.0` capabilities (Cap 1, Cap 2), diagnose and remediate the two failed mechanisms (Cap 3 STDP silent-output deadlock, Cap 4 adaptation pre-shift collapse and task ceiling), and profile/optimize/re-measure batched CUDA performance and long-window synchronized GPU energy. No new biological neuron categories were introduced and no new seven-capability campaign was started.

---

## Executive Summary

| Work Package | Target | Predeclared Gate | Outcome | Decision |
|---|---|---|---|---|
| **WP1.1** | Cap 1 Signal Integration (`±15%` param-matched audit) | `K2 >= 0.85` AND `K2 - P0 >= +0.15`, audited against `10p` (`0%`) & `11p` (`+10%`) MLPs | `K2` `1.000 ± 0.000` (`+26.927 ± 0.406 mV` margin) vs `P0_AdEx` `0.493 ± 0.051`, `ParamMatched_MLP_10p` `0.779 ± 0.191`, `ParamMatched_MLP_11p` `0.762 ± 0.171` | **Retain** |
| **WP1.2** | Cap 2 Selective Processing (`2×2` `OP4a × OP4b` ablation) | Quantify main effects, simple effects, and interaction (`10` seeds, fixed `K2`) | `OP4b` main effect `+0.178` (`+13.907 dB`, `p = 1.09e-6`); `OP4a` main effect `+0.025` (`+2.875 dB`, `p = 2.56e-4`); interaction `+0.050` (`+5.844 dB`, `p = 6.14e-3`); `OP4a` alone (`OP4b=Off`) has `0.000` effect (`p = 1.00`) | **Retain** |
| **WP2** | Cap 3 Temporal Learning (STDP silent-output deadlock) | Fresh-ID & fresh-OOD `>= 0.85` AND `>= 8/10` seeds `> 0.75` on both | `A5_Combined_A1_A3` (bounded `|dw|` + subthreshold eligibility): `0.919 ± 0.068` ID, `0.908 ± 0.049` OOD, **10/10 seeds > 0.75** on both (vs `v0.7.0` `A0`: `0.541` ID / `0.549` OOD, `1/10` seeds). `A1`–`A4` individually failed the gate and are preserved below. | **Retain** |
| **WP3** | Cap 4 Adaptation (pre-shift diagnosis + Weber-Fechner shift) | Pre-shift `>= 0.85`, steady-state post-shift `>= 0.80`, `>= +0.15` over best null, cumulative error reduction `>= 0.15` | `UAN_STP_AdEx`: `0.989 ± 0.008` pre-shift, `0.860 ± 0.071` immediate, `1.000 ± 0.000` steady-state (`+0.500` over `UAN_Fixed`/`P0_LIF` `0.500`), cum. error `0.028` (`-0.472` vs `0.500`), `10/10` seeds recovered (`28.0 ± 16.9 ms`). `UAN_AdEx_Only` alone failed (`0/10` recovered). | **Retain** |
| **WP4** | Batched CUDA Profiling, Schur/CUDAGraph Optimization & GPU Energy | Profile breakdown + eliminate sync bottleneck + `>= 3.0 s` (`N=5`) synchronized GPU energy with idle subtraction | Syncs cut `5,102 -> 2`; `CUDAGraph` reaches `380,307` (`B=256 f64`, `7.15x` profiler / `16.17x` long-window speedup over `ref`), `458,272` (`B=256 f32`, `10.37x`), `283,981` (`B=1024 f32`, `3.50x`). Long-window `B=256 f64` (`254,401` nsteps/s) beats 4-thread CPU (`204,734`, `1.24x`) and cuts net GPU energy `6.59x` (`123.17 -> 18.69 J/1M nsteps`), though `UAN_K2` (`f32`, `46.20 J/1M`) remains `198.4x` above `Conv_GRU` (`0.233 J/1M`). | **Retain** |

> **Immutability Note:** Tag `v0.7.0`, `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md`, `docs/validation/V0_7_0_CAMPAIGN_REPORT.md`, `manifests/RELEASE_v0.7.0_SHA256.json`, and lines 1–35 of `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (SHA-256 `0a32c410c1024c391d829cdc26162e07c2b82e42193ff2a2b04db0bdd29c522d`) are completely untouched. No general claim of biological equivalence is made.

---

## 1. Work Package 1 — Validate Retained Capabilities

Artifact: `docs/validation/V0_7_1_WP1_RETAINED_VALIDATION.json` (`scripts/run_v071_wp1_retained_validation.py`).

### 1.1 Capability 1 — Signal Integration (Parameter-Matched Comparator Audit)

In `v0.7.0`, `ParamMatched_MLP_16p` had `16` total parameters vs `K2_v061_Calibrated`'s `10` total parameters (`+60%`, outside the frozen `±15%` band `[9, 11]`). In `v0.7.1`, we added two genuinely parameter-matched MLPs inside `[9, 11]` while preserving the 16-parameter MLP explicitly relabeled as `LargerRef_MLP_16p` (10 seeds `[101..110]`, `80/40/80` train/val/test):

| Condition | Trainable Params | Total Params | Delta vs K2 | Within `±15%` | Edges | Test Acc (mean ± sd) | Min / Max | Branch Margin (mV) |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| **`K2_v061_Calibrated`** | 2 | **10** | `0.0%` | Yes | 4 | **`1.000 ± 0.000`** | `1.000 / 1.000` | **`+26.927 ± 0.406`** |
| `P0_AdEx` (point neuron) | 2 | 8 | `-20.0%` | No | 4 | `0.493 ± 0.051` | `0.413 / 0.575` | `+0.035 ± 1.475` |
| **`ParamMatched_MLP_10p`** (new) | 10 | **10** | `0.0%` | **Yes** | 10 | `0.779 ± 0.191` | `0.587 / 1.000` | N/A |
| **`ParamMatched_MLP_11p`** (new) | 11 | **11** | `+10.0%` | **Yes** | 10 | `0.762 ± 0.171` | `0.587 / 1.000` | N/A |
| `LargerRef_MLP_16p` (relabeled `v0.7.0`) | 16 | 16 | `+60.0%` | No | 12 | `0.765 ± 0.223` | `0.500 / 1.000` | N/A |
| `Conv_MLP_128p` | 128 | 128 | `+1180.0%` | No | 108 | `1.000 ± 0.000` | `1.000 / 1.000` | N/A |

- **Key Finding:** `K2_v061_Calibrated` outperforms `P0_AdEx` by `+0.508`, exact-matched `ParamMatched_MLP_10p` by `+0.221`, and `+10%`-matched `ParamMatched_MLP_11p` by `+0.238`, achieving `1.000` on all 10 seeds with `2` trainable parameters. **Decision: Retain.**

### 1.2 Capability 2 — Selective Processing (`2×2` Factorial Ablation: `OP4a × OP4b`)

Holding `K2`, task splits (`60/30/60`), and seeds `[101..110]` fixed, we evaluated all four combinations of `OP4a` neuromodulation (`ach_nicotinic=0.8`, `mglur_group1=0.6`, `sst_inhibitory_gain=1.4`, `sst_mglur1_bias_pA=48`) and `OP4b` `VIP -> SST -> PYR` disinhibition:

| Cell (`OP4a` Mod × `OP4b` Disinh) | Total Params | Edges | Test Acc (mean ± sd) | Min / Max | Dendritic SNR (dB, mean ± sd) |
|---|---:|---:|---:|---:|---:|
| `OP4a_Off__OP4b_Off` | 8 | 8 | `0.773 ± 0.045` | `0.717 / 0.850` | `-0.074 ± 0.476` |
| `OP4a_On__OP4b_Off` | 10 | 8 | `0.773 ± 0.048` | `0.683 / 0.833` | `-0.121 ± 0.711` |
| `OP4a_Off__OP4b_On` | 10 | 10 | `0.927 ± 0.035` | `0.867 / 0.967` | `+10.912 ± 0.323` |
| **`OP4a_On__OP4b_On`** | 12 | 10 | **`0.977 ± 0.016`** | `0.950 / 1.000` | **`+16.709 ± 0.453`** |

**Paired 10-Seed Factorial Decomposition (`t`-tests, `df = 9`):**

| Contrast | Accuracy Effect (mean ± sd) | 95% CI | `t`-stat | `p`-value | Dendritic SNR Effect (dB) |
|---|---:|---|---:|---:|---:|
| **Main effect `OP4b` (Disinhibition)** | **`+0.178 ± 0.049`** | `[+0.143, +0.213]` | `11.523` | `1.09e-6` | **`+13.907 ± 0.217`** (`p = 8.87e-18`) |
| **Main effect `OP4a` (Modulation)** | `+0.025 ± 0.014` | `[+0.015, +0.035]` | `5.809` | `2.56e-4` | `+2.875 ± 0.186` (`p = 3.10e-12`) |
| **Interaction `OP4a × OP4b`** | **`+0.050 ± 0.044`** | `[+0.018, +0.082]` | `3.558` | `6.14e-3` | **`+5.844 ± 0.118`** (`p = 9.24e-17`) |
| Simple effect `OP4a` given `OP4b=Off` | `0.000 ± 0.019` | `[-0.014, +0.014]` | `0.000` | `1.000` | `-0.047 dB` |
| Simple effect `OP4a` given `OP4b=On` | `+0.050 ± 0.031` | `[+0.028, +0.072]` | `5.031` | `7.08e-4` | `+5.797 dB` |
| Simple effect `OP4b` given `OP4a=Off` | `+0.153 ± 0.052` | `[+0.116, +0.191]` | `9.325` | `6.38e-6` | `+10.986 dB` |
| Simple effect `OP4b` given `OP4a=On` | `+0.203 ± 0.055` | `[+0.164, +0.243]` | `11.597` | `1.03e-6` | `+16.829 dB` |

- **Attribution Conclusion:** `OP4b` (`VIP -> SST -> PYR` disinhibition) is the primary driver of selective processing (`+0.153` alone, matching `v0.7.0`'s `+0.153` gain). `OP4a` neuromodulation produces **zero benefit when `OP4b` is off** (`0.000`, `p = 1.00`), but yields a statistically significant **synergistic interaction** (`+0.050` accuracy, `+5.844 dB` SNR) when `OP4b` is active, lifting accuracy from `0.927` to `0.977`. **Decision: Retain (with verified attribution).**

---

## 2. Work Package 2 — STDP Silent-Output Deadlock Remediation

Artifact: `docs/validation/V0_7_1_WP2_STDP_REMEDIATION.json` (`scripts/run_v071_wp2_stdp_remediation.py`).

### 2.1 Four-Level Root-Cause Diagnosis (`v0.7.0` Baseline `A0`)

Instrumenting the `v0.7.0` STDP baseline (`A0_v070_Baseline`) across all 10 seeds at the event, eligibility, firing-rate, and weight-update levels revealed an **absorbing silent-output fixed point**:
1. **Event / Trace Level:** Burst inputs drive presynaptic trace `p_max = 2.470` and postsynaptic trace `r_max = 1.831` (mean across seeds).
2. **Weight-Update Level:** A single negative reward-prediction error (`delta = -1`) produces an unbounded weight step with mean maximum single-trial `|dw| = 0.841` — larger than the initial synaptic weight — pinning an average of `1.2` weights per seed to `w_min = 0.0` on **trial 0**.
3. **Firing-Rate Level:** Once an output neuron's excitatory weights hit `w_min`, it ceases spiking across `72.0` trials on average (`9/10` seeds suffer `>= 50` dead-output trials).
4. **Eligibility Level:** Because standard spike-pair STDP requires postsynaptic spikes (`r > 0`) to generate positive eligibility `e`, a silent output neuron has `r = 0 => e = 0 => dw = 0` forever even when positive reinforcement (`delta = +1`) arrives.

### 2.2 Independent Ablations on Fresh Held-Out Trials (`seed + 10000`)

Six conditions were evaluated under the predeclared 10-seed gate (`fresh-ID >= 0.85` AND `fresh-OOD >= 0.85` AND `>= 8/10` seeds `> 0.75` on both). All negative/failing ablations are preserved below:

| Ablation | Params | Fresh-ID Acc (mean ± sd) | Fresh-OOD Acc (mean ± sd) | Seeds `> 0.75` (ID / OOD) | Mean Dead Trials (min out) | Mean Max `|dw|` | Gate |
|---|---:|---:|---:|:---:|---:|---:|:---:|
| `A0_v070_Baseline` (preserved historical failure) | 8 | `0.541 ± 0.130` | `0.549 ± 0.154` | `1/10` / `1/10` | `72.0` | `0.841` | FAIL |
| `A1_BoundedStep` (`e_clip`, `|dw| <= 0.08`) | 8 | `0.848 ± 0.191` | `0.831 ± 0.181` | `8/10` / `8/10` | `30.3` | `0.080` | FAIL (means `< 0.85`) |
| `A2_SoftBound` (multiplicative weight bounds) | 8 | `0.504 ± 0.008` | `0.516 ± 0.028` | `0/10` / `0/10` | `48.4` | `1.300` | FAIL |
| `A3_SubthresholdEligibility` (voltage-gated `e_sub` when `e==0, delta>0`) | 8 | `0.728 ± 0.202` | `0.734 ± 0.215` | `6/10` / `6/10` | `15.3` | `0.972` | FAIL |
| `A4_HomeostasisOnly` (intrinsic threshold adaptation) | 10 | `0.526 ± 0.043` | `0.541 ± 0.065` | `0/10` / `0/10` | `38.5` | `1.248` | FAIL |
| **`A5_Combined_A1_A3`** (`A1` + `A3`) | **8** | **`0.919 ± 0.068`** (`min 0.813`) | **`0.908 ± 0.049`** (`min 0.863`) | **`10/10` / `10/10`** | `20.0` | `0.080` | **PASS** |

### 2.3 Task-Validity Comparators (Fresh Held-Out Trials)

| Comparator | Params | Fresh-ID Acc | Fresh-OOD Acc | Interpretation |
|---|---:|---:|---:|---|
| `BagOfEvents_Linear_4p_OrderBlind` | 4 | `0.500 ± 0.000` | `0.500 ± 0.000` | Confirms order-blind event counts cannot solve the task (exact chance). |
| `ParamMatched_Linear_8p_TwoHalfBins` | 8 | `1.000 ± 0.000` | `0.999 ± 0.004` | Confirms temporal bin separation makes the task linearly separable in `8` params. |
| `Conv_GRU_194p_CausalStreaming` | 194 | `0.500 ± 0.000` | `0.500 ± 0.000` | Negative comparator note: under the same 120-trial online budget without offline BPTT tuning, the streaming GRU did not acquire the task. |

- **Conclusion:** Preventing single-trial collapse (`A1`, `e_clip`) fixes 8/10 seeds but leaves 2/10 deadlocked; breaking the `r=0 => e=0` trap (`A3`, subthreshold eligibility on `delta > 0`) cuts dead trials to `15.3` but suffers high `|dw|` variance (`0.972`). Combining both (`A5_Combined_A1_A3`, implemented as optional opt-in guards in `PlasticityConfig.e_clip` and `ThreeFactorSTDP.apply_modulator(..., subthreshold_e=...)`) achieves **10/10 seeds > 0.75** on both fresh ID (`0.919`) and fresh OOD (`0.908`). **Decision: Retain.**

---

## 3. Work Package 3 — Adaptation Pre-Shift Diagnosis & Remediation

Artifact: `docs/validation/V0_7_1_WP3_ADAPTATION_REMEDIATION.json` (`scripts/run_v071_wp3_adaptation_remediation.py`).

### 3.1 Root-Cause Diagnosis of `v0.7.0` Cap 4 Pre-Shift `0.500` Collapse

Re-running the exact `v0.7.0` `UAN_STP_AdEx` configuration (`seed 101`) showed:
- **Zero spikes on 100% of trials** (`max_spikes_pre = 0`, `max_spikes_post = 0`); tie-breaking (`c1 > c0`) predicted class 0 on 100% of trials, yielding exact `0.500` accuracy both pre- and post-shift.
- **Physical Cause:** `v_thresh_ais_mV = -48.0 mV` (`4 mV` higher than `UAN_Fixed`'s `-52.0 mV`) combined with strong STP depression (`u = 0.45`, `tau_rec = 120 ms` -> theoretical steady-state `x_inf = 0.0847` at `200 Hz`; observed `x_end_hi = 0.0913` pre-shift, `0.0563` post-shift) collapsed effective EPSPs by `>11x`, keeping peak somatic voltage at `-49.64 mV` (high) / `-52.71 mV` (low) — permanently below the `-48 mV` spike threshold.
- Additionally, `v0.7.0`'s non-adaptive `UAN_Fixed` already sat at `0.988`, making the `v0.7.0` `+0.10` post-shift gain gate mathematically impossible (`1.088 > 1.0`).

### 3.2 Redesigned Predeclared Background-Shift Adaptation Benchmark (`10` Seeds)

Using the predeclared `v0.7.1` Weber-Fechner background-shift task (evaluated across 5 post-shift recovery windows at midpoints `[20, 60, 100, 140, 180] ms`) with an attainable gate (`pre-shift >= 0.85`, `steady-state post-shift >= 0.80`, `>= +0.15` over `max(UAN_Fixed, P0_LIF)`, `cumulative error reduction >= 0.15`):

| Condition | Params | Pre-Shift Acc | Immediate Post-Shift (`20 ms`) | Steady-State Post-Shift | Cum. Post-Shift Error | Recovery Trajectory `[20, 60, 100, 140, 180 ms]` | Recovered Seeds (`>=0.80`) | Recovery Time (ms) |
|---|---:|---:|---:|---:|---:|---|:---:|---:|
| **`UAN_STP_AdEx`** | 10 | **`0.989 ± 0.008`** | **`0.860 ± 0.071`** | **`1.000 ± 0.000`** | **`0.028 ± 0.014`** | `[0.860, 1.000, 1.000, 1.000, 1.000]` | **`10/10`** | **`28.0 ± 16.9`** |
| `UAN_STP_Only` | 8 | `0.990 ± 0.007` | `0.703 ± 0.077` | `1.000 ± 0.000` | `0.059 ± 0.015` | `[0.703, 1.000, 1.000, 1.000, 1.000]` | `10/10` | `52.0 ± 16.9` |
| `UAN_AdEx_Only` | 8 | `0.953 ± 0.017` | `0.513 ± 0.018` | `0.573 ± 0.055` | `0.450 ± 0.039` | `[0.513, 0.518, 0.543, 0.583, 0.595]` | `0/10` | `None` |
| `UAN_Fixed` (null) | 6 | `0.959 ± 0.015` | `0.503 ± 0.008` | `0.500 ± 0.000` | `0.500 ± 0.002` | `[0.503, 0.500, 0.500, 0.500, 0.500]` | `0/10` | `None` |
| `P0_LIF` (null) | 4 | `0.946 ± 0.014` | `0.503 ± 0.008` | `0.500 ± 0.000` | `0.500 ± 0.002` | `[0.503, 0.500, 0.500, 0.500, 0.500]` | `0/10` | `None` |
| `ParamMatched_MLP_7p` | 7 | `0.848 ± 0.240` | `0.743 ± 0.212` | `0.751 ± 0.216` | `0.251 ± 0.216` | `[0.743, 0.748, 0.750, 0.750, 0.753]` | `5/10` | `28.0 ± 17.9` (5 seeds) |
| `Conv_GRU_194p` | 194 | `0.971 ± 0.048` | `0.900 ± 0.132` | `0.897 ± 0.141` | `0.105 ± 0.135` | `[0.900, 0.885, 0.892, 0.905, 0.895]` | `9/10` | `33.3 ± 40.0` (9 seeds) |

- **Ablation Insight:** Short-term synaptic depression (`UAN_STP_Only`) provides the primary steady-state Weber-Fechner gain normalization (`1.000` steady-state, `10/10` seeds), while adding AdEx somatic adaptation (`UAN_STP_AdEx`) nearly halves immediate post-shift error (`0.860` vs `0.703` at `20 ms`), cuts cumulative error in half (`0.028` vs `0.059`), and cuts mean recovery time from `52.0 ms` to `28.0 ms`. `UAN_AdEx_Only` alone is insufficient (`0.573` steady-state, `0/10` seeds). `UAN_STP_AdEx` beats both non-adaptive nulls by `+0.500` steady-state accuracy and `-0.472` cumulative error. **Decision: Retain.**

---

## 4. Work Package 4 — Batched CUDA Profiling, Optimization & Synchronized GPU Energy

Artifact: `docs/validation/V0_7_1_WP4_CUDA_PROFILE_ENERGY.json` (`scripts/run_v071_wp4_cuda_profile_and_energy.py`).
Hardware: `NVIDIA GeForce RTX 5070`, `PyTorch 2.11.0+cu128`.

### 4.1 Profiling Breakdown & Optimization (`step_fast()` Schur Complement + `CUDAGraph`)

Profiling the `v0.7.0` reference `step()` on CUDA exposed **5,102 host-device sync/scalar calls** per `B=256, T=100` run (`10,202` for `B=1024, T=200`), with `76.6%`–`80.7%` Python/dispatch overhead and `14.8%`–`44.5%` CPU-GPU sync stalls while actual CUDA kernel time was only `53.7`–`63.0 ms`.

We implemented a branchless star-topology Schur-complement solver (`UnifiedNeuronV1._solve_star_schur` + `UnifiedNeuronV1.step_fast()`) compatible with `torch.cuda.CUDAGraph` replay (reducing syncs from `5,102` to `2`):

| Workload & Mode | Wall (ms) | Throughput (nsteps/s) | Sync Calls | Python/Dispatch % | Sync % | H2D/D2H % | Kernel Exec (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B256_T100_f64_ref` (`v0.7.0`) | `481.04` | `53,218` | `5,102` | `76.6%` | `19.0%` | `4.4%` | `62.96` |
| `B256_T100_f64_eager_fast` (no graph) | `1,936.72` | `13,218` | `2` | `99.4%` | `0.0%` | `0.6%` | `113.25` |
| **`B256_T100_f64_cudagraph`** | **`67.31`** | **`380,307`** | **`2`** | `100.0%` | `0.0%` | `0.0%` | `53.15` |
| `B256_T100_f32_ref` (`v0.7.0`) | `579.39` | `44,185` | `5,102` | `80.7%` | `14.8%` | `4.5%` | `53.66` |
| **`B256_T100_f32_cudagraph`** | **`55.86`** | **`458,272`** | **`2`** | `100.0%` | `0.0%` | `0.0%` | `42.50` |
| `B1024_T200_f32_ref` (`v0.7.0`) | `2,524.55` | `81,124` | `10,202` | `52.6%` | `44.5%` | `2.9%` | `108.73` |
| **`B1024_T200_f32_cudagraph`** | **`721.17`** | **`283,981`** | **`2`** | `95.6%` | `4.4%` | `0.0%` | `559.64` |

- **Negative / Boundary Note (Eager Fast):** Without `CUDAGraph`, eager `step_fast()` (`13,218` nsteps/s on GPU; `115,085` vs `204,734` nsteps/s on 4-thread CPU) is *slower* than `step()` because unrolled scalar tensor ops increase Python launch count; `step_fast()` is specifically designed for `CUDAGraph` capture on CUDA, while batched CPU should continue using `step()`.

### 4.2 Numerical Equivalence Audit (`step_fast()` vs `step()`, 100 steps, 400 spikes)

| Device & Dtype | Max `|Δv|` (mV) | Max `|Δw|` (pA) | Spike Mismatches | Strict Tolerance (mV) | Strict Tol Passed |
|---|---:|---:|:---:|---:|:---:|
| `cpu_float64` | `3.78e-10` | `9.95e-13` | **`0 / 400`** | `1e-10` | No (`3.8x` tol) |
| `cuda_float64` | `3.34e-10` | `6.82e-13` | **`0 / 400`** | `1e-10` | No (`3.3x` tol) |
| `cpu_float32` | `0.1359` | `1.22e-3` | **`0 / 400`** | `1e-4` | No |
| `cuda_float32` | `0.1291` | `9.31e-4` | **`0 / 400`** | `1e-4` | No |

- **Honest Numerical Note:** Every single spike matches identically (`0 / 400` mismatches across all four modes). Because AdEx exponential currents amplify `O(1e-13)` floating-point rounding differences near spike onset, `float64` peak voltage difference reached `3.34e-10`–`3.78e-10 mV` (just above the strict `1e-10 mV` gate), and `float32` reached `0.129`–`0.136 mV` near spike resets. Use `float64` whenever sub-microvolt trajectory fidelity is required.

### 4.3 Long-Window Synchronized RTX 5070 GPU Energy (`>= 3.0 s`, `N = 5` Repeats, Idle Subtracted)

Idle GPU board power baseline: `51.86 W` pre-run (`56.85 W` post-run; `51.86 W` pre-run baseline subtracted per protocol). **CPU energy is explicitly `null` / unmeasured and never compared against GPU board power.**

| Condition (`NVIDIA GeForce RTX 5070`) | Window (s) | Throughput (nsteps/s) | Active Power (W) | Net Above Idle (W) | Gross J / 1M nsteps | **Net J / 1M nsteps** | Net J / 256 trials | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `UAN_K2_ref_B256_float64` | `3.32 ± 0.30` | `15,728` | `53.78` | `1.92` | `3,487.93` | `123.17` | `3.153` | `10.02` |
| **`UAN_K2_CUDAGraph_B256_float64`** | `4.43 ± 0.14` | **`254,401`** (`16.17x` vs ref; `1.24x` vs 4t-CPU `204,734`) | `56.60` | `4.74` | `222.70` | **`18.69`** (`6.59x` lower) | `0.479` | `8.55` |
| `UAN_K2_CUDAGraph_B256_float32` | `4.47 ± 0.15` | `63,147` | `54.76` | `2.90` | `868.80` | `46.20` | `1.183` | `8.55` |
| `UAN_K2_CUDAGraph_B1024_float32` | `3.70 ± 0.08` | `221,426` | `56.85` | `5.00` | `257.15` | `22.67` | `0.580` | `8.56` |
| `Conv_GRU_B256_float32` (same-GPU ref) | `2.89 ± 0.04` | `78,862,596` | `70.22` | `18.36` | `0.890` | **`0.233`** | `0.00596` | `28.88` |

- **Honest Efficiency Boundary:** `CUDAGraph` + Schur complement makes GPU `B=256 f64` (`254,401` nsteps/s) `16.17x` faster than long-window `ref` and `1.24x` faster than 4-thread batched CPU (`204,734` nsteps/s, `energy_j = null`), cutting net GPU energy by `6.59x`. However, compared to cuDNN-fused `Conv_GRU_B256_float32`, `UAN_K2_CUDAGraph_B256_float32` still requires `198.4x` more net GPU energy per million neuron-steps (`46.20` vs `0.233 J`, or `80.3x` for `B=256 f64` `18.69 J`), confirming that a fused custom CUDA/Triton kernel remains the next engineering target if dense-GRU-class GPU throughput is needed.

---

## 5. Verification & Release Provenance

- **Ledger:** 5 new `v0.7.1` records appended to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (`40` total records: `19` `v0.6.0` + `8` `v0.6.1` + `8` `v0.7.0` + `5` `v0.7.1`). Lines 1–35 remain byte-identical (SHA-256 `0a32c410c1024c391d829cdc26162e07c2b82e42193ff2a2b04db0bdd29c522d`).
- **Tests & Hygiene:** Full `pytest` suite (including `tests/unit/test_v071_remediation_mechanics.py` and `tests/integration/test_v071_remediation_artifacts.py`) and `python scripts/check_hygiene.py` (`0` violations).
- **Manifest:** `manifests/RELEASE_v0.7.1_SHA256.json` generated via `python scripts/build_manifest.py v0.7.1`.

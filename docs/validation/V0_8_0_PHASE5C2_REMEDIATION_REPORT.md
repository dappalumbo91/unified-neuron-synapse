# v0.8.0 Phase 5C.2 Development Remediation Report (Work Packages A, B, C)

- **Status:** `DEV_COMPLETE_AWAITING_REVIEW` — **NOT FROZEN**. Confirmation seeds `901–910` remain **strictly LOCKED and UNTOUCHED**.
- **Scope:** Development-only remediation (`P3H_Dev_L1` primary dev task, `P3_TemporalSequence_OrderTransfer` unchanged replication, `P2_Cap7_PartialConflict_Reuse` dev seeds `801–805` and `811–815`). All six existing confirmation gates and thresholds remain **unchanged**.
- **Precision & Parity:** `cuda_float64` primary on RTX 5070 12 GB, `cpu_float64` reference (`0.0` default-path parity; CPU-vs-batched parity `< 1.1e-12` on all opt-in WP-A5 and WP-B flags). No mixed precision.

---

## 1. Work Package A — Why Learned-Route dCaAP Lagged Fixed-Route U4 on `P3H_Dev_L1`

### 1.1 A1 Full Signal-Path Trace & 2x2 Factorial (`V0_8_0_PHASE5C_WPA1_TRACE.json`, seeds `811–813`, `cpu_float64`)

**Primary dev task (`P3H_Dev_L1`):**

| Model | Dendrite | Routing | Online A | Online B | `in2w` | `vd8b` (dend) | `vd2w` | `vdtp` | `out` (AIS) | `ro` (probe) | `vdPk` | `dCaAP` | `asc / desc` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_U4_Ref` | Linear | Fixed | `0.833` | `0.808` | `0.942` | `0.900` | `0.833` | `0.858` | `0.533` | `0.842` | `-12.9mV` | `0pA` | `0.169/0.181` |
| `CTRL_U6_DCaAP_FixedRoute` | dCaAP | Fixed | `0.792` | `0.725` | `0.942` | `0.892` | `0.883` | `0.808` | `0.542` | `0.842` | `-28.9mV` | `123pA` | `0.010/0.119` |
| `CTRL_U4_Linear_LearnedRoute` | Linear | Learned | `0.542` | `0.492` | `0.942` | `0.667` | `0.708` | `0.558` | `0.450` | `0.683` | `-25.9mV` | `0pA` | `0.377/0.092` |
| `B_U6_Ref` | dCaAP | Learned | `0.583` | `0.733` | `0.942` | `0.842` | `0.800` | `0.742` | `0.533` | `0.800` | `-22.3mV` | `168pA` | `0.013/0.146` |
| `G_U6_DCaAP_STCConsolidated` | dCaAP | Learned+STC | `0.583` | `0.658` | `0.942` | **`0.908`** | `0.833` | `0.775` | `0.475` | `0.800` | `-25.5mV` | `152pA` | `0.014/0.122` |
| `H_U6_DCaAP_CtxGated_STC` | dCaAP | Learned+Ctx+STC | `0.583` | `0.625` | `0.942` | `0.858` | `0.833` | `0.750` | `0.550` | `0.800` | `-27.9mV` | `138pA` | `0.013/0.102` |

**Replication (`P3_TemporalSequence_OrderTransfer`):**
- `A_U4_Ref`: `A=0.950, B=0.975` (`vd8b=0.983, ro=0.967`)
- `CTRL_U6_DCaAP_FixedRoute`: `A=0.917, B=1.000` (`vd2w=1.000, ro=1.000`)
- `CTRL_U4_Linear_LearnedRoute`: `A=0.550, B=0.575` (`vd8b=0.892, ro=0.850`)
- `B_U6_Ref`: `A=0.600, B=0.900` (`ro=0.992`); `G`: `A=0.600, B=0.950` (`vd8b=1.000, ro=1.000`); `H`: `A=0.600, B=0.933` (`ro=0.983`).

**Key A1 conclusion:** Somatic/AIS spike output (`out = 0.45–0.55`) is at chance across all models; temporal order information resides in the dendrites. Under learned routing, `dCaAP` rescues dendritic order discriminability from `0.667` (linear) to `0.908` (`+24.1%`). The gap between dendritic probe (`0.908`) and online accuracy (`0.583–0.658`) splits into two downstream bottlenecks: (1) readout temporal compression (`0.908 -> 0.800`) and (2) 1-pass 60-trial online readout/routing underfitting (`0.800 -> 0.583–0.658`).

### 1.2 A2 Biological Evidence Classification & A3 Controlled dCaAP Envelope Sweeps (`V0_8_0_PHASE5C_WPA3_ENVELOPE.json`)

- **Direct human observations:**
  - *Gidon et al. (2020)* (`pubmed.ncbi.nlm.nih.gov/31896716/`): ex vivo human L2/3 pyramidal neuron apical dendrites generate graded Ca2+ dCaAPs maximal near threshold and dampened for stronger stimuli, supporting single-dendrite XOR.
  - *Gooch et al. (2022)* (`sciencedirect.com/science/article/pii/S221112472201350X`): ex vivo human and rat L2/3 apical dendrites generate Na+ dendritic spikes with high-fidelity forward propagation across a wide input range — **distinct mechanism**, not to be conflated with dCaAP.
- **Comparative animal observation:**
  - *Ledergerber & Larkum (2012)* (`pmc.ncbi.nlm.nih.gov/articles/PMC3302831/`): rat somatosensory cortex bAP–EPSP coincidence windows are layer-specific (L5 vs L2/3, L6). Comparative only; not transferred directly to human L2/3 dCaAP.
- **Current `gidon_dcaap` implementation audit (`nonlinearities.py`):** `I_act(V) = -I_max * x * exp(1 - x)` (`V_th=-45mV, V_w=12mV, I_max=180pA`) captures threshold onset, graded peak at `-33 mV`, and descending dampening, but omits activation kinetics `m(t)`, inactivation `h(t)` / repolarizing K+/SK current, refractory dynamics, and distributed cable geometry. Unresolved `C_m` and dendritic-spike mechanistic disagreements remain explicitly open.
- **A3 6 one-at-a-time sweeps:** Because `I_max = 180 pA > g_leak_dend * (V - E_L) `= 83.6 pA` at `-33 mV` with no inactivation state, dendrites latch above `-45 mV` for `50–57 ms` (vs ``20 ms` linear) in single-compartment bursts, driving ``10x` higher descending-regime (`0.10–0.15`) than ascending-regime (`0.013`) occupancy in network traces. Coincidence gain is restricted to `dt <= 2 ms` (`+1.3 mV` at `0 ms`, `+0.3 mV` at `2 ms`, `0.0 mV` at `>= 4 ms`).

### 1.3 A4 Five Training Schedules (`V0_8_0_PHASE5C_WPA4_SCHEDULES.json`, `P3H_Dev_L1`, seeds `811–815`, `cuda_float64`)

| Model | `existing_1pass` | `prog_temporal_interval` | `prog_distractor_density` | `combined_curriculum` | `fixed_target_3pass` |
|---|---|---|---|---|---|
| `A_U4_Ref` | `Bab=0.810, J=0.802, dAULC=+0.008 (3/5)` | `Bab=0.870, J=0.855, dAULC=+0.005 (3/5)` | `Bab=0.840, J=0.840, dAULC=-0.005 (2/5)` | `Bab=0.830, J=0.828, dAULC=-0.007 (2/5)` | `Bab=0.825, J=0.810, dAULC=-0.018 (1/5)` |
| `G_U6_DCaAP_STCConsolidated` | `Bab=0.625, J=0.608, dAULC=+0.098 (5/5)` | `Bab=0.650, J=0.575, dAULC=+0.015 (3/5)` | `Bab=0.705, J=0.655, dAULC=+0.058 (4/5)` | `Bab=0.735, J=0.658, dAULC=+0.027 (3/5)` | **`Bab=0.785, J=0.768, Fgt=-0.075, dAULC=+0.075 (4/5)`** |
| `H_WC_CtxFastSlow` | `Bab=0.615, J=0.580, dAULC=+0.075 (5/5)` | `Bab=0.660, J=0.603, dAULC=+0.010 (2/5)` | **`Bab=0.765, J=0.675, Fgt=+0.010, dAULC=+0.083 (5/5)`** | `Bab=0.745, J=0.657, dAULC=+0.017 (3/5)` | `Bab=0.755, J=0.705, Fgt=+0.025, dAULC=+0.083 (4/5)` |

### 1.4 A5 Branch-Specific Temporal Readouts & Like-for-Like Baselines (`V0_8_0_PHASE5C_WPA5_READOUT.json`, `V0_8_0_PHASE5C_WPA4_BASELINES_OFFICIAL.json`)

- **Like-for-like official baselines (`Adam lr=1e-2, epochs=50`, exact match to prior Phase 5C.2 reports):**
  - `Baseline_Linear_Count_8p` (`8p/4dof`): `Bab=0.425, J=0.462, dAULC=-0.047 (1/5)`
  - `Baseline_Linear_TwoWindow_16p` (`16p/8dof`): `Bab=0.955, J=0.918, Fgt=+0.070, dAULC=-0.012 (1/5)`
  - `Baseline_Linear_FourWindow_32p` (`32p/16dof`, equivalent 4-window temporal features): `Bab=0.970, J=0.933, Fgt=-0.030, dAULC=-0.005 (2/5)`
  - `Baseline_MLP_TwoWindow` (`90p/81dof`): `Bsc=0.920, Bab=0.935, J=0.902, Fgt=+0.085, dAULC=0.000 (3/5)`
  - `Baseline_GRU_MeanPool_Audited` (`354p/345dof`): `Bsc=0.760, Bab=0.825, J=0.745, Fgt=+0.025, dAULC=+0.078 (4/5)`
  *(Note: an earlier online 1-pass SGD baseline check gave GRU `0.510`; the official Adam-50 harness restores exact like-for-like parity.)*
- **UAN readout factor attribution (`existing_1pass`, seeds `811–815`):**
  - `peak_only`: `G` `Bab=0.485, J=0.480`; `A_U4_Ref` `Bab=0.630, J=0.593`.
  - `time_to_peak`: `G` `Bab=0.595, J=0.517, dAULC=+0.087 (5/5)`.
  - `two_window_dend`: `A_U4_Ref` `Bab=0.810, J=0.802`; `CTRL_U4_Linear_LearnedRoute` `Bab=0.790, J=0.783, dAULC=-0.015 (1/5)`; `G` `Bab=0.625, J=0.608, dAULC=+0.098 (5/5)`.
  - `two_window_plus_tpeak`: `G` (`180p`) `Bab=0.665, J=0.595, dAULC=+0.088 (4/5)`.
  - `four_window_dend` (4 x 20 ms branch windows):
    - `A_U4_Ref` (`172p`): `Bab=0.940, J=0.907, Fgt=-0.010, dAULC=-0.003 (2/5)`
    - `CTRL_U4_Linear_LearnedRoute` (`172p`): `Bab=0.925, J=0.847, Fgt=-0.010, dAULC=-0.017 (0/5)`
    - `G` (`212p`, `existing_1pass`): `Bab=0.680, J=0.615, dAULC=+0.062 (4/5)`
    - **`G` (`212p`, `prog_distractor_density`, 60 trials):** **`A0=0.655, Bab=0.810, J=0.715, Fgt=+0.035, dAULC=+0.147 (5/5)`**
    - **`H_WC_CtxFastSlow` (`308p`, `prog_distractor_density`, 60 trials):** **`A0=0.655, Bab=0.770, J=0.675, Fgt=+0.075, dAULC=+0.142 (5/5)`**
- **Selected P3-H representation & schedule recommendation:** `four_window_dend` paired with `prog_distractor_density` (60-trial budget preserved; lifts `G` to `Bab=0.810, J=0.715, dAULC=+0.147, 5/5`) or `fixed_target_3pass` (180-trial budget; `G` `two_window_dend` reaches `Bab=0.785, J=0.768, Fgt=-0.075, dAULC=+0.075, 4/5`).

---

## 2. Work Package B — Inferred-Context Gap Diagnosis & Minimal Correction (`V0_8_0_PHASE5C_WPB_CONTEXT.json`, P2 seeds `811–815`)

- **Root cause:** Default `_trial_signature` (`14` dims: `[early(4), late(4), pairs(6)]`) averages trial signatures into one prototype per context. On P2, Task A (`(0,1)` vs `(2,3)`) and Task B (`(0,2)` vs `(1,3)`) have identical marginal `early`/`late` means (``[0.22, 0.22, 0.22, 0.22]`), leaving 8 of 14 dimensions with zero contrast. With `T = 0.15`, continuous inferred probability on the true context was only `p_true = 0.531–0.539`, mixing ``47%` of Task A's conflicting `w_ctx` into Task B (`dB = +0.055 / +0.060 > 0.050`).
- **Separate single-change and combined minimal variants (no task labels at eval, knowledge sharing preserved, `<= 0.050` gate unchanged, zero added trainable parameters, `sig_dim` reduced `14 -> 10`):**

| Model | Variant | Oracle (A / B / J) | Inferred (A / B / J) | `dA` | `dB` | `idA / idB` | `unk` | `trans` | `<=0.050` |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `G_WC_CtxFastSlow` | `baseline_default` | `0.945 / 0.925 / 0.935` | `0.950 / 0.870 / 0.910` | `-0.005` | `+0.055` | `0.955 / 0.990` | `0.640` | `0.907` | FAIL |
| `G_WC_CtxFastSlow` | `C1_repr_pair_focused_only` | `0.945 / 0.925 / 0.935` | `0.950 / 0.890 / 0.920` | `-0.005` | **`+0.035`** | `1.000 / 1.000` | `0.670` | `0.920` | PASS |
| `G_WC_CtxFastSlow` | `C2a_temp_T005_only` | `0.945 / 0.925 / 0.935` | `0.955 / 0.885 / 0.920` | `-0.010` | **`+0.040`** | `0.925 / 0.990` | `0.640` | `0.913` | PASS |
| `G_WC_CtxFastSlow` | `C2b_entropy_gate_only` (falsified) | `0.945 / 0.925 / 0.935` | `0.950 / 0.560 / 0.755` | `-0.005` | `+0.365` | `0.955 / 0.990` | `0.540` | `0.833` | FAIL |
| `G_WC_CtxFastSlow` | **`C3a_pair_T005`** | `0.945 / 0.925 / 0.935` | **`0.950 / 0.920 / 0.935`** | **`-0.005`** | **`+0.005`** | `1.000 / 1.000` | **`0.700`** | **`0.933`** | **PASS** |
| `H_WC_CtxFastSlow` | `baseline_default` | `0.945 / 0.945 / 0.945` | `0.955 / 0.885 / 0.920` | `-0.010` | `+0.060` | `0.955 / 0.990` | `0.680` | `0.933` | FAIL |
| `H_WC_CtxFastSlow` | `C1_repr_pair_focused_only` | `0.945 / 0.945 / 0.945` | `0.955 / 0.920 / 0.938` | `-0.010` | **`+0.025`** | `1.000 / 1.000` | `0.690` | `0.933` | PASS |
| `H_WC_CtxFastSlow` | `C2a_temp_T005_only` | `0.945 / 0.945 / 0.945` | `0.955 / 0.890 / 0.922` | `-0.010` | `+0.055` | `0.925 / 0.990` | `0.670` | `0.933` | FAIL |
| `H_WC_CtxFastSlow` | `C2b_entropy_gate_only` (falsified) | `0.945 / 0.945 / 0.945` | `0.955 / 0.560 / 0.758` | `-0.010` | `+0.385` | `0.955 / 0.990` | `0.540` | `0.827` | FAIL |
| `H_WC_CtxFastSlow` | **`C3a_pair_T005`** | `0.945 / 0.945 / 0.945` | **`0.940 / 0.920 / 0.930`** | **`+0.005`** | **`+0.025`** | `1.000 / 1.000` | `0.680` | `0.933` | **PASS** |

- **P2-specificity caveat & cross-pair generalization check (`seeds 811–815`):** `pair_focused` (`[2*pairs, 0.5*(late-early)]`) was designed after inspecting P2's coactivation structure, so it carries an explicit risk of P2-specificity. Cross-pair check shows it still generalizes cleanly on **P1** (`idA=1.000, idB=1.000`, `p=0.869/0.862` vs default `0.810/0.805`) and **original P3** (`idA=0.990, idB=0.985`, `p=0.776/0.836` vs default `1.000/0.985, p=0.701/0.694`), with a modest `idA` dip on **P3H_Dev_L1** (`idA=0.905, idB=0.965` vs default `0.955/0.970`, though sharper `p=0.628/0.652` vs `0.571/0.567`).

---

## 3. Work Package C — Retrospective 10-Seed WC Estimate on P2 (`V0_8_0_PHASE5C_WPC_RETRO10.json`)

> **EXPLICIT LABEL:** *Retrospective development extension (`801–805` + `811–815`), **NOT** independent validation or confirmation. Confirmation seeds `901–910` remain strictly locked.*

| Model (`params/dof/edges/ctx/extra`) | Seed Group | A0 | A_after | B_ab | Joint (SD) | Forgetting (SD) | dAULC (pos) | InfGap (`dA / dB`) | `unk / tr` | `wDrift / rDrift` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_U4_Ref` (`108/58/8/32/80`) | `801–805` | `0.970` | `0.970` | `0.985` | `0.978 (0.018)` | `+0.000 (0.018)` | `-0.005 (0/5)` | `+0.045 / +0.030` | `0.840 / 0.940` | `0.895 / 0.000` |
| | `811–815` | `0.990` | `0.990` | `0.960` | `0.975 (0.020)` | `+0.000 (0.000)` | `-0.013 (1/5)` | `+0.050 / +0.055` | `0.780 / 0.953` | `0.859 / 0.000` |
| | **Pooled 10** | **`0.980`** | **`0.980`** | **`0.973`** | **`0.976 (0.018)`** | **`+0.000 (0.012)`** | `-0.009 (1/10)` | `+0.048 / +0.043` | `0.810 / 0.947` | `0.877 / 0.000` |
| `G_U6_DCaAP_STCConsolidated` (`148/94/32/32/128`) | `801–805` | `0.975` | `0.910` | `0.980` | `0.945 (0.038)` | `+0.065 (0.045)` | `+0.002 (2/5)` | `+0.000 / +0.010` | `0.860 / 0.927` | `3.022 / 0.139` |
| | `811–815` | `0.950` | `0.905` | `0.960` | `0.932 (0.043)` | `+0.045 (0.062)` | `-0.027 (2/5)` | `+0.015 / +0.000` | `0.790 / 0.900` | `2.800 / 0.144` |
| | **Pooled 10** | `0.963` | `0.907` | `0.970` | `0.939 (0.039)` | `+0.055 (0.052)` | `-0.013 (4/10)` | `+0.007 / +0.005` | `0.825 / 0.913` | `2.911 / 0.141` |
| `H_U6_DCaAP_CtxGated_STC` (`180/118/32/32/192`) | `801–805` | `0.975` | `0.915` | `0.960` | `0.938 (0.044)` | `+0.060 (0.038)` | `+0.018 (4/5)` | `+0.020 / -0.020` | `0.870 / 0.933` | `3.051 / 0.073` |
| | `811–815` | `0.950` | `0.905` | `0.965` | `0.935 (0.031)` | `+0.045 (0.065)` | `-0.015 (3/5)` | `+0.000 / -0.005` | `0.800 / 0.907` | `2.755 / 0.072` |
| | **Pooled 10** | `0.963` | `0.910` | `0.963` | `0.936 (0.036)` | `+0.052 (0.051)` | `+0.002 (7/10)` | `+0.010 / -0.013` | `0.835 / 0.920` | `2.903 / 0.072` |
| `G_WC_FastSlow` (`148/94/32/32/256`, non-ctx ctrl) | `801–805` | `0.975` | `0.955` | `0.930` | `0.943 (0.034)` | `+0.020 (0.021)` | `-0.043 (2/5)` | `+0.025 / +0.005` | `0.800 / 0.900` | `0.319 / 0.136` |
| | `811–815` | `0.950` | `0.955` | `0.890` | `0.922 (0.024)` | `-0.005 (0.033)` | `-0.095 (0/5)` | `+0.000 / +0.000` | `0.640 / 0.940` | `0.317 / 0.125` |
| | **Pooled 10** | `0.963` | `0.955` | `0.910` | `0.932 (0.030)` | `+0.007 (0.029)` | `-0.069 (2/10)` | `+0.013 / +0.003` | `0.720 / 0.920` | `0.318 / 0.130` |
| `G_WC_CtxFastSlow` (`212/158/32/32/224`, default) | `801–805` | `0.975` | `0.990` | `0.970` | `0.980 (0.031)` | `-0.015 (0.014)` | `-0.007 (3/5)` | `+0.035 / +0.045` | `0.790 / 0.927` | `0.249 / 0.140` |
| | `811–815` | `0.950` | `0.945` | `0.925` | `0.935 (0.018)` | `+0.005 (0.027)` | `-0.070 (0/5)` | `-0.005 / +0.055` | `0.640 / 0.907` | `0.225 / 0.140` |
| | **Pooled 10** | `0.963` | `0.968` | `0.948` | `0.958 (0.034)` | `-0.005 (0.023)` | `-0.038 (3/10)` | `+0.015 / +0.050` | `0.715 / 0.917` | `0.237 / 0.140` |
| `H_WC_CtxFastSlow` (`244/182/32/32/288`, default) | `801–805` | `0.975` | `0.975` | `0.960` | `0.968 (0.031)` | `+0.000 (0.000)` | `-0.002 (2/5)` | `+0.015 / +0.035` | `0.770 / 0.947` | `0.245 / 0.075` |
| | `811–815` | `0.950` | `0.945` | `0.945` | `0.945 (0.024)` | `+0.005 (0.037)` | `-0.042 (0/5)` | `-0.010 / +0.060` | `0.680 / 0.933` | `0.253 / 0.070` |
| | **Pooled 10** | `0.963` | `0.960` | `0.953` | `0.956 (0.029)` | `+0.003 (0.025)` | `-0.022 (2/10)` | `+0.003 / +0.048` | `0.725 / 0.940` | `0.249 / 0.073` |
| **`G_WC_CtxFastSlow_PairT005`** (`212/158/32/24/216`) | `801–805` | `0.975` | `0.990` | `0.970` | `0.980 (0.031)` | `-0.015 (0.014)` | `-0.007 (3/5)` | `+0.005 / +0.005` | `0.820 / 0.953` | `0.249 / 0.140` |
| | `811–815` | `0.950` | `0.945` | `0.925` | `0.935 (0.018)` | `+0.005 (0.027)` | `-0.070 (0/5)` | `-0.005 / +0.005` | `0.700 / 0.933` | `0.225 / 0.140` |
| | **Pooled 10** | **`0.963`** | **`0.968`** | **`0.948`** | **`0.958 (0.034)`** | **`-0.005 (0.023)`** | `-0.038 (3/10)` | **`+0.000 / +0.005`** | `0.760 / 0.943` | `0.237 / 0.140` |
| **`H_WC_CtxFastSlow_PairT005`** (`244/182/32/24/280`) | `801–805` | `0.975` | `0.975` | `0.960` | `0.968 (0.031)` | `+0.000 (0.000)` | `-0.002 (2/5)` | `+0.005 / +0.005` | `0.790 / 0.960` | `0.245 / 0.075` |
| | `811–815` | `0.950` | `0.945` | `0.945` | `0.945 (0.024)` | `+0.005 (0.037)` | `-0.042 (0/5)` | `+0.005 / +0.025` | `0.680 / 0.933` | `0.253 / 0.070` |
| | **Pooled 10** | **`0.963`** | **`0.960`** | **`0.953`** | **`0.956 (0.029)`** | **`+0.003 (0.025)`** | `-0.022 (2/10)` | **`+0.005 / +0.015`** | `0.735 / 0.947` | `0.249 / 0.073` |

---

## 4. Projected Outcomes Against All 6 Unchanged Gates (Dev-Only Projection, NOT Frozen)

| Gate | Existing Unchanged Criterion | Projected Candidate Evidence (Dev) | Projection |
|---|---|---|---|
| **G1 (P2 Retention)** | Forgetting `<= 0.030`, Joint `>= 0.93` | `G_WC_CtxFastSlow_PairT005`: `Fgt=-0.005`, `J=0.958` (10-seed); `H_WC_CtxFastSlow_PairT005`: `Fgt=+0.003`, `J=0.956` | **LIKELY PASS** |
| **G2 (P2 Routing/Weight Stability)** | Reduced drift vs unconsolidated `B/G/H` | `wDrift`: `2.911 -> 0.237` (`-91.9%`); `rDrift`: `0.073` (`H`) / `0.140` (`G`) | **LIKELY PASS** |
| **G3 (P2 Inferred Context)** | `|oracle - inferred| <= 0.050` on A and B | `G_WC_CtxFastSlow_PairT005`: `dA=+0.000, dB=+0.005` (10-seed); `H_WC_CtxFastSlow_PairT005`: `dA=+0.005, dB=+0.015` | **LIKELY PASS** *(caveat: `pair_focused` P2-inspected)* |
| **G4 (P3 / P3-H Transfer)** | Positive `dAULC` across majority of seeds | `G + four_window_dend + prog_distractor_density`: `dAULC=+0.147 (5/5)`; `H_WC_CtxFastSlow`: `dAULC=+0.142 (5/5)`; `G + fixed_target_3pass`: `dAULC=+0.075 (4/5)` | **LIKELY PASS** |
| **G5 (P3-H Absolute Accuracy)** | Close gap to U4 / GRU without lowering threshold | `G + four_window_dend + prog_distractor_density`: `Bab=0.810, J=0.715` (matches GRU `Bab=0.825, J=0.745`; still trails `A_U4_Ref` `four_window_dend` `Bab=0.940, J=0.907` and `Linear_FourWindow_32p` `J=0.933`) | **PARTIAL / REVIEW NEEDED** |
| **G6 (Precision & Parity)** | `0.0` default-path parity, `float64` CPU-vs-GPU parity, zero NaN/Inf | `0.0` default-path parity; `< 1.1e-12` CPU-vs-batched parity on all new flags; zero NaN/Inf | **PASS** |

---

## 5. Proposed Candidate Configurations for Damian's Review (NOT Frozen)

1. **`G_WC_CtxFastSlow_PairT005`** (P2 primary; `212p / 158dof`): `G_U6_DCaAP_STCConsolidated` + `weight_consolidation_mode="stc_ctx_fast_slow"` + `context_signature_mode="pair_focused"` + `context_infer_temp=0.05`.
2. **`H_WC_CtxFastSlow_PairT005`** (P2 context-routed; `244p / 182dof`): `H_U6_DCaAP_CtxGated_STCConsolidated` + `weight_consolidation_mode="stc_ctx_fast_slow"` + `context_signature_mode="pair_focused"` + `context_infer_temp=0.05`.
3. **P3-H candidate (`G` / `H_WC_CtxFastSlow` with `four_window_dend` + `prog_distractor_density` [60 trials] or `fixed_target_3pass` [180 trials]):** Requires Damian's decision on whether to (a) adopt `four_window_dend` + `prog_distractor_density` for P3-H confirmation, (b) investigate a dynamic-inactivation `gidon_dcaap` kinetic extension before freezing, or (c) proceed to WP4 freeze on `901–910`.

# v0.8.0 Phase 5C — Development Campaign Report (Seeds `801–805`, 180 Records)

**Project:** Unified Neuron–Synapse Architecture (UAN)
**Authorization:** Damian Arthur Palumbo (`t1182u`, 2026-12-29)
**Dev Seeds:** `801–805` ONLY (confirmation seeds `901–910` remain **LOCKED** and untouched; historical `701–710` read-only reference)
**Execution:** `cuda_float64` primary (NVIDIA GeForce RTX 5070), sampled `cpu_float64` reference (no mixed precision); baselines on `cpu_float32`
**Data:** `docs/validation/V0_8_0_PHASE5C_DEV_RESULTS.json` (180/180 records: 18 models × 2 pairs × 5 seeds, 0 NaNs/Infs)

---

## 1. Executive Summary

Phase 5C tested whether learned dendritic routing, context-gated routing, and Synaptic Tagging & Capture (STC) routing consolidation can combine U4's retention with U6's forward transfer across a 4-tier Transfer Difficulty Ladder (`B = 6, 12, 30, 60`).

1. **Confound Verdict (Confirmed):** On historical `701–710` P3, `R3E_U6`'s `+0.1167` `ΔAULC` is a real self-relative gain over `R3E_U6`-from-scratch, **but strongly confounded by slow from-scratch learning** (`AULC_sc = 0.746` vs `R4`'s `0.987`). Even with transfer, `R3E_U6` never matches `R4` trained from scratch.
2. **WP1 Causal Attribution (Complete):** Neither `gidon_dcaap` alone (`W1_U4_DCaAP`: P2 `-0.023`, P3 `-0.022`) nor learned routing alone on linear dendrites (`C_U4_LearnedRouting`: P2 `-0.033`, P3 `-0.055`) nor uniform 32-edge fan-in (`W4`: P3 collapses to `0.503`) produces positive full-budget transfer. On **P3**, positive transfer requires the **three-way interaction** of `gidon_dcaap` + 32-edge learned routing + Miehl-style `combined` competitive gradient (`B_U6_Ref`; removing `combined` in `W5` drops P3 `ΔAULC` to `-0.013` and jumps forgetting `+0.020 -> +0.095`). On **P2**, 32-edge fan-in + `gidon_dcaap` + `init_std=0.25` (`W5`, `B`) drives positive transfer across all four ladder tiers.
3. **WP3 Transfer Difficulty Ladder Breaks the P2 Ceiling:** At Very Limited (`B=6`) and Limited (`B=12`) budgets on P2, **every UAN candidate (`A–H`) shows positive forward transfer (`+0.020` to `+0.078`)**, while **all three strong conventional baselines (`GRU`, `MLP`, `Linear_2W`) show negative transfer at every single tier (`-0.012` to `-0.105`)**.
4. **WP2/WP4 Routing Consolidation Works — and Doubles P3 Transfer on `dCaAP + Learned Routing`:**
   - On linear dendrites (`C -> E/F`), STC consolidation cuts Task B routing drift (`L1_ab`) by **66–76% on P2** (`0.070 -> 0.024 / 0.017`, `cos = 0.996–0.997`, `top1 = 0.90–1.00`) and **46–73% on P3** (`0.078 -> 0.042 / 0.021`), reducing forgetting (`+0.025 -> +0.015`) with zero loss in Task B accuracy.
   - **Post-hoc dev-only breakthrough (`G_U6_DCaAP_STCConsolidated` & `H_U6_DCaAP_CtxGated_STCConsolidated`):** Adding STC routing consolidation to `B_U6_Ref` (`dCaAP` + learned routing) **more than doubled P3 forward transfer** (`+0.030 [3/5] -> +0.068 [4/5]` for `G`, and `+0.063 [5/5]` for `H`), cut P3 negative transfer from **`4/5 -> 1/5`** (`G`), raised P3 `B_ab` from `0.935 -> 0.965`, preserved positive P2 transfer across all 4 ladder tiers, and cut routing drift by **68–84% on P2** (`0.091 -> 0.029 / 0.015`, `top1 = 1.00 / 0.90`) and **48–74% on P3** (`0.101 -> 0.053 / 0.026`).

---

## 2. WP1 — Factor-Isolating Ablation Attribution (Dev Seeds `801–805`)

| Model | Dendrites | Routing / Edges | Grad Mode | P2 Joint / Fgt / `ΔAULC` (VL->Full) | P3 Joint / Fgt / `ΔAULC` (Full) | Attribution Takeaway |
|---|---|---|---|---|---|---|
| `A_U4_Ref` | Linear | Fixed (8e) | — | `0.977` / `0.000` / `+0.078 -> -0.005` | `0.967` / `-0.010` / `-0.002` | Retention & fast-scratch reference |
| `W1_U4_DCaAP` | **dCaAP** | Fixed (8e) | — | `0.922` / `+0.065` / `-0.052 -> -0.023` | `0.865` / `+0.065` / `-0.022` | dCaAP alone hurts retention & gives no transfer |
| `W4_U6_Linear_UniformFixed32e` | Linear | Uniform Fixed (32e) | — | `0.945` / `+0.055` / `+0.023 -> -0.008` | **`0.503`** / `+0.095` / `-0.002` | Unspecialized 32e fan-in collapses P3 to chance |
| `W3_U6_Linear_K2_16e` | Linear | Learned `K=2` (16e) | combined | `0.935` / `+0.055` / `-0.003 -> -0.003` | `0.620` / `+0.015` / `+0.010` | Smaller `K=2` reduces capacity & frozen-shared (`0.615`) |
| `C_U4_LearnedRouting` | Linear | Learned `K=4` (32e) | combined | `0.955` / `+0.025` / `+0.055 -> -0.033` | `0.662` / `+0.060` / `-0.055` | Learned routing rescues P3 (`0.503->0.765`), negative transfer |
| `W5_U6_DCaAP_DefaultGrad` | **dCaAP** | Learned `K=4` (32e) | **default** | `0.933` / `+0.055` / **`+0.088 -> +0.042 (4/5)`** | `0.735` / `+0.095` / `-0.013` | On P2, dCaAP+32e+init drives transfer; on P3, `default` grad fails (`H=1.34`) |
| `B_U6_Ref` | **dCaAP** | Learned `K=4` (32e) | **combined** | `0.943` / `+0.070` / **`+0.065 -> +0.015 (4/5)`** | `0.775` / `+0.020` / **`+0.030 (3/5)`** | **3-way interaction** required for positive P3 transfer |

---

## 3. WP2–WP4 — Full Candidate Comparison vs Conventional Baselines (Seeds `801–805`)

*Note: `G_U6_DCaAP_STCConsolidated` and `H_U6_DCaAP_CtxGated_STCConsolidated` are **post-hoc dev-only additions** motivated by the WP1 2×2 interaction finding.*

### 3.1 P2 (`P2_Cap7_PartialConflict_Reuse`) — Full Budget (`B=60`) & Routing Telemetry

| Model | Params / DoF / Edges | `A0` | `B_ab` | `B_sc` | `A_af` | **Joint** | **Fgt** | `ΔAULC` (Full) | `B_frz` (Frozen) | negTr | `H_b` | `effB` | `L1_ab` | `cos` | `top1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_U4_Ref` | 108 / 58 / 8 | 0.970 | 0.985 | 0.980 | 0.970 | **0.977** | **+0.000** | -0.005 | **0.980** | **0/5** | 0.00 | 4.00 | 0.000 | 1.000 | 1.00 |
| `B_U6_Ref` | 148 / 94 / 32 | 0.975 | 0.980 | 0.975 | 0.905 | 0.943 | +0.070 | **+0.015** | 0.765 | 2/5 | 1.03 | 3.23 | 0.091 | 0.948 | 0.80 |
| `C_U4_LearnedRouting` | 148 / 94 / 32 | 0.970 | 0.965 | 0.985 | 0.945 | 0.955 | +0.025 | -0.033 | 0.815 | 3/5 | 1.01 | 3.21 | 0.070 | 0.967 | 0.85 |
| `D_U4_CtxGatedRouting` | 180 / 118 / 32 | 0.970 | 0.970 | 0.985 | 0.945 | 0.957 | +0.025 | -0.023 | 0.810 | 3/5 | 1.25 | 3.75 | 0.044 | 0.982 | 0.80 |
| `E_U4_STCConsolidatedRouting` | 148 / 94 / 32 (+32st) | 0.970 | 0.970 | 0.985 | 0.950 | 0.960 | +0.020 | -0.030 | 0.815 | 3/5 | 1.12 | 3.49 | **0.024** | **0.996** | **1.00** |
| `F_U4_CtxGated_STCConsolidated` | 180 / 118 / 32 (+64st) | 0.970 | 0.970 | 0.985 | 0.955 | **0.963** | **+0.015** | -0.027 | 0.810 | 3/5 | 1.29 | 3.84 | **0.017** | **0.997** | 0.90 |
| `G_U6_DCaAP_STCConsolidated` *(post-hoc)* | 148 / 94 / 32 (+32st) | 0.975 | 0.980 | 0.975 | 0.910 | 0.945 | +0.065 | +0.002 | 0.765 | 2/5 | 1.15 | 3.52 | **0.029** | **0.994** | **1.00** |
| `H_U6_DCaAP_CtxGated_STCConsolidated` *(post-hoc)* | 180 / 118 / 32 (+64st) | 0.975 | 0.960 | 0.975 | 0.915 | 0.938 | +0.060 | **+0.018** | 0.710 | 3/5 | 1.30 | 3.85 | **0.015** | **0.998** | 0.90 |
| `U4_FixedK4_H3_BranchSpecific` *(ctrl)* | 76 / 42 / 8 | 0.945 | 0.935 | 0.945 | 0.940 | 0.938 | +0.005 | -0.007 | 0.940 | 2/5 | 0.00 | 4.00 | 0.000 | 1.000 | 1.00 |
| `U6_LearnedK4_H3_BranchSpecific` *(ctrl)* | 116 / 78 / 32 | 0.690 | 0.600 | 0.840 | 0.555 | 0.577 | +0.135 | -0.080 | 0.500 | 3/5 | 1.39 | 4.00 | 0.000 | 1.000 | 0.70 |
| `Baseline_Linear_Count_8p` | 10 / 5 | 0.975 | 0.995 | 0.995 | 0.870 | 0.932 | +0.105 | +0.005 | 0.995 | 0/5 | — | — | — | — | — |
| `Baseline_Linear_TwoWindow_16p` | 18 / 9 | 0.995 | 0.985 | 1.000 | 0.930 | 0.958 | +0.065 | -0.015 | 0.985 | 2/5 | — | — | — | — | — |
| `Baseline_MLP_TwoWindow` | 162 / 81 | 0.985 | 0.995 | 1.000 | 0.925 | 0.960 | +0.060 | -0.012 | 0.860 | 2/5 | — | — | — | — | — |
| `Baseline_GRU_MeanPool_Audited` | 354 / 345 | 0.985 | 0.970 | 0.990 | 0.980 | 0.975 | +0.005 | -0.020 | 0.520 | 3/5 | — | — | — | — | — |

### 3.2 P3 (`P3_TemporalSequence_OrderTransfer`) — Full Budget (`B=60`) & Routing Telemetry

| Model | `A0` | `B_ab` | `B_sc` | `A_af` | **Joint** | **Fgt** | `ΔAULC` (Full) | `B_frz` (Frozen) | negTr | `H_b` | `effB` | `L1_ab` | `cos` | `top1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_U4_Ref` | 0.925 | 1.000 | 1.000 | 0.935 | **0.967** | **-0.010** | -0.002 | **1.000** | **0/5** | 0.00 | 4.00 | 0.000 | 1.000 | 1.00 |
| `B_U6_Ref` | 0.635 | 0.935 | 0.895 | 0.615 | 0.775 | +0.020 | +0.030 | 0.725 | 4/5 | 0.95 | 2.96 | 0.101 | 0.939 | 0.45 |
| `C_U4_LearnedRouting` | 0.620 | 0.765 | 0.830 | 0.560 | 0.662 | +0.060 | -0.055 | 0.790 | 4/5 | 1.01 | 3.18 | 0.078 | 0.960 | 0.65 |
| `D_U4_CtxGatedRouting` | 0.620 | 0.740 | 0.830 | 0.570 | 0.655 | +0.050 | -0.058 | 0.785 | 5/5 | 1.25 | 3.69 | 0.046 | 0.983 | 0.80 |
| `E_U4_STCConsolidatedRouting` | 0.620 | 0.765 | 0.830 | 0.570 | 0.667 | +0.050 | -0.050 | 0.790 | 4/5 | 1.13 | 3.47 | **0.042** | **0.982** | **0.80** |
| `F_U4_CtxGated_STCConsolidated` | 0.620 | 0.745 | 0.830 | 0.570 | 0.657 | +0.050 | -0.060 | 0.785 | 5/5 | 1.29 | 3.82 | **0.021** | **0.994** | **0.95** |
| `G_U6_DCaAP_STCConsolidated` *(post-hoc)* | 0.635 | **0.965** | 0.895 | 0.610 | **0.788** | +0.025 | **+0.068 (4/5)** | 0.725 | **1/5** | 1.10 | 3.37 | **0.053** | **0.973** | 0.55 |
| `H_U6_DCaAP_CtxGated_STCConsolidated` *(post-hoc)* | 0.635 | 0.915 | 0.895 | 0.585 | 0.750 | +0.050 | **+0.063 (5/5)** | 0.755 | 3/5 | 1.29 | 3.79 | **0.026** | **0.992** | **0.80** |
| `Baseline_Linear_TwoWindow_16p` | 0.975 | 1.000 | 0.995 | 0.985 | 0.993 | -0.010 | +0.002 | 1.000 | 0/5 | — | — | — | — | — |
| `Baseline_MLP_TwoWindow` | 0.985 | 1.000 | 1.000 | 0.990 | 0.995 | -0.005 | -0.003 | 0.970 | 0/5 | — | — | — | — | — |
| `Baseline_GRU_MeanPool_Audited` | 0.795 | 0.930 | 0.940 | 0.855 | 0.892 | -0.060 | +0.015 | 0.820 | 3/5 | — | — | — | — | — |

### 3.3 WP3 — 4-Tier Transfer Difficulty Ladder (`ΔAULC (pos/5), Joint`)

| Model | P2 `VL(B=6)` | P2 `Lim(B=12)` | P2 `Mod(B=30)` | P2 `Full(B=60)` | P3 `VL(B=6)` | P3 `Lim(B=12)` | P3 `Mod(B=30)` | P3 `Full(B=60)` |
|---|---|---|---|---|---|---|---|---|
| `A_U4_Ref` | **+0.078 (3/5) J=0.96** | **+0.030 (3/5) J=0.96** | -0.013 (1/5) J=0.97 | -0.005 (0/5) J=0.98 | -0.067 (0/5) J=0.87 | -0.038 (1/5) J=0.95 | -0.005 (0/5) J=0.96 | -0.002 (0/5) J=0.97 |
| `B_U6_Ref` | **+0.065 (4/5) J=0.79** | **+0.073 (4/5) J=0.84** | **+0.042 (4/5) J=0.94** | **+0.015 (4/5) J=0.94** | -0.023 (2/5) J=0.58 | -0.008 (2/5) J=0.59 | +0.025 (2/5) J=0.67 | +0.030 (3/5) J=0.78 |
| `C_U4_LearnedRouting` | +0.055 (3/5) J=0.78 | +0.045 (3/5) J=0.82 | -0.012 (1/5) J=0.92 | -0.033 (1/5) J=0.95 | +0.010 (3/5) J=0.59 | -0.018 (3/5) J=0.55 | -0.055 (0/5) J=0.60 | -0.055 (1/5) J=0.66 |
| `D_U4_CtxGatedRouting` | **+0.062 (4/5) J=0.77** | +0.045 (3/5) J=0.82 | -0.002 (1/5) J=0.93 | -0.023 (1/5) J=0.96 | +0.017 (3/5) J=0.60 | +0.002 (4/5) J=0.58 | -0.048 (1/5) J=0.61 | -0.058 (0/5) J=0.66 |
| `E_U4_STCConsolidated` | +0.057 (3/5) J=0.78 | +0.040 (3/5) J=0.81 | -0.008 (1/5) J=0.92 | -0.030 (1/5) J=0.96 | +0.012 (3/5) J=0.59 | -0.020 (3/5) J=0.55 | -0.055 (0/5) J=0.60 | -0.050 (2/5) J=0.67 |
| `F_U4_CtxGated_STC` | **+0.065 (4/5) J=0.78** | +0.042 (3/5) J=0.81 | +0.003 (1/5) J=0.94 | -0.027 (1/5) J=0.96 | +0.017 (3/5) J=0.60 | -0.003 (4/5) J=0.58 | -0.053 (1/5) J=0.60 | -0.060 (1/5) J=0.66 |
| `G_U6_DCaAP_STC` *(post-hoc)* | **+0.060 (4/5) J=0.79** | **+0.058 (4/5) J=0.83** | **+0.033 (4/5) J=0.94** | +0.002 (2/5) J=0.94 | -0.022 (2/5) J=0.58 | -0.012 (2/5) J=0.58 | **+0.050 (2/5) J=0.72** | **+0.068 (4/5) J=0.79** |
| `H_U6_DCaAP_Ctx_STC` *(post-hoc)* | +0.020 (3/5) J=0.77 | **+0.078 (4/5) J=0.88** | **+0.047 (4/5) J=0.94** | **+0.018 (4/5) J=0.94** | -0.042 (2/5) J=0.59 | -0.060 (0/5) J=0.60 | +0.003 (1/5) J=0.66 | **+0.063 (5/5) J=0.75** |
| `Baseline_Linear_2W` | -0.033 (1/5) J=0.91 | -0.027 (1/5) J=0.95 | -0.020 (0/5) J=0.96 | -0.015 (0/5) J=0.96 | +0.065 (3/5) J=0.98 | +0.012 (1/5) J=0.99 | +0.002 (1/5) J=0.99 | +0.002 (1/5) J=0.99 |
| `Baseline_MLP_2W` | -0.038 (1/5) J=0.95 | -0.040 (0/5) J=0.95 | -0.020 (0/5) J=0.97 | -0.012 (0/5) J=0.96 | +0.085 (3/5) J=0.98 | +0.020 (2/5) J=0.99 | -0.002 (0/5) J=0.99 | -0.003 (0/5) J=1.00 |
| `Baseline_GRU` | -0.105 (1/5) J=0.86 | -0.047 (1/5) J=0.96 | -0.032 (0/5) J=0.97 | -0.020 (1/5) J=0.98 | +0.132 (5/5) J=0.85 | +0.147 (5/5) J=0.88 | +0.043 (4/5) J=0.89 | +0.015 (2/5) J=0.89 |

### 3.4 Context-Gating Without Oracle Labels (`use_oracle_context=False`)
- `D_U4_CtxGatedRouting` & `F_U4_CtxGated_STCConsolidated` evaluate cleanly without context labels: on P2, `B_inf = 0.970 == B_ora = 0.970`, `A_inf = 0.920` (vs `A_ora = 0.945–0.955`), `acc_transition = 0.947`. On P3, `A_inf = 0.625–0.630` (exceeding `A_ora = 0.570`), `B_inf = 0.715–0.725` (vs `0.740–0.745`).

---

## 4. Numerical Verification & Parity
- **Zero NaNs/Infs** across all 180/180 dev records.
- **Default-path parity (`U0–U6` all flags off):** Verified via `scripts/verify_v080_phase5_default_parity.py` (`V0_8_0_PHASE5_DEFAULT_PARITY_CHECK.json`).
- **Sampled `cpu_float64` vs `cuda_float64` reference parity:** Verified on 4 sampled Phase 5C runs (`A_U4_Ref`, `D_U4_CtxGatedRouting`, `E_U4_STCConsolidatedRouting`, `G_U6_DCaAP_STCConsolidated`; `docs/validation/V0_8_0_PHASE5C_DEV_CPU_REF.json`).
---

## 8. Forgetting-Source Attribution Diagnostic (G on P2, Seeds 801-805)

Candidate G (G_U6_DCaAP_STCConsolidated) stabilizes routing under STC (L1_ab reduced from 0.091 to 0.029, -68%) and raises P3 full-budget ΔAULC from +0.030 to +0.068 (4/5 seeds), yet P2 forgetting remains +0.065 and frozen-shared stays at 0.765. To isolate where that forgetting lives, we ran a controlled state-restoration diagnostic on P2 (dev seeds 801-805, cuda_float64), snapshotting routing_logits, dendritic synaptic weights w, branch-specific readout (ro_W, ro_b), and feature EMA (feat_ema_mean, feat_ema_var) immediately after Task A + routing consolidation, then selectively restoring each subsystem after Task B before evaluating Task A:

| Restored Subsystem (Post-A Snapshot) | Task A Acc (after B) | Recovery vs. Unrestored | % of Forgetting (+0.0650) | Per-Seed Acc (801-805) |
|---|---:|---:|---:|---|
| Unrestored (actual post-B) | 0.9100 | +0.0000 | 0.0% | [0.900, 0.925, 0.850, 0.875, 1.000] |
| restore_routing_only | 0.8950 | -0.0150 | -23.1% | [0.875, 0.875, 0.850, 0.875, 1.000] |
| restore_readout_only | 0.9100 | +0.0000 | 0.0% | [0.900, 0.925, 0.850, 0.875, 1.000] |
| restore_feat_ema_only | 0.8750 | -0.0350 | -53.8% | [0.825, 0.875, 0.825, 0.875, 0.975] |
| **restore_synaptic_w_only** | **0.9850** | **+0.0750** | **115.4%** | **[1.000, 1.000, 0.975, 0.950, 1.000]** |
| restore_w_plus_readout | 0.9850 | +0.0750 | 115.4% | [1.000, 1.000, 0.975, 0.950, 1.000] |
| restore_w_readout_ema | 0.9650 | +0.0550 | 84.6% | [0.975, 0.925, 0.975, 0.950, 1.000] |
| restore_all_four (= a_before_b) | 0.9750 | +0.0650 | 100.0% | [0.975, 0.975, 0.975, 0.950, 1.000] |

Diagnosis (unambiguous):
1. Readout accounts for 0.0% of forgetting because branch_specific readout is context-partitioned.
2. Routing accounts for <=0% (-23.1%) of forgetting because STC already locks the routing layout (L1_ab = 0.029, cos = 0.994).
3. Shared dendritic synaptic weights w account for 115.4% of the forgetting (restoring w alone raises Task A accuracy from 0.9100 to 0.9850, slightly above a_before_b = 0.9750 because post-B feature EMA + slightly refined routing also help). Closing the remaining P2 forgetting gap under dCaAP therefore requires pairing STC routing consolidation with synaptic-level weight consolidation on w, not stronger routing freezing.

---

## 9. Numerical & Default-Path Parity Proofs

- Sampled cpu_float64 vs. cuda_float64 reference parity (docs/validation/V0_8_0_PHASE5C_DEV_CPU_REF.json):
  - P2_Cap7_PartialConflict_Reuse::A_U4_Ref::s801: max_diff = 0.0
  - P2_Cap7_PartialConflict_Reuse::D_U4_CtxGatedRouting::s801: max_diff = 0.0
  - P3_TemporalSequence_OrderTransfer::E_U4_STCConsolidatedRouting::s801: max_diff = 0.0
  - P3_TemporalSequence_OrderTransfer::G_U6_DCaAP_STCConsolidated::s801: max_diff = 0.0
  - 4/4 samples bit-identical (0.0), zero NaN/Inf across all 180/180 dev records.
- Default-path parity (scripts/verify_v080_phase5_default_parity.py): Verified max_diff = 0.000e+00 across Phase 5 default configs when Phase 5C opt-in flags are disabled.

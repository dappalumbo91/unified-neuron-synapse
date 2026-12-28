# Gate A Follow-Up (v0.6.1): Train-Only K2 Calibration & Spatially Segregated Dendritic Input Test

**Architecture Version:** `v0.6.1`  
**Preservation Notice:** `v0.6.0` Gate A results (`docs/validation/GATE_A_BIOLOGICAL_CORRESPONDENCE_REPORT.md/.json`), parameter profile (`human_acute_l23_it_gate_a_v0.6.0.json`), and ledger records remain **immutable and untouched**.  
**Data-Integrity Boundary:** All diagnosis, hyperparameter search, and 5-fold donor-grouped cross-validation ran **strictly inside the 55 training donors (207 cells)** (`donor_overlap_count = 0`). The 12 previously observed donors were **never** used for parameter selection.

---

## 1. Root-Cause Diagnosis of `v0.6.0` K2 AIS Under-Firing

Investigation strictly inside the 55 training donors identified two coupled causes:

1. **CV Selection Penalty Defect in `v0.6.0`:** `composite_cv_loss` added up to `+7.5` (`1.5 * min(isi_adapt_ratio_mae, 5.0)`) when adaptation was finite, but only `+5.0` when `isi_adapt_ratio_mae` was `None` (AIS silent). Cross-validation therefore actively rewarded silencing the AIS. In `v0.6.1`, `composite_cv_loss_v061` penalizes `None` adaptation by `+15.0` (strictly worse than the maximum finite penalty `+7.5`).
2. **AIS Passive-Partition Scaling:** In `K2` passive partitioning (`_build_k2_passive`), `g_L[ais] ≈ 0.10 * g_in` (~1 nS), roughly 10x smaller than `P0`'s somatic leak. Consequently, `v0.6.0`'s selected K2 parameters (`v_thresh_offset = +2.0 mV`, `a_ais = 2.0 nS`, `b_ais = 70.0 pA`, `g_sa = 30.0 nS`) starved the AIS of depolarizing drive (`frac_sweeps_ge3_spikes = 0.002`, `ar = None`).

---

## 2. Train-Only 55-Donor 5-Fold Donor-Grouped CV Comparison

All models were evaluated under identical protocols, canonical units (`mV, ms, nS, pF, pA`), solver settings (`dt = 0.1 ms`, `adex_substeps = 8`, `float64`), and corrected scoring rule (`composite_cv_loss_v061`):

| Model | CV Loss (v0.6.1) | f-I MAE (Hz) | f-I RMSE (Hz) | Rheobase MAE (pA) | ISI Adapt Ratio MAE | Adapt Mean MAE | Sweeps >=3 Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P0_AdEx` (`v0.6.0` ref) | **12.292** | 5.374 | 7.161 | **109.5** | **5.438** | **0.0864** | 2.5% |
| `K2_Compartmental_AdEx` (`v0.6.0` hist.) | 18.856 | 5.472 | 7.422 | 113.6 | N/A (under-fired) | N/A | 0.2% |
| `K2_Compartmental_AdEx` (`v0.6.1` cal.) | 12.381 | **5.316** | **7.158** | 111.4 | 9.223 (5/5 folds) | 0.1261 | 1.9% |

- **Selected `K2` `v0.6.1` hyperparameters (train-only):** `v_thresh_offset = -2.5 mV`, `delta_t = 2.5 mV`, `a_ais = 0.0 nS`, `b_ais = 10.0 pA`, `tau_w = 200.0 ms`, `t_ref = 2.0 ms`, `g_ds = 12.0 nS`, `g_sa = 100.0 nS` (saved to `configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json`).
- **Judgment:** `K2` AIS under-firing is resolved across all 5/5 donor-grouped CV folds and achieves the lowest CV f-I MAE (`5.316 Hz`), while `P0_AdEx` remains the best somatic current-clamp reference (`cv_loss = 12.292`, `adapt_mean_mae = 0.0864`).

---

## 3. Previously Observed 12-Donor Diagnostic Check (`previously_observed_diagnostic`)

> **WARNING:** These 12 donors were previously observed in `v0.6.0` and informed diagnostic direction. This check is **NOT** an untouched independent or confirmatory test. A fresh independent human cohort is required for confirmatory validation.

| Model (`previously_observed_diagnostic`) | Passive-Anchored f-I MAE (Hz) | Rheobase MAE (pA) | ISI Adapt Ratio MAE | Adapt Mean MAE | Subtype-Prior f-I MAE (Hz) |
|---|---:|---:|---:|---:|---:|
| `P0_AdEx` (`v0.6.0` ref, re-scored with v0.6.1 scorer) | **5.062** | **109.1** | **4.500** | **0.0684** | — |
| `K2_Compartmental_AdEx` (`v0.6.1` cal.) | 5.071 | 110.6 | 13.896 | 0.1071 | 6.558 |

**Scoring-rule note:** The `v0.6.1` follow-up scorer (`scripts/run_v061_k2_calibration.py::_score_subset`) defines rheobase from the lowest sweep amplitude with a positive rate and reads adaptation from the highest-amplitude sweep with at least 3 spikes, whereas the `v0.6.0` Gate A scorer used recorded `rheobase_i` and a different adaptation-sweep selection. All rows above use the `v0.6.1` scorer so models within this follow-up are compared identically; rheobase and adaptation values here are therefore not numerically interchangeable with the preserved `v0.6.0` single-shot table (`P0_AdEx` rheobase MAE `91.2 pA`, ISI adapt ratio MAE `4.584`, adapt-mean MAE `0.0589`).

---

## 4. Spatially Segregated Dendritic Synaptic-Input Test (`P0_AdEx` vs `K2_v0.6.1`)

Using representative L2 IT passive properties (`g_in = 8.96 nS`, `c_eff = 177.6 pF`, `E_L = -72.3 mV`) under identical total synaptic conductance:

| Test Protocol | `P0_AdEx` Somatic Peak Diff | `K2_v0.6.1` Somatic Peak Diff | Interpretation |
|---|---:|---:|---|
| **Test A:** Clustered (`dend_0`) vs Distributed (`dend_0 + dend_1`) AMPA (6 nS) + NMDA (18 nS) | `+0.000 mV` | **`-3.173 mV`** | `P0` is structurally blind; `K2` resolves local dendritic saturation & Jahr-Stevens `B(V)` nonlinearity. |
| **Test B:** On-branch (`dend_0`) vs Off-branch (`dend_1`) `GABA_A` shunting (30 nS) against `dend_0` AMPA+NMDA | `+0.000 mV` | **`+10.051 mV`** | `P0` is structurally blind; `K2` exhibits `10.05 mV` branch-specific shunting selectivity. |

---

## 5. Preserved Open Limitations

- Feature-level correspondence only; raw DANDI:002018 NWB voltage traces remain unmeasured locally (`not_measured_no_local_nwb`).
- Eyal vs. Gooch specific membrane capacitance `C_m` discrepancy remains open.
- A fresh independent human cohort is required for confirmatory testing of calibrated `K2`.

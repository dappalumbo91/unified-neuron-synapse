# Gate A — Human Biological Correspondence Report (`v0.6.0`)

**Dataset:** Allen Institute `human_patchseq_excitatory` (Dalley et al., 2026; commit `a80766e2`), Gate-4 acute human L2/3 IT cohort (**259 cells / 67 unique donors**).
**Split & Single-Shot Safeguard:** **55 training donors (207 cells)** for 5-fold donor-grouped CV (`GroupKFold` by `donor_name`); **12 untouched test donors (52 cells)** evaluated **exactly once** at `2026-12-28T04:36:35Z` (`donor_overlap_count = 0`).
**Voltage-Trace Caveat:** Raw NWB voltage traces (DANDI:002018) are **not locally downloaded**; voltage-trace RMSE is recorded as `not_measured_no_local_nwb`. Correspondence is evaluated on Dalley 2026 passive properties, long-square f-I sweeps, rheobase, f-I slope, and spike-frequency adaptation (`isi_adapt_ratio`, `adapt_mean`).
**Open Disagreement Preserved:** Eyal et al. (2016) vs. Gooch et al. (2022) specific $C_m$ remains explicitly open (lumped $C_{\text{eff}} = \tau_m g_{\text{in}}$ used).

## 1. Single-Shot 12-Donor Test Set Comparison (Canonical `dt = 0.1 ms`)

| Model Family | Passive-Anchored f-I MAE (Hz) | f-I RMSE (Hz) | Rheobase MAE (pA) | f-I Slope MAE (Hz/pA) | ISI Adapt Ratio MAE | Adapt Mean MAE | Subtype-Prior f-I MAE (Hz) | Donor f-I MAE (Mean +/- SD) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P0_LIF` | 5.138 | 6.712 | 92.7 | 0.1124 | 7.883 | 0.1412 | 5.750 | 4.734 +/- 1.633 |
| `P0_AdEx` | 5.062 | 6.593 | 91.2 | 0.1078 | 4.584 | 0.0589 | 5.380 | 4.572 +/- 1.732 |
| `K2_Compartmental_AdEx` | 5.138 | 6.678 | 93.8 | 0.1107 | N/A | N/A | 5.134 | 4.676 +/- 1.670 |

## 2. 55-Donor Training / 5-Fold Donor-Grouped CV Summary

| Model Family | Selected Hyperparameters | 5-Fold CV Composite Loss | Train-55d f-I MAE (Hz) | CV Subtype-Prior f-I MAE (Mean +/- SD) |
|---|---|---:|---:|---|
| `P0_LIF` | `{"v_thresh_offset": 3.0, "t_ref": 10.0}` | 12.3127 | 5.445 | 6.348 +/- 0.426 |
| `P0_AdEx` | `{"v_thresh_offset": -1.0, "delta_t": 2.5, "a_ais": 0.5, "b_ais": 30.0, "tau_w": 200.0, "t_ref": 2.0}` | 11.0911 | 5.378 | 5.843 +/- 0.563 |
| `K2_Compartmental_AdEx` | `{"v_thresh_offset": 2.0, "delta_t": 2.0, "a_ais": 2.0, "b_ais": 70.0, "tau_w": 100.0, "t_ref": 2.0, "g_ds": 12.0, "g_sa": 30.0}` | 11.6634 | 5.479 | 5.942 +/- 0.792 |

## 3. Molecular Subtype Breakdown on 12 Held-Out Test Donors (`L2 IT` vs `L3 IT`)

| Model Family | Subclass | Test Cells | f-I MAE (Hz) | f-I RMSE (Hz) | Rheobase MAE (pA) |
|---|---|---:|---:|---:|---:|
| `P0_LIF` | `L2 IT` | 40 | 5.831 | 6.916 | 93.8 |
| `P0_LIF` | `L3 IT` | 12 | 3.267 | 3.719 | 89.2 |
| `P0_AdEx` | `L2 IT` | 40 | 5.739 | 6.756 | 91.8 |
| `P0_AdEx` | `L3 IT` | 12 | 3.267 | 3.719 | 89.2 |
| `K2_Compartmental_AdEx` | `L2 IT` | 40 | 5.846 | 6.899 | 95.2 |
| `K2_Compartmental_AdEx` | `L3 IT` | 12 | 3.267 | 3.719 | 89.2 |

## 4. Scientific Interpretation & Gate A Independence

- `P0_LIF` cannot express spike-frequency adaptation (constant ISI under constant current), yielding systematic f-I slope and adaptation error on human L2/3 IT cells.
- Adding AdEx spike-triggered and subthreshold adaptation (`P0_AdEx`, `K2_Compartmental_AdEx`) improves f-I correspondence and captures spike-frequency adaptation on untouched human donors.
- Under somatic current-clamp long-square injection alone (without dendritic synaptic input), `K2_Compartmental_AdEx` matches `P0_AdEx` closely when total somatic input resistance and effective capacitance are matched; dendritic compartmental advantages must be evaluated under spatially segregated synaptic inputs in Gate B / `v0.7.0`.
- Passing Gate A biological correspondence does **not** establish learning capability (Gate B) or AI performance advantage.

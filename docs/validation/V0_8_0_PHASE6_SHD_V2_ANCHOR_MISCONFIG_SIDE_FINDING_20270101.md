# Side finding: misconfigured Anchor in the first SHD v2 refinement run (2027-01-01)

Status: side finding only. These results are not part of the preregistered head-to-head or refinement contrasts. Seeds 62004-62008 are consumed and are not rerun. See Amendment 1 in docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_PREREG_20270101.md.

## 1. Observation

The run started at 9:13 AM ET and was stopped at 10:48 AM ET, after each of seeds 62004-62006 had finished only its Anchor arm. Same protocol as the benchmark: 600 train / 600 test, 12 epochs, batch 32, CPU float64.

| Seed | Arm | Test accuracy | Unseen-speaker accuracy | Cross-language error fraction | Mean output spikes | Silent-trial rate | Mean abs input weight change | Max abs input weight change | Spikes-zeroed accuracy | OOB events | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 62001 | Benchmark best arm | 0.6700 | 0.6774 | 0.6515 | 68.18 | 0.000 | 0.9487 | 3.736 | 0.0500 | 0 | 2888.21 |
| 62002 | Benchmark best arm | 0.6433 | 0.6721 | 0.6495 | 69.21 | 0.000 | 0.8620 | 3.658 | 0.0500 | 0 | 2297.80 |
| 62003 | Benchmark best arm | 0.6483 | 0.6660 | 0.6114 | 68.36 | 0.000 | 0.8774 | 3.647 | 0.0500 | 0 | 2295.42 |
| 62004 | Run Anchor | 0.5883 | 0.6270 | 0.5709 | 38.89 | 0.000 | 0.8162 | 3.552 | 0.0500 | 0 | 4004.75 |
| 62005 | Run Anchor | 0.5833 | 0.5893 | 0.6600 | 40.13 | 0.000 | 0.9155 | 3.639 | 0.0500 | 0 | 4013.39 |
| 62006 | Run Anchor | 0.6033 | 0.6207 | 0.5420 | 31.60 | 0.000 | 0.8506 | 3.624 | 0.0500 | 0 | 4014.58 |

Means:
- Test accuracy: benchmark best arm 65.39%; run Anchor 59.17%; difference -6.22 pp.
- Mean output spikes: benchmark best arm 68.58; run Anchor 36.87; difference -46.2%.
- Wall time per arm: benchmark best arm 2493.8 s; run Anchor 4010.9 s; difference +60.8%.
- Spikes-zeroed accuracy stayed at chance (0.0500) and there were 0 out-of-bounds events in every run.

The seeds differ between the two groups, so these are unpaired comparisons across seed sets.

## 2. Configs

Benchmark best arm, Step4_AdEx_RecPV_NMDA_DivNorm_Eprop (62001-62003), compared with the run Anchor, Anchor_Step4_NMDA_DivNorm_Eprop (62004-62006):

| Field | Benchmark best arm | Run Anchor |
|---|---|---|
| adex_substeps | 4 | 8 (dataclass default) |
| use_v061_gate_a_ais | true | false (dataclass default) |
| g_bar_nmda_total_nS | 8.0 (default) | 10.0 |
| tau_nmda_decay_ms | 60.0 (default) | 65.0 |
| lr_readout | 0.01 (default) | 0.02 |
| g_bar_pve_total_nS | 14.0 | 14.0 |
| stp_enabled | true | true |
| recurrence_pv_enabled, nmda_enabled, input_divisive_norm | true | true |
| credit_mode, eta_syn | eprop_symmetric, 0.03 | eprop_symmetric, 0.03 |

All other saved fields were equal. The later opt-in fields (soft_weight_bounds, homeostatic_scaling_enabled) were absent from the benchmark records and false in the run Anchor.

Tiny check (seed 62004, 40 train / 40 test, 1 epoch, 1 thread): the old code at 717b5d4 with the benchmark best-arm config and the new code with the same config gave identical metrics (mean output spikes 15.475, silent-trial rate 0.025). The misconfigured Anchor gave 11.15 spikes and a silent-trial rate of 0.075, and took longer.

## 3. Interpretation

- The drop is a configuration difference, not a failure of the refinements and not a change in the model code. The run Anchor used the default AIS parameters and 8 AdEx substeps, and different NMDA conductance, NMDA decay and readout learning rate.
- The lower spike count and the longer runtime are consistent with that different neuron/AIS setup: 8 substeps instead of 4 roughly matches the longer wall time, and the canonical AIS settings differ from the v0.6.1 K2 calibrated AIS used by the benchmark.
- The five differing fields were changed together, so this side finding does not say which one caused the accuracy and spike changes. It shows that the benchmark result depends on the AIS calibration and the other settings listed above, which is worth keeping.
- It does not estimate the effect of Refinement A or B, because no refinement arm finished.

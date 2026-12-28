# Scientific Results Ledger

Standardized 20-field experimental record for **Unified Neuron-Synapse Architecture**.
Every benchmark, correspondence test, and learning experiment (positive, negative, or null)
is appended to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` and summarized below.

**Total Logged Records:** 27

| Experiment ID | Version | Mechanisms | Baseline | Primary Metric(s) | Time (s) | Energy | Decision |
|---|---|---|---|---|---:|---|---|
| `gate_a_human_l23_it_p0_lif` | `v0.6.0` | point_neuron, passive_lif | self_baseline_point_lif | test12d_fi_mae_hz=5.1384, test12d_fi_rmse_hz=6.7119, test12d_rheobase_mae_pA=92.6920, test12d_isi_adapt_ratio_mae=7.8830 | 10.98 | not_measured_cpu | **Refine** |
| `gate_a_human_l23_it_p0_adex` | `v0.6.0` | point_neuron, adex_adaptation | P0_LIF | test12d_fi_mae_hz=5.0625, test12d_fi_rmse_hz=6.5934, test12d_rheobase_mae_pA=91.1540, test12d_isi_adapt_ratio_mae=4.5843 | 299.35 | not_measured_cpu | **Retain** |
| `gate_a_human_l23_it_k2_compartmental_adex` | `v0.6.0` | k2_dendrites, soma_ais_coupling, adex_adaptation | P0_AdEx | test12d_fi_mae_hz=5.1384, test12d_fi_rmse_hz=6.6785, test12d_rheobase_mae_pA=93.8460, test12d_isi_adapt_ratio_mae=None | 455.50 | not_measured_cpu | **Retain** |
| `gate_b_b1_uan_fixed` | `v0.6.0` | k2_neuron, static_synapse | chance_0.50 | test_acc_mean=0.4667, test_acc_sd=0.0577 | 39.02 | not_measured_cpu | **Reject** |
| `gate_b_b1_uan_stp_only` | `v0.6.0` | k2_neuron, op3_tm_stp | UAN_Fixed | test_acc_mean=0.5667, test_acc_sd=0.1041 | 37.18 | not_measured_cpu | **Refine** |
| `gate_b_b1_uan_threefactor_stdp` | `v0.6.0` | k2_neuron, op3_tm_stp, three_factor_stdp, eligibility_trace | UAN_Fixed | test_acc_mean=0.7667, test_acc_sd=0.1893 | 38.77 | not_measured_cpu | **Retain** |
| `gate_b_b1_conventional_baseline` | `v0.6.0` | pytorch_backprop_baseline | UAN_Fixed | test_acc_mean=0.9833, test_acc_sd=0.0289 | 0.71 | gpu_avg_power_W=55.82, estimated_gpu_energy_J=32.294 | **Retain** |
| `gate_b_b2_uan_fixed` | `v0.6.0` | k2_neuron, static_synapse | chance_0.50 | test_acc_mean=0.5000, test_acc_sd=0.0500 | 66.78 | not_measured_cpu | **Reject** |
| `gate_b_b2_uan_stp_only` | `v0.6.0` | k2_neuron, op3_tm_stp | UAN_Fixed | test_acc_mean=0.5667, test_acc_sd=0.1041 | 54.32 | not_measured_cpu | **Refine** |
| `gate_b_b2_uan_threefactor_stdp` | `v0.6.0` | k2_neuron, op3_tm_stp, three_factor_stdp, eligibility_trace | UAN_Fixed | test_acc_mean=0.8333, test_acc_sd=0.1607 | 63.19 | not_measured_cpu | **Retain** |
| `gate_b_b2_conventional_baseline` | `v0.6.0` | pytorch_backprop_baseline | UAN_Fixed | test_acc_mean=0.5000, test_acc_sd=0.0000 | 0.46 | gpu_avg_power_W=55.78, estimated_gpu_energy_J=12.07 | **Retain** |
| `gate_b_b3_uan_fixed` | `v0.6.0` | k2_neuron, static_synapse | chance_0.50 | test_acc_mean=0.4500, test_acc_sd=0.2500 | 52.55 | not_measured_cpu | **Reject** |
| `gate_b_b3_uan_stp_only` | `v0.6.0` | k2_neuron, op3_tm_stp | UAN_Fixed | test_acc_mean=0.6167, test_acc_sd=0.0764 | 43.69 | not_measured_cpu | **Refine** |
| `gate_b_b3_uan_threefactor_stdp` | `v0.6.0` | k2_neuron, op3_tm_stp, three_factor_stdp, eligibility_trace | UAN_Fixed | test_acc_mean=0.5000, test_acc_sd=0.0000 | 47.45 | not_measured_cpu | **Refine** |
| `gate_b_b3_conventional_baseline` | `v0.6.0` | pytorch_backprop_baseline | UAN_Fixed | test_acc_mean=1.0000, test_acc_sd=0.0000 | 0.43 | gpu_avg_power_W=55.88, estimated_gpu_energy_J=7.918 | **Retain** |
| `gate_b_b4_uan_fixed` | `v0.6.0` | k2_neuron, static_synapse | chance_0.50 | test_acc_mean=0.4917, test_acc_sd=0.0382, acc_t1_before=0.4667, acc_t2=0.5167 | 107.73 | not_measured_cpu | **Reject** |
| `gate_b_b4_uan_stp_only` | `v0.6.0` | k2_neuron, op3_tm_stp | UAN_Fixed | test_acc_mean=0.5333, test_acc_sd=0.0382, acc_t1_before=0.5667, acc_t2=0.5000 | 100.44 | not_measured_cpu | **Refine** |
| `gate_b_b4_uan_threefactor_stdp` | `v0.6.0` | k2_neuron, op3_tm_stp, three_factor_stdp, eligibility_trace | UAN_Fixed | test_acc_mean=0.7000, test_acc_sd=0.1561, acc_t1_before=0.7667, acc_t2=0.6333 | 70.76 | not_measured_cpu | **Refine** |
| `gate_b_b4_conventional_baseline` | `v0.6.0` | pytorch_backprop_baseline | UAN_Fixed | test_acc_mean=0.6250, test_acc_sd=0.1323, acc_t1_before=0.5167, acc_t2=0.6500 | 0.36 | gpu_avg_power_W=7.48, estimated_gpu_energy_J=1.027 | **Retain** |
| `v061_gateA_k2_train_only_cv` | `v0.6.1` | K2_Compartmental_AdEx, ais_only_spike_initiation, dendritic_shunting_test | P0_AdEx_v0.6.0 (55-donor CV loss=12.292, fi_mae=5.374 Hz) | cv_loss_v061=12.3808, cv_fi_mae_hz=5.3157, cv_adapt_mean_mae=0.1261, dendritic_shunting_selectivity_mV=10.0510 | 215.01 | not_measured_cpu | **Refine** |
| `v061_gateB_B3_stdp_delayed_arrival` | `v0.6.1` | K2_Compartmental_AdEx, TsodyksMarkram_STP, ThreeFactorSTDP_delayed_arrival | v0.6.0 B3 STDP (0.500+/-0.000); ParamMatched_Linear_8p (1.000); Conv_GRU_194p (0.700) | orig_10seed_mean=0.6300, orig_10seed_sd=0.2111, fresh_10seed_mean=0.6167, orig_3seed_mean=0.5000 | 232.93 | not_measured_cpu | **Refine** |
| `v061_gateB_B3_param_matched_linear_8p` | `v0.6.1` | Linear_8p_early_late_window_SGD | UAN_ThreeFactor_STDP (8 params) | orig_10seed_mean=1.0000, fresh_10seed_mean=1.0000 | 0.31 | not_measured_cpu | **Retain** |
| `v061_gateB_B3_conventional_gru_194p` | `v0.6.1` | PyTorch_GRU_hidden6_Adam | UAN_ThreeFactor_STDP (8 params) | orig_10seed_mean=0.7000, fresh_10seed_mean=0.7000 | 1.86 | not_measured_cpu | **Retain** |
| `v061_gateB_B4_interference_stdp` | `v0.6.1` | K2_Compartmental_AdEx, TsodyksMarkram_STP, ThreeFactorSTDP_delayed_arrival | ParamMatched_Linear_8p (T2=0.940, Fgt=+0.775); Conv_GRU_230p | acc_t1_before=0.7650, acc_t2=0.2950, acc_t1_after=0.7200, forgetting=0.0450 | 326.37 | not_measured_cpu | **Refine** |
| `v061_gateB_B4_interference_param_matched_8p` | `v0.6.1` | Linear_8p_SGD_zero_replay | UAN_ThreeFactor_STDP (8 params) | acc_t1_before=0.9100, acc_t2=0.9400, acc_t1_after=0.1350, forgetting=0.7750 | 0.19 | not_measured_cpu | **Retain** |
| `v061_gateB_B4_interference_conventional_gru_230p` | `v0.6.1` | PyTorch_GRU_hidden6_Adam_zero_replay | UAN_ThreeFactor_STDP (8 params) | acc_t1_before=0.5750, acc_t2=0.5000, acc_t1_after=0.5000, forgetting=0.0750 | 2.59 | not_measured_cpu | **Refine** |
| `v061_profile_uan_cpu_vs_cuda` | `v0.6.1` | MicrocircuitNetworkV1_cProfile, UnifiedNeuronV1_batched_CPU_CUDA | Scalar MicrocircuitNetworkV1 CPU (2381.4 neuron-steps/s) | cpu_f64_B256_speedup=67.1200, cpu_f32_B256_speedup=74.6800, cuda_f64_B256_speedup=7.1500 | 2.02 | not_measured_cpu_vs_gpu_boundary_preserved | **Retain** |

## Per-Experiment Notes & Failure Conditions

### `gate_a_human_l23_it_p0_lif` (`v0.6.0` — **Refine**)
- **Dataset:** AllenInstitute/human_patchseq_excitatory@a80766e2 (Dalley 2026 Gate-4 acute L2/3 IT, N=259/67d)
- **Split:** 55 train donors (207 cells, 5-fold GroupKFold CV) / 12 untouched test donors (52 cells, single-shot) | **Seed(s):** `26`
- **Result:** Single-shot 12-donor test (52 cells): f-I MAE=5.138 Hz (RMSE 6.712 Hz), rheobase MAE=92.7 pA, ISI adapt ratio MAE=7.883, subtype-prior f-I MAE=5.750 Hz.
- **Failure conditions:** zero_spike_frequency_adaptation, no_local_nwb_voltage_traces

### `gate_a_human_l23_it_p0_adex` (`v0.6.0` — **Retain**)
- **Dataset:** AllenInstitute/human_patchseq_excitatory@a80766e2 (Dalley 2026 Gate-4 acute L2/3 IT, N=259/67d)
- **Split:** 55 train donors (207 cells, 5-fold GroupKFold CV) / 12 untouched test donors (52 cells, single-shot) | **Seed(s):** `26`
- **Result:** Single-shot 12-donor test (52 cells): f-I MAE=5.062 Hz (RMSE 6.593 Hz), rheobase MAE=91.2 pA, ISI adapt ratio MAE=4.5843, subtype-prior f-I MAE=5.380 Hz.
- **Failure conditions:** no_local_nwb_voltage_traces, lumped_single_compartment_no_dendritic_filtering

### `gate_a_human_l23_it_k2_compartmental_adex` (`v0.6.0` — **Retain**)
- **Dataset:** AllenInstitute/human_patchseq_excitatory@a80766e2 (Dalley 2026 Gate-4 acute L2/3 IT, N=259/67d)
- **Split:** 55 train donors (207 cells, 5-fold GroupKFold CV) / 12 untouched test donors (52 cells, single-shot) | **Seed(s):** `26`
- **Result:** Single-shot 12-donor test (52 cells): f-I MAE=5.138 Hz (RMSE 6.678 Hz), rheobase MAE=93.8 pA, ISI adapt ratio MAE=None, subtype-prior f-I MAE=5.134 Hz.
- **Failure conditions:** no_local_nwb_voltage_traces, somatic_current_clamp_does_not_excite_dendritic_nonlinearity

### `gate_b_b1_uan_fixed` (`v0.6.0` — **Reject**)
- **Dataset:** synthetic_spiking_b1_v0.6.0 (4-ch noisy burst cue [0,25]ms -> 2 outputs; delta at t=40ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B1 (Paired Association) UAN_Fixed: held-out test acc=0.467 +/- 0.058 in 39.02s.
- **Failure conditions:** no_plasticity_cannot_learn_task_associations

### `gate_b_b1_uan_stp_only` (`v0.6.0` — **Refine**)
- **Dataset:** synthetic_spiking_b1_v0.6.0 (4-ch noisy burst cue [0,25]ms -> 2 outputs; delta at t=40ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B1 (Paired Association) UAN_STP_Only: held-out test acc=0.567 +/- 0.104 in 37.18s.
- **Failure conditions:** short_term_plasticity_only_no_persistent_weight_learning

### `gate_b_b1_uan_threefactor_stdp` (`v0.6.0` — **Retain**)
- **Dataset:** synthetic_spiking_b1_v0.6.0 (4-ch noisy burst cue [0,25]ms -> 2 outputs; delta at t=40ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B1 (Paired Association) UAN_ThreeFactor_STDP: held-out test acc=0.767 +/- 0.189 in 38.77s.
- **Failure conditions:** trailed_conventional_backprop_baseline

### `gate_b_b1_conventional_baseline` (`v0.6.0` — **Retain**)
- **Dataset:** synthetic_spiking_b1_v0.6.0 (4-ch noisy burst cue [0,25]ms -> 2 outputs; delta at t=40ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B1 (Paired Association) Conventional_Baseline: held-out test acc=0.983 +/- 0.029 in 0.71s.
- **Failure conditions:** none_observed

### `gate_b_b2_uan_fixed` (`v0.6.0` — **Reject**)
- **Dataset:** synthetic_spiking_b2_v0.6.0 (4-ch cue [0,25]ms -> 50ms silent gap [25,75]ms -> delta at t=75ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B2 (Delayed Association) UAN_Fixed: held-out test acc=0.500 +/- 0.050 in 66.78s.
- **Failure conditions:** no_plasticity_cannot_learn_task_associations

### `gate_b_b2_uan_stp_only` (`v0.6.0` — **Refine**)
- **Dataset:** synthetic_spiking_b2_v0.6.0 (4-ch cue [0,25]ms -> 50ms silent gap [25,75]ms -> delta at t=75ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B2 (Delayed Association) UAN_STP_Only: held-out test acc=0.567 +/- 0.104 in 54.32s.
- **Failure conditions:** short_term_plasticity_only_no_persistent_weight_learning

### `gate_b_b2_uan_threefactor_stdp` (`v0.6.0` — **Retain**)
- **Dataset:** synthetic_spiking_b2_v0.6.0 (4-ch cue [0,25]ms -> 50ms silent gap [25,75]ms -> delta at t=75ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B2 (Delayed Association) UAN_ThreeFactor_STDP: held-out test acc=0.833 +/- 0.161 in 63.19s.
- **Failure conditions:** none_observed

### `gate_b_b2_conventional_baseline` (`v0.6.0` — **Retain**)
- **Dataset:** synthetic_spiking_b2_v0.6.0 (4-ch cue [0,25]ms -> 50ms silent gap [25,75]ms -> delta at t=75ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B2 (Delayed Association) Conventional_Baseline: held-out test acc=0.500 +/- 0.000 in 0.46s.
- **Failure conditions:** none_observed

### `gate_b_b3_uan_fixed` (`v0.6.0` — **Reject**)
- **Dataset:** synthetic_spiking_b3_v0.6.0 (2-ch order A->B vs B->A with identical spike counts (3/ch); axonal delays 1ms & 19ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B3 (Sequence Discrimination) UAN_Fixed: held-out test acc=0.450 +/- 0.250 in 52.55s.
- **Failure conditions:** no_plasticity_cannot_learn_task_associations

### `gate_b_b3_uan_stp_only` (`v0.6.0` — **Refine**)
- **Dataset:** synthetic_spiking_b3_v0.6.0 (2-ch order A->B vs B->A with identical spike counts (3/ch); axonal delays 1ms & 19ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B3 (Sequence Discrimination) UAN_STP_Only: held-out test acc=0.617 +/- 0.076 in 43.69s.
- **Failure conditions:** short_term_plasticity_only_no_persistent_weight_learning

### `gate_b_b3_uan_threefactor_stdp` (`v0.6.0` — **Refine**)
- **Dataset:** synthetic_spiking_b3_v0.6.0 (2-ch order A->B vs B->A with identical spike counts (3/ch); axonal delays 1ms & 19ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B3 (Sequence Discrimination) UAN_ThreeFactor_STDP: held-out test acc=0.500 +/- 0.000 in 47.45s.
- **Failure conditions:** did_not_reliably_exceed_fixed_control, trailed_conventional_backprop_baseline

### `gate_b_b3_conventional_baseline` (`v0.6.0` — **Retain**)
- **Dataset:** synthetic_spiking_b3_v0.6.0 (2-ch order A->B vs B->A with identical spike counts (3/ch); axonal delays 1ms & 19ms)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B3 (Sequence Discrimination) Conventional_Baseline: held-out test acc=1.000 +/- 0.000 in 0.43s.
- **Failure conditions:** none_observed

### `gate_b_b4_uan_fixed` (`v0.6.0` — **Reject**)
- **Dataset:** synthetic_spiking_b4_v0.6.0 (Task 1 (40 trials) -> Task 2 overlapping shift (40 trials, 0 replay); measures retention & forgetting)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B4 (Sequential Two-Task Learning) UAN_Fixed: held-out test acc=0.492 +/- 0.038, forgetting=+0.000 in 107.73s.
- **Failure conditions:** no_plasticity_cannot_learn_task_associations

### `gate_b_b4_uan_stp_only` (`v0.6.0` — **Refine**)
- **Dataset:** synthetic_spiking_b4_v0.6.0 (Task 1 (40 trials) -> Task 2 overlapping shift (40 trials, 0 replay); measures retention & forgetting)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B4 (Sequential Two-Task Learning) UAN_STP_Only: held-out test acc=0.533 +/- 0.038, forgetting=+0.000 in 100.44s.
- **Failure conditions:** short_term_plasticity_only_no_persistent_weight_learning

### `gate_b_b4_uan_threefactor_stdp` (`v0.6.0` — **Refine**)
- **Dataset:** synthetic_spiking_b4_v0.6.0 (Task 1 (40 trials) -> Task 2 overlapping shift (40 trials, 0 replay); measures retention & forgetting)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B4 (Sequential Two-Task Learning) UAN_ThreeFactor_STDP: held-out test acc=0.700 +/- 0.156, forgetting=+0.000 in 70.76s.
- **Failure conditions:** learned_above_control_but_below_0.75_target

### `gate_b_b4_conventional_baseline` (`v0.6.0` — **Retain**)
- **Dataset:** synthetic_spiking_b4_v0.6.0 (Task 1 (40 trials) -> Task 2 overlapping shift (40 trials, 0 replay); measures retention & forgetting)
- **Split:** 40-50 train trials / 20 held-out noisy test trials per seed (3 seeds) | **Seed(s):** `[101, 202, 303]`
- **Result:** B4 (Sequential Two-Task Learning) Conventional_Baseline: held-out test acc=0.625 +/- 0.132, forgetting=-0.083 in 0.36s.
- **Failure conditions:** none_observed

### `v061_gateA_k2_train_only_cv` (`v0.6.1` — **Refine**)
- **Dataset:** Dalley2026_acute_human_L23_IT_259cells_67donors
- **Split:** 55 train donors (207 cells) 5-fold GroupKFold CV; 12 prior donors labeled previously_observed_diagnostic only | **Seed(s):** `26`
- **Result:** Resolved K2 AIS under-firing strictly on 55 training donors (5/5 folds finite adapt; CV fi_mae=5.316 Hz vs P0_AdEx 5.374 Hz; CV loss=12.381 vs P0 12.292). Spatially segregated dendritic test: K2 shunting selectivity=+10.051 mV, clustered-distributed diff=-3.173 mV vs P0 0.000 mV.
- **Failure conditions:** not_measured_no_local_nwb, eyal_vs_gooch_cm_open, fresh_independent_cohort_needed_for_confirmatory_k2_test

### `v061_gateB_B3_stdp_delayed_arrival` (`v0.6.1` — **Refine**)
- **Dataset:** synthetic_B3_sequence_v0.6.1 (orig + fresh shifted-onset held-out)
- **Split:** 40 train / 20 orig test + 30 fresh held-out test per seed | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Delayed-arrival STDP timing verified by 6 unit tests and unlocked genuine sequence learning on 3/10 seeds (seeds 104=1.00/1.00, 105=0.90/0.70, 110=0.90/0.97); 10-seed orig=0.630+/-0.211, fresh=0.617+/-0.203. 7/10 seeds remained at 0.500 due to silent-output deadlock without homeostasis.
- **Failure conditions:** silent_output_symmetry_deadlock_on_7_of_10_seeds

### `v061_gateB_B3_param_matched_linear_8p` (`v0.6.1` — **Retain**)
- **Dataset:** synthetic_B3_sequence_v0.6.1
- **Split:** 40 train / 20 orig test + 30 fresh held-out test per seed | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Parameter-matched 8-param linear readout on early/late windowed counts achieved 1.000+/-0.000 on both orig and fresh held-out sequences.
- **Failure conditions:** none_observed

### `v061_gateB_B3_conventional_gru_194p` (`v0.6.1` — **Retain**)
- **Dataset:** synthetic_B3_sequence_v0.6.1
- **Split:** 40 train / 20 orig test + 30 fresh held-out test per seed | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** 194-param GRU reference on CPU achieved 0.700+/-0.258 across 10 seeds (orig and fresh).
- **Failure conditions:** high_seed_variance_at_40_trial_online_budget

### `v061_gateB_B4_interference_stdp` (`v0.6.1` — **Refine**)
- **Dataset:** synthetic_B4_reversal_interference_v0.6.1 (shared_synapses_fraction=1.0)
- **Split:** T1 40tr/20te -> T2 40tr/20te (zero replay, exact label reversal) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Under genuine 100%-shared reversal interference, UAN_ThreeFactor_STDP learned T1 (0.765) but FAILED to learn T2 (0.295) due to silent-neuron rigidity after T1 drove opposing weights to w_min=0.05 (Forgetting=+0.045+/-0.142). No retention advantage claimed.
- **Failure conditions:** plasticity_rigidity_failed_to_learn_task2_acc_0.295

### `v061_gateB_B4_interference_param_matched_8p` (`v0.6.1` — **Retain**)
- **Dataset:** synthetic_B4_reversal_interference_v0.6.1 (shared_synapses_fraction=1.0)
- **Split:** T1 40tr/20te -> T2 40tr/20te (zero replay, exact label reversal) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** 8-param linear baseline learned both T1 (0.910) and T2 (0.940) and exhibited classic catastrophic forgetting (T1_after=0.135, Forgetting=+0.775+/-0.167).
- **Failure conditions:** catastrophic_forgetting_under_reversal

### `v061_gateB_B4_interference_conventional_gru_230p` (`v0.6.1` — **Refine**)
- **Dataset:** synthetic_B4_reversal_interference_v0.6.1 (shared_synapses_fraction=1.0)
- **Split:** T1 40tr/20te -> T2 40tr/20te (zero replay, exact label reversal) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** 230-param GRU underfit the 40-trial online budget (T1b=0.575, T2=0.500, T1a=0.500, Fgt=+0.075+/-0.111).
- **Failure conditions:** underfits_40_trial_online_budget

### `v061_profile_uan_cpu_vs_cuda` (`v0.6.1` — **Retain**)
- **Dataset:** synthetic_profiling_workload_v0.6.1
- **Split:** N/A (runtime profiling) | **Seed(s):** `0`
- **Result:** Batched CPU B=256 achieved 67.1x (float64) and 74.7x (float32) speedup over scalar MicrocircuitNetworkV1 CPU; naive Python-loop CUDA B=256 was 9.4x slower than batched CPU due to per-step host syncs. Protocol frozen for v0.7.0.
- **Failure conditions:** naive_cuda_loop_host_sync_bound_9.4x_slower_than_batched_cpu

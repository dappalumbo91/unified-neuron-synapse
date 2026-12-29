# Scientific Results Ledger

Standardized 20-field experimental record for **Unified Neuron-Synapse Architecture**.
Every benchmark, correspondence test, and learning experiment (positive, negative, or null)
is appended to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` and summarized below.

**Total Logged Records:** 50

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
| `v070_cap1_signal_integration` | `v0.7.0` | K2_v061_calibrated_compartmental, AMPA_NMDA_coincidence, branch_specific_GABA_A_shunting | P0_AdEx; ParamMatched_MLP_16p; Conv_MLP_128p | K2_test_acc=1.0000, P0_AdEx_test_acc=0.4925, K2_margin_mV=26.9270, ParamMatched_MLP_16p=0.7650 | 4.95 | not_measured_cpu_boundary | **Retain** |
| `v070_cap2_selective_processing` | `v0.7.0` | OP4a_modulation, OP4b_VIP_SST_Pyr_disinhibition, K2_dendritic_gating | UAN_No_Modulation; ParamMatched_GatedLinear_10p; Conv_GRU_248p | UAN_Mod_acc=0.9267, UAN_NoMod_acc=0.7733, UAN_Mod_snr_dB=10.9120, ParamMatched_GatedLinear_10p=0.9917 | 7.71 | not_measured_cpu_boundary | **Retain** |
| `v070_cap3_temporal_learning` | `v0.7.0` | delayed_arrival_ThreeFactorSTDP, STP, homeostatic_threshold_variant | UAN_Fixed; UAN_STP_Only; ParamMatched_Linear_8p; Conv_GRU_194p | UAN_STDP_id=0.5450, UAN_STDP_ood=0.5450, UAN_Homeo_id=0.5262, ParamMatched_Linear_8p=1.0000 | 737.35 | not_measured_cpu_boundary | **Reject** |
| `v070_cap4_adaptation` | `v0.7.0` | Tsodyks_Markram_STP, AdEx_spike_frequency_adaptation | P0_LIF; UAN_Fixed; ParamMatched_MLP_7p; Conv_GRU_194p | UAN_STP_AdEx_post=0.5000, UAN_Fixed_post=0.9875, P0_LIF_post=0.9675, Conv_GRU_194p_post=0.9325 | 7.82 | not_measured_cpu_boundary | **Reject** |
| `v070_cap5_associative_learning` | `v0.7.0` | ThreeFactorSTDP_eligibility_trace, explicit_trial_end_delta | UAN_Fixed; UAN_STP_Only; ParamMatched_Linear_8p; Conv_GRU_230p | UAN_STDP_25ms=0.7950, UAN_STDP_50ms=0.7717, UAN_STDP_100ms=0.6933, ParamMatched_Linear_50ms=0.9917 | 2017.70 | not_measured_cpu_boundary | **Refine** |
| `v070_cap6_generalization` | `v0.7.0` | ThreeFactorSTDP, K2_compartmental_comparison | ParamMatched_Linear_8p; Conv_MLP_130p(128p); Conv_GRU_230p | UAN_STDP_ood=0.7344, UAN_STDP_gap=0.0322, UAN_Full_ood=0.6711, ParamMatched_Linear_ood=0.9622 | 784.04 | not_measured_cpu_boundary | **Refine** |
| `v070_cap7_stability` | `v0.7.0` | ThreeFactorSTDP_online_zero_replay | UAN_Fixed; UAN_STP_Only; ParamMatched_Linear_8p; Conv_MLP_130p(128p); Conv_GRU_230p | UAN_partial_T2=0.5400, UAN_partial_joint=0.6375, UAN_full_T2=0.2500, UAN_full_joint=0.4925 | 1224.53 | not_measured_cpu_boundary | **Reject** |
| `v070_runtime_batched_cpu_vs_cuda` | `v0.7.0` | K2_batched_CPU_reference, K2_naive_step_CUDA, Conv_GRU_same_device_reference | Same-device Conv_GRU_batched_float32 (CPU-vs-CPU and GPU-vs-GPU) | cpu_K2_f64_nsteps_s=262416.9000, cpu_K2_f32_nsteps_s=212440.2000, cuda_K2_f64_nsteps_s=53533.2000, cuda_K2_f32_nsteps_s=53685.9000 | 0.58 | cpu_energy_j=unmeasured_never_compared_to_gpu, cuda_K2_f64_j=11.2, cuda_K2_f32_j=17.14, cuda_GRU_f32_j=0.01736 | **Retain** |
| `v071_wp1_cap1_param_matched_audit` | `v0.7.1` | K2_v061_Calibrated, NMDA_Mg_block, active_dendrite, shunting_inhibition | P0_AdEx (8p), ParamMatched_MLP_10p (0% delta), ParamMatched_MLP_11p (+10% delta), LargerRef_MLP_16p (+60% relabeled), Conv_MLP_128p | K2_v061_Calibrated=1.0000, P0_AdEx=0.4925, ParamMatched_MLP_10p=0.7788, ParamMatched_MLP_11p=0.7625 | 14.39 | cpu_energy_j=None | **Retain** |
| `v071_wp1_cap2_2x2_factorial_ablation` | `v0.7.1` | K2_dendritic_gating, OP4a_neuromodulation_2x2, OP4b_VIP_SST_PYR_disinhibition_2x2 | OP4a_Off__OP4b_Off (0.773) and all 2x2 factorial cells on fixed K2 | OP4a_Off__OP4b_Off=0.7733, OP4a_On__OP4b_Off=0.7733, OP4a_Off__OP4b_On=0.9267, OP4a_On__OP4b_On=0.9767 | 26.76 | cpu_energy_j=None | **Retain** |
| `v071_wp2_cap3_stdp_deadlock_remediation` | `v0.7.1` | ThreeFactorSTDP_delayed_arrival, e_clip_bounded_step_A1, subthreshold_eligibility_A3, A5_Combined_A1_A3 | A0_v070_Baseline (preserved failure), A1..A4 individual ablations, BagOfEvents_4p, ParamMatched_Linear_8p, Conv_GRU_194p | A0_v070_id=0.5413, A0_v070_ood=0.5488, A0_seeds_gt_075=1, A1_id=0.8475 | 1146.98 | cpu_energy_j=None | **Retain** |
| `v071_wp3_cap4_adaptation_remediation` | `v0.7.1` | DynamicSynapseV1_STP_depression, AdEx_somatic_adaptation, UAN_STP_AdEx | UAN_Fixed (6p), P0_LIF (4p), UAN_STP_Only (8p), UAN_AdEx_Only (8p), ParamMatched_MLP_7p, Conv_GRU_194p | UAN_STP_AdEx_pre=0.9890, UAN_STP_AdEx_imm=0.8600, UAN_STP_AdEx_ss=1.0000, UAN_STP_AdEx_cum_err=0.0280 | 20.79 | cpu_energy_j=None | **Retain** |
| `v071_wp4_cuda_profile_schur_cudagraph_energy` | `v0.7.1` | UnifiedNeuronV1_step_fast_star_schur, torch_cuda_CUDAGraph_replay | UAN_K2_ref_step (CUDA & 4-thread CPU), Conv_GRU_B256_float32 (same-GPU energy ref) | spike_mismatches_all_modes=0, total_spikes_ref=400, max_abs_diff_v_mV_cuda_f64=0.0000, max_abs_diff_v_mV_cuda_f32=0.1291 | 93.80 | cpu_energy_j=None, idle_baseline_w=51.8583, UAN_K2_ref_B256_f64_net_j_per_1m=123.175, UAN_K2_CUDAGraph_B256_f64_net_j_per_1m=18.692, UAN_K2_CUDAGraph_B256_f32_net_j_per_1m=46.196, UAN_K2_CUDAGraph_B1024_f32_net_j_per_1m=22.671, Conv_GRU_B256_f32_net_j_per_1m=0.2328, gpu_net_energy_reduction_B256_f64_x=6.59, gpu_net_energy_ratio_uan_f32_vs_gru=198.4 | **Retain** |
| `v072_wp1_float32_numerical_behavioral_audit` | `v0.7.2` | K2_compartmental_adex, DynamicSynapseV1_STP, ThreeFactorSTDP_A5_bounded_step_subthreshold, step_fast_CUDAGraph | CPU float64 reference (vs CUDA float64, CPU float32, CUDA float32) | ref_id_acc_mean=0.8900, ref_ood_acc_mean=0.8975, cuda_f64_all_gates_passed=True, cpu_f32_all_gates_passed=False | 4051.92 | cpu_energy_j=None | **Refine** |
| `v072_wp2_cap3_a5_stdp_regression` | `v0.7.2` | ThreeFactorSTDP_A5_bounded_step_subthreshold, DynamicSynapseV1_delayed_arrival | v0.7.1 A5_Combined_A1_A3 (0.919 ID / 0.908 OOD, 10/10 seeds > 0.75) | f64_fresh_id_mean=0.9163, f64_fresh_ood_mean=0.8925, f64_seeds_passed_075=8, f32_fresh_id_mean=0.9163 | 483.81 | cpu_energy_j=None | **Retain** |
| `v072_wp2_cap4_stp_adex_adaptation_regression` | `v0.7.2` | DynamicSynapseV1_STP_depression, AdEx_somatic_adaptation, UAN_STP_AdEx | UAN_Fixed (steady-state post-shift 0.5) | UAN_STP_AdEx_pre=0.9875, UAN_STP_AdEx_imm=0.9000, UAN_STP_AdEx_ss=0.9983, UAN_STP_AdEx_cum_err=0.0215 | 483.81 | cpu_energy_j=None | **Retain** |
| `v072_wp3_cap5_associative_learning_a5_retest` | `v0.7.2` | ThreeFactorSTDP_A5_bounded_step_subthreshold, eligibility_traces_delayed_association | UAN_Fixed, UAN_STP_Only, ParamMatched_Linear_8p, Conv_GRU_230p | A5_acc_25ms=0.9617, A5_acc_50ms=0.9517, A5_acc_100ms=0.9467, A5_delay_sensitivity_25_minus_100=0.0150 | 2474.36 | cpu_energy_j=None | **Retain** |
| `v072_wp3_cap6_generalization_a5_retest` | `v0.7.2` | ThreeFactorSTDP_A5_bounded_step_subthreshold, K2_v061_compartmental_profile | ParamMatched_Linear_8p, Conv_MLP_130p, Conv_GRU_230p | Full_A5_id=0.9183, Full_A5_mean_ood=0.8539, Full_A5_gap=0.0644, Full_A5_ood_jitter_4ms=0.8983 | 979.01 | cpu_energy_j=None | **Refine** |
| `v072_wp3_cap7_stability_a5_retest` | `v0.7.2` | ThreeFactorSTDP_A5_bounded_step_subthreshold, UAN_ThreeFactor_STDP_A5_Homeostatic | UAN_Fixed, ParamMatched_Linear_8p, Conv_MLP_130p, Conv_GRU_230p | partial_A5_t1_before=0.8350, partial_A5_t2=0.6200, partial_A5_t1_after=0.5850, partial_A5_forgetting=0.2500 | 2348.39 | cpu_energy_j=None | **Refine** |
| `v080_phase1_precision_policy_mixed_precision_audit` | `v0.8.0-phase1` | PrecisionPolicy, K2_compartmental_adex, DynamicSynapseV1_STP, ThreeFactorSTDP_A5_bounded_step_subthreshold, mixed_f32_f64_receptor_buffers | cpu_float64 reference; historical v0.7.2 WP1 pure-float32 bound-hit discrepancy rate 0.0559375 | ref_id_acc_mean=0.8900, ref_ood_acc_mean=0.8975, mixed_precision_verified=True, cuda_float64={'id_acc_mean': 0.89, 'ood_acc_mean': 0.8975, 'max_seed_abs_diff': 0.0, 'probe_1b_gates_passed': 15, 'probe_1b_gates_total': 15, 'all_gates_passed': True, 'bound_hit_diff_count': 0, 'bound_hit_diff_rate': 0.0, 'w_final_mae': 2.067096493973963e-15} | 7640.87 | cpu_energy_j=None | **Retain** |
| `v080_phase2_integrated_core_cap3_cap4_cap5_regressions` | `v0.8.0-phase2` | IntegratedLearningNetwork, K2_compartmental_adex, ThreeFactorSTDP_A5_bounded_step_subthreshold, DynamicSynapseV1_STP_AdEx, OP4a_neuromodulation_switchable, OP4b_VIP_SST_Pyr_switchable, ModularReadoutHead, PrecisionPolicy_cpu_float64 | v0.7.2 published float64 baselines (Cap 3 ID 0.9163 / OOD 0.8925; Cap 4 pre 0.9875 / ss 0.9983 / 24.0 ms; Cap 5 25/50/100ms 0.9617/0.9517/0.9467) and mechanism-off ablations | cap3_fresh_id_mean=0.9163, cap3_fresh_ood_mean=0.8925, cap3_seeds_passed_075=8, cap3_op4ab_fresh_id_mean=0.9163 | 1538.49 | cpu_energy_j=None | **Retain** |
| `v080_phase3_continual_learning_consolidation_ablations` | `v0.8.0-phase3` | IntegratedLearningNetwork, K2_compartmental_adex, DynamicSynapseV1_STP, ThreeFactorSTDP_A5, OP4a_OP4b_coordination, FastSlowWeightsHook_M1, ImportanceProtectionHook_M2, ContextGatedSubpopulationHook_M3, BudgetedReplayHook_M4, CompositeConsolidationHook | v0.7.2 Cap 7 UAN_ThreeFactor_STDP_A5 & ParamMatched_Linear_8p (partial_conflict joint=0.8900, full_reversal joint=0.5000) | partial_conflict_baseline_t2=0.6200, partial_conflict_baseline_joint=0.6025, partial_conflict_m1_t2=0.7325, partial_conflict_m1_joint=0.6462 | 1738.84 | cpu_energy_j=None | **Refine** |
| `v080_phase3b_partial_conflict_routing_readout_fix` | `v0.8.0-phase3b` | IntegratedLearningNetwork, M3_ContextGated_2col, DendriteRoutingMode_modulo_R0, DendriteRoutingMode_one_per_dendrite_K4_R2, DendriteRoutingMode_all_dendrites_R5, branch_aware_spike_count_readout_R1_R4, conserve_dendritic_area_R3_R4, ThreeFactorSTDP_A5, DynamicSynapseV1_STP_AdEx | Phase 3 M3_ContextGated / R0_Baseline_Modulo (historical partial_conflict T2=0.6800, joint=0.7575; full_reversal joint=0.8375) & ParamMatched_Linear_8p (historical partial_conflict joint=0.8900, full_reversal joint=0.5000; confirmation same-seed joints 0.8500 / 0.5038) | dev_partial_conflict_r2_t2=0.8900, dev_partial_conflict_r2_joint=0.8825, confirm_partial_conflict_linear_joint=0.8500, confirm_partial_conflict_r0_t2=0.6925 | 5981.93 | cpu_energy_j=None | **Refine** |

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

### `v070_cap1_signal_integration` (`v0.7.0` — **Retain**)
- **Dataset:** synthetic_cap1_spatial_integration_v0.7.0
- **Split:** 80 train / 40 val / 80 test (10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** PASS (Retain): K2_v061_Calibrated achieved 1.000 +/- 0.000 test accuracy (branch selectivity margin 26.927 +/- 0.406 mV) vs P0_AdEx 0.492 +/- 0.051 (delta +0.5075 >= +0.15), ParamMatched_MLP_16p 0.765 +/- 0.223, Conv_MLP_128p 1.000 +/- 0.000. Reported separately from human somatic current-clamp CV.
- **Failure conditions:** none_on_synthetic_spatial_task; somatic_current_clamp_reference_remains_P0_AdEx

### `v070_cap2_selective_processing` (`v0.7.0` — **Retain**)
- **Dataset:** synthetic_cap2_context_gated_2stream_v0.7.0
- **Split:** 60 train / 30 val / 60 test (10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** PASS (Retain): UAN_VIP_SST_Pyr_Modulated achieved 0.927 +/- 0.035 (SNR gain 10.912 +/- 0.323 dB) vs UAN_No_Modulation 0.773 +/- 0.045 (delta +0.1533 >= +0.10), ParamMatched_GatedLinear_10p 0.992 +/- 0.012, Conv_GRU_248p 0.632 +/- 0.121.
- **Failure conditions:** none_against_preregistered_gate; below_ParamMatched_GatedLinear_10p_0.9917

### `v070_cap3_temporal_learning` (`v0.7.0` — **Reject**)
- **Dataset:** synthetic_cap3_sequence_order_v0.7.0
- **Split:** 80 train / 40 val / 80 ID test / 80 shifted-OOD test (10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** FAIL (Reject): UAN_ThreeFactor_STDP scored 0.545 +/- 0.142 ID / 0.545 +/- 0.142 OOD (1/10 seeds > 0.75); UAN_ThreeFactor_STDP_Homeostatic scored 0.526 +/- 0.048 ID / 0.543 +/- 0.067 OOD (0/10 > 0.75). ParamMatched_Linear_8p scored 1.000 +/- 0.000 ID / 0.999 +/- 0.004 OOD; Conv_GRU_194p scored 0.500 +/- 0.000.
- **Failure conditions:** silent_output_deadlock_9_of_10_seeds_STDP, homeostatic_variant_0_of_10_seeds_gt_0.75, failed_preregistered_threshold_0.85_and_8_of_10_gt_0.75

### `v070_cap4_adaptation` (`v0.7.0` — **Reject**)
- **Dataset:** synthetic_cap4_3x_rate_shift_v0.7.0
- **Split:** 60 train / 40 pre-shift test / 40 post-shift test (10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** FAIL (Reject): UAN_STP_AdEx collapsed to 0.500 +/- 0.000 post-shift (pre-shift 0.500 +/- 0.000) vs unadapted UAN_Fixed 0.988 +/- 0.018 and P0_LIF 0.967 +/- 0.021 (delta -0.4875). ParamMatched_MLP_7p scored 0.700 +/- 0.258, Conv_GRU_194p 0.932 +/- 0.078.
- **Failure conditions:** over_depression_and_adaptation_collapse_to_chance_0.500, negative_delta_minus_0.4875_vs_UAN_Fixed

### `v070_cap5_associative_learning` (`v0.7.0` — **Refine**)
- **Dataset:** synthetic_cap5_delayed_credit_assignment_25_50_100ms_v0.7.0
- **Split:** 60 train / 30 val / 60 test per gap (25, 50, 100 ms; 10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** FAIL (Refine): UAN_ThreeFactor_STDP demonstrated genuine delayed credit assignment above fixed/STP-only ablations (0.795 +/- 0.207 @ 25ms, 0.772 +/- 0.159 @ 50ms, 0.693 +/- 0.117 @ 100ms), but missed preregistered >=0.85@50ms and >=0.75@100ms gates. ParamMatched_Linear_8p scored 0.992 +/- 0.009 @ 50ms and 0.992 +/- 0.009 @ 100ms; Conv_GRU_230p stayed at 0.500 +/- 0.000.
- **Failure conditions:** below_0.85_at_50ms_and_0.75_at_100ms_high_seed_variance

### `v070_cap6_generalization` (`v0.7.0` — **Refine**)
- **Dataset:** synthetic_cap6_ood_jitter_dropout_ratescale_v0.7.0
- **Split:** 80 clean train / 40 clean val / 60 ID test / 3x60 OOD test (10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** FAIL (Refine): UAN_ThreeFactor_STDP scored 0.734 +/- 0.168 mean OOD (ID 0.767 +/- 0.194, gap 0.032 +/- 0.054) and UAN_Full_Compartmental scored 0.671 +/- 0.140 OOD (gap 0.029 +/- 0.053), below >=0.80 OOD and ParamMatched_Linear_8p (0.962 +/- 0.013, gap 0.028 +/- 0.020).
- **Failure conditions:** ood_accuracy_0.7344_below_0.80_gate, degradation_gap_0.0322_exceeds_param_matched_0.0278

### `v070_cap7_stability` (`v0.7.0` — **Reject**)
- **Dataset:** synthetic_cap7_shared_synapse_partial_and_full_reversal_v0.7.0
- **Split:** T1 60tr/40te -> T2 60tr/40te (zero replay; partial_conflict & full_reversal; 10 seeds [101..110]) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** FAIL (Reject): UAN_ThreeFactor_STDP failed the Acc_T2>=0.70 acquisition gate in both partial_conflict (T2=0.540 +/- 0.174, Joint=0.637 +/- 0.119 vs ParamMatched 0.890 +/- 0.066) and full_reversal (T2=0.250 +/- 0.175, Joint=0.493 +/- 0.019 vs ParamMatched 0.500 +/- 0.017). Zero measured forgetting (0.000 +/- 0.000) reflects plasticity-rigidity deadlock, not continual learning.
- **Failure conditions:** failed_Acc_T2_ge_0.70_acquisition_gate_in_both_regimes, plasticity_rigidity_deadlock_zero_forgetting_is_not_retention, joint_score_below_ParamMatched_Linear_8p_in_both_regimes

### `v070_runtime_batched_cpu_vs_cuda` (`v0.7.0` — **Retain**)
- **Dataset:** synthetic_runtime_workload_B256_S100_v0.7.0
- **Split:** N/A (25,600 neuron-steps: B=256, steps=100) | **Seed(s):** `0`
- **Result:** Batched CPU (4 threads, B=256) reached 262,417 neuron-steps/s (f64) and 212,440 (f32), 4.9x and 4.0x faster than naive per-step CUDA (53,533 f64, 53,686 f32). Same-device GPU energy: UAN_K2 11.20 J (f64) / 17.14 J (f32) vs Conv_GRU 0.0174 J (f32).
- **Failure conditions:** naive_step_cuda_4.9x_slower_than_batched_cpu_f64, K2_cuda_uses_645x_more_gpu_energy_than_Conv_GRU_f32

### `v071_wp1_cap1_param_matched_audit` (`v0.7.1` — **Retain**)
- **Dataset:** synthetic_branch_selectivity_v0.7.0_10seed
- **Split:** 80 train / 40 val / 80 test per seed (seeds 101..110) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** K2_v061_Calibrated achieved 1.000 +- 0.000 (+26.927 mV margin), beating P0_AdEx (+0.508), exact-matched ParamMatched_MLP_10p (0.779, +0.221), and ParamMatched_MLP_11p (0.762, +0.238).
- **Failure conditions:** v0.7.0 ParamMatched_MLP_16p (+60%) was outside +-15% band; preserved and relabeled LargerRef_MLP_16p

### `v071_wp1_cap2_2x2_factorial_ablation` (`v0.7.1` — **Retain**)
- **Dataset:** synthetic_selective_processing_v0.7.0_10seed
- **Split:** 60 train / 30 val / 60 test per seed (seeds 101..110) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** 2x2 ablation isolates OP4b disinhibition as main driver (+0.178 acc, +13.907 dB SNR, p=1.09e-6) with significant OP4a x OP4b synergy (+0.050 acc, +5.844 dB SNR, p=6.14e-3) lifting combined accuracy to 0.977.
- **Failure conditions:** OP4a_modulation_alone_has_zero_effect_without_OP4b_disinhibition (delta=0.000, p=1.00)

### `v071_wp2_cap3_stdp_deadlock_remediation` (`v0.7.1` — **Retain**)
- **Dataset:** synthetic_temporal_sequence_fresh_heldout_v0.7.1_10seed
- **Split:** 120 online train / 80 fresh ID test / 80 fresh OOD test (seed+10000 RNG, seeds 101..110) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** 4-level diagnosis pinpointed absorbing silent-output fixed point (single-trial |dw|=0.841 -> w_min -> r=0 -> e=0). Combining bounded step (A1) + subthreshold eligibility (A3) in A5 achieved 0.919 ID / 0.908 OOD with 10/10 seeds > 0.75 (passing gate).
- **Failure conditions:** A0_v070_deadlock_9_of_10_seeds (mean max |dw|=0.841, 72.0 dead trials), A1_alone_failed_mean_gate (0.848 ID / 0.831 OOD), A2_softbound_failed (0/10 seeds), A3_alone_failed_mean_gate (0.728 ID / 0.734 OOD, 6/10 seeds), A4_homeostasis_only_failed (0/10 seeds), Conv_GRU_194p_causal_streaming_at_chance_0.500_under_120_online_trials

### `v071_wp3_cap4_adaptation_remediation` (`v0.7.1` — **Retain**)
- **Dataset:** synthetic_weber_fechner_background_shift_v0.7.1_10seed
- **Split:** Pre-shift calibration + 5 post-shift windows [20, 60, 100, 140, 180] ms (seeds 101..110) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Diagnosed v0.7.0 pre-shift silence. On redesigned Weber-Fechner shift, UAN_STP_AdEx hit 0.989 pre-shift, 0.860 immediate, 1.000 steady-state (+0.500 over nulls), 0.028 cum. error (-0.472), 10/10 seeds recovered in 28.0 ms.
- **Failure conditions:** v0.7.0_UAN_STP_AdEx_had_0_spikes_pre_shift (-48 mV thresh + 11.8x STP depression -> 0.500 chance), UAN_AdEx_Only_failed_post_shift_recovery (0/10 seeds >= 0.80, steady-state 0.573)

### `v071_wp4_cuda_profile_schur_cudagraph_energy` (`v0.7.1` — **Retain**)
- **Dataset:** synthetic_cuda_profile_and_long_window_energy_v0.7.1
- **Split:** N/A (B=256/1024, T=100/200; N=5 repeats >=3.0s synchronized GPU energy windows) | **Seed(s):** `0`
- **Result:** Eliminated 5,100 host syncs via branchless Schur-complement step_fast() + CUDAGraph: 16.17x long-window f64 GPU speedup (254,401 nsteps/s, 1.24x faster than 4-thread CPU) and 6.59x lower net GPU energy (18.69 J/1M nsteps), with 0/400 spike mismatches.
- **Failure conditions:** eager_step_fast_without_CUDAGraph_slower_than_ref (13,218 vs 53,218 nsteps/s), strict_1e-10_mV_f64_and_1e-4_mV_f32_voltage_tolerance_exceeded_near_spikes (3.34e-10 mV f64, 0.129 mV f32; 0/400 spike mismatches), UAN_K2_CUDAGraph_f32_still_198.4x_higher_net_GPU_energy_than_Conv_GRU_f32

### `v072_wp1_float32_numerical_behavioral_audit` (`v0.7.2` — **Refine**)
- **Dataset:** synthetic_precision_audit_k2_adex_and_cap3_microcircuit_v0.7.2
- **Split:** Probe 1A: B=16, T=200 steps; Probe 1B: 80 train / 80 fresh ID / 80 fresh OOD per seed; Probe 1C: B=256/1024, T=100 | **Seed(s):** `[201, 202, 203, 204, 205]`
- **Result:** CUDA float64 passed all 15 Probe 1B gates. CPU and CUDA float32 failed only bound_hit_diff (rate 0.0559375) with identical per-seed accuracy (mean abs diff 0.0). Probe 1C reproduced ~449k-452k nsteps/s for B=256 float32 under clean idle conditions; the v0.7.1 63,147 nsteps/s long-window figure is attributed to GPU contention (idle baseline 51.86 W vs 14.24 W start telemetry). Verdict: float64 for online plasticity; mixed precision required.
- **Failure conditions:** cpu_f32_and_cuda_f32_failed_bound_hit_diff_gate (179 diffs, rate 0.0559375 > 0.02), float32_probe_1a_reset_window_voltage_excursions_and_spike_time_shifts (max |dV| 64.96 mV step / 21.33 mV step_fast; max dt_spike 0.364 / 0.384 ms), mixed_precision_required_but_not_implemented_or_audited_in_v0.7.2

### `v072_wp2_cap3_a5_stdp_regression` (`v0.7.2` — **Retain**)
- **Dataset:** synthetic_cap3_temporal_sequence_v0.7.2_fresh_streams_10seed
- **Split:** 80 train (seed+3100) / 40 val (seed+3200) / 80 fresh ID (seed+20300) / 80 fresh OOD (seed+20400) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** A5 STDP regression on fresh held-out streams: fresh ID 0.91625, fresh OOD 0.8925, 8/10 seeds > 0.75 on both; float32 identical to float64 (max abs diff 0.0, 10/10 pass agreement). Passed.
- **Failure conditions:** seeds_105_and_106_fresh_ood_exactly_0.75_not_gt_0.75 (8/10 seeds passed; gate >= 8/10 met)

### `v072_wp2_cap4_stp_adex_adaptation_regression` (`v0.7.2` — **Retain**)
- **Dataset:** synthetic_weber_fechner_background_shift_v0.7.2_fresh_streams_10seed
- **Split:** fresh pre-shift calibration (seed+24100, 200 trials) / fresh pre+post shift test (seed+24200, 200 trials, 5 post-shift windows) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** UAN_STP_AdEx regression on fresh streams: pre-shift 0.9875, immediate 0.900, steady-state 0.99833 (+0.49833 over UAN_Fixed 0.5), cumulative error 0.0215, 10/10 seeds recovered (mean 24.0 ms); float32 identical to float64. Passed.
- **Failure conditions:** 

### `v072_wp3_cap5_associative_learning_a5_retest` (`v0.7.2` — **Retain**)
- **Dataset:** synthetic_cap5_delayed_association_v0.7.0_definition_10seed
- **Split:** 60 train / 30 val / 60 test per delay (25, 50, 100 ms) per seed | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** A5 STDP delayed associative learning: 0.9617 (25 ms), 0.9517 (50 ms), 0.9467 (100 ms), 10/10 seeds >= 0.75 at every delay; passes >= 0.85 at 50 ms and >= 0.75 at 100 ms (v0.7.0 A0: 0.795 / 0.772 / 0.693).
- **Failure conditions:** ParamMatched_Linear_8p_still_higher (0.9917 at 50/100 ms), Conv_GRU_230p_at_chance_0.5_under_campaign_budget

### `v072_wp3_cap6_generalization_a5_retest` (`v0.7.2` — **Refine**)
- **Dataset:** synthetic_cap6_generalization_v0.7.0_definition_10seed
- **Split:** 80 clean train / 40 clean val / 60 ID test / 60 each OOD (jitter_4ms, dropout_30pct, rate_scale_1_5x) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Best UAN UAN_Full_Compartmental_A5: ID 0.9183, mean OOD 0.8539 (>= 0.80 met), gap 0.0644 > ParamMatched_Linear_8p gap 0.0278 (gap criterion failed). Refine.
- **Failure conditions:** generalization_gap_exceeds_param_matched_baseline (0.0644 vs 0.0278), weakest_shift_rate_scale_1_5x (Full_A5 0.8033 vs ParamMatched_Linear_8p 0.9967)

### `v072_wp3_cap7_stability_a5_retest` (`v0.7.2` — **Refine**)
- **Dataset:** synthetic_cap7_continual_learning_v0.7.0_definition_10seed_2regimes
- **Split:** 60 Task 1 train / 60 Task 2 train / 40 Task 1 test / 40 Task 2 test per regime (partial_conflict, full_reversal) per seed | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Cap 7 with A5: partial_conflict failed (T2 0.6200, joint 0.6025 vs ParamMatched 0.8900); full_reversal regime passed narrowly (T2 0.7625, joint 0.5038 vs 0.5000) but with catastrophic forgetting 0.5900. Overall failed. Refine.
- **Failure conditions:** partial_conflict_task2_acquisition_failed (A5 T2 0.62 < 0.70, 0/10 seeds; joint 0.6025 vs 0.8900); partial forgetting 0.25 not interpretable as stability, full_reversal_catastrophic_forgetting (A5 T1 after 0.245, forgetting 0.59) despite narrow regime pass (joint 0.50375 vs 0.5), homeostatic_variant_did_not_repair (partial T2 0.5825, full T2 0.65)

### `v080_phase1_precision_policy_mixed_precision_audit` (`v0.8.0-phase1` — **Retain**)
- **Dataset:** synthetic_precision_audit_k2_adex_and_cap3_microcircuit_v0.7.2
- **Split:** Probe 1A: B=16, T=200 steps, step and step_fast; Probe 1B: 80 train / 80 fresh ID / 80 fresh OOD per seed | **Seed(s):** `[201, 202, 203, 204, 205]`
- **Result:** cuda_float64, cpu_mixed_f32_f64 and cuda_mixed_f32_f64 passed all applicable Probe 1A gates and all 15/15 frozen Probe 1B gates. Bound-hit discrepancy was 0 in every mode, and ID/OOD accuracy matched the reference for all 5 seeds (mean ID 0.8900, OOD 0.8975). mixed_f32_f64 is verified as an optional mode; cpu_float64 remains the default, cuda_float64 the verified CUDA path, and float32_inference_only remains blocked for online learning. Mixed modes are not bitwise-identical to float64 and do not meet the informational strict float64 identity column for v_mae, spike_time_max and elig_max. Phase 1 gate passed; Phase 2 starts on verified float64.
- **Failure conditions:** 

### `v080_phase2_integrated_core_cap3_cap4_cap5_regressions` (`v0.8.0-phase2` — **Retain**)
- **Dataset:** synthetic_cap3_seq_cap4_adaptation_cap5_delayed_assoc_v0.7.2_frozen_rng
- **Split:** Cap 3: 80/40/80+80 fresh ID/OOD; Cap 4: 200 train / 200 test fresh streams; Cap 5: 60/30/60 per gap (25, 50, 100 ms) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Configuration-driven IntegratedLearningNetwork passed all Phase 2 Cap 3, Cap 4, and Cap 5 regression gates in verified cpu_float64 with exact parity to v0.7.2 baselines: Cap 3 ID 0.9163 / OOD 0.8925 (8/10 > 0.75, identical with OP4a/OP4b enabled); Cap 4 pre-shift 0.9875 / steady-state 0.9983 (+0.4983 vs fixed ablation, 24.0 ms recovery, 10/10); Cap 5 25/50/100 ms = 0.9617 / 0.9517 / 0.9467 (10/10 >= 0.75). Phase 2 gate passed; proceed to Phase 3.
- **Failure conditions:** 

### `v080_phase3_continual_learning_consolidation_ablations` (`v0.8.0-phase3` — **Refine**)
- **Dataset:** cap7_continual_learning_partial_conflict_and_full_reversal_v0.7.2_frozen
- **Split:** 60 T1 train / 40 T1 test / 60 T2 train / 40 T2 test per seed (seeds 101..110) | **Seed(s):** `[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Controlled 10-seed Phase 3 ablations in verified cpu_float64 reproduced v0.7.2 Cap 7 baseline exactly and isolated per-mechanism roles: M1_FastSlow unlocked Task 2 acquisition on both regimes (partial T2 0.7325, 6/10; full_reversal T2 0.8050, 9/10); M2_Importance protected T1 (F=-0.0125 partial) but suppressed T2 plasticity (<0.70 both regimes); M4_BudgetedReplay halved partial_conflict forgetting (0.2500 -> 0.1250) without hurting T2; M3_ContextGated (and C4_ContextGated_OP4ab) solved full_reversal decisively (T2=0.8400, 9/10, T1a=0.8350, J=0.8375 vs 0.5000 linear, F=0.0000) and reached highest partial_conflict joint (0.7575, F=0.0000) while exposing the even/odd dendritic-routing ceiling on partial_t2 (0.6800). Overall Cap 7 dual-regime gate remains partial (full_reversal passed with context gating; partial_conflict below 0.8900 linear target).
- **Failure conditions:** partial_conflict joint_score remained below ParamMatched_Linear_8p (0.8900) across all 10 conditions (best: M3_ContextGated 0.7575, T2=0.6800 due to even/odd dendritic compartment pairing on partial_t2), M2_Importance harmed Task 2 plasticity below 0.70 on both regimes (0.5500 partial, 0.5925 full_reversal), Unscoped FastSlow boundary decay attenuated inactive Column 0 in C3_ContextGated_FastSlow_Importance (T1_after 0.8350 -> 0.7625)

### `v080_phase3b_partial_conflict_routing_readout_fix` (`v0.8.0-phase3b` — **Refine**)
- **Dataset:** cap7_continual_learning_partial_conflict_and_full_reversal_v0.7.2_frozen
- **Split:** 60 T1 train / 40 T1 test / 60 T2 train / 40 T2 test per seed (dev 201..205 for selection; confirmation 301..310; historical 101..110) | **Seed(s):** `[201, 202, 203, 204, 205, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Phase 3B audit confirmed the partial_conflict bottleneck is the pre_id % 2 modulo routing that places both active partial_t2 channels of a class on one dendrite (22/40 seed-101 test trials tied in spike count; 9/10 errors on ties), compounded by a readout that collapses per-dendrite voltages to a scalar. Frozen dev-seed (201..205) selection chose R2_K4_OnePerDendrite_Raw (one input channel per dendrite, K=4, 16 params, 16 edges, 0 readout params). On confirmation seeds 301..310, R2 raised partial_conflict T2 from 0.6925 (5/10) to 0.7975 (9/10) with F=0.0000, but joint 0.8187 < linear 0.8500, so partial_conflict FAILS Cap 7; full_reversal R2 T2 0.8200 (10/10), joint 0.8300 > linear 0.5038, PASS. Historical seeds 101..110: R0 reproduced Phase 3 exactly; R2 partial_conflict T2 0.8075 (7/10), joint 0.8013 < 0.8900, FAIL; full_reversal T2 0.7900 (8/10), joint 0.7925 > 0.5000, PASS. R2 improves Task 2 acquisition but lowers Task 1 before Task 2, which limits joint. default-config Cap 3-5 10-seed regressions reproduce v0.7.2 baselines exactly: True. Overall Cap 7 remains partial.
- **Failure conditions:** partial_conflict R2 joint 0.8187 on confirmation seeds 301..310 is below same-seed ParamMatched_Linear_8p joint 0.8500 (T2 0.7975, 9/10 >= 0.70, F 0.0000): Cap 7 FAIL, partial_conflict R2 joint 0.8013 on historical seeds 101..110 is below frozen linear reference 0.8900 (T2 0.8075, 7/10): Cap 7 FAIL, R2 K=4 raw geometry lowered Task 1 accuracy before Task 2 (confirmation 0.8825 -> 0.8400; historical 0.8350 -> 0.7950 vs R0), limiting joint score despite zero forgetting, full_reversal R2 joint lower than R0 on both seed sets (confirmation 0.8850 -> 0.8300; historical 0.8375 -> 0.7925) though still passing

### `v080_phase4_generalization_ablations_and_gru_audit` (`v0.8.0-phase4` — **Retain**)
- **Dataset:** cap6_generalization_clean_to_rate1.5x_dropout30_jitter4ms_v0.7.2_frozen
- **Split:** 80 clean train / 60 ID test / 60 per OOD test (rate_scale_1_5x, dropout_30pct, jitter_4ms); dev 201..205, fresh confirmation 301..310, historical 101..110 | **Seed(s):** `[201, 202, 203, 204, 205, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`
- **Result:** Phase 4 controlled ablations on dev seeds 201..205 isolated B_RedundantRep and C_RateNorm as individual winners; their frozen combination Comb_BC_Redundant_RateNorm (16p, 16 edges, +1 training-only scalar r_ref) passed both frozen Cap 6 criteria on fresh confirmation seeds 301..310 (ID 0.9467, rate 0.9483, drop 0.9050, jit 0.9433, mean OOD 0.9322, 10/10 >= 0.80, gap 0.0144 vs linear 0.0367 and audited GRU 0.0483) and historical seeds 101..110 (ID 0.9283, mean OOD 0.9100, 10/10 >= 0.80, gap 0.0183 vs linear 0.0278 and audited GRU 0.0456), while B0 reproduced v0.7.2 UAN_Full_Compartmental_A5 exactly. GRU audit proved legacy Conv_GRU_230p stalled at 0.5000 due to h[-1] readout after 30 trailing zero steps; separate Conv_GRU_230p_MeanPool_Audited (same 230p, mean-pooled) reached 0.9383 mean OOD (confirm) and 0.9361 (historical). Core src/ untouched.
- **Failure conditions:** A_TimingTolerant (tau_decay=14 ms) degraded both ID (0.8833 vs 0.9267) and all OOD regimes on dev seeds, D_TrainAugment was mixed on dev seeds (rate +0.043, ID -0.030) and hurt Comb_BC when added, Strictly 8-parameter C_RateNorm alone did not close the generalization gap to ParamMatched_Linear_8p (confirm 0.0772 vs 0.0367; historical 0.0600 vs 0.0278), Open question: Comb_BC_Redundant_RateNorm clears frozen Cap 6 criteria on both seed sets but uses 16 trainable params vs 8p linear; absolute ID/OOD remain slightly below linear and audited GRU, Legacy Conv_GRU_230p was confirmed misconfigured (h[-1] readout after 30 all-zero post-cue steps decays class separation to 0.0000 and stalls at loss=ln(2) even at 300 epochs)
### 52. `v080_phase4b_cap6_param_matched_16p_linear_audit` — **Refine**
- **Timestamp:** 2026-12-29T03:21:16Z | **Version:** `v0.8.0-phase4b` | **Hardware:** `cpu_float64 (UAN) / cpu_float32 (Linear, GRU)` (6 workers)
- **Baseline:** `ParamMatched_Linear_16p_RepMatched` (16p, 16 edges, 0 biases, 0 extra state) & `ParamMatched_Linear_8p` (8p) & `Conv_GRU_230p_MeanPool_Audited` (230p)
- **Split:** 80 clean train / 60 ID test / 60 per OOD test (`rate_scale_1_5x`, `dropout_30pct`, `jitter_4ms`); dev `401..405`, fresh confirmation `501..510` (`101..110` & `301..310` retained unmodified from Phase 4) | **Seed(s):** `[401, 402, 403, 404, 405, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510]`
- **Result:** Supplementary Phase 4B 16-parameter linear baseline audit on dev seeds 401..405 and fresh confirmation seeds 501..510 kept Conclusions A, B, and C separate: (A) Original frozen Cap 6 pass vs 8p linear remains intact and replicated on 501..510 (Comb_BC Mean OOD 0.9056 >= 0.80, gap 0.0144 <= 0.0389); (B) Genuine 16p rep-matched linear baseline ParamMatched_Linear_16p_RepMatched (16 connected weights, rank 8, 0 biases) outperformed 16p UAN Comb_BC on ID (0.9950 vs 0.9200) and every OOD regime (rate 1.0000 vs 0.9267, drop 0.8967 vs 0.8800, jit 0.9733 vs 0.9100, Mean OOD 0.9567 vs 0.9056; 10/10 vs 9/10 >= 0.80), as did its RateNorm (0.9556) and unexpanded two-window (0.9567) variants; (C) Within-UAN B+C improved over B0 (0.8517 -> 0.9056) and C (0.8617 -> 0.9056), but compartmental processing showed no accuracy advantage over a conventional linear classifier on the same redundant dual-delay representation. Audited GRU scored 0.9250 Mean OOD. Phase 4 artifacts and ledger lines 1..51 preserved untouched.
- **Failure conditions:** Conclusion B: Comb_BC_Redundant_RateNorm (16p UAN) does NOT outperform ParamMatched_Linear_16p_RepMatched (16p linear) on fresh confirmation seeds 501..510 on ID (0.9200 vs 0.9950), rate 1.5x (0.9267 vs 1.0000), dropout 30% (0.8800 vs 0.8967), jitter 4ms (0.9100 vs 0.9733), or Mean OOD (0.9056 vs 0.9567); smaller UAN gap (0.0144 vs 0.0383) is confounded by 7.5pp lower ID accuracy; Conclusion C: Relative to a conventional linear classifier given the same dual-delay redundant representation, K2/STP/A5 compartmental processing does not demonstrate an accuracy benefit on Cap 6 while incurring ~34x longer training wall time and ~27000x slower per-trial inference; Conv_GRU_230p_MeanPool_Audited performs strongly (confirm ID 0.9850, Mean OOD 0.9250); legacy Conv_GRU_230p remains degraded (0.6444) and must never be used to claim UAN superiority
### 53. `v080_phase5_transfer_dev_sweep_and_readout_diagnostic` — **Refine** *(Dev-Only Scope)*
- **Timestamp:** 2026-12-29T06:14:51Z | **Version:** `v0.8.0-phase5-dev` | **Hardware:** `cuda_float64 (batched UAN, RTX 5070) / cpu_float64 (ref) / cpu_float32 (baselines)`
- **Baseline:** `Baseline_Linear_Count_8p` (8p/4DoF), `Baseline_Linear_TwoWindow_16p` (16p/8DoF), `Baseline_MLP_TwoWindow` (90p/81DoF), `Baseline_GRU_MeanPool_Audited` (354p/345DoF)
- **Split:** DEV-ONLY SCOPE: 60 train A / 40 test A / 60 train B / 40 test B per seed; dev seeds `601..605` only (confirmation seeds `701..710` UNTOUCHED) | **Seed(s):** `[601, 602, 603, 604, 605]`
- **Result:** Completed all 165 dev records (60 baselines + 105 batched `cuda_float64` UAN runs across `U0..U6` x `P1..P3` x `601..605`). Batched `cuda_float64` matched `cpu_float64` reference 8/8 exactly (`max_diff = 0.000e+00` on `P1/U0` s601..605 and `P1/U3` s601..603). Conventional baselines solved P1 (MLP joint `0.810`, `ΔAULC +0.063`; GRU joint `0.813`, `ΔAULC +0.117`), P2 (joint `0.943..0.968`, 3/5..4/5 negative transfer), and P3 (Linear-2W `0.990`, MLP `0.993`, GRU `0.885`, `ΔAULC +0.057`). On P2, valid non-H3 `U1` reached `B_ab=0.950`, `Joint=0.927` (8p/8DoF) and `U4` achieved zero forgetting (`A0=A1=0.920`, `B_frozen=0.865`, `ΔAULC=+0.002`, 1/5 negative transfer). On P1 and P3, no UAN candidate solved the task; read-only diagnostic on seed 601 proved `U2..U6` suffered H3 readout constant-class collapse (`0/40` vs `40/40` from uncentered voltage pedestal + `lr_readout=0.05` overshoot) and `U6` suffered a zero-init routing symmetry trap (`entropy=1.386`, `L1=0.0002`). Marked `U2..U6` **invalid / needs investigation** (not Reject), wrote `V0_8_0_PHASE5_DEV_REPORT.md` and draft `V0_8_0_PHASE5_ACCEPTANCE_PROPOSAL_DRAFT.md`, and recommended Refine before confirmation.
- **Failure conditions:** FLAGGED DIAGNOSTIC (`invalid / needs investigation`, not Reject): `U2..U6` exact-0.500 scores on P1/P3 (and `U2` on P2 s601..602, `U6` on P2 s601..604) traced to constant-class collapse (`0/40` vs `40/40`) from uncentered voltage features (`||feat||^2 ~ 20..30`) + `lr_readout=0.05` overshoot, masking a working core on P2 s601 (`U2 featDiff=0.5888`); low firing (72%..82% silent Task A on P1/P3), time-collapsed `v_dend_max` on P3, and linear-readout XOR limit on P1; `U6` uniform-init routing symmetry trap (`entropy=1.386`, `L1=0.0002`); confirmation seeds `701..710` held untouched pending Damian sign-off

### 54. `v080_phase5_dev_remediation_approval_a` — **Refine** (dev-only remediation complete; confirmation 701..710 locked pending threshold sign-off)
- **Timestamp:** 2026-12-29T10:10:49Z | **Version:** `v0.8.0-phase5-dev-remediation` | **Hardware:** `cuda_float64 (batched UAN, RTX 5070) / cpu_float64 (ref)`
- **Baseline:** Original `U0..U6` (21/21 exact default parity, `max_abs_diff = 0.0`) + `Baseline_Linear_Count_8p`, `Baseline_Linear_TwoWindow_16p`, `Baseline_MLP_TwoWindow`, `Baseline_GRU_MeanPool_Audited`
- **Split:** DEV-ONLY SCOPE: dev seeds `601..605` ONLY (confirmation seeds `701..710` UNTOUCHED AND LOCKED) | **Seed(s):** `[601, 602, 603, 604, 605]`
- **Result:** Completed 240 remediation dev records (16 candidates × 3 pairs × 5 seeds) + exact `cpu_float64` sample cross-check (`R4 P3 s601 max_diff = 0.000e+00`). **WP1:** Training-only EMA centering + scaling/NLMS + `lr=0.02` eliminated H3 collapse (centering alone broke collapse; scaling, low-LR, and bias-L2 alone failed). **WP2:** Subthreshold AIS silence (`82.5%..97.5%`) confirmed as sparse coding; `time_to_peak` (0 extra params) lifted P3 `Joint` `0.500 -> 0.878`; `two_window_dend` lifted `R4_U4_BranchSpecific_2W` to **P2 `Joint = 0.980`** (`Fgt = -0.015`, `B_frz = 0.990`, beating all baselines) and **P3 `Joint = 0.968`** (`B_ab = 0.990`, beating GRU `0.885` with 6× fewer DoF). Enabling existing `UnifiedNeuronV1 gidon_dcaap` with `K=2` convergence (`R2C`) unlocked native dendritic XOR on P1 Task A (`A0 = 0.770` vs `0.525` `K=4` control) under a linear readout (P1 Task B temporal shift remains open at `0.545`). **WP3:** Miehl-2023 combined routing (`R3E_U6`) broke the uniform symmetry trap (`H = 0.96..1.02`), achieving `0/5` negative transfer on P2 (`Joint = 0.943`, `ΔAULC = +0.018`) and `ΔAULC = +0.110` on P3. Updated `V0_8_0_PHASE5_ACCEPTANCE_PROPOSAL_DRAFT.md` (**DRAFT — NOT ADOPTED**); confirmation seeds `701..710` remain locked for Damian sign-off.
- **Failure conditions:** Failed isolated WP1 alternatives (`R1B` ScaleOnly, `R1C` LowLR, `R1D` BiasL2) and `K=4` `gidon_dcaap` control (`R2D`); open P1 Task B temporal-shift XOR limit (`0.545`); low `B_frozen_shared` (`0.625..0.645`) on learned-routing `R3E_U6`; confirmation seeds `701..710` held locked pending threshold approval.

### 55. `v080_phase5_confirmation_seeds_701_710` — **Refine**
- **Timestamp:** 2026-12-29T14:39:17Z | **Version:** `v0.8.0-phase5-confirmation` | **Hardware:** `cuda_float64 (batched B=30, RTX 5070) / cpu_float64 (4/4 ref) / cpu_float32 (baselines)`
- **Baseline:** `Baseline_Linear_Count_8p`, `Baseline_Linear_TwoWindow_16p`, `Baseline_MLP_TwoWindow`, `Baseline_GRU_MeanPool_Audited` + Original `U0..U6` controls on confirmation seeds `701..710`
- **Split:** CONFIRMATION SCOPE: 10 locked seeds `701..710` (420 total records) | **Seed(s):** `[701..710]`
- **Result:** Completed all 420 confirmation records + 4/4 exact `0.000e+00` `cpu_float64` parity checks under frozen amendment (`2c7473129fa0...`) and unchanged frozen evaluator (`8f243db9c823...`). **G3 (P1 `R2C` dendritic XOR `A0 = 0.713 >= 0.700`) PASS** (Task B diagnostic `0.555`, open limit). **G4 (Exploratory `R3E_U6` learned routing) PASS 6/6** (`H = 1.00 / 0.96`, `ΔL1 = 0.083 / 0.098`, `P2 Joint = 0.912`, **`P3 ΔAULC = +0.1167` [95% CI `+0.0608..+0.1742`], `9/10` pos** — nearly 3× GRU `+0.0425`). **G5 (Hygiene/Numeric) PASS**. **G1 (P2 `R4`) FAIL on forward transfer only** (5/7 pass: `Joint = 0.981` beats all baselines `0.956..0.969`, `Fgt = -0.017`, `B_frz = 0.972`, `negTr = 3/10`; `ΔAULC = -0.0058`, `3/10` pos; all 4 baselines also negative `-0.0108..-0.0358`). **G2 (P3 `R4`) FAIL on forward transfer only** (5/7 pass: `Joint = 0.970` beats GRU `0.912`, trails Linear_2W `0.990` / MLP `0.993`, `B_ab = 0.992`, `Fgt = -0.005`, `B_frz = 0.992`; `ΔAULC = -0.0100`, `0/10` pos). Decision: **Refine** (no threshold retuning; mixed-precision audit deferred after Phase 5).
- **Failure conditions:** G1 & G2 failed the pre-registered forward-transfer `ΔAULC` gate on `R4`; P1 Task B temporally shifted XOR confirmed as an open architectural limit (`0.555`); `R3E_U6` frozen-shared diagnostic (`0.670 / 0.685`) trails adaptive (`0.958 / 0.940`).

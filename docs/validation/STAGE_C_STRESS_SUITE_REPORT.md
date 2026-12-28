# Stage C — 19-Test Numerical Stress Suite Report (`v0.4.0`)

**Gate Status:** PASS (19/19)
**Hardware:** `NVIDIA GeForce RTX 5070` (CUDA available: `True`)

| ID | Test | Status | Key Measured Metric |
|---|---|---|---|
| N-01 | `rest_stability` | **PASS** | `{"max_drift_mV": 9.947598300641403e-14}` |
| N-02 | `sign_convention` | **PASS** | `{"v_pos": -68.0841207335856, "v_neg": -73.9158792664155, "v_ampa": -61.55799894961976, "v_gaba": -71.53194372114864}` |
| N-03 | `passive_cable_steady_state_analytic` | **PASS** | `{"max_err_mV": 8.918660874712714e-06}` |
| N-04 | `axial_current_conservation` | **PASS** | `{"max_abs_sum_pA": 1.1368683772161603e-12}` |
| N-05 | `dt_convergence_vs_scipy_dop853_radau` | **PASS** | `{"dop853_vs_radau_diff_mV": 2.877698079828406e-10, "err_0.1ms_mV": 0.020563799161557483, "err_0.05ms_mV": 0.01028890327805243, "err_0.025ms_mV": 0.005146210323928813, "order_0.1_to_0.05": 0.9990176173692005, "order_0.05_to_0.025": 0.9995068838095549}` |
| N-06 | `adex_fi_and_boundedness` | **PASS** | `{"subthreshold_err_vs_dop853_mV": 0.009771274119195539, "fi_counts_150ms": [0, 0, 2, 12, 26]}` |
| N-07 | `reset_and_refractory_ais_only` | **PASS** | `{"spike_t_ms": 16.653021025476825, "soma_at_spike_mV": -27.967966118912948, "ais_clamped_steps": 18, "soma_integrated_during_ref": true}` |
| N-08 | `inhibition_location_and_egaba` | **PASS** | `{"epsp_ais_mV": {"dend_0": -65.09983842749122, "soma": -65.20426272395625, "ais": -66.64664989836187}, "v_regimes_mV": {"-75.0": -72.66543556943714, "-71.0": -71.0000000000001, "-65.0": -68.50184664584603}}` |
| S-01 | `tm_pulse_train_analytic` | **PASS** | `{"max_err": 0.0}` |
| S-02 | `stp_recovery_analytic` | **PASS** | `{"max_err": 0.0}` |
| S-03 | `delay_simultaneous_and_weight_capture` | **PASS** | `{"g_arrival_nS": [1.0, 1.0]}` |
| S-04 | `receptor_kernel_analytic` | **PASS** | `{"single_exp_err": 1.7763568394002505e-15, "biexp_peak_err": 8.985341186651397e-07}` |
| S-05 | `nmda_jahr_stevens_block` | **PASS** | `{"max_err": 0.0, "B_values": [0.04447, 0.23016, 0.78118, 0.97708]}` |
| S-06 | `conductance_shunting` | **PASS** | `{"v_rest_shunt": -71.00000000000006, "v_exc": -64.94102770027057, "v_shunt": -67.91837343283512}` |
| S-07 | `weight_placement_ppr_invariance` | **PASS** | `{"ppr_diff": 0.0, "linear_scale_err": 0.0}` |
| L-01 | `eligibility_decay_and_stp_independence` | **PASS** | `{"decay_err": 0.0, "stp_unchanged": true}` |
| L-02 | `weight_bounds` | **PASS** | `{"w_hi": 3.0, "w_lo": 0.0}` |
| G-01 | `surrogate_gradient_check` | **PASS** | `{"grads": [0.5, 2.0, 0.5]}` |
| X-01 | `determinism_cpu_vs_cuda` | **PASS** | `{"cpu_repeat_err": 0.0, "cuda_available": true, "cpu_vs_cuda_err_mV": 7.126743639673805e-12}` |

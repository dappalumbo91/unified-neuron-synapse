# Changelog

All notable changes to the Unified Neuron-Synapse Architecture are documented in this file.

## [0.7.1] - 2026-12-28 — Staged Remediation Release (WP1–WP4)
- **Immutable Preservation:** Preserved `v0.7.0` (`a2fdfca24f71f99507a3700f7a8cc1683e2739ad`), its benchmark protocol/report/JSONs, `manifests/RELEASE_v0.7.0_SHA256.json`, and lines 1–35 of `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (SHA-256 `0a32c410c1024c391d829cdc26162e07c2b82e42193ff2a2b04db0bdd29c522d`) byte-for-byte untouched.
- **WP1 (Validate Retained Capabilities):**
  - **Cap 1 (`±15%` Comparator Audit):** Added exact-matched `ParamMatched_MLP_10p` (`0.779 ± 0.191`) and `+10%`-matched `ParamMatched_MLP_11p` (`0.762 ± 0.171`), relabeling the `v0.7.0` 16-param comparator as `LargerRef_MLP_16p` (`0.765 ± 0.223`). `K2_v061_Calibrated` (`1.000 ± 0.000`, `+26.927 mV` margin) remains **Retained**.
  - **Cap 2 (`2×2` `OP4a × OP4b` Ablation):** Isolated `OP4b` `VIP -> SST -> PYR` disinhibition as the main driver (`+0.178` accuracy, `+13.907 dB` SNR, `p = 1.09e-6`) with a significant `OP4a × OP4b` synergistic interaction (`+0.050` accuracy, `+5.844 dB` SNR, `p = 6.14e-3`) reaching `0.977` combined (`OP4a` alone had `0.000` effect, `p = 1.00`).
- **WP2 (STDP Silent-Output Deadlock Remediation):** 4-level diagnosis pinpointed the absorbing silent-output fixed point (trial-0 `|dw| = 0.841` pinning weights to `w_min` -> `r = 0` -> `e = 0`). Added opt-in `PlasticityConfig.e_clip` and `ThreeFactorSTDP.apply_modulator(..., subthreshold_e=...)`; across 6 ablations on fresh held-out trials, `A5_Combined_A1_A3` achieved `0.919 ± 0.068` ID and `0.908 ± 0.049` OOD with **10/10 seeds > 0.75** (vs `1/10` in `v0.7.0`).
- **WP3 (Adaptation Remediation):** Diagnosed `v0.7.0` `UAN_STP_AdEx` pre-shift `0.500` collapse (0 spikes on 100% of trials due to `-48 mV` threshold + `>11x` STP depression). On the predeclared Weber-Fechner background-shift task, `UAN_STP_AdEx` achieved `0.989` pre-shift, `0.860` immediate, `1.000` steady-state (`+0.500` over `UAN_Fixed`/`P0_LIF`), `0.028` cumulative error (`-0.472`), and `10/10` seeds recovered in `28.0 ms`.
- **WP4 (CUDA Profiling, Schur/CUDAGraph & Synchronized GPU Energy):** Eliminated `5,100` host syncs via branchless star-topology Schur-complement `UnifiedNeuronV1.step_fast()` + `CUDAGraph`, reaching `380,307` (`B=256 f64` profiler) / `254,401` (long-window, `16.17x` over `ref`, `1.24x` over 4-thread CPU `204,734`) and `458,272` (`B=256 f32`) nsteps/s with `0/400` spike mismatches. Cut net RTX 5070 GPU energy `6.59x` (`123.17 -> 18.69 J/1M nsteps` for `B=256 f64`), while documenting that `f32` `UAN_K2` (`46.20 J/1M`) remains `198.4x` above `Conv_GRU` (`0.233 J/1M`); CPU energy remains `null`.
- **Audit, Ledger & Tests:** Appended 5 standardized `v0.7.1` records to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (`40` total records), added `tests/unit/test_v071_remediation_mechanics.py` and `tests/integration/test_v071_remediation_artifacts.py`, and built `manifests/RELEASE_v0.7.1_SHA256.json`.

## [0.7.0] - 2026-12-28 — Seven-Capability Benchmark Campaign
- **Preflight & B3 Seed-Provenance Reconciliation (`defa4730`):** Added `docs/validation/ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md` reconciling the `v0.6.1` B3 prose seed-ID conflation (`[101, 202, 303]` vs `[101..110]`) and captured `docs/validation/V0_7_0_PREFLIGHT_SNAPSHOT.json` while keeping `v0.6.1` (`2ce8ffbe`), all prior manifests, and the first 27 ledger records byte-for-byte immutable.
- **Frozen 10-Seed Seven-Capability Campaign (`[101..110]`, zero protocol amendments):** Executed all seven capabilities against parameter-matched and conventional baselines (`docs/validation/V0_7_0_CAMPAIGN_REPORT.md`, raw JSONs `V0_7_0_CAPS_1_2_4_RT.json`, `V0_7_0_CAP3.json`, `V0_7_0_CAP5.json`, `V0_7_0_CAP6.json`, `V0_7_0_CAP7.json`):
  - **Cap 1 (Signal Integration — `Retain`):** `K2_v061_Calibrated` `1.000 +/- 0.000` (`+26.927 mV` branch selectivity margin) vs `P0_AdEx` `0.493 +/- 0.051` (`delta = +0.508 >= +0.15`), `ParamMatched_MLP_16p` `0.765 +/- 0.223`, `Conv_MLP_128p` `1.000 +/- 0.000`. Reported separately from human somatic current-clamp CV.
  - **Cap 2 (Selective Processing — `Retain`):** `UAN_VIP_SST_Pyr_Modulated` `0.927 +/- 0.035` (`+10.912 dB` SNR gain) vs `UAN_No_Modulation` `0.773 +/- 0.045` (`delta = +0.153 >= +0.10`), `ParamMatched_GatedLinear_10p` `0.992 +/- 0.012`, `Conv_GRU_248p` `0.632 +/- 0.121`.
  - **Cap 3 (Temporal Learning — `Reject`):** Silent-output deadlock persisted on 9/10 seeds (`UAN_ThreeFactor_STDP` `0.545 +/- 0.142`, 1/10 > 0.75); threshold homeostasis (`0.526 +/- 0.048`, 0/10 > 0.75) failed to rescue it; `ParamMatched_Linear_8p` scored `1.000 +/- 0.000`.
  - **Cap 4 (Adaptation — `Reject`):** `UAN_STP_AdEx` collapsed to `0.500 +/- 0.000` post-shift due to over-depression/adaptation vs `UAN_Fixed` `0.988 +/- 0.018` and `P0_LIF` `0.968 +/- 0.021` (`delta = -0.488`).
  - **Cap 5 (Associative Learning — `Refine`):** `UAN_ThreeFactor_STDP` showed genuine delayed credit assignment (`0.795` @ 25ms, `0.772` @ 50ms, `0.693` @ 100ms) above fixed/STP-only ablations, but missed `>= 0.85 @ 50ms` and `>= 0.75 @ 100ms` (`ParamMatched_Linear_8p` `0.992`).
  - **Cap 6 (Generalization — `Refine`):** `UAN_ThreeFactor_STDP` achieved `0.734 +/- 0.168` OOD (gap `0.032`), below `>= 0.80` OOD and `ParamMatched_Linear_8p` (`0.962`, gap `0.028`).
  - **Cap 7 (Stability — `Reject`):** `UAN_ThreeFactor_STDP` failed the `Acc_T2 >= 0.70` acquisition gate in both `partial_conflict` (`T2 = 0.540`, `Joint = 0.638`) and `full_reversal` (`T2 = 0.250`, `Joint = 0.493`) due to plasticity-rigidity deadlock (`Forgetting = 0.000` is rigidity, not retention).
- **Same-Device Runtime & Energy Boundaries:** Batched CPU (`B=256`, 4 threads) reached `262,417` neuron-steps/s (`f64`) / `212,440` (`f32`), `4.90x` / `3.96x` faster than naive step-by-step CUDA (`53,533` / `53,686`). Same-device RTX 5070 GPU energy: `UAN_K2` `11.20 J` (`f64`) vs `Conv_GRU` `0.0174 J` (`f32`); CPU energy kept unmeasured.
- **Audit, Ledger & Tests:** Appended 8 standardized `v0.7.0` records to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (35 total records), added `tests/integration/test_v070_campaign_artifacts.py`, and built `manifests/RELEASE_v0.7.0_SHA256.json`.

## [0.6.1] - 2026-12-28 — Targeted Corrections & Frozen v0.7.0 Benchmark Protocol
- **Immutable Preservation:** Preserved `v0.6.0` tag, reports, parameter profile, SHA-256 manifests (`v0.1.0`..`v0.6.0`), and the 19 `v0.6.0` Scientific Results Ledger records byte-for-byte untouched.
- **Task 1 (Delayed-Arrival STDP Timing):** Fixed `ThreeFactorSTDP` and `MicrocircuitNetworkV1` so presynaptic STDP trace updates and pairing occur at `t_arrival = t_emit + delay_ms` (applied once and only once via `DynamicSynapseV1.last_arrived_events`), while preserving STP `(u, x)` release and weight capture at `t_emit`. Added 6 deterministic timing unit tests (`tests/synapse/test_v061_stdp_timing.py`) and 10-seed B3 verification (`0.630 +/- 0.211` orig, `0.617 +/- 0.203` fresh held-out; silent-output deadlock on 7/10 seeds documented).
- **Task 2 (Train-Only K2 Calibration & Dendritic Selectivity):** Diagnosed `v0.6.0` K2 AIS under-firing strictly on the 55 training donors (fixed CV N/A penalty `+5.0 -> +15.0` and recalibrated K2 AIS parameters via 5-fold donor-grouped CV to `fi_mae = 5.316 Hz`, finite adaptation on 5/5 folds; saved `configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json`). Added spatially segregated dendritic synaptic-input test (`K2` `+10.051 mV` branch-specific `GABA_A` shunting selectivity and `-3.173 mV` clustered-vs-distributed sensitivity vs `P0` `0.000 mV`) and 3 unit tests (`tests/neuron/test_v061_k2_calibration_and_dendritic.py`).
- **Task 3 (B4 Structural Audit & Reversal Interference):** Audited `v0.6.0` B4 (consistent shortcut channels `0` and `3` allowed conflict-free joint solution) and ran 10-seed `B4_Interference` (`shared_synapses_fraction = 1.0`, exact label reversal). Documented honest plasticity-rigidity failure on UAN (`Acc_T2 = 0.295`) vs catastrophic forgetting on 8-param linear baseline (`Acc_T2 = 0.940`, `Forgetting = +0.775`).
- **Task 4 (UAN Profiling & Frozen v0.7.0 Protocol):** Profiled `MicrocircuitNetworkV1` CPU path (`75.9%` in `UnifiedNeuronV1.step()`) and benchmarked batched CPU (`67.1x` `float64` / `74.7x` `float32` at `B = 256`) vs naive step-by-step CUDA (`9.4x` slower than batched CPU due to host-device syncs). Froze the 7-capability benchmark protocol in `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md`.
- Appended 8 standardized `v0.6.1` records to `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` (total 27 records) and generated `manifests/RELEASE_v0.6.1_SHA256.json`.
- **CI Fix:** GitHub Actions now installs `pandas`, `scikit-learn`, and `psutil`, which the Gate A / v0.6.1 K2 calibration scripts import; the first v0.6.1 CI run failed at test collection because `scikit-learn` was missing on the runner.

## [0.6.0] - 2026-12-27 — Gate A Biological Correspondence, Gate B Learning Demos & Scientific Results Ledger
- Added `P0_LIF` spike mode and 20-field Scientific Results Ledger (`src/unified_neuron_synapse/validation/ledger.py`, 19 immutable records).
- Completed Gate A donor-grouped 5-fold CV on 55 training donors and single-shot 12-donor test on the 259-cell / 67-donor acute human L2/3 IT cohort (`P0_AdEx` retained as reference; K2 AIS under-firing preserved honestly).
- Completed Gate B learning demonstrations (`B1`–`B4`, 3 seeds) with explicit teaching signal separated from neutral `OP-4a` modulation.

## [0.5.1] - 2026-12-27 — Numerical Hardening: Multi-Compartment AdEx Blowup Isolation
- Fixed suprathreshold AdEx blowup coupling in `UnifiedNeuronV1.step()`: on the spike-crossing substep where `V_A > V_peak`, soma and dendritic compartments now solve against `V_A = V_peak` so the unphysical exponential asymptote never perturbs `V_soma` across BLAS implementations.
- Re-verified all 19 Stage C numerical stress tests and Stage D integration tests (33/33 PASS, 0 warnings, deterministic across CPU/CUDA and Linux/Windows).

## [0.5.0] - 2026-12-27 — Stage D / Gate G3: Integrated Microcircuit Network
- Implemented `MicrocircuitNetworkV1` with external sparse directed COO edge routing (`OP-5`) targeting specific dendritic, somatic, and AIS compartments.
- Implemented `NeuromodulatorState` (`OP-4a`) with separate typed `ach_nicotinic` and `mglur_group1` channels.
- Implemented `build_vip_sst_pyr_circuit` (`OP-4b`, tagged `animal_model_causal`) demonstrating emergent disinhibition using 3 configured `UnifiedNeuronV1` instances and 2 inhibitory `DynamicSynapseV1` edges.
- Added runnable demo `examples/vip_sst_pyr_disinhibition_demo.py` and Stage D integration test suite (`docs/validation/STAGE_D_NETWORK_REPORT.json`).

## [0.4.0] - 2026-12-27 — Stage C / Mandatory Numerical Gate: 19-Test Stress Suite
- Implemented complete 19-test numerical stress suite (`N-01..N-08`, `S-01..S-07`, `L-01..L-02`, `G-01`, `X-01`).
- Verified first-order convergence across `0.1 / 0.05 / 0.025 ms` against independent SciPy `DOP853` and `Radau` reference solutions.
- Verified CPU vs. NVIDIA RTX 5070 CUDA float64 parity (`X-01`) and published `docs/validation/STAGE_C_STRESS_SUITE_REPORT.{json,md}`.

## [0.3.0] - 2026-12-27 — Stage B / Gate G2: Dynamic Synapse v1 + Pluggable Three-Factor STDP
- Implemented `DynamicSynapseV1` with single non-negative weight `w_e >= 0` applied once to `g_bar` and conductance handoff.
- Implemented exact continuous-time Tsodyks-Markram STP (`u, x`) with explicit `facilitation_enabled` flag and single/bi-exponential receptor kernels.
- Explicitly separated presynaptic release (capturing `w_e` at release time) from delayed receptor activation (`delay_ms >= dt_ms`) with deterministic simultaneous-event ordering.
- Implemented independent pluggable `ThreeFactorSTDP` eligibility module (`p, r, e`) with exact pre/post update ordering and zero mutation of STP state.

## [0.2.0] - 2026-12-27 — Stage A / Gate G1: Core Unified Artificial Neuron v1
- Implemented `UnifiedNeuronV1` supporting `P0` point-neuron baseline and `K in {1, 2, 4}` dendritic compartments + soma + AIS.
- Implemented implicit Backward Euler coupled-compartment passive solver with symmetric axial coupling and controlled AdEx substepping at AIS.
- Enforced AIS-only spike initiation, exact timestamping, AIS-only reset + adaptation + refractory hold while soma and dendrites continue integrating.
- Implemented Jahr-Stevens NMDA Mg2+ block and candidate dendritic nonlinearities (`linear`, `gidon_dcaap`, `gooch_na`) plus fast-sigmoid surrogate spike.
- Implemented independent SciPy `solve_ivp` (`DOP853` / `Radau`) reference solver.

## [0.1.0] - 2026-12-27 — Gate G0: Specification, Crosswalk, and Interfaces
- Published `Unified_Artificial_Neuron_v1.0_Mathematical_Specification.md` incorporating all 11 approved implementation-readiness decisions and removing draft contradictions.
- Recorded individual dispositions for all 13 recommended clarifications (`A09`–`A21`).
- Resolved the Dalley 2026 AP-width unit discrepancy (`combined_width` and `combined_tau` stored in SI seconds; confirmed via `MS_CONVERSION_FACTOR = 1000` in Dalley's figure notebook).
- Computed exact primary reference cohort intersection: 259 acute human L2/3 IT cells across 67 donors (55 train / 12 validation donors; culture cells tabulated separately).
- Published `UAN_V1_PARAMETER_PROVENANCE.json` preserving the open Eyal et al. 2016 vs. Gooch et al. 2022 `C_m` disagreement and SST/VIP evidence-limited placeholders.
- Established canonical repository structure, canonical unit config (`mV, ms, nS, pF, pA`), CI workflow, hygiene checks, and benchmark scaffolds.

## [v0.6.0] - 2026-12-27
### Added
- **Standardized 20-Field Scientific Results Ledger** (`src/unified_neuron_synapse/validation/ledger.py`, `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl`, `docs/validation/SCIENTIFIC_RESULTS_LEDGER.md`) logging all 19 Gate A and Gate B experimental records symmetrically (positive, negative, and null outcomes).
- **Backward-compatible LIF baseline mode** (`NeuronConfig.spike_mode = "lif"`) on canonical `UnifiedNeuronV1` for apples-to-apples point-neuron comparison.
- **Gate A — Human Biological Correspondence** (`scripts/run_gate_a_correspondence.py`, `docs/validation/GATE_A_BIOLOGICAL_CORRESPONDENCE_REPORT.md/.json`, `configs/parameter_profiles/human_acute_l23_it_gate_a_v0.6.0.json`): 5-fold donor-grouped CV strictly inside the 55 training donors (207 cells) and a single-shot evaluation on the 12 untouched test donors (52 cells, `donor_overlap_count = 0`). `P0_AdEx` led single-shot passive-anchored correspondence (`f-I MAE = 5.062 Hz`, `Adapt Mean MAE = 0.0589` vs `P0_LIF` `0.1412`); `K2_Compartmental_AdEx` achieved the lowest subtype-prior f-I MAE (`5.134 Hz`) while exhibiting AIS under-firing on passive-anchored sweeps (logged for refinement). Raw DANDI:002018 NWB voltage traces are not locally downloaded (`not_measured_no_local_nwb`); Eyal vs. Gooch specific `C_m` remains explicitly open.
- **Gate B — Four End-to-End Learning Demonstrations** (`scripts/run_gate_b_learning.py`, `docs/validation/GATE_B_LEARNING_DEMONSTRATIONS_REPORT.md/.json`): multi-seed (`[101, 202, 303]`) comparison of `UAN_Fixed`, `UAN_STP_Only`, `UAN_ThreeFactor_STDP`, and matched PyTorch MLP/GRU baselines across Paired Association (B1), Delayed Association with 50 ms silent gap (B2), Sequence Discrimination with identical spike counts (B3), and Sequential Two-Task Learning with zero replay (B4). Teaching signal `delta` is strictly separate from `OP-4a` (`ach_nicotinic = 0.0`, `mglur_group1 = 0.0`). `UAN_ThreeFactor_STDP` learned B1 (`0.767`), bridged the 50 ms delay in B2 (`0.833` vs online GRU `0.500`), retained Task 1 with zero forgetting in B4 (`0.767 -> 0.767`, `T2 = 0.633`), and failed B3 sequence order (`0.500` vs GRU `1.000`), revealing that `ThreeFactorSTDP` currently timestamps presynaptic spikes at soma emission rather than delayed synaptic arrival.
- Automated `v0.6.0` validation tests in `tests/integration/test_v060_ledger_and_gates.py`.


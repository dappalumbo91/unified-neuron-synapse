# Changelog

All notable changes to the Unified Neuron-Synapse Architecture are documented in this file.

## [Unreleased]

### Preflight & Errata (Pre-v0.7.0)
- Added `docs/validation/ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md` reconciling the `v0.6.1` B3 prose seed-ID conflation (`101, 202, 303` vs `[101..110]`) against the exact per-seed JSON records without modifying the preserved `v0.6.1` tag, release, or manifest.
- Captured `docs/validation/V0_7_0_PREFLIGHT_SNAPSHOT.json` recording pre-campaign `HEAD` (`2ce8ffbe0082070e8df5472c11caf70452f44891`), frozen protocol checksum, 27-line ledger immutability hash, and calibrated `K2` profile checksum.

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


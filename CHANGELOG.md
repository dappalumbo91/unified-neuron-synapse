# Changelog

All notable changes to the Unified Neuron-Synapse Architecture are documented in this file.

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

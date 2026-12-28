# Changelog

All notable changes to the Unified Neuron-Synapse Architecture are documented in this file.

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

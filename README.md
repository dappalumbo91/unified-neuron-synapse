# Unified Neuron-Synapse Architecture (`unified-neuron-synapse`)

**Status:** Active development (`v0.7.0` — Frozen seven-capability benchmark campaign completed: 2 Retain, 2 Refine, 3 Reject).

> **Scientific Honesty Statement:** This mathematical architecture is under active development. Biological fidelity and any AI performance advantages over conventional neural networks (MLPs, point-neuron networks, GRUs, 1D-CNNs) remain **experimental questions** to be settled strictly by controlled, reproducible measurements. No performance superiority or biological equivalence is claimed prior to verified test and benchmark results.

## Project Objective

Build a reusable, mathematically verified **Unified Artificial Neuron v1** and **Dynamic Synapse v1** grounded in human cortical microcircuit measurements (H01, Dalley 2026, Berg 2021, Peng 2024, Planert 2025, Wilbers 2023), and test whether their compartmental, conductance-based, and dynamic synaptic mechanisms provide measurable computational advantages over simpler baselines.

## Canonical Repositories

- **Source Code (Canonical):** `https://github.com/dappalumbo91/unified-neuron-synapse`
- **Model Artifacts & Manifests:** `https://huggingface.co/dappalumbo91/unified-neuron-synapse`

## Repository Layout

- `docs/mathematical_specifications/` — Amended v1.0 Mathematical Specification and parameter provenance.
- `docs/decisions/` — Implementation-readiness decisions (`v1.0`) and 13 clarification dispositions (`A09`–`A21`).
- `docs/biological_research/` — Reference cohort crosswalk and AP-width unit resolution (no raw human recordings are distributed).
- `docs/validation/` — Numerical solver protocols and 19-test stress-suite reports.
- `src/unified_neuron_synapse/` — Modular implementation (`neuron/`, `synapse/`, `compartments/`, `plasticity/`, `modulation/`, `network/`).
- `tests/` — Unit, 19-test numerical stress suite, and integration tests.
- `benchmarks/` — Seven controlled capability benchmark harnesses.
- `configs/`, `examples/`, `scripts/`, `manifests/` — Configs, demos, hygiene/manifest scripts, and SHA-256 release manifests.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

## Research-Data Safeguards

This repository never distributes raw human electrophysiological recordings, restricted datasets, credentials, or local filesystem paths. All human datasets are referenced by persistent identifiers (GitHub commit SHAs, DANDI IDs, DOIs, licenses, and SHA-256 checksums).

## License

Apache License 2.0 (see `LICENSE`).

## v0.6.0 Validation Status (Gate A, Gate B & Scientific Results Ledger)

- **Scientific Results Ledger:** 19 standardized 20-field records logged in `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` and summarized in `docs/validation/SCIENTIFIC_RESULTS_LEDGER.md`.
- **Gate A (Human Biological Correspondence):** Evaluated on the 259-cell / 67-donor acute human L2/3 IT cohort (5-fold donor-grouped CV inside 55 training donors; single-shot test on 12 untouched donors). See `docs/validation/GATE_A_BIOLOGICAL_CORRESPONDENCE_REPORT.md`. Raw DANDI:002018 NWB voltage traces remain pending; Eyal vs. Gooch `C_m` remains open.
- **Gate B (End-to-End Learning Demonstrations):** Multi-seed (`[101, 202, 303]`) evaluation across B1–B4 with teaching signal `delta` strictly separated from `OP-4a`. See `docs/validation/GATE_B_LEARNING_DEMONSTRATIONS_REPORT.md`. Biological fidelity and AI performance advantages remain experimental questions under active investigation.

## v0.6.1 Correction & Protocol-Freeze Status

- **Delayed-Arrival STDP Timing (Task 1):** `ThreeFactorSTDP` now timestamps presynaptic pairing at `t_arrival = t_emit + delay_ms` (applied once via `DynamicSynapseV1.last_arrived_events`) while preserving STP `(u, x)` release and weight capture at `t_emit` (`tests/synapse/test_v061_stdp_timing.py`, 6 tests). See `docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.md`.
- **Train-Only K2 Calibration & Dendritic Selectivity (Task 2):** K2 AIS under-firing diagnosed and recalibrated strictly inside the 55 training donors (`configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json`; `P0_AdEx` remains the somatic current-clamp reference). Spatially segregated dendritic tests confirm `K2` resolves branch-specific `GABA_A` shunting (`+10.051 mV`) where `P0_AdEx` is structurally blind (`0.000 mV`). See `docs/validation/GATE_A_K2_CALIBRATION_v0.6.1.md`.
- **B4 Interference Audit (Task 3):** Audited `v0.6.0` B4 shortcut channels and ran 10-seed reversal-interference follow-up (`shared_synapses_fraction = 1.0`); no continual-learning advantage is claimed (`UAN_ThreeFactor_STDP` exhibited plasticity-rigidity deadlock with `Acc_T2 = 0.295`).
- **Profiling & Frozen `v0.7.0` Protocol (Task 4):** Same-CPU batching (`B=256`) delivers `67.1x-74.7x` speedup over scalar `MicrocircuitNetworkV1`. The 7-capability benchmark protocol is frozen in `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md`.
- **Scientific Results Ledger:** 27 total records (19 immutable `v0.6.0` + 8 appended `v0.6.1`) in `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl`.

## v0.7.0 Seven-Capability Campaign Status

- **Frozen Protocol & Preflight:** Executed `docs/validation/V0_7_0_BENCHMARK_PROTOCOL.md` across 10 deterministic seeds `[101..110]` with zero protocol amendments after reconciling `v0.6.1` B3 seed provenance (`docs/validation/ERRATUM_v0.6.1_B3_SEED_PROVENANCE.md`, commit `defa4730`) and preserving `v0.6.1` untouched.
- **Outcome Tally (`docs/validation/V0_7_0_CAMPAIGN_REPORT.md`):**
  - **`Retain` (2):** Capability 1 (Signal Integration: `K2_v061_Calibrated` `1.000` vs `P0_AdEx` `0.493`, `+26.927 mV` branch selectivity — reported separately from human somatic current-clamp CV) and Capability 2 (Selective Processing: `UAN_VIP_SST_Pyr_Modulated` `0.927` vs unmodulated `0.773`, `+10.912 dB` SNR gain).
  - **`Refine` (2):** Capability 5 (Associative Learning: `0.772` @ 50ms, `0.693` @ 100ms) and Capability 6 (Generalization: `0.734` OOD, gap `0.032`).
  - **`Reject` (3):** Capability 3 (Temporal Learning: silent-output deadlock on 9/10 seeds; homeostasis `0/10 > 0.75`), Capability 4 (Adaptation: STP+AdEx collapse to `0.500`), and Capability 7 (Stability: plasticity-rigidity deadlock failed `Acc_T2 >= 0.70` in both partial conflict `0.540` and full reversal `0.250`).
- **Scientific Results Ledger:** 35 total records (19 immutable `v0.6.0` + 8 immutable `v0.6.1` + 8 appended `v0.7.0`) in `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl`.

## v0.7.1 Staged Remediation Status

- **Frozen Protocol & Immutability:** Executed `docs/validation/V0_7_1_REMEDIATION_PROTOCOL.md` (Option E staged remediation) while keeping `v0.7.0` (`a2fdfca24f71f99507a3700f7a8cc1683e2739ad`) and ledger lines 1–35 byte-identical (`docs/validation/V0_7_1_REMEDIATION_REPORT.md`).
- **WP1 (Retained Capabilities Validated):** Cap 1 `K2_v061_Calibrated` (`1.000 ± 0.000`, `10p`) outperformed genuinely parameter-matched `ParamMatched_MLP_10p` (`0.779`) and `ParamMatched_MLP_11p` (`0.762`); Cap 2 `2×2` ablation isolated `OP4b` disinhibition (`+0.178`, `p = 1.09e-6`) + `OP4a × OP4b` interaction (`+0.050`, `p = 6.14e-3`) reaching `0.977` combined.
- **WP2 & WP3 (Failed Mechanisms Remediated):** STDP `A5_Combined_A1_A3` (bounded `|dw|` + subthreshold eligibility) resolved silent-output deadlock (`0.919` ID / `0.908` OOD, `10/10` seeds `> 0.75`); `UAN_STP_AdEx` passed the predeclared Weber-Fechner adaptation benchmark (`0.989` pre-shift, `1.000` steady-state, `0.028` cumulative error, `10/10` seeds recovered in `28.0 ms`).
- **WP4 (CUDA Profiling & Synchronized GPU Energy):** Branchless Schur-complement `step_fast()` + `CUDAGraph` cut syncs `5,102 -> 2`, reaching `254,401` nsteps/s long-window (`380,307` profiled, `1.24x` faster than 4-thread CPU) and reducing net RTX 5070 GPU energy `6.59x` (`18.69 J/1M nsteps`), while preserving the `198.4x` gap vs cuDNN `Conv_GRU` (`0.233 J/1M`) and keeping CPU energy unmeasured (`null`).
- **Scientific Results Ledger:** 40 total records (19 `v0.6.0` + 8 `v0.6.1` + 8 `v0.7.0` + 5 appended `v0.7.1`) in `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl`.

## v0.7.2 Pre-v0.8.0 Validation Status

- **Frozen Protocol & Immutability:** Executed `docs/validation/V0_7_2_VALIDATION_PROTOCOL.md` while keeping `v0.7.1` (`ae1e911b65a3313bd5c0a85dc10721c4823cc816`) and ledger lines 1–40 byte-identical (`docs/validation/V0_7_2_VALIDATION_REPORT.md`).
- **WP1 Precision:** `CUDA float64` passed all gates; `float32` failed only the weight-bound discrepancy gate (rate `0.0559375`) and showed AdEx reset spike-time shifts, so `mixed_precision_required = true` and online plasticity stays in `float64`.
- **WP2 Regression:** Cap 3 `A5` (`0.91625` ID / `0.8925` OOD, `8/10`) and Cap 4 `UAN_STP_AdEx` (`0.99833` steady-state, `10/10`) remain **Retained** on fresh streams.
- **WP3 Retest:** Cap 5 **Retain** (`0.9517` @ 50 ms, `0.9467` @ 100 ms); Cap 6 **Refine** (OOD `0.8539`, gap `0.0644` vs `0.0278`); Cap 7 **Refine** (`partial_conflict` T2 `0.6200`; `full_reversal` forgetting `0.5900`).
- **WP4 Design:** `docs/architecture/V0_8_0_INTEGRATED_ARCHITECTURE_DESIGN.md` (design only; no `v0.8.0` implementation).
- **Scientific Results Ledger:** 46 total records (40 through `v0.7.1` + 6 appended `v0.7.2`) in `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl`.

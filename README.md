# Unified Neuron-Synapse Architecture (`unified-neuron-synapse`)

**Status:** Active development (`v0.6.0` — Mathematical specification, empirical crosswalk, and interface scaffolding).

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

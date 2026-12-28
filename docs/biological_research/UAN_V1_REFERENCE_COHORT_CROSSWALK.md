# Unified Artificial Neuron v1.0 — Primary Reference Cohort Crosswalk & AP-Width Unit Resolution

**Primary Source Dataset:** Allen Institute `human_patchseq_excitatory` (Dalley et al., 2026)
**Pinned Source Commit:** `a80766e28a480cd151761df6d50de6663987419d`
**`human_metadata.csv` SHA-256:** `fdfa04b34b33cc405624e95d2e8d9ecf01f48e872008bcb9f9a983b201ccaae8`
**Secondary Cross-Check Dataset:** Allen Institute `patchseq_human_L23` (Berg et al., 2021), commit `3daf9f0803ea0c220a040ea523f23af5f93c56ac`, `human_IVSCC_excitatory_L23_consolidated_0131.csv` SHA-256 `2feaea2b37326ccc1472b13ba63fb61a276b2d2b8da4bf5bd4dace28f9bd24f4`.

## 1. Resolution of the Action-Potential-Width Unit Discrepancy

- In `data/human/electrophysiology/features/20260807/ephys_features.csv`, `combined_width` (median `0.000940`) and `combined_tau` (median `0.019558`) are stored in **SI seconds (`s`)**, matching IPFX/NWB quantity metadata.
- `data/formatting_dicts/ephys_feature_rename.csv` maps `combined_width -> AP width (ms)` as a display header prior to unit conversion.
- Confirmed directly in Dalley et al.'s figure notebook (`code/figures/0_human_excitatory_figures.ipynb`):
  - `cell[1]`: `MS_CONVERSION_FACTOR = 1000`
  - `cell[11]`: `ephys_sorted_clean_data['AP width (ms)'] = ephys_sorted_clean_data['AP width (ms)'] * MS_CONVERSION_FACTOR  # Convert to ms`
- Canonical conversion: multiply stored `combined_width` and `combined_tau` by `1000.0` (median AP width = **`0.940 ms`**, median $\tau_m$ = **`19.558 ms`**).

## 2. Exact Primary Reference Cohort Intersection (Acute Human L2/3 IT)

| Gate | Criterion | Cells | Unique Donors |
|---|---|---:|---:|
| 0 | All Dalley 2026 human Patch-seq records | 1,527 | 351 |
| 1 | Acute preparation (`paradigm == 'acute'`) $\cap$ `L2/3 IT` molecular identity | 627 | 234 |
| 2 | $\cap$ Valid electrophysiology QC (`Electrophysiology == True`) | 370 | 110 |
| 3 | $\cap$ Present in `ephys_features.csv` with all 5 core features non-null | 355 | 103 |
| **4 (Primary Pool)** | $\cap$ Long-square f-I stimulus recordings ($\ge 3$ sweeps in `ephys_fi_curve_data.csv`) | **259** | **67** |

- All 259 Gate-4 cells pass `seuratQCpass == True` (`259/259`) and are from site `IVSCC`.
- **Culture L2/3 IT (tabulated separately, excluded from primary pool):** 62 total $\to$ 43 Ephys==True $\to$ 43 core features $\to$ 12 with long-square f-I (7 donors).
- **Subtypes (Gate 4):** `L2 IT` = 180, `L3 IT` = 79; clusters: `L2/3 IT_1` (83), `L2/3 IT_6` (64), `L2/3 IT_2` (31), `L2/3 IT_5` (28), `L2/3 IT_13` (14), `L2/3 IT_12` (14), `L2/3 IT_10` (13), `L2/3 IT_3` (8), `L2/3 IT_8` (2), `L2/3 IT_7` (2).
- **Donor-grouped split:** Train = 55 donors (207 cells, 79.9%); Validation = 12 held-out donors (52 cells, 20.1%).

## 3. Measured Summary Statistics (Gate 4, N=259, Canonical Units)

| Feature | Unit | Median | IQR [25%, 75%] |
|---|---|---:|---:|
| Resting potential | `mV` | -71.014 | [-75.399, -66.626] |
| Input resistance | `MOhm` | 103.123 | [76.036, 132.022] |
| Membrane time constant | `ms` | 19.558 | [16.161, 25.789] |
| Derived $g_{L,\text{eff}} = 1000 / R_{\text{in}}$ | `nS` | 9.697 | [7.575, 13.152] |
| Derived $C_{\text{eff}} = \tau_m g_{L,\text{eff}}$ | `pF` | 203.243 | [153.162, 260.840] |
| AP threshold | `mV` | -38.250 | [-41.500, -34.691] |
| AP peak ($n=258$) | `mV` | 46.694 | [41.180, 51.055] |
| Fast trough | `mV` | -49.969 | [-53.316, -46.938] |
| AP width | `ms` | 0.940 | [0.880, 1.040] |
| Sag ratio | ratio | 0.052 | [0.026, 0.106] |

> **Open Disagreement:** $C_{\text{eff}}$ is an effective lumped capacitance from $\tau_m = R_m C_m$ and does **not** resolve the Eyal et al. (2016) vs. Gooch et al. (2022) specific $C_m$ disagreement.

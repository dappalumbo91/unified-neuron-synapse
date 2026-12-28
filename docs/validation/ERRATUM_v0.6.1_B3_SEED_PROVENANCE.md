# Erratum: v0.6.1 B3 Seed-Provenance Reconciliation

**Applies to:** `docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.md` (line 35) in preserved release `v0.6.1` (`2ce8ffbe0082070e8df5472c11caf70452f44891`).  
**Preservation guarantee:** The `v0.6.1` git tag, commit, GitHub release, `manifests/RELEASE_v0.6.1_SHA256.json`, and lines 1-27 of `manifests/SCIENTIFIC_RESULTS_LEDGER.jsonl` are **unchanged**. This erratum is recorded in a separate pre-campaign commit on `main` prior to executing `v0.7.0`.

---

## 1. Exact Prose Discrepancy Identified

Line 35 of `docs/validation/GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.md` stated:

> *"The remaining 7/10 seeds (including `101, 202, 303`) stayed at `0.500` due to silent-output / initial-symmetry deadlock"*

**Correction:** Seeds `202` and `303` are **not** members of the expanded 10-seed set `[101..110]`. They belong exclusively to the historical 3-seed set `[101, 202, 303]` (with seed `101` shared between both sets).

- **Expanded 10-seed set (`SEEDS_10 = [101..110]`):**
  - **3 learned seeds:** `104` (`1.000` orig / `1.000` fresh), `105` (`0.900` orig / `0.700` fresh), `110` (`0.900` orig / `0.967` fresh).
  - **7 failed seeds (at `0.500`):** **`101, 102, 103, 106, 107, 108, 109`** (all `0.500` orig / `0.500` fresh).
- **Historical 3-seed set (`SEEDS_3 = [101, 202, 303]`):**
  - **0 learned seeds; 3 failed seeds:** **`101, 202, 303`** (all `0.500` orig / `0.500` fresh).
- **Union evaluated in `scripts/run_v061_b3_and_b4_audit.py` (`SEEDS_ALL`, 12 unique seed IDs):** 3 learned (`104, 105, 110`) and 9 at `0.500` (`101, 102, 103, 106, 107, 108, 109, 202, 303`).
- **Numerical integrity:** All summary statistics in `GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json` and the report table were computed strictly over their labeled subsets (`SEEDS_3` and `SEEDS_10` respectively); no numbers were miscalculated or invented.

---

## 2. Fresh Held-Out Trial Instances vs. Reused Seed IDs

In `scripts/run_v061_b3_and_b4_audit.py`, for each seed ID `s` in `SEEDS_ALL`:
- **Training split (40 trials):** `gen_sequence_trials(np.random.default_rng(s + 1000), 40)`
- **Original test split (20 trials):** `gen_sequence_trials(np.random.default_rng(s + 2000), 20)`
- **Fresh held-out test split (30 trials):** `gen_fresh_sequence_trials(np.random.default_rng(s + 10000), 30)` -- newly drawn trial instances with shifted sequence onset (`U[-1.5, +2.0] ms`) and spike jitter (`U[-1.2, +1.2] ms`), evaluated on the **same trained model instance** for seed ID `s`.

Thus, "fresh held-out" refers to **fresh out-of-sample trial instances** (generated from a disjoint RNG stream `s + 10000` with shifted onset), **not** a disjoint set of model training seed IDs. Seed ID `101` is reused across `SEEDS_3` and `SEEDS_10`; historical `v0.6.0` results (`[101, 202, 303]`, `0.500 +/- 0.000`) remain preserved separately.

---

## 3. Exact Per-Seed Source Records (`GATE_B_TIMING_AND_INTERFERENCE_AUDIT_v0.6.1.json`)

### 3A. Historical 3-Seed Set (`[101, 202, 303]`)

| Condition | Seed 101 (orig / fresh) | Seed 202 (orig / fresh) | Seed 303 (orig / fresh) | 3-Seed Mean +/- SD (orig) | 3-Seed Mean +/- SD (fresh) |
|---|---|---|---|---:|---:|
| `UAN_Fixed` | `0.600 / 0.600` | `0.600 / 0.567` | `0.300 / 0.300` | `0.500 +/- 0.173` | `0.489 +/- 0.164` |
| `UAN_STP_Only` | `0.650 / 0.567` | `0.550 / 0.767` | `0.800 / 0.767` | `0.667 +/- 0.126` | `0.700 +/- 0.115` |
| `UAN_ThreeFactor_STDP` | `0.500 / 0.500` | `0.500 / 0.500` | `0.500 / 0.500` | `0.500 +/- 0.000` | `0.500 +/- 0.000` |
| `ParamMatched_Linear_8p` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 +/- 0.000` | `1.000 +/- 0.000` |
| `Conventional_GRU_194p` | `1.000 / 1.000` | `1.000 / 1.000` | `0.500 / 0.500` | `0.833 +/- 0.289` | `0.833 +/- 0.289` |

### 3B. Expanded 10-Seed Set (`[101..110]`)

| Seed | `UAN_Fixed` (orig/fresh) | `UAN_STP_Only` (orig/fresh) | `UAN_ThreeFactor_STDP` (orig/fresh) | `ParamMatched_Linear_8p` (orig/fresh) | `Conventional_GRU_194p` (orig/fresh) |
|---:|---|---|---|---|---|
| **101** | `0.600 / 0.600` | `0.650 / 0.567` | `0.500 / 0.500` | `1.000 / 1.000` | `1.000 / 1.000` |
| **102** | `0.550 / 0.400` | `0.700 / 0.700` | `0.500 / 0.500` | `1.000 / 1.000` | `1.000 / 1.000` |
| **103** | `0.250 / 0.400` | `0.250 / 0.567` | `0.500 / 0.500` | `1.000 / 1.000` | `0.500 / 0.500` |
| **104** | `0.750 / 0.633` | `0.550 / 0.500` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` |
| **105** | `0.450 / 0.433` | `0.350 / 0.500` | `0.900 / 0.700` | `1.000 / 1.000` | `0.500 / 0.500` |
| **106** | `0.500 / 0.467` | `0.450 / 0.567` | `0.500 / 0.500` | `1.000 / 1.000` | `0.500 / 0.500` |
| **107** | `0.350 / 0.500` | `0.750 / 0.533` | `0.500 / 0.500` | `1.000 / 1.000` | `1.000 / 1.000` |
| **108** | `0.550 / 0.433` | `0.450 / 0.467` | `0.500 / 0.500` | `1.000 / 1.000` | `0.500 / 0.500` |
| **109** | `0.250 / 0.400` | `0.850 / 0.767` | `0.500 / 0.500` | `1.000 / 1.000` | `0.500 / 0.500` |
| **110** | `0.650 / 0.633` | `0.550 / 0.400` | `0.900 / 0.967` | `1.000 / 1.000` | `0.500 / 0.500` |

### 3C. 10-Seed Summary Verification (`[101..110]`)

| Condition | Params | 10-Seed Orig Mean +/- SD | 10-Seed Fresh Mean +/- SD |
|---|---:|---:|---:|
| `UAN_Fixed` | 8 | `0.490 +/- 0.166` | `0.490 +/- 0.097` |
| `UAN_STP_Only` | 8 | `0.555 +/- 0.186` | `0.557 +/- 0.108` |
| `UAN_ThreeFactor_STDP` | 8 | `0.630 +/- 0.211` | `0.617 +/- 0.203` |
| `ParamMatched_Linear_8p` | 8 | `1.000 +/- 0.000` | `1.000 +/- 0.000` |
| `Conventional_GRU_194p` | 194 | `0.700 +/- 0.258` | `0.700 +/- 0.258` |

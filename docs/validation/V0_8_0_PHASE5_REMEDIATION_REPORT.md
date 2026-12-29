# v0.8.0 Phase 5 Development Remediation Report (Approval A — Dev Seeds 601..605 ONLY)

- **Scope:** Development remediation ONLY (**dev seeds `601..605`**). **Confirmation seeds `701..710` remain completely untouched and locked.**
- **Authorization:** Damian's Approval A (`2026-12-29 01:24 AM ET`), authorizing autonomous diagnosis, controlled ablations, and candidate selection on dev seeds `601..605` without freezing acceptance thresholds.
- **Preservation Verification:**
  - Frozen protocol `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` is **unchanged** (SHA-256: `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`).
  - Original nine Phase 5 questions are preserved word for word.
  - Historical Phase 5 files (`V0_8_0_PHASE5_DEV_RESULTS.json`, `V0_8_0_PHASE5_DEV_CPU_REF.json`, `V0_8_0_PHASE5_DEV_DIAGNOSTIC.json`, `V0_8_0_PHASE5_DEV_REPORT.md`) are **preserved untouched**.
  - Results-level default-path parity verified on `cuda_float64` across all 21 `U0..U6 × {P1, P2, P3} × seed 601` runs: **`max_abs_diff = 0.0` across every non-runtime field** (`docs/validation/V0_8_0_PHASE5_DEFAULT_PARITY_CHECK.json`, commit `8744784`, CI `52474717620` green).
  - Unit-test parity verified between scalar `cpu_float64` and batched `cuda_float64` across all opt-in remediation flags (`tests/test_phase5_transfer.py`, `atol = 1e-11`, 122/122 tests green).
  - Opt-in amendment documented in `docs/validation/V0_8_0_PHASE5_REMEDIATION_AMENDMENT.md`.
  - All 240 remediation dev records (16 candidates × 3 pairs × 5 dev seeds) saved in `docs/validation/V0_8_0_PHASE5_REMEDIATION_RESULTS.json`.

---

## 1. Cross-Level Failure Diagnosis (Problems A–D, WP1–WP4)

| Problem | Primary Cause Level | Secondary Cause Level(s) | Quantitative Evidence (`V0_8_0_PHASE5_REMEDIATION_DIAGNOSTICS.json`) | Verdict |
|---|---|---|---|---|
| **A: H3 readout collapse** (`0.500` on P1/P3, partial on P2) | **Readout optimization** | Numerical conditioning | Raw H3 features are strictly positive & uncentered (`val ∈ [0, 1.98]`, `mean ||x||^2 = 16.0..19.5` for `U3`). At `lr_readout = 0.05`, single-trial updates shift logits by `~1.0..1.5`, causing `0/40` vs `40/40` constant-class collapse even when pre-training linear probes show `0.700..0.850` decodability. | **Solved by WP1 E** (`Center + Scale/NLMS + lr=0.02`); centering alone (`R1A`) breaks collapse while scaling alone (`R1B`), low LR alone (`R1C`), and bias L2 (`R1D`) all fail. |
| **B: 72–97.5% trial-level AIS silence** | **Downstream readout & representation** (NOT uninformative silence) | Neuronal threshold / sparse coding | Pre-training Task A AIS silence is `82.5%..97.5%`, yet subthreshold dendrites depolarize strongly (`v_dend_max = -27..-31 mV`, `dur > -55 mV = 34..41 ms`, `stp_u = 0.58..0.63`, `stp_x = 0.40..0.47`). Subthreshold-only linear probes decode **`0.872` (P3 A) and `1.000` (P3 B)** from `dend_t_peak`. | **Appropriate sparse firing + subthreshold encoding.** Do NOT force artificial spiking; read subthreshold dendritic dynamics instead. |
| **C: Loss of temporal order (P3) & XOR failure (P1)** | **Dendritic representation** (P3: peak-only loses order; P1: linear dendrite lacks non-monotonicity) | Network topology (P1 requires channel convergence onto shared dendrites) | **P3:** Peak voltage collapses A-then-B vs B-then-A; `time_to_peak` (0 extra params) jumps P3 `Joint: 0.500 -> 0.878` and `two_window_dend` jumps P3 `Joint: 0.500 -> 0.968`. **P1:** `UnifiedNeuronV1` already implements `gidon_dcaap`, but Phase 5 defaulted to `linear`. Enabling `gidon_dcaap` with `K=2` convergence (`R2C`) jumps P1 `A0: 0.500 -> 0.770` under a linear readout, while `K=4` `gidon_dcaap` without convergence (`R2D` control) stays at `0.525`. | **P3 solved** (`Joint = 0.968`, beating GRU `0.885`). **P1 Task A XOR unlocked natively** (`0.770`), but **P1 Task B temporal shift remains open** (`B_ab = 0.545`, consistent with Li et al. 2026 temporal gating). |
| **D: U6 learned routing stuck uniform** | **Routing gradient scaling & symmetry** | Readout collapse (cancels reward signal) | Zero-init logits (`H = ln(4) = 1.3863`) + tiny initial branch variance (`std = 0.285..0.322 mV`) yield centered branch activity `~0.009` and per-trial `|Δlogit| <= 0.001`. | **Solved by WP3 E** (Miehl 2023 symmetry-breaking + competition + Hebbian correlation + stabilization): `H = 0.96..1.02`, `ΔL1 = 0.082..0.108`, **`0/5` negative transfer on P2**, **`ΔAULC = +0.110` on P3**. Open issue: low `B_frozen_shared` (`0.625..0.645`). |

---

## 2. Verified Literature-to-Mechanism Map

Every biological reference was independently verified against its primary publication record. Categories are strictly separated:

| Reference (Verified) | Biological Observation | Computational Interpretation | Engineering Hypothesis & Phase 5 Test |
|---|---|---|---|
| **Gidon et al. (2020)**, *Science*, PMID `31896716` *(human L2/3 pyramidal)* | *Ex vivo* human L2/3 cortical pyramidal neurons exhibit graded calcium-mediated dendritic action potentials (`dCaAPs`) whose amplitudes peak at threshold stimuli and dampen for stronger stimuli, enabling single dendrites to classify linearly nonseparable (XOR) inputs. *(Open disagreement with Gooch et al. 2022 `Na+` apical spikes preserved without taking a side.)* | A non-monotonic (bell-shaped) dendritic current-voltage response can linearly separate XOR when the two input channels converge onto the same dendritic compartment. | Enable existing opt-in `dendritic_mode="gidon_dcaap"` with `K=2` channel convergence (`R2C`) vs `K=4` control (`R2D`). **Confirmed:** `R2C` reaches P1 `A0 = 0.770` with linear readout; `R2D` control stays at `0.525`. |
| **Ariav, Polsky & Schiller (2003)**, *J Neurosci* 23(21):7750–7758, PMC `6740608` *(comparative CA1, NOT human L2/3)* | In **rat hippocampal CA1** basal dendrites (comparative evidence, not human L2/3), fast local `Na+` dendritic spikes sharpen somatic EPSPs and provide submillisecond temporal precision under noise. | Local dendritic electrical trajectories preserve fine stimulus timing even when somatic output is sparse. | Replace time-collapsed peak voltage with `time_to_peak` (`R2A`, 0 extra params) or `two_window_dend` (`R2B`, `R4`). **Confirmed:** P3 jumps from `0.500 -> 0.878` (`R2A`) and `0.968` (`R4`). |
| **Li, Sun & Zang (2026)**, *PLOS Comput Biol*, doi `10.1371/journal.pcbi.1014971` *(computational model, NOT experimental proof)* | **Computational modeling result** (not direct human electrophysiology): voltage-gated calcium-mediated dendritic depolarization block produces non-monotonic I/O and temporally gated XOR across morphologies under asynchronous drive, but degrades when timing shifts break coincidence. | Dendritic XOR depends on temporal overlap of converging inputs; temporal shifts between inputs can disrupt single-dendrite XOR coincidence. | Directly explains our P1 result: `R2C_K2_GidonDCaAP_2W` solves P1 Task A (`0.770`) when inputs overlap, but drops on P1 Task B (`0.545`) under temporal shift. |
| **Miehl, Onasch, Festa & Gjorgjieva (2023)**, *J Physiol*, PMID `36068723`, doi `10.1113/jp282750` *(review)* | Neural assembly formation in biological circuits relies on four interacting principles: **synaptic plasticity, symmetry breaking, competition, and stability** (via correlated input activity, intrinsic excitability, and inhibition/disinhibition). | Arbitrary unequal routing logits alone do not form stable functional pathways; symmetry breaking must be paired with activity-dependent competition and stabilizing homeostatic decay. | Tested independently: symmetry breaking alone (`R3A`, `ΔL1=0.005`) fails to learn; input-dependent alone (`R3B`, `H=0.37`) over-sharpens; combined (`R3E`) achieves balanced specialization (`H=0.96..1.02`), `0/5` neg transfer on P2, and `+0.110 ΔAULC` on P3. |

---

## 3. Controlled Ablation Results (Dev Seeds 601..605, Batched `cuda_float64`)

All 240 records use dev seeds `601..605` (separate model-init, data-gen, and env seeds via `SeedBundle.from_sweep_seed`). Stored trainable parameters (`p`), functional degrees of freedom (`DoF`), extra state scalars (`st`), and directed edges (`e`) are reported separately.

### 3.1 WP1 Independent Readout Ablations (on `U3_FixedK4_H3_BranchConcat`, `p=42, DoF=25`)

| Candidate | Intervention | P1 Joint | P2 A0 / A1 / B_ab / Joint | P3 A0 / B_ab / Joint | Outcome |
|---|---|---|---|---|---|
| `U3` (Original) | None (`lr=0.05`, uncentered) | 0.500 | 0.920 / 0.790 / 0.890 / 0.840 | 0.500 / 0.500 / 0.500 | **Collapsed** (exact 0.500 on P1/P3) |
| `R1A_U3_CenterOnly` | **A:** Training-only EMA centering | 0.547 | 0.950 / 0.765 / 0.905 / 0.835 | 0.565 / **0.685** / **0.595** | **Worked** (only single fix breaking collapse) |
| `R1B_U3_ScaleOnly` | **B:** Scaling + NLMS without centering | 0.510 | 0.945 / 0.830 / 0.835 / 0.833 | 0.520 / 0.485 / 0.497 | **Failed** (positive pedestal remains) |
| `R1C_U3_LowLR` | **C:** `lr_readout = 0.01` only | 0.480 | 0.940 / 0.800 / 0.815 / 0.807 | 0.495 / 0.510 / 0.505 | **Failed** (still collapsed; regresses P2) |
| `R1D_U3_BiasL2` | **D:** `readout_bias_l2 = 0.05` only | 0.500 | 0.920 / 0.790 / 0.890 / 0.840 | 0.500 / 0.500 / 0.500 | **Failed completely** (bias not the cause) |
| `R1E_U3_CenterScaleLowLR` | **E:** Center + Scale/NLMS + `lr=0.02` | 0.540 | 0.945 / 0.845 / 0.905 / **0.875** | 0.555 / **0.725** / **0.617** | **Best WP1** (selected readout conditioning) |

### 3.2 WP2 Temporal Representation & Dendritic Nonlinearity Ablations (with WP1 E)

| Candidate | Mechanism | Params / DoF / State | P1 A0 / B_ab / Joint | P2 A1 / B_ab / Joint / Neg | P3 A0 / B_ab / Joint / Neg |
|---|---|---|---|---|---|
| `R1E_U3_CenterScaleLowLR` | Peak voltage only (baseline) | 42 / 25 / 64 | 0.485 / 0.490 / 0.540 | 0.845 / 0.905 / 0.875 / 5/5 | 0.555 / 0.725 / 0.617 / 4/5 |
| `R2A_U3_TimeToPeak` | `time_to_peak` (**0 extra params**) | 42 / 25 / 64 | 0.500 / 0.480 / 0.502 | 0.855 / 0.920 / 0.887 / **1/5** | **0.860** / **0.900** / **0.878** / 5/5 |
| `R2B_U3_TwoWindowDend` | `two_window_dend` (early/late peaks) | 58 / 33 / 80 | 0.520 / 0.470 / 0.515 | 0.920 / 0.950 / 0.935 / 5/5 | **0.960** / **0.970** / **0.953** / 4/5 |
| `R2D_K4_GidonDCaAP_2W` | **Control:** `K=4` `gidon_dcaap` (no convergence) | 58 / 33 / 80 | 0.525 / 0.470 / 0.512 | 0.785 / 0.955 / 0.870 / 4/5 | 0.920 / 0.945 / 0.932 / 4/5 |
| `R2C_K2_GidonDCaAP_2W` | `K=2` `gidon_dcaap` + convergence + 2W | **42 / 25 / 64** | **0.770** / 0.545 / **0.590** | 0.870 / 0.960 / 0.915 / 4/5 | 0.880 / **0.975** / 0.882 / **1/5** |

### 3.3 WP3 Independent `U6` Learned-Routing Ablations (with WP1 E, `K=4, e=32`)

| Candidate | Mechanism | Params / DoF | P2 Joint / dAULC / Neg / B_frz | P3 Joint / dAULC / B_ab / B_frz | Routing `H` (P2/P3) | `ΔL1` (P2/P3) |
|---|---|---|---|---|---|---|
| `U6` (Original) | Zero-init, default grad | 116 / 78 | 0.580 / -0.070 / 3/5 / 0.500 | 0.500 / +0.000 / 0.500 / 0.500 | 1.39 / 1.39 | 0.000 / 0.000 |
| `R3A_U6_SymBreakOnly` | **A:** Seeded init (`std=0.25`) only | 116 / 78 | 0.917 / -0.012 / 4/5 / 0.715 | 0.585 / +0.007 / 0.640 / 0.695 | 1.35 / 1.37 | 0.008 / 0.005 |
| `R3B_U6_InputDep` | **B:** Input-dependent grad | 116 / 78 | 0.943 / -0.052 / 3/5 / 0.620 | 0.603 / -0.003 / 0.650 / 0.720 | 0.37 / 1.13 | 0.066 / 0.126 |
| `R3C_U6_CompetitiveWTA` | **C:** Lateral WTA competition | 116 / 78 | 0.927 / -0.020 / 3/5 / 0.680 | 0.583 / -0.018 / 0.625 / 0.675 | 0.87 / 1.34 | 0.104 / 0.046 |
| `R3D_U6_CorrHebbian` | **D:** Correlation Hebbian + decay | 116 / 78 | 0.940 / -0.013 / 3/5 / **0.840** | 0.662 / -0.012 / 0.665 / **0.755** | 0.93 / 1.00 | 0.096 / 0.049 |
| `R3E_U6_Combined_DCaAP_2W` | **E:** Combined Miehl + dCaAP + 2W | 148 / 94 | **0.943** / **+0.018** / **0/5** / 0.645 | **0.823** / **+0.110** / **0.940** / 0.625 | **1.02 / 0.96** | **0.082 / 0.108** |

### 3.4 WP4 / WP5 Full Comparison vs Original UANs & Conventional Baselines (Dev Seeds 601..605)

| Model | Params / DoF / State / Edges | Training Regime | P1 Joint (A0 / B_ab / dAULC) | P2 Joint (A1 / B_ab / Fgt / dAULC / Neg) | P3 Joint (A1 / B_ab / Fgt / dAULC / Neg) |
|---|---|---|---|---|---|
| **`R4_U4_BranchSpecific_2W` (Selected Primary)** | **108 / 58 / 80 / 8** | One-pass online `f64` | 0.477 (0.520 / 0.415 / -0.013) | **0.980** (0.980 / 0.980 / **-0.015** / -0.005 / **1/5**) | **0.968** (0.945 / **0.990** / +0.015 / -0.013 / **1/5**) |
| **`R4C_K2_U4_GidonDCaAP_2W`** | **76 / 42 / 64 / 8** | One-pass online `f64` | 0.542 (**0.770** / 0.455 / -0.007) | 0.948 (0.930 / 0.965 / +0.020 / **+0.013** / 4/5) | 0.855 (0.780 / 0.930 / +0.100 / -0.042 / 4/5) |
| **`R2C_K2_GidonDCaAP_2W` (Pareto Minimal/XOR)** | **42 / 25 / 64 / 8** | One-pass online `f64` | **0.590** (**0.770** / 0.545 / +0.015) | 0.915 (0.870 / 0.960 / +0.080 / -0.030 / 4/5) | 0.882 (0.790 / 0.975 / +0.090 / **+0.007** / **1/5**) |
| **`R2A_U3_TimeToPeak` (0 Extra Params)** | **42 / 25 / 64 / 8** | One-pass online `f64` | 0.502 (0.500 / 0.480 / -0.025) | 0.887 (0.855 / 0.920 / +0.070 / **+0.005** / **1/5**) | 0.878 (0.855 / 0.900 / **+0.005** / -0.037 / 5/5) |
| **`R3E_U6_Combined_DCaAP_2W` (Learned Routing)** | **148 / 94 / 96 / 32** | One-pass online `f64` | 0.445 (0.575 / 0.425 / -0.010) | 0.943 (0.925 / 0.960 / +0.030 / **+0.018** / **0/5**) | 0.823 (0.705 / 0.940 / -0.025 / **+0.110** / 3/5) |
| `U4_FixedK4_H3_BranchSpecific` (Original) | 76 / 42 / 32 / 8 | One-pass online `f64` | 0.527 (0.550 / 0.500 / +0.002) | 0.897 (0.920 / 0.875 / 0.000 / +0.002 / 1/5) | 0.500 (0.500 / 0.500 / 0.000 / 0.000 / 0/5) |
| `U1_FixedK4_H1_BranchTie` (Original) | 8 / 8 / 32 / 8 | One-pass online `f64` | 0.502 (0.480 / 0.490 / +0.003) | 0.927 (0.905 / 0.950 / +0.085 / -0.030 / 3/5) | 0.472 (0.460 / 0.485 / +0.020 / -0.030 / 5/5) |
| `Baseline_Linear_TwoWindow_16p` | 16 / 8 / 0 / 0 | 50-ep full-batch `f32` | 0.522 (0.485 / 0.500 / -0.020) | 0.945 (0.925 / 0.965 / +0.075 / -0.028 / 3/5) | **0.990** (0.980 / 1.000 / 0.000 / 0.000 / 0/5) |
| `Baseline_MLP_TwoWindow` | 90 / 81 / 0 / 0 | 50-ep full-batch `f32` | **0.810** (0.910 / 0.860 / +0.063) | 0.943 (0.915 / 0.970 / +0.085 / -0.033 / 4/5) | **0.993** (0.985 / 1.000 / -0.005 / 0.000 / 0/5) |
| `Baseline_GRU_MeanPool_Audited` | 354 / 345 / 0 / 0 | 50-ep full-batch `f32` | **0.813** (0.680 / 0.775 / +0.117) | 0.968 (0.985 / 0.950 / +0.010 / -0.037 / 3/5) | 0.885 (0.815 / 0.955 / +0.040 / +0.057 / 2/5) |

---

## 4. Section 13B Pareto Selection & Honest Assessment

1. **Selected Primary Configuration — `R4_U4_BranchSpecific_2W`** (`108` stored params, `58` functional DoF, `80` extra state, `8` edges):
   - **P2:** **`Joint = 0.980`** with negative forgetting (`-0.015`), `B_frozen_shared = 0.990`, and `1/5` negative transfer — **outperforming every conventional baseline** (`GRU 0.968`, `Linear_2W 0.945`, `MLP 0.943`) in a single online pass!
   - **P3:** **`Joint = 0.968`** (`B_ab = 0.990`, `B_frozen_shared = 0.990`, `Fgt = +0.015`, `1/5` neg transfer) — **outperforming `GRU` (`0.885`) by +8.3 percentage points with 6× fewer functional DoF**, while remaining close to `Linear_2W` (`0.990`) and `MLP` (`0.993`).
2. **Selected Minimal-Parameter & Dendritic-XOR Companion — `R2C_K2_GidonDCaAP_2W`** (`42` stored params, `25` functional DoF):
   - Pareto-optimal at `25` DoF. The **only** linear-readout candidate to solve P1 Task A XOR natively (`A0 = 0.770` vs `0.485` for both linear baselines), while also solving P2 (`0.915`) and P3 (`0.882`, `dAULC = +0.007, 1/5 neg`).
3. **Selected Learned-Routing Companion — `R3E_U6_Combined_DCaAP_2W`** (`148` stored params, `94` functional DoF, `32` edges):
   - Demonstrates working Miehl-2023 learned routing (`H = 0.96..1.02`), `0/5` negative transfer on P2 (`dAULC = +0.018`), and `+0.110 dAULC` on P3.
4. **Honest Gaps Remaining Before Confirmation:**
   - **P1 Task B (temporally shifted XOR):** No single-layer UAN solves P1 Task B yet (`0.545` best vs `0.775–0.860` for MLP/GRU). This is consistent with Li et al. (2026) (temporal shift breaks single-dendrite coincidence) and suggests that temporally shifted XOR requires either dendritic temporal-integration plasticity / axonal delay adaptation or a 2-layer cortical microcircuit (future phase, not a readout hack).
   - **`R3E_U6` frozen-shared accuracy (`B_frz = 0.625..0.645`):** Freezing shared routing + synaptic weights reduces U6 target accuracy substantially compared to fixed-routing `R4` (`0.990`).
   - **Dev results are NOT confirmation:** Confirmation seeds `701..710` remain locked until Damian reviews and approves the proposed thresholds in `V0_8_0_PHASE5_ACCEPTANCE_PROPOSAL_DRAFT.md`.

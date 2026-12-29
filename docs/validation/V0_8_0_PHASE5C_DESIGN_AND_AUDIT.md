# v0.8.0 Phase 5C — Transfer–Retention Integration: Configuration Audit, Confound Analysis & Experimental Design

**Project:** Unified Neuron–Synapse Architecture (UAN)
**Authorization:** Damian Arthur Palumbo (message `t1182u`, 2026-12-29)
**Status:** Development Phase (seeds `801–805` ONLY; confirmation seeds `901–910` LOCKED; historical seeds `701–710` read-only reference)
**Precision Policy:** Primary `cuda_float64`, sampled reference `cpu_float64` (no mixed precision)
**Preservation Guarantee:** All prior Phase 5 confirmation artifacts (`8b6daec`), original 9 questions, protocols, commits, and ledger lines `1–55` remain untouched. All new `Phase5Config` flags are opt-in and preserve default behavior bit-identically.

---

## 1. WP1 — Exact Configuration Audit: `R4_U4_BranchSpecific_2W` vs `R3E_U6_Combined_DCaAP_2W`

### 1.1 Field-by-Field Architectural Comparison

A complete field-by-field audit of `Phase5Config` and `Phase5TransferNetwork` between the Phase 5 retention reference (`R4_U4_BranchSpecific_2W`) and the Phase 5 exploratory forward-transfer candidate (`R3E_U6_Combined_DCaAP_2W`) shows that **only 5 configuration fields differ**, while readout, compartment count, synaptic plasticity, and context inference are identical:

| Component / Field | `R4_U4_BranchSpecific_2W` (U4 Ref) | `R3E_U6_Combined_DCaAP_2W` (U6 Ref) | Same / Diff |
|---|---|---|---|
| `routing_mode` | `fixed_one_per_dendrite` | `learned` | **DIFF** (8 vs 32 directed edges) |
| `dendritic_mode` | `linear` | `gidon_dcaap` | **DIFF** (linear vs nonlinear dCaAP) |
| `lr_routing` | `0.05` (unused) | `0.10` | **DIFF** |
| `routing_init_std` | `0.0` (unused) | `0.25` | **DIFF** (symmetry breaking) |
| `routing_grad_mode` | `default` (unused) | `combined` (Miehl-style WTA + Hebbian) | **DIFF** |
| `num_dendrites` (`K`) | `4` | `4` | Identical |
| `area_conserved` | `True` | `True` | Identical |
| `num_output_neurons` | `2` | `2` | Identical |
| `num_contexts` | `2` | `2` | Identical |
| `readout_mode` | `H3_branch_specific` | `H3_branch_specific` | Identical |
| `temporal_feature_mode` | `two_window_dend` | `two_window_dend` | Identical |
| `readout_center / scale` | `True / True` | `True / True` | Identical |
| `lr_readout / l2_readout` | `0.02 / 0.001` | `0.02 / 0.001` | Identical |
| `eta_stdp` (A5 STDP) | `0.05` | `0.05` | Identical |
| `context_ema` | `0.15` | `0.15` | Identical |
| Synaptic / routing consolidation | None | None | Identical (none active in Phase 5) |

### 1.2 Parameter, DoF, State & Edge Accounting Comparison

| Accounting Item | `R4_U4_BranchSpecific_2W` | `R3E_U6_Combined_DCaAP_2W` | Delta (`R3E - R4`) |
|---|---:|---:|---:|
| Directed edges | 8 | 32 | +24 (4× fan-in per channel) |
| Compartments | 16 | 16 | 0 |
| Synaptic trainable params | 8 | 32 | +24 |
| Readout trainable params | 100 | 100 | 0 |
| Routing trainable params | 0 | 16 | +16 |
| **Stored trainable params** | **108** | **148** | **+40** |
| **Functional DoF** | **58** | **94** | **+36** (+24 syn, +12 route) |
| Context state scalars | 32 | 32 | 0 |
| Extra state scalars | 80 | 96 | +16 (routing logits) |

---

## 2. Key Confound Verdict (Historical Seeds `701–710`, Read-Only)

Before attributing `R3E_U6`'s P3 `ΔAULC = +0.1167` to learned routing, we audited its from-scratch Task B learning curve against `R4` and all four conventional baselines on the historical Phase 5 confirmation records (`V0_8_0_PHASE5_CONFIRMATION_RESULTS.json`, seeds `701–710`):

| Model (P3, seeds 701–710) | `A0` | Scratch `[0, 20, 40, 60]` | Transfer `[0, 20, 40, 60]` | `AULC_sc` | `AULC_ab` | `ΔAULC` | `B_frz` |
|---|---:|---|---|---:|---:|---:|---:|
| `R4_U4_BranchSpecific_2W` | 0.942 | `[0.467, 0.988, 0.982, 0.990]` | `[0.508, 0.980, 0.958, 0.992]` | **0.987** | **0.977** | −0.0100 | 0.992 |
| `R3E_U6_Combined_DCaAP_2W` | 0.660 | `[0.510, 0.575, 0.767, 0.895]` | `[0.508, 0.758, 0.890, 0.940]` | **0.746** | **0.863** | **+0.1167** | 0.685 |
| `Baseline_Linear_TwoWindow_16p` | 0.985 | `[0.457, 0.998, 1.000, 1.000]` | `[0.918, 0.998, 0.998, 0.998]` | 0.999 | 0.998 | −0.0017 | — |
| `Baseline_MLP_TwoWindow` | 0.993 | `[0.513, 1.000, 1.000, 1.000]` | `[0.968, 0.998, 1.000, 1.000]` | 1.000 | 0.999 | −0.0008 | — |
| `Baseline_GRU_MeanPool_Audited` | 0.827 | `[0.502, 0.823, 0.927, 0.948]` | `[0.753, 0.925, 0.940, 0.960]` | 0.899 | 0.942 | +0.0425 | — |

**Confound Verdict:**
1. `R3E_U6`'s `+0.1167` gain is a **real self-relative improvement** over `R3E_U6` trained from scratch (`+0.183` at `N=20`, `+0.123` at `N=40`, `+0.045` at `N=60`).
2. **However, it is strongly confounded by slow from-scratch learning:** `R3E_U6` from scratch is only `0.575` at `N=20` (`AULC_sc = 0.746`), whereas `R4` from scratch is already at ceiling `0.988` at `N=20` (`AULC_sc = 0.987`). Even *after* Task A pretraining, `R3E_U6` (`0.758, 0.890, 0.940`) never reaches `R4`'s from-scratch curve!
3. Meanwhile, `R4`, `Linear_2W`, and `MLP` are already at `>= 0.988` by `N=20` on P3 (and `>= 0.977` by `N=20` on P2), creating a **severe ceiling effect** at the original Phase 5 checkpoints `(20, 40, 60)`.

To separate dendritic nonlinearity, 32-edge fan-in, branch count `K`, and routing adaptation, WP1 runs four factor-isolating ablations on dev seeds `801–805`:
- `W1_U4_DCaAP`: `R4` + `gidon_dcaap` (isolates dendritic nonlinearity with fixed 8 edges).
- `C_U4_LearnedRouting` (also WP1 `W2_U6_Linear`): `R3E_U6` with `dendritic_mode="linear"` (isolates learned routing without dCaAP).
- `W3_U6_Linear_K2_16e`: `C` with `K=2` (16 edges, closer to U4's 8 edges — isolates `K` and edge count).
- `W4_U6_Linear_UniformFixed32e`: `C` with `lr_routing=0.0, routing_init_std=0.0` (isolates 32-edge fan-in vs routing adaptation).
- `W5_U6_DCaAP_DefaultGrad`: `R3E_U6` with `routing_grad_mode="default"` (isolates the Miehl-style `combined` routing update).

---

## 3. WP2 — Independently Switchable Candidates & Mechanism Justification

All candidates share the exact same `R4` readout (`H3_branch_specific`, `two_window_dend`, centered & scaled, `lr=0.02`, `100p / 50 DoF`), `K=4`, A5 STDP (`eta=0.05`), and unsupervised distributed context inference (`context_ema=0.15`, `32` state scalars):

- **A (`A_U4_Ref`):** Fixed 1-to-1 routing (8 edges), linear dendrites. Retention reference.
- **B (`B_U6_Ref`):** Learned routing (32 edges, `combined` grad, `init_std=0.25, lr=0.10`), `gidon_dcaap`. Phase 5 transfer reference.
- **C (`C_U4_LearnedRouting`):** `A` + learned routing (linear dendrites held constant). Isolates adding learned routing to U4.
- **D (`D_U4_CtxGatedRouting`):** `C` + opt-in `routing_context_gating=True` (`routing_ctx_split=0.5`).
  - *Mechanism & Biological Justification:* Decomposes effective routing logits into a **transferable shared base** plus a **context-gated modulation**:
    `z_eff(c) = z_shared + sum_m c_m * z_ctx[m]`
    where `c` is the unsupervised distributed context state inferred purely from input spike signatures (no labels at test time; oracle context is reported only as an upper bound). This mirrors VIP→SST→pyramidal dendritic disinhibition, allowing shared structure in `z_shared` to transfer across tasks while `z_ctx[m]` protects context-specific routing without hand-coded class-to-branch mappings.
  - *Accounting:* `+32` routing params (`+24` functional DoF) and `+32` extra state scalars.
- **E (`E_U4_STCConsolidatedRouting`):** `C` + opt-in `routing_consolidation_mode="stc_tag_capture"` (`lambda=0.08, damp=0.65`).
  - *Mechanism & Biological/Mathematical Justification:* Grounded in **Synaptic Tagging and Capture (Frey & Morris 1997)** and importance-weighted quadratic stabilization (Kirkpatrick et al. 2017). During Task A, each routing entry `(ch, k)` accumulates a structural tag `I[ch, k] += (Δz[ch, k])^2` on accurate trials. At the Task A → Task B boundary, `consolidate_routing()` captures the anchor `z_anchor = z` and normalized importance `omega = I / max(I) in [0, 1]`. During Task B, updates follow:
    `z <- z + (1 - damp * omega) * Δz - lambda * omega * (z - z_anchor) - 2e-3 * z`
    High-importance Task A pathways are stabilized near their consolidated anchor, while low-importance pathways (`omega ≈ 0`) remain plastic for Task B.
  - *Accounting:* `0` extra trainable params; `+32` nontrainable consolidation state scalars (`routing_importance` + `routing_anchor`).
  - *Direct 3-way comparison:* Every candidate is evaluated under **fixed/frozen routing** (`A_to_B_frozen_shared`), **continuously adaptive routing** (Candidate C), and **consolidated routing** (Candidate E).
- **F (`F_U4_CtxGated_STCConsolidated`):** `C` + both context gating AND STC consolidation (synergy test).

---

## 4. WP3 & WP4 — Transfer Difficulty Ladder & Continual-Learning Telemetry

### 4.1 Transfer Difficulty Ladder (Preserving Original P2 & P3 Definitions)

Because `N=20` is already at ceiling for `R4`, `Linear_2W`, and `MLP`, we evaluate paired `A_to_B` vs identical-architecture `B_from_scratch` learning curves at **four nested Task B training budgets**, using the **exact same normalized ΔAULC definition** (mean over 3 evenly spaced checkpoints `B/3, 2B/3, B`):

| Ladder Tier | Task B Budget `B` | Checkpoints | Primary Question |
|---|---:|---|---|
| **Very limited** | 6 | `(2, 4, 6)` | Does prior knowledge accelerate initial acquisition before ceiling? |
| **Limited** | 12 | `(4, 8, 12)` | Does transfer improve low-sample efficiency? |
| **Moderate** | 30 | `(10, 20, 30)` | Does any transfer advantage persist at intermediate exposure? |
| **Full (Phase 5 exact)** | 60 | `(20, 40, 60)` | Final accuracy, retention, and exact continuity with Phase 5 |

At every tier endpoint `B in {6, 12, 30, 60}`, we also evaluate `test_a` (with context state saved/restored so Task B training is unaffected) to measure `Acc_A_after(B)`, `Forgetting(B)`, `Joint(B)`, and `negative_transfer(B)`.

### 4.2 WP4 Routing & Continual-Learning Telemetry

For every candidate and seed, we record:
- **Continual learning:** `Acc_A_before`, `Acc_B_ab`, `Acc_B_scratch`, `Acc_A_after`, `Joint`, `Forgetting`, `ΔAULC` (at all 4 ladder tiers), `negative_transfer`, and **distinct** `Acc_B_frozen_shared` / `ΔAULC_frozen_shared` (never conflated with adaptive routing).
- **Routing specialization:** Mean row-wise Shannon entropy `H` (lower = sharper branch selectivity) and mean max-branch concentration `mean_ch max_k p[ch, k]`.
- **Routing utilization:** Effective branch count `exp(H_col)` in `[1, K]` from column marginal `p_bar[k] = mean_ch p[ch, k]`, plus active branch count (`p_bar[k] >= 0.10`).
- **Routing stability (before vs after consolidation / across Task B):** `init_l1_shift` (Task A formation), `l1_shift_a_to_b` (Task B drift), `cosine_stability_a_to_b`, and `top1_preservation_a_to_b`.

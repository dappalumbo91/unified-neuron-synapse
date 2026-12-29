# v0.8.0 Phase 5 Remediation Amendment (Opt-In Mechanisms — Dev Stage Only)

- **Status:** Opt-In Development Amendment (Dev Seeds `601..605` ONLY; Confirmation Seeds `701..710` remain locked and untouched)
- **Frozen Protocol Preserved:** `docs/validation/V0_8_0_PHASE5_TRANSFER_PROTOCOL.md` is **unmodified** (SHA-256: `9ce6afb9b0cc5977e83e5f201078cc2c548d197601449ffd221e03356c47766d`).
- **Original Nine Phase 5 Questions:** Preserved word for word in the frozen protocol and in `V0_8_0_PHASE5_DEV_REPORT.md`.
- **Backward Compatibility Guarantee:** Every mechanism introduced by this amendment is controlled by an opt-in configuration flag on `Phase5Config` whose default reproduces the original `U0..U6` behavior bit-identically. Verified at the results level on `cuda_float64` across all 21 `U0..U6 × {P1, P2, P3} × seed 601` runs (`max_abs_diff = 0.0` across all non-runtime fields; `docs/validation/V0_8_0_PHASE5_DEFAULT_PARITY_CHECK.json`) and at the unit-test level (`tests/test_phase5_transfer.py`, exact scalar-vs-batched `float64` parity `atol=1e-11`).

---

## 1. Governing Principle & Epistemic Separation

In accordance with Damian's Phase 5 Approval A directive (2026-12-29), every modification below:
1. Targets a **specific, diagnosed failure mechanism** documented in `docs/validation/V0_8_0_PHASE5_REMEDIATION_DIAGNOSTICS.json`.
2. Explicitly separates **Biological Observations**, **Computational Interpretations**, and **Engineering Hypotheses**.
3. Preserves full parameter, functional-DoF, extra-state, and directed-edge accounting without hiding insufficient dendritic representations inside a larger or nonlinear readout.

---

## 2. Amended Opt-In Mechanisms

### Amendment M1 (WP1 — H3 Readout Optimization Stability)
- **Failure Mechanism Addressed:** Numerical / readout optimization collapse. Raw `H3` dendritic peak-voltage features `(v_dend_max + 70) / 30` are strictly positive and uncentered (`mean_l2_norm_sq = 16.0..19.5` for `U3`). Under online one-pass SGD with `lr_readout = 0.05`, single-trial updates shift logits by `~1.0..1.5` per trial, overshooting into constant single-class predictions (`0/40` vs `40/40`, exact `0.500` accuracy) even when pre-training linear probes confirm discriminative information (`0.700..0.850`).
- **Opt-In Flags (all default off / unchanged):**
  - `readout_center: bool = False` — online exponential moving average (EMA, `readout_ema_alpha = 0.1`) feature centering using **training-set trials only** (frozen during evaluation).
  - `readout_scale: bool = False` — online EMA variance scaling (`std = sqrt(max(var, 1e-4))`, clipped to `[-5, 5]`) using **training-set trials only**, paired with a normalized LMS step `eff_lr = lr_readout / (1 + ||x||^2 / d)` so update magnitude is invariant to feature dimension `d`.
  - `lr_readout: float = 0.05` (tested independently at `0.01` and combined at `0.02`).
  - `readout_bias_l2: float = 0.0` — optional L2 decay on readout bias (tested independently at `0.05`).
- **Accounting:** Adds `0` trainable parameters and `0` functional DoF; adds `2 * feat_dim` non-trainable EMA running-statistics scalars to `extra_state_scalars` when `readout_center` or `readout_scale` is enabled.
- **Category:** **Engineering Hypothesis** (standard online convex optimization conditioning; not a biological claim).

### Amendment M2 (WP2 — Subthreshold Temporal Representation & Dendritic Nonlinearity)
- **Failure Mechanism Addressed:**
  1. *Temporal collapse (P3):* Taking a single trial-maximum dendritic voltage `max_t V_dend(t)` discards whether channel A peaked before channel B or B before A. Diagnostics confirmed that despite `82.5%..97.5%` pre-training AIS silence on Task A (appropriate subthreshold sparse firing, NOT uninformative inactivity), subthreshold dendritic trajectories already carry `0.875..1.000` linearly decodable class information.
  2. *Missing dendritic nonlinearity (P1 XOR):* `UnifiedNeuronV1` already implements `dendritic_mode="gidon_dcaap"` (smooth graded bell-shaped current `x * exp(1 - x)` peaking at `-33 mV` and dampening for stronger depolarization), but Phase 5 defaulted to `dendritic_mode="linear"` (passive dendrites). Passive linear dendrites + linear readout cannot separate XOR.
- **Literature Grounding (epistemic categories strictly separated):**
  - *Biological Observation:* Gidon et al. (2020, *Science*, PMID `31896716`) experimentally observed graded calcium-mediated dendritic action potentials (`dCaAPs`) in *ex vivo* human L2/3 pyramidal neurons whose amplitudes peak at threshold stimuli and dampen for stronger stimuli, enabling single dendrites to classify linearly nonseparable (XOR) inputs. (Open experimental disagreement with Gooch et al. 2022 `Na+` apical spikes is preserved without taking a side.)
  - *Comparative Biological Observation:* Ariav, Polsky & Schiller (2003, *J Neurosci*, PMC `6740608`) demonstrated in **hippocampal CA1** (comparative evidence, NOT human L2/3) that fast local basal dendritic spikes sharpen somatic EPSPs and yield submillisecond temporal precision.
  - *Computational Modeling Evidence:* Li, Sun & Zang (2026, *PLOS Comput Biol*, doi `10.1371/journal.pcbi.1014971`) showed in a **computational model** (not direct experimental proof) that voltage-gated calcium-mediated dendritic depolarization block produces temporally gated XOR under asynchronous drive.
  - *Computational Interpretation / Engineering Hypothesis:* Exposing subthreshold dendritic timing (`time_to_peak` or `two_window_dend`) preserves temporal order without forcing artificial AIS spiking; enabling `dendritic_mode="gidon_dcaap"` with `K=2` channel convergence (`fixed_modulo`) tests whether non-monotonic dendritic integration computes XOR inside the dendrite under a linear readout.
- **Opt-In Flags (all default to original):**
  - `temporal_feature_mode: Literal["peak_only", "time_to_peak", "duration_m55", "integrated", "two_window_dend"] = "peak_only"`
    - `time_to_peak`: replaces the spike-count slot with normalized dendritic time-to-peak `t_peak / T` (**0 extra trainable parameters, 0 extra DoF** vs `peak_only`).
    - `two_window_dend`: records early (`[0, T/2)`) and late (`[T/2, T]`) normalized dendritic peak voltages per compartment (adds `2 * K` features per output neuron, fully accounted in `stored_trainable_params` and `functional_dof`).
    - `duration_m55`, `integrated`: duration above `-55 mV` and integrated depolarization above `-70 mV` (0 extra params vs `peak_only`).
  - `dendritic_mode: DendriticMode = "linear"` (opt-in `"gidon_dcaap"` or `"gooch_na"`, reusing existing `UnifiedNeuronV1` compartment equations — **0 extra trainable parameters, 0 new neuron categories**).

### Amendment M3 (WP3 — U6 Learned Routing Symmetry Breaking, Competition & Stabilization)
- **Failure Mechanism Addressed:** Zero-initialized routing logits (`routing_logits = 0`) produce perfectly uniform routing (`p = 0.25`, `H = ln(4) = 1.3863`). Because identical initial branches differ by only `~0.3 mV`, centered branch activity is `~0.009`, making per-trial routing updates `~0.001` and causing reward-weighted updates to cancel under readout collapse.
- **Literature Grounding:**
  - *Biological / Theoretical Review:* Miehl, Onasch, Festa & Gjorgjieva (2023, *J Physiol*, PMID `36068723`, doi `10.1113/jp282750`) synthesize neural assembly formation around four interacting principles: **synaptic plasticity, symmetry breaking, competition, and stability** (supported by correlated input activity, intrinsic excitability, and inhibitory/disinhibitory competition).
  - *Engineering Hypothesis:* Rather than hardcoding class-to-branch assignments (forbidden), combine small seeded symmetry breaking with input-dependent, competitive (winner-take-all), and correlation-driven Hebbian routing updates plus gentle logit decay for stabilization.
- **Opt-In Flags (all default to original):**
  - `routing_init_std: float = 0.0` — small Gaussian symmetry-breaking initialization of routing logits seeded deterministically from `model_init_seed + 997`.
  - `routing_grad_mode: Literal["default", "input_dependent", "competitive_wta", "corr_hebbian", "combined"] = "default"`:
    - `input_dependent`: scales routing updates by normalized per-channel presynaptic spike activity and branch activity contrast.
    - `competitive_wta`: adds lateral winner-take-all competition across branches (`+1` winner vs `-1/(K-1)` losers) modulated by reward and input activity.
    - `corr_hebbian`: strengthens routes where presynaptic channel activity correlates with supra-mean dendritic depolarization, with mild homeostatic logit decay (`0.005`) for stability.
    - `combined`: integrates input-dependent, competitive WTA, and correlation-driven Hebbian specialization with stabilizing decay.
- **Accounting:** Adds `0` trainable parameters beyond original `U6` routing logits; all routing logits remain fully counted in `stored_trainable_params`, `functional_dof`, and `directed_edges`.

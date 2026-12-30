# v0.8.0 Phase 5C.4 — Targeted Architectural Development Report

**Status:** Development only. Decision: **Refine**. **No confirmation freeze and no tag.**
**Confirmation seeds 901–910:** strictly locked and untouched.
**Fresh development seeds 821–825:** verified unused and registered before use in commit `c6c8ea0` (`docs/validation/V0_8_0_PHASE5C4_SEED_INVENTORY.md`). SeedBundle mapping: `model_init_seed = s`, `data_gen_seed = 10000 + s`, `env_seed = 20000 + s`.
**History preserved:** Phase 5C.3 commit `dd65b9b`, Phase 5C.2 commit `bab2291`, prior reports, configs, results, and ledger lines are unchanged. The ledger is append-only.
**Backend:** `cpu_float64` batched reference (`BatchedPhase5TransferNetwork`).

Two opt-in fields were added, both off by default:

- `weight_shared_knowledge_mode` (default `False`): after consolidation, untagged synapses update the shared slow weights fully, and context residuals `w_ctx` are applied only in proportion to the selective tag `omega`. Untagged synapses therefore keep a zero context residual.
- `routing_freeze_first_n_trials` (default `0`): learned routing is held fixed for the first N learning trials of each task phase, then becomes adaptive. The counter resets at routing consolidation. No input-class-to-branch mapping is used.

Default-path check against commit `c6c8ea0` (the committed code before these edits): G on `P3H_Dev_L1`, H context fast/slow on `P2_Cap7_PartialConflict_Reuse`, and fixed-routing A on `P3H_Dev_L1`, scalar and batched, full Task A plus Task B. Worst absolute difference in weights, context weights, routing logits, and readout parameters: **0.0**.

---

## 1. Dendrite-to-output information transmission (WP1, `P3H_Dev_L1`, seeds 821–825)

Matched fixed ridge decoder, Task B. Accuracy, with mutual information in bits in parentheses. Source: `docs/validation/V0_8_0_PHASE5C4_WP1_INFOPATH.json`.

| Stage (Task B) | linear fixed | static dCaAP fixed | dcaap_m fixed | static dCaAP learned | dcaap_m learned |
|---|---:|---:|---:|---:|---:|
| 1. Input events (2w) | 0.985 (0.92) | 0.985 (0.92) | 0.985 (0.92) | 0.985 (0.92) | 0.985 (0.92) |
| 2. Synaptic conductance g_ampa (2w) | 0.910 (0.59) | 0.910 (0.59) | 0.910 (0.59) | 0.915 (0.62) | 0.905 (0.57) |
| 3. Dendritic peak | 0.625 (0.06) | 0.780 (0.29) | 0.805 (0.34) | 0.495 (0.01) | 0.585 (0.04) |
| 3. Dendritic time of peak | 0.880 (0.53) | 0.745 (0.25) | 0.820 (0.35) | 0.640 (0.09) | 0.630 (0.06) |
| 4. Dendritic 2-window | 0.905 (0.57) | 0.910 (0.58) | 0.915 (0.60) | 0.775 (0.25) | 0.785 (0.26) |
| 4. Dendritic 4-window | 0.965 (0.81) | 0.945 (0.74) | 0.955 (0.77) | 0.835 (0.41) | 0.860 (0.48) |
| 5. Soma peak | 0.470 (0.01) | 0.635 (0.08) | 0.685 (0.12) | 0.470 (0.02) | 0.460 (0.02) |
| 5. Soma 2-window | 0.680 (0.11) | 0.685 (0.13) | 0.765 (0.23) | 0.740 (0.18) | 0.760 (0.22) |
| 5. Soma 4-window | 0.945 (0.72) | 0.735 (0.26) | 0.815 (0.35) | 0.885 (0.52) | 0.885 (0.54) |
| 6. AIS spike count | 0.460 (0.03) | 0.645 (0.11) | 0.550 (0.06) | 0.465 (0.05) | 0.455 (0.04) |
| 6. AIS spike timing | 0.530 (0.02) | 0.635 (0.09) | 0.550 (0.06) | 0.525 (0.02) | 0.475 (0.04) |
| 7. Downstream g_ampa (2w) | 0.465 (0.01) | 0.610 (0.07) | 0.575 (0.05) | 0.465 (0.04) | 0.480 (0.04) |
| 7. Downstream soma (2w) | 0.445 (0.03) | 0.545 (0.05) | 0.585 (0.07) | 0.480 (0.02) | 0.505 (0.01) |
| 7. Downstream spikes | 0.500 (0.00) | 0.500 (0.00) | 0.500 (0.00) | 0.510 (0.01) | 0.505 (0.01) |
| 8. Online two-window readout | 0.840 | 0.810 | 0.850 | 0.705 | 0.710 |
| AIS spikes / trial | 1.12 | 2.94 | 1.35 | 2.36 | 2.63 |
| Silent trials (no AIS spike) | 45.5% | 41.0% | 67.0% | 55.5% | 47.0% |
| Trials with unequal output counts | 21.5% | 58.0% | 33.0% | 39.0% | 50.0% |
| Downstream spikes / trial | 0.00 | 0.00 | 0.00 | 0.02 | 0.01 |

**Diagnosis.** Axial coupling and soma integration do not erase order: the time-resolved soma voltage (soma 4-window) still decodes at 0.815–0.945, while the soma peak alone falls to 0.460–0.685. The large drop is between soma voltage and AIS spikes. Spike timing does not recover what spike count loses (timing 0.475–0.635 versus count 0.455–0.645). A large share of trials, 41–67%, produce no AIS spike at all, so those trials carry no spike-count or spike-timing distinction.

**Downstream transmission.** A receiving `UnifiedNeuronV1` driven only by the axonal spikes fires 0.00–0.02 spikes per trial, and its conductance and soma voltage decode order at 0.445–0.610. The existing output therefore does not reliably deliver order information to a downstream neuron. The dendritic readout reaches 0.705–0.850 on the same trials, so it is reading an internal dendritic representation that the spike output does not communicate. Firing was not increased to improve accuracy. The sparse activity is only weakly functional: static dCaAP with fixed routing is the least silent case and still leaves AIS count at 0.645.

Learned routing reduces dendritic order information relative to fixed routing (dendritic 2-window 0.915 to 0.785 for dcaap_m). Fixed and learned routing were checked to give different results.

---

## 2. dCaAP activation-kinetics results

Static `gidon_dcaap` stays the reference. The primary kinetic candidate is `dcaap_use_m_kinetics=True`, `dcaap_tau_m_ms=2.0` (+0 parameters, +8 state scalars). The other three kinetic options were not enabled and were not combined.

On `P3H_Dev_L1`, seeds 821–825, dcaap_m versus static dCaAP:

- Dendritic peak order decoding: 0.780 to 0.805 (fixed), 0.495 to 0.585 (learned).
- Soma 4-window: 0.735 to 0.815 (fixed).
- Online two-window Task B: 0.810 to 0.850 (fixed), 0.705 to 0.710 (learned).
- Fixed-routing AIS rate falls from 2.94 to 1.35 spikes/trial, and silent trials rise from 41.0% to 67.0%. The shorter kinetic plateau therefore does not improve spike-based transmission.

Original P3 positive replication control (`P3_TemporalSequence_OrderTransfer`, seeds 821–825, two-window): Task B 0.955 fixed static, 0.955 fixed dcaap_m, 0.970 learned static, 0.950 learned dcaap_m. The original task remains solved; P3-H does not.

In WP4, dcaap_m changes which connections are tagged on `P3H_Dev_L1`: tag cosine versus static dCaAP is 0.7177, and the Jaccard overlap of synapses with tag > 0.1 is 0.4300 (per-seed Jaccard 0.25, 0.50, 0.33, 0.40, 0.67).

---

## 3. Routing × dendrite × readout interaction (WP2, seeds 821–825)

Source: `docs/validation/V0_8_0_PHASE5C4_WP2_MATRIX.json`. The two-window readout is the principal reference. `_fix` and `_lrn` results were asserted to differ.

| Config | A_post | B60 | B60 scratch | Joint | Fgt | dAULC | Positive seeds | Conventional readout on same features | Readout stored params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P3H fixed linear 2w | 0.815 | 0.840 | 0.870 | 0.828 | +0.035 | -0.0358 | 1/5 | 0.890 | 100 |
| P3H fixed static 2w | 0.760 | 0.810 | 0.880 | 0.785 | +0.020 | -0.0636 | 1/5 | 0.860 | 100 |
| P3H fixed dcaap_m 2w | 0.750 | 0.850 | 0.820 | 0.800 | +0.055 | -0.0153 | 2/5 | 0.890 | 100 |
| P3H learned linear 2w | 0.530 | 0.535 | 0.535 | 0.532 | +0.020 | +0.0028 | 3/5 | 0.740 | 100 |
| P3H learned static 2w | 0.525 | 0.705 | 0.600 | 0.615 | -0.015 | +0.0597 | 4/5 | 0.855 | 100 |
| P3H learned dcaap_m 2w | 0.560 | 0.710 | 0.650 | 0.635 | -0.050 | +0.0436 | 5/5 | 0.860 | 100 |
| P3H fixed linear 4w | 0.890 | 0.965 | 0.955 | 0.927 | -0.005 | -0.0036 | 2/5 | 0.950 | 164 |
| P3H fixed dcaap_m 4w | 0.715 | 0.905 | 0.815 | 0.810 | -0.015 | -0.0097 | 1/5 | 0.950 | 164 |
| P3H learned linear 4w | 0.555 | 0.570 | 0.525 | 0.562 | -0.025 | +0.0381 | 3/5 | 0.925 | 164 |
| P3H learned dcaap_m 4w | 0.500 | 0.700 | 0.660 | 0.600 | -0.030 | +0.0250 | 4/5 | 0.885 | 164 |
| P3H staged-30 dcaap_m 2w | 0.540 | 0.655 | 0.590 | 0.598 | -0.015 | +0.0781 | 5/5 | 0.850 | 100 |
| P3H staged-30 dcaap_m 4w | 0.570 | 0.645 | 0.635 | 0.608 | -0.075 | +0.0006 | 3/5 | 0.860 | 164 |
| Original P3 fixed static 2w | 0.900 | 0.955 | 0.975 | 0.927 | -0.020 | -0.0425 | 1/5 | n/a | 100 |
| Original P3 fixed dcaap_m 2w | 0.905 | 0.955 | 0.965 | 0.930 | -0.025 | -0.0319 | 1/5 | n/a | 100 |
| Original P3 learned static 2w | 0.690 | 0.970 | 0.855 | 0.830 | +0.025 | +0.1106 | 3/5 | n/a | 100 |
| Original P3 learned dcaap_m 2w | 0.680 | 0.950 | 0.910 | 0.815 | -0.030 | +0.1067 | 4/5 | n/a | 100 |

Findings:

- Learned routing with linear dendrites collapses on P3-H (Task B 0.535). dCaAP recovers part of that (static 0.705, dcaap_m 0.710), but learned routing stays well below fixed routing (fixed dcaap_m 0.850).
- Staged routing (freeze the first 30 trials of each phase, then adapt; no class-to-branch map) raises learned dcaap_m two-window forward transfer from +0.0436 (5/5) to +0.0781 (5/5), but Task B falls from 0.710 to 0.655. It helps the transfer curve and does not help final Task B.
- The four-window readout reaches Task B 0.965 only with fixed linear routing. That readout stores 164 parameters versus 100 for two-window, and the same fixed linear features are already decoded at 0.950 by the conventional comparator. It is not credited as an architecture gain. Under learned routing, four-window Task B is 0.570 (linear) and 0.700 (dcaap_m).
- Conventional comparator: a batch linear classifier on the identical raw readout feature vector, fit after training. Its parameter count is 50 (two-window) and 82 (four-window), equal to the functional degrees of freedom of the online context-specific readout (`num_contexts * (feat_dim + 1)`). The online readout stores 100 and 164 parameters because both class rows are stored. The conventional head is shared across contexts, whereas the online head is context-specific, so the comparison matches capacity and information access but not the context split. On learned dcaap_m two-window, the conventional readout reaches 0.860 versus 0.710 online, a 0.150 gap that is consistent with the online readout lagging a moving routing representation. This offline comparator is not an architecture result and does not change the Gate 3 projection, which is based on the online protocol.

No P3-H candidate under the online protocol reaches Task B >= 0.920. The threshold is unchanged.

---

## 4. P2 transfer and retention (WP3, 15 development seeds: 801–805, 811–815, 821–825)

Protocol matches Phase 5C.3 WP-B: full Task A, budgets 6/12/30/60, inferred-context evaluation, delta-AULC against the identical architecture trained from scratch. Source: `docs/validation/V0_8_0_PHASE5C4_WP3_P2_SHARED.json`.

| Config | Joint | Forgetting | B60 | dAULC | Positive | 95% CI | Fresh 821–825 dAULC | Protected | \|w_ctx\| untagged | Inference gap (A, B) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| B2_1_H_selective_tag_q50_p2 (primary reference) | 0.9425 | **+0.0333** | 0.9517 | +0.0612 | 14/15 | [+0.0270, +0.0955] | +0.0837 (5/5) | 34.2% | 0.14946 | (+0.0167, +0.0117) |
| H routing-only | 0.9267 | +0.0817 | 0.9683 | +0.1058 | 14/15 | [+0.0789, +0.1327] | +0.1213 | 0.0% | 0.00000 | (+0.0117, -0.0067) |
| H_WC_CtxFastSlow (existing) | 0.9317 | +0.0167 | 0.9133 | +0.0267 | 11/15 | [-0.0166, +0.0699] | +0.0662 | 99.2% | 0.01065 | (-0.0000, +0.0350) |
| H FullPlast + SelTag | 0.9358 | +0.0433 | 0.9483 | +0.0658 | 14/15 | [+0.0332, +0.0985] | +0.0925 | 34.2% | 0.14666 | (+0.0250, +0.0100) |
| H FullPlast + SelTag + dcaap_m | 0.9458 | **+0.0300** | 0.9617 | +0.0517 | 12/15 | [+0.0160, +0.0873] | +0.0787 (5/5) | 31.7% | 0.14261 | (+0.0167, +0.0100) |
| SharedKB + SelTag | 0.9308 | +0.0650 | 0.9600 | +0.0825 | 14/15 | [+0.0484, +0.1166] | +0.0988 (5/5) | 34.2% | 0.00080 | (+0.0017, -0.0017) |
| SharedKB + FullPlast + SelTag | 0.9267 | +0.0650 | 0.9517 | +0.0833 | 14/15 | [+0.0506, +0.1160] | +0.1063 (5/5) | 34.2% | 0.00009 | (-0.0067, +0.0067) |
| SharedKB + SelTag + dcaap_m | 0.9325 | +0.0533 | 0.9583 | +0.0596 | 12/15 | [+0.0178, +0.1013] | +0.0912 (4/5) | 31.7% | 0.00125 | (+0.0117, +0.0067) |
| SharedKB + FullPlast + SelTag + dcaap_m | 0.9333 | +0.0483 | 0.9550 | +0.0617 | 11/15 | [+0.0194, +0.1039] | +0.0912 (4/5) | 31.7% | 0.00017 | (-0.0017, +0.0167) |
| G routing-only | 0.9292 | +0.0817 | 0.9733 | +0.0883 | 13/15 | [+0.0535, +0.1232] | +0.1200 | 0.0% | 0.00000 | (+0.0100, +0.0017) |
| G weight-only context fast/slow | 0.8983 | +0.0233 | 0.8533 | -0.0112 | 8/15 | [-0.0649, +0.0424] | +0.0288 | 99.2% | 0.00862 | (+0.0000, +0.0933) |
| H non-context fast/slow | 0.9325 | +0.0167 | 0.9150 | +0.0500 | 12/15 | [+0.0137, +0.0863] | +0.0788 | 99.2% | 0.00000 | (+0.0017, +0.0033) |

**Gate 1 forgetting flag.** Over 15 seeds, the primary reference `B2_1_H_selective_tag_q50_p2` has forgetting **+0.0333**, which **exceeds** the Gate 1 limit of **<= 0.030**. Its joint accuracy 0.9425 and Task B 0.9517 still meet the other two Gate 1 clauses. `H_FullPlast_SelTag_dcaapM` has forgetting **+0.0300**, exactly at the limit, with joint 0.9458 and Task B 0.9617. On the original 10 seeds, B2_1 forgetting is +0.025 and FullPlast+SelTag+dcaap_m is +0.020; on fresh seeds 821–825 both are +0.050. The Phase 5C.3 10-seed figures (B2_1 forgetting +0.010, dAULC +0.0637) are not reproduced exactly by this 10-seed subset (B2_1 dAULC +0.050, CI [-0.0014, +0.1014]), so the 15-seed numbers above are the ones used for the projection.

Weight drift on B2_1: protected synapses 0.0312, plastic synapses 0.1952. Protected weights remain in use (mean absolute protected weight 0.714). Negative transfer: B2_1 has 1/15 negative seeds, worst -0.1188.

---

## 5. Shared knowledge versus context-specific learning, and cross-task interaction (WP4)

The shared-knowledge mode keeps reusable updates in shared `w_slow` and confines context residuals to selectively tagged synapses. Untagged context-residual magnitude falls from about 0.143–0.149 (blanket context split) to 0.00009–0.00125. That raises P2 forward transfer for the selective-tag reference (dAULC +0.0612 to +0.0825, 14/15, CI [+0.0484, +0.1166]) and nearly removes the context-inference gap ((+0.002, -0.002)). The cost is retention: shared-knowledge forgetting is +0.048 to +0.065, above the Gate 1 limit of 0.030, because untagged synapses stay fully plastic in the shared weights. Protected-synapse drift also rises (B2_1 0.031 versus SharedKB 0.069). So the shared store improves reuse for the next task, but it does not yet keep Task A within the retention limit.

One common architecture, same neuron and synapse engines, evaluated separately on P2 and on P3-H. P3-H seeds 821–825, two-window readout. Source: `docs/validation/V0_8_0_PHASE5C4_WP4_INTERACTION.json`.

| Common architecture | P3-H A_post | P3-H B60 | P3-H Joint | P3-H dAULC | Positive | P3-H \|w_ctx\| untagged | P2 Joint (15) | P2 forgetting (15) | P2 dAULC (15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G dcaap_m reference | 0.625 | 0.685 | 0.655 | +0.0388 | 3/5 | 0.00000 | n/a | n/a | n/a |
| B2_1 selective tag, static | 0.625 | 0.675 | 0.650 | +0.0425 | 4/5 | 0.06185 | 0.9425 | +0.0333 | +0.0612 |
| B2_1 selective tag, dcaap_m | 0.580 | 0.665 | 0.623 | +0.0338 | 4/5 | 0.06898 | n/a | n/a | n/a |
| FullPlast + SelTag + dcaap_m | 0.580 | 0.650 | 0.615 | +0.0450 | 4/5 | 0.06791 | 0.9458 | +0.0300 | +0.0517 |
| SharedKB + SelTag, static | 0.620 | 0.685 | 0.6525 | +0.0513 | 5/5 | 0.00036 | 0.9308 | +0.0650 | +0.0825 |
| SharedKB + SelTag + dcaap_m | 0.560 | 0.670 | 0.615 | +0.0350 | 4/5 | 0.00042 | 0.9325 | +0.0533 | +0.0596 |
| SharedKB + FullPlast + dcaap_m | 0.570 | 0.660 | 0.615 | +0.0425 | 4/5 | 0.00004 | 0.9333 | +0.0483 | +0.0617 |
| SharedKB + FullPlast + dcaap_m + staged 30 | 0.540 | 0.620 | 0.580 | +0.0313 | 4/5 | 0.00007 | n/a | n/a | n/a |

- Protected synapses remain available: protected fraction on P3-H is 32.5–35.0%, and protected context residuals stay non-zero (0.029–0.077).
- Context residuals on untagged synapses are the fragmentation signature. Shared-knowledge mode removes them on P3-H (0.062–0.069 down to 0.00004–0.00042) and changes P3-H Task B by about +0.010 in each paired comparison (0.675 to 0.685, 0.665 to 0.670, 0.650 to 0.660). The gain is small. The best common P3-H Task B is 0.685, far below 0.920.
- Combining the P3-H temporal candidate (dcaap_m) with shared-knowledge consolidation does not beat static dCaAP inside the H architecture on P3-H (0.685 static shared versus 0.660–0.670 with dcaap_m). Staged routing on top of that combination lowers P3-H Task B to 0.620.
- dcaap_m changes which connections are important (tag cosine 0.7177, top-tag Jaccard 0.4300).

P2 and P3-H results are reported separately and are not pooled.

---

## 6. Parameter, state, edge, and compute accounting

| Family | Stored trainable params (2w) | Readout stored params (2w / 4w) | Extra state scalars (2w) | Directed edges |
|---|---:|---:|---:|---:|
| Fixed routing, static | 108 | 100 / 164 | 80 | 8 |
| Fixed routing + dcaap_m | 108 | 100 / 164 | 88 | 8 |
| Learned routing G, static | 148 | 100 / 164 | 128 | 32 |
| Learned routing G + dcaap_m | 148 | 100 / 164 | 136 | 32 |
| H context fast/slow, B2_1, SharedKB, static | 244 | 100 | 288 | 32 |
| Same H family + dcaap_m | 244 | 100 | 296 | 32 |

`weight_shared_knowledge_mode` adds 0 parameters, 0 state scalars, and 0 edges. `routing_freeze_first_n_trials` adds 0 parameters, 0 edges, and one integer phase counter that is not a learned state. dcaap_m adds 8 state scalars and 0 parameters. The four-window readout adds 64 stored readout parameters and is not treated as an architecture gain.

Wall clock, batched cpu_float64: WP1 73.7 s, WP2 352.2 s, WP3 246.6 s, WP4 225.8 s.

---

## 7. Projected outcomes against the six existing gates (development only, not frozen)

| Gate | Criterion | Projection from Phase 5C.4 development evidence | Status |
|---|---|---|---|
| **Gate 1** | Retention: Joint >= 0.930, Forgetting <= 0.030, Task B >= 0.70 | 15-seed P2: B2_1 Joint 0.9425, **forgetting +0.0333 (exceeds <= 0.030)**, Task B 0.9517. FullPlast+SelTag+dcaap_m Joint 0.9458, **forgetting +0.0300 (exactly at the limit)**, Task B 0.9617. Shared-knowledge variants forget +0.048 to +0.065. | **Not a clean pass.** B2_1 misses the forgetting limit; FullPlast+SelTag+dcaap_m is exactly on it. |
| **Gate 2** | P2 dAULC >= +0.020, >= 7/10 seeds, CI > 0 | 15-seed P2: B2_1 +0.0612 (14/15, CI [+0.0270, +0.0955]); FullPlast+SelTag+dcaap_m +0.0517 (12/15, CI [+0.0160, +0.0873]); SharedKB+SelTag +0.0825 (14/15, CI [+0.0484, +0.1166]). | **Pass on development evidence** |
| **Gate 3** | P3-H dAULC >= +0.030, >= 7/10 seeds, **Task B >= 0.920** | Best learned two-window online Task B is 0.710 (dcaap_m, dAULC +0.0436, 5/5). Best common-architecture P3-H Task B is 0.685. Fixed dcaap_m two-window is 0.850. Fixed linear four-window is 0.965, but that is a larger readout on fixed linear routing and is not credited as an architecture gain; its conventional comparator on the same features is 0.950. | **Fail. Gate 3 remains open. Threshold not lowered.** |
| **Gate 4** | Routing stability | Not re-measured as a dedicated cosine/drift gate in this cycle. P2 Task B remains 0.95+ for the selective-tag candidates, so Task B adaptation is retained. | **Not re-evaluated here; no contrary evidence recorded** |
| **Gate 5** | Inferred context within 0.050 of oracle | 15-seed P2 gaps: B2_1 (+0.017, +0.012); FullPlast+SelTag+dcaap_m (+0.017, +0.010); SharedKB+SelTag (+0.002, -0.002). | **Pass on P2 development evidence** |
| **Gate 6** | Numerics, parity, and CI | Default-path difference versus c6c8ea0 is 0.0. Scalar-versus-batched difference with both new opt-ins enabled is at most 7.72e-15. Full pytest passes. CI is checked after push. | **Pass, subject to the CI run recorded with this commit** |

**Recommendation:** do not freeze a confirmation protocol. Seeds 901–910 remain locked. The open architectural gap is Gate 3: dendritic and soma voltages retain event order, but AIS silence and the spike output do not transmit it, and learned routing plus the online readout stay near Task B 0.71 on P3-H. On P2, selective tagging still transfers, but 15-seed forgetting for B2_1 is +0.0333, above the Gate 1 limit, and the shared-knowledge variant trades more retention for more transfer.


# Unified Artificial Neuron v1 — Implementation Readiness Decisions

**Project:** ``<local-research-root>``  
**Decision record:** v1.0 design decisions / pre-implementation contract  
**Date:** 2026-12-28  
**Basis:** User-provided Grok Build implementation-readiness review summary, the companion mathematical specification draft available in this conversation, and the supplied Stage 4 biological-to-computational mapping/catalog.  
**Implementation status:** No neuron or synapse code is authorized by this document itself; it resolves design decisions for Grok Build to incorporate before coding.

## 1. Decision summary

The overall architecture is approved for implementation planning. The 11 reported blockers receive the decisions below. Parameter values, biological fits, numerical tolerances, and empirical acceptance thresholds remain unfrozen until the specified dataset and convergence checks are completed.

| # | Reported blocker | Decision |
|---:|---|---|
| 1 | Synapse-to-neuron handoff | Synapse emits receptor-specific conductance state; neuron computes membrane current at the target compartment. |
| 2 | Long-term weight placement | One dimensionless efficacy `w_e`, applied exactly once to base maximal conductance at receptor conductance calculation. STP state is never modified by LTP. |
| 3 | Spike/reset/refractory | AIS is the spike-trigger compartment; reset/clamp AIS only; soma/dendrites and synaptic states continue evolving. Emit a timestamped event and model soma/backprop waveform separately. |
| 4 | Event ordering | Explicit release-at-pre-spike, delayed receptor activation-at-arrival, deterministic same-time batching, and positive minimum delay. |
| 5 | Graded output | Reserve the output interface, but implement and validate spike output only in executable v1. Graded mode is deferred to v1.1. |
| 6 | Meaning of K=1 | `K` counts dendritic compartments only. K=1 is one dendritic compartment + soma + AIS; it is not the point-neuron baseline. |
| 7 | NMDA Mg block | Use the Jahr–Stevens voltage-dependent block as a parameterized receptor factor, with voltage in mV and extracellular Mg in mM. |
| 8 | Unit system | Standardize on mV, ms, nS, pF, pA; define outward-positive conductance current and positive inward external current. |
| 9 | Reference cohort | Primary fitting cohort: QC-passed acute human L2/3 IT electrophysiology cells after exact cell-level crosswalk. Keep culture separate; do not assume all 370 acute cells are L2/3 IT. |
| 10 | Solver/time step | High-accuracy adaptive reference solution plus fixed-step production candidate at 0.1 ms; test 0.1/0.05/0.025 ms convergence. |
| 11 | Long-term learning | Implement reward/teaching-modulated pair-based STDP eligibility as the first LTP candidate; separate it from STP and receptor neuromodulation. |

## 2. Synapse-to-neuron handoff and current sign convention

### Decision

A chemical synapse **does not pass a signed current** to the neuron. It passes non-negative, receptor-specific conductance state(s) and the receptor profile. The receiving neuron computes the current at the named target compartment using that compartment's voltage and the receptor reversal potential.

This prevents sign ambiguity and prevents the synapse and neuron from both applying the driving force.

Use the standard conductance balance:

\[
C_c\frac{dV_c}{dt}=
-g_{L,c}(V_c-E_{L,c})
-\sum_r g_{r,c}(t)B_r(V_c)(V_c-E_{r,c})
+\sum_q g_{cq}(V_q-V_c)
-I_{\mathrm{active},c}+I_{\mathrm{ext},c}.
\]

Sign convention:

- `g(V-E)` is outward-positive conventional current.
- Conductance terms are subtracted in the membrane equation.
- Positive `I_ext` is inward/depolarizing.
- Synaptic conductances are non-negative; excitation/inhibition is determined by receptor identity, reversal potential, and current membrane state—not by a negative synaptic weight.
- A GABA conductance is not assumed to be universally hyperpolarizing; its effect depends on `E_GABA/E_Cl`, voltage, and state.

## 3. Long-term weight placement

For synapse `e` and receptor profile `r`, define:

\[
g_{e,r}(t)=\bar g_{e,r}\,w_e\,s_{e,r}(t),
\]

where:

- `g_bar[e,r]` is a fitted/base maximal conductance in nS;
- `w_e` is the single dimensionless long-term efficacy parameter;
- `s[e,r]` is the dimensionless event-response/receptor state;
- for voltage-dependent receptors, `B_r(V)` is applied once in the receiving membrane equation.

The **only** long-term synaptic efficacy parameter is `w_e`. It is applied once. It does not also scale release `q`, receptor increments, and current independently. The STP variables `u` and `x` describe short-term release dynamics and are not changed by the long-term learning rule.

For reproducibility with delayed events, snapshot `w_e` into the queued release event at presynaptic release time (`w_release`). That event uses the captured efficacy when it arrives; subsequent learning updates affect later releases.

For inhibitory synapses, `w_e >= 0`; receptor/reversal-potential configuration determines its sign/effect. Do not encode inhibitory polarity as a negative `w_e`.

## 4. Spike, reset, refractory, and propagation semantics

1. The AIS compartment is the spike-initiation compartment.
2. Detect the upward threshold crossing and estimate the crossing time within the integration step (interpolation or solver event root). Record a `SpikeEvent(neuron_id, t_spike, source=AIS)` with the resolved timestamp.
3. At the event, reset `V_AIS` to `V_reset` and apply the spike-triggered adaptation increment `w_AIS += b_AIS`.
4. Apply the refractory clamp to the AIS only. During refractoriness, dendritic and somatic states continue integrating; synaptic resource and receptor states continue evolving. Synaptic events are not queued for replay merely because the AIS is refractory.
5. Do not reset the soma or dendritic compartments when the AIS fires.
6. Represent the somatic action-potential waveform/propagation from AIS to soma with a separate event-triggered propagation profile calibrated to available somatic recordings. Dendritic back-propagation is an optional profile and is disabled by default until fitted to suitable human data.
7. Outgoing synapses receive the `SpikeEvent` timestamp. Their STP update occurs at the presynaptic spike time; their postsynaptic receptor activation occurs only when the delayed event arrives.

The propagation profile is an engineering representation of action-potential spread. It must not be confused with the AIS reset rule or treated as a full axonal cable model.

## 5. Event ordering and delayed release

For every presynaptic spike at `t_pre`:

1. Advance the synapse's `u` and `x` exactly from their previous update time to `t_pre` using their exponential recovery equations.
2. Read left-limit states `u_minus`, `x_minus`.
3. Compute `u_plus = u_minus + U*(1-u_minus)`.
4. Compute normalized release `q = u_plus*x_minus`.
5. Compute `x_plus = x_minus*(1-u_plus)`.
6. Store `q` and `w_release` in an event record and schedule arrival at `t_arrival=t_pre+d_e`.
7. At arrival, advance receptor state(s) to `t_arrival`, then add the event's receptor increment. For a linear exponential response state, `s_plus=s_minus+A_r*q`; this state is a normalized response kernel and may exceed 1 under overlapping events. If a bounded receptor occupancy fraction is used instead, it must have an explicitly different saturating kinetic equation.
8. The receiving neuron computes conductance/current from the resulting receptor state. Do not multiply by `q` again.

Same-time policy:

- Advance all continuous states to the event timestamp before applying discrete updates.
- Batch independent same-time arrivals before the next membrane integration step; their conductance contributions sum.
- For a single synapse, pre-spike events are processed in timestamp order. Exact same-time duplicate events from one presynaptic unit must be deterministically aggregated or rejected as invalid input.
- The v1 chemical synapse requires strictly positive delay. In the fixed-step engine, the minimum representable delay is one time step unless a sub-step event queue is used.
- Event ordering and boundary behavior must be unit-tested at exact step boundaries and with simultaneous inputs.

## 6. K semantics and baseline definitions

`K` counts **dendritic compartments only**. The configured Unified Artificial Neuron has `K` dendritic compartments plus one soma and one AIS compartment.

- `K=1`: one dendritic compartment + soma + AIS. This is a single-branch structured neuron, not a point neuron.
- `K=2`: initial multi-branch v1 configuration.
- `K=4`: expansion/stress configuration.
- `P0` conventional point-neuron baseline: one lumped electrical state with no separately represented dendritic compartments or AIS. It is a distinct baseline model, not the `K=1` Unified Artificial Neuron.

The point-neuron baseline must be parameter-matched as far as possible and must use the same synaptic input dataset and training/evaluation budget.

## 7. NMDA magnesium block

Use the standard Jahr–Stevens voltage-dependent magnesium-block approximation:

\[
B_{NMDA}(V)=\frac{1}{1+\left(\frac{[Mg^{2+}]_o}{3.57\ \mathrm{mM}}\right)\exp\left(-0.062\frac{V}{\mathrm{mV}}\right)}.
\]

- `V` is postsynaptic voltage in mV.
- `[Mg2+]_o` is extracellular magnesium concentration in mM.
- `B_NMDA` is dimensionless and multiplies the NMDA conductance once.
- `[Mg2+]_o` must come from the recording/solution metadata when available. A conventional nominal value may be used for synthetic unit tests, but it is not a fitted human-specific parameter.
- NMDA receptor gating kinetics `s_NMDA(t)` are separate from the instantaneous voltage-dependent block `B_NMDA(V)`.
- `E_NMDA` is a separate configured reversal-potential parameter (commonly approximated near 0 mV in simplified models, but preserve protocol-specific values when known).

Primary source: Jahr & Stevens (1990), *Voltage dependence of NMDA-activated macroscopic conductances predicted by single-channel kinetics*, DOI `10.1523/JNEUROSCI.10-09-03178.1990`.

## 8. Unit system and provenance

### Unit system (approved)

Use `mV`, `ms`, `nS`, `pF`, and `pA` consistently.

Dimensional identities:

- `pF * mV / ms = pA`.
- `nS * mV = pA`.

No implicit scale factors. Unit conversions must be explicit at data ingestion and output boundaries. Every parameter and recording feature stores its unit.

### Parameter provenance classes

Every parameter must carry one provenance label:

- `H1_DIRECT_HUMAN_CELL`: measured/fitted from a specific human cell or connection with traceable recording and protocol.
- `H2_HUMAN_POPULATION`: human cohort summary/distribution; not a single-cell measurement.
- `H3_HUMAN_DERIVED`: derived from human observations or fitted effective value, with method stated.
- `X1_CROSS_SPECIES`: mechanism/parameter transferred from non-human research; never silently relabel as human measured.
- `E1_ENGINEERING`: numerical default or free hyperparameter introduced for computation; not a biological fact.

Each parameter record must include value, unit, source DOI/accession, exact file/asset/series/cell ID where available, species, region/layer, cohort, preparation, recording solution/temperature, stimulus protocol, QC status, fit method, uncertainty, and train/validation/test partition.

## 9. Reference-cell cohort decision

Primary fitting pool:

- Dalley 2026 human neocortical Patch-seq cohort.
- Acute-slice electrophysiology only for the primary fit. The reported 370 acute electrophysiology cells are the overall acute ephys pool, **not automatically 370 L2/3 IT cells**.
- The exact primary `N` is the intersection of (a) acute preparation, (b) L2/3 IT transcriptomic identity, (c) valid intrinsic electrophysiology/QC, and (d) the required stimulus protocol. Grok Build must calculate and publish this exact crosswalk before fitting.
- Keep the 43 culture electrophysiology cells as a separate preparation/sensitivity cohort; do not pool them into the primary acute fit.
- Retain transcriptomic supertype/depth/donor strata. Do not pool all L2/3 IT supertypes as one homogeneous cell type without a hierarchical or stratified analysis.
- Do not map Dalley transcriptomic supertypes 1:1 to Planert electrophysiological e-types without same-cell evidence.
- For an initial representative parameter profile, select a high-quality, fully cross-linked acute cell from the best-covered target supertype using a predeclared rule (e.g. nearest to within-supertype median feature vector); retain the broader cohort for fitting distributions and held-out validation.
- Split validation/test by whole donor where possible, never by sweeps from the same cell alone.

Supplementary references:

- Wilbers human fast-spiking records (`n=18` as reported in the review) are a separate inhibitory-loop physiology reference, not part of the pyramidal-cell fitting cohort.
- SST/Martinotti and VIP entries remain evidence placeholders where row-level, subtype-resolved human recordings are absent from the local data bundle. Do not invent human subtype parameter values. Use generic target-compartment inhibitory synapse configurations for v1 unit tests; label any animal-derived values `X1_CROSS_SPECIES`.
- VIP→SST is deferred as a human-calibrated mechanism; it may appear only as an explicitly animal-model-derived circuit hypothesis in later exploratory tests.

Data availability decision: copy the hash-matched Dalley 2026 and Berg 2021 source folders into the canonical ``<local-research-root>`\data\` tree if licensing/terms permit and disk space is adequate. Preserve originals, exact source folder structure where practical, original checksums, version/DOI/accession, license, retrieval date, and a file-level SHA-256 manifest. Do not overwrite existing files. Copy only the complete source packages required by the declared analyses; do not claim missing source data are present until hashes are checked on `I:`.

The AP-width display-dictionary/stored-value discrepancy must be resolved by inspecting raw NWB quantity metadata and values before conversion. Do not infer units from magnitude alone.

## 10. Solver and time-step decision

Use two numerical paths:

### A. High-accuracy reference path

- Use an adaptive high-accuracy ODE solver with event detection for parameter fitting and numerical reference traces.
- Start with DOP853 for non-stiff reduced AdEx/compartment cases; if stiffness or solver failure is observed, compare Radau/BDF. SciPy documents DOP853 as an order-8 explicit method recommended for high-precision non-stiff problems and Radau/BDF as implicit stiff solvers (SciPy `solve_ivp` documentation).
- Store tolerances and solver statistics with every fit.

### B. Fixed-step candidate production path

- Initial reference fixed step: `dt=0.1 ms`.
- Required convergence runs: `dt=0.1`, `0.05`, and `0.025 ms` on the same deterministic stimuli and seeds.
- Use a semi-implicit/backward-Euler solve for the linear passive membrane + axial-coupling subsystem with conductances frozen over a step.
- Update linear exponential states (STP recovery, receptor decay, eligibility decay) with exact exponential updates between events.
- Treat the AdEx exponential spike-initiation term with controlled substepping/event detection near threshold. An exponent cap is an overflow guard only; any cap activation in an otherwise valid subthreshold state is logged as a numerical warning/failure, not silently accepted as physiology.
- Interpolate or root-find spike threshold crossing time and use that timestamp for outgoing events.
- `0.25–0.5 ms` steps are speed/ablation experiments only and cannot be the correctness reference unless they independently pass convergence and timing tests.

Do not freeze final numerical error tolerances until the reference cohort and high-accuracy solution are available. Predeclare metrics and compare numerical error against both the high-accuracy solution and experimental variability.

## 11. Long-term learning rule decision

Use reward/teaching-modulated pair-based STDP with a synaptic eligibility trace as the **first LTP candidate**, separate from STP. It is an experiment-ready candidate, not a claim that this is the universal biological learning rule or the final AI learning algorithm.

For each synapse `i->j`, maintain presynaptic and postsynaptic traces `p_ij`, `r_ij`, and signed eligibility `e_ij`:

\[
\dot p_{ij}=-p_{ij}/\tau_{pre},\qquad
\dot r_{ij}=-r_{ij}/\tau_{post},\qquad
\dot e_{ij}=-e_{ij}/\tau_e.
\]

At a presynaptic spike, using left-limit traces:

\[
e_{ij}\leftarrow e_{ij}-A_-r_{ij}^{-},\qquad p_{ij}\leftarrow p_{ij}+1.
\]

At a postsynaptic spike:

\[
e_{ij}\leftarrow e_{ij}+A_+p_{ij}^{-},\qquad r_{ij}\leftarrow r_{ij}+1.
\]

At an externally supplied signed teaching/reward-prediction event `delta`:

\[
w_{ij}\leftarrow\operatorname{clip}\left(w_{ij}+\eta\,\delta\,e_{ij},w_{min},w_{max}\right).
\]

Rules:

- `delta` is a task-feedback/teaching signal; it is not the same variable as acetylcholine, mGluR, or any generic state neuromodulator.
- Receptor-specific/state modulators and plasticity teaching signals must be separate interfaces.
- `w` is the only long-term efficacy variable; learning never changes `u`, `x`, or the presynaptic release event already queued.
- Weight bounds are mandatory. Initial bound values and learning rates are `E1_ENGINEERING` until fitted/tested.
- Benchmark 5 uses a delayed signed teaching/reward event to test association and credit assignment. Compare with fixed-weight, STP-only, conventional Hebbian, and matched backprop-trained baselines as appropriate.
- Benchmark 7 (continual retention) is not considered solved by this rule. Consolidation/replay/homeostatic mechanisms are separate later experiments; do not claim catastrophic-forgetting resistance until tested.

The three-factor/eligibility-trace basis is supported as a theoretical learning family; see review *Neuromodulated Spike-Timing-Dependent Plasticity, and Theory of Three-Factor Learning Rules*, DOI `10.3389/fncir.2015.00085`.

## 12. Graded-output scope

The v1 output interface must be extensible to two output forms:

- `SpikeEvent`: timestamped discrete output (implemented and tested in v1).
- `GradedSignal`: continuous output (interface reserved; implementation and biological validation deferred to v1.1).

The v1 cortical reference and initial network experiments use spike output. Do not claim v1 supports photoreceptor-like or bipolar graded-output behavior until the continuous mode is implemented and tested.

## 13. Numerical stress-test and implementation gate

Accept the proposed 19-test suite as the pre-network gate, subject to the complete test definitions being included in the review deliverables. The tests must cover at minimum:

- dimensional/unit consistency and current-sign tests;
- resting-state stability and bounded variables;
- passive single-compartment analytic response;
- coupled-compartment current conservation and convergence;
- threshold crossing and spike timestamp refinement;
- AIS-only refractory/reset semantics;
- events arriving during refractory;
- STP bounds, exact recovery and paired-pulse/train behavior;
- delay queue ordering, simultaneous arrivals and no lost/duplicate events;
- receptor conductance non-negativity and reversal-potential sign behavior;
- NMDA magnesium-block monotonicity and voltage dependence;
- LTP bounds, eligibility decay, signed teaching events, and separation from STP;
- solver/time-step convergence and deterministic reproducibility.

Network execution is gated on all component numerical tests passing. Threshold tolerances must be frozen from the high-accuracy numerical reference and empirical recording variability, not invented after observing outcomes.

## 14. Disposition of the 11 blockers and remaining review qualifications

The decisions above resolve the 11 blockers reported in the Grok Build readiness summary. The 13 recommended clarifications were not individually enumerated in the summary supplied to this review; Grok Build must append their individual disposition (resolved/deferred/not applicable) before declaring the specification freeze gate complete. The nine previously clean items may remain accepted if unchanged in the reviewed source.

The actual Stage 4 review files and local I-drive datasets were not independently re-opened in this chat. The cohort counts and dataset-copy status above are therefore recorded as reported by Grok Build and require local manifest/hash verification before parameter fitting.

## 15. Implementation sequence authorized after the specification is amended

1. Update the mathematical specification with these decisions and remove contradictory definitions.
2. Verify/copy Dalley 2026 and Berg 2021 source packages to the canonical `I:` data tree; resolve the AP-width units; calculate the exact primary acute L2/3 IT crosswalk count.
3. Freeze parameter provenance and the reference cohort; freeze solver settings and test tolerances after convergence/reference runs.
4. Implement neuron core and its unit/numerical tests.
5. Implement synapse core and event-order/STP tests.
6. Run the complete 19-test component stress gate before a network simulation.
7. Integrate a very small network and only then activate the optional learning rule and seven capability benchmarks.

**Decision:** Proceed with the v1 mathematical specification amendment and implementation preparation. Do not yet claim a fully frozen, biologically fitted specification; actual reference-cell intersection, AP-width unit verification, solver convergence, learning-rule parameters, and the 13 clarification dispositions remain explicit gates.

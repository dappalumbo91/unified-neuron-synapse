# Unified Artificial Neuron v1.0 — Mathematical Specification

**Version:** 1.0 (Amended from Draft per Implementation-Readiness Decisions v1.0)
**Author:** Damian Arthur Palumbo
**Date:** 2026-12-27
**Status:** Architecture approved; provisional test parameters used for component verification prior to empirical cohort fitting.

## 1. Canonical Unit System & Sign Convention (Decision 8)

All equations, parameters, state variables, and interfaces use **one single unit system**:
- Membrane / reversal potential ($V, E$): `mV`
- Time ($t, \Delta t, \tau, d$): `ms`
- Conductance ($g, \bar{g}, g_L, g_{cq}$): `nS` ($1\ \mathrm{nS}\cdot 1\ \mathrm{mV} = 1\ \mathrm{pA}$)
- Capacitance ($C$): `pF` ($1\ \mathrm{pF}\cdot 1\ \mathrm{mV} / 1\ \mathrm{ms} = 1\ \mathrm{pA}$)
- Current ($I, w_A, b_A$): `pA` (outward-positive for membrane and synaptic currents)
- Adaptation coupling ($a_A$): `nS`
- Extracellular $[\mathrm{Mg}^{2+}]_o$: `mM` (default `1.0 mM`)

All competing unit systems (`nA / nF / uS`) from earlier draft notes are eliminated.

## 2. Compartment Topology & Membrane Equations (Decisions 1, 3, 6, 7; Clarifications A09–A13)

$K$ counts **dendritic compartments** only:
- `P0`: 1 compartment (`soma`) — conventional point-neuron baseline
- `K=1`: 3 compartments (`dend_0`, `soma`, `ais`) — not a point neuron
- `K=2`: 4 compartments (`dend_0`, `dend_1`, `soma`, `ais`) — initial default
- `K=4`: 6 compartments (`dend_0..3`, `soma`, `ais`)

Default coupling is symmetric star ($g_{cq} = g_{qc} > 0$): dendrites $\leftrightarrow$ soma $\leftrightarrow$ AIS.

For each compartment $c$:
$$C_c \frac{dV_c}{dt} = -g_{L,c}(V_c - E_{L,c}) + \sum_{q \in \mathcal{N}(c)} g_{cq}(V_q - V_c) - I_{\text{active},c} - \sum_r g_{r,c}(t)\, B_r(V_c)\, (V_c - E_r) + I_{\text{ext},c}(t)$$

- **Conductance handoff (Decision 1):** Synapse outputs $g_{e,r}(t) = \bar{g}_{e,r}\, w_e\, s_{e,r}(t)$ in `nS`. Neuron evaluates $B_r(V_c)$ and $I_{e,r} = g_{e,r} B_r(V_c)(V_c - E_r)$ and subtracts this outward-positive current.
- **NMDA $\mathrm{Mg}^{2+}$ block (Decision 7):** Jahr–Stevens approximation (separate from receptor kinetics):
  $$B_{\text{NMDA}}(V) = \frac{1}{1 + \frac{[\mathrm{Mg}^{2+}]_o}{3.57} e^{-0.062 V}}$$
  For AMPA and GABA_A, $B_r(V) \equiv 1$.
- **Candidate dendritic modes (A13):** `linear`, `gidon_dcaap` (graded bell-shaped Ca2+ dCaAP), `gooch_na` (propagating Na+ dendritic spike).
- **AIS spike initiation (Decision 3):** AdEx equation at AIS only. On $V_A \ge V_{\text{peak}}$: record exact spike timestamp, reset AIS ($V_A \leftarrow V_{\text{reset}}$), increment AIS adaptation ($w_A \leftarrow w_A + b_A$), clamp AIS refractory for $t_{\text{ref}}$ while soma, dendrites, $w_A$, and synapses continue integrating. Soma is **not** reset with AIS (optional calibrated soma propagation pulse; dendritic backpropagation disabled by default in v1.0).
- **Graded output (Decision 5):** Discrete spike output in executable v1.0; `graded_output()` interface reserved for v1.1.

## 3. Dynamic Synapse v1.0 (Decisions 1, 2, 4; Clarifications A15–A17)

- Exactly one non-negative long-term weight $w_e \ge 0$ scales maximal conductance once: $g_{e,r}(t) = \bar{g}_{e,r}\, w_e\, s_{e,r}(t)$.
- Polarity is strictly determined by receptor type and reversal potential ($E_{\text{AMPA}} = E_{\text{NMDA}} = 0\ \mathrm{mV}$, $E_{\text{GABA}_A} = -75\ \mathrm{mV}$).
- Tsodyks–Markram STP $(u, x) \in [0, 1]^2$ evolves independently of $w_e$, with explicit `facilitation_enabled` flag (when `False`, $u \equiv U$).
- **Event ordering (Decision 4):** At presynaptic spike $t_{\text{pre}}$, decay $(u, x)$, update $u^+ = u + U(1-u)$ (if facilitation enabled), compute $q = u^+ x$, deplete $x^+ = x - q$, **capture $w_e(t_{\text{pre}})$**, and enqueue arrival $(t_{\text{pre}} + d_{ij},\ q,\ w_{\text{captured}})$ with $d_{ij} \ge \Delta t$. At arrival, decay $s_{e,r}$ analytically and apply jump $s_{e,r} \leftarrow s_{e,r} + q$, accumulating simultaneous events deterministically.

## 4. Pluggable Three-Factor STDP Learning Rule (Decision 11)

- States $(p_{ij}, r_{ij}, e_{ij})$ with exact exponential decay $\dot{p}=-p/\tau_{\text{pre}}$, $\dot{r}=-r/\tau_{\text{post}}$, $\dot{e}=-e/\tau_e$.
- At pre spike: $e \leftarrow e - A_- r$, **then** $p \leftarrow p + 1$.
- At post spike: $e \leftarrow e + A_+ p$, **then** $r \leftarrow r + 1$.
- On signed modulator $\delta$: $w_{ij} \leftarrow \operatorname{clip}(w_{ij} + \eta\, \delta\, e_{ij}, w_{\min}, w_{\max})$.
- Never mutates STP variables $(u, x)$.

## 5. Modulation (OP-4a), Disinhibition (OP-4b), and Sparse Graph (OP-5)

- Separate typed channels `ach_nicotinic` and `mglur_group1` (never collapsed to one scalar).
- `VIP -> SST -> Pyr` instantiated as 3 configured `UnifiedNeuronV1` neurons + 2 inhibitory `DynamicSynapseV1` edges (tagged `animal_model_causal`).
- Sparse directed connectivity stored as external COO graph.

## 6. Solver & Numerical Verification Protocol (Decision 10; Clarification A21)

- Reference solver: SciPy `solve_ivp` (`DOP853` non-stiff; `Radau`/`BDF` stiff).
- Production solver: Backward Euler passive coupled compartments + exact exponential synaptic/eligibility updates + controlled AdEx substepping around threshold; reference $\Delta t = 0.1\ \mathrm{ms}$, convergence verified at $0.1 / 0.05 / 0.025\ \mathrm{ms}$; mandatory 19-test numerical stress gate prior to network experiments.
- Open empirical boundaries: Eyal vs. Gooch $C_m$ disagreement kept explicitly open; SST/VIP kept as evidence-limited placeholders.

# Unified Artificial Neuron v1.0 — Dispositions of the 13 Recommended Clarifications (A09–A21)

| ID | Topic | Disposition | v1.0 Resolution |
|---|---|---|---|
| **A09** | Axial symmetry and topology | **Resolved in v1.0** | Enforced symmetric $g_{cq} = g_{qc} > 0$. Default star topology (dendrites $\leftrightarrow$ soma $\leftrightarrow$ AIS); no direct dendrite–dendrite coupling in v1.0. |
| **A10** | `I_active` sign convention | **Resolved in v1.0** | Outward-positive `I_active,c`, subtracted in $C_c dV_c/dt$. Reconciled with living record §20.3. |
| **A11** | Expansion of `I_ax,A` and `I_syn,A` at AIS | **Resolved in v1.0** | Explicitly expanded in §2 with optional `I_ext,A(t)`. |
| **A12** | Placement and units of adaptation `w_A` | **Resolved in v1.0** | Placed at AIS ($a_A$ in `nS`, $b_A$ in `pA`, $\tau_{w,A}$ in `ms`); documented as reduced modelling choice; somatic placement optional ablation. |
| **A13** | Mathematical closure of dendritic nonlinear modes | **Resolved in v1.0** | Closed forms implemented in `compartments/` for `linear`, `gidon_dcaap`, and `gooch_na`. |
| **A14** | Reduced somatic divisive normalization | **Resolved in v1.0** | Defined on output rate with $g_{\text{ref}} = g_{L,s}$; conductance-based inhibition remains physical foundation. |
| **A15** | Purely depressing STP flag, initial conditions, bounds | **Resolved in v1.0** | Explicit `facilitation_enabled` flag ($u \equiv U$ when `False`); $u(0)=U, x(0)=1, s(0)=0$; bounds $[0, 1]$. |
| **A16** | Receptor activation `s` normalization | **Resolved in v1.0** | Un-normalized dimensionless `s` for single-exp ($A_{e,r}=1$); peak-normalized factor $f_{\text{norm}}$ for bi-exp so $q=1$ peaks at $s=1$. |
| **A17** | Stochastic synaptic release | **Deferred to v1.1** | Disabled in v1.0 deterministic core; binomial interface reserved for v1.1. |
| **A18** | Typed `OP-4a` neuromodulation channels | **Resolved in v1.0** | Separate bounded channels `ach_nicotinic` and `mglur_group1` in `modulation/`. |
| **A19** | `OP-4b` reduced disinhibition gate units | **Resolved in v1.0** | Primary implementation is full 3-neuron `VIP -> SST -> Pyr` circuit; optional reduced gate uses $a_{\text{VIP}} \in [0,1]$ and $\alpha$ in `nS`. |
| **A20** | Sparse graph schema and electrical edges | **Resolved in v1.0 (electrical deferred)** | External COO edge table in `network/`; gap-junction electrical edges deferred beyond v1.0 core. |
| **A21** | Numerical convergence and boundedness tolerances | **Resolved via Gate C measurement** | Grounded in SciPy `DOP853`/`Radau` comparisons across $0.1 / 0.05 / 0.025\ \mathrm{ms}$, recorded in `docs/validation/`. |

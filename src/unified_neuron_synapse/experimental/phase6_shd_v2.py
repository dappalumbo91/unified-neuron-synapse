"""Phase 6 SHD v2 — Audit-Driven Rebuild on Core UnifiedNeuronV1 (Opt-In, CPU float64).

Rebuilds the Phase 6 SHD speech network in four verifiable, opt-in stages addressing
every root cause identified in docs/validation/V0_8_0_SYSTEM_AUDIT_20270101.md:

  Step 1 (Core Neuron): Direct use of UnifiedNeuronV1's implicit Backward Euler
      Schur-complement star solver with validated Dalley et al. (2026) / Gate A
      human L2/3 IT parameters (AdEx & minimal_na with restored w_a). Zero explicit
      Forward Euler and zero silent voltage clamps (loud OOB/non-finite error guard).
  Step 2 (Spike-Only Readout): Strictly discrete-spike downstream communication via
      biologically cited filtered spike traces (AMPA-like 10 ms + NMDA-like 60 ms),
      with zero access to subthreshold dendritic, somatic, or AIS voltages.
  Step 3 (Per-Synapse Credit Assignment): Local three-factor e-prop eligibility traces
      with finite exponential decay (tau_e = 200 ms; Gerstner et al. 2018 PMID 30108488;
      Fremaux & Gerstner 2016 PMID 26834568; Yagishita et al. 2014 PMID 25258080;
      Bellec et al. 2020 DOI 10.1038/s41467-020-17236-y) and per-neuron error-signed
      broadcast feedback (symmetric or fixed random feedback alignment, Lillicrap et al.
      2016 DOI 10.1038/ncomms13276). No global scalar modulator, no dopamine/NE/attention
      scalars.
  Step 4 (Recurrence + PV Interneurons): 80/20 E/I cortical microcircuit with explicit
      fast-spiking PV inhibitory interneurons (Markram et al. 2015 PMID 26451489;
      Tremblay et al. 2016 PMID 27477017; Billeh et al. 2020 PMID 32142651; Campagnola
      et al. 2022 PMID 35271334; Wehr & Zador 2003 PMID 14647382) and ~15% local E->E
      recurrence (Seeman et al. 2018 PMID 30251955), justified by the audit's
      demonstrated need (depolarization block and early runaway bursts).

Legacy phase6_shd.py and the default engine remain strictly unchanged.
Open disagreements (Eyal 2016 vs Gooch 2022 C_m; Gidon dCaAP vs Gooch Na+) remain open.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import DendriticMode, NeuronConfig, PrecisionPolicy, PrecisionPolicyError, SolverConfig, SpikeMode
from ..neuron.unified_neuron import UnifiedNeuronV1
from .phase6_shd import SHD_NUM_CHANNELS, SHD_NUM_CLASSES, SHDSample, bin_shd_spikes, validate_phase6_seed


class NumericalStabilityError(RuntimeError):
    """Raised immediately when any compartment voltage leaves bounds or becomes non-finite."""


CreditMode = Literal["frozen", "eprop_symmetric", "eprop_random_fa"]


@dataclass
class Phase6SHDV2Config:
    """Opt-in Phase 6 SHD v2 configuration built on core UnifiedNeuronV1 (CPU float64)."""

    name: str = "Phase6_SHD_V2_Core"
    num_input_channels: int = SHD_NUM_CHANNELS
    raw_input_channels: int = SHD_NUM_CHANNELS
    num_classes: int = SHD_NUM_CLASSES

    # Excitatory UAN population (80% of microcircuit when PV enabled)
    num_neurons: int = 64
    num_dendrites: int = 4
    fan_in_per_dendrite: int = 32
    area_conserved: bool = True

    # Core UnifiedNeuronV1 solver & timing (CPU float64 strictly enforced)
    duration_ms: float = 1000.0
    dt_ms: float = 1.0
    ais_mode: SpikeMode = "adex"
    adex_substeps: int = 8
    minimal_na_substeps: int = 20  # sub_dt = 0.05 ms at dt=1.0 ms (resolves tau_m_min=0.0604 ms)
    dendritic_mode: DendriticMode = "linear"
    use_v061_gate_a_ais: bool = False  # False = canonical NeuronConfig defaults; True = v0.6.1 K2 calibrated AIS

    # Synaptic & STP parameters (human L2/3 cited: Molnar 2008, Testa-Silva 2014, Seeman 2018)
    g_bar_ampa_total_nS: float = 48.0
    nmda_enabled: bool = False
    g_bar_nmda_total_nS: float = 8.0
    tau_ampa_decay_ms: float = 5.0
    tau_nmda_decay_ms: float = 60.0
    stp_enabled: bool = True
    stp_u_baseline: float = 0.25
    stp_tau_d_ms: float = 200.0
    stp_tau_f_ms: float = 50.0
    input_divisive_norm: bool = False  # Opt-in biological brainstem/cochlear gain control (Carandini & Heeger 2012)

    # Step 2: Strictly spike-only downstream readout (zero subthreshold voltage access)
    readout_windows: int = 5
    tau_ro_fast_ms: float = 15.0
    tau_ro_slow_ms: float = 80.0
    lr_readout: float = 0.01
    l2_readout: float = 1e-4

    # Step 3: Per-synapse three-factor e-prop credit assignment (Bellec 2020; Gerstner 2018)
    credit_mode: CreditMode = "eprop_symmetric"
    eta_syn: float = 0.02
    tau_pre_ms: float = 20.0
    tau_e_ms: float = 200.0
    surrogate_beta: float = 0.25  # Fast-sigmoid slope (1/mV) around AIS threshold
    w_min: float = 0.0
    w_max: float = 4.0
    use_adam_updates: bool = True  # Deterministic float64 local adaptive step scaling
    # Opt-in Refinement B: van Rossum et al. (2000) multiplicative soft bounds & Turrigiano (2008) synaptic scaling
    soft_weight_bounds: bool = False
    homeostatic_scaling_enabled: bool = False
    homeostatic_target_spikes_per_neuron: float = 1.0
    homeostatic_rate: float = 0.01

    # Step 4: Recurrent E->E + 80/20 Fast-Spiking PV Interneurons
    recurrence_pv_enabled: bool = False
    p_ee: float = 0.15       # Human L2/3 local E->E (Seeman et al. 2018 PMID 30251955)
    p_in_pv: float = 0.20    # Feedforward cochlear->PV (Wehr & Zador 2003 PMID 14647382)
    p_epv: float = 0.45      # E->PV (Campagnola et al. 2022 PMID 35271334)
    p_pve: float = 0.50      # PV->E somatic GABA_A (Campagnola et al. 2022)
    p_pvpv: float = 0.40     # PV->PV self-stabilization (Billeh et al. 2020 PMID 32142651)
    g_bar_ee_total_nS: float = 12.0
    g_bar_in_pv_total_nS: float = 24.0
    g_bar_epv_total_nS: float = 18.0
    g_bar_pve_total_nS: float = 14.0
    g_bar_pvpv_total_nS: float = 10.0
    tau_gaba_pv_ms: float = 6.0
    tau_ampa_pv_ms: float = 3.0
    e_gaba_mV: float = -75.0
    pv_ff_delay_ms: float = 2.0  # Wehr & Zador (2003) ~2 ms feedforward inhibition lag

    # Loud numerical stability guard (never silently clamp!)
    v_guard_min_mV: float = -120.0
    v_guard_max_mV: float = 80.0
    precision_mode: str = "cpu_float64"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Single source of truth for the Phase 6 SHD v2 benchmark best arm
# (Step4_AdEx_RecPV_NMDA_DivNorm_Eprop, seeds 62001-62003, ledger entry 74).
# The benchmark runner, the parallel seed worker and the refinement worker all
# build their configs from these definitions, so an "Anchor" cannot drift from
# the benchmark arm again (see the 2027-01-01 amendment in
# docs/validation/V0_8_0_PHASE6_SHD_V2_REFINEMENT_PREREG_20270101.md).
# ---------------------------------------------------------------------------
SHD_V2_BENCHMARK_BEST_ARM_NAME = "Step4_AdEx_RecPV_NMDA_DivNorm_Eprop"

SHD_V2_BENCHMARK_ARM_SPECS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    (
        "Step2_AdEx_SpikeOnly_Frozen",
        dict(
            ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
            credit_mode="frozen", eta_syn=0.0, recurrence_pv_enabled=False,
        ),
    ),
    (
        "Step3_AdEx_SpikeOnly_Eprop",
        dict(
            ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
            credit_mode="eprop_symmetric", eta_syn=0.03, recurrence_pv_enabled=False,
        ),
    ),
    (
        "Step4_AdEx_RecPV_Frozen",
        dict(
            ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
            credit_mode="frozen", eta_syn=0.0, recurrence_pv_enabled=True,
            g_bar_pve_total_nS=14.0,
        ),
    ),
    (
        "Step4_AdEx_RecPV_Eprop",
        dict(
            ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
            credit_mode="eprop_symmetric", eta_syn=0.03, recurrence_pv_enabled=True,
            g_bar_pve_total_nS=14.0,
        ),
    ),
    (
        SHD_V2_BENCHMARK_BEST_ARM_NAME,
        dict(
            ais_mode="adex", adex_substeps=4, use_v061_gate_a_ais=True,
            credit_mode="eprop_symmetric", eta_syn=0.03, recurrence_pv_enabled=True,
            g_bar_pve_total_nS=14.0, nmda_enabled=True, input_divisive_norm=True,
        ),
    ),
)


def shd_v2_benchmark_arm_specs() -> List[Tuple[str, Dict[str, Any]]]:
    """Fresh copies of the benchmark arm specs (name, kwargs), in benchmark order."""
    return [(name, dict(kw)) for name, kw in SHD_V2_BENCHMARK_ARM_SPECS]


def shd_v2_benchmark_best_arm_kwargs() -> Dict[str, Any]:
    """Fresh copy of the kwargs of the benchmark best arm."""
    for name, kw in SHD_V2_BENCHMARK_ARM_SPECS:
        if name == SHD_V2_BENCHMARK_BEST_ARM_NAME:
            return dict(kw)
    raise KeyError(SHD_V2_BENCHMARK_BEST_ARM_NAME)


def make_shd_v2_benchmark_best_arm_config(name: Optional[str] = None, **overrides: Any) -> "Phase6SHDV2Config":
    """Benchmark best-arm config; overrides add only an arm's own change (e.g. a refinement)."""
    kw = shd_v2_benchmark_best_arm_kwargs()
    kw.update(overrides)
    return Phase6SHDV2Config(name=name or SHD_V2_BENCHMARK_BEST_ARM_NAME, **kw)


def shd_v2_config_differences(a: Dict[str, Any], b: Dict[str, Any], ignore: Sequence[str] = ("name",)) -> Dict[str, Any]:
    """Field-by-field differences between two saved config dicts.

    Fields absent from one side (added by later opt-in refinements) are filled with the
    current dataclass default, which is the value the older code effectively ran with.
    """
    defaults = Phase6SHDV2Config().to_dict()
    out: Dict[str, Any] = {}
    for k in sorted(set(a) | set(b) | set(defaults)):
        if k in ignore:
            continue
        va = a.get(k, defaults.get(k, "<absent>"))
        vb = b.get(k, defaults.get(k, "<absent>"))
        if va != vb:
            out[k] = [va, vb]
    return out


@dataclass(frozen=True)
class Phase6SHDV2Accounting:
    """Explicit parameter accounting separating synaptic and readout trainable parameters."""

    input_synaptic_params: int
    recurrent_synaptic_params: int
    synaptic_trainable_params: int
    readout_trainable_params: int
    stored_trainable_params: int
    readout_feat_dim: int
    num_excitatory_neurons: int
    num_pv_interneurons: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def build_validated_neuron_config(cfg: Phase6SHDV2Config) -> Tuple[NeuronConfig, SolverConfig]:
    """Construct canonical validated NeuronConfig & SolverConfig (zero parameter drift)."""
    base = NeuronConfig()
    scale = (2.0 / cfg.num_dendrites) if (cfg.area_conserved and cfg.num_dendrites > 2) else 1.0

    # Canonical Dalley et al. (2026) / Gate A human L2/3 IT parameters
    v_thresh = base.v_thresh_ais_mV
    delta_t = base.delta_t_ais_mV
    a_ais = base.a_ais_nS
    b_ais = base.b_ais_pA
    tau_w = base.tau_w_ais_ms
    g_sa = base.g_axial_soma_ais_nS

    if cfg.use_v061_gate_a_ais:
        # configs/parameter_profiles/human_acute_l23_it_k2_calibrated_v0.6.1.json
        v_thresh = base.v_thresh_ais_mV - 2.5
        delta_t = 2.5
        a_ais = 0.0
        b_ais = 10.0
        tau_w = 200.0
        g_sa = 100.0

    ncfg = NeuronConfig(
        num_dendrites=int(cfg.num_dendrites),
        point_neuron=False,
        dendritic_mode=cfg.dendritic_mode,
        spike_mode=cfg.ais_mode,
        c_dend_pF=base.c_dend_pF * scale,
        c_soma_pF=base.c_soma_pF,
        c_ais_pF=base.c_ais_pF,
        g_leak_dend_nS=base.g_leak_dend_nS * scale,
        g_leak_soma_nS=base.g_leak_soma_nS,
        g_leak_ais_nS=base.g_leak_ais_nS,
        e_leak_mV=base.e_leak_mV,
        g_axial_dend_soma_nS=base.g_axial_dend_soma_nS * scale,
        g_axial_soma_ais_nS=g_sa,
        v_thresh_ais_mV=v_thresh,
        delta_t_ais_mV=delta_t,
        v_peak_ais_mV=base.v_peak_ais_mV,
        v_reset_ais_mV=base.v_reset_ais_mV,
        t_ref_ms=base.t_ref_ms,
        a_ais_nS=a_ais,
        b_ais_pA=b_ais,
        tau_w_ais_ms=tau_w,
        e_ampa_mV=base.e_ampa_mV,
        e_nmda_mV=base.e_nmda_mV,
        e_gaba_a_mV=cfg.e_gaba_mV,
        mg_mM=base.mg_mM,
        minimal_na_substeps=int(cfg.minimal_na_substeps),
    )
    scfg = SolverConfig(
        dt_ms=float(cfg.dt_ms),
        adex_substeps=int(cfg.adex_substeps),
        dtype="float64",
    )
    return ncfg, scfg


class Phase6SHDV2Network:
    """Batched CPU float64 UAN speech microcircuit built directly on UnifiedNeuronV1."""

    def __init__(self, config: Phase6SHDV2Config, seed: int) -> None:
        self.cfg = config
        self.seed = int(seed)

        self.policy = PrecisionPolicy(mode=config.precision_mode)
        if self.policy.mode != "cpu_float64":
            raise PrecisionPolicyError("Phase 6 SHD v2 enforces cpu_float64 during CPU perfection phase.")

        self.device = torch.device("cpu")
        self.dtype = torch.float64
        self.rng = np.random.default_rng(self.seed)

        self.N = int(config.num_neurons)
        self.N_pv = max(4, self.N // 4) if config.recurrence_pv_enabled else 0  # 80/20 E/I
        self.K = int(config.num_dendrites)
        self.F = min(int(config.fan_in_per_dendrite), int(config.num_input_channels))
        self.C_in = int(config.num_input_channels)
        self.C_out = int(config.num_classes)
        self.W_win = int(config.readout_windows)
        self.n_steps = int(round(config.duration_ms / config.dt_ms))

        self.neuron_cfg, self.solver_cfg = build_validated_neuron_config(config)
        # Threshold used for local surrogate pseudo-derivative (exact AIS threshold)
        self.v_surr_thresh = (
            -38.0 if self.neuron_cfg.spike_mode == "minimal_na" else float(self.neuron_cfg.v_thresh_ais_mV)
        )

        # Sparse tonotopic + broad spectral input connectivity [N, K, F]
        conn = np.zeros((self.N, self.K, self.F), dtype=np.int64)
        centers = np.linspace(0, self.C_in - 1, self.N)
        for ni in range(self.N):
            c0 = centers[ni]
            for ki in range(self.K):
                n_loc = max(1, (3 * self.F) // 4)
                n_broad = self.F - n_loc
                band_center = (c0 + (ki - (self.K - 1) / 2.0) * (self.C_in / max(8, self.N))) % self.C_in
                std_ch = max(4.0, self.C_in / 14.0)
                loc_draws = np.round(self.rng.normal(band_center, std_ch, size=n_loc * 4)).astype(np.int64) % self.C_in
                uniq_loc: List[int] = []
                seen = set()
                for ch in loc_draws:
                    ci = int(ch)
                    if ci not in seen:
                        seen.add(ci)
                        uniq_loc.append(ci)
                        if len(uniq_loc) == n_loc:
                            break
                while len(uniq_loc) < n_loc:
                    ci = int(self.rng.integers(0, self.C_in))
                    if ci not in seen:
                        seen.add(ci)
                        uniq_loc.append(ci)
                broad_list: List[int] = []
                while len(broad_list) < n_broad:
                    ci = int(self.rng.integers(0, self.C_in))
                    if ci not in seen:
                        seen.add(ci)
                        broad_list.append(ci)
                conn[ni, ki, :] = np.array(uniq_loc + broad_list, dtype=np.int64)

        self.conn_idx = torch.tensor(conn, dtype=torch.long, device=self.device)  # [N, K, F]
        self.g_bar_ampa_edge = float(config.g_bar_ampa_total_nS) / float(self.F)
        self.g_bar_nmda_edge = (
            float(config.g_bar_nmda_total_nS) / float(self.F) if config.nmda_enabled else 0.0
        )

        # Trainable input synaptic weights [N, K, F]
        w_init = np.clip(self.rng.normal(1.0, 0.25, size=(self.N, self.K, self.F)), config.w_min, config.w_max)
        self.w_in = torch.tensor(w_init, dtype=self.dtype, device=self.device)

        # Step 4: Recurrent E->E and 80/20 PV inhibitory microcircuit connectivity
        self.has_rec_pv = bool(config.recurrence_pv_enabled)
        if self.has_rec_pv:
            ee_mask = (self.rng.random((self.N, self.N)) < config.p_ee).astype(np.float64)
            np.fill_diagonal(ee_mask, 0.0)
            self.ee_mask = torch.tensor(ee_mask, dtype=self.dtype, device=self.device)
            # Assign each E->E synapse deterministically to a dendritic branch k in [0, K-1]
            self.ee_branch = torch.tensor(
                self.rng.integers(0, self.K, size=(self.N, self.N)), dtype=torch.long, device=self.device
            )
            ee_deg = max(1.0, float(ee_mask.sum(axis=1).mean()))
            self.g_bar_ee_edge = float(config.g_bar_ee_total_nS) / ee_deg
            self.g_bar_ee_nmda_edge = (0.25 * self.g_bar_ee_edge) if config.nmda_enabled else 0.0
            w_ee_init = np.clip(self.rng.normal(0.5, 0.15, size=(self.N, self.N)), config.w_min, config.w_max) * ee_mask
            self.w_ee = torch.tensor(w_ee_init, dtype=self.dtype, device=self.device)

            # Fixed biologically calibrated PV connectivity (feedforward + feedback + PV->PV)
            in_pv_mask = (self.rng.random((self.N_pv, self.C_in)) < config.p_in_pv).astype(np.float64)
            in_pv_deg = max(1.0, float(in_pv_mask.sum(axis=1).mean()))
            self.w_in_pv = torch.tensor(
                in_pv_mask * (float(config.g_bar_in_pv_total_nS) / in_pv_deg), dtype=self.dtype, device=self.device
            )

            epv_mask = (self.rng.random((self.N_pv, self.N)) < config.p_epv).astype(np.float64)
            epv_deg = max(1.0, float(epv_mask.sum(axis=1).mean()))
            self.w_epv = torch.tensor(
                epv_mask * (float(config.g_bar_epv_total_nS) / epv_deg), dtype=self.dtype, device=self.device
            )

            pve_mask = (self.rng.random((self.N, self.N_pv)) < config.p_pve).astype(np.float64)
            pve_deg = max(1.0, float(pve_mask.sum(axis=1).mean()))
            self.w_pve = torch.tensor(
                pve_mask * (float(config.g_bar_pve_total_nS) / pve_deg), dtype=self.dtype, device=self.device
            )

            pvpv_mask = (self.rng.random((self.N_pv, self.N_pv)) < config.p_pvpv).astype(np.float64)
            np.fill_diagonal(pvpv_mask, 0.0)
            pvpv_deg = max(1.0, float(pvpv_mask.sum(axis=1).mean()))
            self.w_pvpv = torch.tensor(
                pvpv_mask * (float(config.g_bar_pvpv_total_nS) / pvpv_deg), dtype=self.dtype, device=self.device
            )
            self._n_ee_params = int(ee_mask.sum())
        else:
            self.ee_mask = None
            self.w_ee = None
            self._n_ee_params = 0

        # Step 2: Strictly spike-only readout: [W_win * 2 * N] (fast + slow filtered spike traces)
        self.feat_dim = 2 * self.W_win * self.N
        # Small deterministic init for readout so symmetric feedback B = W_ro^T is non-zero from step 1
        ro_scale = 1.0 / math.sqrt(self.feat_dim)
        self.ro_W = torch.tensor(
            self.rng.normal(0.0, ro_scale, size=(self.C_out, self.feat_dim)), dtype=self.dtype, device=self.device
        )
        self.ro_b = torch.zeros((self.C_out,), dtype=self.dtype, device=self.device)

        # Optional fixed random feedback alignment matrix B_rand [C_out, 2 * W_win * N] (Lillicrap 2016)
        self.B_rand = torch.tensor(
            self.rng.normal(0.0, ro_scale, size=(self.C_out, self.feat_dim)), dtype=self.dtype, device=self.device
        )

        # Deterministic float64 local adaptive step-size accumulators (Adam moments)
        self._opt_step = 0
        self._m_ro_W = torch.zeros_like(self.ro_W)
        self._v_ro_W = torch.zeros_like(self.ro_W)
        self._m_ro_b = torch.zeros_like(self.ro_b)
        self._v_ro_b = torch.zeros_like(self.ro_b)
        self._m_w_in = torch.zeros_like(self.w_in)
        self._v_w_in = torch.zeros_like(self.w_in)
        if self.has_rec_pv and self.w_ee is not None:
            self._m_w_ee = torch.zeros_like(self.w_ee)
            self._v_w_ee = torch.zeros_like(self.w_ee)

        # Loud stability telemetry counters
        self.oob_events: int = 0
        self.nonfinite_events: int = 0

    def accounting(self) -> Phase6SHDV2Accounting:
        in_syn = int(self.w_in.numel())
        rec_syn = int(self._n_ee_params)
        syn_tot = in_syn + rec_syn
        ro_tot = int(self.ro_W.numel() + self.ro_b.numel())
        return Phase6SHDV2Accounting(
            input_synaptic_params=in_syn,
            recurrent_synaptic_params=rec_syn,
            synaptic_trainable_params=syn_tot,
            readout_trainable_params=ro_tot,
            stored_trainable_params=syn_tot + ro_tot,
            readout_feat_dim=self.feat_dim,
            num_excitatory_neurons=self.N,
            num_pv_interneurons=self.N_pv,
        )

    def _check_voltage_stability(self, v: torch.Tensor, label: str) -> None:
        if not bool(torch.isfinite(v).all()):
            self.nonfinite_events += 1
            raise NumericalStabilityError(f"Non-finite voltage detected in {label}.")
        v_min = float(v.min().item())
        v_max = float(v.max().item())
        if v_min < self.cfg.v_guard_min_mV or v_max > self.cfg.v_guard_max_mV:
            self.oob_events += 1
            raise NumericalStabilityError(
                f"Voltage out of bounds in {label}: [{v_min:.2f}, {v_max:.2f}] mV "
                f"outside [{self.cfg.v_guard_min_mV}, {self.cfg.v_guard_max_mV}] mV."
            )

    def _step_pv_implicit(
        self,
        v_pv: torch.Tensor,
        w_pv: torch.Tensor,
        ref_pv: torch.Tensor,
        g_exc_pv: torch.Tensor,
        g_inh_pv: torch.Tensor,
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Implicit Backward Euler step for fast-spiking PV interneurons (Billeh 2020; Campagnola 2022)."""
        c_pv = 60.0
        g_l_pv = 5.0
        e_l_pv = -70.0
        v_t_pv = -42.0
        v_rst_pv = -60.0
        t_ref_pv = 1.5
        b_pv = 5.0
        tau_w_pv = 50.0
        exp_w = math.exp(-dt / tau_w_pv)

        in_ref = ref_pv > 0.0
        ref_next = torch.clamp(ref_pv - dt, min=0.0)
        denom = (c_pv / dt) + g_l_pv + g_exc_pv + g_inh_pv
        rhs = (c_pv / dt) * v_pv + g_l_pv * e_l_pv + g_inh_pv * self.cfg.e_gaba_mV - w_pv
        v_free = rhs / denom
        v_next = torch.where(in_ref, torch.full_like(v_free, v_rst_pv), v_free)
        hit = (~in_ref) & (v_next >= v_t_pv)
        v_out = torch.where(hit, torch.full_like(v_next, v_rst_pv), v_next)
        w_out = w_pv * exp_w + torch.where(hit, torch.full_like(w_pv, b_pv), torch.zeros_like(w_pv))
        ref_out = torch.where(hit, torch.full_like(ref_next, t_ref_pv), ref_next)
        return v_out, w_out, ref_out, hit.to(self.dtype)

    @torch.no_grad()
    def run_batch(
        self,
        binned_batch: np.ndarray,
        labels: Optional[np.ndarray] = None,
        learn: bool = False,
        zero_spikes_for_readout: bool = False,
    ) -> Dict[str, Any]:
        """Simulate a batch of B SHD trials [B, T, C_in] through core UnifiedNeuronV1 in CPU float64."""
        x_np = np.asarray(binned_batch, dtype=np.float64)
        if x_np.ndim == 2:
            x_np = x_np[None, :, :]
        B, T, C = x_np.shape
        if C != self.C_in:
            raise ValueError(f"Expected {self.C_in} input channels, got {C}")

        dt = float(self.cfg.dt_ms)
        spikes_t = torch.tensor(x_np, dtype=self.dtype, device=self.device)  # [B, T, C_in]

        # Optional within-trial biological cochlear/brainstem divisive normalization (Carandini & Heeger 2012)
        if self.cfg.input_divisive_norm:
            trial_tot = spikes_t.sum(dim=(1, 2), keepdim=True)  # [B, 1, 1]
            mean_rate_ref = 7500.0  # Nominal SHD trial spike count
            spikes_t = spikes_t * (mean_rate_ref / (trial_tot + 500.0))

        # Instantiate core UnifiedNeuronV1 for all [B * N] excitatory neurons (EXACT implicit Schur solver!)
        neuron = UnifiedNeuronV1(
            config=self.neuron_cfg,
            solver=self.solver_cfg,
            batch_size=B * self.N,
            device=self.device,
        )
        n_comp = self.neuron_cfg.num_compartments  # K + 2
        soma_idx = self.K

        # Synaptic & STP state tensors
        g_ampa = torch.zeros((B, self.N, self.K), dtype=self.dtype, device=self.device)
        g_nmda = torch.zeros((B, self.N, self.K), dtype=self.dtype, device=self.device)
        g_gaba_soma = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
        stp_u = torch.full((B, self.N, self.K, self.F), self.cfg.stp_u_baseline, dtype=self.dtype, device=self.device)
        stp_x = torch.ones((B, self.N, self.K, self.F), dtype=self.dtype, device=self.device)

        decay_ampa = math.exp(-dt / max(self.cfg.tau_ampa_decay_ms, 1e-6))
        decay_nmda = math.exp(-dt / max(self.cfg.tau_nmda_decay_ms, 1e-6))
        decay_stp_d = math.exp(-dt / max(self.cfg.stp_tau_d_ms, 1e-6))
        decay_stp_f = math.exp(-dt / max(self.cfg.stp_tau_f_ms, 1e-6))
        decay_ro_fast = math.exp(-dt / max(self.cfg.tau_ro_fast_ms, 1e-6))
        decay_ro_slow = math.exp(-dt / max(self.cfg.tau_ro_slow_ms, 1e-6))

        # Step 4 PV states
        if self.has_rec_pv:
            v_pv = torch.full((B, self.N_pv), -70.0, dtype=self.dtype, device=self.device)
            w_pv = torch.zeros((B, self.N_pv), dtype=self.dtype, device=self.device)
            ref_pv = torch.zeros((B, self.N_pv), dtype=self.dtype, device=self.device)
            g_exc_pv = torch.zeros((B, self.N_pv), dtype=self.dtype, device=self.device)
            g_inh_pv = torch.zeros((B, self.N_pv), dtype=self.dtype, device=self.device)
            decay_ampa_pv = math.exp(-dt / max(self.cfg.tau_ampa_pv_ms, 1e-6))
            decay_gaba_pv = math.exp(-dt / max(self.cfg.tau_gaba_pv_ms, 1e-6))
            delay_steps = max(1, int(round(self.cfg.pv_ff_delay_ms / dt)))
            in_pv_buf = torch.zeros((delay_steps, B, self.N_pv), dtype=self.dtype, device=self.device)
            prev_spk_e = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
            prev_spk_pv = torch.zeros((B, self.N_pv), dtype=self.dtype, device=self.device)

        # Step 2: Strictly spike-only readout trace accumulators
        r_fast = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
        r_slow = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
        win_edges = np.linspace(0, T, self.W_win + 1, dtype=np.int64)
        win_steps = np.maximum(1, np.diff(win_edges))
        win_r_fast = torch.zeros((B, self.W_win, self.N), dtype=self.dtype, device=self.device)
        win_r_slow = torch.zeros((B, self.W_win, self.N), dtype=self.dtype, device=self.device)
        tot_spk_e = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
        tot_spk_pv = torch.zeros((B, self.N_pv), dtype=self.dtype, device=self.device) if self.has_rec_pv else None

        # Step 3: Per-synapse decaying e-prop eligibility traces (only when learning & credit_mode != "frozen")
        do_syn_learn = bool(learn and self.cfg.credit_mode != "frozen" and self.cfg.eta_syn > 0.0)
        if do_syn_learn:
            decay_pre = math.exp(-dt / max(self.cfg.tau_pre_ms, 1e-6))
            decay_e = math.exp(-dt / max(self.cfg.tau_e_ms, 1e-6))
            z_pre_in = torch.zeros((B, self.N, self.K, self.F), dtype=self.dtype, device=self.device)
            elig_in = torch.zeros((B, self.N, self.K, self.F), dtype=self.dtype, device=self.device)
            win_elig_in = torch.zeros((B, self.W_win, self.N, self.K, self.F), dtype=self.dtype, device=self.device)
            if self.has_rec_pv:
                z_pre_ee = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                elig_ee = torch.zeros((B, self.N, self.N), dtype=self.dtype, device=self.device)
                win_elig_ee = torch.zeros((B, self.W_win, self.N, self.N), dtype=self.dtype, device=self.device)

        flat_conn = self.conn_idx.reshape(-1)  # [N * K * F]
        cur_w = 0
        use_fast_adex = (self.neuron_cfg.spike_mode == "adex")

        # Pre-allocate compartment conductance buffers [B * N, n_comp]
        g_ampa_comp = torch.zeros((B, self.N, n_comp), dtype=self.dtype, device=self.device)
        g_nmda_comp = torch.zeros((B, self.N, n_comp), dtype=self.dtype, device=self.device)
        g_gaba_comp = torch.zeros((B, self.N, n_comp), dtype=self.dtype, device=self.device)

        for step in range(T):
            while cur_w + 1 < self.W_win and step >= win_edges[cur_w + 1]:
                cur_w += 1

            # 1. Gather presynaptic spikes for each [B, N, K, F] synapse
            x_step = spikes_t[:, step, :]  # [B, C_in]
            pre_s = x_step.index_select(1, flat_conn).view(B, self.N, self.K, self.F)

            if self.cfg.stp_enabled:
                stp_x = 1.0 - (1.0 - stp_x) * decay_stp_d
                stp_u = self.cfg.stp_u_baseline + (stp_u - self.cfg.stp_u_baseline) * decay_stp_f
                has_pre = pre_s > 0.0
                u_eff = stp_u + self.cfg.stp_u_baseline * (1.0 - stp_u)
                rel = torch.where(has_pre, pre_s * u_eff * stp_x, torch.zeros_like(pre_s))
                stp_u = torch.where(has_pre, u_eff, stp_u)
                stp_x = torch.where(has_pre, torch.clamp(stp_x * (1.0 - u_eff), min=0.0), stp_x)
            else:
                rel = pre_s

            weighted_in = (rel * self.w_in.unsqueeze(0)).sum(dim=-1)  # [B, N, K]
            g_ampa = g_ampa * decay_ampa + self.g_bar_ampa_edge * weighted_in
            if self.cfg.nmda_enabled:
                g_nmda = g_nmda * decay_nmda + self.g_bar_nmda_edge * weighted_in

            # 2. Step 4: Recurrent E->E and PV inhibitory conductances (1-step synaptic delay)
            if self.has_rec_pv:
                # E -> E dendritic recurrence
                # prev_spk_e: [B, N], w_ee: [N_post, N_pre]
                rec_drive_tot = torch.matmul(prev_spk_e, self.w_ee.t())  # [B, N_post]
                # Distribute across K dendrites evenly (preserves branch area symmetry)
                g_ampa = g_ampa + (self.g_bar_ee_edge / float(self.K)) * rec_drive_tot.unsqueeze(-1)
                if self.cfg.nmda_enabled:
                    g_nmda = g_nmda + (self.g_bar_ee_nmda_edge / float(self.K)) * rec_drive_tot.unsqueeze(-1)

                # Feedforward delayed input->PV + feedback E->PV + PV->PV
                buf_idx = step % delay_steps
                ff_pv_now = in_pv_buf[buf_idx]
                in_pv_buf[buf_idx] = torch.matmul(x_step, self.w_in_pv.t())  # [B, N_pv]
                g_exc_pv = g_exc_pv * decay_ampa_pv + ff_pv_now + torch.matmul(prev_spk_e, self.w_epv.t())
                g_inh_pv = g_inh_pv * decay_gaba_pv + torch.matmul(prev_spk_pv, self.w_pvpv.t())
                v_pv, w_pv, ref_pv, spk_pv = self._step_pv_implicit(v_pv, w_pv, ref_pv, g_exc_pv, g_inh_pv, dt)
                self._check_voltage_stability(v_pv, "PV_interneuron")
                tot_spk_pv = tot_spk_pv + spk_pv
                g_gaba_soma = g_gaba_soma * decay_gaba_pv + torch.matmul(prev_spk_pv, self.w_pve.t())
                prev_spk_pv = spk_pv

            # 3. Core UnifiedNeuronV1 implicit Backward Euler Schur-complement step!
            g_ampa_comp[:, :, : self.K] = g_ampa
            if self.cfg.nmda_enabled:
                g_nmda_comp[:, :, : self.K] = g_nmda
            if self.has_rec_pv:
                g_gaba_comp[:, :, soma_idx] = g_gaba_soma

            if use_fast_adex:
                out = neuron.step_fast(
                    g_ampa_nS=g_ampa_comp.view(B * self.N, n_comp),
                    g_nmda_nS=g_nmda_comp.view(B * self.N, n_comp) if self.cfg.nmda_enabled else None,
                    g_gaba_a_nS=g_gaba_comp.view(B * self.N, n_comp) if self.has_rec_pv else None,
                    dt_ms=dt,
                )
            else:
                out = neuron.step(
                    g_ampa_nS=g_ampa_comp.view(B * self.N, n_comp),
                    g_nmda_nS=g_nmda_comp.view(B * self.N, n_comp) if self.cfg.nmda_enabled else None,
                    g_gaba_a_nS=g_gaba_comp.view(B * self.N, n_comp) if self.has_rec_pv else None,
                    dt_ms=dt,
                )

            v_all = out.v_mV.view(B, self.N, n_comp)
            self._check_voltage_stability(v_all, "UnifiedNeuronV1")
            spk_e = out.spikes.view(B, self.N).to(self.dtype)
            tot_spk_e = tot_spk_e + spk_e

            if self.has_rec_pv:
                prev_spk_e = spk_e

            # 4. Step 2: Strictly spike-only readout traces (ZERO voltage access!)
            spk_for_ro = torch.zeros_like(spk_e) if zero_spikes_for_readout else spk_e
            r_fast = r_fast * decay_ro_fast + spk_for_ro
            r_slow = r_slow * decay_ro_slow + spk_for_ro
            win_r_fast[:, cur_w, :] = win_r_fast[:, cur_w, :] + r_fast
            win_r_slow[:, cur_w, :] = win_r_slow[:, cur_w, :] + r_slow

            # 5. Step 3: Local three-factor e-prop eligibility trace update (finite decay tau_e)
            if do_syn_learn:
                v_ais = v_all[:, :, -1]  # [B, N]
                # Fast-sigmoid surrogate pseudo-derivative around AIS threshold (nonlinearities.py:130)
                beta = float(self.cfg.surrogate_beta)
                dv_th = torch.abs(v_ais - self.v_surr_thresh)
                psi = beta / ((1.0 + beta * dv_th) ** 2)  # [B, N]
                z_pre_in = z_pre_in * decay_pre + rel
                elig_in = elig_in * decay_e + psi.unsqueeze(-1).unsqueeze(-1) * z_pre_in
                win_elig_in[:, cur_w] = win_elig_in[:, cur_w] + elig_in
                if self.has_rec_pv:
                    z_pre_ee = z_pre_ee * decay_pre + spk_e
                    elig_ee = elig_ee * decay_e + (psi.unsqueeze(-1) * z_pre_ee.unsqueeze(1)) * self.ee_mask.unsqueeze(0)
                    win_elig_ee[:, cur_w] = win_elig_ee[:, cur_w] + elig_ee

        # Build spike-only readout feature vector [B, 2 * W_win * N]
        w_steps_t = torch.tensor(win_steps, dtype=self.dtype, device=self.device).view(1, self.W_win, 1)
        feat_fast = win_r_fast / w_steps_t  # [B, W, N]
        feat_slow = win_r_slow / w_steps_t  # [B, W, N]
        feat = torch.cat([feat_fast.reshape(B, -1), feat_slow.reshape(B, -1)], dim=1)  # [B, feat_dim]

        logits = torch.matmul(feat, self.ro_W.t()) + self.ro_b.unsqueeze(0)  # [B, C_out]
        z_shift = logits - logits.max(dim=1, keepdim=True).values
        exp_z = torch.exp(z_shift)
        probs = exp_z / exp_z.sum(dim=1, keepdim=True)
        preds = logits.argmax(dim=1).cpu().numpy()

        # Online / mini-batch learning update
        if learn and labels is not None:
            y_t = torch.tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long, device=self.device)
            y_oh = torch.zeros((B, self.C_out), dtype=self.dtype, device=self.device)
            y_oh.scatter_(1, y_t.unsqueeze(1), 1.0)
            # err = y - p  (positive = should increase class logit)
            err = y_oh - probs  # [B, C_out]

            # Readout gradient (ascent on log-likelihood minus L2)
            g_ro_W = torch.matmul(err.t(), feat) / float(B) - float(self.cfg.l2_readout) * self.ro_W
            g_ro_b = err.mean(dim=0)

            # Step 3: Per-neuron error-signed broadcast feedback L_i(w) for e-prop!
            if do_syn_learn:
                fb_mat = self.B_rand if self.cfg.credit_mode == "eprop_random_fa" else self.ro_W  # [C_out, 2*W*N]
                fb_sig = torch.matmul(err, fb_mat)  # [B, 2 * W * N]
                half = self.W_win * self.N
                # Combine fast + slow window error signals per (b, w, n)
                L_wn = (fb_sig[:, :half] + fb_sig[:, half:]).view(B, self.W_win, self.N)  # [B, W, N]
                # Scale by window length so eligibility matches mean-pooled readout feature scale
                L_wn_scaled = L_wn / w_steps_t  # [B, W, N]
                g_w_in = torch.einsum("bwn,bwnkf->nkf", L_wn_scaled, win_elig_in) / float(B)
                if self.has_rec_pv and self.w_ee is not None:
                    g_w_ee = (torch.einsum("bwn,bwnj->nj", L_wn_scaled, win_elig_ee) / float(B)) * self.ee_mask

            # Apply deterministic float64 updates (Adam or SGD)
            self._opt_step += 1
            if self.cfg.use_adam_updates:
                b1, b2, eps = 0.9, 0.999, 1e-8
                bc1 = 1.0 - (b1 ** self._opt_step)
                bc2 = 1.0 - (b2 ** self._opt_step)

                self._m_ro_W = b1 * self._m_ro_W + (1.0 - b1) * g_ro_W
                self._v_ro_W = b2 * self._v_ro_W + (1.0 - b2) * (g_ro_W * g_ro_W)
                self.ro_W = self.ro_W + float(self.cfg.lr_readout) * (self._m_ro_W / bc1) / (torch.sqrt(self._v_ro_W / bc2) + eps)

                self._m_ro_b = b1 * self._m_ro_b + (1.0 - b1) * g_ro_b
                self._v_ro_b = b2 * self._v_ro_b + (1.0 - b2) * (g_ro_b * g_ro_b)
                self.ro_b = self.ro_b + float(self.cfg.lr_readout) * (self._m_ro_b / bc1) / (torch.sqrt(self._v_ro_b / bc2) + eps)

                if do_syn_learn:
                    self._m_w_in = b1 * self._m_w_in + (1.0 - b1) * g_w_in
                    self._v_w_in = b2 * self._v_w_in + (1.0 - b2) * (g_w_in * g_w_in)
                    step_in = float(self.cfg.eta_syn) * (self._m_w_in / bc1) / (torch.sqrt(self._v_w_in / bc2) + eps)
                    if self.cfg.soft_weight_bounds:
                        span = max(self.cfg.w_max - self.cfg.w_min, 1e-12)
                        up_fac = torch.clamp((self.cfg.w_max - self.w_in) / span, 0.0, 1.0)
                        dn_fac = torch.clamp((self.w_in - self.cfg.w_min) / span, 0.0, 1.0)
                        step_in = torch.where(step_in >= 0.0, step_in * up_fac, step_in * dn_fac)
                    self.w_in = torch.clamp(self.w_in + step_in, self.cfg.w_min, self.cfg.w_max)
                    if self.has_rec_pv and self.w_ee is not None:
                        self._m_w_ee = b1 * self._m_w_ee + (1.0 - b1) * g_w_ee
                        self._v_w_ee = b2 * self._v_w_ee + (1.0 - b2) * (g_w_ee * g_w_ee)
                        step_ee = float(self.cfg.eta_syn) * (self._m_w_ee / bc1) / (torch.sqrt(self._v_w_ee / bc2) + eps)
                        if self.cfg.soft_weight_bounds:
                            span = max(self.cfg.w_max - self.cfg.w_min, 1e-12)
                            up_ee = torch.clamp((self.cfg.w_max - self.w_ee) / span, 0.0, 1.0)
                            dn_ee = torch.clamp((self.w_ee - self.cfg.w_min) / span, 0.0, 1.0)
                            step_ee = torch.where(step_ee >= 0.0, step_ee * up_ee, step_ee * dn_ee)
                        self.w_ee = torch.clamp(self.w_ee + step_ee, self.cfg.w_min, self.cfg.w_max) * self.ee_mask
            else:
                self.ro_W = self.ro_W + float(self.cfg.lr_readout) * g_ro_W
                self.ro_b = self.ro_b + float(self.cfg.lr_readout) * g_ro_b
                if do_syn_learn:
                    step_in = float(self.cfg.eta_syn) * g_w_in
                    if self.cfg.soft_weight_bounds:
                        span = max(self.cfg.w_max - self.cfg.w_min, 1e-12)
                        up_fac = torch.clamp((self.cfg.w_max - self.w_in) / span, 0.0, 1.0)
                        dn_fac = torch.clamp((self.w_in - self.cfg.w_min) / span, 0.0, 1.0)
                        step_in = torch.where(step_in >= 0.0, step_in * up_fac, step_in * dn_fac)
                    self.w_in = torch.clamp(self.w_in + step_in, self.cfg.w_min, self.cfg.w_max)
                    if self.has_rec_pv and self.w_ee is not None:
                        step_ee = float(self.cfg.eta_syn) * g_w_ee
                        if self.cfg.soft_weight_bounds:
                            span = max(self.cfg.w_max - self.cfg.w_min, 1e-12)
                            up_ee = torch.clamp((self.cfg.w_max - self.w_ee) / span, 0.0, 1.0)
                            dn_ee = torch.clamp((self.w_ee - self.cfg.w_min) / span, 0.0, 1.0)
                            step_ee = torch.where(step_ee >= 0.0, step_ee * up_ee, step_ee * dn_ee)
                        self.w_ee = torch.clamp(self.w_ee + step_ee, self.cfg.w_min, self.cfg.w_max) * self.ee_mask

            if do_syn_learn and self.cfg.homeostatic_scaling_enabled:
                # Turrigiano (2008) multiplicative postsynaptic homeostatic synaptic scaling
                r_obs = tot_spk_e.mean(dim=0)  # [N] mean spikes per trial per excitatory neuron
                r_tgt = max(float(self.cfg.homeostatic_target_spikes_per_neuron), 1e-6)
                scale_n = torch.clamp(1.0 + float(self.cfg.homeostatic_rate) * (r_tgt - r_obs) / r_tgt, 0.95, 1.05)
                self.w_in = torch.clamp(self.w_in * scale_n.view(self.N, 1, 1), self.cfg.w_min, self.cfg.w_max)

        tot_spk_per_trial = tot_spk_e.sum(dim=1).cpu().numpy()
        out_dict: Dict[str, Any] = {
            "preds": preds,
            "logits": logits.cpu().numpy(),
            "total_spikes": tot_spk_per_trial,
            "silent_trials": (tot_spk_per_trial == 0.0),
            "oob_events": self.oob_events,
            "nonfinite_events": self.nonfinite_events,
        }
        if tot_spk_pv is not None:
            out_dict["pv_total_spikes"] = tot_spk_pv.sum(dim=1).cpu().numpy()
        return out_dict


def train_eval_shd_v2(
    cfg: Phase6SHDV2Config,
    seed: int,
    train_bins: np.ndarray,
    y_train: np.ndarray,
    test_bins: np.ndarray,
    y_test: np.ndarray,
    test_speakers: Optional[np.ndarray] = None,
    train_speakers: Optional[np.ndarray] = None,
    epochs: int = 5,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Train and evaluate Phase6SHDV2Network deterministically in CPU float64."""
    net = Phase6SHDV2Network(cfg, seed=seed)
    w_in_0 = net.w_in.clone().numpy()
    w_ee_0 = net.w_ee.clone().numpy() if net.w_ee is not None else None

    rng = np.random.default_rng(int(seed) + 100003)
    n_tr = len(y_train)
    n_te = len(y_test)

    for _ep in range(int(epochs)):
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            net.run_batch(train_bins[idx], labels=y_train[idx], learn=True)

    # Evaluate normal + spikes-zeroed check
    preds_all: List[np.ndarray] = []
    preds_zero: List[np.ndarray] = []
    spks_all: List[np.ndarray] = []
    sil_all: List[np.ndarray] = []
    # Verify zero-spikes readout on batch 0 (exact zero features -> pure bias argmax)
    rz0 = net.run_batch(test_bins[: min(batch_size, n_te)], learn=False, zero_spikes_for_readout=True)
    bias_pred = int(net.ro_b.argmax().item())
    assert np.all(rz0["preds"] == bias_pred), "Spike-only readout violated: non-bias prediction with zero spikes!"
    for start in range(0, n_te, batch_size):
        xb = test_bins[start : start + batch_size]
        r = net.run_batch(xb, learn=False, zero_spikes_for_readout=False)
        preds_all.append(r["preds"])
        preds_zero.append(np.full((len(xb),), bias_pred, dtype=np.int64))
        spks_all.append(r["total_spikes"])
        sil_all.append(r["silent_trials"])

    preds = np.concatenate(preds_all)
    preds_z = np.concatenate(preds_zero)
    spks = np.concatenate(spks_all)
    sils = np.concatenate(sil_all)

    acc = float(np.mean(preds == y_test))
    acc_zero_spk = float(np.mean(preds_z == y_test))

    # Cross-language error rate (SHD: 0-9 English, 10-19 German)
    wrong = preds != y_test
    cross_lang_err_frac = float(
        np.mean((preds[wrong] // 10) != (y_test[wrong] // 10))
    ) if np.any(wrong) else 0.0

    # Unseen-speaker accuracy if speaker arrays supplied
    unseen_acc = None
    if test_speakers is not None and train_speakers is not None:
        seen_set = set(int(s) for s in train_speakers)
        unseen_mask = np.array([int(s) not in seen_set for s in test_speakers], dtype=bool)
        if np.any(unseen_mask):
            unseen_acc = float(np.mean(preds[unseen_mask] == y_test[unseen_mask]))

    dw_in = net.w_in.numpy() - w_in_0
    res: Dict[str, Any] = {
        "seed": int(seed),
        "config": cfg.to_dict(),
        "accounting": net.accounting().to_dict(),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "test_acc": acc,
        "test_acc_spikes_zeroed": acc_zero_spk,
        "unseen_speaker_acc": unseen_acc,
        "cross_language_error_frac": cross_lang_err_frac,
        "mean_output_spikes": float(spks.mean()),
        "silent_trial_rate": float(sils.mean()),
        "w_in_mean_abs_dw": float(np.abs(dw_in).mean()),
        "w_in_max_abs_dw": float(np.abs(dw_in).max()),
        "w_in_frac_zero_dw": float((dw_in == 0.0).mean()),
        "oob_events": int(net.oob_events),
        "nonfinite_events": int(net.nonfinite_events),
    }
    if w_ee_0 is not None and net.w_ee is not None and net.ee_mask is not None:
        m = net.ee_mask.numpy() > 0.5
        dw_ee = (net.w_ee.numpy() - w_ee_0)[m]
        res["w_ee_mean_abs_dw"] = float(np.abs(dw_ee).mean()) if dw_ee.size else 0.0
    return res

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
from .phase6_shd_v2_credit import StarDendriteFeedbackNeuron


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

    # Opt-in biological credit assignment (2027-01-01; all False = bit-identical to e-prop anchor)
    # Test D1: Segregated dendritic feedback compartment (Urbanczik & Senn 2014; Guerguiev 2017;
    # Sacramento 2018; Francioni 2026). Repurposes dend_{K-1} (no new neuron category).
    dendritic_error_enabled: bool = False
    feedback_target: Literal["apical", "soma"] = "apical"
    feedback_shuffle: bool = False
    apical_axial_scale: float = 0.20          # Apical/basal axial coupling ratio (Larkum 1999; Guerguiev 2017)
    fb_delay_ms: float = 5.0                  # Cortical inter-area feedback delay (Schmolesky 1998; Bullier 2001)
    tau_fb_ms: float = 20.0                   # Apical feedback AMPA/NMDA EPSP decay (Larkum 1999; Doron 2020)
    fb_gain_nS: float = 4.0                   # Bounded feedback synaptic conductance gain (Francioni 2026)
    dend_error_v_scale_mV: float = 10.0       # Dendritic plasticity voltage scale (Urbanczik & Senn 2014)

    # Test B1: Burst-dependent plasticity / BAC multiplexing (Payeur 2021; Naud & Sprekeler 2018; Larkum 1999)
    burst_plasticity_enabled: bool = False
    burst_isi_ms: float = 16.0                # Intra-burst ISI < 16 ms (Naud & Sprekeler 2018; Payeur et al. 2021)
    tau_bac_ms: float = 10.0                  # BAC firing coincidence window (Larkum et al. 1999)
    bac_gain_nS: float = 18.0                 # Post-event somatic BAC burst-recruitment conductance (E_rev = 0 mV)
    burst_p_init: float = 0.20                # Initial neuron-local baseline burst probability (Naud & Sprekeler 2018)
    burst_baseline_alpha: float = 0.05        # Neuron-local EMA rate for baseline burst probability p_bar_i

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

        # Opt-in biological credit assignment flags (False = exact legacy e-prop path)
        # Both dendritic-error arms use the same structure and teaching signal; feedback_target only selects the injection site.
        self.use_apical_segregation = bool(config.dendritic_error_enabled)
        self.use_bio_credit = bool(config.dendritic_error_enabled or config.burst_plasticity_enabled)
        if self.use_apical_segregation and self.K < 2:
            raise ValueError(f"Apical segregation requires num_dendrites >= 2, got {self.K}")
        self.K_basal = (self.K - 1) if self.use_apical_segregation else self.K

        # Build validated core UnifiedNeuronV1 config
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
        basal_scale = (float(self.K) / float(self.K_basal)) if self.use_apical_segregation else 1.0
        self.g_bar_ampa_edge = (float(config.g_bar_ampa_total_nS) / float(self.F)) * basal_scale
        self.g_bar_nmda_edge = (
            (float(config.g_bar_nmda_total_nS) / float(self.F)) * basal_scale if config.nmda_enabled else 0.0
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

        # Apical segregation masks feedforward input onto dend_{K-1} (strictly feedback-only branch)
        if self.use_apical_segregation:
            self.w_in[:, self.K - 1, :] = 0.0

        # Deterministic neuron-shuffle permutation for shuffled-feedback control (separate RNG so self.rng is untouched)
        if self.cfg.feedback_shuffle:
            shuf_rng = np.random.default_rng(self.seed + 7919)
            perm = shuf_rng.permutation(self.N)
            if self.N > 1 and np.all(perm == np.arange(self.N)):
                perm = np.roll(perm, 1)
            self.fb_shuffle_perm = torch.tensor(perm, dtype=torch.long, device=self.device)
        else:
            self.fb_shuffle_perm = None

        # Neuron-local baseline burst probability p_bar_i for Payeur (2021) burst-dependent plasticity
        if self.cfg.burst_plasticity_enabled:
            self.burst_p_bar = torch.full((self.N,), float(self.cfg.burst_p_init), dtype=self.dtype, device=self.device)
        else:
            self.burst_p_bar = None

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
        in_syn = int(self.N * self.K_basal * self.F)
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
        zero_bio_signal_after_step: int = -1,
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

        # Instantiate core UnifiedNeuronV1 (or per-branch star feedback subclass when D1 apical is opt-in)
        if self.use_apical_segregation:
            neuron: UnifiedNeuronV1 = StarDendriteFeedbackNeuron(
                config=self.neuron_cfg,
                solver=self.solver_cfg,
                batch_size=B * self.N,
                device=self.device,
                apical_axial_scale=float(self.cfg.apical_axial_scale),
            )
        else:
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

        # Opt-in biological credit-assignment state (zero overhead / zero change when disabled)
        do_bio_online = bool(self.use_bio_credit and do_syn_learn and labels is not None)
        if self.use_bio_credit:
            if self.cfg.burst_plasticity_enabled:
                time_since_spk = torch.full((B, self.N), 1e6, dtype=self.dtype, device=self.device)
                consec_burst_len = torch.zeros((B, self.N), dtype=torch.long, device=self.device)
                tot_burst_spk = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                tot_event_spk = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                tot_burst_events = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                tot_path_burst_spk = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                bac_gate = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                decay_bac = math.exp(-dt / max(float(self.cfg.tau_bac_ms), 1e-6))
            if do_bio_online:
                y_online_t = torch.tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long, device=self.device)
                y_online_oh = torch.zeros((B, self.C_out), dtype=self.dtype, device=self.device)
                y_online_oh.scatter_(1, y_online_t.unsqueeze(1), 1.0)
                fb_mat_online = self.B_rand if self.cfg.credit_mode == "eprop_random_fa" else self.ro_W
                fb_delay_steps = max(1, int(round(float(self.cfg.fb_delay_ms) / dt)))
                fb_buf = torch.zeros((fb_delay_steps, B, self.N), dtype=self.dtype, device=self.device)
                g_fb_exc = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                g_fb_inh = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                decay_fb = math.exp(-dt / max(float(self.cfg.tau_fb_ms), 1e-6))
                v_pred = torch.full((B, self.N), float(self.neuron_cfg.e_leak_mV), dtype=self.dtype, device=self.device)
                if self.use_apical_segregation:
                    g_ap_ax = float(self.neuron_cfg.g_axial_dend_soma_nS) * float(self.cfg.apical_axial_scale)
                    g_ap_tot = float(self.neuron_cfg.g_leak_dend_nS) + g_ap_ax
                    c_ap_dt = float(self.neuron_cfg.c_dend_pF) / dt
                    decay_pred = c_ap_dt / max(c_ap_dt + g_ap_tot, 1e-9)
                    ap_leak_w = float(self.neuron_cfg.g_leak_dend_nS) / g_ap_tot
                    ap_soma_w = g_ap_ax / g_ap_tot
                else:
                    g_s_ax = float(self.K) * float(self.neuron_cfg.g_axial_dend_soma_nS)
                    g_s_tot = float(self.neuron_cfg.g_leak_soma_nS) + g_s_ax
                    c_s_dt = float(self.neuron_cfg.c_soma_pF) / dt
                    decay_pred = c_s_dt / max(c_s_dt + g_s_tot, 1e-9)
                    ap_leak_w = float(self.neuron_cfg.g_leak_soma_nS) / g_s_tot
                    ap_soma_w = g_s_ax / g_s_tot
                v_apical_prev_err = torch.zeros((B, self.N), dtype=self.dtype, device=self.device)
                acc_g_in = torch.zeros_like(self.w_in)
                acc_g_ee = torch.zeros_like(self.w_ee) if (self.has_rec_pv and self.w_ee is not None) else None
                # Wiring-audit telemetry accumulators (strictly diagnostic)
                _fb_g_apical_sum = 0.0
                _fb_g_soma_sum = 0.0
                _apical_v_err_sum = 0.0
                _soma_v_err_sum = 0.0
                _teach_abs_sum = 0.0
                _bac_g_sum = 0.0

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
                # Distribute across active basal dendrites (K_basal = K-1 when dend_{K-1} is apical feedback)
                if self.use_apical_segregation:
                    g_ampa[:, :, : self.K_basal] = g_ampa[:, :, : self.K_basal] + (self.g_bar_ee_edge / float(self.K_basal)) * rec_drive_tot.unsqueeze(-1)
                    if self.cfg.nmda_enabled:
                        g_nmda[:, :, : self.K_basal] = g_nmda[:, :, : self.K_basal] + (self.g_bar_ee_nmda_edge / float(self.K_basal)) * rec_drive_tot.unsqueeze(-1)
                else:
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
            if do_bio_online:
                # Online instantaneous readout error for current window -> delayed biophysical feedback
                w_off_fast = cur_w * self.N
                w_off_slow = (self.W_win + cur_w) * self.N
                W_f = self.ro_W[:, w_off_fast : w_off_fast + self.N]
                W_s = self.ro_W[:, w_off_slow : w_off_slow + self.N]
                log_t = torch.matmul(r_fast, W_f.t()) + torch.matmul(r_slow, W_s.t()) + (self.ro_b / float(self.W_win)).unsqueeze(0)
                z_t = log_t - log_t.max(dim=1, keepdim=True).values
                ez_t = torch.exp(z_t)
                p_t = ez_t / ez_t.sum(dim=1, keepdim=True)
                err_t = y_online_oh - p_t
                fb_f = fb_mat_online[:, w_off_fast : w_off_fast + self.N]
                fb_s = fb_mat_online[:, w_off_slow : w_off_slow + self.N]
                L_now = torch.matmul(err_t, fb_f + fb_s)  # [B, N]
                if self.fb_shuffle_perm is not None:
                    L_now = L_now.index_select(1, self.fb_shuffle_perm)
                fb_idx = step % fb_delay_steps
                L_del = fb_buf[fb_idx].clone()
                fb_buf[fb_idx] = L_now
                fb_drive = torch.tanh(L_del * 2.0)
                g_fb_exc = g_fb_exc * decay_fb + (1.0 - decay_fb) * float(self.cfg.fb_gain_nS) * torch.clamp(fb_drive, min=0.0)
                fb_inh_balance = torch.clamp(float(self.neuron_cfg.e_ampa_mV) - v_pred, min=10.0) / torch.clamp(v_pred - float(self.neuron_cfg.e_gaba_a_mV), min=5.0)
                g_fb_inh = g_fb_inh * decay_fb + (1.0 - decay_fb) * (float(self.cfg.fb_gain_nS) * fb_inh_balance) * torch.clamp(-fb_drive, min=0.0)
                ablate_now = (zero_bio_signal_after_step >= 0 and step >= zero_bio_signal_after_step)
                if ablate_now:
                    g_fb_exc = torch.zeros_like(g_fb_exc)
                    g_fb_inh = torch.zeros_like(g_fb_inh)
                g_ampa_comp[:, :, soma_idx] = 0.0
                if self.cfg.dendritic_error_enabled:
                    if self.cfg.feedback_target == "apical":
                        g_ampa_comp[:, :, self.K - 1] = g_fb_exc
                        g_gaba_comp[:, :, self.K - 1] = g_fb_inh
                        _fb_g_apical_sum += float((g_fb_exc + g_fb_inh).mean().item())
                    else:
                        g_ampa_comp[:, :, soma_idx] = g_fb_exc
                        g_gaba_comp[:, :, soma_idx] = g_gaba_soma + g_fb_inh
                        _fb_g_soma_sum += float((g_fb_exc + g_fb_inh).mean().item())
                if self.cfg.burst_plasticity_enabled:
                    bac_gate = bac_gate * decay_bac
                    if self.use_apical_segregation:
                        # Normalize the apical deviation by the steady-state apical deviation produced by
                        # maximum excitatory feedback at rest. dend_error_v_scale_mV is D1's plasticity
                        # scale, not a scale for BAC recruitment.
                        fb_max = max(float(self.cfg.fb_gain_nS), 0.0)
                        if fb_max > 0.0:
                            apical_max_mv = (
                                fb_max
                                / (
                                    float(self.neuron_cfg.g_leak_dend_nS)
                                    + float(self.neuron_cfg.g_axial_dend_soma_nS) * float(self.cfg.apical_axial_scale)
                                    + fb_max
                                )
                                * (float(self.neuron_cfg.e_ampa_mV) - float(self.neuron_cfg.e_leak_mV))
                            )
                            apical_dev_mv = v_apical_prev_err * max(float(self.cfg.dend_error_v_scale_mV), 1e-6)
                            bac_drive = torch.clamp(apical_dev_mv / max(apical_max_mv, 1e-12), min=0.0, max=1.0)
                        else:
                            bac_drive = torch.zeros_like(bac_gate)
                    else:
                        bac_drive = torch.clamp(fb_drive, min=0.0)
                    g_bac = torch.zeros_like(bac_gate) if ablate_now else (float(self.cfg.bac_gain_nS) * bac_gate * bac_drive)
                    g_ampa_comp[:, :, soma_idx] = g_ampa_comp[:, :, soma_idx] + g_bac
                    _bac_g_sum += float(g_bac.mean().item())

            pass_gaba = self.has_rec_pv or do_bio_online
            if use_fast_adex:
                out = neuron.step_fast(
                    g_ampa_nS=g_ampa_comp.view(B * self.N, n_comp),
                    g_nmda_nS=g_nmda_comp.view(B * self.N, n_comp) if self.cfg.nmda_enabled else None,
                    g_gaba_a_nS=g_gaba_comp.view(B * self.N, n_comp) if pass_gaba else None,
                    dt_ms=dt,
                )
            else:
                out = neuron.step(
                    g_ampa_nS=g_ampa_comp.view(B * self.N, n_comp),
                    g_nmda_nS=g_nmda_comp.view(B * self.N, n_comp) if self.cfg.nmda_enabled else None,
                    g_gaba_a_nS=g_gaba_comp.view(B * self.N, n_comp) if pass_gaba else None,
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

            # Opt-in AIS burst detection (tracked on both train and test when burst_plasticity_enabled)
            if self.use_bio_credit and self.cfg.burst_plasticity_enabled:
                fired = spk_e > 0.5
                # time_since_spk holds elapsed time at the previous step; advance it to the current step.
                elapsed_spk = time_since_spk + dt
                is_burst = fired & (elapsed_spk < float(self.cfg.burst_isi_ms))
                is_event = fired & (~is_burst)
                consec_burst_len = torch.where(is_burst, consec_burst_len + 1, torch.where(is_event, torch.ones_like(consec_burst_len), consec_burst_len))
                # Payeur et al. (2021): each burst contributes one burst event, at its second spike.
                is_burst_event = is_burst & (consec_burst_len == 2)
                is_path_burst = is_burst & (consec_burst_len >= 5)
                tot_burst_spk = tot_burst_spk + is_burst.to(self.dtype)
                tot_burst_events = tot_burst_events + is_burst_event.to(self.dtype)
                tot_event_spk = tot_event_spk + is_event.to(self.dtype)
                tot_path_burst_spk = tot_path_burst_spk + is_path_burst.to(self.dtype)
                time_since_spk = torch.where(fired, torch.zeros_like(time_since_spk), elapsed_spk)
                # BAC coincidence window opens strictly on event spikes (never re-triggered by burst spikes)
                bac_gate = torch.where(is_event, torch.ones_like(bac_gate), bac_gate)

            # Opt-in online local biological teaching signal & gradient accumulation
            if do_bio_online:
                v_soma_now = v_all[:, :, soma_idx]
                if self.use_apical_segregation:
                    v_ap_now = v_all[:, :, self.K - 1]
                    v_eq = ap_leak_w * float(self.neuron_cfg.e_leak_mV) + ap_soma_w * v_soma_now
                    v_pred = v_pred * decay_pred + (1.0 - decay_pred) * v_eq
                    v_diff_ap = v_ap_now - v_pred
                    _apical_v_err_sum += float(torch.abs(v_diff_ap).mean().item())
                    v_apical_prev_err = v_diff_ap / max(float(self.cfg.dend_error_v_scale_mV), 1e-6)
                    e_dend_local = torch.tanh(v_apical_prev_err)
                elif self.cfg.dendritic_error_enabled:
                    v_basal_mean = v_all[:, :, : self.K].mean(dim=-1)
                    v_eq = ap_leak_w * float(self.neuron_cfg.e_leak_mV) + ap_soma_w * v_basal_mean
                    v_pred = v_pred * decay_pred + (1.0 - decay_pred) * v_eq
                    v_diff_s = v_soma_now - v_pred
                    _soma_v_err_sum += float(torch.abs(v_diff_s).mean().item())
                    e_dend_local = torch.tanh(v_diff_s / max(float(self.cfg.dend_error_v_scale_mV), 1e-6))
                else:
                    e_dend_local = None

                if self.cfg.burst_plasticity_enabled:
                    # Payeur et al. (2021) burst-dependent rule: (b_i - p_bar_i * e_i) * elig_ij
                    teach_t = is_burst_event.to(self.dtype) - self.burst_p_bar.unsqueeze(0) * is_event.to(self.dtype)
                else:
                    # Urbanczik & Senn (2014) / Sacramento (2018) local dendritic-vs-predicted error
                    teach_t = e_dend_local

                if ablate_now:
                    teach_t = torch.zeros_like(teach_t)
                _teach_abs_sum += float(torch.abs(teach_t).mean().item())

                acc_g_in = acc_g_in + (teach_t.unsqueeze(-1).unsqueeze(-1) * elig_in).sum(dim=0)
                if acc_g_ee is not None:
                    acc_g_ee = acc_g_ee + (teach_t.unsqueeze(-1) * elig_ee).sum(dim=0) * self.ee_mask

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

            # Step 3: Per-neuron credit assignment (legacy e-prop OR opt-in dendritic/burst local rule)
            if do_syn_learn:
                if do_bio_online:
                    norm_denom = float(B * max(1, self.W_win)) if self.cfg.burst_plasticity_enabled else float(B * T)
                    g_w_in = acc_g_in / norm_denom
                    if self.use_apical_segregation:
                        g_w_in[:, self.K - 1, :] = 0.0
                    if self.has_rec_pv and self.w_ee is not None and acc_g_ee is not None:
                        g_w_ee = (acc_g_ee / norm_denom) * self.ee_mask
                    # Update neuron-local baseline burst probability p_bar_i via slow EMA
                    if self.cfg.burst_plasticity_enabled and self.burst_p_bar is not None:
                        ev_sum = tot_event_spk.sum(dim=0)
                        bu_sum = tot_burst_events.sum(dim=0)
                        has_ev = ev_sum > 0.0
                        p_obs = torch.where(has_ev, torch.clamp(bu_sum / torch.clamp(ev_sum, min=1.0), 0.05, 0.95), self.burst_p_bar)
                        alpha_b = float(self.cfg.burst_baseline_alpha)
                        self.burst_p_bar = torch.where(has_ev, (1.0 - alpha_b) * self.burst_p_bar + alpha_b * p_obs, self.burst_p_bar)
                else:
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
            if do_syn_learn and self.use_apical_segregation:
                self.w_in[:, self.K - 1, :] = 0.0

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
        if self.use_bio_credit and self.cfg.burst_plasticity_enabled:
            out_dict["burst_spikes"] = tot_burst_spk.sum(dim=1).cpu().numpy()
            out_dict["event_spikes"] = tot_event_spk.sum(dim=1).cpu().numpy()
            out_dict["pathological_burst_spikes"] = tot_path_burst_spk.sum(dim=1).cpu().numpy()
            out_dict["burst_events"] = tot_burst_events.sum(dim=1).cpu().numpy()
        if do_bio_online:
            inv_t = 1.0 / max(1, T)
            bw: Dict[str, Any] = {
                "fb_g_apical_mean_nS": _fb_g_apical_sum * inv_t,
                "fb_g_soma_mean_nS": _fb_g_soma_sum * inv_t,
                "apical_v_err_mean_abs_mV": _apical_v_err_sum * inv_t,
                "soma_v_err_mean_abs_mV": _soma_v_err_sum * inv_t,
                "teach_signal_mean_abs": _teach_abs_sum * inv_t,
                "bac_g_mean_nS": _bac_g_sum * inv_t,
            }
            if self.cfg.burst_plasticity_enabled:
                ts = float(tot_spk_e.sum().item())
                tb = float(tot_burst_spk.sum().item())
                te = float(tot_event_spk.sum().item())
                bw["train_burst_spikes"] = tb
                bw["train_event_spikes"] = te
                bw["train_burst_fraction"] = (tb / ts) if ts > 0.0 else 0.0
                tbe = float(tot_burst_events.sum().item())
                bw["train_burst_events"] = tbe
                bw["train_burst_probability"] = (tbe / te) if te > 0.0 else 0.0
            bw["gradient_in_l2"] = float(torch.linalg.vector_norm(g_w_in).item())
            bw["gradient_in_mean_abs"] = float(g_w_in.abs().mean().item())
            if self.has_rec_pv and acc_g_ee is not None:
                bw["gradient_ee_l2"] = float(torch.linalg.vector_norm(g_w_ee).item())
            # Pre-optimizer gradients for diagnostic inspection; not serialized into worker results.
            self.last_bio_gradients = {
                "w_in": g_w_in.detach().clone(),
                "w_ee": g_w_ee.detach().clone() if (self.has_rec_pv and acc_g_ee is not None) else None,
            }
            out_dict["bio_wiring"] = bw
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

    training_wiring: List[Dict[str, Any]] = []
    for _ep in range(int(epochs)):
        perm = rng.permutation(n_tr)
        epoch_batches: List[Dict[str, Any]] = []
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            rb = net.run_batch(train_bins[idx], labels=y_train[idx], learn=True)
            if cfg.dendritic_error_enabled or cfg.burst_plasticity_enabled:
                if "bio_wiring" in rb:
                    epoch_batches.append(dict(rb["bio_wiring"]))
        if cfg.dendritic_error_enabled or cfg.burst_plasticity_enabled:
            summary: Dict[str, Any] = {"epoch": int(_ep) + 1, "batches": len(epoch_batches)}
            if epoch_batches:
                for key in (
                    "fb_g_apical_mean_nS", "fb_g_soma_mean_nS", "apical_v_err_mean_abs_mV",
                    "soma_v_err_mean_abs_mV", "teach_signal_mean_abs", "bac_g_mean_nS",
                    "gradient_in_l2", "gradient_in_mean_abs", "gradient_ee_l2",
                ):
                    vals = [float(b[key]) for b in epoch_batches if key in b]
                    if vals:
                        summary[key] = float(np.mean(vals))
                summary["bac_active_batches"] = int(sum(float(b["bac_g_mean_nS"]) > 0.0 for b in epoch_batches))
                if cfg.burst_plasticity_enabled:
                    for key in ("train_burst_spikes", "train_event_spikes", "train_burst_events"):
                        summary[key] = float(sum(float(b[key]) for b in epoch_batches))
                    eb = summary["train_burst_spikes"]
                    ee = summary["train_event_spikes"]
                    summary["train_burst_fraction"] = eb / (eb + ee) if (eb + ee) > 0.0 else 0.0
                    summary["train_burst_probability"] = summary["train_burst_events"] / ee if ee > 0.0 else 0.0
            training_wiring.append(summary)

    # Evaluate normal + spikes-zeroed check
    preds_all: List[np.ndarray] = []
    preds_zero: List[np.ndarray] = []
    spks_all: List[np.ndarray] = []
    sil_all: List[np.ndarray] = []
    burst_all: List[np.ndarray] = []
    event_all: List[np.ndarray] = []
    path_burst_all: List[np.ndarray] = []
    burst_events_all: List[np.ndarray] = []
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
        if "burst_spikes" in r:
            burst_all.append(r["burst_spikes"])
            event_all.append(r["event_spikes"])
            path_burst_all.append(r["pathological_burst_spikes"])
            burst_events_all.append(r["burst_events"])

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

    dw_in = (net.w_in[:, : net.K_basal, :].numpy() - w_in_0[:, : net.K_basal, :]) if net.use_apical_segregation else (net.w_in.numpy() - w_in_0)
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
    if burst_all:
        tot_s = float(np.sum(spks))
        tot_b = float(np.sum(np.concatenate(burst_all)))
        tot_e = float(np.sum(np.concatenate(event_all)))
        tot_pb = float(np.sum(np.concatenate(path_burst_all)))
        res["mean_burst_fraction"] = (tot_b / tot_s) if tot_s > 0.0 else 0.0
        res["pathological_burst_fraction"] = (tot_pb / tot_s) if tot_s > 0.0 else 0.0
        res["mean_event_spikes"] = tot_e / max(1, len(spks))
        tot_be = float(np.sum(np.concatenate(burst_events_all)))
        res["mean_burst_probability"] = (tot_be / tot_e) if tot_e > 0.0 else 0.0
    if cfg.dendritic_error_enabled or cfg.burst_plasticity_enabled:
        res["training_bio_wiring"] = training_wiring
        if cfg.burst_plasticity_enabled:
            active = [e for e in training_wiring if e["batches"] > 0]
            te_all = float(sum(e["train_event_spikes"] for e in active))
            be_all = float(sum(e["train_burst_events"] for e in active))
            res["training_burst_probability"] = (be_all / te_all) if te_all > 0.0 else 0.0
    return res

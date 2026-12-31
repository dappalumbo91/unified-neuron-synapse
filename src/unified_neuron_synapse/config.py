"""Canonical configuration dataclasses for Unified Neuron-Synapse Architecture v1.0.

All parameters strictly use canonical units: mV, ms, nS, pF, pA, mM.
1 pF * 1 mV / 1 ms = 1 pA; 1 nS * 1 mV = 1 pA.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple

CANONICAL_UNITS = {
    "voltage": "mV",
    "time": "ms",
    "conductance": "nS",
    "capacitance": "pF",
    "current": "pA",
    "mg_concentration": "mM",
}

DendriticMode = Literal["linear", "gidon_dcaap", "gooch_na"]
ReceptorType = Literal["AMPA", "NMDA", "GABA_A"]
SpikeMode = Literal["adex", "lif", "minimal_na"]

# v0.8.0 Phase 1: explicit precision policy (defined in .precision; re-exported here).
from .precision import (  # noqa: E402
    DEFAULT_PRECISION_MODE,
    MIXED_PRECISION_VERIFIED,
    PRECISION_MODES,
    PrecisionPolicy,
    PrecisionPolicyError,
    PrecisionResolution,
    enforce_policy,
    resolve_learning_dtype,
)


@dataclass(frozen=True)
class SolverConfig:
    dt_ms: float = 0.1
    adex_substeps: int = 8
    adex_exp_clip_arg: float = 20.0
    dtype: Literal["float64", "float32"] = "float64"

    def __post_init__(self) -> None:
        if self.dt_ms <= 0.0:
            raise ValueError(f"dt_ms must be > 0, got {self.dt_ms}")
        if self.adex_substeps < 1:
            raise ValueError(f"adex_substeps must be >= 1, got {self.adex_substeps}")
        if self.adex_exp_clip_arg < 10.0:
            raise ValueError("adex_exp_clip_arg must be >= 10.0 so subthreshold behavior is never altered")


@dataclass(frozen=True)
class NeuronConfig:
    num_dendrites: int = 2
    point_neuron: bool = False
    dendritic_mode: DendriticMode = "linear"
    spike_mode: SpikeMode = "adex"

    c_dend_pF: float = 45.0
    c_soma_pF: float = 90.0
    c_ais_pF: float = 23.0
    g_leak_dend_nS: float = 2.2
    g_leak_soma_nS: float = 4.3
    g_leak_ais_nS: float = 1.0
    e_leak_mV: float = -71.0

    g_axial_dend_soma_nS: float = 12.0
    g_axial_soma_ais_nS: float = 40.0

    v_thresh_ais_mV: float = -38.25
    delta_t_ais_mV: float = 2.0
    v_peak_ais_mV: float = 20.0
    v_reset_ais_mV: float = -50.0
    t_ref_ms: float = 2.0
    a_ais_nS: float = 1.0
    b_ais_pA: float = 40.0
    tau_w_ais_ms: float = 120.0

    soma_ap_pulse_g_nS: float = 0.0
    soma_ap_pulse_e_mV: float = 30.0
    soma_ap_pulse_tau_ms: float = 0.8
    dendritic_bap_enabled: bool = False

    dcaap_i_max_pA: float = 180.0
    dcaap_v_thresh_mV: float = -45.0
    dcaap_v_width_mV: float = 12.0
    # Opt-in Phase 5C.3 WP-A kinetic dCaAP flags (all False = unchanged static gidon_dcaap reference)
    dcaap_use_m_kinetics: bool = False
    dcaap_tau_m_ms: float = 2.0
    dcaap_use_h_inactivation: bool = False
    dcaap_tau_h_inact_ms: float = 8.0
    dcaap_tau_h_rec_ms: float = 25.0
    dcaap_h_v_half_mV: float = -42.0
    dcaap_h_slope_mV: float = 4.0
    dcaap_use_repol_current: bool = False
    dcaap_g_repol_nS: float = 4.0
    dcaap_tau_r_ms: float = 10.0
    dcaap_e_repol_mV: float = -80.0
    dcaap_use_refractory: bool = False
    dcaap_tau_ref_ms: float = 20.0
    dcaap_ref_gain: float = 0.8
    na_g_max_nS: float = 15.0
    na_v_half_mV: float = -42.0
    na_slope_mV: float = 3.0
    na_e_rev_mV: float = 50.0

    e_ampa_mV: float = 0.0
    e_nmda_mV: float = 0.0
    e_gaba_a_mV: float = -75.0
    mg_mM: float = 1.0
    # Opt-in Phase 5C.7 minimal_na AIS substep count (unused unless spike_mode == "minimal_na")
    minimal_na_substeps: int = 10

    def __post_init__(self) -> None:
        if not self.point_neuron and self.num_dendrites not in (1, 2, 4):
            raise ValueError(f"num_dendrites must be in {{1, 2, 4}}, got {self.num_dendrites}")
        if self.point_neuron and self.num_dendrites != 0:
            raise ValueError("Point-neuron baseline P0 requires num_dendrites=0")
        for name in ("c_dend_pF", "c_soma_pF", "c_ais_pF", "g_leak_dend_nS", "g_leak_soma_nS", "g_leak_ais_nS", "delta_t_ais_mV", "tau_w_ais_ms"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0")
        if self.g_axial_dend_soma_nS < 0.0 or self.g_axial_soma_ais_nS < 0.0:
            raise ValueError("Axial conductances must be >= 0")
        if self.t_ref_ms < 0.0 or self.mg_mM < 0.0:
            raise ValueError("t_ref_ms and mg_mM must be >= 0")
        if self.minimal_na_substeps < 1:
            raise ValueError("minimal_na_substeps must be >= 1")

    @property
    def num_compartments(self) -> int:
        return 1 if self.point_neuron else self.num_dendrites + 2

    @property
    def compartment_names(self) -> Tuple[str, ...]:
        if self.point_neuron:
            return ("soma",)
        return tuple(f"dend_{i}" for i in range(self.num_dendrites)) + ("soma", "ais")


@dataclass(frozen=True)
class SynapseConfig:
    receptor: ReceptorType = "AMPA"
    g_bar_nS: float = 1.5
    delay_ms: float = 1.0
    u_baseline: float = 0.25
    tau_d_ms: float = 200.0
    tau_f_ms: float = 50.0
    facilitation_enabled: bool = True
    tau_decay_ms: float = 5.0
    tau_rise_ms: float = 0.0
    w_init: float = 1.0
    # Opt-in Phase 5C.7 co-localized NMDA conductance (0.0 = disabled, exact legacy default)
    g_bar_nmda_nS: float = 0.0
    tau_rise_nmda_ms: float = 2.0
    tau_decay_nmda_ms: float = 60.0

    def __post_init__(self) -> None:
        if self.g_bar_nS < 0.0 or self.w_init < 0.0:
            raise ValueError("g_bar_nS and w_init must be >= 0")
        if not (0.0 <= self.u_baseline <= 1.0):
            raise ValueError("u_baseline must be in [0, 1]")
        if self.tau_d_ms <= 0.0 or self.tau_f_ms <= 0.0 or self.tau_decay_ms <= 0.0:
            raise ValueError("Time constants must be > 0")
        if self.tau_rise_ms < 0.0 or (self.tau_rise_ms > 0.0 and self.tau_rise_ms >= self.tau_decay_ms):
            raise ValueError("tau_rise_ms must be 0 or strictly < tau_decay_ms")
        if self.delay_ms <= 0.0:
            raise ValueError("delay_ms must be > 0")
        if self.g_bar_nmda_nS < 0.0:
            raise ValueError("g_bar_nmda_nS must be >= 0")
        if self.tau_decay_nmda_ms <= 0.0:
            raise ValueError("tau_decay_nmda_ms must be > 0")
        if self.tau_rise_nmda_ms < 0.0 or (self.tau_rise_nmda_ms > 0.0 and self.tau_rise_nmda_ms >= self.tau_decay_nmda_ms):
            raise ValueError("tau_rise_nmda_ms must be 0 or strictly < tau_decay_nmda_ms")


@dataclass(frozen=True)
class PlasticityConfig:
    enabled: bool = False
    tau_pre_ms: float = 20.0
    tau_post_ms: float = 20.0
    tau_e_ms: float = 200.0
    a_plus: float = 0.01
    a_minus: float = 0.0105
    eta: float = 0.1
    w_min: float = 0.0
    w_max: float = 5.0
    e_clip: float | None = None

    def __post_init__(self) -> None:
        if self.tau_pre_ms <= 0.0 or self.tau_post_ms <= 0.0 or self.tau_e_ms <= 0.0:
            raise ValueError("STDP time constants must be > 0")
        if self.w_min < 0.0 or self.w_max < self.w_min:
            raise ValueError("Require 0 <= w_min <= w_max")
        if self.e_clip is not None and self.e_clip <= 0.0:
            raise ValueError("e_clip must be > 0 when specified")


@dataclass(frozen=True)
class ModulationConfig:
    ach_nicotinic: float = 0.0
    mglur_group1: float = 0.0
    ach_max: float = 2.0
    mglur_max: float = 2.0
    ach_sst_gain: float = 0.5
    mglur_sst_bias_pA: float = 25.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.ach_nicotinic <= self.ach_max):
            raise ValueError("ach_nicotinic out of bounds")
        if not (0.0 <= self.mglur_group1 <= self.mglur_max):
            raise ValueError("mglur_group1 out of bounds")


@dataclass(frozen=True)
class NetworkConfig:
    num_neurons: int = 3
    solver: SolverConfig = field(default_factory=SolverConfig)

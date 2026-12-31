"""v0.8.0 Phase 2: Configuration-driven Integrated Learning Architecture.

Unites the validated v0.7.2 computational mechanisms into one configuration-driven core:
- K2 compartmental neuron units (switchable vs point/P0 ablation)
- A5 bounded-step, subthreshold-eligibility three-factor STDP (switchable)
- STP-AdEx fast adaptation (both STP and AdEx independently switchable)
- OP4a (ACh/mGluR neuromodulation) and OP4b (VIP->SST->Pyr disinhibition) coordination
  (independently switchable)
- Configurable layers, columns, routing topologies, and modular readouts
- Explicit parameter, trainable-parameter, compartment, and directed-edge accounting
- Phase 1 PrecisionPolicy enforcement (default: cpu_float64; float32 online learning blocked)
- Clean Phase 3 consolidation extension hooks (disabled by default in Phase 2)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import (
    DendriticMode,
    ModulationConfig,
    NeuronConfig,
    PlasticityConfig,
    ReceptorType,
    SolverConfig,
    SpikeMode,
    SynapseConfig,
)
from ..neuron import UnifiedNeuronV1
from ..precision import (
    DEFAULT_PRECISION_MODE,
    PrecisionPolicy,
    PrecisionPolicyError,
    check_online_learning_allowed,
    enforce_policy,
)
from ..plasticity.consolidation import (
    ConsolidationHook,
    ConsolidationHookConfig,
    build_consolidation_hook,
)
from .microcircuit import DirectedEdge, MicrocircuitNetworkV1

RoutingPattern = Literal["all_to_all", "one_to_one", "feed_forward", "lateral", "recurrent", "skip"]
DendriteRoutingMode = Literal["modulo", "one_per_dendrite", "all_dendrites"]
ReadoutMode = Literal["spike_count", "rate", "membrane_peak", "linear_projection", "branch_aware_spike_count"]


# ---------------------------------------------------------------------------
# Configuration dataclasses (JSON-serializable, strictly validated)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnitMechanismConfig:
    """Per-column unit specification (K2 compartmental default; switchable to P0 point)."""

    compartmental: bool = True
    num_dendrites: int = 2
    dendritic_mode: DendriticMode = "linear"
    spike_mode: SpikeMode = "adex"
    adex_adaptation: bool = True

    c_dend_pF: float = 35.0
    c_soma_pF: float = 70.0
    c_ais_pF: float = 18.0
    g_leak_dend_nS: float = 2.0
    g_leak_soma_nS: float = 4.0
    g_leak_ais_nS: float = 1.0
    e_leak_mV: float = -71.0
    g_axial_dend_soma_nS: float = 12.0
    g_axial_soma_ais_nS: float = 40.0
    v_thresh_ais_mV: float = -44.0
    delta_t_ais_mV: float = 2.0
    v_peak_ais_mV: float = 20.0
    v_reset_ais_mV: float = -50.0
    t_ref_ms: float = 2.0
    a_ais_nS: float = 1.0
    b_ais_pA: float = 20.0
    tau_w_ais_ms: float = 80.0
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
    minimal_na_substeps: int = 10

    def __post_init__(self) -> None:
        if self.compartmental and self.num_dendrites not in (1, 2, 4):
            raise ValueError(f"Compartmental unit requires num_dendrites in {{1, 2, 4}}, got {self.num_dendrites}")
        if not self.compartmental and self.num_dendrites not in (0, 1, 2, 4):
            raise ValueError(f"Invalid num_dendrites={self.num_dendrites}")

    def to_neuron_config(self, *, adex_enabled: bool = True) -> NeuronConfig:
        use_adapt = bool(self.adex_adaptation and adex_enabled)
        return NeuronConfig(
            point_neuron=not self.compartmental,
            num_dendrites=self.num_dendrites if self.compartmental else 0,
            dendritic_mode=self.dendritic_mode,
            dcaap_use_m_kinetics=self.dcaap_use_m_kinetics,
            dcaap_tau_m_ms=self.dcaap_tau_m_ms,
            dcaap_use_h_inactivation=self.dcaap_use_h_inactivation,
            dcaap_tau_h_inact_ms=self.dcaap_tau_h_inact_ms,
            dcaap_tau_h_rec_ms=self.dcaap_tau_h_rec_ms,
            dcaap_h_v_half_mV=self.dcaap_h_v_half_mV,
            dcaap_h_slope_mV=self.dcaap_h_slope_mV,
            dcaap_use_repol_current=self.dcaap_use_repol_current,
            dcaap_g_repol_nS=self.dcaap_g_repol_nS,
            dcaap_tau_r_ms=self.dcaap_tau_r_ms,
            dcaap_e_repol_mV=self.dcaap_e_repol_mV,
            dcaap_use_refractory=self.dcaap_use_refractory,
            dcaap_tau_ref_ms=self.dcaap_tau_ref_ms,
            dcaap_ref_gain=self.dcaap_ref_gain,
            spike_mode=self.spike_mode,
            minimal_na_substeps=self.minimal_na_substeps,
            c_dend_pF=self.c_dend_pF,
            c_soma_pF=self.c_soma_pF,
            c_ais_pF=self.c_ais_pF,
            g_leak_dend_nS=self.g_leak_dend_nS,
            g_leak_soma_nS=self.g_leak_soma_nS,
            g_leak_ais_nS=self.g_leak_ais_nS,
            e_leak_mV=self.e_leak_mV,
            g_axial_dend_soma_nS=self.g_axial_dend_soma_nS,
            g_axial_soma_ais_nS=self.g_axial_soma_ais_nS,
            v_thresh_ais_mV=self.v_thresh_ais_mV,
            delta_t_ais_mV=self.delta_t_ais_mV,
            v_peak_ais_mV=self.v_peak_ais_mV,
            v_reset_ais_mV=self.v_reset_ais_mV,
            t_ref_ms=self.t_ref_ms,
            a_ais_nS=self.a_ais_nS if use_adapt else 0.0,
            b_ais_pA=self.b_ais_pA if use_adapt else 0.0,
            tau_w_ais_ms=self.tau_w_ais_ms,
        )


@dataclass(frozen=True)
class AdaptationMechanismConfig:
    """Fast STP-AdEx adaptation switches and synaptic front-end parameters."""

    stp_enabled: bool = True
    adex_enabled: bool = True
    receptor: ReceptorType = "AMPA"
    g_bar_nS: float = 55.0
    u_baseline: float = 0.35
    tau_d_ms: float = 150.0
    tau_f_ms: float = 100.0
    facilitation_enabled: bool = True
    tau_decay_ms: float = 6.0
    tau_rise_ms: float = 0.0
    g_bar_nmda_nS: float = 0.0
    tau_rise_nmda_ms: float = 2.0
    tau_decay_nmda_ms: float = 60.0

    def __post_init__(self) -> None:
        if self.g_bar_nS < 0.0:
            raise ValueError("g_bar_nS must be >= 0")
        if not (0.0 <= self.u_baseline <= 1.0):
            raise ValueError("u_baseline must be in [0, 1]")
        if self.tau_d_ms <= 0.0 or self.tau_f_ms <= 0.0 or self.tau_decay_ms <= 0.0:
            raise ValueError("Synaptic time constants must be > 0")

    def to_synapse_config(self, *, delay_ms: float, w_init: float) -> SynapseConfig:
        if self.stp_enabled:
            return SynapseConfig(
                receptor=self.receptor,
                g_bar_nS=self.g_bar_nS,
                delay_ms=delay_ms,
                u_baseline=self.u_baseline,
                tau_d_ms=self.tau_d_ms,
                tau_f_ms=self.tau_f_ms,
                facilitation_enabled=self.facilitation_enabled,
                tau_decay_ms=self.tau_decay_ms,
                tau_rise_ms=self.tau_rise_ms,
                w_init=w_init,
                g_bar_nmda_nS=self.g_bar_nmda_nS,
                tau_rise_nmda_ms=self.tau_rise_nmda_ms,
                tau_decay_nmda_ms=self.tau_decay_nmda_ms,
            )
        return SynapseConfig(
            receptor=self.receptor,
            g_bar_nS=self.g_bar_nS,
            delay_ms=delay_ms,
            u_baseline=1.0,
            tau_d_ms=0.05,
            tau_f_ms=0.05,
            facilitation_enabled=False,
            tau_decay_ms=self.tau_decay_ms,
            tau_rise_ms=self.tau_rise_ms,
            w_init=w_init,
            g_bar_nmda_nS=self.g_bar_nmda_nS,
            tau_rise_nmda_ms=self.tau_rise_nmda_ms,
            tau_decay_nmda_ms=self.tau_decay_nmda_ms,
        )


@dataclass(frozen=True)
class PlasticityMechanismConfig:
    """Remediated A5 three-factor STDP (bounded step + subthreshold eligibility)."""

    a5_enabled: bool = True
    tau_pre_ms: float = 20.0
    tau_post_ms: float = 20.0
    tau_e_ms: float = 120.0
    a_plus: float = 1.0
    a_minus: float = 0.5
    eta_base: float = 0.22
    eta_eff: float = 0.04
    e_clip: float = 2.0
    subthreshold_eligibility: bool = True
    subthreshold_scale: float = 0.5
    v_rest_mV: float = -70.0
    w_min: float = 0.05
    w_max: float = 2.0
    w_init_low: float = 0.55
    w_init_high: float = 0.70

    def __post_init__(self) -> None:
        if self.tau_pre_ms <= 0.0 or self.tau_post_ms <= 0.0 or self.tau_e_ms <= 0.0:
            raise ValueError("STDP time constants must be > 0")
        if self.eta_eff < 0.0 or self.eta_base < 0.0:
            raise ValueError("Learning rates must be >= 0")
        if self.e_clip <= 0.0:
            raise ValueError("e_clip must be > 0")
        if self.w_min < 0.0 or self.w_max < self.w_min:
            raise ValueError("Require 0 <= w_min <= w_max")
        if self.w_init_low > self.w_init_high:
            raise ValueError("Require w_init_low <= w_init_high")

    def to_plasticity_config(self) -> Optional[PlasticityConfig]:
        if not self.a5_enabled:
            return None
        return PlasticityConfig(
            enabled=True,
            tau_pre_ms=self.tau_pre_ms,
            tau_post_ms=self.tau_post_ms,
            tau_e_ms=self.tau_e_ms,
            a_plus=self.a_plus,
            a_minus=self.a_minus,
            eta=self.eta_base,
            w_min=self.w_min,
            w_max=self.w_max,
            e_clip=self.e_clip,
        )


@dataclass(frozen=True)
class CoordinationMechanismConfig:
    """OP4a (ACh/mGluR modulation) and OP4b (VIP->SST->Pyr disinhibition) switches."""

    op4a_enabled: bool = True
    op4b_enabled: bool = True
    ach_nicotinic: float = 0.0
    mglur_group1: float = 0.0
    ach_sst_gain: float = 0.5
    mglur_sst_bias_pA: float = 25.0
    vip_to_sst_g_bar_nS: float = 160.0
    sst_to_pyr_g_bar_nS: float = 120.0
    vip_to_sst_delay_ms: float = 1.0
    sst_to_pyr_delay_ms: float = 1.5

    def to_modulation_config(self) -> ModulationConfig:
        if not self.op4a_enabled:
            return ModulationConfig(
                ach_nicotinic=0.0,
                mglur_group1=0.0,
                ach_sst_gain=0.0,
                mglur_sst_bias_pA=0.0,
            )
        return ModulationConfig(
            ach_nicotinic=self.ach_nicotinic,
            mglur_group1=self.mglur_group1,
            ach_sst_gain=self.ach_sst_gain,
            mglur_sst_bias_pA=self.mglur_sst_bias_pA,
        )


@dataclass(frozen=True)
class RoutingConnectionConfig:
    """Explicit inter-column / inter-layer routing entry.

    src_layer == -1 denotes the input population (src_column == 0).
    """

    src_layer: int
    src_column: int
    dst_layer: int
    dst_column: int
    pattern: RoutingPattern = "all_to_all"
    delays_ms: Tuple[float, ...] = (1.0,)
    plastic: bool = True
    target_compartments: Tuple[str, ...] = ("dend_0", "dend_1")
    dendrite_routing: DendriteRoutingMode = "modulo"

    def __post_init__(self) -> None:
        if self.dendrite_routing not in ("modulo", "one_per_dendrite", "all_dendrites"):
            raise ValueError(f"Unsupported dendrite_routing={self.dendrite_routing!r}")
        if self.src_layer < -1:
            raise ValueError(f"src_layer must be >= -1, got {self.src_layer}")
        if self.dst_layer < 0:
            raise ValueError(f"dst_layer must be >= 0, got {self.dst_layer}")
        if self.src_column < 0 or self.dst_column < 0:
            raise ValueError("Column indices must be >= 0")
        if not self.delays_ms:
            raise ValueError("delays_ms must be non-empty")
        for d in self.delays_ms:
            if d <= 0.0:
                raise ValueError(f"All delays must be > 0, got {d}")


@dataclass(frozen=True)
class ReadoutHeadConfig:
    """Modular readout head attached to one or more columns of a layer."""

    name: str = "default"
    mode: ReadoutMode = "spike_count"
    source_layer: int = 0
    source_columns: Tuple[int, ...] = (0,)
    num_outputs: int = 2
    tie_break_membrane: bool = True
    window_start_step: Optional[int] = None
    window_end_step: Optional[int] = None
    branch_weight: float = 0.5

    def __post_init__(self) -> None:
        if not (0.0 <= self.branch_weight <= 1.0):
            raise ValueError(f"branch_weight must be in [0, 1], got {self.branch_weight}")
        if not self.name:
            raise ValueError("Readout head name must be non-empty")
        if self.source_layer < 0:
            raise ValueError("source_layer must be >= 0")
        if not self.source_columns:
            raise ValueError("source_columns must be non-empty")
        if self.num_outputs < 1:
            raise ValueError("num_outputs must be >= 1")


@dataclass(frozen=True)
class LayerConfig:
    """Layer of columns sharing a unit specification."""

    num_columns: int = 1
    units_per_column: int = 2
    unit: UnitMechanismConfig = field(default_factory=UnitMechanismConfig)

    def __post_init__(self) -> None:
        if self.num_columns < 1:
            raise ValueError("num_columns must be >= 1")
        if self.units_per_column < 1:
            raise ValueError("units_per_column must be >= 1")


def _default_input_unit() -> UnitMechanismConfig:
    return UnitMechanismConfig(
        compartmental=False,
        num_dendrites=0,
        spike_mode="lif",
        adex_adaptation=False,
        c_soma_pF=20.0,
        g_leak_soma_nS=4.0,
        v_thresh_ais_mV=-50.0,
        v_reset_ais_mV=-71.0,
        t_ref_ms=1.5,
        a_ais_nS=0.0,
        b_ais_pA=0.0,
    )


@dataclass(frozen=True)
class IntegratedNetworkConfig:
    """Top-level configuration for the v0.8.0 Integrated Learning Architecture."""

    num_inputs: int = 2
    input_unit: UnitMechanismConfig = field(default_factory=_default_input_unit)
    layers: Tuple[LayerConfig, ...] = (LayerConfig(),)
    routing: Tuple[RoutingConnectionConfig, ...] = ()
    adaptation: AdaptationMechanismConfig = field(default_factory=AdaptationMechanismConfig)
    plasticity: PlasticityMechanismConfig = field(default_factory=PlasticityMechanismConfig)
    coordination: CoordinationMechanismConfig = field(default_factory=CoordinationMechanismConfig)
    consolidation: ConsolidationHookConfig = field(default_factory=ConsolidationHookConfig)
    readouts: Tuple[ReadoutHeadConfig, ...] = (ReadoutHeadConfig(),)
    solver: SolverConfig = field(default_factory=lambda: SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"))
    precision_policy: str = DEFAULT_PRECISION_MODE
    allow_diagnostic_float32_learning: bool = False
    seed: int = 101
    input_current_pA: float = 2500.0

    def __post_init__(self) -> None:
        if self.num_inputs < 1:
            raise ValueError("num_inputs must be >= 1")
        if not self.layers:
            raise ValueError("layers must be non-empty")
        if not self.readouts:
            raise ValueError("readouts must be non-empty")
        # Validate precision mode
        PrecisionPolicy(
            mode=self.precision_policy,
            allow_diagnostic_float32_learning=self.allow_diagnostic_float32_learning,
        )
        # Validate routing indices
        n_layers = len(self.layers)
        for conn in self.routing:
            if conn.src_layer == -1:
                if conn.src_column != 0:
                    raise ValueError("Input layer (-1) only has src_column=0")
            else:
                if conn.src_layer >= n_layers or conn.src_column >= self.layers[conn.src_layer].num_columns:
                    raise ValueError(f"Routing source ({conn.src_layer}, {conn.src_column}) out of range")
            if conn.dst_layer >= n_layers or conn.dst_column >= self.layers[conn.dst_layer].num_columns:
                raise ValueError(f"Routing destination ({conn.dst_layer}, {conn.dst_column}) out of range")
        # Validate readouts
        seen_names = set()
        for r in self.readouts:
            if r.name in seen_names:
                raise ValueError(f"Duplicate readout head name {r.name!r}")
            seen_names.add(r.name)
            if r.source_layer >= n_layers:
                raise ValueError(f"Readout {r.name!r} source_layer={r.source_layer} >= num_layers={n_layers}")
            for col in r.source_columns:
                if not (0 <= col < self.layers[r.source_layer].num_columns):
                    raise ValueError(f"Readout {r.name!r} source_column={col} out of range")

    def resolved_routing(self) -> Tuple[RoutingConnectionConfig, ...]:
        """Return explicit routing if provided, else default feed-forward routing."""
        if self.routing:
            return self.routing
        conns: List[RoutingConnectionConfig] = []
        for c in range(self.layers[0].num_columns):
            conns.append(
                RoutingConnectionConfig(
                    src_layer=-1,
                    src_column=0,
                    dst_layer=0,
                    dst_column=c,
                    pattern="all_to_all",
                    delays_ms=(1.0,),
                    plastic=self.plasticity.a5_enabled,
                )
            )
        for li in range(len(self.layers) - 1):
            for sc in range(self.layers[li].num_columns):
                for dc in range(self.layers[li + 1].num_columns):
                    conns.append(
                        RoutingConnectionConfig(
                            src_layer=li,
                            src_column=sc,
                            dst_layer=li + 1,
                            dst_column=dc,
                            pattern="feed_forward",
                            delays_ms=(1.0,),
                            plastic=self.plasticity.a5_enabled,
                        )
                    )
        return tuple(conns)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IntegratedNetworkConfig":
        layers = tuple(
            LayerConfig(
                num_columns=int(l["num_columns"]),
                units_per_column=int(l["units_per_column"]),
                unit=UnitMechanismConfig(**l["unit"]),
            )
            for l in data["layers"]
        )
        routing = tuple(
            RoutingConnectionConfig(
                src_layer=int(r["src_layer"]),
                src_column=int(r["src_column"]),
                dst_layer=int(r["dst_layer"]),
                dst_column=int(r["dst_column"]),
                pattern=r["pattern"],
                delays_ms=tuple(float(d) for d in r["delays_ms"]),
                plastic=bool(r["plastic"]),
                target_compartments=tuple(r["target_compartments"]),
                dendrite_routing=r.get("dendrite_routing", "modulo"),
            )
            for r in data.get("routing", ())
        )
        readouts = tuple(
            ReadoutHeadConfig(
                name=r["name"],
                mode=r["mode"],
                source_layer=int(r["source_layer"]),
                source_columns=tuple(int(c) for c in r["source_columns"]),
                num_outputs=int(r["num_outputs"]),
                tie_break_membrane=bool(r.get("tie_break_membrane", True)),
                window_start_step=r.get("window_start_step"),
                window_end_step=r.get("window_end_step"),
                branch_weight=float(r.get("branch_weight", 0.5)),
            )
            for r in data["readouts"]
        )
        return cls(
            num_inputs=int(data["num_inputs"]),
            input_unit=UnitMechanismConfig(**data["input_unit"]),
            layers=layers,
            routing=routing,
            adaptation=AdaptationMechanismConfig(**data["adaptation"]),
            plasticity=PlasticityMechanismConfig(**data["plasticity"]),
            coordination=CoordinationMechanismConfig(**data["coordination"]),
            consolidation=ConsolidationHookConfig(**data["consolidation"]),
            readouts=readouts,
            solver=SolverConfig(**data["solver"]),
            precision_policy=str(data.get("precision_policy", DEFAULT_PRECISION_MODE)),
            allow_diagnostic_float32_learning=bool(data.get("allow_diagnostic_float32_learning", False)),
            seed=int(data.get("seed", 101)),
            input_current_pA=float(data.get("input_current_pA", 2500.0)),
        )

    @classmethod
    def from_json(cls, raw: str) -> "IntegratedNetworkConfig":
        return cls.from_dict(json.loads(raw))

    # --- Presets for controlled ablations & v0.7.2 regression parity ---

    @classmethod
    def for_cap3(
        cls,
        *,
        seed: int = 101,
        compartmental: bool = True,
        a5_enabled: bool = True,
        stp_enabled: bool = True,
        adex_enabled: bool = True,
        op4a_enabled: bool = False,
        op4b_enabled: bool = False,
        precision_policy: str = DEFAULT_PRECISION_MODE,
    ) -> "IntegratedNetworkConfig":
        """Configuration matching the v0.7.2 Cap 3 delayed sequence task."""
        return cls(
            num_inputs=2,
            layers=(
                LayerConfig(
                    num_columns=1,
                    units_per_column=2,
                    unit=UnitMechanismConfig(
                        compartmental=compartmental,
                        num_dendrites=2 if compartmental else 0,
                        spike_mode="adex",
                        adex_adaptation=adex_enabled,
                        v_thresh_ais_mV=-44.0,
                        delta_t_ais_mV=2.0,
                        b_ais_pA=20.0,
                        a_ais_nS=1.0,
                        tau_w_ais_ms=80.0,
                        t_ref_ms=2.0,
                    ),
                ),
            ),
            routing=(
                RoutingConnectionConfig(
                    src_layer=-1,
                    src_column=0,
                    dst_layer=0,
                    dst_column=0,
                    pattern="all_to_all",
                    delays_ms=(1.0, 19.0),
                    plastic=a5_enabled,
                ),
            ),
            adaptation=AdaptationMechanismConfig(
                stp_enabled=stp_enabled,
                adex_enabled=adex_enabled,
                g_bar_nS=65.0,
                u_baseline=0.35,
                tau_d_ms=150.0,
                tau_f_ms=100.0,
                facilitation_enabled=stp_enabled,
                tau_decay_ms=6.0,
            ),
            plasticity=PlasticityMechanismConfig(
                a5_enabled=a5_enabled,
                tau_e_ms=120.0,
                eta_base=0.22,
                eta_eff=0.04,
                e_clip=2.0,
                w_min=0.05,
                w_max=2.0,
            ),
            coordination=CoordinationMechanismConfig(
                op4a_enabled=op4a_enabled,
                op4b_enabled=op4b_enabled,
            ),
            readouts=(
                ReadoutHeadConfig(
                    name="cap3_seq",
                    mode="spike_count",
                    source_layer=0,
                    source_columns=(0,),
                    num_outputs=2,
                    tie_break_membrane=True,
                ),
            ),
            solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"),
            precision_policy=precision_policy,
            seed=seed,
        )

    @classmethod
    def for_cap4(
        cls,
        *,
        seed: int = 101,
        stp_enabled: bool = True,
        adex_enabled: bool = True,
        compartmental: bool = True,
        precision_policy: str = DEFAULT_PRECISION_MODE,
    ) -> "IntegratedNetworkConfig":
        """Configuration matching the v0.7.2 Cap 4 STP-AdEx fast adaptation task."""
        return cls(
            num_inputs=2,
            layers=(
                LayerConfig(
                    num_columns=1,
                    units_per_column=1,
                    unit=UnitMechanismConfig(
                        compartmental=compartmental,
                        num_dendrites=2 if compartmental else 0,
                        spike_mode="adex",
                        adex_adaptation=adex_enabled,
                        c_dend_pF=35.0,
                        c_soma_pF=70.0,
                        c_ais_pF=18.0,
                        g_leak_dend_nS=2.0,
                        g_leak_soma_nS=4.0,
                        g_leak_ais_nS=1.0,
                        v_thresh_ais_mV=-52.0,
                        delta_t_ais_mV=2.0,
                        a_ais_nS=1.0,
                        b_ais_pA=25.0,
                        tau_w_ais_ms=100.0,
                        t_ref_ms=3.0,
                        g_axial_dend_soma_nS=12.0,
                        g_axial_soma_ais_nS=100.0,
                    ),
                ),
            ),
            routing=(
                RoutingConnectionConfig(
                    src_layer=-1,
                    src_column=0,
                    dst_layer=0,
                    dst_column=0,
                    pattern="all_to_all",
                    delays_ms=(1.0,),
                    plastic=False,
                ),
            ),
            adaptation=AdaptationMechanismConfig(
                stp_enabled=stp_enabled,
                adex_enabled=adex_enabled,
                g_bar_nS=20.0,
                u_baseline=0.28,
                tau_d_ms=120.0,
                tau_f_ms=100.0,
                facilitation_enabled=False,
                tau_decay_ms=5.0,
            ),
            plasticity=PlasticityMechanismConfig(a5_enabled=False),
            coordination=CoordinationMechanismConfig(op4a_enabled=False, op4b_enabled=False),
            readouts=(
                ReadoutHeadConfig(
                    name="cap4_adapt",
                    mode="spike_count",
                    source_layer=0,
                    source_columns=(0,),
                    num_outputs=1,
                    tie_break_membrane=False,
                ),
            ),
            solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"),
            precision_policy=precision_policy,
            seed=seed,
        )

    @classmethod
    def for_cap5(
        cls,
        *,
        seed: int = 101,
        compartmental: bool = True,
        a5_enabled: bool = True,
        stp_enabled: bool = True,
        adex_enabled: bool = True,
        op4a_enabled: bool = False,
        op4b_enabled: bool = False,
        precision_policy: str = DEFAULT_PRECISION_MODE,
    ) -> "IntegratedNetworkConfig":
        """Configuration matching the v0.7.2 Cap 5 delayed association task."""
        return cls(
            num_inputs=4,
            layers=(
                LayerConfig(
                    num_columns=1,
                    units_per_column=2,
                    unit=UnitMechanismConfig(
                        compartmental=compartmental,
                        num_dendrites=2 if compartmental else 0,
                        spike_mode="adex",
                        adex_adaptation=adex_enabled,
                        v_thresh_ais_mV=-44.0,
                        delta_t_ais_mV=2.0,
                        b_ais_pA=20.0,
                        a_ais_nS=1.0,
                        tau_w_ais_ms=80.0,
                        t_ref_ms=2.0,
                    ),
                ),
            ),
            routing=(
                RoutingConnectionConfig(
                    src_layer=-1,
                    src_column=0,
                    dst_layer=0,
                    dst_column=0,
                    pattern="all_to_all",
                    delays_ms=(1.0,),
                    plastic=a5_enabled,
                ),
            ),
            adaptation=AdaptationMechanismConfig(
                stp_enabled=stp_enabled,
                adex_enabled=adex_enabled,
                g_bar_nS=55.0,
                u_baseline=0.35,
                tau_d_ms=150.0,
                tau_f_ms=100.0,
                facilitation_enabled=stp_enabled,
                tau_decay_ms=6.0,
            ),
            plasticity=PlasticityMechanismConfig(
                a5_enabled=a5_enabled,
                tau_e_ms=120.0,
                eta_base=0.22,
                eta_eff=0.04,
                e_clip=2.0,
                w_min=0.05,
                w_max=2.0,
            ),
            coordination=CoordinationMechanismConfig(
                op4a_enabled=op4a_enabled,
                op4b_enabled=op4b_enabled,
            ),
            readouts=(
                ReadoutHeadConfig(
                    name="cap5_assoc",
                    mode="spike_count",
                    source_layer=0,
                    source_columns=(0,),
                    num_outputs=2,
                    tie_break_membrane=True,
                ),
            ),
            solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"),
            precision_policy=precision_policy,
            seed=seed,
        )

    @classmethod
    def for_cap7(
        cls,
        *,
        seed: int = 101,
        num_columns: int = 1,
        compartmental: bool = True,
        a5_enabled: bool = True,
        stp_enabled: bool = True,
        adex_enabled: bool = True,
        op4a_enabled: bool = False,
        op4b_enabled: bool = False,
        consolidation: Optional[ConsolidationHookConfig] = None,
        num_dendrites: int = 2,
        dendrite_routing: DendriteRoutingMode = "modulo",
        readout_mode: ReadoutMode = "spike_count",
        branch_weight: float = 0.5,
        conserve_dendritic_area: bool = False,
        precision_policy: str = DEFAULT_PRECISION_MODE,
    ) -> "IntegratedNetworkConfig":
        """Configuration matching the v0.7.2 Cap 7 continual-learning task.

        num_columns=1 reproduces the exact 8-edge v0.7.2 single-column baseline.
        num_columns>=2 creates multi-column sub-populations with per-column readout heads
        for Mechanism 3 (context-gated sub-populations).
        """
        if num_columns < 1:
            raise ValueError("num_columns must be >= 1")
        k_dend = num_dendrites if compartmental else 0
        target_comps = tuple(f"dend_{k}" for k in range(k_dend)) if compartmental else ("soma",)
        area_scale = (2.0 / float(k_dend)) if (compartmental and conserve_dendritic_area and k_dend > 0) else 1.0
        routing = tuple(
            RoutingConnectionConfig(
                src_layer=-1,
                src_column=0,
                dst_layer=0,
                dst_column=ci,
                pattern="all_to_all",
                delays_ms=(1.0,),
                plastic=a5_enabled,
                target_compartments=target_comps,
                dendrite_routing=dendrite_routing,
            )
            for ci in range(num_columns)
        )
        if num_columns == 1:
            readouts = (
                ReadoutHeadConfig(
                    name="cap7_stab",
                    mode=readout_mode,
                    source_layer=0,
                    source_columns=(0,),
                    num_outputs=2,
                    tie_break_membrane=True,
                    branch_weight=branch_weight,
                ),
            )
        else:
            readouts = tuple(
                ReadoutHeadConfig(
                    name=f"col_{ci}",
                    mode=readout_mode,
                    source_layer=0,
                    source_columns=(ci,),
                    num_outputs=2,
                    tie_break_membrane=True,
                    branch_weight=branch_weight,
                )
                for ci in range(num_columns)
            )
        return cls(
            num_inputs=4,
            layers=(
                LayerConfig(
                    num_columns=num_columns,
                    units_per_column=2,
                    unit=UnitMechanismConfig(
                        compartmental=compartmental,
                        num_dendrites=k_dend,
                        c_dend_pF=35.0 * area_scale,
                        g_leak_dend_nS=2.0 * area_scale,
                        g_axial_dend_soma_nS=12.0 * area_scale,
                        spike_mode="adex",
                        adex_adaptation=adex_enabled,
                        v_thresh_ais_mV=-44.0,
                        delta_t_ais_mV=2.0,
                        b_ais_pA=20.0,
                        a_ais_nS=1.0,
                        tau_w_ais_ms=80.0,
                        t_ref_ms=2.0,
                    ),
                ),
            ),
            routing=routing,
            adaptation=AdaptationMechanismConfig(
                stp_enabled=stp_enabled,
                adex_enabled=adex_enabled,
                g_bar_nS=55.0,
                u_baseline=0.35,
                tau_d_ms=150.0,
                tau_f_ms=100.0,
                facilitation_enabled=stp_enabled,
                tau_decay_ms=6.0,
            ),
            plasticity=PlasticityMechanismConfig(
                a5_enabled=a5_enabled,
                tau_e_ms=120.0,
                eta_base=0.22,
                eta_eff=0.04,
                e_clip=2.0,
                w_min=0.05,
                w_max=2.0,
            ),
            coordination=CoordinationMechanismConfig(
                op4a_enabled=op4a_enabled,
                op4b_enabled=op4b_enabled,
            ),
            consolidation=consolidation or ConsolidationHookConfig(),
            readouts=readouts,
            solver=SolverConfig(dt_ms=0.5, adex_substeps=4, dtype="float64"),
            precision_policy=precision_policy,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# Explicit parameter / edge / compartment accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkAccounting:
    num_input_neurons: int
    num_column_neurons: int
    num_coordination_neurons: int
    total_neurons: int
    total_compartments: int
    directed_edges: int
    plastic_edges: int
    coordination_edges: int
    readout_parameters: int
    trainable_parameters: int
    total_parameters: int
    mechanisms: Dict[str, bool]
    precision_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Modular readout head & Phase 3 consolidation extension hook
# ---------------------------------------------------------------------------


@dataclass
class ReadoutOutput:
    head_name: str
    mode: ReadoutMode
    scores: np.ndarray
    pred: int
    spike_counts: np.ndarray
    membrane_peaks_mV: np.ndarray


class ModularReadoutHead:
    """Context-selectable modular readout over designated source neuron IDs."""

    def __init__(self, config: ReadoutHeadConfig, source_neuron_ids: Sequence[int], seed: int = 101) -> None:
        self.cfg = config
        self.source_neuron_ids = tuple(int(i) for i in source_neuron_ids)
        self.in_dim = len(self.source_neuron_ids)
        if self.cfg.mode == "linear_projection":
            rng = np.random.default_rng(seed)
            scale = 1.0 / math.sqrt(max(1, self.in_dim))
            self.weight = rng.normal(0.0, scale, size=(self.cfg.num_outputs, self.in_dim)).astype(np.float64)
            self.bias = np.zeros((self.cfg.num_outputs,), dtype=np.float64)
        else:
            self.weight = None
            self.bias = None

    @property
    def num_parameters(self) -> int:
        if self.cfg.mode == "linear_projection":
            return int(self.cfg.num_outputs * self.in_dim + self.cfg.num_outputs)
        return 0

    def evaluate(
        self,
        spike_counts: np.ndarray,
        membrane_peaks_mV: np.ndarray,
        duration_ms: float,
        dendrite_peaks_mV: Optional[Sequence[np.ndarray]] = None,
    ) -> ReadoutOutput:
        counts = np.asarray(spike_counts, dtype=np.float64)
        v_peaks = np.asarray(membrane_peaks_mV, dtype=np.float64)
        if self.cfg.mode == "spike_count":
            scores = counts[: self.cfg.num_outputs]
            if self.cfg.num_outputs == 2 and self.cfg.tie_break_membrane and scores[0] == scores[1]:
                pred = 0 if v_peaks[0] >= v_peaks[1] else 1
            else:
                pred = int(np.argmax(scores))
        elif self.cfg.mode == "branch_aware_spike_count":
            scores = counts[: self.cfg.num_outputs]
            if self.cfg.num_outputs == 2 and self.cfg.tie_break_membrane and scores[0] == scores[1]:
                bw = float(self.cfg.branch_weight)
                comb = np.empty((2,), dtype=np.float64)
                for idx in range(2):
                    if dendrite_peaks_mV is not None and idx < len(dendrite_peaks_mV) and len(dendrite_peaks_mV[idx]) > 0:
                        vd_max = float(np.max(dendrite_peaks_mV[idx]))
                        comb[idx] = (1.0 - bw) * float(v_peaks[idx]) + bw * vd_max
                    else:
                        comb[idx] = float(v_peaks[idx])
                pred = 0 if comb[0] >= comb[1] else 1
            else:
                pred = int(np.argmax(scores))
        elif self.cfg.mode == "rate":
            dur_s = max(1e-9, duration_ms / 1000.0)
            scores = (counts / dur_s)[: self.cfg.num_outputs]
            if self.cfg.num_outputs == 2 and self.cfg.tie_break_membrane and scores[0] == scores[1]:
                pred = 0 if v_peaks[0] >= v_peaks[1] else 1
            else:
                pred = int(np.argmax(scores))
        elif self.cfg.mode == "membrane_peak":
            scores = v_peaks[: self.cfg.num_outputs]
            pred = int(np.argmax(scores))
        elif self.cfg.mode == "linear_projection":
            assert self.weight is not None and self.bias is not None
            scores = self.weight @ counts + self.bias
            pred = int(np.argmax(scores))
        else:
            raise ValueError(f"Unsupported readout mode: {self.cfg.mode!r}")

        return ReadoutOutput(
            head_name=self.cfg.name,
            mode=self.cfg.mode,
            scores=scores,
            pred=pred,
            spike_counts=counts,
            membrane_peaks_mV=v_peaks,
        )


@dataclass
class TrialResult:
    pred: int
    readout: ReadoutOutput
    all_readouts: Dict[str, ReadoutOutput]
    spike_counts_all: List[int]
    membrane_peaks_all: List[float]
    max_abs_dw: float
    bound_hits_min: int
    bound_hits_max: int


# ---------------------------------------------------------------------------
# Integrated Learning Network
# ---------------------------------------------------------------------------


class IntegratedLearningNetwork:
    """v0.8.0 configuration-driven Integrated Learning Architecture."""

    def __init__(
        self,
        config: IntegratedNetworkConfig,
        *,
        device: str | torch.device = "cpu",
        consolidation_hook: Optional[ConsolidationHook] = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        if consolidation_hook is not None:
            self.consolidation_hook = consolidation_hook
        elif config.consolidation.enabled:
            self.consolidation_hook = build_consolidation_hook(config.consolidation, seed=config.seed)
        else:
            self.consolidation_hook = ConsolidationHook()
        self._last_trial_spike_train: Optional[np.ndarray] = None
        self._last_trial_target_y: Optional[int] = None
        self._last_trial_learn: bool = False

        # Enforce Phase 1 PrecisionPolicy
        self.precision_policy = PrecisionPolicy(
            mode=config.precision_policy,
            allow_diagnostic_float32_learning=config.allow_diagnostic_float32_learning,
        )
        self.precision_resolution = enforce_policy(
            self.precision_policy,
            online_learning=config.plasticity.a5_enabled,
            raise_on_violation=True,
        )

        rng = np.random.default_rng(config.seed)

        # Build neuron registry: inputs -> column units -> optional OP4b VIP/SST interneurons
        neuron_configs: List[NeuronConfig] = []
        neuron_roles: List[str] = []

        self.input_neuron_ids: List[int] = []
        in_ncfg = config.input_unit.to_neuron_config(adex_enabled=False)
        for i in range(config.num_inputs):
            self.input_neuron_ids.append(len(neuron_configs))
            neuron_configs.append(in_ncfg)
            neuron_roles.append(f"input_{i}")

        self.column_neuron_ids: Dict[Tuple[int, int], List[int]] = {}
        for li, layer in enumerate(config.layers):
            unit_ncfg = layer.unit.to_neuron_config(adex_enabled=config.adaptation.adex_enabled)
            for ci in range(layer.num_columns):
                ids: List[int] = []
                for ui in range(layer.units_per_column):
                    ids.append(len(neuron_configs))
                    neuron_configs.append(unit_ncfg)
                    neuron_roles.append(f"L{li}_C{ci}_U{ui}")
                self.column_neuron_ids[(li, ci)] = ids

        self.vip_neuron_ids: Dict[Tuple[int, int], int] = {}
        self.sst_neuron_ids: Dict[Tuple[int, int], int] = {}
        if config.coordination.op4b_enabled:
            inter_cfg = NeuronConfig(num_dendrites=1)
            for li, layer in enumerate(config.layers):
                for ci in range(layer.num_columns):
                    vip_id = len(neuron_configs)
                    neuron_configs.append(inter_cfg)
                    neuron_roles.append(f"L{li}_C{ci}_VIP")
                    self.vip_neuron_ids[(li, ci)] = vip_id

                    sst_id = len(neuron_configs)
                    neuron_configs.append(inter_cfg)
                    neuron_roles.append(f"L{li}_C{ci}_SST")
                    self.sst_neuron_ids[(li, ci)] = sst_id

        # Build directed edges from routing table
        edges: List[DirectedEdge] = []
        self.edge_is_coordination: List[bool] = []
        self.edge_dst_layer: List[int] = []
        self.edge_dst_local_idx: List[int] = []

        for conn in config.resolved_routing():
            src_ids = self.input_neuron_ids if conn.src_layer == -1 else self.column_neuron_ids[(conn.src_layer, conn.src_column)]
            dst_ids = self.column_neuron_ids[(conn.dst_layer, conn.dst_column)]
            dst_is_point = neuron_configs[dst_ids[0]].point_neuron

            if conn.pattern == "one_to_one":
                n_pairs = min(len(src_ids), len(dst_ids))
                pairs = [(i, src_ids[i], i, dst_ids[i]) for i in range(n_pairs)]
            elif conn.pattern == "lateral":
                pairs = [
                    (si, s, di, d)
                    for si, s in enumerate(src_ids)
                    for di, d in enumerate(dst_ids)
                    if s != d
                ]
            else:
                # all_to_all, feed_forward, recurrent, skip
                pairs = [
                    (si, s, di, d)
                    for si, s in enumerate(src_ids)
                    for di, d in enumerate(dst_ids)
                ]

            # Iterate in exact (pre_idx, delay_idx, post_idx) order for v0.7.2 RNG parity
            if conn.pattern in ("all_to_all", "feed_forward", "recurrent", "skip"):
                for si, pre_id in enumerate(src_ids):
                    for d_idx, d_ms in enumerate(conn.delays_ms):
                        for di, post_id in enumerate(dst_ids):
                            self._append_routed_edge(
                                edges, rng, pre_id, post_id, si, di, d_idx, d_ms,
                                conn, dst_is_point, neuron_configs[post_id],
                            )
            else:
                for si, pre_id, di, post_id in pairs:
                    for d_idx, d_ms in enumerate(conn.delays_ms):
                        self._append_routed_edge(
                            edges, rng, pre_id, post_id, si, di, d_idx, d_ms,
                            conn, dst_is_point, neuron_configs[post_id],
                        )

        # Optional OP4b VIP -> SST -> Pyr disinhibitory coordination edges
        if config.coordination.op4b_enabled:
            c_cfg = config.coordination
            for (li, ci), unit_ids in self.column_neuron_ids.items():
                vip_id = self.vip_neuron_ids[(li, ci)]
                sst_id = self.sst_neuron_ids[(li, ci)]
                edges.append(
                    DirectedEdge(
                        pre_id=vip_id,
                        post_id=sst_id,
                        target_compartment="soma",
                        synapse_config=SynapseConfig(
                            receptor="GABA_A",
                            g_bar_nS=c_cfg.vip_to_sst_g_bar_nS,
                            delay_ms=c_cfg.vip_to_sst_delay_ms,
                            u_baseline=0.6,
                            tau_d_ms=80.0,
                            facilitation_enabled=False,
                            tau_decay_ms=20.0,
                            w_init=1.0,
                        ),
                        plasticity_config=None,
                        is_sst_output=False,
                    )
                )
                self.edge_is_coordination.append(True)
                self.edge_dst_layer.append(li)
                self.edge_dst_local_idx.append(-1)

                for ui, pyr_id in enumerate(unit_ids):
                    target_comp = "soma" if neuron_configs[pyr_id].point_neuron else "dend_0"
                    edges.append(
                        DirectedEdge(
                            pre_id=sst_id,
                            post_id=pyr_id,
                            target_compartment=target_comp,
                            synapse_config=SynapseConfig(
                                receptor="GABA_A",
                                g_bar_nS=c_cfg.sst_to_pyr_g_bar_nS,
                                delay_ms=c_cfg.sst_to_pyr_delay_ms,
                                u_baseline=0.55,
                                tau_d_ms=100.0,
                                facilitation_enabled=False,
                                tau_decay_ms=20.0,
                                w_init=1.0,
                            ),
                            plasticity_config=None,
                            is_sst_output=True,
                        )
                    )
                    self.edge_is_coordination.append(True)
                    self.edge_dst_layer.append(li)
                    self.edge_dst_local_idx.append(ui)

        # Build underlying validated MicrocircuitNetworkV1
        self.net = MicrocircuitNetworkV1(
            neuron_configs=neuron_configs,
            edges=edges,
            solver=config.solver,
            modulation=config.coordination.to_modulation_config(),
            neuron_roles=neuron_roles,
            device=self.device,
            precision_policy=self.precision_policy,
        )

        # Build modular readout heads
        self.readouts: Dict[str, ModularReadoutHead] = {}
        for h_idx, r_cfg in enumerate(config.readouts):
            src_ids_r: List[int] = []
            for col in r_cfg.source_columns:
                src_ids_r.extend(self.column_neuron_ids[(r_cfg.source_layer, col)])
            self.readouts[r_cfg.name] = ModularReadoutHead(
                r_cfg, src_ids_r, seed=config.seed + 1009 * (h_idx + 1)
            )
        self.default_readout_name = config.readouts[0].name

        # Notify Phase 3 hook
        self.consolidation_hook.on_network_init(self)

    def _append_routed_edge(
        self,
        edges: List[DirectedEdge],
        rng: np.random.Generator,
        pre_id: int,
        post_id: int,
        pre_local: int,
        post_local: int,
        d_idx: int,
        d_ms: float,
        conn: RoutingConnectionConfig,
        dst_is_point: bool,
        post_cfg: NeuronConfig,
    ) -> None:
        plast_cfg = self.config.plasticity.to_plasticity_config() if conn.plastic else None
        if dst_is_point:
            target_comps = ["soma"]
            g_scale = 1.0
        else:
            comps = [c for c in conn.target_compartments if c in post_cfg.compartment_names]
            if not comps:
                target_comps = ["soma"]
                g_scale = 1.0
            elif conn.dendrite_routing == "all_dendrites":
                target_comps = list(comps)
                g_scale = 1.0 / float(len(target_comps))
            elif conn.dendrite_routing == "one_per_dendrite":
                target_comps = [comps[pre_local % len(comps)]]
                g_scale = 1.0
            elif len(comps) == 1:
                target_comps = [comps[0]]
                g_scale = 1.0
            else:
                # Match v0.7.2 compartment routing: dend_0 if d_idx == 0 and pre_local % 2 == 0 else dend_1
                target_comps = [comps[0] if (d_idx == 0 and pre_local % 2 == 0) else comps[1]]
                g_scale = 1.0

        for target_comp in target_comps:
            w0 = float(rng.uniform(self.config.plasticity.w_init_low, self.config.plasticity.w_init_high))
            syn_cfg = self.config.adaptation.to_synapse_config(delay_ms=d_ms, w_init=w0)
            if g_scale != 1.0:
                syn_cfg = SynapseConfig(
                    receptor=syn_cfg.receptor,
                    g_bar_nS=syn_cfg.g_bar_nS * g_scale,
                    delay_ms=syn_cfg.delay_ms,
                    u_baseline=syn_cfg.u_baseline,
                    tau_d_ms=syn_cfg.tau_d_ms,
                    tau_f_ms=syn_cfg.tau_f_ms,
                    facilitation_enabled=syn_cfg.facilitation_enabled,
                    tau_decay_ms=syn_cfg.tau_decay_ms,
                    tau_rise_ms=syn_cfg.tau_rise_ms,
                    w_init=syn_cfg.w_init,
                    g_bar_nmda_nS=syn_cfg.g_bar_nmda_nS * g_scale,
                    tau_rise_nmda_ms=syn_cfg.tau_rise_nmda_ms,
                    tau_decay_nmda_ms=syn_cfg.tau_decay_nmda_ms,
                )
            edges.append(
                DirectedEdge(
                    pre_id=pre_id,
                    post_id=post_id,
                    target_compartment=target_comp,
                    synapse_config=syn_cfg,
                    plasticity_config=plast_cfg,
                    is_sst_output=False,
                )
            )
            self.edge_is_coordination.append(False)
            self.edge_dst_layer.append(conn.dst_layer)
            self.edge_dst_local_idx.append(post_local)

    def accounting(self) -> NetworkAccounting:
        """Return explicit neuron, compartment, edge, and parameter accounting."""
        n_in = len(self.input_neuron_ids)
        n_col = sum(len(ids) for ids in self.column_neuron_ids.values())
        n_coord = len(self.vip_neuron_ids) + len(self.sst_neuron_ids)
        total_neurons = len(self.net.neurons)
        total_compartments = sum(n.cfg.num_compartments for n in self.net.neurons)
        directed_edges = len(self.net.edges)
        plastic_edges = sum(1 for pl in self.net.plasticity if pl is not None)
        coordination_edges = sum(1 for flag in self.edge_is_coordination if flag)
        readout_params = sum(h.num_parameters for h in self.readouts.values())
        trainable_params = plastic_edges + readout_params
        total_params = directed_edges + readout_params

        any_comp = any(l.unit.compartmental for l in self.config.layers)
        return NetworkAccounting(
            num_input_neurons=n_in,
            num_column_neurons=n_col,
            num_coordination_neurons=n_coord,
            total_neurons=total_neurons,
            total_compartments=total_compartments,
            directed_edges=directed_edges,
            plastic_edges=plastic_edges,
            coordination_edges=coordination_edges,
            readout_parameters=readout_params,
            trainable_parameters=trainable_params,
            total_parameters=total_params,
            mechanisms={
                "k2_compartmental": any_comp,
                "a5_stdp": self.config.plasticity.a5_enabled,
                "stp": self.config.adaptation.stp_enabled,
                "adex_adaptation": self.config.adaptation.adex_enabled,
                "op4a": self.config.coordination.op4a_enabled,
                "op4b": self.config.coordination.op4b_enabled,
                "consolidation": self.config.consolidation.enabled,
            },
            precision_mode=self.precision_policy.mode,
        )

    def set_modulation(
        self,
        *,
        ach_nicotinic: Optional[float] = None,
        mglur_group1: Optional[float] = None,
    ) -> None:
        """Update OP4a neuromodulation channels (no-op when op4a_enabled=False)."""
        if not self.config.coordination.op4a_enabled:
            return
        self.net.mod.set_channels(ach_nicotinic=ach_nicotinic, mglur_group1=mglur_group1)

    def reset_trial_state(self) -> None:
        """Reset membrane, STP, and eligibility state while preserving synaptic weights."""
        saved_w = [s.w.clone() for s in self.net.synapses]
        self.net.reset_state()
        for s, w in zip(self.net.synapses, saved_w):
            s.set_weights(w)

    def run_trial(
        self,
        spike_train: np.ndarray,
        *,
        target_y: Optional[int] = None,
        learn: bool = False,
        readout_name: Optional[str] = None,
        context_id: Optional[str] = None,
        vip_drive_by_column: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> TrialResult:
        """Run one event-driven spike-train trial with modular readout and optional A5 plasticity."""
        if learn:
            check_online_learning_allowed(self.precision_policy)

        if readout_name is not None:
            r_name = readout_name
        else:
            r_name = self.consolidation_hook.resolve_readout_name(context_id, self.default_readout_name)
        if r_name not in self.readouts:
            raise KeyError(f"Unknown readout head {r_name!r}; available: {list(self.readouts)}")

        self.reset_trial_state()
        T = int(spike_train.shape[0])
        n_in = min(self.config.num_inputs, int(spike_train.shape[1]))
        dt_ms = self.config.solver.dt_ms
        td = self.net.dtype
        dev = self.net.device
        n_neurons = self.net.num_neurons

        counts_all = [0] * n_neurons
        v_max_all = [-1e9] * n_neurons
        need_dend_peaks = any(h.cfg.mode == "branch_aware_spike_count" for h in self.readouts.values())
        v_dend_max_t: Optional[List[Optional[torch.Tensor]]] = (
            [
                torch.full((self.net.neurons[nid].cfg.num_dendrites,), -1e9, dtype=td, device=dev)
                if self.net.neurons[nid].cfg.num_dendrites > 0
                else None
                for nid in range(n_neurons)
            ]
            if need_dend_peaks
            else None
        )
        p_peak_per_edge = [0.0] * len(self.net.edges)

        # Windowed counts per readout if window_start/end specified
        windowed_counts: Dict[str, Dict[int, int]] = {}
        for name, head in self.readouts.items():
            if head.cfg.window_start_step is not None or head.cfg.window_end_step is not None:
                windowed_counts[name] = {nid: 0 for nid in head.source_neuron_ids}

        for t in range(T):
            i_ext_map: Dict[int, torch.Tensor] = {}
            for ch in range(n_in):
                if spike_train[t, ch] > 0.5:
                    i_ext_map[self.input_neuron_ids[ch]] = torch.tensor(
                        [[self.config.input_current_pA]], dtype=td, device=dev
                    )
            if vip_drive_by_column and self.config.coordination.op4b_enabled:
                for key, drive_pA in vip_drive_by_column.items():
                    if key in self.vip_neuron_ids and drive_pA != 0.0:
                        vid = self.vip_neuron_ids[key]
                        nc = self.net.neurons[vid].n_comp
                        cur = torch.zeros((1, nc), dtype=td, device=dev)
                        cur[0, self.net.neurons[vid].soma_idx] = float(drive_pA)
                        i_ext_map[vid] = cur

            outs = self.net.step(i_ext_by_neuron=i_ext_map, modulator_delta=0.0, dt_ms=dt_ms)

            for nid in range(n_neurons):
                o = outs[nid]
                spiked = bool(o.spikes[0].item())
                if spiked:
                    counts_all[nid] += 1
                    for name, wmap in windowed_counts.items():
                        hcfg = self.readouts[name].cfg
                        lo = hcfg.window_start_step or 0
                        hi = hcfg.window_end_step if hcfg.window_end_step is not None else T
                        if nid in wmap and lo <= t < hi:
                            wmap[nid] += 1
                v_soma = float(o.v_mV[0, self.net.neurons[nid].soma_idx].item())
                if v_soma > v_max_all[nid]:
                    v_max_all[nid] = v_soma
                if v_dend_max_t is not None and v_dend_max_t[nid] is not None:
                    kd = self.net.neurons[nid].cfg.num_dendrites
                    v_dend_max_t[nid] = torch.maximum(v_dend_max_t[nid], o.v_mV[0, :kd])

            for ei, pl in enumerate(self.net.plasticity):
                if pl is not None:
                    pv = float(pl.p.max().item())
                    if pv > p_peak_per_edge[ei]:
                        p_peak_per_edge[ei] = pv

        # Evaluate all modular readouts
        duration_ms = T * dt_ms
        all_readouts: Dict[str, ReadoutOutput] = {}
        for name, head in self.readouts.items():
            if name in windowed_counts:
                h_counts = np.array([windowed_counts[name][nid] for nid in head.source_neuron_ids], dtype=np.float64)
            else:
                h_counts = np.array([counts_all[nid] for nid in head.source_neuron_ids], dtype=np.float64)
            h_vpeaks = np.array([v_max_all[nid] for nid in head.source_neuron_ids], dtype=np.float64)
            h_vdend = (
                [
                    v_dend_max_t[nid].detach().cpu().numpy()
                    if v_dend_max_t[nid] is not None
                    else np.empty((0,), dtype=np.float64)
                    for nid in head.source_neuron_ids
                ]
                if v_dend_max_t is not None
                else None
            )
            all_readouts[name] = head.evaluate(h_counts, h_vpeaks, duration_ms, dendrite_peaks_mV=h_vdend)

        active_ro = all_readouts[r_name]
        pred = active_ro.pred

        # Apply A5 three-factor STDP update when learn=True
        max_abs_dw = 0.0
        bound_hits_min = 0
        bound_hits_max = 0
        p_cfg = self.config.plasticity

        if learn and target_y is not None and p_cfg.a5_enabled:
            active_src_ids = self.readouts[r_name].source_neuron_ids
            post_to_out_idx = {nid: idx for idx, nid in enumerate(active_src_ids)}

            for ei, edge in enumerate(self.net.edges):
                plast = self.net.plasticity[ei]
                if plast is None:
                    continue
                post_id = edge.post_id
                out_idx = post_to_out_idx.get(post_id)

                if out_idx is not None:
                    if out_idx == target_y:
                        delta = 1.0 if pred != target_y else 0.25
                    else:
                        delta = -1.0 if (counts_all[post_id] > 0 or pred != target_y) else -0.15
                else:
                    # Hidden-layer plastic edge: global error-modulated reinforcement
                    delta = 0.25 if pred == target_y else -0.25

                w_old = float(self.net.synapses[ei].w.item())
                e_eff = float(plast.e.item())

                if p_cfg.subthreshold_eligibility and counts_all[post_id] == 0 and delta > 0.0:
                    v_th = float(self.net.neurons[post_id].cfg.v_thresh_ais_mV)
                    dep_frac = max(0.0, min(1.0, (v_max_all[post_id] - p_cfg.v_rest_mV) / max(1.0, (v_th - p_cfg.v_rest_mV))))
                    e_eff = p_cfg.subthreshold_scale * p_peak_per_edge[ei] * dep_frac

                e_eff = max(-p_cfg.e_clip, min(p_cfg.e_clip, e_eff))
                dw = p_cfg.eta_eff * delta * e_eff
                dw = self.consolidation_hook.filter_weight_update(ei, w_old, dw, context_id=context_id)

                w_unclamped = w_old + dw
                if w_unclamped <= p_cfg.w_min:
                    bound_hits_min += 1
                elif w_unclamped >= p_cfg.w_max:
                    bound_hits_max += 1
                w_new = max(p_cfg.w_min, min(p_cfg.w_max, w_unclamped))
                max_abs_dw = max(max_abs_dw, abs(w_new - w_old))
                self.net.synapses[ei].set_weights(torch.tensor([w_new], dtype=td, device=dev))

        res = TrialResult(
            pred=pred,
            readout=active_ro,
            all_readouts=all_readouts,
            spike_counts_all=counts_all,
            membrane_peaks_all=v_max_all,
            max_abs_dw=max_abs_dw,
            bound_hits_min=bound_hits_min,
            bound_hits_max=bound_hits_max,
        )
        self._last_trial_spike_train = spike_train
        self._last_trial_target_y = target_y
        self._last_trial_learn = learn
        self.consolidation_hook.on_trial_end(self, res, context_id=context_id)
        return res

    def notify_task_boundary(self, task_id: str) -> None:
        """Notify the active Phase 3 consolidation hook of a task boundary."""
        self.consolidation_hook.on_task_boundary(self, task_id)

    def run_adaptation_stream(
        self,
        spikes: np.ndarray,
        *,
        g_bg_base_nS: float = 20.0,
        g_sig_nS: float = 22.0,
    ) -> np.ndarray:
        """Run batched fast-adaptation stream (Cap 4) using this network's unit, STP-AdEx, and precision config."""
        B, T, _ = spikes.shape
        unit_cfg = self.config.layers[0].unit.to_neuron_config(adex_enabled=self.config.adaptation.adex_enabled)
        dt_ms = self.config.solver.dt_ms
        td = self.precision_policy.state_dtype
        use_stp = self.config.adaptation.stp_enabled
        u_stp = self.config.adaptation.u_baseline if use_stp else 1.0
        tau_rec = self.config.adaptation.tau_d_ms if use_stp else 0.0

        neuron = UnifiedNeuronV1(
            unit_cfg,
            solver=self.config.solver,
            batch_size=B,
            device=self.device,
            precision_policy=self.precision_policy,
        )
        nc = neuron.n_comp
        g = torch.zeros((B, nc), dtype=td, device=self.device)
        x0 = torch.ones((B,), dtype=td, device=self.device)
        d_ampa = math.exp(-dt_ms / self.config.adaptation.tau_decay_ms)
        d_rec = math.exp(-dt_ms / tau_rec) if tau_rec > 0.0 else 0.0
        g_bg = (g_bg_base_nS / u_stp) if use_stp else g_bg_base_nS
        sp_t = torch.tensor(spikes, dtype=td, device=self.device)
        spk = np.zeros((B, T), dtype=np.float64)

        dend_0 = 0
        dend_1 = 1 if nc > 1 else 0
        for t in range(T):
            g.mul_(d_ampa)
            if use_stp:
                x0 = 1.0 - (1.0 - x0) * d_rec
                r0 = sp_t[:, t, 0] * (u_stp * x0)
                x0 = torch.clamp(x0 - r0, 0.05, 1.0)
            else:
                r0 = sp_t[:, t, 0]
            g[:, dend_0] += r0 * g_bg
            g[:, dend_1] += sp_t[:, t, 1] * g_sig_nS
            o = neuron.step(g_ampa_nS=g, dt_ms=dt_ms)
            spk[:, t] = o.spikes.detach().cpu().numpy()
        return spk

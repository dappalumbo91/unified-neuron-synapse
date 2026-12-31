"""Stage D / Gate G3: Sparse directed microcircuit network (OP-5) with OP-4a modulation and OP-4b disinhibition.

Event Timing Contract (v0.6.1):
- Step 1: Each DynamicSynapseV1 advances across (t, t + dt], delivering delayed packets whose
  t_arrival = t_emit + delay_ms falls in (t, t + dt] and recording them in `last_arrived_events`.
- Step 2: Each UnifiedNeuronV1 advances across (t, t + dt] under those arrived conductances and
  produces exact interpolated soma/AIS spike timestamps t_emit in (t, t + dt].
- Step 3:
  * Presynaptic emission at t_emit executes STP (u, x) release, captures w_e, and enqueues the
    delayed packet at t_arrival = t_emit + delay_ms (delay applied once and only once).
  * Pluggable ThreeFactorSTDP advances across (t, t + dt] using `synapse.last_arrived_events`
    (t_arrival) paired with postsynaptic spike timestamps (t_post) in exact sub-step time order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..config import ModulationConfig, NeuronConfig, PlasticityConfig, SolverConfig, SynapseConfig
from ..modulation import NeuromodulatorState
from ..neuron import NeuronStepOutput, UnifiedNeuronV1
from ..plasticity import ThreeFactorSTDP
from ..precision import check_online_learning_allowed, coerce_precision_policy
from ..synapse import DynamicSynapseV1


@dataclass(frozen=True)
class DirectedEdge:
    pre_id: int
    post_id: int
    target_compartment: str
    synapse_config: SynapseConfig
    plasticity_config: Optional[PlasticityConfig] = None
    is_sst_output: bool = False


class MicrocircuitNetworkV1:
    """Sparse directed network connecting configured UnifiedNeuronV1 units via DynamicSynapseV1 edges."""

    def __init__(
        self,
        neuron_configs: Sequence[NeuronConfig],
        edges: Sequence[DirectedEdge],
        solver: SolverConfig | None = None,
        modulation: ModulationConfig | None = None,
        neuron_roles: Optional[Sequence[str]] = None,
        device: str | torch.device = "cpu",
        precision_policy=None,
    ) -> None:
        self.solver = solver or SolverConfig()
        self.device = torch.device(device)
        # Optional v0.8.0 precision policy; None keeps the legacy solver.dtype behavior.
        self.precision_policy = coerce_precision_policy(precision_policy)
        if self.precision_policy is None:
            self.dtype = torch.float64 if self.solver.dtype == "float64" else torch.float32
        else:
            self.dtype = self.precision_policy.state_dtype
        self.mod = NeuromodulatorState(modulation)

        self.neurons: List[UnifiedNeuronV1] = [
            UnifiedNeuronV1(cfg, self.solver, batch_size=1, device=self.device, precision_policy=self.precision_policy)
            for cfg in neuron_configs
        ]
        self.num_neurons = len(self.neurons)
        self.roles = list(neuron_roles) if neuron_roles is not None else [f"neuron_{i}" for i in range(self.num_neurons)]

        self.edges: List[DirectedEdge] = list(edges)
        self.synapses: List[DynamicSynapseV1] = []
        self.plasticity: List[Optional[ThreeFactorSTDP]] = []

        for e in self.edges:
            if not (0 <= e.pre_id < self.num_neurons and 0 <= e.post_id < self.num_neurons):
                raise ValueError(f"Edge ({e.pre_id}->{e.post_id}) out of neuron range 0..{self.num_neurons - 1}")
            post_n = self.neurons[e.post_id]
            if e.target_compartment not in post_n.comp_to_idx:
                raise ValueError(f"Compartment {e.target_compartment!r} not in neuron {e.post_id} ({post_n.comp_names})")
            self.synapses.append(DynamicSynapseV1(e.synapse_config, self.solver, num_synapses=1, device=self.device, precision_policy=self.precision_policy))
            if e.plasticity_config is not None:
                self.plasticity.append(ThreeFactorSTDP(e.plasticity_config, num_synapses=1, dtype=self.dtype, device=self.device, precision_policy=self.precision_policy))
            else:
                self.plasticity.append(None)

        self.t_ms: float = 0.0

    def reset_state(self) -> None:
        for n in self.neurons:
            n.reset_state()
        for s in self.synapses:
            s.reset_state()
        for p in self.plasticity:
            if p is not None:
                p.reset_state()
        self.t_ms = 0.0

    def step(
        self,
        i_ext_by_neuron: Optional[Dict[int, torch.Tensor]] = None,
        modulator_delta: float = 0.0,
        dt_ms: Optional[float] = None,
    ) -> List[NeuronStepOutput]:
        """Advance all synapses and neurons by one fixed step dt_ms."""
        dt = float(self.solver.dt_ms if dt_ms is None else dt_ms)
        if modulator_delta != 0.0:
            check_online_learning_allowed(self.precision_policy)
        g_ampa = [n._zero_comp() for n in self.neurons]
        g_nmda = [n._zero_comp() for n in self.neurons]
        g_gaba = [n._zero_comp() for n in self.neurons]

        ach_gain = self.mod.sst_inhibitory_gain()
        mglur_bias = self.mod.sst_mglur1_bias_pA()

        # 1. Advance receptor conductances for all edges (delivering delayed packets due in (t, t + dt])
        for ei, edge in enumerate(self.edges):
            g_edge = self.synapses[ei].step(dt_ms=dt)[0]
            if edge.is_sst_output:
                g_edge = g_edge * ach_gain
            c_idx = self.neurons[edge.post_id].comp_to_idx[edge.target_compartment]
            rec = edge.synapse_config.receptor
            if rec == "AMPA":
                g_ampa[edge.post_id][0, c_idx] = g_ampa[edge.post_id][0, c_idx] + g_edge
                if edge.synapse_config.g_bar_nmda_nS > 0.0:
                    g_nmda_edge = self.synapses[ei].conductance_nmda_nS[0]
                    if edge.is_sst_output:
                        g_nmda_edge = g_nmda_edge * ach_gain
                    g_nmda[edge.post_id][0, c_idx] = g_nmda[edge.post_id][0, c_idx] + g_nmda_edge
            elif rec == "NMDA":
                g_nmda[edge.post_id][0, c_idx] = g_nmda[edge.post_id][0, c_idx] + g_edge
            elif rec == "GABA_A":
                g_gaba[edge.post_id][0, c_idx] = g_gaba[edge.post_id][0, c_idx] + g_edge

        # 2. Step each neuron
        outputs: List[NeuronStepOutput] = []
        for ni, neuron in enumerate(self.neurons):
            i_ext = neuron._zero_comp()
            if i_ext_by_neuron is not None and ni in i_ext_by_neuron:
                i_ext = i_ext + i_ext_by_neuron[ni].to(device=self.device, dtype=self.dtype)
            if "sst" in self.roles[ni].lower() and mglur_bias != 0.0:
                i_ext[0, neuron.soma_idx] = i_ext[0, neuron.soma_idx] + mglur_bias
            out = neuron.step(
                i_ext_pA=i_ext,
                g_ampa_nS=g_ampa[ni],
                g_nmda_nS=g_nmda[ni],
                g_gaba_a_nS=g_gaba[ni],
                dt_ms=dt,
                adex_enabled=True,
            )
            outputs.append(out)

        # 3. Enqueue presynaptic releases at t_emit + update pluggable STDP at delayed t_arrival
        for ei, edge in enumerate(self.edges):
            pre_out = outputs[edge.pre_id]
            post_out = outputs[edge.post_id]
            pre_spiked = bool(pre_out.spikes[0].item())
            post_spiked = bool(post_out.spikes[0].item())
            if pre_spiked:
                t_sp = float(pre_out.spike_times_ms[0].item())
                self.synapses[ei].on_presynaptic_spike(0, t_sp)
            plast = self.plasticity[ei]
            if plast is not None:
                pre_arrivals = [
                    (ev.t_arrival_ms, ev.edge_idx)
                    for ev in self.synapses[ei].last_arrived_events
                ]
                post_events = (
                    [(float(post_out.spike_times_ms[0].item()), 0)]
                    if post_spiked
                    else []
                )
                plast.step_events(
                    dt_ms=dt,
                    pre_arrival_events=pre_arrivals,
                    post_spike_events=post_events,
                )
                if modulator_delta != 0.0:
                    new_w = plast.apply_modulator(self.synapses[ei].w, modulator_delta)
                    self.synapses[ei].set_weights(new_w)

        self.t_ms += dt
        return outputs


def build_vip_sst_pyr_circuit(
    solver: SolverConfig | None = None,
    modulation: ModulationConfig | None = None,
    device: str | torch.device = "cpu",
) -> MicrocircuitNetworkV1:
    """OP-4b: 3-neuron VIP -> SST -> Pyr disinhibitory microcircuit (animal_model_causal).

    VIP (id 0) and SST (id 1) are evidence-limited placeholder instances of UnifiedNeuronV1;
    Pyr (id 2) is a K=2 provisional human acute L2/3 IT neuron.
    """
    vip_cfg = NeuronConfig(num_dendrites=1)
    sst_cfg = NeuronConfig(num_dendrites=1)
    pyr_cfg = NeuronConfig(num_dendrites=2)

    edges = [
        DirectedEdge(
            pre_id=0,
            post_id=1,
            target_compartment="soma",
            synapse_config=SynapseConfig(
                receptor="GABA_A", g_bar_nS=160.0, delay_ms=1.0,
                u_baseline=0.6, tau_d_ms=80.0, facilitation_enabled=False, tau_decay_ms=20.0, w_init=1.0,
            ),
            is_sst_output=False,
        ),
        DirectedEdge(
            pre_id=1,
            post_id=2,
            target_compartment="dend_0",
            synapse_config=SynapseConfig(
                receptor="GABA_A", g_bar_nS=120.0, delay_ms=1.5,
                u_baseline=0.55, tau_d_ms=100.0, facilitation_enabled=False, tau_decay_ms=20.0, w_init=1.0,
            ),
            is_sst_output=True,
        ),
    ]
    return MicrocircuitNetworkV1(
        neuron_configs=[vip_cfg, sst_cfg, pyr_cfg],
        edges=edges,
        solver=solver,
        modulation=modulation,
        neuron_roles=["VIP_placeholder", "SST_placeholder", "L23_IT_Pyr_provisional"],
        device=device,
    )

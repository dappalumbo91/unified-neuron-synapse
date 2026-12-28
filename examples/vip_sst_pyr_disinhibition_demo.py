"""Runnable demo: OP-4b VIP -> SST -> Pyr emergent disinhibition using UnifiedNeuronV1 + DynamicSynapseV1."""
import torch
from unified_neuron_synapse import SolverConfig, build_vip_sst_pyr_circuit


def run_condition(vip_drive_pA: float, duration_ms: float = 200.0) -> dict:
    net = build_vip_sst_pyr_circuit(solver=SolverConfig(dt_ms=0.1))
    steps = int(duration_ms / 0.1)
    counts = [0, 0, 0]
    i_ext = {
        0: torch.tensor([[0.0, vip_drive_pA, 0.0]], dtype=torch.float64),
        1: torch.tensor([[0.0, 500.0, 0.0]], dtype=torch.float64),
        2: torch.tensor([[700.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
    }
    for _ in range(steps):
        outs = net.step(i_ext_by_neuron=i_ext)
        for i, o in enumerate(outs):
            if bool(o.spikes[0]):
                counts[i] += 1
    return {"VIP": counts[0], "SST": counts[1], "Pyr": counts[2]}


if __name__ == "__main__":
    base = run_condition(vip_drive_pA=0.0)
    disinh = run_condition(vip_drive_pA=700.0)
    print("VIP OFF (SST inhibits Pyr dend_0):", base)
    print("VIP ON  (VIP inhibits SST -> Pyr disinhibited):", disinh)

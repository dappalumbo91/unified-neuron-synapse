# Gate B Follow-Up (v0.6.1): Delayed-Arrival STDP Timing & B4 Shared-Synapse Interference Audit

**Architecture Version:** `v0.6.1`  
**Preservation Notice:** `v0.6.0` Gate B results (`docs/validation/GATE_B_LEARNING_DEMONSTRATIONS_REPORT.md/.json`) and all 19 `v0.6.0` ledger records remain **immutable and untouched**.

---

## 1. Task 1 — `ThreeFactorSTDP` Event Timeline Audit & Fix

### Explicit Event Timeline Contract (`v0.6.1`)
1. **`t_emit`:** Presynaptic soma/AIS spike emission timestamp (`NeuronStepOutput.spike_times_ms`).
2. **`t_release_capture == t_emit`:** Presynaptic STP `(u, x)` update, release `q = u^+ x^-`, and long-term weight `w_e` capture execute at `t_emit` inside `DynamicSynapseV1.on_presynaptic_spike()` (Approved Decisions 2 & 4, **unchanged**).
3. **`t_arrival = t_emit + delay_ms`:** Effective presynaptic arrival timestamp at the postsynaptic synapse. `delay_ms` is applied **once and only once** when enqueuing `DelayedReleaseEvent`. In `v0.6.1`, `DynamicSynapseV1.step()` exposes `last_arrived_events`, and `MicrocircuitNetworkV1.step()` passes those exact arrival timestamps alongside postsynaptic spike timestamps `t_post` into `ThreeFactorSTDP.step_events()`, which processes all sub-step events in exact chronological order with symmetric neutral handling for simultaneous events (`t_arrival == t_post`).

### Unit Test Verification (`tests/synapse/test_v061_stdp_timing.py`)
Six deterministic unit tests verify:
- `delay_ms == 0.0` matches immediate STDP to `1e-12`;
- `delay_ms > 0.0` shifts pre-trace arrival by exact `delay_ms`;
- Opposite-side pairing: `t_emit < t_post < t_emit + delay_ms` produces **LTD**, whereas `t_emit + delay_ms < t_post` produces **LTP**;
- Simultaneous arrival (`t_arrival == t_post`) is neutral (`e == 0.0`);
- Multiple concurrent in-flight delayed spikes arrive without drops or duplication;
- End-to-end `MicrocircuitNetworkV1` confirms `delay_ms` is applied **once and only once** while STP depletion remains at `t_emit`.

### B3 Sequence Discrimination Results (`A->B` vs `B->A`, Same Hardware: CPU)
- **Historical `v0.6.0` baseline (3 seeds `[101, 202, 303]`):** `UAN_ThreeFactor_STDP = 0.500 +/- 0.000`.

| Condition | Params | 3-Seed Orig (`[101,202,303]`) | 10-Seed Orig (`[101..110]`) | 10-Seed Fresh Held-Out (`[101..110]`) |
|---|---:|---:|---:|---:|
| `UAN_Fixed` | 8 | 0.500 +/- 0.173 | 0.490 +/- 0.166 | 0.490 +/- 0.097 |
| `UAN_STP_Only` | 8 | 0.667 +/- 0.126 | 0.555 +/- 0.186 | 0.557 +/- 0.108 |
| `UAN_ThreeFactor_STDP` (`v0.6.1`) | 8 | 0.500 +/- 0.000 | **0.630 +/- 0.211** | **0.617 +/- 0.203** |
| `ParamMatched_Linear_8p` (CPU) | 8 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| `Conventional_GRU_194p` (CPU) | 194 | 0.833 +/- 0.289 | 0.700 +/- 0.258 | 0.700 +/- 0.258 |

- **Honest Failure Analysis:** Fixing arrival timing unlocked genuine sequence learning on 3 of 10 seeds (seed 104: `1.00` orig / `1.00` fresh; seed 105: `0.90` / `0.70`; seed 110: `0.90` / `0.97`), confirming the timing mechanism works. The remaining 7/10 seeds (including `101, 202, 303`) stayed at `0.500` due to **silent-output / initial-symmetry deadlock**: in pure pair-based STDP without homeostatic threshold adaptation or supervised postsynaptic teacher current, once an output neuron stops firing for a class, `r = 0` yields zero eligibility (`e = 0`) and weights cannot recover.

---

## 2. Task 3 — B4 Structural Audit & Shared-Synapse Interference Follow-Up

### Audit of `v0.6.0` B4
In `v0.6.0` B4 (`scripts/run_gate_b_learning.py`), Task 1 mapped `(0,1)->y=0, (2,3)->y=1` and Task 2 mapped `(0,2)->y=0, (1,3)->y=1`. Although both tasks shared all 4 channels and 8 synapses, **channel 0 mapped exclusively to `y=0` in BOTH tasks and channel 3 mapped exclusively to `y=1` in BOTH tasks**. A single static weight vector emphasizing `ch0->Y0` and `ch3->Y1` solves both tasks simultaneously without conflict, explaining why neither UAN (`0.767->0.767`) nor GRU (`0.517->0.600`) exhibited forgetting. **Therefore `v0.6.0` B4 did NOT establish catastrophic-forgetting resistance.**

### `B4_Interference` Follow-Up (Exact Label Reversal, `shared_synapses_fraction = 1.0`)
- **Task 1:** `(0,1)->y=0, (2,3)->y=1` (40 train, 20 test).
- **Task 2:** `(0,1)->y=1, (2,3)->y=0` (40 train, 20 test, zero replay — exact reversal on 100% shared channels and synapses; mathematically `Acc_T1 + Acc_T2 <= 1.0` for any static weight vector).
- **Forgetting Definition:** `Forgetting = Acc_T1_before - Acc_T1_after` (positive = forgetting, negative = backward transfer).

| Condition (10 seeds `[101..110]`, CPU) | Params | Shared Frac | `Acc_T1_before` | `Acc_T2` | `Acc_T1_after` | `Forgetting` |
|---|---:|---:|---:|---:|---:|---:|
| `UAN_Fixed` | 8 | 1.0 | 0.420 +/- 0.164 | 0.505 +/- 0.117 | 0.420 +/- 0.164 | `+0.000 +/- 0.000` |
| `UAN_STP_Only` | 8 | 1.0 | 0.465 +/- 0.160 | 0.470 +/- 0.067 | 0.465 +/- 0.160 | `+0.000 +/- 0.000` |
| `UAN_ThreeFactor_STDP` | 8 | 1.0 | **0.765 +/- 0.184** | **0.295 +/- 0.171** | 0.720 +/- 0.189 | `+0.045 +/- 0.142` |
| `ParamMatched_Linear_8p` | 8 | 1.0 | **0.910 +/- 0.129** | **0.940 +/- 0.061** | 0.135 +/- 0.075 | `+0.775 +/- 0.167` |
| `Conventional_GRU_230p` | 230 | 1.0 | 0.575 +/- 0.111 | 0.500 +/- 0.000 | 0.500 +/- 0.000 | `+0.075 +/- 0.111` |

- **Honest Scientific Conclusion:** Under genuine shared-synapse reversal interference, `ParamMatched_Linear_8p` acquired Task 2 (`0.940`) and suffered severe catastrophic forgetting (`+0.775`), whereas `UAN_ThreeFactor_STDP` **failed to acquire Task 2 (`Acc_T2 = 0.295`)** because Task 1 drove conflicting weights to `w_min = 0.05`, silencing the reversed target output neuron (plasticity-rigidity deadlock). Only seed 107 partially shifted (`0.95 -> 0.50`, `Fgt = +0.450`). **No continual-learning advantage is claimed.**

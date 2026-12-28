# Gate B — End-to-End Learning Demonstrations Report (`v0.6.0`)

**Random Seeds:** `[101, 202, 303]` (3 independent seeds per experiment x condition).
**Teaching Signal Separation:** Explicit signed teaching signal $\delta$ delivered at trial end (post-50 ms silent delay in B2), strictly separate from `OP-4a` (`ach_nicotinic = 0.0`, `mglur_group1 = 0.0`).
**Gate Independence:** Gate B learning outcomes are strictly independent of Gate A biological correspondence.

## 1. Multi-Seed Held-Out Test Accuracy (Mean +/- SD across 3 seeds)

| Experiment | `UAN_Fixed` | `UAN_STP_Only` | `UAN_ThreeFactor_STDP` | `Conventional_Baseline` |
|---|---|---|---|---|
| **B1 — Paired Association** | 0.467 +/- 0.058 | 0.567 +/- 0.104 | 0.767 +/- 0.189 | 0.983 +/- 0.029 |
| **B2 — Delayed Association** | 0.500 +/- 0.050 | 0.567 +/- 0.104 | 0.833 +/- 0.161 | 0.500 +/- 0.000 |
| **B3 — Sequence Discrimination** | 0.450 +/- 0.250 | 0.617 +/- 0.076 | 0.500 +/- 0.000 | 1.000 +/- 0.000 |
| **B4 — Sequential Two-Task Learning** | 0.492 +/- 0.038 | 0.533 +/- 0.038 | 0.700 +/- 0.156 | 0.625 +/- 0.132 |

## 2. B4 Sequential Two-Task Retention & Catastrophic Forgetting (Zero Replay)

| Condition | Task 1 Before (`Acc_T1_before`) | Task 2 (`Acc_T2`) | Task 1 After (`Acc_T1_after`) | Forgetting (`T1_before - T1_after`) |
|---|---:|---:|---:|---:|
| `UAN_Fixed` | 0.467 | 0.517 | 0.467 | +0.000 +/- 0.000 |
| `UAN_STP_Only` | 0.567 | 0.500 | 0.567 | +0.000 +/- 0.000 |
| `UAN_ThreeFactor_STDP` | 0.767 | 0.633 | 0.767 | +0.000 +/- 0.000 |
| `Conventional_Baseline` | 0.517 | 0.650 | 0.600 | -0.083 +/- 0.104 |

## 3. Compute, Wall-Clock Time, Memory & Energy Comparison

| Experiment | Condition | Params | Total Wall Time (3 seeds, s) | Peak VRAM (MB) | Energy |
|---|---|---:|---:|---:|---|
| B1 | `UAN_Fixed` | 8 | 39.02 | 0.00 | not_measured_cpu |
| B1 | `UAN_STP_Only` | 8 | 37.18 | 0.00 | not_measured_cpu |
| B1 | `UAN_ThreeFactor_STDP` | 8 | 38.77 | 0.00 | not_measured_cpu |
| B1 | `Conventional_Baseline` | 30 | 0.71 | 17.26 | {'gpu_avg_power_W': 55.82, 'estimated_gpu_energy_J': 32.294} |
| B2 | `UAN_Fixed` | 8 | 66.78 | 0.00 | not_measured_cpu |
| B2 | `UAN_STP_Only` | 8 | 54.32 | 0.00 | not_measured_cpu |
| B2 | `UAN_ThreeFactor_STDP` | 8 | 63.19 | 0.00 | not_measured_cpu |
| B2 | `Conventional_Baseline` | 230 | 0.46 | 25.29 | {'gpu_avg_power_W': 55.78, 'estimated_gpu_energy_J': 12.07} |
| B3 | `UAN_Fixed` | 8 | 52.55 | 0.00 | not_measured_cpu |
| B3 | `UAN_STP_Only` | 8 | 43.69 | 0.00 | not_measured_cpu |
| B3 | `UAN_ThreeFactor_STDP` | 8 | 47.45 | 0.00 | not_measured_cpu |
| B3 | `Conventional_Baseline` | 194 | 0.43 | 25.29 | {'gpu_avg_power_W': 55.88, 'estimated_gpu_energy_J': 7.918} |
| B4 | `UAN_Fixed` | 8 | 107.73 | 0.00 | not_measured_cpu |
| B4 | `UAN_STP_Only` | 8 | 100.44 | 0.00 | not_measured_cpu |
| B4 | `UAN_ThreeFactor_STDP` | 8 | 70.76 | 0.00 | not_measured_cpu |
| B4 | `Conventional_Baseline` | 230 | 0.36 | 25.29 | {'gpu_avg_power_W': 7.48, 'estimated_gpu_energy_J': 1.027} |

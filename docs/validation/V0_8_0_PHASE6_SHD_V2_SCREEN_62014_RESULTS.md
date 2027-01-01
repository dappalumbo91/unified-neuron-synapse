# SHD v2 paired screen on seed 62014 — underpowered, inconclusive

**Status:** Underpowered screen. No candidate is declared to pass or fail. The default engine is unchanged.

**Data:** [combined JSON](V0_8_0_PHASE6_SHD_V2_SCREEN_62014.json); initial and final weights, per-trial predictions and neuron spikes for each arm are in [screen_62014](screen_62014/). Runner: [run_v080_phase6_shd_v2_screen_62014.py](../../scripts/run_v080_phase6_shd_v2_screen_62014.py).

## Setup

- Seed **62014 was verified unused and is consumed**. The ledger, repository documents and code, local work-folder outputs, and evidence database contained no previous use. The only earlier code reference was the exclusive upper bound in range(62001, 62014).
- All arms used the same 200 training and 200 test trials (10 per class in each split), 3 epochs, batch size 32, and CPU float64. The data hash and initial input weights, recurrent weights and connectivity were identical across arms. C3 has a different initial readout because its readout shape differs.
- Before launch, all 74 Anchor fields, including its name, matched the saved benchmark-best configuration, with later-added opt-in fields at their defaults. Each candidate differed in exactly one field: C1 tau_nmda_decay_ms 60 to 100; C2 eta_syn 0.03 to 0.02; C3 readout_windows 5 to 10.
- Predictions and the intended screening rule were recorded before the run and are stored in the combined JSON. That rule allowed an accuracy drop of up to 3.5 pp: at n=200, the binomial SE is 3.43 pp at p=0.62 (maximum 3.54 pp), and the previous Anchor SD across 8 seeds was 3.52 pp. Because the screen did not reproduce the full-budget regime, this rule was not applied to make decisions. At the observed Anchor accuracy of 17.5%, the binomial SE is 2.69 pp.
- Arms ran sequentially at BelowNormal priority with 2 threads while the credit-assignment job continued. Minimum observed free RAM was 11.29 GB. Training and evaluation took 28.4 minutes across four arms; the run lasted from 4:40 PM to 5:09 PM ET.

## Anchor on seed 62014

The unchanged Anchor scored **17.50%** (35/200), with 26.04 mean output spikes. This is 44.50 pp below the previous full-budget 8-seed Anchor mean of 62.00%. The screen used 21 optimizer updates, compared with 228 at full budget.

## Results

| Arm | Accuracy | Delta accuracy (pp) | Cross-language error fraction | Cross-language errors | Output spikes | w_in mean absolute change | w_ee mean absolute change | w_in max change | w_in fraction at w_max | Silent trials |
|---|---|---|---|---|---|---|---|---|---|---|
| Anchor | 17.50% | — | 0.5455 | 90 | 26.04 | 0.1909 | 0.1843 | 0.5145 | 0.0000 | 0.50% |
| C1 | 16.50% | -1.000000 | 0.4850 | 81 | 25.79 | 0.1762 | 0.1878 | 0.5154 | 0.0000 | 0.50% |
| C2 | 17.00% | -0.500000 | 0.4880 | 81 | 23.18 | 0.1305 | 0.1246 | 0.3479 | 0.0000 | 1.50% |
| C3 | 21.00% | +3.500000 | 0.5443 | 86 | 18.08 | 0.1580 | 0.1601 | 0.5401 | 0.0000 | 2.00% |

The cross-language error fraction is the fraction of errors in which the predicted digit belongs to the other language.

## Wiring confirmed during the actual runs

| Arm | NMDA decay per ms | Mean NMDA conductance | First update max change | Readout windows | Readout params | Total stored trainable params | Largest final w_in | Time (s) |
|---|---|---|---|---|---|---|---|---|
| Anchor | 0.983471 | 0.6382 | 0.0300 | 5 | 12,820 | 21,609 | 2.2847 | 419.4 |
| C1 | 0.990050 | 1.0116 | 0.0300 | 5 | 12,820 | 21,609 | 2.2705 | 409.7 |
| C2 | 0.983471 | 0.6220 | 0.0200 | 5 | 12,820 | 21,609 | 2.1377 | 436.0 |
| C3 | 0.983471 | 0.5849 | 0.0300 | 10 | 25,620 | 34,409 | 2.1123 | 435.9 |

In every arm, all 21 synaptic updates matched the configured learning rate, and sampled NMDA updates matched the configured decay within floating-point precision. Every readout window had nonzero features and nonzero training gradients.

**C3 increases readout parameters** from 12,820 to 25,620 (+12,800), and total stored trainable parameters from 21,609 to 34,409. Any C3 improvement cannot be credited as an architecture gain.

## Predictions versus observations

| Arm | Predicted before run | Observed | Outcome |
|---|---|---|---|
| C1 | Spikes +5% to +10%, later spikes increase; accuracy +0.5 to +2 pp | Spikes -0.941041%; second-half spikes 0.005 to 0.010 per trial; accuracy -1.000000 pp | Inconclusive |
| C2 | Mean input-weight change -10% to -25%; spikes at or above Anchor; lower saturation; accuracy 0 to +2 pp | Mean input-weight change -31.633314%; spikes -10.985212%; saturation 0 in both; accuracy -0.500000 pp | Inconclusive |
| C3 | Cross-language errors down by about 1.7-5 per 200 trials; spikes within about 5%; accuracy +0.5 to +2 pp | Cross-language errors 90 to 86; spikes -30.555022%; accuracy +3.500000 pp | Inconclusive; readout-parameter increase |

## Saturation and interpretation

- **Observation:** No input weight reached w_max = 4.0 in any arm. The largest Anchor input weight was 2.2847.
- **Observation:** Almost all Anchor spikes occurred in the first 300 ms. Mean spikes per 100 ms were 12.495, 9.515, 3.850, 0.115, 0.055, 0.000, 0.005, 0.000, 0.000, 0.000.
- **Interpretation:** This short screen measured an undertrained network. Its accuracy differences and diagnostic changes cannot establish which candidates deserve a full multi-seed run.
- **Hypothesis:** Longer training is needed before the network and its input weights reach the regime targeted by these candidates.
- The test of whether saturated input weights are more class-selective was not run on these weights. The saturation hypothesis remains untested.

## Proposed replacement screen (not run)

**Evidence available:** Neither ledger entry 74 nor its benchmark JSON contains per-epoch accuracy or saturation curves; the v2 training function saved only final metrics for those runs. The available comparison is between separate runs of different lengths.

| Run | Training budget | Optimizer updates | Accuracy | Mean input-weight change | Max input-weight change |
|---|---|---|---|---|---|
| Credit smoke Anchor, seed 64000 | 40 train, 1 epoch, batch 16 | 3 | 12.50% | 0.0484 | 0.0901 |
| Current Anchor, seed 62014 | 200 train, 3 epochs, batch 32 | 21 | 17.50% | 0.1909 | 0.5145 |
| Earlier verification, seed 62001 (older default settings) | 200 train, 5 epochs, batch 25 | 40 | 28.50% | 0.3534 | 1.1411 |
| Full Anchor, 8 seeds (62001-62003, 62009-62013) | 600 train, 12 epochs, batch 32 | 228 | 62.00% (range 55.67-67.00%) | 0.9173 | 3.639-3.927 |

The only known budget that reaches about 55% is therefore the full 600-train, 12-epoch budget. One full-budget seed was already close to that level (62011, 55.67%). Exact saturation fractions were not saved for the earlier full runs; their maximum weight changes only suggest that some weights ended near 4.0. Initial input weights average 1.0 (SD 0.25), and a typical Adam step is at most about 0.03, so moving a weight from 1 to 4 would take roughly 100 updates, about 6 epochs at 600 training trials, even under uninterrupted maximum steps. This is a theoretical estimate, not an observed onset.

Use one verified fresh seed, shared by all arms (check 62015 first; 62014 is consumed). Keep batch size 32 and all Anchor settings unchanged.

1. Train the Anchor on 600 training trials for up to 12 epochs. Each epoch, record weight-change statistics and the fraction of input weights at 4.0, plus accuracy on each training batch before its update. At epochs 6, 8, 10 and 12, evaluate held-out accuracy on 200 test trials and save a checkpoint.
2. Stop the Anchor at the first checkpoint where held-out accuracy is about 55% or higher and a nonzero fraction of input weights is at the upper bound. Use that same Anchor and seed as the paired control, and train C1, C2 and C3 to the same epoch. If the Anchor has not reached this regime by epoch 12, stop and reassess before running candidates. Checkpoint selection uses the screening test subset, so any later confirmatory run should use fresh seeds.
3. Keep 600 distinct training trials rather than many repeated epochs over 200 trials, because 600 is the only training size previously shown to reach this accuracy. Reducing only the test set saves relatively little time.

| Training epochs (600 train, 200 test) | Updates | One arm, 2 threads during credit run | Anchor + 3 candidates, sequential during credit run | One arm after credit run (previous 4-thread workers) | After credit run: Anchor first, then 3 candidates in parallel |
|---|---|---|---|---|---|
| 6 | 114 | 30 min | 2.0 h | 22 min | 0.7 h |
| 8 | 152 | 40 min | 2.7 h | 28 min | 1.0 h |
| 10 | 190 | 49 min | 3.3 h | 35 min | 1.2 h |
| 12 | 228 | 58 min | 4.0 h | 42 min | 1.5 h |

Current estimates use the measured 62014 Anchor timings at 2 threads; C2 and C3 were about 4% slower than the Anchor. The four-arm columns include the Anchor's earlier checkpoint evaluations. Starting during the credit run would add CPU contention to that overnight job, even at BelowNormal priority. Running in parallel after about 6 AM ET assumes the previous setup of three 4-thread workers and enough RAM (previously about 2-3 GB per worker). Waiting until the credit run finishes is preferred. These are estimates; no replacement screen has been launched. This proposal does not add a project gate or threshold.

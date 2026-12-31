# Phase 5C.9: Temporal Representation and Readout Attribution Report

- **Baseline commit:** `814c279b55a041c65a6de7c749a7b7d7bb68c53a` (`main`, corrected AMPA normalization baseline)
- **Scope:** Analysis and attribution only. Neuron, synapse, routing, and readout mechanisms are unchanged.
- **Conditions:** All 6 corrected-baseline learned-routing conditions (`P2`, `P3`, `P3-H` x `{adex, minimal_na}`, NMDA off, canonical P2 protocol: `pair_focused`, `context_infer_temp=0.05`, 5C.3 evaluation order, `weight_fast_clip=1.0` on P2 / `0.5` on P3/P3-H).
- **Seeds:** Fresh development seeds `2871-2880` (primary, 10 seeds) and `2881-2890` (independent replication, 10 seeds). Repo-wide `git grep` verified zero prior use as seeds. Locked confirmation seeds `901-910` remain untouched.
- **Hardware / precision:** CPU `float64`, `torch.set_num_threads(1)`, deterministic.
- **Scientific boundaries:** No claims of robust retention, biological fidelity, continual learning, or general capability. The `minimal_na` AIS is a single reduced compartment; the 5C.7 `minimal_na+NMDA` configuration is a hybrid engineering configuration, not a validated human synapse. Gate thresholds are unchanged. Diagnostic linear decoders are attribution probes fitted strictly on training data (zero test leakage), not model improvements.

---

## 0. Findings under the five-level memory and information integrity framework

**Goal:** Identify whether the main limitation is signal scaling, representation change, spike coding, or the learned readout, before any intervention is designed.

**Task A after Task B:** Task A performance is recoverable after post-B decoder refitting. Condition-specific conclusions are in section 8; no single limitation applies to every condition.

Behavioral retention, preservation of internal representations, and retrieval are reported separately. Diagnostic decoders are attribution probes, not improvements to the network. Interpretations below are diagnostic and are not proof of a biological mechanism.

| Level | What 5C.9 measured | Where |
|---|---|---|
| 1. Information formation | Task B decodability at input and synapse/conductance; Task A pre-B reference | Sections 0.1, 1, 8 |
| 2. Representation maintenance | Frozen pre-B decoder versus post-B refit on identical held-out Task A examples, before and after Task B | Sections 0.3, 8 |
| 3. Connectivity maintenance | **Not measured in 5C.9** | - |
| 4. Information transmission | Nine-stage trace, dendrite to soma to AIS to spikes, and output coding capacity | Sections 0.4, 0.5, 1, 2, 4 |
| 5. Retrieval and utilization | Online versus diagnostic readout, shift probes, weight usage, and online Task A retrieval | Sections 0.2, 0.5, 3, 8 |

Comparability: within each condition and cohort, every stage uses the same held-out split (Task B test for WP1; Task A test for WP3b) and the same train-fitted decoder procedure (standardized linear ridge, lambda=1.0, with an RBF check in WP1/WP2). Decoders are fitted per seed on training trials only. Stage feature dimensionalities differ, so differences between stages are descriptive, not exact information measures. The WP1 column labelled S7 (internal key stage7_output_spike_timing) is the combined 13-dimensional count-plus-timing code; timing-only (9-dimensional) results are in WP2.

### 0.1 Information formation

| Cohort | Condition | Task B input (S1) | Task B synapse/conductance (S2) | Task A pre-B dendrite | Task A pre-B readout features | Task A pre-B online |
|---|---|---:|---:|---:|---:|---:|
| primary | P2 AdEx | 0.9925 | 0.9925 | 0.9675 [0.9436, 0.9914] | 0.9600 [0.9344, 0.9856] | 0.9575 [0.9259, 0.9891] |
| primary | P2 minimal_na | 0.9925 | 0.9900 | 0.9625 [0.9414, 0.9836] | 0.9775 [0.9545, 1.0005] | 0.9575 [0.9259, 0.9891] |
| primary | P3 AdEx | 0.9650 | 0.9900 | 0.7750 [0.6842, 0.8658] | 0.8000 [0.7128, 0.8872] | 0.5550 [0.5025, 0.6075] |
| primary | P3 minimal_na | 0.9650 | 0.9900 | 0.8775 [0.8423, 0.9127] | 0.9100 [0.8740, 0.9460] | 0.8675 [0.8221, 0.9129] |
| primary | P3-H AdEx | 0.9500 | 0.8775 | 0.6925 [0.6365, 0.7485] | 0.7275 [0.6533, 0.8017] | 0.5675 [0.4911, 0.6439] |
| primary | P3-H minimal_na | 0.9500 | 0.9000 | 0.8000 [0.7762, 0.8238] | 0.8250 [0.7773, 0.8727] | 0.7725 [0.7157, 0.8293] |
| replication | P2 AdEx | 0.9875 | 0.9850 | 0.9475 [0.9297, 0.9653] | 0.9475 [0.9133, 0.9817] | 0.9200 [0.8725, 0.9675] |
| replication | P2 minimal_na | 0.9875 | 0.9875 | 0.9525 [0.9347, 0.9703] | 0.9550 [0.9330, 0.9770] | 0.8875 [0.8460, 0.9290] |
| replication | P3 AdEx | 0.9650 | 0.9925 | 0.8600 [0.8086, 0.9114] | 0.8850 [0.8372, 0.9328] | 0.7400 [0.6689, 0.8111] |
| replication | P3 minimal_na | 0.9650 | 0.9900 | 0.8650 [0.8210, 0.9090] | 0.9375 [0.8968, 0.9782] | 0.9025 [0.8780, 0.9270] |
| replication | P3-H AdEx | 0.9750 | 0.8900 | 0.6825 [0.6211, 0.7439] | 0.7550 [0.6826, 0.8274] | 0.5750 [0.5040, 0.6460] |
| replication | P3-H minimal_na | 0.9750 | 0.9250 | 0.8075 [0.7590, 0.8560] | 0.8375 [0.7943, 0.8807] | 0.7800 [0.7310, 0.8290] |

### 0.2 Six retention fields on matched held-out Task A examples

Behavioral retention is the online Task A post-B accuracy minus online Task A pre-B accuracy (negative = loss). Frozen-decoder change and post-transfer decodability are diagnostic measurements on readout features. The readout-underuse gap is refit minus online after Task B; it is not forgetting. Values are mean [95% t interval across 10 seeds]; per-seed values are in V0_8_0_PHASE5C9_RETENTION_FIELDS_PER_SEED.json.

| Cohort | Condition | Absolute post-transfer (online) | Pre-transfer (online) | Retention change from matched baseline | Frozen-decoder change (i): frozen normalization | Frozen-decoder change (ii): live normalization | Post-transfer decodability (refit) | Online retrieval | Readout-underuse gap (separate; not forgetting) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| primary | P2 AdEx | 0.9150 [0.8790, 0.9510] | 0.9575 [0.9259, 0.9891] | -0.0425 [-0.0752, -0.0098] | -0.0300 [-0.0485, -0.0115] | -0.0675 [-0.1475, +0.0125] | 0.9525 [0.9240, 0.9810] | 0.9150 [0.8790, 0.9510] | +0.0375 [-0.0065, +0.0815] |
| primary | P2 minimal_na | 0.9325 [0.9101, 0.9549] | 0.9575 [0.9259, 0.9891] | -0.0250 [-0.0503, +0.0003] | -0.0250 [-0.0419, -0.0081] | -0.0875 [-0.1396, -0.0354] | 0.9475 [0.9202, 0.9748] | 0.9325 [0.9101, 0.9549] | +0.0150 [-0.0042, +0.0342] |
| primary | P3 AdEx | 0.6050 [0.5251, 0.6849] | 0.5550 [0.5025, 0.6075] | +0.0500 [-0.0013, +0.1013] | -0.0025 [-0.0568, +0.0518] | -0.1200 [-0.2107, -0.0293] | 0.8350 [0.7981, 0.8719] | 0.6050 [0.5251, 0.6849] | +0.2300 [+0.1528, +0.3072] |
| primary | P3 minimal_na | 0.8400 [0.7423, 0.9377] | 0.8675 [0.8221, 0.9129] | -0.0275 [-0.0988, +0.0438] | -0.0325 [-0.0810, +0.0160] | -0.1000 [-0.1856, -0.0144] | 0.9125 [0.8796, 0.9454] | 0.8400 [0.7423, 0.9377] | +0.0725 [-0.0041, +0.1491] |
| primary | P3-H AdEx | 0.6000 [0.5017, 0.6983] | 0.5675 [0.4911, 0.6439] | +0.0325 [-0.0145, +0.0795] | -0.0575 [-0.1310, +0.0160] | -0.1125 [-0.1926, -0.0324] | 0.7350 [0.6879, 0.7821] | 0.6000 [0.5017, 0.6983] | +0.1350 [+0.0430, +0.2270] |
| primary | P3-H minimal_na | 0.7750 [0.7288, 0.8212] | 0.7725 [0.7157, 0.8293] | +0.0025 [-0.0630, +0.0680] | -0.0200 [-0.0697, +0.0297] | -0.0450 [-0.1051, +0.0151] | 0.8275 [0.7752, 0.8798] | 0.7750 [0.7288, 0.8212] | +0.0525 [-0.0024, +0.1074] |
| replication | P2 AdEx | 0.8900 [0.8379, 0.9421] | 0.9200 [0.8725, 0.9675] | -0.0300 [-0.0895, +0.0295] | -0.0775 [-0.1318, -0.0232] | -0.0850 [-0.1343, -0.0357] | 0.9100 [0.8712, 0.9488] | 0.8900 [0.8379, 0.9421] | +0.0200 [-0.0553, +0.0953] |
| replication | P2 minimal_na | 0.9175 [0.8779, 0.9571] | 0.8875 [0.8460, 0.9290] | +0.0300 [-0.0120, +0.0720] | -0.0375 [-0.0754, +0.0004] | -0.0475 [-0.0977, +0.0027] | 0.9175 [0.8788, 0.9562] | 0.9175 [0.8779, 0.9571] | -0.0000 [-0.0438, +0.0438] |
| replication | P3 AdEx | 0.8100 [0.7248, 0.8952] | 0.7400 [0.6689, 0.8111] | +0.0700 [+0.0027, +0.1373] | +0.0050 [-0.0454, +0.0554] | -0.0475 [-0.1303, +0.0353] | 0.9150 [0.8762, 0.9538] | 0.8100 [0.7248, 0.8952] | +0.1050 [+0.0274, +0.1826] |
| replication | P3 minimal_na | 0.8850 [0.8350, 0.9350] | 0.9025 [0.8780, 0.9270] | -0.0175 [-0.0553, +0.0203] | -0.0275 [-0.0606, +0.0056] | -0.0750 [-0.1196, -0.0304] | 0.9200 [0.8815, 0.9585] | 0.8850 [0.8350, 0.9350] | +0.0350 [-0.0113, +0.0813] |
| replication | P3-H AdEx | 0.5775 [0.4893, 0.6657] | 0.5750 [0.5040, 0.6460] | +0.0025 [-0.0657, +0.0707] | -0.0500 [-0.0930, -0.0070] | -0.0625 [-0.1049, -0.0201] | 0.7400 [0.6669, 0.8131] | 0.5775 [0.4893, 0.6657] | +0.1625 [+0.0605, +0.2645] |
| replication | P3-H minimal_na | 0.7800 [0.7415, 0.8185] | 0.7800 [0.7310, 0.8290] | -0.0000 [-0.0590, +0.0590] | -0.0075 [-0.0641, +0.0491] | -0.0450 [-0.1184, +0.0284] | 0.8375 [0.7951, 0.8799] | 0.7800 [0.7415, 0.8185] | +0.0575 [+0.0128, +0.1022] |

The primary P3 AdEx +0.2300 difference (refit 0.8350 minus online 0.6050) is readout underuse, not forgetting. Online Task A accuracy in that condition went from 0.5550 before Task B to 0.6050 after it: initial online learning was low.

### 0.3 Representation maintenance: three-decoder interpretation

Diagnostic interpretations, not proof of a biological mechanism:

| Result | Most defensible interpretation |
|---|---|
| frozen decoder succeeds after B | the original mapping remains usable |
| frozen decoder fails, refit succeeds | information is recoverable through a changed mapping or feature scale |
| both fail at a stage while earlier stages stay decodable | information may be lost or obscured between those stages |
| diagnostic succeeds but online fails | the existing learning or retrieval pathway underuses the information |
| neither recovers at any measured stage | stronger evidence for representational degradation, subject to the tested decoders and measurements |

The running-average normalization applies only to the 24-dimensional readout features. At dendrite, soma, AIS, spike stages and raw readout features there is no separate network normalization, so frozen variants (i) and (ii) are identical by construction; both use the decoder scaler fitted before Task B.

| Cohort | Condition | Capture matches WP1 exactly | Held-out Task A inputs identical before/after B | Training Task A inputs identical |
|---|---|---|---|---|
| primary | P2 AdEx | True | True | True |
| primary | P2 minimal_na | True | True | True |
| primary | P3 AdEx | True | True | True |
| primary | P3 minimal_na | True | True | True |
| primary | P3-H AdEx | True | True | True |
| primary | P3-H minimal_na | True | True | True |
| replication | P2 AdEx | True | True | True |
| replication | P2 minimal_na | True | True | True |
| replication | P3 AdEx | True | True | True |
| replication | P3 minimal_na | True | True | True |
| replication | P3-H AdEx | True | True | True |
| replication | P3-H minimal_na | True | True | True |

### 0.4 Connectivity maintenance and information transmission

**Connectivity maintenance: not measured in 5C.9.** No conclusion about preservation of synapses or routing weights is drawn from representation or behavioral measurements.

Information transmission is reported in sections 1, 2 and 4 and in the condition profiles below. The dendrite-to-soma-to-AIS loss remains a separate, unresolved measurement; recovering Task A performance by decoder refitting does not resolve it.

### 0.5 Retrieval and utilization and condition-specific information-flow profiles

Each profile is specific to its condition. The largest adjacent drop is the largest decrease in linear decodability along S1 input, S2 synapse/conductance, S3 dendrite, S4 soma, S5 AIS, S7 count+timing on Task B. Readout features branch from this sequence because they also include pre-AIS dendritic voltages.

#### P2 AdEx

- **Primary.** Task B: input 0.9925, dendrite 0.9525, soma 0.9200, AIS 0.8900, spike count 0.9175, count+timing 0.9550, readout features 0.9475, online 0.9550. Largest adjacent drop: S2 synapse/conductance to S3 dendrite (0.0400); dendrite to AIS +0.0625. Task B readout-underuse gap -0.0075. Task A readout features: pre-B 0.9600 [0.9344, 0.9856], post-B frozen (i) 0.9300 [0.9023, 0.9577], frozen (ii) 0.8925 [0.8103, 0.9747], refit 0.9525 [0.9240, 0.9810]. Online Task A 0.9575 before and 0.9150 after Task B (-0.0425).
- **Replication.** Task B: input 0.9875, dendrite 0.9500, soma 0.9300, AIS 0.8875, spike count 0.9200, count+timing 0.9425, readout features 0.9450, online 0.9250. Largest adjacent drop: S4 soma to S5 AIS (0.0425); dendrite to AIS +0.0625. Task B readout-underuse gap +0.0200. Task A readout features: pre-B 0.9475 [0.9133, 0.9817], post-B frozen (i) 0.8700 [0.8240, 0.9160], frozen (ii) 0.8625 [0.8132, 0.9118], refit 0.9100 [0.8712, 0.9488]. Online Task A 0.9200 before and 0.8900 after Task B (-0.0300).

#### P2 minimal_na

- **Primary.** Task B: input 0.9925, dendrite 0.9500, soma 0.9275, AIS 0.9200, spike count 0.8450, count+timing 0.9225, readout features 0.9375, online 0.9375. Largest adjacent drop: S2 synapse/conductance to S3 dendrite (0.0400); dendrite to AIS +0.0300. Task B readout-underuse gap -0.0000. Task A readout features: pre-B 0.9775 [0.9545, 1.0005], post-B frozen (i) 0.9525 [0.9205, 0.9845], frozen (ii) 0.8900 [0.8485, 0.9315], refit 0.9475 [0.9202, 0.9748]. Online Task A 0.9575 before and 0.9325 after Task B (-0.0250).
- **Replication.** Task B: input 0.9875, dendrite 0.9425, soma 0.9275, AIS 0.9125, spike count 0.8250, count+timing 0.9050, readout features 0.9300, online 0.9025. Largest adjacent drop: S2 synapse/conductance to S3 dendrite (0.0450); dendrite to AIS +0.0300. Task B readout-underuse gap +0.0275. Task A readout features: pre-B 0.9550 [0.9330, 0.9770], post-B frozen (i) 0.9175 [0.8921, 0.9429], frozen (ii) 0.9075 [0.8628, 0.9522], refit 0.9175 [0.8788, 0.9562]. Online Task A 0.8875 before and 0.9175 after Task B (+0.0300).

#### P3 AdEx

- **Primary.** Task B: input 0.9650, dendrite 0.9400, soma 0.9000, AIS 0.8750, spike count 0.5700, count+timing 0.6500, readout features 0.9600, online 0.8800. Largest adjacent drop: S5 AIS to S7 count+timing (0.2250); dendrite to AIS +0.0650. Task B readout-underuse gap +0.0800. Task A readout features: pre-B 0.8000 [0.7128, 0.8872], post-B frozen (i) 0.7975 [0.7130, 0.8820], frozen (ii) 0.6800 [0.6033, 0.7567], refit 0.8350 [0.7981, 0.8719]. Online Task A 0.5550 before and 0.6050 after Task B (+0.0500).
- **Replication.** Task B: input 0.9650, dendrite 0.9550, soma 0.9100, AIS 0.9050, spike count 0.5875, count+timing 0.6100, readout features 0.9425, online 0.8350. Largest adjacent drop: S5 AIS to S7 count+timing (0.2950); dendrite to AIS +0.0500. Task B readout-underuse gap +0.1075. Task A readout features: pre-B 0.8850 [0.8372, 0.9328], post-B frozen (i) 0.8900 [0.8414, 0.9386], frozen (ii) 0.8375 [0.7391, 0.9359], refit 0.9150 [0.8762, 0.9538]. Online Task A 0.7400 before and 0.8100 after Task B (+0.0700).

#### P3 minimal_na

- **Primary.** Task B: input 0.9650, dendrite 0.9475, soma 0.9250, AIS 0.9300, spike count 0.5475, count+timing 0.7900, readout features 0.9725, online 0.9375. Largest adjacent drop: S5 AIS to S7 count+timing (0.1400); dendrite to AIS +0.0175. Task B readout-underuse gap +0.0350. Task A readout features: pre-B 0.9100 [0.8740, 0.9460], post-B frozen (i) 0.8775 [0.8136, 0.9414], frozen (ii) 0.8100 [0.7112, 0.9088], refit 0.9125 [0.8796, 0.9454]. Online Task A 0.8675 before and 0.8400 after Task B (-0.0275).
- **Replication.** Task B: input 0.9650, dendrite 0.9275, soma 0.9225, AIS 0.9250, spike count 0.5700, count+timing 0.8450, readout features 0.9725, online 0.8975. Largest adjacent drop: S5 AIS to S7 count+timing (0.0800); dendrite to AIS +0.0025. Task B readout-underuse gap +0.0750. Task A readout features: pre-B 0.9375 [0.8968, 0.9782], post-B frozen (i) 0.9100 [0.8818, 0.9382], frozen (ii) 0.8625 [0.8210, 0.9040], refit 0.9200 [0.8815, 0.9585]. Online Task A 0.9025 before and 0.8850 after Task B (-0.0175).

#### P3-H AdEx

- **Primary.** Task B: input 0.9500, dendrite 0.7950, soma 0.7650, AIS 0.6950, spike count 0.5725, count+timing 0.6175, readout features 0.8025, online 0.6225. Largest adjacent drop: S2 synapse/conductance to S3 dendrite (0.0825); dendrite to AIS +0.1000. Task B readout-underuse gap +0.1800. Task A readout features: pre-B 0.7275 [0.6533, 0.8017], post-B frozen (i) 0.6700 [0.5866, 0.7534], frozen (ii) 0.6150 [0.5306, 0.6994], refit 0.7350 [0.6879, 0.7821]. Online Task A 0.5675 before and 0.6000 after Task B (+0.0325).
- **Replication.** Task B: input 0.9750, dendrite 0.8125, soma 0.7750, AIS 0.7525, spike count 0.5975, count+timing 0.6200, readout features 0.8650, online 0.7350. Largest adjacent drop: S5 AIS to S7 count+timing (0.1325); dendrite to AIS +0.0600. Task B readout-underuse gap +0.1300. Task A readout features: pre-B 0.7550 [0.6826, 0.8274], post-B frozen (i) 0.7050 [0.6292, 0.7808], frozen (ii) 0.6925 [0.6323, 0.7527], refit 0.7400 [0.6669, 0.8131]. Online Task A 0.5750 before and 0.5775 after Task B (+0.0025).

#### P3-H minimal_na

- **Primary.** Task B: input 0.9500, dendrite 0.8400, soma 0.7950, AIS 0.7625, spike count 0.5100, count+timing 0.7475, readout features 0.8150, online 0.7400. Largest adjacent drop: S2 synapse/conductance to S3 dendrite (0.0600); dendrite to AIS +0.0775. Task B readout-underuse gap +0.0750. Task A readout features: pre-B 0.8250 [0.7773, 0.8727], post-B frozen (i) 0.8050 [0.7467, 0.8633], frozen (ii) 0.7800 [0.7148, 0.8452], refit 0.8275 [0.7752, 0.8798]. Online Task A 0.7725 before and 0.7750 after Task B (+0.0025).
- **Replication.** Task B: input 0.9750, dendrite 0.8700, soma 0.7575, AIS 0.7275, spike count 0.5500, count+timing 0.7175, readout features 0.8150, online 0.7675. Largest adjacent drop: S3 dendrite to S4 soma (0.1125); dendrite to AIS +0.1425. Task B readout-underuse gap +0.0475. Task A readout features: pre-B 0.8375 [0.7943, 0.8807], post-B frozen (i) 0.8300 [0.7825, 0.8775], frozen (ii) 0.7925 [0.7426, 0.8424], refit 0.8375 [0.7951, 0.8799]. Online Task A 0.7800 before and 0.7800 after Task B (-0.0000).

---

## 1. WP1: 9-Stage Temporal Information Trace (Observations)

Each internal stage (S1-S8b) is decoded with a standardized L2-regularized linear Ridge classifier (`lam=1.0`) fitted strictly on Task B training trials (60 trials) and evaluated on identical held-out Task B test trials (40 trials). S9 is the actual online network prediction accuracy on those same 40 test trials.

### 1.1 Primary Cohort (Seeds 2871-2880, n=10)

| Condition | S1 Input | S2 Syn/Cond | S3 Dend | S4 Soma | S5 AIS | S6 SpkCnt | S7 Cnt+Tim | S8a ROFeat | S8b ROLogit | S9 Online |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9925 | 0.9925 | 0.9525 | 0.9200 | 0.8900 | 0.9175 | 0.9550 | 0.9475 | 0.9475 | 0.9550 |
| `P2_minimal_na_nmdaOff_learned` | 0.9925 | 0.9900 | 0.9500 | 0.9275 | 0.9200 | 0.8450 | 0.9225 | 0.9375 | 0.9425 | 0.9375 |
| `P3_adex_nmdaOff_learned` | 0.9650 | 0.9900 | 0.9400 | 0.9000 | 0.8750 | 0.5700 | 0.6500 | 0.9600 | 0.8800 | 0.8800 |
| `P3_minimal_na_nmdaOff_learned` | 0.9650 | 0.9900 | 0.9475 | 0.9250 | 0.9300 | 0.5475 | 0.7900 | 0.9725 | 0.9450 | 0.9375 |
| `P3H_adex_nmdaOff_learned` | 0.9500 | 0.8775 | 0.7950 | 0.7650 | 0.6950 | 0.5725 | 0.6175 | 0.8025 | 0.6750 | 0.6225 |
| `P3H_minimal_na_nmdaOff_learned` | 0.9500 | 0.9000 | 0.8400 | 0.7950 | 0.7625 | 0.5100 | 0.7475 | 0.8150 | 0.7325 | 0.7400 |

### 1.2 Replication Cohort (Seeds 2881-2890, n=10)

| Condition | S1 Input | S2 Syn/Cond | S3 Dend | S4 Soma | S5 AIS | S6 SpkCnt | S7 Cnt+Tim | S8a ROFeat | S8b ROLogit | S9 Online |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9875 | 0.9850 | 0.9500 | 0.9300 | 0.8875 | 0.9200 | 0.9425 | 0.9450 | 0.9575 | 0.9250 |
| `P2_minimal_na_nmdaOff_learned` | 0.9875 | 0.9875 | 0.9425 | 0.9275 | 0.9125 | 0.8250 | 0.9050 | 0.9300 | 0.9300 | 0.9025 |
| `P3_adex_nmdaOff_learned` | 0.9650 | 0.9925 | 0.9550 | 0.9100 | 0.9050 | 0.5875 | 0.6100 | 0.9425 | 0.8500 | 0.8350 |
| `P3_minimal_na_nmdaOff_learned` | 0.9650 | 0.9900 | 0.9275 | 0.9225 | 0.9250 | 0.5700 | 0.8450 | 0.9725 | 0.9000 | 0.8975 |
| `P3H_adex_nmdaOff_learned` | 0.9750 | 0.8900 | 0.8125 | 0.7750 | 0.7525 | 0.5975 | 0.6200 | 0.8650 | 0.7400 | 0.7350 |
| `P3H_minimal_na_nmdaOff_learned` | 0.9750 | 0.9250 | 0.8700 | 0.7575 | 0.7275 | 0.5500 | 0.7175 | 0.8150 | 0.7625 | 0.7675 |

---

## 2. WP2: Output Coding Capacity (Observations)

Decodability across four output coding families (plus sub-feature ablations of the existing 24-D `readout_feat`), with zero new coding mechanisms added:

### 2.1 Primary Cohort (Seeds 2871-2880)

| Condition | Count-Only (2D) | Timing-Only (9D) | Count+Timing (13D) | Pop/RO-Feat (24D) | RO Spikes (6D) | RO Subthresh (18D) | Timing Gain (C+T - C) | Pop - (C+T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9175 | 0.9350 | 0.9550 | 0.9475 | 0.9400 | 0.9350 | +0.0375 (7/10) | -0.0075 (1/10) |
| `P2_minimal_na_nmdaOff_learned` | 0.8450 | 0.9150 | 0.9225 | 0.9375 | 0.9150 | 0.9375 | +0.0775 (8/10) | +0.0150 (4/10) |
| `P3_adex_nmdaOff_learned` | 0.5700 | 0.6450 | 0.6500 | 0.9600 | 0.6050 | 0.9725 | +0.0800 (8/10) | +0.3100 (10/10) |
| `P3_minimal_na_nmdaOff_learned` | 0.5475 | 0.7875 | 0.7900 | 0.9725 | 0.7650 | 0.9725 | +0.2425 (9/10) | +0.1825 (10/10) |
| `P3H_adex_nmdaOff_learned` | 0.5725 | 0.6325 | 0.6175 | 0.8025 | 0.5725 | 0.7725 | +0.0450 (6/10) | +0.1850 (10/10) |
| `P3H_minimal_na_nmdaOff_learned` | 0.5100 | 0.7400 | 0.7475 | 0.8150 | 0.7150 | 0.8375 | +0.2375 (10/10) | +0.0675 (8/10) |

### 2.2 Replication Cohort (Seeds 2881-2890)

| Condition | Count-Only (2D) | Timing-Only (9D) | Count+Timing (13D) | Pop/RO-Feat (24D) | RO Spikes (6D) | RO Subthresh (18D) | Timing Gain (C+T - C) | Pop - (C+T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9200 | 0.9250 | 0.9425 | 0.9450 | 0.9375 | 0.9325 | +0.0225 (4/10) | +0.0025 (4/10) |
| `P2_minimal_na_nmdaOff_learned` | 0.8250 | 0.8925 | 0.9050 | 0.9300 | 0.8925 | 0.9275 | +0.0800 (9/10) | +0.0250 (6/10) |
| `P3_adex_nmdaOff_learned` | 0.5875 | 0.6250 | 0.6100 | 0.9425 | 0.5950 | 0.9575 | +0.0225 (3/10) | +0.3325 (10/10) |
| `P3_minimal_na_nmdaOff_learned` | 0.5700 | 0.8450 | 0.8450 | 0.9725 | 0.8125 | 0.9775 | +0.2750 (10/10) | +0.1275 (8/10) |
| `P3H_adex_nmdaOff_learned` | 0.5975 | 0.6350 | 0.6200 | 0.8650 | 0.6100 | 0.8500 | +0.0225 (7/10) | +0.2450 (10/10) |
| `P3H_minimal_na_nmdaOff_learned` | 0.5500 | 0.7175 | 0.7175 | 0.8150 | 0.6875 | 0.8350 | +0.1675 (10/10) | +0.0975 (9/10) |

---

## 3. WP3: Readout Attribution — Why Online Learning Underuses Available Information

### 3.1 Online Readout vs Train-Fitted Diagnostic Linear Probe (Fixed 24-D Features)

#### Primary Cohort (Seeds 2871-2880)

| Condition | Online Tr | Online Te | Diag Tr | Diag CV5 | Diag Te (lam=1) | Underuse Gap (Diag-Onl) | 95% CI | Pos Seeds | Onl Gen Gap | Diag Gen Gap | Oracle-Inf |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9667 | 0.9550 | 0.9767 | 0.9417 | 0.9475 | -0.0075 | [-0.0391, +0.0241] | 3/10 | +0.0117 | +0.0292 | -0.0025 |
| `P2_minimal_na_nmdaOff_learned` | 0.9400 | 0.9375 | 0.9750 | 0.9433 | 0.9375 | -0.0000 | [-0.0267, +0.0267] | 3/10 | +0.0025 | +0.0375 | +0.0000 |
| `P3_adex_nmdaOff_learned` | 0.8817 | 0.8800 | 0.9900 | 0.9567 | 0.9600 | +0.0800 | [+0.0091, +0.1509] | 6/10 | +0.0017 | +0.0300 | -0.0100 |
| `P3_minimal_na_nmdaOff_learned` | 0.9283 | 0.9375 | 0.9933 | 0.9650 | 0.9725 | +0.0350 | [-0.0073, +0.0773] | 6/10 | -0.0092 | +0.0208 | -0.0275 |
| `P3H_adex_nmdaOff_learned` | 0.6767 | 0.6225 | 0.9033 | 0.7750 | 0.8025 | +0.1800 | [+0.1076, +0.2524] | 9/10 | +0.0542 | +0.1008 | +0.0050 |
| `P3H_minimal_na_nmdaOff_learned` | 0.7933 | 0.7400 | 0.9017 | 0.8100 | 0.8150 | +0.0750 | [+0.0320, +0.1180] | 9/10 | +0.0533 | +0.0867 | +0.0050 |

#### Replication Cohort (Seeds 2881-2890)

| Condition | Online Tr | Online Te | Diag Tr | Diag CV5 | Diag Te (lam=1) | Underuse Gap (Diag-Onl) | 95% CI | Pos Seeds | Onl Gen Gap | Diag Gen Gap | Oracle-Inf |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9483 | 0.9250 | 0.9733 | 0.9400 | 0.9450 | +0.0200 | [-0.0102, +0.0502] | 5/10 | +0.0233 | +0.0283 | -0.0075 |
| `P2_minimal_na_nmdaOff_learned` | 0.9300 | 0.9025 | 0.9717 | 0.9350 | 0.9300 | +0.0275 | [+0.0002, +0.0548] | 7/10 | +0.0275 | +0.0417 | -0.0025 |
| `P3_adex_nmdaOff_learned` | 0.8633 | 0.8350 | 0.9950 | 0.9633 | 0.9425 | +0.1075 | [+0.0335, +0.1815] | 9/10 | +0.0283 | +0.0525 | +0.0225 |
| `P3_minimal_na_nmdaOff_learned` | 0.9233 | 0.8975 | 0.9967 | 0.9600 | 0.9725 | +0.0750 | [-0.0009, +0.1509] | 8/10 | +0.0258 | +0.0242 | -0.0225 |
| `P3H_adex_nmdaOff_learned` | 0.7633 | 0.7350 | 0.9233 | 0.8100 | 0.8650 | +0.1300 | [+0.0782, +0.1818] | 10/10 | +0.0283 | +0.0583 | -0.0075 |
| `P3H_minimal_na_nmdaOff_learned` | 0.8317 | 0.7675 | 0.9433 | 0.8433 | 0.8150 | +0.0475 | [-0.0124, +0.1074] | 5/10 | +0.0642 | +0.1283 | -0.0125 |

### 3.2 Timing vs Count Weight Usage & Causal Group Ablations

Comparing the frozen online Task-B context head effective decision vector (`w_onl = ro_W[ctx=1, class=1] - ro_W[ctx=1, class=0]`) against the train-fitted diagnostic linear probe (`w_diag_raw = w_lin / sd`) in the exact same 24-D `readout_feat` coordinate space.

#### Primary Cohort (Seeds 2871-2880)

| Condition | Cos(Onl,Diag) | Norm Ratio | Count L2 (O/D) | DendTemp L2 (O/D) | SpkTim L2 (O/D) | Count Contrib (O/D) | DendEarly+Late Contrib (O/D) | Ablation Drop: Cnt / DendT / SpkT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.3292 | 0.839 | 0.10/0.05 | 0.66/0.55 | 0.20/0.22 | 0.10/0.09 | 0.67/0.53 | +0.000 / +0.025 / +0.005 |
| `P2_minimal_na_nmdaOff_learned` | 0.4042 | 0.877 | 0.04/0.05 | 0.77/0.78 | 0.11/0.08 | 0.06/0.08 | 0.75/0.72 | +0.000 / +0.013 / +0.000 |
| `P3_adex_nmdaOff_learned` | 0.4187 | 0.449 | 0.02/0.05 | 0.88/0.81 | 0.08/0.09 | 0.05/0.07 | 0.81/0.72 | +0.005 / +0.292 / -0.003 |
| `P3_minimal_na_nmdaOff_learned` | 0.4597 | 0.723 | 0.01/0.03 | 0.76/0.87 | 0.22/0.06 | 0.04/0.06 | 0.75/0.74 | -0.005 / +0.220 / +0.013 |
| `P3H_adex_nmdaOff_learned` | 0.3250 | 0.240 | 0.05/0.01 | 0.82/0.89 | 0.09/0.05 | 0.08/0.09 | 0.72/0.57 | +0.003 / +0.107 / -0.005 |
| `P3H_minimal_na_nmdaOff_learned` | 0.3494 | 0.356 | 0.02/0.01 | 0.71/0.74 | 0.18/0.09 | 0.03/0.05 | 0.69/0.58 | -0.003 / +0.050 / -0.015 |

#### Replication Cohort (Seeds 2881-2890)

| Condition | Cos(Onl,Diag) | Norm Ratio | Count L2 (O/D) | DendTemp L2 (O/D) | SpkTim L2 (O/D) | Count Contrib (O/D) | DendEarly+Late Contrib (O/D) | Ablation Drop: Cnt / DendT / SpkT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.3786 | 0.823 | 0.11/0.03 | 0.67/0.60 | 0.18/0.18 | 0.10/0.06 | 0.69/0.62 | +0.005 / -0.005 / -0.005 |
| `P2_minimal_na_nmdaOff_learned` | 0.4012 | 0.926 | 0.05/0.06 | 0.76/0.73 | 0.12/0.10 | 0.07/0.09 | 0.74/0.68 | +0.000 / +0.020 / +0.007 |
| `P3_adex_nmdaOff_learned` | 0.4830 | 0.410 | 0.02/0.04 | 0.90/0.85 | 0.06/0.04 | 0.04/0.07 | 0.82/0.72 | -0.005 / +0.302 / -0.018 |
| `P3_minimal_na_nmdaOff_learned` | 0.5189 | 0.877 | 0.02/0.02 | 0.75/0.87 | 0.21/0.04 | 0.04/0.06 | 0.76/0.74 | +0.003 / +0.100 / -0.013 |
| `P3H_adex_nmdaOff_learned` | 0.3266 | 0.267 | 0.03/0.03 | 0.87/0.84 | 0.08/0.04 | 0.07/0.08 | 0.75/0.59 | -0.007 / +0.150 / -0.007 |
| `P3H_minimal_na_nmdaOff_learned` | 0.3575 | 0.380 | 0.03/0.02 | 0.72/0.77 | 0.20/0.04 | 0.05/0.07 | 0.67/0.53 | +0.003 / +0.033 / +0.003 |

### 3.3 Retention & Forgetting Attribution (Task A Pre-B vs Post-B)

Separates upstream representation drift (`Diag A Pre - Diag A Post`) from readout underuse (refit diagnostic minus online, same post-B Task A test examples; not forgetting) (`Diag A Post - Online A Post`).

#### Primary Cohort (Seeds 2871-2880)

| Condition | Online A Pre | Online A Post | Online Forgetting | Diag A Pre | Diag A Post | Upstream Rep Drift | Post-B Task A RO Underuse Gap (refit - online) | Post-B Ctx0 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9575 | 0.9150 | +0.0425 | 0.9600 | 0.9525 | +0.0075 | +0.0375 | 1.0000 |
| `P2_minimal_na_nmdaOff_learned` | 0.9575 | 0.9325 | +0.0250 | 0.9775 | 0.9475 | +0.0300 | +0.0150 | 1.0000 |
| `P3_adex_nmdaOff_learned` | 0.5550 | 0.6050 | -0.0500 | 0.8000 | 0.8350 | -0.0350 | +0.2300 | 1.0000 |
| `P3_minimal_na_nmdaOff_learned` | 0.8675 | 0.8400 | +0.0275 | 0.9100 | 0.9125 | -0.0025 | +0.0725 | 1.0000 |
| `P3H_adex_nmdaOff_learned` | 0.5675 | 0.6000 | -0.0325 | 0.7275 | 0.7350 | -0.0075 | +0.1350 | 0.9200 |
| `P3H_minimal_na_nmdaOff_learned` | 0.7725 | 0.7750 | -0.0025 | 0.8250 | 0.8275 | -0.0025 | +0.0525 | 0.9200 |

#### Replication Cohort (Seeds 2881-2890)

| Condition | Online A Pre | Online A Post | Online Forgetting | Diag A Pre | Diag A Post | Upstream Rep Drift | Post-B Task A RO Underuse Gap (refit - online) | Post-B Ctx0 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | 0.9200 | 0.8900 | +0.0300 | 0.9475 | 0.9100 | +0.0375 | +0.0200 | 1.0000 |
| `P2_minimal_na_nmdaOff_learned` | 0.8875 | 0.9175 | -0.0300 | 0.9550 | 0.9175 | +0.0375 | -0.0000 | 1.0000 |
| `P3_adex_nmdaOff_learned` | 0.7400 | 0.8100 | -0.0700 | 0.8850 | 0.9150 | -0.0300 | +0.1050 | 1.0000 |
| `P3_minimal_na_nmdaOff_learned` | 0.9025 | 0.8850 | +0.0175 | 0.9375 | 0.9200 | +0.0175 | +0.0350 | 1.0000 |
| `P3H_adex_nmdaOff_learned` | 0.5750 | 0.5775 | -0.0025 | 0.7550 | 0.7400 | +0.0150 | +0.1625 | 0.8025 |
| `P3H_minimal_na_nmdaOff_learned` | 0.7800 | 0.7800 | -0.0000 | 0.8375 | 0.8375 | +0.0000 | +0.0575 | 0.8025 |

### 3.4 Unseen Combinations & Context-Shift Probes

Evaluated strictly on frozen online networks and Task-B-train-fitted diagnostic probes (zero shift leakage).

#### Primary Cohort (Seeds 2871-2880)

| Condition | Probe | Online Acc | Diag Acc | Diag - Online (95% CI) | Inferred Ctx1 Rate |
|---|---|---:|---:|---|---:|
| `P2_adex_nmdaOff_learned` | `shift_timing_noise_b` | 0.7300 | 0.6800 | -0.0500 [-0.1059, +0.0059] | 0.695 |
| `P2_adex_nmdaOff_learned` | `unseen_combo_03_12` | 0.5450 | 0.4500 | -0.0950 [-0.2443, +0.0543] | 0.460 |
| `P2_adex_nmdaOff_learned` | `unseen_consistent_single` | 0.9350 | 0.9250 | -0.0100 [-0.0600, +0.0400] | 0.630 |
| `P2_adex_nmdaOff_learned` | `unknown_context_trials` | 0.7350 | 0.7750 | +0.0400 [-0.0331, +0.1131] | 0.950 |
| `P2_minimal_na_nmdaOff_learned` | `shift_timing_noise_b` | 0.6700 | 0.6750 | +0.0050 [-0.0654, +0.0754] | 0.695 |
| `P2_minimal_na_nmdaOff_learned` | `unseen_combo_03_12` | 0.5300 | 0.4800 | -0.0500 [-0.2082, +0.1082] | 0.460 |
| `P2_minimal_na_nmdaOff_learned` | `unseen_consistent_single` | 0.9350 | 0.9200 | -0.0150 [-0.0489, +0.0189] | 0.630 |
| `P2_minimal_na_nmdaOff_learned` | `unknown_context_trials` | 0.7500 | 0.7950 | +0.0450 [-0.0661, +0.1561] | 0.950 |
| `P3_adex_nmdaOff_learned` | `shift_compressed_gap` | 0.7350 | 0.8700 | +0.1350 [+0.0473, +0.2227] | 1.000 |
| `P3_adex_nmdaOff_learned` | `shift_timing_noise_b` | 0.6700 | 0.6600 | -0.0100 [-0.0850, +0.0650] | 0.850 |
| `P3_adex_nmdaOff_learned` | `unseen_aux_swap_order` | 0.2850 | 0.3200 | +0.0350 [-0.0878, +0.1578] | 1.000 |
| `P3_adex_nmdaOff_learned` | `unknown_context_trials` | 0.7100 | 0.8600 | +0.1500 [+0.0344, +0.2656] | 1.000 |
| `P3_minimal_na_nmdaOff_learned` | `shift_compressed_gap` | 0.7450 | 0.8450 | +0.1000 [+0.0076, +0.1924] | 1.000 |
| `P3_minimal_na_nmdaOff_learned` | `shift_timing_noise_b` | 0.6150 | 0.6850 | +0.0700 [-0.0342, +0.1742] | 0.850 |
| `P3_minimal_na_nmdaOff_learned` | `unseen_aux_swap_order` | 0.4850 | 0.5050 | +0.0200 [-0.1130, +0.1530] | 1.000 |
| `P3_minimal_na_nmdaOff_learned` | `unknown_context_trials` | 0.8100 | 0.8800 | +0.0700 [-0.0446, +0.1846] | 1.000 |
| `P3H_adex_nmdaOff_learned` | `shift_compressed_gap` | 0.6700 | 0.7900 | +0.1200 [+0.0243, +0.2157] | 0.900 |
| `P3H_adex_nmdaOff_learned` | `shift_timing_noise_b` | 0.6200 | 0.7650 | +0.1450 [+0.0107, +0.2793] | 0.805 |
| `P3H_adex_nmdaOff_learned` | `unseen_aux_swap_order` | 0.4450 | 0.3550 | -0.0900 [-0.2730, +0.0930] | 0.965 |
| `P3H_adex_nmdaOff_learned` | `unknown_context_trials` | 0.5800 | 0.6600 | +0.0800 [+0.0024, +0.1576] | 1.000 |
| `P3H_minimal_na_nmdaOff_learned` | `shift_compressed_gap` | 0.8100 | 0.8250 | +0.0150 [-0.0459, +0.0759] | 0.900 |
| `P3H_minimal_na_nmdaOff_learned` | `shift_timing_noise_b` | 0.6250 | 0.7050 | +0.0800 [+0.0187, +0.1413] | 0.805 |
| `P3H_minimal_na_nmdaOff_learned` | `unseen_aux_swap_order` | 0.6850 | 0.6900 | +0.0050 [-0.0849, +0.0949] | 0.965 |
| `P3H_minimal_na_nmdaOff_learned` | `unknown_context_trials` | 0.6250 | 0.7100 | +0.0850 [-0.0011, +0.1711] | 1.000 |

#### Replication Cohort (Seeds 2881-2890)

| Condition | Probe | Online Acc | Diag Acc | Diag - Online (95% CI) | Inferred Ctx1 Rate |
|---|---|---:|---:|---|---:|
| `P2_adex_nmdaOff_learned` | `shift_timing_noise_b` | 0.7250 | 0.6700 | -0.0550 [-0.1213, +0.0113] | 0.650 |
| `P2_adex_nmdaOff_learned` | `unseen_combo_03_12` | 0.5650 | 0.5450 | -0.0200 [-0.1295, +0.0895] | 0.570 |
| `P2_adex_nmdaOff_learned` | `unseen_consistent_single` | 0.9450 | 0.9300 | -0.0150 [-0.0444, +0.0144] | 0.740 |
| `P2_adex_nmdaOff_learned` | `unknown_context_trials` | 0.7300 | 0.7800 | +0.0500 [-0.0033, +0.1033] | 1.000 |
| `P2_minimal_na_nmdaOff_learned` | `shift_timing_noise_b` | 0.6950 | 0.6600 | -0.0350 [-0.0982, +0.0282] | 0.650 |
| `P2_minimal_na_nmdaOff_learned` | `unseen_combo_03_12` | 0.4900 | 0.4500 | -0.0400 [-0.1490, +0.0690] | 0.570 |
| `P2_minimal_na_nmdaOff_learned` | `unseen_consistent_single` | 0.9300 | 0.9350 | +0.0050 [-0.0263, +0.0363] | 0.740 |
| `P2_minimal_na_nmdaOff_learned` | `unknown_context_trials` | 0.6750 | 0.7250 | +0.0500 [-0.0195, +0.1195] | 1.000 |
| `P3_adex_nmdaOff_learned` | `shift_compressed_gap` | 0.7400 | 0.8750 | +0.1350 [+0.0523, +0.2177] | 1.000 |
| `P3_adex_nmdaOff_learned` | `shift_timing_noise_b` | 0.5900 | 0.7350 | +0.1450 [+0.0633, +0.2267] | 0.830 |
| `P3_adex_nmdaOff_learned` | `unseen_aux_swap_order` | 0.4250 | 0.3700 | -0.0550 [-0.1496, +0.0396] | 1.000 |
| `P3_adex_nmdaOff_learned` | `unknown_context_trials` | 0.7050 | 0.8200 | +0.1150 [+0.0257, +0.2043] | 1.000 |
| `P3_minimal_na_nmdaOff_learned` | `shift_compressed_gap` | 0.8250 | 0.8950 | +0.0700 [-0.0257, +0.1657] | 1.000 |
| `P3_minimal_na_nmdaOff_learned` | `shift_timing_noise_b` | 0.5850 | 0.6200 | +0.0350 [-0.0405, +0.1105] | 0.830 |
| `P3_minimal_na_nmdaOff_learned` | `unseen_aux_swap_order` | 0.5500 | 0.6250 | +0.0750 [-0.0673, +0.2173] | 1.000 |
| `P3_minimal_na_nmdaOff_learned` | `unknown_context_trials` | 0.8250 | 0.8900 | +0.0650 [-0.0376, +0.1676] | 1.000 |
| `P3H_adex_nmdaOff_learned` | `shift_compressed_gap` | 0.7100 | 0.8300 | +0.1200 [+0.0337, +0.2063] | 0.995 |
| `P3H_adex_nmdaOff_learned` | `shift_timing_noise_b` | 0.6050 | 0.7200 | +0.1150 [-0.0112, +0.2412] | 0.770 |
| `P3H_adex_nmdaOff_learned` | `unseen_aux_swap_order` | 0.4450 | 0.3150 | -0.1300 [-0.2530, -0.0070] | 0.990 |
| `P3H_adex_nmdaOff_learned` | `unknown_context_trials` | 0.6350 | 0.7150 | +0.0800 [-0.0063, +0.1663] | 1.000 |
| `P3H_minimal_na_nmdaOff_learned` | `shift_compressed_gap` | 0.8300 | 0.8550 | +0.0250 [-0.0263, +0.0763] | 0.995 |
| `P3H_minimal_na_nmdaOff_learned` | `shift_timing_noise_b` | 0.6300 | 0.7000 | +0.0700 [-0.0094, +0.1494] | 0.770 |
| `P3H_minimal_na_nmdaOff_learned` | `unseen_aux_swap_order` | 0.6700 | 0.6800 | +0.0100 [-0.0805, +0.1005] | 0.990 |
| `P3H_minimal_na_nmdaOff_learned` | `unknown_context_trials` | 0.6100 | 0.6850 | +0.0750 [-0.0293, +0.1793] | 1.000 |

---

## 4. WP4: Dendrite -> Soma -> AIS Bottleneck Tracking

The readout gap does not resolve the upstream dendrite->soma->AIS information loss. Both bottlenecks are tracked independently below.

### 4.1 Primary Cohort (Seeds 2871-2880)

| Condition | AIS Mode | Dend->Soma | Soma->AIS | Dend->AIS (95% CI) | AIS->SpkCnt | AIS->SpkTim | Dend->SpkTim | ROFeat->Online | Silent Rate | Nonzero Tie Rate |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | adex | +0.0325 | +0.0300 | +0.0625 [+0.0355, +0.0895] | -0.0275 | -0.0650 | -0.0025 | -0.0075 | 0.005 | 0.055 |
| `P2_minimal_na_nmdaOff_learned` | minimal_na | +0.0225 | +0.0075 | +0.0300 [+0.0115, +0.0485] | +0.0750 | -0.0025 | +0.0275 | -0.0000 | 0.015 | 0.258 |
| `P3_adex_nmdaOff_learned` | adex | +0.0400 | +0.0250 | +0.0650 [-0.0190, +0.1490] | +0.3050 | +0.2250 | +0.2900 | +0.0800 | 0.485 | 0.010 |
| `P3_minimal_na_nmdaOff_learned` | minimal_na | +0.0225 | -0.0050 | +0.0175 [-0.0212, +0.0562] | +0.3825 | +0.1400 | +0.1575 | +0.0350 | 0.205 | 0.193 |
| `P3H_adex_nmdaOff_learned` | adex | +0.0300 | +0.0700 | +0.1000 [+0.0375, +0.1625] | +0.1225 | +0.0775 | +0.1775 | +0.1800 | 0.312 | 0.065 |
| `P3H_minimal_na_nmdaOff_learned` | minimal_na | +0.0450 | +0.0325 | +0.0775 [+0.0038, +0.1512] | +0.2525 | +0.0150 | +0.0925 | +0.0750 | 0.000 | 0.845 |

### 4.2 Replication Cohort (Seeds 2881-2890)

| Condition | AIS Mode | Dend->Soma | Soma->AIS | Dend->AIS (95% CI) | AIS->SpkCnt | AIS->SpkTim | Dend->SpkTim | ROFeat->Online | Silent Rate | Nonzero Tie Rate |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `P2_adex_nmdaOff_learned` | adex | +0.0200 | +0.0425 | +0.0625 [+0.0369, +0.0881] | -0.0325 | -0.0550 | +0.0075 | +0.0200 | 0.000 | 0.070 |
| `P2_minimal_na_nmdaOff_learned` | minimal_na | +0.0150 | +0.0150 | +0.0300 [-0.0066, +0.0666] | +0.0875 | +0.0075 | +0.0375 | +0.0275 | 0.007 | 0.305 |
| `P3_adex_nmdaOff_learned` | adex | +0.0450 | +0.0050 | +0.0500 [-0.0210, +0.1210] | +0.3175 | +0.2950 | +0.3450 | +0.1075 | 0.603 | 0.033 |
| `P3_minimal_na_nmdaOff_learned` | minimal_na | +0.0050 | -0.0025 | +0.0025 [-0.0365, +0.0415] | +0.3550 | +0.0800 | +0.0825 | +0.0750 | 0.100 | 0.318 |
| `P3H_adex_nmdaOff_learned` | adex | +0.0375 | +0.0225 | +0.0600 [-0.0009, +0.1209] | +0.1550 | +0.1325 | +0.1925 | +0.1300 | 0.443 | 0.043 |
| `P3H_minimal_na_nmdaOff_learned` | minimal_na | +0.1125 | +0.0300 | +0.1425 [+0.1012, +0.1838] | +0.1775 | +0.0100 | +0.1525 | +0.0475 | 0.000 | 0.743 |

---

## 5. Gate Status (Thresholds Unchanged)

- **Baseline gates (commit `814c279`, fresh seeds 2861-2870):** G1 pass (AdEx J=0.9300, minimal_na J=0.9375); G2 fail for AdEx / pass for minimal_na; G3 fail for P3-H both models (AdEx B60=0.6525, minimal_na B60=0.7650) and P3 AdEx (B60=0.8325), pass for P3 minimal_na (B60=0.9350); G4 pass; G5 pass; G6 split (no NaN/Inf, 20/20 spike/pred parity, AdEx CPU/CUDA voltage gap 7.62e-8 > 1e-9).
- **5C.9 fresh dev seeds 2871-2880 (primary) status:** P2 AdEx Joint=0.9350 (Forgetting=+0.0425), P2 minimal_na Joint=0.9350 (Forgetting=+0.0250); P3-H Task B online accuracy remains below Gate 3 (0.920) for both AdEx (0.6225) and minimal_na (0.7400). Full results for both cohorts, including oracle-context differences, are in section 11. No mechanisms were modified in 5C.9.

---

## 6. Separation of Observation, Interpretation, and Engineering Hypotheses

### 6.1 Direct Observations
1. **Dual bottlenecks on P3-H:** On primary seeds 2871-2880, P3-H exhibits both an upstream dendrite->AIS linear-decodability drop (AdEx: +0.1000, minimal_na: +0.0775; dendrite->spike-timing drop AdEx: +0.1775, minimal_na: +0.0925) AND a downstream readout underuse gap between the 24-D `readout_feat` diagnostic linear probe and the online readout (AdEx: +0.1800, minimal_na: +0.0750).
2. **Low spike-count decodability on temporal tasks (P3 and P3-H):** Output spike count alone (S6) is weakly decodable on P3 and P3-H. Silent trials and nonzero spike-count ties are reported separately in WP4 and differ by condition; their individual causal contributions were not isolated. Spike timing and subthreshold dendritic voltages inside the readout features generally carry higher linear decodability.
3. **Online weight misalignment and under-scaling:** On P3-H, the online Task-B context head decision vector `w_onl` has modest cosine alignment with the train-fitted diagnostic linear hyperplane (AdEx: cos=0.3250, norm ratio=0.240; minimal_na: cos=0.3494, norm ratio=0.356), and online training-set accuracy already lags the diagnostic training-set accuracy.
4. **P2 retention:** On P2, Task A remains highly decodable after Task B. Online behavioral retention still varies by cohort: primary AdEx fails Gate 1 on forgetting, and both replication P2 conditions fail Gate 1 on joint score (section 11). P2 does not show robust retention.
5. **Shift and unseen-combination probes:** On temporal tasks, the diagnostic linear probe often exceeds the frozen online readout under compressed gaps and unknown context, but not in every probe. Both readouts are poor on several unseen combinations, and on the AdEx P3-H swapped-order probe the diagnostic probe is worse than the online readout in both cohorts.

### 6.2 Interpretations (Grounded in Observations, Not Proven Causal Fixes)
1. The online readout underuse gap on P3 and P3-H may reflect **software/optimization or feature-stationarity issues**; it does not demonstrate a limitation of the neuron. Possible contributors are 60-trial single-pass SGD, feature-norm step damping, and moving EMA centering/scaling while upstream STDP and routing evolve; 5C.9 did not isolate these contributors.
2. The upstream dendrite->soma->AIS->spike loss is a **separate compartmental bottleneck in the model**. These are differences in diagnostic decodability, not a measurement of biological information loss.
3. Because `readout_feat` currently includes 16 pre-AIS two-window dendritic voltage features (`v_dend_early`, `v_dend_late`), S8a linear decodability can exceed S5/S6/S7 post-AIS decodability. This must not be mistaken for the AIS preserving all temporal information.

### 6.3 Engineering Hypotheses (Not Implemented in 5C.9; Awaiting Damian's Decision)
1. **Readout hypothesis:** Condition-specific results in section 8 distinguish normalization changes, changes in the mapping from internal signals to Task A, spike-coding loss, and readout underuse; these can overlap. Damian will review the complete results before choosing any intervention.
2. **AIS/spike-timing transmission hypothesis:** Closing the S3->S5->S7 post-AIS bottleneck (especially for AdEx) requires investigating somatic/AIS temporal transmission separately from readout optimization.

---

## 7. Candidate-Change Recommendations (For Damian's Decision)

| Candidate Change | Recommendation | Evidence & Rationale |
|---|---|---|
| Core neuron & synapse physics (corrected AMPA baseline `814c279`) | **Freeze** | Corrected baseline is reproducible across fresh seed cohorts; no physics change is justified before separating readout optimization from AIS transmission. |
| Online readout learning / feature standardization (H3_branch_specific SGD + EMA stats) | **Refine** | Task-dependent readout-underuse gaps appear on P3 and P3-H. Any targeted refinement waits for Damian's review and decision. |
| Adding new output coding mechanisms or changing `readout_feat` dimensionality now | **Reject** | Existing 24-D `readout_feat` already contains substantially more linearly decodable information than the online readout extracts; adding features before fixing online utilization would confound attribution. |
| Treating readout improvement as a substitute for AIS bottleneck work | **Reject** | WP4 confirms persistent dendrite->soma->AIS and dendrite->spike-timing loss (especially in AdEx); S8a recovery relies partly on pre-AIS dendritic features in `readout_feat`. Keep AIS transmission as a separate track. |
| Modifying Gate 1-6 thresholds or unlocking confirmation seeds `901-910` | **Reject** | Gate 3 remains open on P3-H and Gate 2/6 remain open on AdEx; confirmation seeds must remain strictly locked. |

---

## 8. Per-condition diagnosis: three non-exclusive explanations

**Goal:** Identify whether the main limitation is signal scaling, representation change, spike coding, or the learned readout, before any intervention is designed.

**General finding:** Task A performance is recoverable after post-B decoder refitting. This wording is retained for conditions where the cause remains inconclusive.

Scaling change, representation reorganization and readout-learning failure are not mutually exclusive and may differ by condition. These are diagnostic interpretations, not proof of a biological mechanism. No numeric recovery threshold is set. Each status is a qualitative interpretation across both cohorts and is therefore the same in the primary and replication tables; the comparison is left to Damian's final review.

### primary: P2_adex_nmdaOff_learned

**Conclusion:** Task A performance is recoverable after post-B decoder refitting.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization gives higher accuracy in the primary cohort, with a confidence interval for the difference that includes zero; the replication difference is small. |
| Representation reorganization | pending (inconclusive_or_differs_between_cohorts) | In the primary cohort the frozen decoder under frozen normalization and the refit are close. In replication, the frozen decoder drops under either normalization and refitting recovers part of the loss; the replication raw readout features show the same drop, which is consistent with a change beyond the running-average normalization. |
| Readout-learning failure | not supported | The refit-minus-online differences are small, and both cohort confidence intervals include zero. The primary cohort instead shows a behavioral decrease in online Task A accuracy from its matched pre-transfer baseline. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.9675 [0.9436, 0.9914] | 0.9375 [0.9119, 0.9631] | 0.9375 [0.9119, 0.9631] | 0.9450 [0.9215, 0.9685] | 0.9150 [0.8790, 0.9510] | 0.0300 [-0.0056, 0.0656] |
| soma | 0.9075 [0.8590, 0.9560] | 0.9200 [0.8936, 0.9464] | 0.9200 [0.8936, 0.9464] | 0.9200 [0.8797, 0.9603] | 0.9150 [0.8790, 0.9510] | 0.0050 [-0.0361, 0.0461] |
| AIS_voltage | 0.9050 [0.8786, 0.9314] | 0.8850 [0.8427, 0.9273] | 0.8850 [0.8427, 0.9273] | 0.8850 [0.8453, 0.9247] | 0.9150 [0.8790, 0.9510] | -0.0300 [-0.0720, 0.0120] |
| spike_count | 0.9375 [0.9133, 0.9617] | 0.9350 [0.9109, 0.9591] | 0.9350 [0.9109, 0.9591] | 0.9400 [0.9159, 0.9641] | 0.9150 [0.8790, 0.9510] | 0.0250 [-0.0054, 0.0554] |
| spike_timing | 0.9225 [0.8952, 0.9498] | 0.9225 [0.8952, 0.9498] | 0.9225 [0.8952, 0.9498] | 0.9300 [0.9080, 0.9520] | 0.9150 [0.8790, 0.9510] | 0.0150 [-0.0200, 0.0500] |
| spike_count_plus_timing | 0.9575 [0.9368, 0.9782] | 0.9375 [0.9201, 0.9549] | 0.9375 [0.9201, 0.9549] | 0.9400 [0.9249, 0.9551] | 0.9150 [0.8790, 0.9510] | 0.0250 [-0.0108, 0.0608] |
| readout_features_raw | 0.9600 [0.9344, 0.9856] | 0.9300 [0.9023, 0.9577] | 0.9300 [0.9023, 0.9577] | 0.9525 [0.9240, 0.9810] | 0.9150 [0.8790, 0.9510] | 0.0375 [-0.0065, 0.0815] |
| readout_features_live_normalized | 0.9600 [0.9344, 0.9856] | 0.9300 [0.9023, 0.9577] | 0.8925 [0.8103, 0.9747] | 0.9525 [0.9240, 0.9810] | 0.9150 [0.8790, 0.9510] | 0.0375 [-0.0065, 0.0815] |

### primary: P2_minimal_na_nmdaOff_learned

**Conclusion:** The original Task A decoder remains largely usable after Task B; the primary cohort shows a normalization effect that is smaller in replication.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization improves accuracy in the primary cohort (the interval for the difference narrowly includes zero), but very little in replication. |
| Representation reorganization | not supported | The frozen decoder under frozen normalization remains close to the pre-B reference, and refitting does not improve on it at the readout features in either cohort. |
| Readout-learning failure | not supported | The online readout after Task B is close to the refit in the primary cohort and equal to it in replication. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.9625 [0.9414, 0.9836] | 0.9350 [0.8935, 0.9765] | 0.9350 [0.8935, 0.9765] | 0.9625 [0.9355, 0.9895] | 0.9325 [0.9101, 0.9549] | 0.0300 [-0.0013, 0.0613] |
| soma | 0.9425 [0.9087, 0.9763] | 0.9400 [0.9061, 0.9739] | 0.9400 [0.9061, 0.9739] | 0.9375 [0.9092, 0.9658] | 0.9325 [0.9101, 0.9549] | 0.0050 [-0.0240, 0.0340] |
| AIS_voltage | 0.9075 [0.8717, 0.9433] | 0.9275 [0.9002, 0.9548] | 0.9275 [0.9002, 0.9548] | 0.9250 [0.8923, 0.9577] | 0.9325 [0.9101, 0.9549] | -0.0075 [-0.0368, 0.0218] |
| spike_count | 0.7575 [0.7055, 0.8095] | 0.8225 [0.7844, 0.8606] | 0.8225 [0.7844, 0.8606] | 0.8300 [0.7864, 0.8736] | 0.9325 [0.9101, 0.9549] | -0.1025 [-0.1424, -0.0626] |
| spike_timing | 0.8950 [0.8673, 0.9227] | 0.9200 [0.8780, 0.9620] | 0.9200 [0.8780, 0.9620] | 0.9075 [0.8697, 0.9453] | 0.9325 [0.9101, 0.9549] | -0.0250 [-0.0645, 0.0145] |
| spike_count_plus_timing | 0.9050 [0.8726, 0.9374] | 0.9200 [0.8923, 0.9477] | 0.9200 [0.8923, 0.9477] | 0.9100 [0.8771, 0.9429] | 0.9325 [0.9101, 0.9549] | -0.0225 [-0.0470, 0.0020] |
| readout_features_raw | 0.9775 [0.9545, 1.0005] | 0.9525 [0.9205, 0.9845] | 0.9525 [0.9205, 0.9845] | 0.9475 [0.9202, 0.9748] | 0.9325 [0.9101, 0.9549] | 0.0150 [-0.0042, 0.0342] |
| readout_features_live_normalized | 0.9775 [0.9545, 1.0005] | 0.9525 [0.9205, 0.9845] | 0.8900 [0.8485, 0.9315] | 0.9475 [0.9202, 0.9748] | 0.9325 [0.9101, 0.9549] | 0.0150 [-0.0042, 0.0342] |

### primary: P3_adex_nmdaOff_learned

**Conclusion:** P3 AdEx: normalization change accounts for the frozen decoder's drop, and the online readout underuses Task A information that remains present.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | supported | In both cohorts, restoring the pre-B normalization brings the frozen decoder back to its pre-B reference. The same frozen decoder applied to raw post-B readout features gives the same accuracy, which localizes the live-feature drop to the network's running-average normalization. |
| Representation reorganization | not supported | Under frozen normalization the original decoder is at its pre-B reference, and refitting adds only a small amount. Inner dendritic, somatic and AIS signals also remain usable by the frozen decoder. |
| Readout-learning failure | supported | Refit performance exceeds online Task A performance in both cohorts, and both intervals exclude zero. Online Task A accuracy itself increased after Task B from a low initial level, so this gap is readout underuse, not forgetting. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.7750 [0.6842, 0.8658] | 0.7825 [0.6982, 0.8668] | 0.7825 [0.6982, 0.8668] | 0.7975 [0.7288, 0.8662] | 0.6050 [0.5251, 0.6849] | 0.1925 [0.0927, 0.2923] |
| soma | 0.6975 [0.6277, 0.7673] | 0.7125 [0.6471, 0.7779] | 0.7125 [0.6471, 0.7779] | 0.7525 [0.6938, 0.8112] | 0.6050 [0.5251, 0.6849] | 0.1475 [0.0512, 0.2438] |
| AIS_voltage | 0.7025 [0.6193, 0.7857] | 0.6900 [0.6126, 0.7674] | 0.6900 [0.6126, 0.7674] | 0.7375 [0.6570, 0.8180] | 0.6050 [0.5251, 0.6849] | 0.1325 [0.0299, 0.2351] |
| spike_count | 0.5525 [0.5045, 0.6005] | 0.5375 [0.4904, 0.5846] | 0.5375 [0.4904, 0.5846] | 0.5025 [0.4386, 0.5664] | 0.6050 [0.5251, 0.6849] | -0.1025 [-0.2013, -0.0037] |
| spike_timing | 0.5625 [0.5255, 0.5995] | 0.5500 [0.5152, 0.5848] | 0.5500 [0.5152, 0.5848] | 0.5025 [0.4560, 0.5490] | 0.6050 [0.5251, 0.6849] | -0.1025 [-0.2028, -0.0022] |
| spike_count_plus_timing | 0.5200 [0.4611, 0.5789] | 0.5175 [0.4585, 0.5765] | 0.5175 [0.4585, 0.5765] | 0.5275 [0.4955, 0.5595] | 0.6050 [0.5251, 0.6849] | -0.0775 [-0.1685, 0.0135] |
| readout_features_raw | 0.8000 [0.7128, 0.8872] | 0.7975 [0.7130, 0.8820] | 0.7975 [0.7130, 0.8820] | 0.8350 [0.7981, 0.8719] | 0.6050 [0.5251, 0.6849] | 0.2300 [0.1528, 0.3072] |
| readout_features_live_normalized | 0.8000 [0.7128, 0.8872] | 0.7975 [0.7130, 0.8820] | 0.6800 [0.6033, 0.7567] | 0.8350 [0.7981, 0.8719] | 0.6050 [0.5251, 0.6849] | 0.2300 [0.1528, 0.3072] |

### primary: P3_minimal_na_nmdaOff_learned

**Conclusion:** P3 minimal_na: normalization change accounts for most of the frozen decoder's drop; the original mapping remains largely usable.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | supported | Frozen normalization improves the frozen decoder over live normalization in both cohorts, with both difference intervals above zero, bringing it most of the way back to the pre-B reference. |
| Representation reorganization | not supported | The original decoder under frozen normalization stays near its pre-B reference in both cohorts; refitting adds a smaller further improvement. |
| Readout-learning failure | pending (inconclusive_or_differs_between_cohorts) | The refit is above the online readout in both cohorts, but both intervals for the difference include zero. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.8775 [0.8423, 0.9127] | 0.8600 [0.7974, 0.9226] | 0.8600 [0.7974, 0.9226] | 0.8875 [0.8389, 0.9361] | 0.8400 [0.7423, 0.9377] | 0.0475 [-0.0286, 0.1236] |
| soma | 0.8675 [0.8122, 0.9228] | 0.8325 [0.7833, 0.8817] | 0.8325 [0.7833, 0.8817] | 0.8550 [0.7992, 0.9108] | 0.8400 [0.7423, 0.9377] | 0.0150 [-0.0510, 0.0810] |
| AIS_voltage | 0.8600 [0.8194, 0.9006] | 0.8300 [0.7872, 0.8728] | 0.8300 [0.7872, 0.8728] | 0.8400 [0.7827, 0.8973] | 0.8400 [0.7423, 0.9377] | 0.0000 [-0.0674, 0.0674] |
| spike_count | 0.5175 [0.4662, 0.5688] | 0.5375 [0.5068, 0.5682] | 0.5375 [0.5068, 0.5682] | 0.5250 [0.4758, 0.5742] | 0.8400 [0.7423, 0.9377] | -0.3150 [-0.4119, -0.2181] |
| spike_timing | 0.7600 [0.6649, 0.8551] | 0.7275 [0.6197, 0.8353] | 0.7275 [0.6197, 0.8353] | 0.7275 [0.6207, 0.8343] | 0.8400 [0.7423, 0.9377] | -0.1125 [-0.1956, -0.0294] |
| spike_count_plus_timing | 0.7875 [0.6814, 0.8936] | 0.7550 [0.6501, 0.8599] | 0.7550 [0.6501, 0.8599] | 0.7350 [0.6276, 0.8424] | 0.8400 [0.7423, 0.9377] | -0.1050 [-0.1853, -0.0247] |
| readout_features_raw | 0.9100 [0.8740, 0.9460] | 0.8775 [0.8136, 0.9414] | 0.8775 [0.8136, 0.9414] | 0.9125 [0.8796, 0.9454] | 0.8400 [0.7423, 0.9377] | 0.0725 [-0.0041, 0.1491] |
| readout_features_live_normalized | 0.9100 [0.8740, 0.9460] | 0.8775 [0.8136, 0.9414] | 0.8100 [0.7112, 0.9088] | 0.9125 [0.8796, 0.9454] | 0.8400 [0.7423, 0.9377] | 0.0725 [-0.0041, 0.1491] |

### primary: P3H_adex_nmdaOff_learned

**Conclusion:** Task A performance is recoverable after post-B decoder refitting. In P3-H AdEx the online readout underuses this information; the remaining split between normalization and representation change is inconclusive.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization improves accuracy more in the primary cohort than in replication, only partially restores the pre-B reference, and both intervals for the difference include zero. |
| Representation reorganization | pending (inconclusive_or_differs_between_cohorts) | Task A performance is recoverable after post-B decoder refitting. Under frozen normalization the frozen decoder remains below both its pre-B reference and the refit in both cohorts, which is consistent with a representation change but does not isolate one. |
| Readout-learning failure | supported | The refit exceeds the online readout in both cohorts, with both intervals above zero. Online Task A accuracy was already low before Task B and changed little afterward. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.6925 [0.6365, 0.7485] | 0.6650 [0.5802, 0.7498] | 0.6650 [0.5802, 0.7498] | 0.6625 [0.5976, 0.7274] | 0.6000 [0.5017, 0.6983] | 0.0625 [-0.0455, 0.1705] |
| soma | 0.6050 [0.5287, 0.6813] | 0.6000 [0.5392, 0.6608] | 0.6000 [0.5392, 0.6608] | 0.6125 [0.5527, 0.6723] | 0.6000 [0.5017, 0.6983] | 0.0125 [-0.0826, 0.1076] |
| AIS_voltage | 0.5850 [0.5336, 0.6364] | 0.5775 [0.5245, 0.6305] | 0.5775 [0.5245, 0.6305] | 0.6300 [0.5616, 0.6984] | 0.6000 [0.5017, 0.6983] | 0.0300 [-0.0861, 0.1461] |
| spike_count | 0.4950 [0.4261, 0.5639] | 0.4825 [0.4520, 0.5130] | 0.4825 [0.4520, 0.5130] | 0.5200 [0.4844, 0.5556] | 0.6000 [0.5017, 0.6983] | -0.0800 [-0.1757, 0.0157] |
| spike_timing | 0.5275 [0.4642, 0.5908] | 0.5175 [0.4837, 0.5513] | 0.5175 [0.4837, 0.5513] | 0.5225 [0.4905, 0.5545] | 0.6000 [0.5017, 0.6983] | -0.0775 [-0.1802, 0.0252] |
| spike_count_plus_timing | 0.5350 [0.4887, 0.5813] | 0.5125 [0.4632, 0.5618] | 0.5125 [0.4632, 0.5618] | 0.5200 [0.4825, 0.5575] | 0.6000 [0.5017, 0.6983] | -0.0800 [-0.1638, 0.0038] |
| readout_features_raw | 0.7275 [0.6533, 0.8017] | 0.6700 [0.5866, 0.7534] | 0.6700 [0.5866, 0.7534] | 0.7350 [0.6879, 0.7821] | 0.6000 [0.5017, 0.6983] | 0.1350 [0.0430, 0.2270] |
| readout_features_live_normalized | 0.7275 [0.6533, 0.8017] | 0.6700 [0.5866, 0.7534] | 0.6150 [0.5306, 0.6994] | 0.7350 [0.6879, 0.7821] | 0.6000 [0.5017, 0.6983] | 0.1350 [0.0430, 0.2270] |

### primary: P3H_minimal_na_nmdaOff_learned

**Conclusion:** Task A performance is recoverable after post-B decoder refitting. In P3-H minimal_na the original decoder also remains largely usable under frozen normalization.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization gives a modest improvement toward the pre-B reference in both cohorts, but both intervals for the difference from live normalization include zero. |
| Representation reorganization | not supported | The frozen decoder under frozen normalization remains close to its pre-B reference, and the refit adds little. |
| Readout-learning failure | pending (inconclusive_or_differs_between_cohorts) | The refit exceeds the online readout by a similar modest amount in both cohorts; the primary interval includes zero and the replication interval is above zero. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.8000 [0.7762, 0.8238] | 0.8150 [0.7781, 0.8519] | 0.8150 [0.7781, 0.8519] | 0.7800 [0.7268, 0.8332] | 0.7750 [0.7288, 0.8212] | 0.0050 [-0.0634, 0.0734] |
| soma | 0.7125 [0.6685, 0.7565] | 0.6875 [0.6254, 0.7496] | 0.6875 [0.6254, 0.7496] | 0.7425 [0.6898, 0.7952] | 0.7750 [0.7288, 0.8212] | -0.0325 [-0.0693, 0.0043] |
| AIS_voltage | 0.7000 [0.6422, 0.7578] | 0.6975 [0.6407, 0.7543] | 0.6975 [0.6407, 0.7543] | 0.7200 [0.6587, 0.7813] | 0.7750 [0.7288, 0.8212] | -0.0550 [-0.1151, 0.0051] |
| spike_count | 0.5350 [0.5011, 0.5689] | 0.5050 [0.4622, 0.5478] | 0.5050 [0.4622, 0.5478] | 0.5100 [0.4731, 0.5469] | 0.7750 [0.7288, 0.8212] | -0.2650 [-0.3271, -0.2029] |
| spike_timing | 0.7075 [0.6562, 0.7588] | 0.7175 [0.6807, 0.7543] | 0.7175 [0.6807, 0.7543] | 0.7250 [0.6958, 0.7542] | 0.7750 [0.7288, 0.8212] | -0.0500 [-0.0946, -0.0054] |
| spike_count_plus_timing | 0.7000 [0.6422, 0.7578] | 0.7150 [0.6790, 0.7510] | 0.7150 [0.6790, 0.7510] | 0.7250 [0.6873, 0.7627] | 0.7750 [0.7288, 0.8212] | -0.0500 [-0.0877, -0.0123] |
| readout_features_raw | 0.8250 [0.7773, 0.8727] | 0.8050 [0.7467, 0.8633] | 0.8050 [0.7467, 0.8633] | 0.8275 [0.7752, 0.8798] | 0.7750 [0.7288, 0.8212] | 0.0525 [-0.0024, 0.1074] |
| readout_features_live_normalized | 0.8250 [0.7773, 0.8727] | 0.8050 [0.7467, 0.8633] | 0.7800 [0.7148, 0.8452] | 0.8275 [0.7752, 0.8798] | 0.7750 [0.7288, 0.8212] | 0.0525 [-0.0024, 0.1074] |

### replication: P2_adex_nmdaOff_learned

**Conclusion:** Task A performance is recoverable after post-B decoder refitting.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization gives higher accuracy in the primary cohort, with a confidence interval for the difference that includes zero; the replication difference is small. |
| Representation reorganization | pending (inconclusive_or_differs_between_cohorts) | In the primary cohort the frozen decoder under frozen normalization and the refit are close. In replication, the frozen decoder drops under either normalization and refitting recovers part of the loss; the replication raw readout features show the same drop, which is consistent with a change beyond the running-average normalization. |
| Readout-learning failure | not supported | The refit-minus-online differences are small, and both cohort confidence intervals include zero. The primary cohort instead shows a behavioral decrease in online Task A accuracy from its matched pre-transfer baseline. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.9475 [0.9297, 0.9653] | 0.8950 [0.8626, 0.9274] | 0.8950 [0.8626, 0.9274] | 0.9275 [0.9002, 0.9548] | 0.8900 [0.8379, 0.9421] | 0.0375 [-0.0186, 0.0936] |
| soma | 0.9025 [0.8663, 0.9387] | 0.8750 [0.8364, 0.9136] | 0.8750 [0.8364, 0.9136] | 0.8950 [0.8715, 0.9185] | 0.8900 [0.8379, 0.9421] | 0.0050 [-0.0539, 0.0639] |
| AIS_voltage | 0.8800 [0.8565, 0.9035] | 0.8500 [0.8023, 0.8977] | 0.8500 [0.8023, 0.8977] | 0.8925 [0.8587, 0.9263] | 0.8900 [0.8379, 0.9421] | 0.0025 [-0.0531, 0.0581] |
| spike_count | 0.9075 [0.8808, 0.9342] | 0.8950 [0.8747, 0.9153] | 0.8950 [0.8747, 0.9153] | 0.9025 [0.8705, 0.9345] | 0.8900 [0.8379, 0.9421] | 0.0125 [-0.0540, 0.0790] |
| spike_timing | 0.9025 [0.8740, 0.9310] | 0.8775 [0.8561, 0.8989] | 0.8775 [0.8561, 0.8989] | 0.8825 [0.8545, 0.9105] | 0.8900 [0.8379, 0.9421] | -0.0075 [-0.0765, 0.0615] |
| spike_count_plus_timing | 0.9300 [0.9010, 0.9590] | 0.8875 [0.8580, 0.9170] | 0.8875 [0.8580, 0.9170] | 0.8875 [0.8468, 0.9282] | 0.8900 [0.8379, 0.9421] | -0.0025 [-0.0717, 0.0667] |
| readout_features_raw | 0.9475 [0.9133, 0.9817] | 0.8700 [0.8240, 0.9160] | 0.8700 [0.8240, 0.9160] | 0.9100 [0.8712, 0.9488] | 0.8900 [0.8379, 0.9421] | 0.0200 [-0.0553, 0.0953] |
| readout_features_live_normalized | 0.9475 [0.9133, 0.9817] | 0.8700 [0.8240, 0.9160] | 0.8625 [0.8132, 0.9118] | 0.9100 [0.8712, 0.9488] | 0.8900 [0.8379, 0.9421] | 0.0200 [-0.0553, 0.0953] |

### replication: P2_minimal_na_nmdaOff_learned

**Conclusion:** The original Task A decoder remains largely usable after Task B; the primary cohort shows a normalization effect that is smaller in replication.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization improves accuracy in the primary cohort (the interval for the difference narrowly includes zero), but very little in replication. |
| Representation reorganization | not supported | The frozen decoder under frozen normalization remains close to the pre-B reference, and refitting does not improve on it at the readout features in either cohort. |
| Readout-learning failure | not supported | The online readout after Task B is close to the refit in the primary cohort and equal to it in replication. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.9525 [0.9347, 0.9703] | 0.9175 [0.8859, 0.9491] | 0.9175 [0.8859, 0.9491] | 0.9300 [0.9010, 0.9590] | 0.9175 [0.8779, 0.9571] | 0.0125 [-0.0264, 0.0514] |
| soma | 0.9125 [0.8830, 0.9420] | 0.9300 [0.9097, 0.9503] | 0.9300 [0.9097, 0.9503] | 0.9025 [0.8644, 0.9406] | 0.9175 [0.8779, 0.9571] | -0.0150 [-0.0636, 0.0336] |
| AIS_voltage | 0.8725 [0.8363, 0.9087] | 0.9050 [0.8773, 0.9327] | 0.9050 [0.8773, 0.9327] | 0.8875 [0.8515, 0.9235] | 0.9175 [0.8779, 0.9571] | -0.0300 [-0.0871, 0.0271] |
| spike_count | 0.7000 [0.6562, 0.7438] | 0.7475 [0.7010, 0.7940] | 0.7475 [0.7010, 0.7940] | 0.7675 [0.7213, 0.8137] | 0.9175 [0.8779, 0.9571] | -0.1500 [-0.2137, -0.0863] |
| spike_timing | 0.8650 [0.8458, 0.8842] | 0.8900 [0.8594, 0.9206] | 0.8900 [0.8594, 0.9206] | 0.8750 [0.8364, 0.9136] | 0.9175 [0.8779, 0.9571] | -0.0425 [-0.0863, 0.0013] |
| spike_count_plus_timing | 0.8750 [0.8512, 0.8988] | 0.8975 [0.8644, 0.9306] | 0.8975 [0.8644, 0.9306] | 0.8800 [0.8348, 0.9252] | 0.9175 [0.8779, 0.9571] | -0.0375 [-0.0839, 0.0089] |
| readout_features_raw | 0.9550 [0.9330, 0.9770] | 0.9175 [0.8921, 0.9429] | 0.9175 [0.8921, 0.9429] | 0.9175 [0.8788, 0.9562] | 0.9175 [0.8779, 0.9571] | -0.0000 [-0.0438, 0.0438] |
| readout_features_live_normalized | 0.9550 [0.9330, 0.9770] | 0.9175 [0.8921, 0.9429] | 0.9075 [0.8628, 0.9522] | 0.9175 [0.8788, 0.9562] | 0.9175 [0.8779, 0.9571] | -0.0000 [-0.0438, 0.0438] |

### replication: P3_adex_nmdaOff_learned

**Conclusion:** P3 AdEx: normalization change accounts for the frozen decoder's drop, and the online readout underuses Task A information that remains present.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | supported | In both cohorts, restoring the pre-B normalization brings the frozen decoder back to its pre-B reference. The same frozen decoder applied to raw post-B readout features gives the same accuracy, which localizes the live-feature drop to the network's running-average normalization. |
| Representation reorganization | not supported | Under frozen normalization the original decoder is at its pre-B reference, and refitting adds only a small amount. Inner dendritic, somatic and AIS signals also remain usable by the frozen decoder. |
| Readout-learning failure | supported | Refit performance exceeds online Task A performance in both cohorts, and both intervals exclude zero. Online Task A accuracy itself increased after Task B from a low initial level, so this gap is readout underuse, not forgetting. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.8600 [0.8086, 0.9114] | 0.8250 [0.7455, 0.9045] | 0.8250 [0.7455, 0.9045] | 0.8850 [0.8394, 0.9306] | 0.8100 [0.7248, 0.8952] | 0.0750 [0.0281, 0.1219] |
| soma | 0.7925 [0.6652, 0.9198] | 0.7900 [0.6336, 0.9464] | 0.7900 [0.6336, 0.9464] | 0.8375 [0.7557, 0.9193] | 0.8100 [0.7248, 0.8952] | 0.0275 [-0.0133, 0.0683] |
| AIS_voltage | 0.8075 [0.6695, 0.9455] | 0.7775 [0.5986, 0.9564] | 0.7775 [0.5986, 0.9564] | 0.8325 [0.7239, 0.9411] | 0.8100 [0.7248, 0.8952] | 0.0225 [-0.0277, 0.0727] |
| spike_count | 0.5250 [0.4642, 0.5858] | 0.5025 [0.4600, 0.5450] | 0.5025 [0.4600, 0.5450] | 0.4675 [0.4115, 0.5235] | 0.8100 [0.7248, 0.8952] | -0.3425 [-0.4349, -0.2501] |
| spike_timing | 0.5625 [0.5021, 0.6229] | 0.5525 [0.4950, 0.6100] | 0.5525 [0.4950, 0.6100] | 0.5350 [0.4554, 0.6146] | 0.8100 [0.7248, 0.8952] | -0.2750 [-0.3786, -0.1714] |
| spike_count_plus_timing | 0.5500 [0.4775, 0.6225] | 0.5500 [0.4665, 0.6335] | 0.5500 [0.4665, 0.6335] | 0.5300 [0.4433, 0.6167] | 0.8100 [0.7248, 0.8952] | -0.2800 [-0.3797, -0.1803] |
| readout_features_raw | 0.8850 [0.8372, 0.9328] | 0.8900 [0.8414, 0.9386] | 0.8900 [0.8414, 0.9386] | 0.9150 [0.8762, 0.9538] | 0.8100 [0.7248, 0.8952] | 0.1050 [0.0274, 0.1826] |
| readout_features_live_normalized | 0.8850 [0.8372, 0.9328] | 0.8900 [0.8414, 0.9386] | 0.8375 [0.7391, 0.9359] | 0.9150 [0.8762, 0.9538] | 0.8100 [0.7248, 0.8952] | 0.1050 [0.0274, 0.1826] |

### replication: P3_minimal_na_nmdaOff_learned

**Conclusion:** P3 minimal_na: normalization change accounts for most of the frozen decoder's drop; the original mapping remains largely usable.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | supported | Frozen normalization improves the frozen decoder over live normalization in both cohorts, with both difference intervals above zero, bringing it most of the way back to the pre-B reference. |
| Representation reorganization | not supported | The original decoder under frozen normalization stays near its pre-B reference in both cohorts; refitting adds a smaller further improvement. |
| Readout-learning failure | pending (inconclusive_or_differs_between_cohorts) | The refit is above the online readout in both cohorts, but both intervals for the difference include zero. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.8650 [0.8210, 0.9090] | 0.8575 [0.8207, 0.8943] | 0.8575 [0.8207, 0.8943] | 0.8675 [0.8317, 0.9033] | 0.8850 [0.8350, 0.9350] | -0.0175 [-0.0667, 0.0317] |
| soma | 0.8650 [0.8311, 0.8989] | 0.8400 [0.8021, 0.8779] | 0.8400 [0.8021, 0.8779] | 0.8575 [0.8153, 0.8997] | 0.8850 [0.8350, 0.9350] | -0.0275 [-0.0560, 0.0010] |
| AIS_voltage | 0.8675 [0.8348, 0.9002] | 0.8500 [0.8062, 0.8938] | 0.8500 [0.8062, 0.8938] | 0.8575 [0.8237, 0.8913] | 0.8850 [0.8350, 0.9350] | -0.0275 [-0.0647, 0.0097] |
| spike_count | 0.5175 [0.4705, 0.5645] | 0.5150 [0.4615, 0.5685] | 0.5150 [0.4615, 0.5685] | 0.5300 [0.4880, 0.5720] | 0.8850 [0.8350, 0.9350] | -0.3550 [-0.4269, -0.2831] |
| spike_timing | 0.8175 [0.7641, 0.8709] | 0.8000 [0.7336, 0.8664] | 0.8000 [0.7336, 0.8664] | 0.7825 [0.7229, 0.8421] | 0.8850 [0.8350, 0.9350] | -0.1025 [-0.1600, -0.0450] |
| spike_count_plus_timing | 0.8200 [0.7755, 0.8645] | 0.8025 [0.7333, 0.8717] | 0.8025 [0.7333, 0.8717] | 0.8150 [0.7434, 0.8866] | 0.8850 [0.8350, 0.9350] | -0.0700 [-0.1252, -0.0148] |
| readout_features_raw | 0.9375 [0.8968, 0.9782] | 0.9100 [0.8818, 0.9382] | 0.9100 [0.8818, 0.9382] | 0.9200 [0.8815, 0.9585] | 0.8850 [0.8350, 0.9350] | 0.0350 [-0.0113, 0.0813] |
| readout_features_live_normalized | 0.9375 [0.8968, 0.9782] | 0.9100 [0.8818, 0.9382] | 0.8625 [0.8210, 0.9040] | 0.9200 [0.8815, 0.9585] | 0.8850 [0.8350, 0.9350] | 0.0350 [-0.0113, 0.0813] |

### replication: P3H_adex_nmdaOff_learned

**Conclusion:** Task A performance is recoverable after post-B decoder refitting. In P3-H AdEx the online readout underuses this information; the remaining split between normalization and representation change is inconclusive.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization improves accuracy more in the primary cohort than in replication, only partially restores the pre-B reference, and both intervals for the difference include zero. |
| Representation reorganization | pending (inconclusive_or_differs_between_cohorts) | Task A performance is recoverable after post-B decoder refitting. Under frozen normalization the frozen decoder remains below both its pre-B reference and the refit in both cohorts, which is consistent with a representation change but does not isolate one. |
| Readout-learning failure | supported | The refit exceeds the online readout in both cohorts, with both intervals above zero. Online Task A accuracy was already low before Task B and changed little afterward. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.6825 [0.6211, 0.7439] | 0.6425 [0.5745, 0.7105] | 0.6425 [0.5745, 0.7105] | 0.7125 [0.6285, 0.7965] | 0.5775 [0.4893, 0.6657] | 0.1350 [0.0437, 0.2263] |
| soma | 0.6275 [0.5327, 0.7223] | 0.6100 [0.5223, 0.6977] | 0.6100 [0.5223, 0.6977] | 0.6400 [0.5573, 0.7227] | 0.5775 [0.4893, 0.6657] | 0.0625 [-0.0162, 0.1412] |
| AIS_voltage | 0.5825 [0.5188, 0.6462] | 0.5800 [0.4909, 0.6691] | 0.5800 [0.4909, 0.6691] | 0.6500 [0.5640, 0.7360] | 0.5775 [0.4893, 0.6657] | 0.0725 [-0.0153, 0.1603] |
| spike_count | 0.5050 [0.4622, 0.5478] | 0.5150 [0.4781, 0.5519] | 0.5150 [0.4781, 0.5519] | 0.4900 [0.4339, 0.5461] | 0.5775 [0.4893, 0.6657] | -0.0875 [-0.1919, 0.0169] |
| spike_timing | 0.5725 [0.5169, 0.6281] | 0.5275 [0.4894, 0.5656] | 0.5275 [0.4894, 0.5656] | 0.5150 [0.4844, 0.5456] | 0.5775 [0.4893, 0.6657] | -0.0625 [-0.1679, 0.0429] |
| spike_count_plus_timing | 0.5400 [0.4730, 0.6070] | 0.5350 [0.4864, 0.5836] | 0.5350 [0.4864, 0.5836] | 0.5175 [0.4921, 0.5429] | 0.5775 [0.4893, 0.6657] | -0.0600 [-0.1637, 0.0437] |
| readout_features_raw | 0.7550 [0.6826, 0.8274] | 0.7050 [0.6292, 0.7808] | 0.7050 [0.6292, 0.7808] | 0.7400 [0.6669, 0.8131] | 0.5775 [0.4893, 0.6657] | 0.1625 [0.0605, 0.2645] |
| readout_features_live_normalized | 0.7550 [0.6826, 0.8274] | 0.7050 [0.6292, 0.7808] | 0.6925 [0.6323, 0.7527] | 0.7400 [0.6669, 0.8131] | 0.5775 [0.4893, 0.6657] | 0.1625 [0.0605, 0.2645] |

### replication: P3H_minimal_na_nmdaOff_learned

**Conclusion:** Task A performance is recoverable after post-B decoder refitting. In P3-H minimal_na the original decoder also remains largely usable under frozen normalization.

| Explanation | Status | Evidence across both cohorts |
|---|---|---|
| Scaling change | pending (inconclusive_or_differs_between_cohorts) | Frozen normalization gives a modest improvement toward the pre-B reference in both cohorts, but both intervals for the difference from live normalization include zero. |
| Representation reorganization | not supported | The frozen decoder under frozen normalization remains close to its pre-B reference, and the refit adds little. |
| Readout-learning failure | pending (inconclusive_or_differs_between_cohorts) | The refit exceeds the online readout by a similar modest amount in both cohorts; the primary interval includes zero and the replication interval is above zero. |

Task A on identical held-out examples before and after Task B (mean [95% CI]):

| Stage | Frozen, pre-B reference | Frozen (i), post-B, frozen pre-B normalization | Frozen (ii), post-B, live normalization | Refit, post-B | Online, post-B | Refit minus online, post-B |
|---|---:|---:|---:|---:|---:|---:|
| dendrite | 0.8075 [0.7590, 0.8560] | 0.8025 [0.7567, 0.8483] | 0.8025 [0.7567, 0.8483] | 0.8250 [0.7804, 0.8696] | 0.7800 [0.7415, 0.8185] | 0.0450 [0.0039, 0.0861] |
| soma | 0.7325 [0.7032, 0.7618] | 0.7350 [0.6944, 0.7756] | 0.7350 [0.6944, 0.7756] | 0.7450 [0.7022, 0.7878] | 0.7800 [0.7415, 0.8185] | -0.0350 [-0.0813, 0.0113] |
| AIS_voltage | 0.7250 [0.6913, 0.7587] | 0.7175 [0.6737, 0.7613] | 0.7175 [0.6737, 0.7613] | 0.7400 [0.6968, 0.7832] | 0.7800 [0.7415, 0.8185] | -0.0400 [-0.0893, 0.0093] |
| spike_count | 0.5500 [0.5123, 0.5877] | 0.5025 [0.4653, 0.5397] | 0.5025 [0.4653, 0.5397] | 0.5150 [0.4868, 0.5432] | 0.7800 [0.7415, 0.8185] | -0.2650 [-0.2891, -0.2409] |
| spike_timing | 0.7375 [0.7119, 0.7631] | 0.7300 [0.6855, 0.7745] | 0.7300 [0.6855, 0.7745] | 0.7400 [0.6944, 0.7856] | 0.7800 [0.7415, 0.8185] | -0.0400 [-0.0878, 0.0078] |
| spike_count_plus_timing | 0.7225 [0.6844, 0.7606] | 0.7325 [0.6785, 0.7865] | 0.7325 [0.6785, 0.7865] | 0.7375 [0.7035, 0.7715] | 0.7800 [0.7415, 0.8185] | -0.0425 [-0.0821, -0.0029] |
| readout_features_raw | 0.8375 [0.7943, 0.8807] | 0.8300 [0.7825, 0.8775] | 0.8300 [0.7825, 0.8775] | 0.8375 [0.7951, 0.8799] | 0.7800 [0.7415, 0.8185] | 0.0575 [0.0128, 0.1022] |
| readout_features_live_normalized | 0.8375 [0.7943, 0.8807] | 0.8300 [0.7825, 0.8775] | 0.7925 [0.7426, 0.8424] | 0.8375 [0.7951, 0.8799] | 0.7800 [0.7415, 0.8185] | 0.0575 [0.0128, 0.1022] |

At both the inner stages and the spike stages, frozen variants (i) and (ii) coincide because those stages do not use the network's running-average normalization.

**Spike coding:** Task A spike count is weakly decodable in P3 AdEx, P3 minimal_na and both P3-H conditions, already before Task B. Task A spike timing and count+timing are also near chance in P3 AdEx and P3-H AdEx before and after Task B. This is a separate spike-output limitation and predates transfer to Task B.

**Open questions for Damian:** what counts as recovery of the frozen decoder under frozen normalization; what refit-versus-online difference counts as readout underuse; and whether to keep the earlier descriptive per-seed flags based on a 0.05 margin (not gates, and not used to assign the statuses above).

---

## 9. Corrected P2 retention: Gate 1 uncertainty (thresholds unchanged)

Methods for the new-cohort pass probability. For each P2 configuration separately, the sampling pool was the 15 already recorded corrected-baseline development seeds: the paired-5 seeds 2841-2845 and the independent fresh-10 seeds 2861-2870. Each seed record carries its own Joint, Forgetting and B60 values, and whole records were resampled together so that the three metrics stay linked as observed. For each cohort size, 5 and 10, 20,000 synthetic cohorts were drawn by uniform nonparametric bootstrap resampling with replacement from those 15 records. For every resampled cohort, the mean Joint, mean Forgetting and mean B60 were computed, and the unchanged Gate 1 rule was applied to those three cohort means: the cohort passed only if Joint >= 0.930 and Forgetting <= 0.030 and B60 >= 0.70, and failed otherwise. The estimated pass probability is the fraction of the 20,000 resamples that passed; the fail probability is 1 minus that fraction. The resamples used NumPy's default_rng with seed 20261231; a single generator was shared sequentially across both configurations (AdEx, then minimal_na), and within each configuration across the bootstrap confidence intervals for paired-5, fresh-10 and pooled-15, followed by the 5-seed and then the 10-seed cohorts. The reported confidence intervals are percentile bootstrap 95% intervals (2.5th and 97.5th percentiles) of the mean from 20,000 resamples with replacement within each cohort, computed separately for each metric; SD is the sample standard deviation across seeds, and the range is the minimum to maximum across seeds. The fractions are conditional on the empirical distribution of these 15 seeds; no new seeds were run. A separate earlier flip analysis compared 5-seed and 10-seed draws, including draws without replacement; that analysis is distinct from the new-cohort probabilities reported here.

| Condition | Cohort | Joint mean [95% CI]; SD; range | Forgetting mean [95% CI]; SD; range | B60 mean [95% CI]; SD; range | Gate 1 on estimate |
|---|---|---|---|---|---|
| P2_adex_nmdaOff_learned | paired_5 | 0.9225 [0.9125, 0.9375]; SD 0.0163; 0.9125 to 0.9500 | 0.0750 [0.0350, 0.1050]; SD 0.0468; 0.0000 to 0.1250 | 0.9400 [0.9250, 0.9600]; SD 0.0224; 0.9250 to 0.9750 | Fail (joint score, forgetting) |
| P2_adex_nmdaOff_learned | fresh_10 | 0.9300 [0.9125, 0.9475]; SD 0.0302; 0.8875 to 0.9750 | 0.0050 [-0.0075, 0.0175]; SD 0.0230; -0.0250 to 0.0250 | 0.9325 [0.9025, 0.9625]; SD 0.0514; 0.8750 to 1.0000 | Pass |
| P2_adex_nmdaOff_learned | pooled_15 | 0.9275 [0.9150, 0.9400]; SD 0.0260; 0.8875 to 0.9750 | 0.0283 [0.0067, 0.0517]; SD 0.0462; -0.0250 to 0.1250 | 0.9350 [0.9133, 0.9567]; SD 0.0431; 0.8750 to 1.0000 | Fail (joint score) |
| P2_minimal_na_nmdaOff_learned | paired_5 | 0.9175 [0.8925, 0.9425]; SD 0.0338; 0.8750 to 0.9625 | 0.0200 [0.0100, 0.0250]; SD 0.0112; 0.0000 to 0.0250 | 0.9350 [0.9150, 0.9600]; SD 0.0285; 0.9000 to 0.9750 | Fail (joint score) |
| P2_minimal_na_nmdaOff_learned | fresh_10 | 0.9375 [0.9225, 0.9550]; SD 0.0270; 0.9000 to 0.9875 | -0.0100 [-0.0525, 0.0325]; SD 0.0728; -0.1250 to 0.1000 | 0.9300 [0.9025, 0.9575]; SD 0.0468; 0.8750 to 1.0000 | Pass |
| P2_minimal_na_nmdaOff_learned | pooled_15 | 0.9308 [0.9158, 0.9458]; SD 0.0298; 0.8750 to 0.9875 | 0.0000 [-0.0300, 0.0283]; SD 0.0605; -0.1250 to 0.1000 | 0.9317 [0.9117, 0.9517]; SD 0.0406; 0.8750 to 1.0000 | Pass |

| Condition | New 5-seed cohort: pass / fail | New 10-seed cohort: pass / fail |
|---|---:|---:|
| P2_adex_nmdaOff_learned | 31.4% / 68.6% | 28.0% / 72.0% |
| P2_minimal_na_nmdaOff_learned | 54.0% / 46.0% | 54.4% / 45.6% |

Pooled over 15 seeds, AdEx fails Gate 1 on joint score (0.9275, below 0.930), not on forgetting (0.0283, within the 0.030 limit). minimal_na passes Gate 1 narrowly in the pooled estimate (Joint 0.9308), but its estimated probability of passing with a newly sampled cohort is only about 54%. Neither result warrants a claim of robust retention. Recommendation only: more development seeds are warranted before treating either configuration's retention as robust; no extra seeds were run.

---

## 10. P2 per-seed uncertainty on the corrected baseline

Source: docs/validation/V0_8_0_AMPA_NORMALIZATION_REVALIDATION.json at 814c279. Paired-5 (2841-2845) and fresh-10 (2861-2870) are different seed sets; the paired five are not a subset of the ten.

| Condition | Cohort | Seed | Joint | Forgetting | B60 | Task A pre | Task A post |
|---|---|---:|---:|---:|---:|---:|---:|
| P2 AdEx | paired_5 | 2841 | 0.9125 | +0.1250 | 0.9500 | 1.0000 | 0.8750 |
| P2 AdEx | paired_5 | 2842 | 0.9500 | +0.0000 | 0.9250 | 0.9750 | 0.9750 |
| P2 AdEx | paired_5 | 2843 | 0.9125 | +0.0750 | 0.9250 | 0.9750 | 0.9000 |
| P2 AdEx | paired_5 | 2844 | 0.9250 | +0.0750 | 0.9250 | 1.0000 | 0.9250 |
| P2 AdEx | paired_5 | 2845 | 0.9125 | +0.1000 | 0.9750 | 0.9500 | 0.8500 |
| P2 AdEx | fresh_10 | 2861 | 0.8875 | +0.0000 | 0.8750 | 0.9000 | 0.9000 |
| P2 AdEx | fresh_10 | 2862 | 0.9500 | +0.0250 | 1.0000 | 0.9250 | 0.9000 |
| P2 AdEx | fresh_10 | 2863 | 0.9125 | +0.0250 | 0.8750 | 0.9750 | 0.9500 |
| P2 AdEx | fresh_10 | 2864 | 0.9500 | +0.0250 | 0.9750 | 0.9500 | 0.9250 |
| P2 AdEx | fresh_10 | 2865 | 0.9625 | +0.0250 | 0.9750 | 0.9750 | 0.9500 |
| P2 AdEx | fresh_10 | 2866 | 0.9250 | -0.0250 | 0.9000 | 0.9250 | 0.9500 |
| P2 AdEx | fresh_10 | 2867 | 0.9125 | -0.0250 | 0.8750 | 0.9250 | 0.9500 |
| P2 AdEx | fresh_10 | 2868 | 0.8875 | +0.0250 | 0.9000 | 0.9000 | 0.8750 |
| P2 AdEx | fresh_10 | 2869 | 0.9375 | -0.0250 | 0.9750 | 0.8750 | 0.9000 |
| P2 AdEx | fresh_10 | 2870 | 0.9750 | +0.0000 | 0.9750 | 0.9750 | 0.9750 |
| P2 minimal_na | paired_5 | 2841 | 0.8750 | +0.0250 | 0.9500 | 0.8250 | 0.8000 |
| P2 minimal_na | paired_5 | 2842 | 0.9125 | +0.0250 | 0.9000 | 0.9500 | 0.9250 |
| P2 minimal_na | paired_5 | 2843 | 0.9000 | +0.0250 | 0.9250 | 0.9000 | 0.8750 |
| P2 minimal_na | paired_5 | 2844 | 0.9625 | +0.0000 | 0.9250 | 1.0000 | 1.0000 |
| P2 minimal_na | paired_5 | 2845 | 0.9375 | +0.0250 | 0.9750 | 0.9250 | 0.9000 |
| P2 minimal_na | fresh_10 | 2861 | 0.9375 | -0.0750 | 0.9000 | 0.9000 | 0.9750 |
| P2 minimal_na | fresh_10 | 2862 | 0.9375 | +0.0250 | 0.9750 | 0.9250 | 0.9000 |
| P2 minimal_na | fresh_10 | 2863 | 0.9250 | +0.0250 | 0.8750 | 1.0000 | 0.9750 |
| P2 minimal_na | fresh_10 | 2864 | 0.9500 | +0.0500 | 1.0000 | 0.9500 | 0.9000 |
| P2 minimal_na | fresh_10 | 2865 | 0.9875 | -0.1250 | 0.9750 | 0.8750 | 1.0000 |
| P2 minimal_na | fresh_10 | 2866 | 0.9250 | -0.0250 | 0.9000 | 0.9250 | 0.9500 |
| P2 minimal_na | fresh_10 | 2867 | 0.9125 | -0.1000 | 0.8750 | 0.8500 | 0.9500 |
| P2 minimal_na | fresh_10 | 2868 | 0.9250 | +0.0500 | 0.9000 | 1.0000 | 0.9500 |
| P2 minimal_na | fresh_10 | 2869 | 0.9000 | +0.1000 | 0.9250 | 0.9750 | 0.8750 |
| P2 minimal_na | fresh_10 | 2870 | 0.9750 | -0.0250 | 0.9750 | 0.9500 | 0.9750 |

### 10.1 Two-sample comparison and cohort-size sensitivity

| Condition | Metric | Paired-5 minus fresh-10 [bootstrap 95% CI] | Welch p | Permutation p |
|---|---|---:|---:|---:|
| P2 AdEx | Joint | -0.0075 [-0.0287, +0.0150] | 0.5431 | 0.7100 |
| P2 AdEx | Forgetting | +0.0700 [+0.0275, +0.1050] | 0.0251 | 0.0028 |
| P2 AdEx | B60 | +0.0075 [-0.0275, +0.0425] | 0.7009 | 0.8800 |
| P2 minimal_na | Joint | -0.0200 [-0.0513, +0.0112] | 0.2887 | 0.2613 |
| P2 minimal_na | Forgetting | +0.0300 [-0.0125, +0.0750] | 0.2324 | 0.4432 |
| P2 minimal_na | B60 | +0.0050 [-0.0300, +0.0400] | 0.8023 | 0.8670 |

| Condition | Separate flip analysis | Draws | 5-seed pass rate | 10-seed pass rate | Verdict disagreement between 5 and 10 |
|---|---|---:|---:|---:|---:|
| P2 AdEx | Bootstrap with replacement | 20000 | 30.6% | 28.4% | 41.8% |
| P2 AdEx | Subsample without replacement | 20000 | 30.9% | 25.0% | 55.9% |
| P2 minimal_na | Bootstrap with replacement | 20000 | 53.8% | 55.6% | 49.1% |
| P2 minimal_na | Subsample without replacement | 20000 | 55.5% | 60.1% | 83.3% |

The P2 uncertainty script uses seed 20261231. These flip-analysis rates come from its separate resampling procedure and differ slightly from the resampling runs in section 9.

For AdEx, paired-5 forgetting was concentrated in seeds 2841 (0.125), 2845 (0.100), 2843 (0.075) and 2844 (0.075); no seed in fresh-10 exceeded 0.025 forgetting for AdEx. All seeds remain included.

---

## 11. 5C.9 gate measurements on fresh development seeds (thresholds unchanged)

These are development-only measurements. Gate 2 (low-budget transfer), Gate 3 dAULC, Gate 4 (routing controls) and Gate 6 were not fully rerun in 5C.9; their baseline results remain as recorded in section 5.

| Cohort | Condition | Joint | Forgetting | Task B online | Oracle minus inferred Task B | Existing criterion applied |
|---|---|---:|---:|---:|---:|---|
| primary | P2 AdEx | 0.9350 | +0.0425 | 0.9550 | -0.0025 | Gate 1 fail: forgetting |
| primary | P2 minimal_na | 0.9350 | +0.0250 | 0.9375 | +0.0000 | Gate 1 pass |
| primary | P3 AdEx | 0.7425 | -0.0500 | 0.8800 | -0.0100 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |
| primary | P3 minimal_na | 0.8887 | +0.0275 | 0.9375 | -0.0275 | Task B component of Gate 3 meets 0.920; full Gate 3 not scored |
| primary | P3-H AdEx | 0.6112 | -0.0325 | 0.6225 | +0.0050 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |
| primary | P3-H minimal_na | 0.7575 | -0.0025 | 0.7400 | +0.0050 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |
| replication | P2 AdEx | 0.9075 | +0.0300 | 0.9250 | -0.0075 | Gate 1 fail: joint score |
| replication | P2 minimal_na | 0.9100 | -0.0300 | 0.9025 | -0.0025 | Gate 1 fail: joint score |
| replication | P3 AdEx | 0.8225 | -0.0700 | 0.8350 | +0.0225 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |
| replication | P3 minimal_na | 0.8912 | +0.0175 | 0.8975 | -0.0225 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |
| replication | P3-H AdEx | 0.6563 | -0.0025 | 0.7350 | -0.0075 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |
| replication | P3-H minimal_na | 0.7737 | -0.0000 | 0.7675 | -0.0125 | Task B component of Gate 3 below 0.920; full Gate 3 not scored |

Gate 1 outcomes on these fresh cohorts add evidence that retention is not robust across seed cohorts. More development seeds remain a recommendation only; none were added.

---

## 12. Nonlinear coding check and negative or inconsistent findings

RBF-kernel Ridge decoders, fitted on Task B training trials only:

| Cohort | Condition | Count only | Timing only | Count + timing | Population readout features |
|---|---|---:|---:|---:|---:|
| primary | P2 AdEx | 0.9425 | 0.9400 | 0.9325 | 0.9475 |
| primary | P2 minimal_na | 0.8475 | 0.9200 | 0.9150 | 0.9325 |
| primary | P3 AdEx | 0.6475 | 0.6425 | 0.6500 | 0.9525 |
| primary | P3 minimal_na | 0.5625 | 0.8000 | 0.7850 | 0.9550 |
| primary | P3-H AdEx | 0.5900 | 0.6125 | 0.5925 | 0.7075 |
| primary | P3-H minimal_na | 0.5150 | 0.7350 | 0.7275 | 0.7775 |
| replication | P2 AdEx | 0.9400 | 0.9275 | 0.9275 | 0.9500 |
| replication | P2 minimal_na | 0.8125 | 0.9150 | 0.9150 | 0.9225 |
| replication | P3 AdEx | 0.6250 | 0.6200 | 0.6200 | 0.9250 |
| replication | P3 minimal_na | 0.5575 | 0.8450 | 0.8350 | 0.9525 |
| replication | P3-H AdEx | 0.6325 | 0.6500 | 0.6375 | 0.7600 |
| replication | P3-H minimal_na | 0.5575 | 0.7375 | 0.7050 | 0.7525 |

Shift and unseen-combination probes where the diagnostic decoder did not exceed the online readout:

| Cohort | Condition | Probe | Online | Diagnostic |
|---|---|---|---:|---:|
| primary | P2 AdEx | shift_timing_noise_b | 0.7300 | 0.6800 |
| primary | P2 AdEx | unseen_combo_03_12 | 0.5450 | 0.4500 |
| primary | P2 AdEx | unseen_consistent_single | 0.9350 | 0.9250 |
| primary | P2 minimal_na | unseen_combo_03_12 | 0.5300 | 0.4800 |
| primary | P2 minimal_na | unseen_consistent_single | 0.9350 | 0.9200 |
| primary | P3 AdEx | shift_timing_noise_b | 0.6700 | 0.6600 |
| primary | P3-H AdEx | unseen_aux_swap_order | 0.4450 | 0.3550 |
| replication | P2 AdEx | shift_timing_noise_b | 0.7250 | 0.6700 |
| replication | P2 AdEx | unseen_combo_03_12 | 0.5650 | 0.5450 |
| replication | P2 AdEx | unseen_consistent_single | 0.9450 | 0.9300 |
| replication | P2 minimal_na | shift_timing_noise_b | 0.6950 | 0.6600 |
| replication | P2 minimal_na | unseen_combo_03_12 | 0.4900 | 0.4500 |
| replication | P3 AdEx | unseen_aux_swap_order | 0.4250 | 0.3700 |
| replication | P3-H AdEx | unseen_aux_swap_order | 0.4450 | 0.3150 |

- P2 Gate 1 fails on fresh 5C.9 seeds for primary AdEx (forgetting) and for replication AdEx and minimal_na (joint score). See section 11.
- The dendrite-to-soma-to-AIS drop persists as a separate finding. Readout features include pre-AIS dendritic voltages, so higher decodability at the readout does not mean the AIS preserved the information.
- P3 and P3-H Task B spike-count decoding remains weak. Silent trials were not forced to fire.
- The targeted capture reused the same seeds and matched the original WP1 outputs; see section 0.3. It is a reproduction of the same data, not an independent replication.
- Development experiments only. No recommendation here is an implemented intervention, a release, or a merge.

**Ledger decision: Refine.** Keep the corrected core baseline frozen and wait for Damian's review of the complete results before choosing an intervention.


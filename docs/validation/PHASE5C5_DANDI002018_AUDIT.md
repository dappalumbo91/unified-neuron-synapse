# Phase 5C.5 WP4 — DANDI:002018 audit

**Date:** 2026-12-30 (America/Indianapolis). Research only; repository not modified.

## Access and license (DANDI API, checked this session)

- Dandiset: DANDI:002018, "Human Neocortical Glutamatergic Neurons Revealed Through Multimodal Profiling" (Allen Institute; contact Lee, Brian).
- Access: `dandi:OpenAccess`; embargo status OPEN. No authentication needed.
- License: **CC-BY-4.0**. Redistribution is permitted with attribution, but see the project rule below: raw human recordings must not be committed or uploaded to GitHub/HF.
- Published version: **0.261117.2218**, DOI 10.48324/dandi.002018/0.261117.2218, published 2026-11-17.
- Assets: **163 NWB files**, total **6,044,957,520 bytes** (about 6.04 GB).
- Subjects listed in assetsSummary: **59**. Distinct `sub-` folders counted from the asset list: 59.
- File size range: 12,866,982 to 113,816,620 bytes; median about 32.1 MB.
- assetsSummary lists CurrentClampSeries, CurrentClampStimulusSeries, VoltageClampSeries, VoltageClampStimulusSeries, ProcessingModule. So the dataset includes both current-clamp and voltage-clamp recordings.
- Species: Homo sapiens. Keywords: human, patch-seq, multimodal, neocortex, glutamatergic neurons.

## Not yet verified (files not opened)

No NWB file was downloaded in this session. Therefore the following are **unavailable** and must be filled by opening files:
- NWB structure (groups, sweep tables, subject metadata fields such as donor, layer, transcriptomic type).
- Sweep and stimulus types actually present per file (e.g. long square, ramp, short square), and sweep counts.
- Sampling rates.
- Whether waveform-level measures can be computed: AP onset rapidness, threshold, dV/dt phase plots, rheobase, f–I curves. These are computable only if current-clamp voltage and stimulus traces are stored at adequate sampling rate; that is plausible from the series types but unverified.

## Disk space on the box

- `/workspace` (/dev/vdb): 16 GB free, **below the 20 GB keep-free margin**. Do not download there.
- `/` (/dev/vdc): 122 GB free. A small sample (a few files, well under 1 GB) could go under e.g. `/tmp/uan5c5/dandi_sample` while keeping more than 20 GB free. Not done before the step limit.

## Existing cohort and partitions

- Project cohort: 259 acute human L2/3 IT cells across 67 donors (Gate 4 of the crosswalk).
- Donor-grouped split: 55 training donors (207 cells) and 12 held-out donors (52 cells). The 12 held-out donors were evaluated once at 2026-12-28T04:36:35Z (Gate A report), so they are **diagnostic**, not untouched.
- **The existing diagnostic donors must not be relabeled as an untouched confirmation cohort.** Any waveform-level analysis on them is diagnostic.
- Donor count differs between DANDI metadata (59 subjects) and the cohort (67 donors); the mapping between DANDI subjects and cohort donors was not checked and needs to be established before any file selection.
- Current correspondence is feature-level; voltage-trace RMSE is recorded as `not_measured_no_local_nwb`.

## Preservation rule

Raw human recordings must never be committed or uploaded to GitHub or Hugging Face. Reference them by DANDI ID, version and checksum (DANDI asset metadata / SHA-256 computed after download).

## Full download: Damian's home PC

The full ~6.04 GB download should go to Damian's home PC, not the box. Suggested PowerShell 7 commands (quoted paths):

```powershell
$target = "<repo-root>/data\raw\dandi_002018"
New-Item -ItemType Directory -Force -Path $target | Out-Null
python -m pip install "dandi>=0.60"
dandi download "https://dandiarchive.org/dandiset/002018/0.261117.2218" -o "$target"
Get-ChildItem -Path $target -Recurse -Filter *.nwb | Get-FileHash -Algorithm SHA256 | Export-Csv -Path "$target\sha256_manifest.csv" -NoTypeInformation
```

Check free space on I: first (needs more than 6.1 GB plus margin). Add `data/raw/` to the repository's ignore rules only if Damian approves that change.

## Status

Metadata, access and license audit complete. Sample download, checksum verification, and NWB structure/sweep/sampling inspection remain to be done.


---

## Follow-up update (2026-12-30): sample download and inspection

### Sample files
Three files were downloaded to /home/box/uan_5c5_data/sample/, outside /workspace. The SHA-256 of each file matches the DANDI dandi:sha2-256 digest.

| File | Bytes | SHA-256 | DANDI asset |
|---|---|---|---|
| sub-1139714863/sub-1139714863_ses-1139736706_icephys.nwb | 12,866,982 | 34f644a65d47a99c397ddfaa92259cb9fae2fcf8fd509aaaa8a4221e5198b591 | 5748f498-5848-4c2f-9cf3-08bf16f68603 |
| sub-592433014/sub-592433014_ses-592479431_icephys.nwb | 14,037,275 | 2ac749321abe5632951021a98394bd33c37b1899c1d145d29af05ae0f650f9c0 | f4a454c8-8cf8-499e-b5ed-94877bac8e8d |
| sub-569800644/sub-569800644_ses-569864598_icephys.nwb | 16,733,361 | a8644e0e306a3f2163a10be6db3ecacd1b91c706053add8f213df3f1007a10cf | 9a504f99-2c82-4e24-bd17-0d834953c6ca |

These raw files stay local and must not be committed or uploaded. They are referenced here by DANDI:002018 version 0.261117.2218 and by checksum.

### NWB structure (pynwb 4.3.0 / h5py 3.16.0)
The files are Allen MIES NWB files using the ndx-mies extension. The root groups are acquisition, stimulus/presentation, general (subject, stimsets, intracellular_ephys/sweep_table, labnotebook, electrode_0) and processing/spikes. The sweep table links each acquisition series to its stimulus series by sweep_number. Stimulus is stored in amperes with conversion 1e-12, and voltage in volts with conversion 0.001. session_description is PLACEHOLDER. The NWB subject fields hold sex and age but no donor name.

### Protocols and sampling
- ses-1139736706: F, about 64 y. 44 current-clamp and 6 voltage-clamp sweeps. Current-clamp protocols: X1PS_SubThresh 5, X2LP_Search 3, X3LP_Rheo 6, X4PS_SupraThresh 10, X5SP_Search 10, X6SP_Rheo 4, X7Ramp 6. Current clamp at 50 kHz; some voltage-clamp test pulses at 200 kHz. This is the patch-seq stimset family.
- ses-569864598: M, about 61 y. 39 current-clamp and 13 voltage-clamp sweeps. Current-clamp protocols: C1LSCOARSE150216 16, C1LSCOARSEMICRO 5, C1LSFINEST150112 4, C1LSFINESTMICRO 4, C1RP25PR1S141203 ramp 1, C1SSCOARSE 6, C1SSFINEST 3. Mostly 50 kHz; 8 voltage-clamp RNA-extraction sweeps at 3,125 Hz.
- ses-592479431: F, about 27 y. 23 current-clamp and 5 voltage-clamp sweeps, all at 50 kHz. Current-clamp protocols: C1LSCOARSEMICRO 5, C1LSFINESTMICRO 1, C1RP25PR1S ramp 1, C1SSCOARSE 4, C1SSFINEST 3, C1LSCOARSE150216 9.

### Waveform measures
AP threshold, onset rapidness, dV/dt phase plots, rheobase and f–I curves can all be computed. The files have current-clamp long-square steps, including rheobase searches, and ramp sweeps, with voltage and stimulus paired at 50 kHz.

**SAMPLE AUDIT ONLY. This is not a model fit and not a cohort statistic.** Cell: sub-592433014 ses-592479431.
- Long-square f–I: −110 to −30 pA gave 0 spikes. 30 pA gave 1 spike (sweep 9) and 5 spikes (sweep 25). 50 pA gave 6 spikes (sweep 8) and 12 spikes (sweep 26).
- Rheobase estimate: 30.0 pA (sweep 9, C1LSFINESTMICRO).
- First spike at rheobase: baseline −63.094 mV, threshold −41.406 mV, peak 30.656 mV, half-width 0.76 ms, max dV/dt 292.97 mV/ms, onset rapidness 43.75 ms⁻¹, latency 206.28 ms.
- Definitions: threshold is the voltage where dV/dt first reaches 10 mV/ms. Onset rapidness is the slope of the dV/dt-vs-V phase plot at that crossing, unsmoothed. No liquid-junction correction was applied.
- Caveat: sweeps 7, 23 and 24 were detected as 0.01 s steps, probably brief pulses, so step detection needs checking before any cohort run.
- Caveat: the nearest-metadata match for this cell is L5 IT, not L2/3 IT (see mapping below).

### DANDI subjects vs cohort donors (59 vs 67)
- DANDI:002018 has 163 NWB files from 59 subjects. The project cohort has 259 acute L2/3 IT cells from 67 donors; this count was recomputed from the Dalley 2026 metadata and features.
- No column in the Dalley metadata contains the DANDI subject or session IDs exactly, and the NWB files carry no donor name.
- Hypothesis, not confirmed: the DANDI session ID sits close to a Dalley cell_id. The median nearest distance is 26 and the minimum is 12. The nearest cells of the 59 subjects fall on 59 distinct donor_names. Age and sex agree for all three downloaded files: ses-1139736706 matches cell 1139736719 (donor H21.03.317, acute, L2/3 IT, 64, F); ses-592479431 matches cell 592479487 (H17.03.007, acute, L5 IT, 27, F); ses-569864598 matches cell 569864798 (H17.03.002, acute, L5 IT, 61, M).
- Against that hypothesis, two nearest cell_ids are each shared by two sessions, so the mapping is not one-to-one.
- Under the nearest-cell hypothesis, the 163 sessions span subclasses: L5 IT 55, L2/3 IT 27, L5/6 NP 20, L4 IT 19, L6 IT Car3 16, L6 IT 12, L6 CT 11, L6b 3. By paradigm: acute 106, culture 57. Only 15 sessions have a nearest cell inside the 259-cell cohort, and those come from 10 donors. Of the 67 cohort donors, 21 appear among the 59 nearest donors and 46 do not.
- Interpretation: DANDI:002018 looks like a broader set of cells (several layers, acute and culture) rather than the 259-cell acute L2/3 IT cohort. The 59 subjects are not simply a subset of the 67 cohort donors. This rests on the inferred ID offset.
- Still unknown: an authoritative crosswalk from DANDI subject/session to Dalley cell_id and donor_name. It should come from Allen or DANDI provenance or from the project's own cohort manifest. Until then, no DANDI file should be assigned to a training or diagnostic donor.
- The diagnostic donors remain diagnostic and are not an untouched confirmation cohort.

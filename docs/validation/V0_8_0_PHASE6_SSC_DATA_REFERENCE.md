# v0.8.0 Phase 6 — Spiking Speech Commands (SSC) Dataset Reference

Third-party data is **not committed** to this repository. This reference records full provenance, license, download steps, and verified checksums for reproducibility, in the same form as the SHD reference (V0_8_0_PHASE6_SHD_DATA_REFERENCE.md).

## Source & License

- **Dataset:** Spiking Speech Commands (SSC) v1.0, derived from Google Speech Commands v0.02.
- **Authors / Citation:** Cramer B, Stradmann Y, Schemmel J, Zenke F (2022). *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks*. IEEE Transactions on Neural Networks and Learning Systems, 33(7):2744–2757. DOI: 10.1109/TNNLS.2020.3044364 (arXiv: 1910.07407).
- **Host URL:** https://zenkelab.org/datasets/ssc/ (official Zenke Lab host, no login required; downloaded 2027-01-01).
- **License:** Creative Commons Attribution 4.0 International (CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/), per dataset README.md (same license family as SHD).
- **Cochlear conversion model:** 700-channel hydrodynamic basilar-membrane model + hair-cell transmitter-pool model + bushy-cell phase-locking layer (https://github.com/electronicvisions/lauscher), identical to SHD.

## Verified Files & Checksums

| File | URL | Bytes | Published MD5 (verified match) | Computed SHA-256 |
|---|---|---:|---|---|
| ssc_train.h5.gz | https://zenkelab.org/datasets/ssc/ssc_train.h5.gz | 1,189,043,998 | cc61f72a5a5b6d564a3cfdbc75dadcc5 | b07dbebedb561e1c6f890c0adb1474afdad0e22c3227be099e6242aa55cffd5d |
| ssc_valid.h5.gz | https://zenkelab.org/datasets/ssc/ssc_valid.h5.gz | 155,548,348 | 555645b13e15fe270fbfe39cb763f805 | 4a49cd5c3e266e7765978699b0813f06e22c32b699eca126a2a0d3d292505ecc |
| ssc_test.h5.gz | https://zenkelab.org/datasets/ssc/ssc_test.h5.gz | 323,314,788 | e3cf5aa4524459b8e5141b9b34a9e759 | f795712f005771acc8847d094244c371a99e67700aae6f7eca511d446af529f5 |
| md5sums.txt | https://zenkelab.org/datasets/ssc/md5sums.txt | 301 | — | — |
| README.md | https://zenkelab.org/datasets/ssc/README.md | 4,735 | — | — |

Local decompressed copies (ssc_train.h5 2,652,827,225 bytes; ssc_valid.h5 348,352,908 bytes; ssc_test.h5 725,119,654 bytes) are kept beside the archives and are not committed.

## Download & Verification Steps

    mkdir -p /path/to/external/datasets/ssc
    cd /path/to/external/datasets/ssc
    for f in README.md md5sums.txt ssc_train.h5.gz ssc_valid.h5.gz ssc_test.h5.gz; do
      curl -sSL --fail https://zenkelab.org/datasets/ssc/$f -o $f
    done
    md5sum ssc_train.h5.gz ssc_valid.h5.gz ssc_test.h5.gz
    # Expected:
    #   cc61f72a5a5b6d564a3cfdbc75dadcc5  ssc_train.h5.gz
    #   555645b13e15fe270fbfe39cb763f805  ssc_valid.h5.gz
    #   e3cf5aa4524459b8e5141b9b34a9e759  ssc_test.h5.gz

## Empirical Split Structure (Verified from HDF5)

| Split | Samples | Classes | Speakers | Units range | Spike time range (s) | Spikes/sample mean (min–max) | Per-class count min–max |
|---|---:|---:|---:|---|---|---|---|
| train | 75,466 | 35 | 1,864 | 0–699 | 0.0000–0.9995 | 8,365.7 (204–20,321) | 1,123–2,885 |
| valid | 9,981 | 35 | 256 | 0–699 | 0.0000–0.9995 | 8,310.0 (490–18,676) | 128–406 |
| test | 20,382 | 35 | 498 | 0–699 | 0.0000–0.9995 | 8,468.6 (177–20,080) | 287–817 |

- Total samples: 105,829. Total distinct speakers: 2,618. Speaker overlap between every pair of splits: **0** (speaker-disjoint splits).
- HDF5 layout matches SHD: spikes/times, spikes/units, labels (uint16, 0–34), extra/speaker, extra/keys (35 names). SSC has no extra/meta_info.
- **Difference from SHD:** extra/speaker stores 8-character hexadecimal speaker *strings* (dtype |S8, e.g. '004ae714'), not integers. The SHD loader's int64 cast would fail on SSC; the opt-in adapter maps each hex id to a deterministic integer code.
- Class names (extra/keys, label order): zero, one, two, three, four, five, six, seven, eight, nine, off, forward, on, yes, down, house, marvin, visual, up, bird, sheila, stop, left, follow, wow, no, dog, go, happy, bed, tree, learn, backward, cat, right.
- Chance accuracy: 1/35 = 2.857%. The spikes-zeroed check must therefore equal 1/35 on SSC, not the SHD value 5%.
- The README table lists the SSC row as "SCC" (typo in the source README); counts 75466/9981/20382 match the files exactly.
- All spike times are < 1.0 s, so the SHD 1000 ms / 1 ms binning window keeps every event.

## Loader

Opt-in adapter: src/unified_neuron_synapse/experimental/phase6_ssc.py (load_ssc_split, bin_ssc_spikes, bin_ssc_split, make_ssc_v2_config). Binning delegates to the unchanged bin_shd_spikes. Unit tests on synthetic samples: tests/test_phase6_ssc.py.

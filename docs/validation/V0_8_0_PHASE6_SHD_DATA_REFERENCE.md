# v0.8.0 Phase 6 — Spiking Heidelberg Digits (SHD) Dataset Reference

Third-party data is **not committed** to this repository. This reference records full provenance, license, download steps, and verified checksums for reproducibility.

## Source & License

- **Dataset:** Spiking Heidelberg Digits (SHD) v1.0
- **Authors / Citation:** Cramer B, Stradmann Y, Schemmel J, Zenke F (2022). *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks*. IEEE Transactions on Neural Networks and Learning Systems, 33(7):2744–2757. DOI: `10.1109/TNNLS.2020.3044364` (arXiv: `1910.07407`).
- **Host URL:** `https://zenkelab.org/datasets/shd/` (no login required)
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`, https://creativecommons.org/licenses/by/4.0/), per dataset `README.md`.
- **Cochlear conversion model:** 700-channel hydrodynamic basilar-membrane model + hair-cell transmitter-pool model + bushy-cell phase-locking layer (`https://github.com/electronicvisions/lauscher`).

## Verified Files & Checksums

| File | URL | Bytes | Published MD5 (verified) | Computed SHA-256 |
|---|---|---:|---|---|
| `shd_train.h5.gz` | `https://zenkelab.org/datasets/shd/shd_train.h5.gz` | 130,839,480 | `d47c9825dee33347913e8ce0f2be08b0` | `e95bdc00c03c36537ff587d85d14efeee14a01b3846e14a70defc7e8a14e387c` |
| `shd_test.h5.gz` | `https://zenkelab.org/datasets/shd/shd_test.h5.gz` | 38,137,408 | `3062a80ec0c5719404d5b02e166543b1` | `bfd3d30d08a1eab1e9549f1b7f08d36044f38efa260f32241bafdf6e42bd2326` |
| `md5sums.txt` | `https://zenkelab.org/datasets/shd/md5sums.txt` | 250 | — | — |

## Download & Verification Steps

```bash
mkdir -p /path/to/external/datasets/shd
cd /path/to/external/datasets/shd
curl -sSL --fail https://zenkelab.org/datasets/shd/shd_train.h5.gz -o shd_train.h5.gz
curl -sSL --fail https://zenkelab.org/datasets/shd/shd_test.h5.gz -o shd_test.h5.gz
curl -sSL --fail https://zenkelab.org/datasets/shd/md5sums.txt -o md5sums.txt
md5sum shd_train.h5.gz shd_test.h5.gz
# Expected:
#   d47c9825dee33347913e8ce0f2be08b0  shd_train.h5.gz
#   3062a80ec0c5719404d5b02e166543b1  shd_test.h5.gz
```

Then pass `--data-dir /path/to/external/datasets/shd` to `scripts/run_v080_phase6_shd.py`.

## Empirical Split Structure (Verified from HDF5)

- **Train:** 8,156 samples, 20 classes (English 0–9, German 0–9), 10 speakers (`0, 1, 2, 3, 6, 7, 8, 9, 10, 11`), 393–421 samples/class.
- **Test:** 2,264 samples, 20 classes, 12 speakers. Speakers `4` (900 samples) and `5` (940 samples) appear exclusively in test (1,840 unseen-speaker samples = 81.3%); remaining 424 samples are ~5% held-out utterances from the 10 training speakers.
- **Recommended speaker-independent validation split:** Hold out training speakers `3` (722 samples) and `6` (447 samples) = 1,169 validation samples (14.3% of train), leaving 6,987 training samples across 8 speakers.

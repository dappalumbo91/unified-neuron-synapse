"""Opt-in Spiking Speech Commands (SSC) loader/adapter for Phase 6 SHD v2 (CPU float64).

SSC v1.0 (Cramer, Stradmann, Schemmel & Zenke 2022, IEEE TNNLS, DOI 10.1109/TNNLS.2020.3044364)
shares the SHD HDF5 layout (spikes/times, spikes/units, labels, extra/speaker, extra/keys) with
two differences handled here:

  * 35 classes (labels 0-34) instead of 20.
  * extra/speaker holds 8-character hexadecimal speaker strings (e.g. '004ae714'),
    whereas SHD stores integer speaker ids. Speakers are mapped to deterministic integer codes
    (hex value) so the existing v2 unseen-speaker metric works unchanged.

Binning reuses bin_shd_spikes unchanged (same 700 channels, 1 ms bins, 1000 ms window).
Nothing in this module changes SHD loading or any SHD behaviour; it is imported only when a
caller explicitly asks for SSC. Raw SSC files are never committed.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .phase6_shd import SHDSample, bin_shd_spikes
from .phase6_shd_v2 import Phase6SHDV2Config

SSC_NUM_CHANNELS = 700
SSC_NUM_CLASSES = 35
SSC_CHANCE_ACCURACY = 1.0 / SSC_NUM_CLASSES
SSC_PUBLISHED_MD5: Dict[str, str] = {
    "ssc_train.h5.gz": "cc61f72a5a5b6d564a3cfdbc75dadcc5",
    "ssc_valid.h5.gz": "555645b13e15fe270fbfe39cb763f805",
    "ssc_test.h5.gz": "e3cf5aa4524459b8e5141b9b34a9e759",
}


@dataclass
class SSCSample:
    """Single SSC utterance: raw spike events, class label, and speaker identity."""

    times_s: np.ndarray  # float64 seconds
    units: np.ndarray  # int32 channel index in [0, 699]
    label: int  # 0..34
    speaker_id: str  # original hexadecimal speaker string
    speaker: int  # deterministic integer code derived from speaker_id


def ssc_speaker_to_code(speaker_id: Any) -> int:
    """Map an SSC speaker id to a deterministic non-negative int (stable across splits/runs)."""
    if isinstance(speaker_id, bytes):
        speaker_id = speaker_id.decode("utf-8")
    if isinstance(speaker_id, (int, np.integer)):
        return int(speaker_id)
    s = str(speaker_id).strip()
    try:
        return int(s, 16)
    except ValueError:
        return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:12], 16)


def _decode_speaker(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return str(x)


def _read_ssc_arrays(path: Path) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, List[str], List[str]]:
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        times = [np.asarray(t) for t in data["times"]]
        units = [np.asarray(u) for u in data["units"]]
        labels = np.asarray(data["labels"], dtype=np.int64)
        speakers = [_decode_speaker(s) for s in data["speakers"]]
        keys = [_decode_speaker(k) for k in data["keys"]] if "keys" in data else []
        return times, units, labels, speakers, keys

    try:
        import h5py  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("h5py is required to read SSC .h5/.h5.gz files (pip install h5py).") from exc

    tmp_h5: Optional[Path] = None
    h5_path = path
    if path.suffix == ".gz":
        uncompressed = path.with_suffix("")
        if uncompressed.exists():
            h5_path = uncompressed
        else:
            fd, tmp_name = tempfile.mkstemp(suffix=".h5")
            tmp_h5 = Path(tmp_name)
            with gzip.open(path, "rb") as src, open(fd, "wb") as dst:
                shutil.copyfileobj(src, dst)
            h5_path = tmp_h5
    try:
        with h5py.File(h5_path, "r") as f:
            labels = np.asarray(f["labels"], dtype=np.int64)
            n = len(labels)
            times = [np.asarray(f["spikes/times"][i]) for i in range(n)]
            units = [np.asarray(f["spikes/units"][i]) for i in range(n)]
            speakers = [_decode_speaker(s) for s in f["extra/speaker"][:]]
            keys = [_decode_speaker(k) for k in f["extra/keys"][:]] if "extra/keys" in f else []
    finally:
        if tmp_h5 is not None and tmp_h5.exists():
            tmp_h5.unlink()
    return times, units, labels, speakers, keys


def load_ssc_split(
    path: Path,
    max_samples: Optional[int] = None,
    seed: Optional[int] = None,
) -> List[SSCSample]:
    """Load an SSC split (.h5, .h5.gz, or .npz) with the same stratified subsampling as SHD."""
    times, units, labels, speakers, _keys = _read_ssc_arrays(Path(path))
    samples = [
        SSCSample(
            times_s=np.asarray(times[i], dtype=np.float64),
            units=np.asarray(units[i], dtype=np.int32),
            label=int(labels[i]),
            speaker_id=speakers[i],
            speaker=ssc_speaker_to_code(speakers[i]),
        )
        for i in range(len(labels))
    ]
    if max_samples is not None and max_samples < len(samples):
        rng = np.random.default_rng(0 if seed is None else int(seed))
        by_cls: Dict[int, List[int]] = {}
        for idx, s in enumerate(samples):
            by_cls.setdefault(s.label, []).append(idx)
        chosen: List[int] = []
        classes = sorted(by_cls.keys())
        per_cls = max(1, max_samples // max(1, len(classes)))
        for c in classes:
            idxs = by_cls[c]
            rng.shuffle(idxs)
            chosen.extend(idxs[:per_cls])
        if len(chosen) < max_samples:
            rem = list(set(range(len(samples))) - set(chosen))
            rng.shuffle(rem)
            chosen.extend(rem[: max_samples - len(chosen)])
        chosen = chosen[:max_samples]
        rng.shuffle(chosen)
        samples = [samples[i] for i in chosen]
    return samples


def ssc_sample_as_shd(sample: SSCSample) -> SHDSample:
    """Adapt an SSC sample to the SHDSample container used by the shared binning function."""
    return SHDSample(
        times_s=sample.times_s,
        units=sample.units,
        label=int(sample.label),
        speaker=int(sample.speaker),
    )


def bin_ssc_spikes(
    sample: SSCSample,
    duration_ms: float = 1000.0,
    dt_ms: float = 1.0,
    num_channels: int = SSC_NUM_CHANNELS,
    raw_channels: int = SSC_NUM_CHANNELS,
) -> Tuple[np.ndarray, int]:
    """Bin SSC spikes with exactly the SHD v2 binning (delegates to bin_shd_spikes)."""
    return bin_shd_spikes(
        ssc_sample_as_shd(sample),
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        num_channels=num_channels,
        raw_channels=raw_channels,
    )


def bin_ssc_split(
    samples: Sequence[SSCSample],
    duration_ms: float = 1000.0,
    dt_ms: float = 1.0,
    dtype: Any = np.uint8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X[n, T, 700], y[n], speakers[n]) ready for train_eval_shd_v2."""
    X = np.stack(
        [bin_ssc_spikes(s, duration_ms=duration_ms, dt_ms=dt_ms)[0] for s in samples], axis=0
    ).astype(dtype)
    y = np.array([s.label for s in samples], dtype=np.int64)
    spk = np.array([s.speaker for s in samples], dtype=np.int64)
    return X, y, spk


def make_ssc_v2_config(base: Optional[Phase6SHDV2Config] = None, **overrides: Any) -> Phase6SHDV2Config:
    """Return a v2 config for SSC: 700 input channels and 35 output classes (opt-in)."""
    cfg = base if base is not None else Phase6SHDV2Config()
    return replace(
        cfg,
        num_input_channels=SSC_NUM_CHANNELS,
        raw_input_channels=SSC_NUM_CHANNELS,
        num_classes=SSC_NUM_CLASSES,
        **overrides,
    )

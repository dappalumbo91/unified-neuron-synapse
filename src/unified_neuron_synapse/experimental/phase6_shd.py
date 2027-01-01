"""v0.8.0 Phase 6 (Stage 1) — Opt-in SHD Real-Speech Experimental Module.

Opt-in experimental module for scaling the Unified Neuron-Synapse Architecture (UAN)
from 4-channel synthetic Phase 5 tasks to 700-channel Spiking Heidelberg Digits (SHD)
cochlear-model speech spikes without modifying any v0.7.2 or Phase 5 defaults.

Implements the preregistered hypotheses in docs/validation/V0_8_0_PHASE6_SHD_HYPOTHESES.md:
- Direct 700-channel cochlear spike intake (no tokenizer), with optional tonotopic pooling
  and time-shuffled spike controls for ablations.
- Scaled multi-compartment UAN population (K area-conserved dendrites -> soma -> AIS) in
  verified float64 (CPU or CUDA), supporting both AdEx and minimal_na AIS modes,
  once-normalized AMPA conductance (g_bar / fan_in), Tsodyks-Markram STP, optional NMDA,
  and three-factor STDP eligibility updates.
- Multi-class online readout over training-only EMA-centered & scaled temporal features,
  with explicit parameter accounting separating synaptic and readout parameters.
- Parameter-matched LSTM and small Transformer baselines plus linear spike-count and
  linear binned-timing baselines (readout parameters always counted).
- Phase 5C.9-compatible 9-stage train-only Ridge tracing, three-decoder shift attribution
  (frozen/refit/online, frozen vs live normalization), and Holm-Bonferroni correction.
"""
from __future__ import annotations

import gzip
import hashlib
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from unified_neuron_synapse.compartments.nonlinearities import nmda_mg_block
from unified_neuron_synapse.config import SpikeMode
from unified_neuron_synapse.neuron.unified_neuron import (
    _minimal_na_kv_kinetics,
    _minimal_na_nav_kinetics,
)
from unified_neuron_synapse.precision import PrecisionPolicy, PrecisionPolicyError

SHD_NUM_CHANNELS = 700
SHD_NUM_CLASSES = 20
SHD_DEFAULT_VAL_SPEAKERS: Tuple[int, ...] = (3, 6)
SHD_UNSEEN_TEST_SPEAKERS: Tuple[int, ...] = (4, 5)

SHD_PUBLISHED_MD5: Dict[str, str] = {
    "shd_train.h5.gz": "d47c9825dee33347913e8ce0f2be08b0",
    "shd_test.h5.gz": "3062a80ec0c5719404d5b02e166543b1",
}

LOCKED_CONFIRMATION_SEEDS = frozenset(range(901, 911))
CONSUMED_DEV_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (401, 405),
    (501, 510),
    (601, 605),
    (701, 710),
    (801, 805),
    (811, 815),
    (821, 825),
    (831, 835),
    (2841, 2845),
    (2851, 2890),
    (4101, 4115),
)

STAGE_NAMES: Tuple[str, ...] = (
    "stage1_input_events",
    "stage2_synapse_conductance",
    "stage3_dendritic_voltage",
    "stage4_somatic_voltage",
    "stage5_ais_voltage",
    "stage6_output_spike_count",
    "stage7_output_spike_timing",
    "stage8a_readout_features",
    "stage8b_readout_logits",
)


def validate_phase6_seed(seed: int) -> int:
    """Reject locked confirmation seeds (901-910) and previously consumed seed blocks."""
    s = int(seed)
    if s in LOCKED_CONFIRMATION_SEEDS:
        raise ValueError(f"Seed {s} is in locked confirmation range 901-910.")
    for lo, hi in CONSUMED_DEV_SEED_RANGES:
        if lo <= s <= hi:
            raise ValueError(f"Seed {s} overlaps previously consumed range {lo}-{hi}.")
    return s


def compute_file_hashes(path: Path) -> Dict[str, str]:
    """Compute MD5 and SHA-256 hex digests of a local file."""
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            md5.update(chunk)
            sha.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def verify_shd_md5(path: Path, expected_md5: Optional[str] = None) -> Tuple[bool, str]:
    """Verify MD5 digest of an SHD archive against published Zenke Lab checksums."""
    exp = expected_md5 or SHD_PUBLISHED_MD5.get(path.name)
    got = compute_file_hashes(path)["md5"]
    if exp is None:
        return True, got
    return (got.lower() == exp.lower()), got


@dataclass
class SHDSample:
    """Single SHD utterance as raw spike event lists."""

    times_s: np.ndarray  # float64, seconds
    units: np.ndarray  # int32, channel index in [0, 699]
    label: int
    speaker: int


def load_shd_split(
    path: Path,
    max_samples: Optional[int] = None,
    seed: Optional[int] = None,
) -> List[SHDSample]:
    """Load an SHD split from .h5, .h5.gz, or .npz without requiring h5py at import time."""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        times_arr = data["times"]
        units_arr = data["units"]
        labels = np.asarray(data["labels"], dtype=np.int64)
        speakers = np.asarray(data["speakers"], dtype=np.int64)
        samples = [
            SHDSample(
                times_s=np.asarray(times_arr[i], dtype=np.float64),
                units=np.asarray(units_arr[i], dtype=np.int32),
                label=int(labels[i]),
                speaker=int(speakers[i]),
            )
            for i in range(len(labels))
        ]
    else:
        try:
            import h5py  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "h5py is required to read SHD .h5/.h5.gz files (install via 'pip install h5py')."
            ) from exc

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
                times_ds = f["spikes/times"]
                units_ds = f["spikes/units"]
                labels = np.asarray(f["labels"], dtype=np.int64)
                speakers = np.asarray(f["extra/speaker"], dtype=np.int64)
                n = len(labels)
                samples = [
                    SHDSample(
                        times_s=np.asarray(times_ds[i], dtype=np.float64),
                        units=np.asarray(units_ds[i], dtype=np.int32),
                        label=int(labels[i]),
                        speaker=int(speakers[i]),
                    )
                    for i in range(n)
                ]
        finally:
            if tmp_h5 is not None and tmp_h5.exists():
                tmp_h5.unlink()

    if max_samples is not None and max_samples < len(samples):
        rng = np.random.default_rng(0 if seed is None else int(seed))
        # Stratified subsample by class so all classes remain represented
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


def make_speaker_val_split(
    train_samples: Sequence[SHDSample],
    val_speakers: Sequence[int] = SHD_DEFAULT_VAL_SPEAKERS,
) -> Tuple[List[SHDSample], List[SHDSample]]:
    """Split SHD training utterances into speaker-disjoint train and validation sets."""
    val_set = set(int(s) for s in val_speakers)
    tr = [s for s in train_samples if s.speaker not in val_set]
    va = [s for s in train_samples if s.speaker in val_set]
    return tr, va


def bin_shd_spikes(
    sample: SHDSample,
    duration_ms: float = 1000.0,
    dt_ms: float = 1.0,
    num_channels: int = SHD_NUM_CHANNELS,
    raw_channels: int = SHD_NUM_CHANNELS,
    shuffle_times_rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, int]:
    """Bin raw SHD spike events into [T, num_channels] float64 counts.

    Supports tonotopic pooling when num_channels < raw_channels (e.g. 700 -> 140)
    and an optional time-shuffled control that preserves exact per-channel spike counts.
    Returns (binned_spikes, collision_count).
    """
    n_steps = int(round(duration_ms / dt_ms))
    out = np.zeros((n_steps, num_channels), dtype=np.float64)
    if len(sample.times_s) == 0:
        return out, 0

    t_ms = sample.times_s * 1000.0
    valid = (t_ms >= 0.0) & (t_ms < duration_ms) & (sample.units >= 0) & (sample.units < raw_channels)
    if not np.any(valid):
        return out, 0

    t_idx = np.floor(t_ms[valid] / dt_ms).astype(np.int64)
    t_idx = np.clip(t_idx, 0, n_steps - 1)
    u_idx = sample.units[valid].astype(np.int64)
    if num_channels != raw_channels:
        u_idx = (u_idx * num_channels) // raw_channels
        u_idx = np.clip(u_idx, 0, num_channels - 1)

    if shuffle_times_rng is not None:
        t_idx = shuffle_times_rng.integers(0, n_steps, size=len(t_idx), dtype=np.int64)

    np.add.at(out, (t_idx, u_idx), 1.0)
    collisions = int(np.sum(np.maximum(out - 1.0, 0.0)))
    return out, collisions


def make_synthetic_shd_smoke_dataset(
    seed: int,
    n_train: int = 80,
    n_test: int = 40,
    num_classes: int = 4,
    num_channels: int = 70,
    duration_ms: float = 200.0,
) -> Tuple[List[SHDSample], List[SHDSample]]:
    """Deterministic synthetic cochlear-like temporal dataset for unit tests (no HDF5 needed)."""
    rng = np.random.default_rng(int(seed))
    dur_s = duration_ms / 1000.0
    band_w = max(1, num_channels // num_classes)

    def _make_split(n: int, speakers: Tuple[int, ...]) -> List[SHDSample]:
        out: List[SHDSample] = []
        for i in range(n):
            cls = i % num_classes
            spk = speakers[i % len(speakers)]
            # Class-specific tonotopic band + temporal onset phase
            ch_lo = (cls * band_w) % num_channels
            ch_hi = min(num_channels, ch_lo + band_w)
            t_center = dur_s * (0.2 + 0.6 * (cls / max(1, num_classes - 1)))
            n_sig = 40
            sig_t = np.clip(rng.normal(t_center, 0.025 * dur_s / 0.2, size=n_sig), 0.002, dur_s - 0.002)
            sig_u = rng.integers(ch_lo, max(ch_lo + 1, ch_hi), size=n_sig, dtype=np.int32)
            n_bg = 25
            bg_t = rng.uniform(0.001, dur_s - 0.001, size=n_bg)
            bg_u = rng.integers(0, num_channels, size=n_bg, dtype=np.int32)
            times = np.concatenate([sig_t, bg_t])
            units = np.concatenate([sig_u, bg_u]).astype(np.int32)
            order = np.argsort(times)
            out.append(SHDSample(times_s=times[order], units=units[order], label=cls, speaker=spk))
        return out

    return _make_split(n_train, (0, 1, 2)), _make_split(n_test, (4, 5))


@dataclass
class Phase6SHDConfig:
    """Opt-in Phase 6 SHD UAN configuration (preregistered defaults from Hypotheses H1-H6)."""

    name: str = "Phase6_SHD_UAN_Default"
    num_input_channels: int = SHD_NUM_CHANNELS
    raw_input_channels: int = SHD_NUM_CHANNELS
    num_classes: int = SHD_NUM_CLASSES
    num_neurons: int = 64
    num_dendrites: int = 4
    fan_in_per_dendrite: int = 32
    area_conserved: bool = True
    duration_ms: float = 1000.0
    dt_ms: float = 1.0
    ais_mode: SpikeMode = "minimal_na"
    minimal_na_substeps: int = 4
    adex_substeps: int = 4
    dendritic_mode: Literal["linear", "gidon_dcaap"] = "linear"
    nmda_enabled: bool = False
    g_bar_ampa_total_nS: float = 64.0
    g_bar_nmda_total_nS: float = 8.0
    tau_ampa_decay_ms: float = 6.0
    tau_nmda_decay_ms: float = 60.0
    stp_u_baseline: float = 0.25
    stp_tau_d_ms: float = 200.0
    stp_tau_f_ms: float = 50.0
    eta_stdp: float = 0.005
    stdp_tau_ms: float = 20.0
    w_min: float = 0.05
    w_max: float = 2.0
    readout_windows: int = 4
    readout_mode: Literal["temporal_multiwindow", "spike_count_only"] = "temporal_multiwindow"
    readout_center: bool = True
    readout_scale: bool = True
    readout_ema_alpha: float = 0.02
    lr_readout: float = 0.02
    l2_readout: float = 1e-3
    precision_mode: str = "cpu_float64"
    shuffle_input_times: bool = False
    # Opt-in Phase 6 biologically grounded refinements (default False; existing defaults unchanged)
    ei_inhibition_enabled: bool = False
    ei_inh_ratio: float = 0.85
    ei_tau_gaba_ms: float = 10.0
    ei_delay_ms: float = 2.0
    e_inh_mV: float = -70.0
    homeostatic_gain_enabled: bool = False
    homeostatic_target_spikes: float = 3.0
    homeostatic_eta: float = 0.02
    homeostatic_gain_min: float = 0.2
    homeostatic_gain_max: float = 4.0
    readout_divisive_norm: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Phase6SHDAccounting:
    """Explicit parameter accounting separating synaptic and readout trainable parameters."""

    synaptic_trainable_params: int
    readout_trainable_params: int
    stored_trainable_params: int
    functional_dof: int
    directed_edges: int
    compartments: int
    readout_feat_dim: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


class Phase6SHDNetwork:
    """Vectorized float64 multi-compartment UAN population for SHD real-speech proof of concept."""

    def __init__(self, config: Phase6SHDConfig, seed: int) -> None:
        self.cfg = config
        self.seed = int(seed)

        self.policy = PrecisionPolicy(mode=config.precision_mode)
        if not self.policy.online_learning_allowed:
            raise PrecisionPolicyError(
                "Pure float32 online learning is prohibited in Phase 6 (Decision Q9)."
            )
        if self.policy.mode == "cuda_float64" and not torch.cuda.is_available():
            raise RuntimeError("cuda_float64 requested but CUDA is not available.")

        self.device = torch.device("cuda" if self.policy.mode == "cuda_float64" else "cpu")
        self.dtype = self.policy.state_dtype  # torch.float64

        self.rng = np.random.default_rng(self.seed)
        self.N = int(config.num_neurons)
        self.K = int(config.num_dendrites)
        self.F = min(int(config.fan_in_per_dendrite), int(config.num_input_channels))
        self.C_in = int(config.num_input_channels)
        self.C_out = int(config.num_classes)
        self.W_win = int(config.readout_windows)
        self.n_steps = int(round(config.duration_ms / config.dt_ms))

        # Area-conserved dendritic parameters matching Phase 5 (base K=2: C=35 pF, gL=2 nS, gAx=12 nS)
        scale = (2.0 / self.K) if (config.area_conserved and self.K > 2) else 1.0
        self.c_dend = 35.0 * scale
        self.g_leak_dend = 2.0 * scale
        self.g_ax_dend_soma = 12.0 * scale
        self.c_soma = 120.0
        self.g_leak_soma = 6.0
        self.g_ax_soma_ais = 25.0
        self.c_ais = 20.0
        self.g_leak_ais = 2.0
        self.e_leak = -70.0
        self.e_exc = 0.0

        # AdEx AIS parameters (UAN v1.0 defaults)
        self.v_t_adex = -50.0
        self.delta_t_adex = 2.0
        self.v_peak_adex = 20.0
        self.v_reset_adex = -65.0
        self.tau_w_adex = 80.0
        self.a_adex = 1.0
        self.b_adex = 20.0
        self.t_ref_ms = 2.0

        # minimal_na AIS parameters (Phase 5C.6/5C.7)
        self.g_na_ais = 180.0
        self.e_na = 55.0
        self.g_kv_ais = 45.0
        self.e_k = -80.0
        self.e_inh = float(config.e_inh_mV)
        self.gain_exc = torch.ones((self.N, 1), dtype=self.dtype, device=self.device)
        self.v_detect_mna = -10.0

        # Sparse tonotopic input connectivity: [N, K, F]
        # Each neuron covers a tonotopic center; dendrites span overlapping local + broad cochlear bands
        conn = np.zeros((self.N, self.K, self.F), dtype=np.int64)
        centers = np.linspace(0, self.C_in - 1, self.N)
        for ni in range(self.N):
            c0 = centers[ni]
            for ki in range(self.K):
                # Local tonotopic band (75% of fan-in) + broad spectral context (25%)
                n_loc = max(1, (3 * self.F) // 4)
                n_broad = self.F - n_loc
                band_center = (c0 + (ki - (self.K - 1) / 2.0) * (self.C_in / max(8, self.N))) % self.C_in
                std_ch = max(4.0, self.C_in / 14.0)
                loc_draws = np.round(self.rng.normal(band_center, std_ch, size=n_loc * 3)).astype(np.int64) % self.C_in
                uniq_loc: List[int] = []
                seen = set()
                for ch in loc_draws:
                    ci = int(ch)
                    if ci not in seen:
                        seen.add(ci)
                        uniq_loc.append(ci)
                        if len(uniq_loc) == n_loc:
                            break
                while len(uniq_loc) < n_loc:
                    ci = int(self.rng.integers(0, self.C_in))
                    if ci not in seen:
                        seen.add(ci)
                        uniq_loc.append(ci)
                broad_list: List[int] = []
                while len(broad_list) < n_broad:
                    ci = int(self.rng.integers(0, self.C_in))
                    if ci not in seen:
                        seen.add(ci)
                        broad_list.append(ci)
                conn[ni, ki, :] = np.array(uniq_loc + broad_list, dtype=np.int64)

        self.conn_idx = torch.tensor(conn, dtype=torch.long, device=self.device)  # [N, K, F]
        # Once-normalized conductance per synapse (respects AMPA normalization fix 814c279)
        self.g_bar_ampa_edge = float(config.g_bar_ampa_total_nS) / float(self.F)
        self.g_bar_nmda_edge = (
            float(config.g_bar_nmda_total_nS) / float(self.F) if config.nmda_enabled else 0.0
        )

        # Trainable synaptic weights [N, K, F], initialized around 1.0 with small symmetry breaking
        w_init = np.clip(self.rng.normal(1.0, 0.15, size=(self.N, self.K, self.F)), config.w_min, config.w_max)
        self.w = torch.tensor(w_init, dtype=self.dtype, device=self.device)

        # Multi-class readout parameters
        if config.readout_mode == "spike_count_only":
            self.feat_dim = self.N
        else:
            # Per window: mean dendrite depol (N), peak soma depol (N), spike count (N)
            self.feat_dim = 3 * self.W_win * self.N

        self.ro_W = np.zeros((self.C_out, self.feat_dim), dtype=np.float64)
        self.ro_b = np.zeros((self.C_out,), dtype=np.float64)
        self.ema_mean = np.zeros((self.feat_dim,), dtype=np.float64)
        self.ema_var = np.ones((self.feat_dim,), dtype=np.float64)
        self.ema_initialized = False

    def accounting(self) -> Phase6SHDAccounting:
        syn_p = int(self.N * self.K * self.F)
        ro_p = int(self.ro_W.size + self.ro_b.size)
        # Softmax over C_out classes has (C_out - 1) independent logit differences per feature + bias
        ro_dof = int((self.C_out - 1) * (self.feat_dim + 1))
        stored = syn_p + ro_p
        return Phase6SHDAccounting(
            synaptic_trainable_params=syn_p,
            readout_trainable_params=ro_p,
            stored_trainable_params=stored,
            functional_dof=syn_p + ro_dof,
            directed_edges=syn_p,
            compartments=int(self.N * (self.K + 2)),
            readout_feat_dim=self.feat_dim,
        )

    def _normalize_features(self, feat: np.ndarray, update_ema: bool) -> np.ndarray:
        """Training-only EMA centering & scaling (Phase 5 remediation fix)."""
        x = feat.astype(np.float64, copy=True)
        if not (self.cfg.readout_center or self.cfg.readout_scale):
            return x
        if update_ema:
            if not self.ema_initialized:
                self.ema_mean = x.copy()
                self.ema_var = np.ones_like(x)
                self.ema_initialized = True
            else:
                a = float(self.cfg.readout_ema_alpha)
                diff = x - self.ema_mean
                self.ema_mean = self.ema_mean + a * diff
                self.ema_var = (1.0 - a) * self.ema_var + a * (diff * diff)
        if self.cfg.readout_center:
            x = x - self.ema_mean
        if self.cfg.readout_scale:
            x = x / np.sqrt(np.maximum(self.ema_var, 1e-6))
        if self.cfg.readout_divisive_norm:
            rms = float(np.linalg.norm(x)) / math.sqrt(max(1, x.size))
            x = x / (rms + 1e-6)
        return x

    def _readout_logits(self, norm_feat: np.ndarray) -> np.ndarray:
        return self.ro_W @ norm_feat + self.ro_b

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / np.sum(e)

    @torch.no_grad()
    def run_trial(
        self,
        binned_spikes: np.ndarray,
        label: Optional[int] = None,
        learn: bool = False,
        capture_stages: bool = False,
    ) -> Dict[str, Any]:
        """Simulate one SHD trial [T, C_in] through all UAN compartments in float64."""
        T, C = binned_spikes.shape
        if C != self.C_in:
            raise ValueError(f"Expected {self.C_in} input channels, got {C}")

        dt = float(self.cfg.dt_ms)
        spikes_t = torch.tensor(binned_spikes, dtype=self.dtype, device=self.device)  # [T, C_in]

        # Compartment state tensors
        v_dend = torch.full((self.N, self.K), self.e_leak, dtype=self.dtype, device=self.device)
        v_soma = torch.full((self.N,), self.e_leak, dtype=self.dtype, device=self.device)
        v_ais = torch.full((self.N,), self.e_leak, dtype=self.dtype, device=self.device)

        # AIS auxiliary states
        w_adex = torch.zeros((self.N,), dtype=self.dtype, device=self.device)
        ref_rem = torch.zeros((self.N,), dtype=self.dtype, device=self.device)
        if self.cfg.ais_mode == "minimal_na":
            m_inf, _, h_inf, _ = _minimal_na_nav_kinetics(v_ais)
            n_inf, _ = _minimal_na_kv_kinetics(v_ais)
            m_na = m_inf.clone()
            h_na = h_inf.clone()
            n_kv = n_inf.clone()
            prev_above = torch.zeros((self.N,), dtype=torch.bool, device=self.device)

        # Synaptic conductance & STP state per [N, K] (aggregated) and per-edge STP [N, K, F]
        g_ampa = torch.zeros((self.N, self.K), dtype=self.dtype, device=self.device)
        g_nmda = torch.zeros((self.N, self.K), dtype=self.dtype, device=self.device)
        if self.cfg.ei_inhibition_enabled:
            g_gaba = torch.zeros((self.N,), dtype=self.dtype, device=self.device)
            decay_gaba = math.exp(-dt / max(self.cfg.ei_tau_gaba_ms, 1e-3))
            inh_delay_steps = max(1, int(round(self.cfg.ei_delay_ms / dt)))
            exc_delay_buf = torch.zeros((inh_delay_steps, self.N), dtype=self.dtype, device=self.device)
        stp_u = torch.full((self.N, self.K, self.F), self.cfg.stp_u_baseline, dtype=self.dtype, device=self.device)
        stp_x = torch.ones((self.N, self.K, self.F), dtype=self.dtype, device=self.device)

        decay_ampa = math.exp(-dt / max(self.cfg.tau_ampa_decay_ms, 1e-3))
        decay_nmda = math.exp(-dt / max(self.cfg.tau_nmda_decay_ms, 1e-3))
        decay_stp_d = math.exp(-dt / max(self.cfg.stp_tau_d_ms, 1e-3))
        decay_stp_f = math.exp(-dt / max(self.cfg.stp_tau_f_ms, 1e-3))
        decay_stdp = math.exp(-dt / max(self.cfg.stdp_tau_ms, 1e-3))

        # Three-factor STDP eligibility trace (only allocated when learning)
        if learn and self.cfg.eta_stdp > 0.0:
            pre_trace = torch.zeros((self.N, self.K, self.F), dtype=self.dtype, device=self.device)
            post_trace = torch.zeros((self.N,), dtype=self.dtype, device=self.device)
            elig = torch.zeros((self.N, self.K, self.F), dtype=self.dtype, device=self.device)

        # Window accumulators for temporal features & stage tracing
        win_edges = np.linspace(0, T, self.W_win + 1, dtype=np.int64)
        win_dend_sum = torch.zeros((self.W_win, self.N), dtype=self.dtype, device=self.device)
        win_soma_peak = torch.full((self.W_win, self.N), -120.0, dtype=self.dtype, device=self.device)
        win_spk_cnt = torch.zeros((self.W_win, self.N), dtype=self.dtype, device=self.device)
        win_steps = np.maximum(1, np.diff(win_edges))

        if capture_stages:
            win_g_sum = torch.zeros((self.W_win, self.N), dtype=self.dtype, device=self.device)
            win_ais_peak = torch.full((self.W_win, self.N), -120.0, dtype=self.dtype, device=self.device)
            first_spk_t = torch.full((self.N,), float(T), dtype=self.dtype, device=self.device)

        flat_conn = self.conn_idx.reshape(-1)
        cur_w = 0

        for step in range(T):
            while cur_w + 1 < self.W_win and step >= win_edges[cur_w + 1]:
                cur_w += 1

            # S1 -> S2: gather presynaptic spikes for each [N, K, F] synapse
            pre_s = spikes_t[step].index_select(0, flat_conn).view(self.N, self.K, self.F)

            # STP recovery
            stp_x = 1.0 - (1.0 - stp_x) * decay_stp_d
            stp_u = self.cfg.stp_u_baseline + (stp_u - self.cfg.stp_u_baseline) * decay_stp_f

            # Release on presynaptic spikes (branchless: zero CPU-GPU sync per step)
            has_pre = pre_s > 0.0
            u_eff = stp_u + self.cfg.stp_u_baseline * (1.0 - stp_u)
            rel = torch.where(has_pre, pre_s * u_eff * stp_x, torch.zeros_like(pre_s))
            stp_u = torch.where(has_pre, u_eff, stp_u)
            stp_x = torch.where(has_pre, torch.clamp(stp_x * (1.0 - u_eff), min=0.0), stp_x)
            weighted_rel = (rel * self.w).sum(dim=-1)  # [N, K]
            if self.cfg.homeostatic_gain_enabled:
                weighted_rel = weighted_rel * self.gain_exc
            g_ampa = g_ampa * decay_ampa + self.g_bar_ampa_edge * weighted_rel
            if self.cfg.nmda_enabled:
                g_nmda = g_nmda * decay_nmda + self.g_bar_nmda_edge * weighted_rel

            # S3: Dendritic compartment update
            i_ampa = g_ampa * (self.e_exc - v_dend)
            i_syn = i_ampa
            if self.cfg.nmda_enabled:
                i_syn = i_syn + g_nmda * nmda_mg_block(v_dend) * (self.e_exc - v_dend)
            if self.cfg.dendritic_mode == "gidon_dcaap":
                # Reduced Gidon-like active dendritic depolarization above -45 mV (branchless)
                above_d = v_dend > -45.0
                k_act = torch.clamp((v_dend + 45.0) / 10.0, min=0.0, max=2.0)
                i_syn = i_syn + torch.where(above_d, 40.0 * torch.exp(-0.5 * (k_act - 0.5) ** 2), torch.zeros_like(v_dend))

            i_leak_d = self.g_leak_dend * (self.e_leak - v_dend)
            i_ax_ds = self.g_ax_dend_soma * (v_soma.unsqueeze(1) - v_dend)
            v_dend = torch.clamp(v_dend + (dt / self.c_dend) * (i_syn + i_leak_d + i_ax_ds), -100.0, 50.0)

            # S4: Somatic compartment update
            i_from_dend = (self.g_ax_dend_soma * (v_dend - v_soma.unsqueeze(1))).sum(dim=1)
            i_leak_s = self.g_leak_soma * (self.e_leak - v_soma)
            i_ax_sa = self.g_ax_soma_ais * (v_ais - v_soma)
            if self.cfg.ei_inhibition_enabled:
                buf_idx = step % inh_delay_steps
                delayed_exc = exc_delay_buf[buf_idx]
                exc_delay_buf[buf_idx] = g_ampa.sum(dim=1)
                g_gaba = g_gaba * decay_gaba + (1.0 - decay_gaba) * (self.cfg.ei_inh_ratio * delayed_exc)
                i_inh_s = g_gaba * (self.e_inh - v_soma)
                v_soma = torch.clamp(v_soma + (dt / self.c_soma) * (i_from_dend + i_leak_s + i_ax_sa + i_inh_s), -100.0, 50.0)
            else:
                v_soma = torch.clamp(v_soma + (dt / self.c_soma) * (i_from_dend + i_leak_s + i_ax_sa), -100.0, 50.0)

            # S5 -> S6: AIS compartment update
            if self.cfg.ais_mode == "minimal_na":
                sub_dt = dt / float(self.cfg.minimal_na_substeps)
                spiked = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
                for _ in range(self.cfg.minimal_na_substeps):
                    m_inf, tau_m, h_inf, tau_h = _minimal_na_nav_kinetics(v_ais)
                    n_inf, tau_n = _minimal_na_kv_kinetics(v_ais)
                    m_na = m_inf + (m_na - m_inf) * torch.exp(-sub_dt / torch.clamp(tau_m, min=1e-4))
                    h_na = h_inf + (h_na - h_inf) * torch.exp(-sub_dt / torch.clamp(tau_h, min=1e-4))
                    n_kv = n_inf + (n_kv - n_inf) * torch.exp(-sub_dt / torch.clamp(tau_n, min=1e-4))
                    i_na = self.g_na_ais * (m_na ** 3) * h_na * (self.e_na - v_ais)
                    i_kv = self.g_kv_ais * (n_kv ** 4) * (self.e_k - v_ais)
                    i_lk = self.g_leak_ais * (self.e_leak - v_ais)
                    i_ax = self.g_ax_soma_ais * (v_soma - v_ais)
                    v_ais = torch.clamp(v_ais + (sub_dt / self.c_ais) * (i_na + i_kv + i_lk + i_ax), -100.0, 60.0)
                    now_above = v_ais >= self.v_detect_mna
                    spiked = spiked | (now_above & (~prev_above))
                    prev_above = now_above
                spk_f = spiked.to(self.dtype)
            else:
                sub_dt = dt / float(self.cfg.adex_substeps)
                spiked = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
                for _ in range(self.cfg.adex_substeps):
                    in_ref = ref_rem > 0.0
                    ref_rem = torch.clamp(ref_rem - sub_dt, min=0.0)
                    exp_arg = torch.clamp((v_ais - self.v_t_adex) / self.delta_t_adex, min=-40.0, max=20.0)
                    i_exp = self.g_leak_ais * self.delta_t_adex * torch.exp(exp_arg)
                    i_lk = self.g_leak_ais * (self.e_leak - v_ais)
                    i_ax = self.g_ax_soma_ais * (v_soma - v_ais)
                    dv = (sub_dt / self.c_ais) * (i_lk + i_exp + i_ax - w_adex)
                    v_next = torch.where(in_ref, torch.full_like(v_ais, self.v_reset_adex), torch.clamp(v_ais + dv, -100.0, 60.0))
                    dw = (sub_dt / self.tau_w_adex) * (self.a_adex * (v_ais - self.e_leak) - w_adex)
                    w_adex = w_adex + dw
                    hit = (~in_ref) & (v_next >= self.v_peak_adex)
                    spiked = spiked | hit
                    v_ais = torch.where(hit, torch.full_like(v_next, self.v_reset_adex), v_next)
                    w_adex = torch.where(hit, w_adex + self.b_adex, w_adex)
                    ref_rem = torch.where(hit, torch.full_like(ref_rem, self.t_ref_ms), ref_rem)
                spk_f = spiked.to(self.dtype)

            # Accumulate window summaries
            win_dend_sum[cur_w] = win_dend_sum[cur_w] + (v_dend.mean(dim=1) - self.e_leak)
            win_soma_peak[cur_w] = torch.maximum(win_soma_peak[cur_w], v_soma - self.e_leak)
            win_spk_cnt[cur_w] = win_spk_cnt[cur_w] + spk_f

            if capture_stages:
                win_g_sum[cur_w] = win_g_sum[cur_w] + g_ampa.mean(dim=1)
                win_ais_peak[cur_w] = torch.maximum(win_ais_peak[cur_w], v_ais - self.e_leak)
                first_spk_t = torch.where(
                    (spk_f > 0.0) & (first_spk_t >= float(T)),
                    torch.full_like(first_spk_t, float(step)),
                    first_spk_t,
                )

            if learn and self.cfg.eta_stdp > 0.0:
                pre_trace = pre_trace * decay_stdp + pre_s
                post_trace = post_trace * decay_stdp + spk_f
                elig = elig + pre_trace * spk_f.view(self.N, 1, 1) - 0.5 * pre_s * post_trace.view(self.N, 1, 1)

        # Build readout features (S8a)
        win_steps_t = torch.tensor(win_steps, dtype=self.dtype, device=self.device).view(self.W_win, 1)
        win_dend_mean = (win_dend_sum / win_steps_t).cpu().numpy()  # [W, N]
        win_soma_pk = win_soma_peak.cpu().numpy()  # [W, N]
        win_spk = win_spk_cnt.cpu().numpy()  # [W, N]
        tot_spk = win_spk.sum(axis=0)  # [N]

        if self.cfg.readout_mode == "spike_count_only":
            raw_feat = tot_spk.astype(np.float64)
        else:
            raw_feat = np.concatenate(
                [win_dend_mean.reshape(-1), win_soma_pk.reshape(-1), win_spk.reshape(-1)]
            ).astype(np.float64)

        norm_feat = self._normalize_features(raw_feat, update_ema=learn)
        logits = self._readout_logits(norm_feat)
        probs = self._softmax(logits)
        pred = int(np.argmax(logits))

        if learn and label is not None:
            y = int(label)
            # Online softmax cross-entropy update on readout
            grad = probs.copy()
            grad[y] -= 1.0
            lr = float(self.cfg.lr_readout)
            l2 = float(self.cfg.l2_readout)
            self.ro_W -= lr * (np.outer(grad, norm_feat) + l2 * self.ro_W)
            self.ro_b -= lr * grad

            # Three-factor STDP update modulated by trial reward signal (correct=+1, error=-0.25)
            if self.cfg.eta_stdp > 0.0:
                mod = 1.0 if pred == y else -0.25
                norm_elig = elig / (1.0 + elig.abs())
                self.w = torch.clamp(self.w + (self.cfg.eta_stdp * mod) * norm_elig, self.cfg.w_min, self.cfg.w_max)
            if self.cfg.homeostatic_gain_enabled:
                spk_t = torch.tensor(tot_spk, dtype=self.dtype, device=self.device).view(self.N, 1)
                err_r = torch.clamp(self.cfg.homeostatic_target_spikes - spk_t, -5.0, 5.0)
                self.gain_exc = torch.clamp(
                    self.gain_exc * torch.exp(self.cfg.homeostatic_eta * err_r),
                    self.cfg.homeostatic_gain_min,
                    self.cfg.homeostatic_gain_max,
                )

        result: Dict[str, Any] = {
            "pred": pred,
            "logits": logits,
            "total_spikes": float(tot_spk.sum()),
            "silent_trial": bool(tot_spk.sum() == 0.0),
        }

        if capture_stages:
            # S1: binned input in W_win windows (compactly pooled to <= 70 bands for tractable Ridge)
            n_bands = min(70, self.C_in)
            band_edges = np.linspace(0, self.C_in, n_bands + 1, dtype=np.int64)
            s1_blocks = []
            for wi in range(self.W_win):
                seg = binned_spikes[win_edges[wi] : win_edges[wi + 1]]
                for bi in range(n_bands):
                    s1_blocks.append(float(seg[:, band_edges[bi] : band_edges[bi + 1]].sum()))
            s1_vec = np.asarray(s1_blocks, dtype=np.float64)
            s2_vec = (win_g_sum / win_steps_t).cpu().numpy().reshape(-1)
            s3_vec = win_dend_mean.reshape(-1)
            s4_vec = win_soma_pk.reshape(-1)
            s5_vec = win_ais_peak.cpu().numpy().reshape(-1)
            s6_vec = tot_spk.astype(np.float64)
            s7_vec = np.concatenate([win_spk.reshape(-1), (first_spk_t / float(T)).cpu().numpy()])
            result["stages"] = {
                "stage1_input_events": s1_vec,
                "stage2_synapse_conductance": s2_vec,
                "stage3_dendritic_voltage": s3_vec,
                "stage4_somatic_voltage": s4_vec,
                "stage5_ais_voltage": s5_vec,
                "stage6_output_spike_count": s6_vec,
                "stage7_output_spike_timing": s7_vec,
                "stage8a_readout_features": raw_feat,
                "stage8b_readout_logits": logits.astype(np.float64),
            }
        return result


# ---------------------------------------------------------------------------
# Phase 5C.9-compatible train-only Ridge probes, 3-decoder shift & Holm tests
# ---------------------------------------------------------------------------


def fit_ridge_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    lam: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Fit a standardized one-vs-rest linear Ridge classifier strictly on training data."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xn = (X - mean) / std
    n, d = Xn.shape
    Y = np.zeros((n, num_classes), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    # Dual or primal solve depending on min(n, d)
    if d <= n:
        A = Xn.T @ Xn + float(lam) * np.eye(d, dtype=np.float64)
        W = np.linalg.solve(A, Xn.T @ Y)  # [d, C]
    else:
        A = Xn @ Xn.T + float(lam) * np.eye(n, dtype=np.float64)
        W = Xn.T @ np.linalg.solve(A, Y)  # [d, C]
    b = Y.mean(axis=0)
    return {"mean": mean, "std": std, "W": W, "b": b}


def eval_ridge_probe(
    probe: Dict[str, np.ndarray],
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    live_norm: bool = False,
) -> float:
    """Evaluate a fitted Ridge probe under frozen train normalization or live eval normalization."""
    X = np.asarray(X_eval, dtype=np.float64)
    y = np.asarray(y_eval, dtype=np.int64)
    if live_norm:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
    else:
        mean = probe["mean"]
        std = probe["std"]
    Xn = (X - mean) / std
    scores = Xn @ probe["W"] + probe["b"]
    preds = np.argmax(scores, axis=1)
    return float(np.mean(preds == y))


def evaluate_stage_tracing(
    train_stages: Dict[str, np.ndarray],
    y_train: np.ndarray,
    test_stages: Dict[str, np.ndarray],
    y_test: np.ndarray,
    online_test_acc: float,
    num_classes: int,
    lam: float = 1.0,
) -> Dict[str, Any]:
    """Run 9-stage train-only Ridge attribution matching Phase 5C.9 WP1/WP4."""
    stage_acc: Dict[str, float] = {}
    for st in STAGE_NAMES:
        probe = fit_ridge_probe(train_stages[st], y_train, num_classes=num_classes, lam=lam)
        stage_acc[st] = eval_ridge_probe(probe, test_stages[st], y_test, live_norm=False)
    stage_acc["stage9_online_output"] = float(online_test_acc)
    bottlenecks = {
        "dend_to_soma": round(stage_acc["stage3_dendritic_voltage"] - stage_acc["stage4_somatic_voltage"], 4),
        "soma_to_ais": round(stage_acc["stage4_somatic_voltage"] - stage_acc["stage5_ais_voltage"], 4),
        "dend_to_ais": round(stage_acc["stage3_dendritic_voltage"] - stage_acc["stage5_ais_voltage"], 4),
        "ais_to_spk_count": round(stage_acc["stage5_ais_voltage"] - stage_acc["stage6_output_spike_count"], 4),
        "ais_to_spk_timing": round(stage_acc["stage5_ais_voltage"] - stage_acc["stage7_output_spike_timing"], 4),
        "rofeat_to_online_underuse_gap": round(
            stage_acc["stage8a_readout_features"] - stage_acc["stage9_online_output"], 4
        ),
    }
    return {"stage_accuracy": stage_acc, "bottlenecks": bottlenecks}


def evaluate_three_decoder_shift(
    X_pre_train: np.ndarray,
    y_pre_train: np.ndarray,
    X_shift_train: np.ndarray,
    y_shift_train: np.ndarray,
    X_shift_eval: np.ndarray,
    y_shift_eval: np.ndarray,
    online_shift_eval_acc: float,
    num_classes: int,
    lam: float = 1.0,
) -> Dict[str, float]:
    """5C.9 three-decoder comparison: frozen (frozen vs live norm), refit, and online."""
    frozen_probe = fit_ridge_probe(X_pre_train, y_pre_train, num_classes=num_classes, lam=lam)
    refit_probe = fit_ridge_probe(X_shift_train, y_shift_train, num_classes=num_classes, lam=lam)
    frozen_frozen_norm = eval_ridge_probe(frozen_probe, X_shift_eval, y_shift_eval, live_norm=False)
    frozen_live_norm = eval_ridge_probe(frozen_probe, X_shift_eval, y_shift_eval, live_norm=True)
    refit_acc = eval_ridge_probe(refit_probe, X_shift_eval, y_shift_eval, live_norm=False)
    return {
        "frozen_decoder_frozen_norm": frozen_frozen_norm,
        "frozen_decoder_live_norm": frozen_live_norm,
        "refit_decoder": refit_acc,
        "online_readout": float(online_shift_eval_acc),
        "scaling_benefit": frozen_frozen_norm - frozen_live_norm,
        "refit_minus_frozen": refit_acc - frozen_frozen_norm,
        "readout_underuse_gap": refit_acc - float(online_shift_eval_acc),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (Deitch 2021 / 5C.9 criteria addendum)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def paired_t_pvalue(diffs: Sequence[float]) -> Tuple[float, float]:
    """Two-sided one-sample t-test p-value on paired per-seed differences."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else 0.0
    if n < 2:
        return mean, 1.0
    sd = float(arr.std(ddof=1))
    if sd < 1e-12:
        return mean, (0.0 if abs(mean) > 1e-12 else 1.0)
    t_stat = mean / (sd / math.sqrt(n))
    try:
        from scipy import stats  # type: ignore

        p = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    except ImportError:
        # Normal approximation fallback if scipy unavailable
        p = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return mean, p


# ---------------------------------------------------------------------------
# Baselines (Linear Count, Linear Binned Timing, Param-Matched LSTM & Transformer)
# ---------------------------------------------------------------------------


def fit_eval_linear_count_baseline(
    X_train_binned: Sequence[np.ndarray],
    y_train: np.ndarray,
    X_test_binned: Sequence[np.ndarray],
    y_test: np.ndarray,
    num_classes: int,
    lam: float = 1.0,
) -> Dict[str, Any]:
    """Linear Ridge classifier on per-channel spike counts (readout params explicitly counted)."""
    Xtr = np.stack([x.sum(axis=0) for x in X_train_binned], axis=0)
    Xte = np.stack([x.sum(axis=0) for x in X_test_binned], axis=0)
    probe = fit_ridge_probe(Xtr, y_train, num_classes=num_classes, lam=lam)
    acc = eval_ridge_probe(probe, Xte, y_test)
    c_in = Xtr.shape[1]
    ro_p = int(c_in * num_classes + num_classes)
    return {
        "name": "Baseline_Linear_SpikeCount",
        "test_acc": acc,
        "backbone_params": 0,
        "readout_params": ro_p,
        "total_params": ro_p,
    }


def fit_eval_linear_timing_baseline(
    X_train_binned: Sequence[np.ndarray],
    y_train: np.ndarray,
    X_test_binned: Sequence[np.ndarray],
    y_test: np.ndarray,
    num_classes: int,
    num_time_bins: int = 10,
    num_freq_bands: int = 70,
    lam: float = 1.0,
) -> Dict[str, Any]:
    """Linear Ridge classifier on spatio-temporal binned spike histograms."""
    def _feat(xs: Sequence[np.ndarray]) -> np.ndarray:
        rows = []
        for x in xs:
            T, C = x.shape
            nb = min(num_freq_bands, C)
            te = np.linspace(0, T, num_time_bins + 1, dtype=np.int64)
            fe = np.linspace(0, C, nb + 1, dtype=np.int64)
            mat = np.zeros((num_time_bins, nb), dtype=np.float64)
            for ti in range(num_time_bins):
                seg = x[te[ti] : te[ti + 1]]
                for fi in range(nb):
                    mat[ti, fi] = seg[:, fe[fi] : fe[fi + 1]].sum()
            rows.append(mat.reshape(-1))
        return np.stack(rows, axis=0)

    Xtr = _feat(X_train_binned)
    Xte = _feat(X_test_binned)
    probe = fit_ridge_probe(Xtr, y_train, num_classes=num_classes, lam=lam)
    acc = eval_ridge_probe(probe, Xte, y_test)
    ro_p = int(Xtr.shape[1] * num_classes + num_classes)
    return {
        "name": "Baseline_Linear_BinnedTiming",
        "test_acc": acc,
        "backbone_params": 0,
        "readout_params": ro_p,
        "total_params": ro_p,
    }


class ParamMatchedLSTMBaseline(nn.Module):
    """Parameter-matched LSTM baseline with explicit readout parameter accounting."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out.mean(dim=1))

    def param_breakdown(self) -> Dict[str, int]:
        backbone = sum(p.numel() for p in self.lstm.parameters() if p.requires_grad)
        readout = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        return {"backbone_params": backbone, "readout_params": readout, "total_params": backbone + readout}


class ParamMatchedTransformerBaseline(nn.Module):
    """Parameter-matched small Transformer baseline with explicit readout parameter accounting."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        dim_ff: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.encoder(h)
        return self.head(h.mean(dim=1))

    def param_breakdown(self) -> Dict[str, int]:
        backbone = sum(p.numel() for p in self.in_proj.parameters() if p.requires_grad) + sum(
            p.numel() for p in self.encoder.parameters() if p.requires_grad
        )
        readout = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        return {"backbone_params": backbone, "readout_params": readout, "total_params": backbone + readout}


def build_param_matched_lstm(
    input_dim: int,
    num_classes: int,
    target_params: int,
    seed: int,
) -> ParamMatchedLSTMBaseline:
    """Select hidden_dim so total trainable params closely match target_params."""
    torch.manual_seed(int(seed))
    best_h = 4
    best_diff = 10 ** 12
    for h in range(4, 513):
        # 4 * ((input_dim + h) * h + 2 * h) + h * num_classes + num_classes
        p = 4 * (input_dim * h + h * h + 2 * h) + h * num_classes + num_classes
        diff = abs(p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
        if p > target_params and diff > best_diff:
            break
    return ParamMatchedLSTMBaseline(input_dim=input_dim, hidden_dim=best_h, num_classes=num_classes)


def build_param_matched_transformer(
    input_dim: int,
    num_classes: int,
    target_params: int,
    seed: int,
) -> ParamMatchedTransformerBaseline:
    """Select (d_model, nhead, dim_ff) so total trainable params closely match target_params."""
    torch.manual_seed(int(seed))
    best_cfg = (8, 2, 16)
    best_diff = 10 ** 12
    for d_model in range(8, 257, 4):
        nhead = 4 if d_model % 4 == 0 else 2
        for mult in (1, 2):
            dim_ff = d_model * mult
            # in_proj: input_dim*d + d; attn: 4*d*d + 4*d; ffn: 2*d*ff + d + ff; norms: 4*d; head: d*C + C
            p = (
                input_dim * d_model
                + d_model
                + 4 * d_model * d_model
                + 4 * d_model
                + 2 * d_model * dim_ff
                + d_model
                + dim_ff
                + 4 * d_model
                + d_model * num_classes
                + num_classes
            )
            diff = abs(p - target_params)
            if diff < best_diff:
                best_diff = diff
                best_cfg = (d_model, nhead, dim_ff)
    d_model, nhead, dim_ff = best_cfg
    return ParamMatchedTransformerBaseline(
        input_dim=input_dim,
        d_model=d_model,
        nhead=nhead,
        dim_ff=dim_ff,
        num_classes=num_classes,
    )


def downsample_binned_for_seq_baseline(
    X_binned: Sequence[np.ndarray],
    seq_len: int = 50,
    freq_dim: int = 70,
) -> np.ndarray:
    """Aggregate [T, C] spikes into [N, seq_len, freq_dim] for fair sequence baselines."""
    out = []
    for x in X_binned:
        T, C = x.shape
        fd = min(freq_dim, C)
        te = np.linspace(0, T, seq_len + 1, dtype=np.int64)
        fe = np.linspace(0, C, fd + 1, dtype=np.int64)
        mat = np.zeros((seq_len, fd), dtype=np.float32)
        for ti in range(seq_len):
            seg = x[te[ti] : te[ti + 1]]
            for fi in range(fd):
                mat[ti, fi] = float(seg[:, fe[fi] : fe[fi + 1]].sum())
        out.append(mat)
    return np.stack(out, axis=0)


def train_eval_torch_baseline(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Train and evaluate a PyTorch sequence baseline under a fixed budget."""
    torch.manual_seed(int(seed))
    dev = torch.device(device)
    model = model.to(dev)
    Xtr = torch.tensor(X_train, dtype=torch.float32, device=dev)
    ytr = torch.tensor(y_train, dtype=torch.long, device=dev)
    Xte = torch.tensor(X_test, dtype=torch.float32, device=dev)
    yte = torch.tensor(y_test, dtype=torch.long, device=dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = len(Xtr)
    rng = np.random.default_rng(int(seed))

    model.train()
    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(Xtr[idx])
            loss = loss_fn(logits, ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(Xte).argmax(dim=1)
        acc = float((preds == yte).float().mean().item())

    pb = model.param_breakdown() if hasattr(model, "param_breakdown") else {
        "backbone_params": 0,
        "readout_params": 0,
        "total_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return {"test_acc": acc, **pb}

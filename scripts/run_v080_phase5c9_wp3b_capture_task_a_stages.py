"""Phase 5C.9 WP3b capture: targeted rerun of the MISSING Task A stage representations.

WP1 saved Task A (pre-B and post-B) only at the readout-feature stage (stage8a), and only in
the live running-average (EMA) normalized form. Damian's three-decoder comparison also needs
dendrite, soma, AIS voltage and spike outputs (count, timing, count+timing) on Task A before
and after Task B, plus raw (un-normalized) readout features and the EMA normalization state.

This script deterministically reruns the identical WP1 protocol (same configs, same seeds,
cpu_float64, 1 thread) and records, for Task A train/test after Task A (pre-B) and after Task B
(post-B):
  - full stage features (dendrite, soma, AIS, spike count, spike timing, count+timing, ...)
  - live-normalized readout features (as recorded by the network)
  - raw readout features, recovered exactly by inverting the EMA centering/scaling with the
    EMA state at that evaluation point (learn=False never updates the EMA)
  - the EMA normalization state (mean, var, seen count) at the end of Task A and after Task B
  - SHA-256 of the Task A train/test spike inputs and labels, to prove identical held-out
    examples before and after Task B
It verifies determinism against the WP1 cache and writes ONLY to ../_5c9/cache_taska_stages/.
It does not modify WP1 or any WP1 output. Analysis only; no mechanism changes.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v080_ampa_normalization_revalidation import build_configs
from scripts.run_v080_phase5c9_wp1_trace_and_ais import (
    CACHE_DIR,
    CONDITION_ORDER,
    SCRATCH_DIR,
    SEEDS_PRIMARY,
    SEEDS_REPLICATION,
    STAGE_NAMES,
    _eval_split,
    free_ram_gb,
    wait_for_ram,
)
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, generate_pair_dataset
from unified_neuron_synapse.network.phase5_transfer_batched import BatchedPhase5TransferNetwork

STAGE_CACHE_DIR = SCRATCH_DIR / "cache_taska_stages"
LOG_PATH = SCRATCH_DIR / "wp3b_capture.log"
COHORTS = {"primary": SEEDS_PRIMARY, "replication": SEEDS_REPLICATION}
FULL_KEYS = STAGE_NAMES + ["stage7_timing_only"]
EMA_VAR_FLOOR = 1e-4  # matches _transform_readout_features_member


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def split_hash(examples_per_seed: List[List[Any]]) -> List[str]:
    out = []
    for exs in examples_per_seed:
        h = hashlib.sha256()
        for ex in exs:
            h.update(np.ascontiguousarray(ex.spikes, dtype=np.float64).tobytes())
            h.update(int(ex.label).to_bytes(4, "little", signed=True))
            h.update(int(ex.context_id).to_bytes(4, "little", signed=True))
        out.append(h.hexdigest())
    return out


def invert_ema(feat_norm: np.ndarray, mean: np.ndarray, var: np.ndarray, center: bool, scale: bool) -> np.ndarray:
    """Invert the online EMA centering/scaling to recover raw readout features."""
    raw = np.asarray(feat_norm, dtype=np.float64).copy()
    if scale:
        raw = raw * np.sqrt(np.maximum(var, EMA_VAR_FLOOR)).reshape(1, -1)
    if center:
        raw = raw + mean.reshape(1, -1)
    return raw


def forward_ema(raw: np.ndarray, mean: np.ndarray, var: np.ndarray, center: bool, scale: bool) -> np.ndarray:
    out = np.asarray(raw, dtype=np.float64).copy()
    if center:
        out = out - mean.reshape(1, -1)
    if scale:
        out = out / np.sqrt(np.maximum(var, EMA_VAR_FLOOR)).reshape(1, -1)
    return out


def capture_condition(cohort: str, cname: str, pair_id: str, cfg: Any, seeds: List[int]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    bundles = [SeedBundle.from_sweep_seed(s) for s in seeds]
    ds = [generate_pair_dataset(pair_id, sb) for sb in bundles]
    inits = [sb.model_init_seed for sb in bundles]
    center = bool(cfg.readout_center)
    scale = bool(cfg.readout_scale)

    hash_tr_before = split_hash([d["train_a"] for d in ds])
    hash_te_before = split_hash([d["test_a"] for d in ds])

    net = BatchedPhase5TransferNetwork(cfg, inits)
    for i in range(len(ds[0]["train_a"])):
        net.run_trial_batch([d["train_a"][i] for d in ds], learn=True)

    pre_tr = _eval_split(net, [d["train_a"] for d in ds], use_oracle_context=False, full_stages=True)
    pre_te = _eval_split(net, [d["test_a"] for d in ds], use_oracle_context=False, full_stages=True)
    ro_W_pre = net.ro_W.copy()
    ro_b_pre = net.ro_b.copy()
    ema_mean_pre = net.feat_ema_mean.copy()
    ema_var_pre = net.feat_ema_var.copy()
    ema_seen_pre = net.feat_seen.copy()

    net.consolidate_routing()
    net.consolidate_weights()
    for step in range(60):
        net.run_trial_batch([d["train_b"][step] for d in ds], learn=True)

    ro_W_post = net.ro_W.copy()
    ro_b_post = net.ro_b.copy()

    post_tr = _eval_split(net, [d["train_a"] for d in ds], use_oracle_context=False, full_stages=True)
    post_te = _eval_split(net, [d["test_a"] for d in ds], use_oracle_context=False, full_stages=True)
    ema_mean_post = net.feat_ema_mean.copy()
    ema_var_post = net.feat_ema_var.copy()
    ema_seen_post = net.feat_seen.copy()

    hash_tr_after = split_hash([d["train_a"] for d in ds])
    hash_te_after = split_hash([d["test_a"] for d in ds])

    payload: Dict[str, Any] = {
        "seeds": np.asarray(seeds, dtype=np.int64),
        "ro_W_pre": ro_W_pre, "ro_b_pre": ro_b_pre,
        "ro_W_post": ro_W_post, "ro_b_post": ro_b_post,
        "ema_mean_pre": ema_mean_pre, "ema_var_pre": ema_var_pre, "ema_seen_pre": ema_seen_pre,
        "ema_mean_post": ema_mean_post, "ema_var_post": ema_var_post, "ema_seen_post": ema_seen_post,
        "readout_center": np.asarray(center), "readout_scale": np.asarray(scale),
    }
    inversion_err = 0.0
    for tag, ev, ema_m, ema_v in (
        ("a_tr_pre", pre_tr, ema_mean_pre, ema_var_pre),
        ("a_te_pre", pre_te, ema_mean_pre, ema_var_pre),
        ("a_tr_post", post_tr, ema_mean_post, ema_var_post),
        ("a_te_post", post_te, ema_mean_post, ema_var_post),
    ):
        payload[f"{tag}_y"] = ev["labels"]
        payload[f"{tag}_pred"] = ev["preds"]
        payload[f"{tag}_ctx"] = ev["ctx_preds"]
        for k in FULL_KEYS:
            payload[f"{tag}_{k}"] = ev["features"][k]
        live = ev["features"]["stage8a_readout_features"]  # [S, N, 24]
        raw = np.stack([invert_ema(live[bi], ema_m[bi], ema_v[bi], center, scale) for bi in range(len(seeds))], axis=0)
        payload[f"{tag}_readout_raw"] = raw
        back = np.stack([forward_ema(raw[bi], ema_m[bi], ema_v[bi], center, scale) for bi in range(len(seeds))], axis=0)
        inversion_err = max(inversion_err, _max_abs(back, live))

    check: Dict[str, Any] = {
        "heldout_task_a_test_identical_pre_post": hash_te_before == hash_te_after,
        "task_a_train_identical_pre_post": hash_tr_before == hash_tr_after,
        "task_a_test_sha256_per_seed": hash_te_after,
        "task_a_train_sha256_per_seed": hash_tr_after,
        "ema_inversion_roundtrip_max_abs_err": inversion_err,
        "readout_center": center,
        "readout_scale": scale,
    }
    wp1_path = CACHE_DIR / f"{cohort}_{cname}.npz"
    check["wp1_cache_present"] = wp1_path.exists()
    if wp1_path.exists():
        w = np.load(wp1_path)
        check["seeds_match"] = bool(np.array_equal(w["seeds"], np.asarray(seeds, dtype=np.int64)))
        evals = {"a_tr_pre": pre_tr, "a_te_pre": pre_te, "a_tr_post": post_tr, "a_te_post": post_te}
        for tag, ev in evals.items():
            check[f"{tag}_pred_match"] = bool(np.array_equal(w[f"{tag}_pred"], ev["preds"]))
            check[f"{tag}_y_match"] = bool(np.array_equal(w[f"{tag}_y"], ev["labels"]))
            check[f"{tag}_s8a_max_abs_diff"] = _max_abs(w[f"{tag}_s8a"], ev["features"]["stage8a_readout_features"])
        for nm, arr in (("ro_W_pre", ro_W_pre), ("ro_W_post", ro_W_post), ("ro_b_pre", ro_b_pre), ("ro_b_post", ro_b_post)):
            check[f"{nm}_max_abs_diff"] = _max_abs(w[nm], arr)
        check["ema_mean_post_max_abs_diff"] = _max_abs(w["feat_ema_mean"], ema_mean_post)
        check["ema_var_post_max_abs_diff"] = _max_abs(w["feat_ema_var"], ema_var_post)
        bools = [v for k, v in check.items() if isinstance(v, bool)]
        diffs = [v for k, v in check.items() if k.endswith("max_abs_diff")]
        check["all_match"] = bool(all(bools) and all(dv == 0.0 for dv in diffs))

    STAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STAGE_CACHE_DIR / f"{cohort}_{cname}.npz", **payload)
    (STAGE_CACHE_DIR / f"{cohort}_{cname}.check.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    del net
    gc.collect()
    return {"elapsed_s": round(time.perf_counter() - t0, 2), "check": {k: v for k, v in check.items() if not k.endswith("per_seed")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["primary", "replication"], choices=["primary", "replication"])
    ap.add_argument("--conditions", nargs="+", default=CONDITION_ORDER)
    ap.add_argument("--min-ram-gb", type=float, default=1.5)
    args = ap.parse_args()
    cfgs = build_configs()
    for cohort in args.cohorts:
        for cname in args.conditions:
            out_path = STAGE_CACHE_DIR / f"{cohort}_{cname}.npz"
            if out_path.exists():
                log(f"SKIP {cohort}/{cname} (stage capture already present)")
                continue
            wait_for_ram(args.min_ram_gb)
            pair_id, cfg = cfgs[cname]
            log(f"START capture {cohort}/{cname} (RAM={free_ram_gb():.2f} GB)")
            res = capture_condition(cohort, cname, pair_id, cfg, COHORTS[cohort])
            log(f"DONE capture {cohort}/{cname} ({res['elapsed_s']}s) check={json.dumps(res['check'])}")
    log("ALL CAPTURES COMPLETE")


if __name__ == "__main__":
    main()

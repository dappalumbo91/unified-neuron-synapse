"""Worker for Phase 6 SHD v2 Biological Credit-Assignment Study (CPU float64, opt-in).

Tests D1 (segregated dendritic feedback compartment) and Burst (Payeur 2021 burst-dependent
plasticity) alone and combined against the e-prop anchor and controls on fresh seeds 64001+.
See docs/validation/V0_8_0_PHASE6_SHD_V2_CREDIT_ASSIGNMENT_PREREG_20270101.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from unified_neuron_synapse.experimental.phase6_shd import bin_shd_spikes, load_shd_split
from unified_neuron_synapse.experimental.phase6_shd_v2 import Phase6SHDV2Config, shd_v2_config_differences, train_eval_shd_v2
from unified_neuron_synapse.experimental.phase6_shd_v2_credit import (
    ANCHOR_PROFILE_OVERRIDES,
    build_credit_assignment_arms,
)

# Locked, reserved, or previously consumed seeds (never reused).
FORBIDDEN_SEEDS = frozenset(
    set(range(901, 911))
    | set(range(61001, 61020))
    | set(range(62001, 62014))
)
MIN_FRESH_CREDIT_SEED = 64001


def validate_credit_seed(seed: int, allow_smoke: bool = False) -> int:
    s = int(seed)
    if s in FORBIDDEN_SEEDS:
        raise ValueError(f"Seed {s} is locked, reserved, or previously consumed; refusing to run.")
    if not allow_smoke and s < MIN_FRESH_CREDIT_SEED:
        raise ValueError(f"Credit-assignment study requires fresh seeds >= {MIN_FRESH_CREDIT_SEED}, got {s}.")
    return s


def find_shd_files(shd_dir: Path) -> tuple[Path, Path]:
    tr = next(shd_dir / f for f in ("shd_train.h5", "shd_train.h5.gz", "shd_train.npz") if (shd_dir / f).exists())
    te = next(shd_dir / f for f in ("shd_test.h5", "shd_test.h5.gz", "shd_test.npz") if (shd_dir / f).exists())
    return tr, te


def build_arms(anchor_profile: str = "benchmark_best") -> List[Phase6SHDV2Config]:
    return build_credit_assignment_arms(anchor_profile=anchor_profile)  # type: ignore[arg-type]


CREDIT_IMPLEMENTATION = "2027-01-01-payeur-burst-events"


def assert_credit_arm_config(cfg, anchor_profile: str, saved=None) -> Dict[str, Any]:
    """Assert every field against the benchmark anchor plus the independent arm specification."""
    from unified_neuron_synapse.experimental.phase6_shd_v2 import make_shd_v2_benchmark_best_arm_config
    from unified_neuron_synapse.experimental.phase6_shd_v2_credit import credit_assignment_arm_specs

    specs = dict(credit_assignment_arm_specs())
    if cfg.name not in specs:
        raise RuntimeError(f"Unknown credit-assignment arm: {cfg.name}")
    kw = dict(ANCHOR_PROFILE_OVERRIDES[anchor_profile])
    kw.update(specs[cfg.name])
    expected = make_shd_v2_benchmark_best_arm_config(name=cfg.name, **kw).to_dict()
    actual = cfg.to_dict() if saved is None else dict(saved)
    mismatch = {
        k: [expected.get(k), actual.get(k)]
        for k in sorted(set(expected) | set(actual))
        if k not in expected or k not in actual or expected[k] != actual[k]
    }
    if mismatch:
        raise RuntimeError(f"Resolved config mismatch for {cfg.name}: {mismatch}")
    return actual



def run_seed(
    seed: int,
    anchor_profile: str,
    shd_dir: Path,
    work_dir: Path,
    n_train: int = 600,
    n_test: int = 600,
    epochs: int = 12,
    batch_size: int = 32,
    smoke: bool = False,
) -> Dict[str, Any]:
    validate_credit_seed(seed, allow_smoke=smoke)
    tr_path, te_path = find_shd_files(shd_dir)
    prefix = f"V0_8_0_PHASE6_SHD_V2_CREDIT_{'SMOKE_' if smoke else ''}SEED_{seed}"
    out_json = work_dir / f"{prefix}.json"
    ckpt_json = work_dir / f"{prefix}.ckpt.json"
    done_marker = work_dir / f"{prefix}.DONE"

    if not smoke and done_marker.exists() and out_json.exists():
        print(f"[CREDIT SEED {seed}] Already DONE, skipping.", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0_all = time.time()
    print(
        f"=== CREDIT WORKER SEED {seed} (profile={anchor_profile}, n_train={n_train}, n_test={n_test}, epochs={epochs}, smoke={smoke}) ===",
        flush=True,
    )
    tr_s = load_shd_split(tr_path, max_samples=n_train, seed=seed)
    te_s = load_shd_split(te_path, max_samples=n_test, seed=seed)

    Xtr = np.stack([bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0] for s in tr_s], axis=0).astype(np.uint8)
    Xte = np.stack([bin_shd_spikes(s, duration_ms=1000.0, dt_ms=1.0, num_channels=700, raw_channels=700)[0] for s in te_s], axis=0).astype(np.uint8)
    ytr = np.array([s.label for s in tr_s], dtype=np.int64)
    yte = np.array([s.label for s in te_s], dtype=np.int64)
    spk_tr = np.array([s.speaker for s in tr_s], dtype=np.int64)
    spk_te = np.array([s.speaker for s in te_s], dtype=np.int64)

    record: Dict[str, Any] = {
        "seed": int(seed),
        "anchor_profile": anchor_profile,
        "smoke": bool(smoke),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "arms": {},
    }
    if not smoke and ckpt_json.exists():
        try:
            prev = json.loads(ckpt_json.read_text(encoding="utf-8"))
            if prev.get("anchor_profile") == anchor_profile:
                record["arms"] = prev.get("arms", {})
        except Exception:
            pass

    arms_list = build_arms(anchor_profile)
    anchor_ref_dict = arms_list[0].to_dict()
    for cfg in arms_list:
        if cfg.name in record["arms"]:
            assert_credit_arm_config(cfg, anchor_profile, saved=record["arms"][cfg.name]["config"])
            if record["arms"][cfg.name].get("credit_implementation") != CREDIT_IMPLEMENTATION:
                raise RuntimeError(f"Checkpoint for {cfg.name} was produced by a different credit-assignment implementation.")
            print(f"[CREDIT SEED {seed}] Skipping completed arm {cfg.name}", flush=True)
            continue
        # Runtime config assertion & logging (prevents silent anchor/arm misconfiguration)
        resolved = assert_credit_arm_config(cfg, anchor_profile)
        diffs_vs_anchor = shd_v2_config_differences(anchor_ref_dict, resolved)
        if cfg.name == "Anchor_Eprop_Symmetric" and diffs_vs_anchor:
            raise RuntimeError(f"Anchor config drift detected at runtime: {diffs_vs_anchor}")
        print(f"[CREDIT SEED {seed}] Resolved config {cfg.name} (diffs_vs_anchor={diffs_vs_anchor})", flush=True)
        print(f"[CREDIT SEED {seed}] Full resolved config {cfg.name}: {json.dumps(resolved, sort_keys=True, default=str)}", flush=True)
        t0 = time.time()
        res = train_eval_shd_v2(
            cfg,
            seed=seed,
            train_bins=Xtr,
            y_train=ytr,
            test_bins=Xte,
            y_test=yte,
            test_speakers=spk_te,
            train_speakers=spk_tr,
            epochs=epochs,
            batch_size=batch_size,
        )
        assert_credit_arm_config(cfg, anchor_profile, saved=res["config"])
        res["credit_implementation"] = CREDIT_IMPLEMENTATION
        if cfg.dendritic_error_enabled or cfg.burst_plasticity_enabled:
            tw = res.get("training_bio_wiring", [])
            print(
                f"[CREDIT SEED {seed}] Training wiring {cfg.name}: "
                + json.dumps(tw, sort_keys=True),
                flush=True,
            )
        if cfg.dendritic_error_enabled:
            res["resolved_credit_structure"] = {
                "apical_segregation": True,
                "basal_dendrites": int(cfg.num_dendrites) - 1,
                "apical_axial_scale": float(cfg.apical_axial_scale),
                "teaching_signal": "apical_voltage_minus_passive_prediction",
                "feedback_injection": "soma" if cfg.feedback_target == "soma" else f"dend_{int(cfg.num_dendrites) - 1}",
            }
        res["wall_s"] = round(time.time() - t0, 2)
        res["resolved_config_verified"] = True
        res["resolved_diffs_vs_anchor"] = diffs_vs_anchor
        record["arms"][cfg.name] = res
        print(
            f"[CREDIT SEED {seed}] {cfg.name}: acc={res['test_acc']:.4f}, unseen={res['unseen_speaker_acc']}, "
            f"spk={res['mean_output_spikes']:.1f}, sil={res['silent_trial_rate']:.4f}, "
            f"zero={res['test_acc_spikes_zeroed']:.4f}, oob={res['oob_events']}, wall={res['wall_s']}s",
            flush=True,
        )
        if not smoke:
            ckpt_json.write_text(json.dumps(record, indent=2), encoding="utf-8")

    record["total_wall_s"] = round(time.time() - t0_all, 2)
    payload = {"record": record}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    done_marker.write_text(
        f"DONE credit_seed_{seed} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n",
        encoding="utf-8",
    )
    print(f"=== CREDIT SEED {seed} COMPLETE ({record['total_wall_s']}s) ===", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 SHD v2 biological credit-assignment worker (CPU float64).")
    parser.add_argument("--seeds", required=True, help="Comma-separated fresh seeds >= 64001 (e.g. 64001,64002)")
    parser.add_argument(
        "--anchor-profile",
        default="benchmark_best",
        choices=sorted(ANCHOR_PROFILE_OVERRIDES),
        help="Anchor profile: benchmark_best, or refinement winner (ref_a, ref_b, ref_ab) if it beats 65.39%% with Holm significance.",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch/OMP/MKL (default 4)")
    parser.add_argument("--n-train", type=int, default=600)
    parser.add_argument("--n-test", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke run: 40/40 samples, 1 epoch, 1 thread")
    args = parser.parse_args()

    threads = 1 if args.smoke else max(1, int(args.threads))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    shd_dir = REPO.parent / "datasets" / "shd"
    work_dir = REPO.parent / ("_phase6_shd_v2_credit_smoke" if args.smoke else "_phase6_shd_v2_credit")
    work_dir.mkdir(parents=True, exist_ok=True)

    seeds = [validate_credit_seed(int(s.strip()), allow_smoke=args.smoke) for s in args.seeds.split(",") if s.strip()]
    n_train = 40 if args.smoke else int(args.n_train)
    n_test = 40 if args.smoke else int(args.n_test)
    epochs = 1 if args.smoke else int(args.epochs)
    batch_size = 16 if args.smoke else int(args.batch_size)

    for seed in seeds:
        run_seed(
            seed=seed,
            anchor_profile=args.anchor_profile,
            shd_dir=shd_dir,
            work_dir=work_dir,
            n_train=n_train,
            n_test=n_test,
            epochs=epochs,
            batch_size=batch_size,
            smoke=args.smoke,
        )


if __name__ == "__main__":
    main()

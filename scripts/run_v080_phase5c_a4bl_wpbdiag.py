"""Run A4 baselines across all 5 schedules on P3H_Dev_L1 (seeds 811-815, CPU, <15s)
and WP-B fast input-signature / context-inference diagnostic on P2 (seeds 811-815)."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import torch
import torch.nn as nn

from unified_neuron_synapse.network.phase5_transfer import (
    NUM_CHANNELS,
    SeedBundle,
    _build_baseline_model,
    _extract_baseline_features,
    generate_pair_dataset,
)
from scripts.run_v080_phase5c_wpa4_schedules import _make_curriculum_trials

SEEDS = [811, 812, 813, 814, 815]
SCHEDULES = [
    "existing_1pass",
    "prog_temporal_interval",
    "prog_distractor_density",
    "combined_curriculum",
    "fixed_target_3pass",
]
BASELINES = [
    "Baseline_Linear_Count_8p",
    "Baseline_Linear_TwoWindow_16p",
    "Baseline_MLP_TwoWindow", "Baseline_GRU_MeanPool_Audited",
]

def _eval_bl(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(dim=-1)
        return float((preds == y).float().mean().item())

def _train_online_bl(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float, eval_pts=None, xe=None, ye=None):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    curve = []
    for i in range(x.shape[0]):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x[i:i+1]), y[i:i+1])
        loss.backward()
        opt.step()
        if eval_pts and (i + 1) in eval_pts:
            curve.append(_eval_bl(model, xe, ye))
    return curve

def run_a4_baselines():
    sbs = [SeedBundle.from_sweep_seed(s) for s in SEEDS]
    datasets = [generate_pair_dataset("P3H_Dev_L1", sb) for sb in sbs]
    out = {}
    for bname in BASELINES:
        out[bname] = {}
        lr = 0.08 if "GRU" in bname else 0.15
        for sch in SCHEDULES:
            a0s, aafs, babs, bscs, das = [], [], [], [], []
            for bi, sb in enumerate(sbs):
                ds = datasets[bi]
                tr_a = _make_curriculum_trials(sch, sb, False, ds["train_a"])
                tr_b = _make_curriculum_trials(sch, sb, True, ds["train_b"])
                m_ab, fmode, _, _ = _build_baseline_model(bname, sb.model_init_seed)
                m_sc, _, _, _ = _build_baseline_model(bname, sb.model_init_seed)
                xa, ya = _extract_baseline_features(tr_a, fmode)
                xb, yb = _extract_baseline_features(tr_b, fmode)
                xta, yta = _extract_baseline_features(ds["test_a"], fmode)
                xtb, ytb = _extract_baseline_features(ds["test_b"], fmode)
                n_b = xb.shape[0]
                eval_pts = sorted({n_b // 3, (2 * n_b) // 3, n_b})
                _train_online_bl(m_ab, xa, ya, lr)
                a0 = _eval_bl(m_ab, xta, yta)
                c_ab = _train_online_bl(m_ab, xb, yb, lr, eval_pts, xtb, ytb)
                aaf = _eval_bl(m_ab, xta, yta)
                c_sc = _train_online_bl(m_sc, xb, yb, lr, eval_pts, xtb, ytb)
                a0s.append(a0); aafs.append(aaf); babs.append(c_ab[-1]); bscs.append(c_sc[-1])
                das.append(float(np.mean(c_ab) - np.mean(c_sc)))
            j = 0.5 * (np.array(aafs) + np.array(babs))
            fg = np.array(a0s) - np.array(aafs)
            out[bname][sch] = {
                "acc_a_before": float(np.mean(a0s)),
                "acc_a_after": float(np.mean(aafs)),
                "acc_b_scratch": float(np.mean(bscs)),
                "acc_b_ab": float(np.mean(babs)),
                "joint": float(np.mean(j)),
                "forgetting": float(np.mean(fg)),
                "delta_aulc": float(np.mean(das)),
                "pos_seeds": int(np.sum(np.array(das) > 0.0)),
            }
            r = out[bname][sch]
            print(f"[A4-BL] {bname:30s} | {sch:24s} | A0={r['acc_a_before']:.3f} Bsc={r['acc_b_scratch']:.3f} Bab={r['acc_b_ab']:.3f} J={r['joint']:.3f} Fgt={r['forgetting']:+.3f} dAULC={r['delta_aulc']:+.3f} ({r['pos_seeds']}/5)")
    p = pathlib.Path("docs/validation/V0_8_0_PHASE5C_WPA4_BASELINES.json")
    p.write_text(json.dumps({"pair": "P3H_Dev_L1", "seeds": SEEDS, "results": out}, indent=2), encoding="utf-8")

def _sig_default(sp: np.ndarray) -> np.ndarray:
    mid = sp.shape[0] // 2
    early = sp[:mid].sum(axis=0) / 10.0
    late = sp[mid:].sum(axis=0) / 10.0
    total = sp.sum(axis=0) / 10.0
    pairs = [total[i] * total[j] for i in range(NUM_CHANNELS) for j in range(i + 1, NUM_CHANNELS)]
    sig = np.concatenate([early, late, np.asarray(pairs, dtype=np.float64)])
    n = float(np.linalg.norm(sig))
    return sig / n if n > 1e-9 else sig

def _sig_pair_focused(sp: np.ndarray) -> np.ndarray:
    """Unsupervised centered pair-coactivation + temporal-difference signature (no labels)."""
    mid = sp.shape[0] // 2
    early = sp[:mid].sum(axis=0) / 10.0
    late = sp[mid:].sum(axis=0) / 10.0
    total = sp.sum(axis=0) / 10.0
    pairs = np.asarray([total[i] * total[j] for i in range(NUM_CHANNELS) for j in range(i + 1, NUM_CHANNELS)], dtype=np.float64)
    # Pair coactivations distinguish P2 contexts (0,1)/(2,3) vs (0,2)/(1,3); temporal diff distinguishes P1/P3
    tdiff = late - early
    sig = np.concatenate([2.0 * pairs, 0.5 * tdiff])
    n = float(np.linalg.norm(sig))
    return sig / n if n > 1e-9 else sig

def run_wpb_sig_diag():
    print("\n=== WP-B P2 SIGNATURE & CONTEXT INFERENCE DIAGNOSTIC (seeds 811-815) ===")
    for mode_name, sig_fn, temp, ema in [
        ("default (early+late+pair, T=0.15, ema=0.35)", _sig_default, 0.15, 0.35),
        ("pair_focused (2*pair+0.5*tdiff, T=0.15, ema=0.35)", _sig_pair_focused, 0.15, 0.35),
        ("pair_focused (2*pair+0.5*tdiff, T=0.05, ema=0.35)", _sig_pair_focused, 0.05, 0.35),
        ("pair_focused (2*pair+0.5*tdiff, T=0.05, ema=0.70)", _sig_pair_focused, 0.05, 0.70),
    ]:
        acc_a, acc_b, p_true_a, p_true_b, p_true_inter, acc_trans = [], [], [], [], [], []
        for s in SEEDS:
            ds = generate_pair_dataset("P2_Cap7_PartialConflict_Reuse", SeedBundle.from_sweep_seed(s))
            pa = np.mean([sig_fn(ex.spikes) for ex in ds["train_a"]], axis=0)
            pb = np.mean([sig_fn(ex.spikes) for ex in ds["train_b"]], axis=0)
            protos = [pa / max(1e-9, np.linalg.norm(pa)), pb / max(1e-9, np.linalg.norm(pb))]

            def eval_stream(trials, true_ctxs):
                c = np.array([0.5, 0.5])
                hits, ptrue = [], []
                for ex, tc in zip(trials, true_ctxs):
                    sg = sig_fn(ex.spikes)
                    sims = np.array([float(np.dot(sg, p)) for p in protos])
                    z = (sims - np.max(sims)) / temp
                    c_inst = np.exp(z) / np.sum(np.exp(z))
                    c = (1.0 - ema) * c + ema * c_inst
                    c = c / np.sum(c)
                    hits.append(int(np.argmax(c) == tc))
                    ptrue.append(float(c[tc]))
                return float(np.mean(hits)), float(np.mean(ptrue))

            ha, pta = eval_stream(ds["test_a"], [0] * len(ds["test_a"]))
            hb, ptb = eval_stream(ds["test_b"], [1] * len(ds["test_b"]))
            # Interleaved A/B transition stream (10 A, 10 B, 10 A, 10 B)
            tr_stream = ds["test_a"][:10] + ds["test_b"][:10] + ds["test_a"][10:20] + ds["test_b"][10:20]
            tr_ctxs = [0]*10 + [1]*10 + [0]*10 + [1]*10
            ht, ptt = eval_stream(tr_stream, tr_ctxs)
            acc_a.append(ha); acc_b.append(hb); p_true_a.append(pta); p_true_b.append(ptb); acc_trans.append(ht); p_true_inter.append(ptt)
        print(f"  {mode_name:52s} | idA={np.mean(acc_a):.3f} (p={np.mean(p_true_a):.3f}) | idB={np.mean(acc_b):.3f} (p={np.mean(p_true_b):.3f}) | trans={np.mean(acc_trans):.3f} (p={np.mean(p_true_inter):.3f})")

if __name__ == "__main__":
    run_a4_baselines()
    run_wpb_sig_diag()


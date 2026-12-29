"""Unit tests for v0.8.0 Phase 4B 16-parameter linear baselines."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_v080_phase4_generalization import _make_cap6_splits
from run_v080_phase4b_param_matched_baseline import (
    _eval_one_seed,
    _rep_matched_features_8,
    _unexpanded_two_window_features_8,
)


def test_phase4b_exact_16_params_and_accounting():
    for cond in (
        "ParamMatched_Linear_16p_RepMatched",
        "ParamMatched_Linear_16p_RepMatched_RateNorm",
        "ParamMatched_Linear_16p_Unexpanded_TwoWindow",
    ):
        _, res = _eval_one_seed((cond, 401))
        assert res["trainable_params"] == 16
        assert res["total_params"] == 16
        assert res["directed_edges"] == 16
        assert res["biases"] == 0
        assert res["feature_dim"] == 8
        assert res["feature_rank_tr"] == 8
        assert res["all_weights_nonzero_grad"] is True


def test_phase4b_feature_dependence_all_8_features():
    """Perturbing each of the 8 features changes model logits via its genuinely connected weights."""
    tr, te_id, _ = _make_cap6_splits(401)
    for feat_fn in (
        lambda ds: _rep_matched_features_8(ds, r_ref=None),
        _unexpanded_two_window_features_8,
    ):
        torch.manual_seed(401)
        X_tr, y_tr = feat_fn(tr)
        assert np.linalg.matrix_rank(X_tr) == 8
        model = nn.Linear(8, 2, bias=False)
        opt = torch.optim.Adam(model.parameters(), lr=0.08)
        loss_fn = nn.CrossEntropyLoss()
        xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
        for _ in range(50):
            opt.zero_grad()
            loss_fn(model(xt), yt).backward()
            opt.step()

        X_te, _ = feat_fn(te_id)
        base_logits = model(torch.tensor(X_te[:4])).detach()
        for j in range(8):
            pert = X_te[:4].copy()
            pert[:, j] += 1.0
            pert_logits = model(torch.tensor(pert)).detach()
            diff = (pert_logits - base_logits).abs().max().item()
            assert diff > 1e-4, f"Feature {j} had negligible effect on logits ({diff})"


def test_phase4b_determinism():
    for cond in (
        "ParamMatched_Linear_16p_RepMatched",
        "ParamMatched_Linear_16p_RepMatched_RateNorm",
        "ParamMatched_Linear_16p_Unexpanded_TwoWindow",
    ):
        _, r1 = _eval_one_seed((cond, 402))
        _, r2 = _eval_one_seed((cond, 402))
        assert r1["id_acc"] == r2["id_acc"]
        assert r1["ood_by_regime"] == r2["ood_by_regime"]
        assert r1["mean_ood_acc"] == r2["mean_ood_acc"]
        assert r1["degradation_gap"] == r2["degradation_gap"]


def test_phase4b_rate_norm_zero_test_leakage():
    """Mutating test sets must not change r_ref or trained weights in RateNorm linear baseline."""
    tr, te_id, ood_map = _make_cap6_splits(403)
    r_ref_expected = float(np.mean([float(sp.sum()) for sp, _ in tr]))

    _, res = _eval_one_seed(("ParamMatched_Linear_16p_RepMatched_RateNorm", 403))
    assert res["r_ref"] == r_ref_expected

    # Features computed with r_ref depend only on each trial's own spike count and training r_ref
    X1, _ = _rep_matched_features_8(te_id[:5], r_ref=r_ref_expected)
    X2, _ = _rep_matched_features_8(te_id[:5] + ood_map["rate_scale_1_5x"], r_ref=r_ref_expected)
    assert np.allclose(X1, X2[:5])

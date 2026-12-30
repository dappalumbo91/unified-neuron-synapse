"""Opt-in evaluation-state isolation for Phase 5 transfer networks (Phase 5C.5 WP1).

Implements three explicit, opt-in evaluation modes without modifying default network
behavior or erasing persistent learned weights/context prototypes:
  1. independent: every evaluation branch forks an identical post-training snapshot of
     model and runtime state (context EMA and all other mutable runtime state).
  2. continuous_stream: context state persists across a declared, recorded sequence of
     task/context transitions.
  3. oracle: oracle-context evaluation runs in its own independent snapshot so it can
     never contaminate inferred-context evaluation.

Historical 5C.3 evaluation order (B60 oracle -> A_post inferred -> A_post oracle) is
preserved as an explicit compatibility stream for reproducibility.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .phase5_transfer import Phase5TransferNetwork, TrialExample
from .phase5_transfer_batched import BatchedPhase5TransferNetwork

EvaluationMode = Literal["independent", "continuous_stream", "oracle"]
AnyPhase5Net = Union[BatchedPhase5TransferNetwork, Phase5TransferNetwork]

_BATCHED_NP_ATTRS = (
    "context_state",
    "context_prototypes",
    "context_counts",
    "feat_ema_mean",
    "feat_ema_var",
    "feat_seen",
    "w_slow",
    "w_fast",
    "w_ctx",
    "w_tag",
    "w_anchor",
    "w_omega",
    "w_consolidated",
    "_w_post_cons_trials",
    "_routing_phase_trials",
    "routing_logits",
    "ctx_routing_logits",
    "routing_importance",
    "routing_anchor",
    "routing_omega",
    "ctx_routing_anchor",
    "routing_consolidated",
    "ro_W",
    "ro_b",
)

_BATCHED_TORCH_ATTRS = (
    "w",
    "v_in",
    "ref_in",
    "v_out",
    "w_a_out",
    "ref_out",
    "soma_ap_g",
    "dcaap_m",
    "dcaap_h",
    "dcaap_r",
    "dcaap_ref",
    "u_stp",
    "x_stp",
    "last_stp_t",
    "s_decay",
    "s_rise",
    "sw_decay",
    "sw_rise",
    "q_t_arr",
    "q_rel",
    "q_wcap",
    "q_valid",
    "q_ptr",
    "stdp_pre",
    "stdp_post",
    "stdp_elig",
)

_SCALAR_NP_ATTRS = (
    "context_state",
    "context_prototypes",
    "context_counts",
    "feat_ema_mean",
    "feat_ema_var",
    "w_slow",
    "w_fast",
    "w_ctx",
    "w_tag",
    "w_anchor",
    "w_omega",
    "routing_logits",
    "ctx_routing_logits",
    "routing_importance",
    "routing_anchor",
    "routing_omega",
    "ctx_routing_anchor",
    "ro_W",
    "ro_b",
)

_SCALAR_PLAIN_ATTRS = (
    "feat_seen",
    "w_consolidated",
    "_w_post_cons_trials",
    "_routing_phase_trials",
    "routing_consolidated",
)


def _hash_arrays(items: List[Tuple[str, Any]]) -> str:
    h = hashlib.sha256()
    for name, val in items:
        h.update(name.encode("utf-8"))
        if val is None:
            h.update(b"<None>")
        elif isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            h.update(str(arr.shape).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.tobytes())
        elif isinstance(val, torch.Tensor):
            arr = np.ascontiguousarray(val.detach().cpu().numpy())
            h.update(str(arr.shape).encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(arr.tobytes())
        else:
            h.update(repr(val).encode("utf-8"))
    return h.hexdigest()


@dataclasses.dataclass
class NetworkStateSnapshot:
    """Immutable copy of all mutable learned and runtime state of a Phase 5 network."""

    network_kind: Literal["batched", "scalar"]
    state_sha256: str
    context_state_sha256: str
    context_state_preview: List[Any]
    _np_state: Dict[str, Optional[np.ndarray]]
    _torch_state: Dict[str, Optional[torch.Tensor]]
    _plain_state: Dict[str, Any]
    _core_state: Optional[Dict[str, Any]] = None


def capture_network_snapshot(net: AnyPhase5Net) -> NetworkStateSnapshot:
    """Capture a complete post-training snapshot without mutating the network."""
    np_state: Dict[str, Optional[np.ndarray]] = {}
    torch_state: Dict[str, Optional[torch.Tensor]] = {}
    plain_state: Dict[str, Any] = {}
    core_state: Optional[Dict[str, Any]] = None

    if isinstance(net, BatchedPhase5TransferNetwork):
        kind: Literal["batched", "scalar"] = "batched"
        for k in _BATCHED_NP_ATTRS:
            if hasattr(net, k):
                v = getattr(net, k)
                np_state[k] = None if v is None else np.array(v, copy=True)
        for k in _BATCHED_TORCH_ATTRS:
            if hasattr(net, k):
                v = getattr(net, k)
                torch_state[k] = None if v is None else v.detach().clone()
    elif isinstance(net, Phase5TransferNetwork):
        kind = "scalar"
        for k in _SCALAR_NP_ATTRS:
            if hasattr(net, k):
                v = getattr(net, k)
                np_state[k] = None if v is None else np.array(v, copy=True)
        for k in _SCALAR_PLAIN_ATTRS:
            if hasattr(net, k):
                plain_state[k] = copy.deepcopy(getattr(net, k))
        core_state = {
            "syn_w": [s.w.detach().clone() for s in net.core.net.synapses],
            "syn_u": [s.u.detach().clone() for s in net.core.net.synapses],
            "syn_x": [s.x.detach().clone() for s in net.core.net.synapses],
            "syn_last_t": [s.last_stp_t_ms.detach().clone() for s in net.core.net.synapses],
            "syn_s_decay": [s.s_decay.detach().clone() for s in net.core.net.synapses],
            "syn_s_rise": [s.s_rise.detach().clone() for s in net.core.net.synapses],
            "syn_sw_decay": [s.sw_decay.detach().clone() for s in net.core.net.synapses],
            "syn_sw_rise": [s.sw_rise.detach().clone() for s in net.core.net.synapses],
            "syn_t_ms": [float(s.t_ms) for s in net.core.net.synapses],
            "syn_queue": [copy.deepcopy(s._queue) for s in net.core.net.synapses],
            "n_v": [n.v.detach().clone() for n in net.core.net.neurons],
            "n_wa": [n.w_a.detach().clone() for n in net.core.net.neurons],
            "n_ref": [n.ref_remaining_ms.detach().clone() for n in net.core.net.neurons],
            "n_sap": [n.soma_ap_g.detach().clone() for n in net.core.net.neurons],
            "n_dm": [n.dcaap_m.detach().clone() for n in net.core.net.neurons],
            "n_dh": [n.dcaap_h.detach().clone() for n in net.core.net.neurons],
            "n_dr": [n.dcaap_r.detach().clone() for n in net.core.net.neurons],
            "n_dref": [n.dcaap_ref.detach().clone() for n in net.core.net.neurons],
            "n_t_ms": [float(n.t_ms) for n in net.core.net.neurons],
        }
    else:
        raise TypeError(f"Unsupported network type: {type(net)}")

    hash_items: List[Tuple[str, Any]] = []
    for k in sorted(np_state):
        hash_items.append(("np:" + k, np_state[k]))
    for k in sorted(torch_state):
        hash_items.append(("pt:" + k, torch_state[k]))
    for k in sorted(plain_state):
        hash_items.append(("pl:" + k, plain_state[k]))
    if core_state is not None:
        for idx, w in enumerate(core_state["syn_w"]):
            hash_items.append((f"core:syn_w:{idx}", w))

    ctx = np_state["context_state"]
    assert ctx is not None
    return NetworkStateSnapshot(
        network_kind=kind,
        state_sha256=_hash_arrays(hash_items),
        context_state_sha256=_hash_arrays([("context_state", ctx)]),
        context_state_preview=np.round(ctx, 6).tolist(),
        _np_state=np_state,
        _torch_state=torch_state,
        _plain_state=plain_state,
        _core_state=core_state,
    )


def restore_network_snapshot(net: AnyPhase5Net, snap: NetworkStateSnapshot) -> None:
    """Restore a Phase 5 network to the exact recorded snapshot state."""
    if isinstance(net, BatchedPhase5TransferNetwork):
        if snap.network_kind != "batched":
            raise ValueError("Snapshot kind mismatch: expected batched")
        for k, v in snap._np_state.items():
            setattr(net, k, None if v is None else np.array(v, copy=True))
        for k, v in snap._torch_state.items():
            setattr(net, k, None if v is None else v.detach().clone())
    elif isinstance(net, Phase5TransferNetwork):
        if snap.network_kind != "scalar":
            raise ValueError("Snapshot kind mismatch: expected scalar")
        for k, v in snap._np_state.items():
            setattr(net, k, None if v is None else np.array(v, copy=True))
        for k, v in snap._plain_state.items():
            setattr(net, k, copy.deepcopy(v))
        assert snap._core_state is not None
        cs = snap._core_state
        for idx, s in enumerate(net.core.net.synapses):
            s.w = cs["syn_w"][idx].detach().clone()
            s.u = cs["syn_u"][idx].detach().clone()
            s.x = cs["syn_x"][idx].detach().clone()
            s.last_stp_t_ms = cs["syn_last_t"][idx].detach().clone()
            s.s_decay = cs["syn_s_decay"][idx].detach().clone()
            s.s_rise = cs["syn_s_rise"][idx].detach().clone()
            s.sw_decay = cs["syn_sw_decay"][idx].detach().clone()
            s.sw_rise = cs["syn_sw_rise"][idx].detach().clone()
            s.t_ms = float(cs["syn_t_ms"][idx])
            s._queue = copy.deepcopy(cs["syn_queue"][idx])
        for idx, n in enumerate(net.core.net.neurons):
            n.v = cs["n_v"][idx].detach().clone()
            n.w_a = cs["n_wa"][idx].detach().clone()
            n.ref_remaining_ms = cs["n_ref"][idx].detach().clone()
            n.soma_ap_g = cs["n_sap"][idx].detach().clone()
            n.dcaap_m = cs["n_dm"][idx].detach().clone()
            n.dcaap_h = cs["n_dh"][idx].detach().clone()
            n.dcaap_r = cs["n_dr"][idx].detach().clone()
            n.dcaap_ref = cs["n_dref"][idx].detach().clone()
            n.t_ms = float(cs["n_t_ms"][idx])
    else:
        raise TypeError(f"Unsupported network type: {type(net)}")


@dataclasses.dataclass(frozen=True)
class EvaluationBranchSpec:
    """One named evaluation episode."""

    name: str
    trials: Any  # Sequence[Sequence[TrialExample]] for batched, Sequence[TrialExample] for scalar
    use_oracle_context: bool = False


def _run_eval(net: AnyPhase5Net, trials: Any, use_oracle_context: bool) -> Any:
    if isinstance(net, BatchedPhase5TransferNetwork):
        return net.evaluate_trials_batch(trials, use_oracle_context=use_oracle_context)
    return net.evaluate_trials(trials, use_oracle_context=use_oracle_context)


def evaluate_independent(
    net: AnyPhase5Net,
    branches: Sequence[EvaluationBranchSpec],
    *,
    snapshot: Optional[NetworkStateSnapshot] = None,
) -> Dict[str, Any]:
    """Mode 1 (Independent): every branch forks the exact same post-training snapshot.

    Branches cannot contaminate one another's context_state or any other mutable state.
    The caller's network is restored to the snapshot on exit.
    """
    snap = capture_network_snapshot(net) if snapshot is None else snapshot
    results: Dict[str, Any] = {}
    branch_audit: List[Dict[str, Any]] = []
    for spec in branches:
        restore_network_snapshot(net, snap)
        pre_snap = capture_network_snapshot(net)
        if pre_snap.state_sha256 != snap.state_sha256:
            raise RuntimeError(f"Snapshot verification failed before branch {spec.name}")
        res = _run_eval(net, spec.trials, use_oracle_context=spec.use_oracle_context)
        post_ctx = np.array(net.context_state, copy=True)
        results[spec.name] = res
        branch_audit.append({
            "name": spec.name,
            "use_oracle_context": bool(spec.use_oracle_context),
            "pre_snapshot_sha256": pre_snap.state_sha256,
            "matches_base_snapshot": pre_snap.state_sha256 == snap.state_sha256,
            "post_context_state_mean": np.round(post_ctx.mean(axis=0) if post_ctx.ndim == 2 else post_ctx, 6).tolist(),
        })
    restore_network_snapshot(net, snap)
    return {
        "mode": "independent",
        "base_snapshot_sha256": snap.state_sha256,
        "base_context_state_sha256": snap.context_state_sha256,
        "branch_order": [b.name for b in branches],
        "branch_audit": branch_audit,
        "results": results,
    }


def evaluate_oracle(
    net: AnyPhase5Net,
    name: str,
    trials: Any,
    *,
    snapshot: Optional[NetworkStateSnapshot] = None,
) -> Dict[str, Any]:
    """Mode 3 (Oracle): run oracle-context evaluation in its own isolated snapshot."""
    out = evaluate_independent(
        net,
        [EvaluationBranchSpec(name=name, trials=trials, use_oracle_context=True)],
        snapshot=snapshot,
    )
    out["mode"] = "oracle"
    out["result"] = out["results"][name]
    return out


def evaluate_continuous_stream(
    net: AnyPhase5Net,
    sequence: Sequence[EvaluationBranchSpec],
    *,
    snapshot: Optional[NetworkStateSnapshot] = None,
    restore_after: bool = True,
) -> Dict[str, Any]:
    """Mode 2 (Continuous-stream): preserve context state across a declared transition sequence."""
    snap = capture_network_snapshot(net) if snapshot is None else snapshot
    restore_network_snapshot(net, snap)
    results: Dict[str, Any] = {}
    sequence_log: List[Dict[str, Any]] = []
    for idx, spec in enumerate(sequence):
        pre_ctx = np.array(net.context_state, copy=True)
        res = _run_eval(net, spec.trials, use_oracle_context=spec.use_oracle_context)
        post_ctx = np.array(net.context_state, copy=True)
        results[spec.name] = res
        sequence_log.append({
            "step": idx,
            "name": spec.name,
            "use_oracle_context": bool(spec.use_oracle_context),
            "pre_context_state_sha256": _hash_arrays([("context_state", pre_ctx)]),
            "post_context_state_sha256": _hash_arrays([("context_state", post_ctx)]),
            "pre_context_state_mean": np.round(pre_ctx.mean(axis=0) if pre_ctx.ndim == 2 else pre_ctx, 6).tolist(),
            "post_context_state_mean": np.round(post_ctx.mean(axis=0) if post_ctx.ndim == 2 else post_ctx, 6).tolist(),
        })
    final_ctx_sha = _hash_arrays([("context_state", np.array(net.context_state, copy=True))])
    if restore_after:
        restore_network_snapshot(net, snap)
    return {
        "mode": "continuous_stream",
        "base_snapshot_sha256": snap.state_sha256,
        "declared_sequence": [
            {"step": i, "name": s.name, "use_oracle_context": bool(s.use_oracle_context)}
            for i, s in enumerate(sequence)
        ],
        "sequence_log": sequence_log,
        "final_context_state_sha256": final_ctx_sha,
        "results": results,
    }


def evaluate_historical_5c3_compat(
    net: AnyPhase5Net,
    test_b: Any,
    test_a: Any,
    *,
    snapshot: Optional[NetworkStateSnapshot] = None,
) -> Dict[str, Any]:
    """Historical compatibility wrapper reproducing the Phase 5C.3 WP-B final eval order:
    B60 oracle -> A_post inferred -> A_post oracle (as a continuous stream).
    """
    out = evaluate_continuous_stream(
        net,
        [
            EvaluationBranchSpec("B60_oracle", test_b, use_oracle_context=True),
            EvaluationBranchSpec("A_post_inferred", test_a, use_oracle_context=False),
            EvaluationBranchSpec("A_post_oracle", test_a, use_oracle_context=True),
        ],
        snapshot=snapshot,
        restore_after=True,
    )
    out["compatibility_label"] = "historical_5c3_wpb_order"
    return out

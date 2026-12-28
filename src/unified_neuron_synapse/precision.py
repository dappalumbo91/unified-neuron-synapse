"""v0.8.0 Phase 1: explicit, configuration-driven numerical precision policy.

Modes (named, explicit):
- cpu_float64: scientific reference. Default for every learning path.
- cuda_float64: verified GPU learning path (v0.7.2 WP1: all 15 Probe 1B gates passed).
- mixed_f32_f64: mixed-precision candidate. float32 is used only for the passive
  synaptic receptor buffers (s_decay, s_rise, sw_decay, sw_rise) and the conductance
  they deliver, which is promoted back to float64 before it reaches the neuron.
  AdEx reset/substep dynamics, membrane state, STP u/x, eligibility traces p/r/e,
  plasticity master weights, A5 updates and w_min/w_max bound checks stay in float64.
- float32_inference_only: pure float32. Online plasticity is refused by default; it can
  only run when allow_diagnostic_float32_learning=True is set explicitly for a diagnostic audit.

Safety rule: float32 online learning is never the default. An unverified or failed
mixed-precision candidate, or float32_inference_only, resolves to the float64 fallback
for online learning (see resolve_learning_dtype / enforce_policy). The verification flag
below records the Phase 1 audit outcome; it is not a new threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import torch

PRECISION_MODES: Tuple[str, ...] = (
    "cpu_float64",
    "cuda_float64",
    "mixed_f32_f64",
    "float32_inference_only",
)

DEFAULT_PRECISION_MODE = "cpu_float64"
VERIFIED_LEARNING_MODES: Tuple[str, ...] = ("cpu_float64", "cuda_float64")

# Outcome of the v0.8.0 Phase 1 mixed-precision audit against the frozen v0.7.2 WP1 gates
# (docs/validation/V0_8_0_PHASE1_PRECISION_AUDIT.json). Updated only from that audit.
# v0.8.0 Phase 1: passed all applicable frozen gates on CPU and CUDA across seeds 201-205.
# Optional mode only; cpu_float64 remains the default.
MIXED_PRECISION_VERIFIED: bool = True


class PrecisionPolicyError(RuntimeError):
    """Raised when a precision policy would allow unsafe float32 online learning."""


@dataclass(frozen=True)
class PrecisionPolicy:
    """Explicit precision policy. mode defaults to the cpu_float64 scientific reference."""

    mode: str = DEFAULT_PRECISION_MODE
    allow_diagnostic_float32_learning: bool = False

    def __post_init__(self) -> None:
        if self.mode not in PRECISION_MODES:
            raise ValueError(f"Unknown precision mode {self.mode!r}; expected one of {PRECISION_MODES}")

    @property
    def device_kind(self) -> str:
        return "cuda" if self.mode == "cuda_float64" else "cpu"

    @property
    def state_dtype(self) -> torch.dtype:
        """Dtype of neuron state, STP, eligibility, master weights and bound checks."""
        return torch.float32 if self.mode == "float32_inference_only" else torch.float64

    @property
    def state_dtype_name(self) -> str:
        return "float32" if self.state_dtype == torch.float32 else "float64"

    @property
    def synaptic_buffer_dtype(self) -> torch.dtype:
        """Dtype of passive synaptic receptor buffers."""
        if self.mode in ("mixed_f32_f64", "float32_inference_only"):
            return torch.float32
        return torch.float64

    @property
    def is_mixed(self) -> bool:
        return self.mode == "mixed_f32_f64"

    @property
    def online_learning_allowed(self) -> bool:
        if self.mode == "float32_inference_only":
            return bool(self.allow_diagnostic_float32_learning)
        return True

    def allocation(self) -> Dict[str, str]:
        """Map of which state runs in which precision."""
        s = self.state_dtype_name
        b = "float32" if self.synaptic_buffer_dtype == torch.float32 else "float64"
        return {
            "neuron_membrane_state_and_adex_reset_substeps": s,
            "adaptation_w_ais": s,
            "stp_u_x": s,
            "eligibility_p_r_e": s,
            "plasticity_master_weights": s,
            "a5_updates_and_weight_bound_checks": s,
            "passive_synaptic_receptor_buffers": b,
            "delivered_conductance_to_neuron": s,
        }

    def with_diagnostic_float32_learning(self, allow: bool = True) -> "PrecisionPolicy":
        return replace(self, allow_diagnostic_float32_learning=bool(allow))


def coerce_precision_policy(policy: "PrecisionPolicy | str | None") -> Optional[PrecisionPolicy]:
    """Accept None, a mode name, or a PrecisionPolicy; return a policy or None."""
    if policy is None:
        return None
    if isinstance(policy, PrecisionPolicy):
        return policy
    if isinstance(policy, str):
        return PrecisionPolicy(mode=policy)
    raise TypeError(f"precision_policy must be None, str or PrecisionPolicy, got {type(policy).__name__}")


def default_precision_policy() -> PrecisionPolicy:
    return PrecisionPolicy(mode=DEFAULT_PRECISION_MODE)


@dataclass(frozen=True)
class PrecisionResolution:
    requested_mode: str
    effective_mode: str
    learning_dtype: str
    fallback_applied: bool
    reason: str


def resolve_learning_dtype(
    policy: "PrecisionPolicy | str | None" = None,
    *,
    online_learning: bool = True,
    device: Optional[str] = None,
) -> PrecisionResolution:
    """Resolve the precision used for online learning.

    - No policy -> cpu_float64 (scientific reference default).
    - cpu_float64 / cuda_float64 -> float64.
    - mixed_f32_f64 -> float64 fallback unless the Phase 1 audit verified it
      (MIXED_PRECISION_VERIFIED); sensitive learning state is float64 either way.
    - float32_inference_only -> float64 fallback for online learning unless the
      diagnostic override is set explicitly.
    """
    pol = coerce_precision_policy(policy) or default_precision_policy()
    fallback_mode = "cuda_float64" if (device is not None and str(device).startswith("cuda")) else "cpu_float64"
    if pol.mode in VERIFIED_LEARNING_MODES:
        return PrecisionResolution(pol.mode, pol.mode, "float64", False, "verified float64 learning path")
    if pol.mode == "mixed_f32_f64":
        if MIXED_PRECISION_VERIFIED:
            return PrecisionResolution(pol.mode, pol.mode, "float64", False, "mixed precision verified by Phase 1 audit")
        return PrecisionResolution(
            pol.mode, fallback_mode, "float64", True,
            "mixed_f32_f64 is not verified for online learning; float64 fallback retained",
        )
    if not online_learning:
        return PrecisionResolution(pol.mode, pol.mode, "float32", False, "float32 inference (no online plasticity)")
    if pol.allow_diagnostic_float32_learning:
        return PrecisionResolution(
            pol.mode, pol.mode, "float32", False,
            "diagnostic override: float32 online learning explicitly enabled for audit only",
        )
    return PrecisionResolution(
        pol.mode, fallback_mode, "float64", True,
        "float32_inference_only disallows online plasticity; float64 fallback retained",
    )


def enforce_policy(
    policy: "PrecisionPolicy | str | None" = None,
    *,
    online_learning: bool = True,
    raise_on_violation: bool = False,
) -> PrecisionResolution:
    """Guard against unsafe float32 online learning.

    Returns the resolution (fallback_applied is set when the float64 fallback is required).
    With raise_on_violation=True a blocked float32 online-learning request raises
    PrecisionPolicyError instead of falling back.
    """
    res = resolve_learning_dtype(policy, online_learning=online_learning)
    pol = coerce_precision_policy(policy)
    if (
        raise_on_violation
        and online_learning
        and pol is not None
        and pol.mode == "float32_inference_only"
        and not pol.allow_diagnostic_float32_learning
    ):
        raise PrecisionPolicyError(
            "float32_inference_only does not permit online plasticity; use cpu_float64 or cuda_float64, "
            "or set allow_diagnostic_float32_learning=True explicitly for a diagnostic audit."
        )
    return res


def check_online_learning_allowed(policy: Optional[PrecisionPolicy]) -> None:
    """Runtime guard used by code paths that apply online weight updates."""
    if policy is not None and not policy.online_learning_allowed:
        raise PrecisionPolicyError(
            "Online plasticity is disabled under precision mode 'float32_inference_only'. "
            "Use cpu_float64 or cuda_float64 for learning, or set "
            "allow_diagnostic_float32_learning=True explicitly for a diagnostic audit."
        )

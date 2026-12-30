"""Passive, opt-in cognitive electrophysiology and load telemetry (Phase 5C.5 WP3)."""
from .cognitive_observer import (
    CognitiveTelemetryObserver,
    TelemetryTrialRecord,
    compute_spectral_proxies,
    correlate_activity_with_outcome,
)

__all__ = [
    "CognitiveTelemetryObserver",
    "TelemetryTrialRecord",
    "compute_spectral_proxies",
    "correlate_activity_with_outcome",
]

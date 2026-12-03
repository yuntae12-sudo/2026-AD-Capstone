"""Trajectory-check outcome and failure details."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    valid: bool
    reason: str
    checked_samples: int = 0
    max_position_error_m: float = 0.0
    max_speed_error_mps: float = 0.0
    violations: tuple[str, ...] = ()
    first_failure: dict | None = None
    sweep_diagnostics: dict | None = None

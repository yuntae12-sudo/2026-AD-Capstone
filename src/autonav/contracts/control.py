"""State shared by the vehicle model, PD controller and trajectory checker."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Ego:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    acceleration_valid: bool
    yaw: float
    length: float
    width: float
    prediction_deceleration_mps2: float = 0.0
    prediction_acceleration_mps2: float = 0.0

    @property
    def speed(self):
        return float(np.linalg.norm(self.velocity))


@dataclass(frozen=True)
class PDMemory:
    previous_e_y: float = 0.0
    previous_e_v: float = 0.0
    filtered_de_y: float = 0.0
    filtered_de_v: float = 0.0
    last_a: float = 0.0
    last_kappa: float = 0.0
    errors_valid: bool = False
    applied_control_valid: bool = False


@dataclass(frozen=True)
class TrackingError:
    """Measured post-step error against the trajectory actually executed."""

    proposal_id: str
    generated_tick: int
    reference_time_s: float
    position_m: float
    speed_mps: float
    heading_deg: float | None

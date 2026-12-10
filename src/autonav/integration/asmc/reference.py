"""ASMC sampled control references consumed by the unchanged common PD.

This is a controller input, not a quintic WaypointProposal or a safety
certificate. Velocity and yaw are ASMC's explicit reference fields; velocity
is not obtained by differentiating piecewise-linear sampled XY.
"""
from dataclasses import dataclass, replace
import numpy as np

from autonav.contracts.planning import DT, Source
from autonav.control.pd import pd_control, emergency


def box_center_vehicle_shape(length, width):
    """Native ASMC extents for the actual WOMD center-referenced vehicle.

    rear_overhang is the native field for reference-point-to-rear-bumper
    distance. The same distance must be supplied to ASMC's AVOID config;
    retaining the original MORAI 0.79 m would change the represented body.
    This mapping does not choose safety margins or lane widths.
    """
    if not np.isfinite(length) or not np.isfinite(width) or min(length, width) <= 0:
        raise ValueError('finite positive measured vehicle geometry required')
    return dict(length=float(length), width=float(width),
                rear_overhang=float(length) / 2, road_outer_width=float(width))


@dataclass(frozen=True)
class ASMCReference:
    """Columns: x, y, yaw, curvature, speed, diagnostic acceleration (SI)."""
    points: np.ndarray
    sample_dt: float
    source_time: float
    reference_point: str

    def __post_init__(self):
        points = np.array(self.points, dtype=np.float64, copy=True)
        if points.ndim != 2 or points.shape[1] != 6 or len(points) < 1:
            raise ValueError('ASMC reference requires six-field samples')
        if not np.all(np.isfinite(points)) or np.any(points[:, 4] < 0):
            raise ValueError('ASMC reference must be finite and forward-only')
        if len(points) == 1 and points[0, 4] > 1e-6:
            raise ValueError('one-point ASMC reference must be a native stop trajectory')
        if not np.isfinite(self.sample_dt) or self.sample_dt <= 0:
            raise ValueError('ASMC sample_dt must be finite and positive')
        if not np.isfinite(self.source_time) or self.source_time < 0:
            raise ValueError('ASMC source_time must be episode-relative model time')
        if self.reference_point != 'BOX_CENTER':
            raise ValueError('ASMC vehicle geometry/reference point must explicitly match BOX_CENTER')
        points.flags.writeable = False
        object.__setattr__(self, 'points', points)

    @property
    def is_stop(self):
        # Original MessageConverter::ConvertTrajectory: one finite,
        # nonnegative-velocity sample at <= 1e-6 is STOP_TRAJECTORY.
        return len(self.points) == 1

    @property
    def start(self):
        return self.source_time

    @property
    def end(self):
        return self.source_time + (len(self.points) - 1) * self.sample_dt

    def require_current(self, tick):
        if type(tick) is not int or tick < 0:
            raise ValueError('nonnegative integer model tick required')
        now = tick * DT
        if now < self.start - 1e-9:
            raise ValueError('ASMC reference is from a future model time')
        if not self.is_stop and now >= self.end - 1e-9:
            raise ValueError('ASMC reference horizon exhausted; regenerate or invoke explicit stop handling')

    def sample(self, times):
        """Original ASMC index clamping and shortest-angle interpolation.

        Clamping only reproduces sampling behavior. require_current separately
        prevents consuming an exhausted path as a newly generated reference.
        """
        times = np.asarray(times, dtype=np.float64)
        if np.any(~np.isfinite(times)):
            raise ValueError('reference query time must be finite')
        index = np.clip((times - self.start) / self.sample_dt, 0, len(self.points) - 1)
        first = np.floor(index).astype(int)
        second = np.minimum(first + 1, len(self.points) - 1)
        fraction = index - first
        delta = self.points[second] - self.points[first]
        angle = delta[..., 2]
        wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
        # ASMC normalizeAngle retains positive pi at that exact tie.
        delta[..., 2] = np.where((wrapped == -np.pi) & (angle > 0), np.pi, wrapped)
        return self.points[first] + fraction[..., None] * delta

    def evaluate(self, times, derivative=0):
        sample = self.sample(times)
        if derivative == 0:
            return sample[..., :2]
        if derivative == 1:
            return sample[..., 4, None] * np.stack(
                [np.cos(sample[..., 2]), np.sin(sample[..., 2])], axis=-1)
        raise ValueError('ASMC control reference exposes position and explicit reference velocity only')

    def yaw(self, time):
        return float(self.sample(time)[2])

    def yaws(self, times):
        return self.sample(times)[..., 2]


def track_asmc_reference(reference, ego, memory, tick, *, longitudinal_kp):
    """Call common PD; caller retains lifecycle, invalid-plan and safety duties."""
    if not isinstance(reference, ASMCReference):
        raise TypeError('validated ASMCReference required')
    reference.require_current(tick)
    if reference.is_stop:
        # A freshly published stop intent may reuse old geometry. The native
        # bridge emits only this cycle's publications; its receipt timeout
        # and failure flags are checked by the caller before reaching here.
        control, updated = emergency(ego, memory, tick)
        if ego.speed <= 0.2:
            control = replace(control, source=Source.HOLD, limit_override_reason=None)
        return control, updated
    return pd_control(reference, ego, memory, tick, Source.NEW,
                      longitudinal_kp=longitudinal_kp)

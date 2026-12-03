"""Quintic interpolation, common PD and conservative finite-horizon checks.

No feedforward and no learned controller. Sweeps are discrete numerical checks,
not a continuous safety certificate. The virtual model matches Waymax's
InvertibleBicycleModel equations, including independent initial vx/vy and yaw.
"""

from dataclasses import dataclass, replace

import numpy as np

from autonav.contracts.planning import ControlCommand, DT, Source, WaypointProposal
from autonav.environment.womd_control.geometry import box, overlaps, project, wrap
from autonav.environment.womd_control.interpolation import current_interpolation, validate_interpolation, knot_derivatives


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
class CheckResult:
    valid: bool
    reason: str
    checked_samples: int = 0
    max_position_error_m: float = 0.0
    max_speed_error_mps: float = 0.0
    violations: tuple[str, ...] = ()
    first_failure: dict | None = None
    sweep_diagnostics: dict | None = None


@dataclass(frozen=True)
class TrackingError:
    """Measured post-step error against the trajectory actually executed."""

    proposal_id: str
    generated_tick: int
    reference_time_s: float
    position_m: float
    speed_mps: float
    heading_deg: float | None


def tracking_error(trajectory, ego, time):
    if (
        trajectory is None
        or not np.isfinite(np.r_[ego.position, ego.velocity, ego.yaw]).all()
    ):
        return None
    reference_speed = float(np.linalg.norm(trajectory.evaluate(time, 1)))
    return TrackingError(
        trajectory.proposal.proposal_id,
        trajectory.proposal.generated_tick,
        time,
        float(np.linalg.norm(ego.position - trajectory.evaluate(time))),
        abs(ego.speed - reference_speed),
        (
            float(np.degrees(abs(wrap(ego.yaw - trajectory.yaw(time)))))
            if min(ego.speed, reference_speed) >= 0.01
            else None
        ),
    )


class Trajectory:
    def __init__(self, proposal: WaypointProposal, *, interpolation_method=None, align_stationary_suffix=True,
                 model_stationary_suffix=None):
        self.stationary_alignment_enabled = bool(align_stationary_suffix)
        self.interpolation_method = validate_interpolation(current_interpolation() if interpolation_method is None else interpolation_method)
        self.proposal = proposal
        self.start = proposal.generated_tick * DT
        self.end = self.start + 3.0
        p = np.vstack([proposal.anchor_world_xy, proposal.xy_world]).copy()
        v, a = knot_derivatives(p, proposal.anchor_velocity_world,
                                proposal.anchor_acceleration_world, self.interpolation_method)
        # Only a terminal near-stationary suffix may be aligned (<= 1 mm).
        self.edited_indices = ()
        self.max_edit_m = 0.0
        if model_stationary_suffix is not None:
            # An affine model of one already observed alignment regime. This
            # is solver-only; environment._check rejects unaligned models.
            first, use_anchor = model_stationary_suffix
            if self.stationary_alignment_enabled or not 1 <= first <= 28:
                raise ValueError('fixed suffix is only valid for candidate models')
            old = p[first:].copy()
            p[first:] = p[0] if use_anchor else p[first]
            v, a = knot_derivatives(p, proposal.anchor_velocity_world,
                                    proposal.anchor_acceleration_world, self.interpolation_method)
            v[first:], a[first:] = 0, 0
            self.edited_indices = tuple(range(first, 31))
            self.max_edit_m = float(np.max(np.linalg.norm(old-p[first:], axis=1)))
        for first in range(1, 29) if self.stationary_alignment_enabled else ():
            if np.max(np.linalg.norm(p[first:] - p[first], axis=1)) <= 0.001:
                # A short spatial suffix is not necessarily stationary: a
                # braking curve can still have nonzero velocity/acceleration.
                # Snapping that suffix and forcing its derivatives to zero
                # introduces an artificial jerk spike at its entrance.
                # Align numerical rest only; otherwise preserve the proposal.
                if (np.max(np.linalg.norm(v[first:], axis=1)) > 0.001
                        or np.max(np.linalg.norm(a[first:], axis=1)) > 0.01):
                    continue
                old = p[first:].copy()
                if (
                    first == 1
                    and np.max(np.linalg.norm(p[1:] - p[0], axis=1)) <= 0.001
                    and np.linalg.norm(v[0]) <= 0.001
                    and np.linalg.norm(a[0]) <= 0.01
                ):
                    p[first:] = p[0]
                else:
                    p[first:] = p[first]
                self.max_edit_m = float(np.max(np.linalg.norm(old - p[first:], axis=1)))
                self.edited_indices = tuple(range(first, 31))
                # Recompute the neighboring finite difference after editing.
                v, a = knot_derivatives(p, proposal.anchor_velocity_world,
                                        proposal.anchor_acceleration_world, self.interpolation_method)
                v[first:], a[first:] = 0, 0
                break
        c = np.zeros((30, 2, 6), np.float64)
        c[:, :, 0], c[:, :, 1], c[:, :, 2] = p[:-1], v[:-1] * DT, a[:-1] * DT**2 / 2
        rhs = np.stack(
            [
                p[1:] - p[:-1] - v[:-1] * DT - a[:-1] * DT**2 / 2,
                (v[1:] - v[:-1]) * DT - a[:-1] * DT**2,
                (a[1:] - a[:-1]) * DT**2,
            ],
            axis=-1,
        )
        inverse = np.linalg.inv(np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], float))
        c[:, :, 3:] = rhs @ inverse.T
        self.coefficients = c

    def evaluate(self, times, derivative=0):
        times = np.asarray(times, np.float64)
        if np.any(times < self.start - 1e-9) or np.any(times > self.end + 1e-9):
            raise ValueError("trajectory extrapolation forbidden")
        t = np.clip((times - self.start) / DT, 0, 30)
        i = np.minimum(np.floor(t).astype(int), 29)
        z = t - i
        coefficients = self.coefficients[i].copy()
        for _ in range(derivative):
            coefficients = (
                coefficients[..., 1:] * np.arange(1, coefficients.shape[-1]) / DT
            )
        return np.sum(
            coefficients * z[..., None, None] ** np.arange(coefficients.shape[-1]),
            axis=-1,
        )

    def yaw(self, time):
        return float(self.yaws(np.array([time], np.float64))[0])

    def yaws(self, times):
        times = np.asarray(times, np.float64)
        velocity = self.evaluate(times, 1)
        # Body heading is independent of the measured vx/vy anchor. Below the
        # contract's moving-heading threshold, tiny drift must not rotate the
        # vehicle OBB. Preserve the velocity/acceleration vectors unmodified;
        # only heading carries the last valid heading (or actual anchor yaw).
        moving = np.linalg.norm(velocity, axis=-1) >= 0.01
        result = np.arctan2(velocity[:, 1], velocity[:, 0])
        indices = np.flatnonzero(~moving)
        if len(indices):
            previous = times[indices, None] - np.arange(1, 32) * DT
            past_velocity = self.evaluate(np.maximum(previous, self.start), 1)
            valid = (previous >= self.start - 1e-9) & (
                np.linalg.norm(past_velocity, axis=-1) >= 0.01
            )
            most_recent = np.argmax(valid, axis=1)
            chosen = past_velocity[np.arange(len(indices)), most_recent]
            result[indices] = np.where(
                valid.any(axis=1),
                np.arctan2(chosen[:, 1], chosen[:, 0]),
                self.proposal.anchor_yaw,
            )
        return result


def advance(ego, acceleration, curvature, duration=DT):
    distance = ego.speed * duration + 0.5 * acceleration * duration**2
    yaw = wrap(ego.yaw + curvature * distance)
    heading = np.array([np.cos(ego.yaw), np.sin(ego.yaw)])
    position = (
        ego.position
        + ego.velocity * duration
        + 0.5 * acceleration * heading * duration**2
    )
    velocity = (ego.speed + acceleration * duration) * np.array(
        [np.cos(yaw), np.sin(yaw)]
    )
    return Ego(
        position,
        velocity,
        (velocity - ego.velocity) / max(duration, 1e-12),
        True,
        float(yaw),
        ego.length,
        ego.width,
    )


def pd_control(trajectory, ego, memory, tick, source=Source.NEW, *, longitudinal_kp=6.0):
    if not np.isfinite(longitudinal_kp) or longitudinal_kp <= 0:
        raise ValueError('longitudinal_kp must be positive and finite')
    now = tick * DT
    v_ref = np.linalg.norm(trajectory.evaluate(min(now + DT, trajectory.end), 1))
    preview = np.clip(2 / max(ego.speed, 1), 0.3, 1.0)
    target_time = min(now + preview, trajectory.end)
    delta = trajectory.evaluate(target_time) - ego.position
    length = max(float(np.linalg.norm(delta)), 1.0)
    e_y = -np.sin(ego.yaw) * delta[0] + np.cos(ego.yaw) * delta[1]
    e_v = float(v_ref - ego.speed)
    e_heading = wrap(trajectory.yaw(target_time) - ego.yaw)
    de_y = (
        0.5 * memory.filtered_de_y + 0.5 * (e_y - memory.previous_e_y) / DT
        if memory.errors_valid
        else 0.0
    )
    de_v = (
        0.5 * memory.filtered_de_v + 0.5 * (e_v - memory.previous_e_v) / DT
        if memory.errors_valid
        else 0.0
    )
    a_raw = longitudinal_kp * e_v + 0.1 * de_v
    k_raw = (
        e_y / length**2
        + 0.5 * e_heading / length
        + 0.1 * de_y / (max(ego.speed, 1) * length)
    )
    a_jerk = np.clip(a_raw, memory.last_a - 2, memory.last_a + 2)
    a = float(np.clip(a_jerk, max(-6, -ego.speed / DT), 6))
    k = float(
        np.clip(
            np.clip(k_raw, memory.last_kappa - 0.05, memory.last_kappa + 0.05),
            -0.3,
            0.3,
        )
    )
    reason = (
        "NONREVERSE_OVERRIDES_JERK"
        if a < memory.last_a - 2 - 1e-9 or a > memory.last_a + 2 + 1e-9
        else None
    )
    control = ControlCommand(
        tick, a, k, source, bool(abs(a - a_raw) > 1e-9 or abs(k - k_raw) > 1e-9), reason
    )
    updated = PDMemory(float(e_y), e_v, float(de_y), float(de_v), a, k, True, True)
    return control, updated


def emergency(ego, memory, tick):
    a = -min(6.0, ego.speed / DT)
    k = memory.last_kappa if ego.speed > 1e-9 else 0.0
    control = ControlCommand(tick, a, k, Source.EMERGENCY, True, "EMERGENCY_BRAKING")
    return control, replace(
        memory, last_a=a, last_kappa=k, errors_valid=False, applied_control_valid=True
    )


class SceneObjects:
    """One immutable snapshot for all sweep samples of a candidate."""

    def __init__(self, objects):
        self.positions = np.array([o.position for o in objects], np.float64).reshape(
            -1, 2
        )
        self.velocities = np.array([o.velocity for o in objects], np.float64).reshape(
            -1, 2
        )
        self.diagonals = np.array([np.hypot(o.length, o.width) for o in objects])
        self.corners = np.array(
            [box(np.zeros(2), o.yaw, o.length, o.width) for o in objects]
        ).reshape(-1, 4, 2)
        self.max_speed = max((o.speed for o in objects), default=0.0)
        self.decelerations = np.array([o.prediction_deceleration_mps2 for o in objects])
        self.accelerations = np.array([o.prediction_acceleration_mps2 for o in objects])
        if np.any(~np.isfinite(self.decelerations)) or np.any(self.decelerations < 0):
            raise ValueError('invalid prediction deceleration')
        if (np.any(~np.isfinite(self.accelerations)) or np.any(self.accelerations < 0)
                or np.any((self.accelerations>0)&(self.decelerations>0))):
            raise ValueError('invalid or conflicting prediction acceleration')

    def max_speed_at(self, elapsed):
        # Braking preserves the previous conservative initial-speed bound.
        # Positive acceleration must increase sweep density over the horizon.
        speeds=np.linalg.norm(self.velocities,axis=1)+self.accelerations*max(0.,float(elapsed))
        return float(np.max(speeds,initial=0.))

    def positions_at(self, elapsed):
        if not np.any(self.decelerations) and not np.any(self.accelerations):
            return self.positions + self.velocities * elapsed
        speeds = np.linalg.norm(self.velocities, axis=1)
        duration = np.minimum(float(elapsed), np.divide(speeds, self.decelerations,
            out=np.full_like(speeds, np.inf), where=self.decelerations > 0))
        distance = speeds*duration-.5*self.decelerations*duration**2+.5*self.accelerations*float(elapsed)**2
        return self.positions + self.velocities*np.divide(distance, speeds,
            out=np.zeros_like(speeds), where=speeds > 0)[:, None]


def _scene_check(ego, route, objects, elapsed):
    if not route.contains(ego.position, ego.yaw, ego.length, ego.width, 0.1):
        return "PREDICTED_OFFROAD"
    ego_box = box(ego.position, ego.yaw, ego.length, ego.width, 0.3)
    if not isinstance(objects, SceneObjects):
        objects = SceneObjects(objects)
    positions = objects.positions_at(elapsed)
    radii = 0.5 * (np.hypot(ego.length + 0.6, ego.width + 0.6) + objects.diagonals)
    # Broad phase may admit extra near-boundary pairs; the original scalar norm
    # is still authoritative, avoiding a reduction-order change at contact.
    padding = 32 * np.finfo(np.float64).eps * np.maximum(radii, 1)
    close = np.flatnonzero(
        np.linalg.norm(positions - ego.position, axis=1) <= radii + padding
    )
    for index in close:
        if np.linalg.norm(positions[index] - ego.position) <= radii[index] and overlaps(
            ego_box, positions[index] + objects.corners[index]
        ):
            return "PREDICTED_COLLISION"
    return None


def _scene_checks(poses, route, objects, elapsed):
    """Batch identical discrete samples; no interpolation or sample removal."""
    rectangles = np.array(
        [box(p.position, p.yaw, p.length, p.width, 0.1) for p in poses]
    )
    contained = route.contains_many(rectangles)
    reasons = [None if good else "PREDICTED_OFFROAD" for good in contained]
    for i in np.flatnonzero(contained):
        p = poses[i]
        ego_box = box(p.position, p.yaw, p.length, p.width, 0.3)
        positions = objects.positions_at(elapsed[i])
        radii = 0.5 * (np.hypot(p.length + 0.6, p.width + 0.6) + objects.diagonals)
        padding = 32 * np.finfo(np.float64).eps * np.maximum(radii, 1)
        for j in np.flatnonzero(
            np.linalg.norm(positions - p.position, axis=1) <= radii + padding
        ):
            if np.linalg.norm(positions[j] - p.position) <= radii[j] and overlaps(
                ego_box, positions[j] + objects.corners[j]
            ):
                reasons[i] = "PREDICTED_COLLISION"
                break
    return reasons


def _following_order(poses, route, target, elapsed):
    """Keep the ego's physical front behind the bound target's physical rear.

    Desired time-gap is a reward target, not a hard acceptance threshold.
    Project actual OBB corners so lateral offset/yaw cannot conceal passing.
    The common collision test independently retains its preventive margin.
    """
    ego_boxes = np.array([box(p.position, p.yaw, p.length, p.width) for p in poses])
    target_boxes = (
        box(target.position, target.yaw, target.length, target.width)[None]
        + np.asarray(elapsed)[:, None, None] * target.velocity
    )
    ego_s = route.project_many(ego_boxes.reshape(-1, 2))[0].reshape(-1, 4)
    target_s = route.project_many(target_boxes.reshape(-1, 2))[0].reshape(-1, 4)
    return np.min(target_s, axis=1) >= np.max(ego_s, axis=1)


def _reference_kinematics(trajectory, tick, max_other_speed=0.0):
    """Shared production sampling/extrema/kinematics, also used by sampler gates."""
    now = tick * DT
    if now + DT > trajectory.end + 1e-9:
        return CheckResult(False, "OLD_PLAN_EXPIRED")
    probe = np.arange(now, trajectory.end + 0.001, 0.02)
    # Include interior extrema of speed^2, not only the regular time grid.
    extrema = []
    for index, c in enumerate(trajectory.coefficients):
        vx = c[0, 1:] * np.arange(1, 6) / DT
        vy = c[1, 1:] * np.arange(1, 6) / DT
        speed2 = np.polynomial.polynomial.polyadd(
            np.polynomial.polynomial.polymul(vx, vx),
            np.polynomial.polynomial.polymul(vy, vy),
        )
        for root in np.polynomial.polynomial.polyroots(
            np.polynomial.polynomial.polyder(speed2)
        ):
            if abs(root.imag) < 1e-8 and 0 < root.real < 1:
                t = trajectory.start + (index + root.real) * DT
                if now <= t <= trajectory.end:
                    extrema.append(t)
    probe = np.unique(np.r_[probe, extrema])
    max_speed = max(
        15.0, float(np.linalg.norm(trajectory.evaluate(probe, 1), axis=-1).max())
    )
    max_other = max_other_speed
    interval = min(
        0.02,
        0.1 / max(max_speed + max_other, 1),
        np.deg2rad(2) / max(0.3 * max_speed, 1e-9),
    )
    sweep_diagnostics = dict(
        estimated_ego_max_speed_mps=max_speed,
        estimated_other_max_speed_mps=max_other,
        required_interval_s=float(interval),
        minimum_supported_interval_s=0.002,
    )
    if interval < 0.002 - 1e-12:
        return CheckResult(False, "UNRESOLVED_SWEEP", sweep_diagnostics=sweep_diagnostics)
    times = np.linspace(
        now, trajectory.end, int(np.ceil((trajectory.end - now) / interval)) + 1
    )
    # Include both sides of every knot; jerk can be discontinuous for C2 paths.
    knots = (
        np.arange(max(1, int(round((now - trajectory.start) / DT))), 30) * DT
        + trajectory.start
    )
    extras = np.concatenate([knots - 1e-8, knots, knots + 1e-8])
    times = np.unique(
        np.r_[times, extrema, extras[(extras >= now) & (extras <= trajectory.end)]]
    )
    position = trajectory.evaluate(times)
    v, a, j = [trajectory.evaluate(times, d) for d in (1, 2, 3)]
    speed = np.linalg.norm(v, axis=1)
    moving = speed >= 0.01
    denom = np.maximum(speed, 0.01)
    cross_va = v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]
    dot_va = np.sum(v * a, axis=1)
    at = dot_va / denom
    alat = cross_va / denom
    kappa = cross_va / denom**3
    jerk = (
        np.sum(a * a, axis=1) + np.sum(v * j, axis=1)
    ) / denom - dot_va**2 / denom**3
    krate = (
        v[:, 0] * j[:, 1] - v[:, 1] * j[:, 0]
    ) / denom**3 - 3 * cross_va * dot_va / denom**5
    specs = (
        ("tangential_acceleration", np.abs(at), moving, 6.0, "m/s^2"),
        ("lateral_acceleration", np.abs(alat), moving, 4.0, "m/s^2"),
        ("curvature", np.abs(kappa), moving, 0.3, "1/m"),
        ("tangential_jerk", np.abs(jerk), moving, 20.0, "m/s^3"),
        ("curvature_rate", np.abs(krate), moving, 0.5, "1/(m*s)"),
        ("low_speed_vector_acceleration", np.linalg.norm(a, axis=1), ~moving, 6.0, "m/s^2"),
        ("low_speed_vector_jerk", np.linalg.norm(j, axis=1), ~moving, 20.0, "m/s^3"),
    )
    violations, first_failure = [], None
    for name, values, applicable, limit, unit in specs:
        indices = np.flatnonzero(applicable & (values > limit + 1e-6))
        if not len(indices):
            continue
        violations.append(name)
        index = int(indices[0])
        if first_failure is None or times[index] < first_failure["trajectory_time_s"]:
            first_failure = dict(
                constraint=name,
                sample_index=index,
                trajectory_time_s=float(times[index]),
                time_from_now_s=float(times[index] - now),
                position_world_xy_m=position[index].tolist(),
                measured_value=float(values[index]),
                limit_value=limit,
                unit=unit,
                comparison="greater_than",
            )
    violations = tuple(violations)
    if violations:
        return CheckResult(False, "KINEMATIC_LIMIT", len(times), violations=violations,
                           first_failure=first_failure, sweep_diagnostics=sweep_diagnostics)
    return times, interval, position, v, speed


def _failure_at(reason, index, times, positions, *, now_s=None, constraint=None,
                value=None, limit=None, unit=None, comparison=None):
    base_time = float(times[0]) if now_s is None else float(now_s)
    failure = dict(
        constraint=constraint or reason,
        sample_index=int(index),
        trajectory_time_s=float(times[index]),
        time_from_now_s=float(times[index] - base_time),
        position_world_xy_m=np.asarray(positions[index], dtype=np.float64).tolist(),
    )
    if value is not None:
        failure["measured_value"] = float(value)
    if limit is not None:
        failure["limit_value"] = float(limit)
    if unit is not None:
        failure["unit"] = unit
    if comparison is not None:
        failure["comparison"] = comparison
    return failure


def check_trajectory(trajectory, ego, route, objects, memory, tick, follow_target=None, *, longitudinal_kp=6.0):
    objects = SceneObjects(objects)
    reference = _reference_kinematics(trajectory, tick, objects.max_speed_at(trajectory.end-tick*DT))
    if isinstance(reference, CheckResult):
        return reference
    times, interval, position, v, speed = reference
    now = tick * DT
    route_s, _, tangents = route.project_many(position)
    limits = route.speed_limits_at(route_s)
    poses = [
        replace(ego, position=p, velocity=velocity, yaw=float(yaw))
        for p, velocity, yaw in zip(position, v, trajectory.yaws(times))
    ]
    reasons = _scene_checks(poses, route, objects, times - now)
    following = (
        _following_order(poses, route, follow_target, times - now)
        if follow_target is not None
        else None
    )
    for index, (velocity, s) in enumerate(zip(v, speed)):
        if s > min(limits[index], 15) + 1e-6:
            limit = min(float(limits[index]), 15.0)
            return CheckResult(
                False, "KINEMATIC_LIMIT", len(times), violations=("speed_limit",),
                first_failure=_failure_at("KINEMATIC_LIMIT", index, times, position,
                    constraint="speed_limit", value=s, limit=limit, unit="m/s",
                    comparison="greater_than"),
            )
        along_speed = float(np.dot(tangents[index], velocity))
        if along_speed < -0.01:
            return CheckResult(
                False, "KINEMATIC_LIMIT", len(times), violations=("reverse_velocity",),
                first_failure=_failure_at("KINEMATIC_LIMIT", index, times, position,
                    constraint="reverse_velocity", value=along_speed, limit=-0.01,
                    unit="m/s", comparison="less_than"),
            )
        reason = reasons[index]
        if reason:
            return CheckResult(False, reason, len(times), first_failure=_failure_at(
                reason, index, times, position))
        if following is not None and not following[index]:
            return CheckResult(
                False,
                "COMMAND_VIOLATION",
                len(times),
                violations=("follow_overtaking",),
                first_failure=_failure_at("COMMAND_VIOLATION", index, times, position,
                    constraint="follow_overtaking"),
            )
    # Virtual PD uses private memory and the same discrete dynamics as Waymax.
    virtual, virtual_memory = ego, memory
    max_position_error = max_speed_error = 0.0
    count = int(round((trajectory.end - now) / DT))
    for step in range(count):
        control, virtual_memory = pd_control(
            trajectory, virtual, virtual_memory, tick + step, longitudinal_kp=longitudinal_kp
        )
        next_virtual = advance(
            virtual, control.acceleration_mps2, control.curvature_per_m
        )
        lateral_actual = (
            0.5
            * (virtual.speed + next_virtual.speed)
            * wrap(next_virtual.yaw - virtual.yaw)
            / DT
        )
        if abs(lateral_actual) > 4 + 1e-6:
            failure_time = now + (step + 1) * DT
            return CheckResult(
                False,
                "KINEMATIC_LIMIT",
                len(times),
                max_position_error,
                max_speed_error,
                ("virtual_lateral_acceleration",),
                first_failure=dict(constraint="virtual_lateral_acceleration",
                    sample_index=step, trajectory_time_s=float(failure_time),
                    time_from_now_s=float(failure_time - now),
                    position_world_xy_m=next_virtual.position.tolist(),
                    measured_value=float(abs(lateral_actual)), limit_value=4.0,
                    unit="m/s^2", comparison="greater_than"),
            )
        durations = np.linspace(0, DT, int(np.ceil(DT / interval)) + 1)[1:]
        points = [
            advance(
                virtual, control.acceleration_mps2, control.curvature_per_m, float(d)
            )
            for d in durations
        ]
        sample_times = now + step * DT + durations
        reference_positions = trajectory.evaluate(sample_times)
        reference_velocities = trajectory.evaluate(sample_times, 1)
        reference_yaws = trajectory.yaws(sample_times)
        route_s, _, _ = route.project_many(np.array([p.position for p in points]))
        limits = route.speed_limits_at(route_s)
        reasons = _scene_checks(points, route, objects, sample_times - now)
        following = (
            _following_order(points, route, follow_target, sample_times - now)
            if follow_target is not None
            else None
        )
        for index, point in enumerate(points):
            if point.speed > min(15.0, limits[index]) + 1e-6:
                limit = min(15.0, float(limits[index]))
                return CheckResult(
                    False,
                    "KINEMATIC_LIMIT",
                    len(times),
                    max_position_error,
                    max_speed_error,
                    ("virtual_speed_limit",),
                    first_failure=_failure_at("KINEMATIC_LIMIT", index, sample_times,
                        [p.position for p in points], constraint="virtual_speed_limit",
                        now_s=now, value=point.speed, limit=limit, unit="m/s",
                        comparison="greater_than"),
                )
            pe = float(np.linalg.norm(point.position - reference_positions[index]))
            ve = abs(point.speed - float(np.linalg.norm(reference_velocities[index])))
            max_position_error, max_speed_error = max(max_position_error, pe), max(
                max_speed_error, ve
            )
            if (
                pe > 0.75 + 1e-6
                or ve > 2 + 1e-6
                or (
                    point.speed >= 0.01
                    and abs(wrap(point.yaw - reference_yaws[index])) > np.pi / 12 + 1e-6
                )
            ):
                constraint = "tracking_position" if pe > 0.75 + 1e-6 else (
                    "tracking_speed" if ve > 2 + 1e-6 else "tracking_heading")
                value, limit, unit = ((pe, 0.75, "m") if constraint == "tracking_position"
                    else (ve, 2.0, "m/s") if constraint == "tracking_speed"
                    else (float(abs(wrap(point.yaw-reference_yaws[index]))), np.pi/12, "rad"))
                return CheckResult(
                    False,
                    "TRACKING_FAILURE",
                    len(times),
                    max_position_error,
                    max_speed_error,
                    first_failure=_failure_at("TRACKING_FAILURE", index, sample_times,
                        [p.position for p in points], now_s=now, constraint=constraint, value=value,
                        limit=limit, unit=unit, comparison="greater_than"),
                )
            reason = reasons[index]
            if reason:
                return CheckResult(
                    False, reason, len(times), max_position_error, max_speed_error,
                    first_failure=_failure_at(reason, index, sample_times,
                        [p.position for p in points], now_s=now),
                )
            if following is not None and not following[index]:
                return CheckResult(
                    False,
                    "COMMAND_VIOLATION",
                    len(times),
                    max_position_error,
                    max_speed_error,
                    ("virtual_follow_overtaking",),
                    first_failure=_failure_at("COMMAND_VIOLATION", index, sample_times,
                        [p.position for p in points], now_s=now,
                        constraint="virtual_follow_overtaking"),
                )
        virtual = advance(virtual, control.acceleration_mps2, control.curvature_per_m)
    return CheckResult(True, "OK", len(times), max_position_error, max_speed_error)

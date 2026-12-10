"""Finite-horizon trajectory checks using the common PD and vehicle model."""

from autonav.contracts.planning import DT
from autonav.control.pd import pd_control
from autonav.control.vehicle_model import advance
from autonav.scenarios.road_geometry import box, overlaps, wrap
from autonav.safety.types import CheckResult
from dataclasses import replace
from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np

_minimum_sweep_interval = ContextVar('minimum_sweep_interval', default=0.002)


@contextmanager
def sweep_resolution_trial(minimum_interval_s=0.001):
    """Explicit comparison only; leave all geometric/physical limits intact.

    The default checker still rejects requirements below 2 ms. This scope
    permits evaluating the same required samples down to 1 ms, never clamps
    a required interval to a coarser supported value.
    """
    if minimum_interval_s not in (0.001,0.002):
        raise ValueError('supported sweep comparison limits are 0.001 and 0.002 s')
    token=_minimum_sweep_interval.set(minimum_interval_s)
    try:
        yield
    finally:
        _minimum_sweep_interval.reset(token)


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
        minimum_supported_interval_s=_minimum_sweep_interval.get(),
    )
    if interval < _minimum_sweep_interval.get() - 1e-12:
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

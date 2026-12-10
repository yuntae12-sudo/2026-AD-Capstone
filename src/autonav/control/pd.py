"""PD tracking and emergency braking commands."""

from autonav.contracts.control import PDMemory
from autonav.contracts.planning import ControlCommand, DT, Source
from autonav.scenarios.road_geometry import wrap
from dataclasses import replace
import numpy as np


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

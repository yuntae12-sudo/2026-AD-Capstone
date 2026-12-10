"""Virtual bicycle-model step matching Waymax execution."""

from autonav.contracts.control import Ego
from autonav.contracts.planning import DT
from autonav.scenarios.road_geometry import wrap
import numpy as np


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

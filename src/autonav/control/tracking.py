"""Position, heading and speed errors against a sampled trajectory."""

from autonav.contracts.control import TrackingError
from autonav.scenarios.road_geometry import wrap
import numpy as np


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

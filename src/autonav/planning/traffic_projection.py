"""Traffic station outside finite map endpoints, without extending ego roads."""
import numpy as np
from autonav.environment.womd_control.geometry import project


def traffic_station(center, point):
    """Retain an actor's longitudinal displacement past a polyline endpoint.

    Clipped route projection is correct for closest-point queries, but treating
    that station as a moving actor's position creates a stationary wall at the
    map endpoint. Only the actor coordinate is extended along the endpoint
    tangent; the ego corridor and finite progress ceiling remain unchanged.
    """
    station,nearest,tangent=project(center,point)
    excess=float((np.asarray(point)-nearest)@tangent)
    before=np.linalg.norm(nearest-center[0])<1e-8 and excess<0
    after=np.linalg.norm(nearest-center[-1])<1e-8 and excess>0
    return station+(excess if before or after else 0.),nearest,tangent

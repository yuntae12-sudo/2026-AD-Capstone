"""Versioned AVOID task completion, independent of overtaking.

The full trajectory checker remains responsible for safety. This additional
completion gate requires the bound obstruction's predicted swept footprint to
clear the destination lane; disappearance is never evidence of clearance.
"""
import numpy as np
from shapely.geometry import MultiPoint, Polygon
from autonav.contracts.planning import Source
from autonav.environment.womd_control.control import SceneObjects
from autonav.environment.womd_control.geometry import project


def completion_space(target, ego, progress):
    return bool(project(target.center, ego.position)[0] + progress
                < target.length - ego.length / 2 - .1)


def obstruction_cleared(environment, target, target_id):
    other = environment._objects().get(target_id)
    if other is None or environment.feedback.source not in (Source.NEW, Source.REUSED):
        return False
    objects = SceneObjects(environment._prediction_objects({target_id: other}))
    horizon = environment.settings['prediction_horizon_s']
    # Existing predictors move monotonically along fixed headings. The convex
    # hull of endpoint boxes therefore covers the entire predicted sweep.
    corners = np.concatenate([objects.corners[0] + objects.positions_at(t)[0]
                              for t in (0., horizon)])
    sweep = MultiPoint(corners).convex_hull.buffer(.3)
    return not Polygon(target.polygon).intersects(sweep)

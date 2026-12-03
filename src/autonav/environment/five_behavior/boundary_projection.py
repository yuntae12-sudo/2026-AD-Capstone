"""Resolve a shared-index projection onto exactly connected map features.

WOMD can split one physical lane boundary when its marking type changes. At
the shared lane index, projecting onto each finite feature separately can
clamp one projection to its endpoint and incorrectly suggest conflicting
boundaries. Only a unique, exactly shared endpoint and a one-index overlap
are accepted here. No missing segment or nominal lane width is constructed.
"""
import numpy as np
from autonav.environment.womd_control.geometry import project


def connected_boundary_projection(point, index, entries):
    """entries: (inclusive start, inclusive end, original polyline) pairs."""
    if len(entries) != 2:
        return None
    (start_a, end_a, a), (start_b, end_b, b) = entries
    if max(start_a, start_b) != index or min(end_a, end_b) != index:
        return None
    matches = [(i, j) for i in (0, -1) for j in (0, -1)
               if np.array_equal(a[i], b[j])]
    if len(matches) != 1:
        return None
    # Nearest projection on the connected union is one of the projections on
    # its observed components. Return an actual mapped point, not an average.
    candidates = [project(line, point)[1] for line in (a, b)]
    return min(candidates, key=lambda value: float(np.sum((value-point)**2)))

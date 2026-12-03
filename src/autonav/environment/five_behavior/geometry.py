"""Map-bounded lane-change corridors; no invented lane widths or convex hulls."""
import numpy as np
from autonav.environment.womd_control.geometry import ResetRejected, box, arc, project


def _shared_nodes(boundaries, routes):
    """One identical vertex chain for both lanes, including both sampling grids."""
    result=[]
    for line in boundaries:
        nodes=list(zip(arc(line),line))
        for route in routes:
            for point in np.r_[route.left,route.right]:
                distance,nearest,_=project(line,point)
                if np.linalg.norm(nearest-point)<=1e-7:
                    nodes.append((distance,nearest))
        nodes.sort(key=lambda item:item[0])
        chain=[];previous=None
        for distance,point in nodes:
            if previous is None or distance-previous>1e-9:
                chain.append(point);previous=distance
        result.append(np.asarray(chain))
    return result


def _canonical_side(points, boundaries):
    """Restore raw shared-line vertices lost by lane-center resampling.

    Only segments whose BOTH endpoints lie on one identified shared map feature
    may change. No buffering, convex hull, arbitrary hole filling or gap bridging.
    """
    result=[points[0]]
    for first,last in zip(points[:-1],points[1:]):
        matches=[]
        for line in boundaries:
            i=int(np.argmin(np.linalg.norm(line-first,axis=1)))
            j=int(np.argmin(np.linalg.norm(line-last,axis=1)))
            if max(np.linalg.norm(line[i]-first),np.linalg.norm(line[j]-last))<=1e-7:
                inside=line[min(i,j):max(i,j)+1]
                matches.append(inside if j>=i else inside[::-1])
        if len(matches)==1:
            result[-1]=matches[0][0]
            result.extend(matches[0][1:])
        elif len(matches)>1:
            raise ResetRejected('AMBIGUOUS_SHARED_BOUNDARY')
        else:result.append(last)
    return np.asarray(result)


def _canonical_polygon(route,boundaries):
    from shapely.geometry import Polygon
    if not boundaries:return Polygon(route.polygon)
    return Polygon(np.r_[_canonical_side(route.left,boundaries),
                         _canonical_side(route.right,boundaries)[::-1]])


class LaneChangeCorridor:
    """Reference follows target; containment is the exact union of two lane polygons."""
    def __init__(self, source, target, shared_boundaries=()):
        from shapely.geometry import Polygon
        self.source, self.target = source, target
        shared_boundaries=_shared_nodes(shared_boundaries,(source,target))
        a, b = _canonical_polygon(source,shared_boundaries), _canonical_polygon(target,shared_boundaries)
        if not a.is_valid or not b.is_valid:
            raise ResetRejected("INVALID_LANE_POLYGON")
        union = a.union(b)
        if union.geom_type != "Polygon" or not union.is_valid:
            raise ResetRejected("DISCONNECTED_LANE_CHANGE_CORRIDOR")
        self.area = union
        self.route_id = source.route_id + ":to:" + str(target.lane_ids[0])
        self.lane_ids = tuple(dict.fromkeys(source.lane_ids + target.lane_ids))
        self.boundary_ids = tuple(dict.fromkeys(source.boundary_ids + target.boundary_ids))
        if len(self.lane_ids) > 16 or len(self.boundary_ids) > 16:
            raise ResetRejected("CORRIDOR_OBSERVATION_OVERFLOW")
        self.polygon = np.asarray(union.exterior.coords)[:-1]

    def __getattr__(self, key):
        return getattr(self.target, key)

    def contains(self, position, yaw, length, width, margin=0.):
        from shapely.geometry import Polygon
        return bool(self.area.covers(Polygon(box(position, yaw, length, width, margin))))

    def contains_many(self, rectangles):
        from shapely.geometry import Polygon
        return np.array([self.area.covers(Polygon(r)) for r in rectangles], bool)

    def speed_limit(self, position):
        return min(self.source.speed_limit(position), self.target.speed_limit(position))

    def speed_limits_at(self, distances):
        return np.minimum(self.target.speed_limits_at(distances), np.min(self.source.speeds))

    def coverage_exited(self, rectangle):
        return self.source.coverage_exited(rectangle) and self.target.coverage_exited(rectangle)


def surrounding_sectors(ego, objects):
    """Eight ego-relative sectors, keeping ALL objects (not one nearest per bin)."""
    names = ("front", "front_left", "left", "rear_left", "rear", "rear_right", "right", "front_right")
    result = {name: [] for name in names}
    for object_id, other in objects.items():
        delta = other.position - ego.position
        angle = (np.arctan2(delta[1], delta[0]) - ego.yaw) % (2 * np.pi)
        index = int(np.floor((angle + np.pi / 8) / (np.pi / 4))) % 8
        result[names[index]].append(object_id)
    return result


def choose_avoid(candidates, safety_tolerance, progress_tolerance):
    """Lexicographic ranking, bounded indifference, then deterministic LEFT tie-break.

    Candidates have already passed geometry + predicted gap eligibility. Scores
    are not added: speed cannot compensate for a worse safety tier.
    """
    if not candidates:
        return None
    best = max(c["safety"] for c in candidates)
    eligible = [c for c in candidates if c["safety"] >= best - safety_tolerance]
    best = max(c["progress"] for c in eligible)
    eligible = [c for c in eligible if c["progress"] >= best - progress_tolerance]
    return min(eligible, key=lambda c: (c["direction"] != "LEFT", c["lane_id"]))

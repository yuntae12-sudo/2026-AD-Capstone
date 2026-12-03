"""Opt-in current-observation obstruction binding; no future log access."""
import numpy as np
from autonav.environment.five_behavior.geometry import surrounding_sectors
from autonav.environment.womd_control.geometry import project


def obstruction_candidates(e):
    ego=e.ego;objects=e._objects();route=e.route
    ego_s,_,tangent=project(route.center,ego.position)
    times=np.arange(0.,e.settings['prediction_horizon_s']+1e-8,e.settings['prediction_step_s'])
    lookahead=max(60.,ego.speed*e.settings['prediction_horizon_s']+ego.length)
    rows=[]
    for ids in surrounding_sectors(ego,objects).values():
        for oid in ids:
            o=objects[oid];points=o.position+times[:,None]*o.velocity
            distances,nearest,_=route.project_many(points)
            ahead=distances-ego_s-ego.speed*times
            in_path=np.linalg.norm(points-nearest,axis=1)<=(ego.width+o.width)/2+.3
            half=(ego.length+o.length)/2
            # A slower object ahead can obstruct progress. A faster car moving
            # away is not an obstruction merely because it lies within 60 m.
            slower=float(o.velocity@tangent)<max(ego.speed,e.command.draft.desired_speed_mps)-.1
            conflict=in_path & (ahead>=-half) & ((abs(ahead)<=half+.3) |
                     (slower & (ahead>=0.) & (ahead<=lookahead)))
            indices=np.flatnonzero(conflict)
            if len(indices):
                i=int(indices[0]);rows.append((float(times[i]),max(0.,float(ahead[i])),oid))
    return [oid for _,_,oid in sorted(rows)]


def avoid_has_completion_space(target_route, ego, other):
    """Necessary current geometric room; not proof of future task feasibility."""
    required=project(target_route.center,other.position)[0]+(ego.length+other.length)/2
    return bool(required < target_route.length-ego.length/2-.1)


def moving_follow_target(e, oid, choices):
    from autonav.contracts.planning import Maneuver
    follow=choices.get(Maneuver.FOLLOW)
    other=e._objects().get(oid)
    return (follow is not None and follow[0].target_agent_id==oid and other is not None
            and other.speed>e.settings['stop_speed_tolerance_mps'])


def traffic_stop_has_new_progress(gap, other_speed, settings):
    """A stationary queue must expose a goal outside the completed STOP band.

    Traffic STOP goals reserve 3 m bumper clearance. Releasing when the next
    goal is already within the 1 m completion band just reissues the same STOP.
    Moving leads retain the existing clearance/headway checks at the caller.
    """
    return (other_speed>settings['stop_speed_tolerance_mps']
            or gap-3.>settings['stop_position_tolerance_m'])


def occupies_route(route, other):
    """A cutting-out lead remains relevant while its footprint occupies the lane.

    This is object binding, not permission for the ego to leave its corridor.
    Touching a boundary without positive overlap is not lane occupancy.
    """
    from shapely.geometry import Polygon
    from autonav.environment.womd_control.geometry import box
    return bool(Polygon(route.polygon).intersection(
        Polygon(box(other.position, other.yaw, other.length, other.width))).area > 0.)

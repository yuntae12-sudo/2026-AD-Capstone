"""Canonical longitudinal calculations; preserve controller and checker semantics."""

from autonav.contracts.planning import Maneuver
from autonav.planning.references.stop import rear_clearance_positions
from autonav.planning.references.sac_predictive_progress import target_lane_progress_envelope
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from autonav.scenarios.road_geometry import project
from autonav.planning.fan.sac_fan_restart import _profile_matrices_for
from autonav.planning.interpolation import current_interpolation, first_knot_velocity_weights, knot_derivatives

def _split_bezier(points):
    levels=[points]
    while len(levels[-1])>1:
        levels.append((levels[-1][:-1]+levels[-1][1:])*.5)
    return (np.stack([v[0] for v in levels]),
            np.stack([v[-1] for v in levels[::-1]]))


def subdivided_bounds():
    return _subdivided_bounds_for(current_interpolation())


@lru_cache(maxsize=2)
def _subdivided_bounds_for(method):
    """Tighter continuous bounds, not a sparse sampling relaxation.

    Four subintervals per polynomial have the same polynomial as the original
    Bernstein basis. Bounding their control points bounds every time in it.
    """
    original=_profile_matrices_for(method);blocks=[];start=0
    for n in (5,4,3):
        curves=original[start:start+30*n].reshape(30,n,32);start+=30*n
        pieces=[]
        for curve in curves:
            for half in _split_bezier(curve):
                pieces.extend(_split_bezier(half))
        blocks.append(np.concatenate(pieces))
    return np.concatenate(blocks),tuple(len(b) for b in blocks)


def pd_reference_speed(speed, desired_acceleration, memory, *, longitudinal_kp=6.0):
    """Invert the existing unsaturated longitudinal PD equation for one tick."""
    target=float(np.clip(desired_acceleration,memory.last_a-2.,memory.last_a+2.))
    target=float(np.clip(target,max(-6.,-speed/.1),6.))
    if memory.errors_valid:
        error=(target-.05*memory.filtered_de_v+.5*memory.previous_e_v)/(longitudinal_kp+.5)
    else:error=target/longitudinal_kp
    return max(0.,speed+error)


def pd_profile(speed, acceleration, desired, reference_speed, distance_limit, *, jerk_budget=18.5):
    """Prefer the executable first velocity, then the remaining speed profile."""
    m,counts=subdivided_bounds()
    anchor=m[:,:2]@[speed,acceleration];matrix=m[:,2:]
    vmax=max(speed,desired)+.5*max(acceleration,0.)**2+.02
    upper=np.repeat([vmax,max(5.5,acceleration),jerk_budget],counts)
    lower=np.repeat([min(0.,speed),min(-5.5,acceleration),-jerk_budget],counts)
    position=0.;velocity=max(speed,0.);target=[]
    for _ in range(30):
        wanted=min(desired,np.sqrt(4.*max(0.,distance_limit-position)))
        a=np.clip(2.*(wanted-velocity),-3.,1.5)
        v=max(0.,velocity+a*.1);position+=(velocity+v)*.05;velocity=v
        target.append(position)
    # 30 positions, 30 absolute-position errors, one first-velocity error.
    constraints=np.vstack([
        np.c_[matrix,np.zeros((len(matrix),31))],
        np.c_[-matrix,np.zeros((len(matrix),31))],
        np.c_[np.eye(30),-np.eye(30),np.zeros(30)],
        np.c_[-np.eye(30),-np.eye(30),np.zeros(30)]])
    rhs=np.r_[upper-anchor,anchor-lower,target,-np.array(target)]
    first=np.zeros(61);first[:30]=first_knot_velocity_weights();first[-1]=-1.
    second=-first;second[-1]=-1.
    constraints=np.r_[constraints,first[None],second[None]]
    rhs=np.r_[rhs,reference_speed,-reference_speed]
    cost=np.r_[np.zeros(30),np.full(30,.01),100.]
    r=linprog(cost,A_ub=constraints,b_ub=rhs,
              bounds=[(0.,max(0.,distance_limit))]*30+[(0.,None)]*31,method='highs')
    return r.x[:30] if r.success else None


def lateral_entry_speed(e, desired):
    """Do not plan to brake into a faster rear vehicle's projected entry.

    This is a candidate speed objective, not an override of the commanded lane
    or any collision check. It uses the current snapshot and CV prediction only.
    """
    ego=e.ego;forward=np.array([np.cos(ego.yaw),np.sin(ego.yaw)])
    normal=np.array([-forward[1],forward[0]])
    ids=[]
    for actor in e._check_objects():
        delta=actor.position-ego.position;behind=float(delta@forward)
        if not -15.<behind<0.:continue
        lateral=delta@normal+np.arange(0.,3.01,.1)*float((actor.velocity-ego.velocity)@normal)
        if np.min(abs(lateral))>(ego.width+actor.width)/2+.3:continue
        actor_speed=float(actor.velocity@forward)
        if actor_speed>desired:
            desired=min(15.,e.route.speed_limit(ego.position),actor_speed+.5)
            ids.append(actor.object_id if hasattr(actor,'object_id') else None)
    return desired,ids


def solve_profile_lp(cost, constraints, rhs, bounds, options):
    """Recover a HiGHS internal error without changing the profile problem.

    Status4 is a solver failure, not an infeasibility certificate (status2).
    The saved738b next-anchor LP fails during the default presolve but solves
    with the same constraints and feasibility tolerances without presolve.
    Retry only that error, once. Full nonlinear trajectory checks still follow.
    """
    result=linprog(cost, A_ub=constraints, b_ub=rhs, bounds=bounds,
                   method='highs', options=options)
    if result.status==4 and (options or {}).get('presolve',True):
        result=linprog(cost, A_ub=constraints, b_ub=rhs, bounds=bounds,
                       method='highs', options=dict(options or {},presolve=False))
    return result


def pd_response_matrices(speed,memory,*,longitudinal_kp=6.0):
    """Affine straight, unsaturated PD response: constant then 30 XY-distance knots.

    This follows the existing 0.1s control equations. It does not replace the
    production checker, which also tests lateral tracking, obstacles and roads.
    """
    p=np.vstack([np.zeros(31),np.c_[np.zeros(30),np.eye(30)]])
    references=knot_derivatives(p,np.zeros(31),np.zeros(31))[0][1:]
    def constant(x):
        row=np.zeros(31);row[0]=x;return row
    position=constant(0.);velocity=constant(speed)
    previous=constant(memory.previous_e_v);filtered=constant(memory.filtered_de_v)
    valid=memory.errors_valid;positions=[];velocities=[];accelerations=[]
    for reference in references:
        error=reference-velocity
        derivative=.5*filtered+5*(error-previous) if valid else constant(0.)
        acceleration=longitudinal_kp*error+.1*derivative
        position=position+.1*velocity+.005*acceleration
        velocity=velocity+.1*acceleration
        positions.append(position);velocities.append(velocity);accelerations.append(acceleration)
        previous,filtered,valid=error,derivative,True
    return np.array(positions),np.array(velocities),np.array(accelerations)


def pd_bounded_profile(speed,acceleration,desired,first_reference,distance,memory,budget,*,longitudinal_kp=6.0,minimum_positions=None,maximum_positions=None,velocity_ceiling=None):
    from autonav.planning.references.sac_conditional_next import enabled as conditional_enabled, conditional_profile
    if conditional_enabled():
        return conditional_profile(dict(speed=speed,acceleration=acceleration,desired=desired,
            first_reference=first_reference,distance=distance,memory=memory,budget=budget,
            longitudinal_kp=longitudinal_kp,minimum_positions=minimum_positions,
            maximum_positions=maximum_positions,velocity_ceiling=velocity_ceiling),
            pd_bounded_profile=pd_bounded_profile,pd_response_matrices=pd_response_matrices)
    matrix,counts=subdivided_bounds();anchor=matrix[:,:2]@[speed,acceleration]
    A=matrix[:,2:];vmax=max(speed,desired)+.5*max(acceleration,0.)**2+.02
    if velocity_ceiling is not None:
        if not np.isfinite(velocity_ceiling) or velocity_ceiling<=0:
            raise ValueError('velocity_ceiling must be positive and finite')
        vmax=float(velocity_ceiling)
    upper=np.repeat([vmax,max(5.5,acceleration),budget],counts)
    lower=np.repeat([0.,min(-5.5,acceleration),-budget],counts)
    blocks=[A,-A];rhs=[upper-anchor,anchor-lower]
    positions,velocities,accelerations=pd_response_matrices(speed,memory,longitudinal_kp=longitudinal_kp)
    for rows,lo,hi in [(positions,0.,distance),(velocities,0.,vmax),(accelerations,-5.5,5.5)]:
        blocks.extend([rows[:,1:],-rows[:,1:]])
        rhs.extend([hi-rows[:,0],rows[:,0]-lo])
    if minimum_positions is not None:
        lower_positions=np.asarray(minimum_positions,dtype=float)
        if lower_positions.shape!=(30,) or not np.isfinite(lower_positions).all():
            raise ValueError('minimum_positions must contain 30 finite distances')
        # Both the reference knots and the straight PD response must leave
        # the requested clearance. Full swept 2D checks remain authoritative.
        blocks.extend([-np.eye(30),-positions[:,1:]])
        rhs.extend([-lower_positions,positions[:,0]-lower_positions])
    if maximum_positions is not None:
        upper_positions=np.asarray(maximum_positions,dtype=float)
        if upper_positions.shape!=(30,) or not np.isfinite(upper_positions).all():
            raise ValueError('maximum_positions must contain 30 finite distances')
        # A moving front vehicle bounds progress at the matching future time;
        # its present gap must not become a static wall for the whole horizon.
        blocks.extend([np.eye(30),positions[:,1:]])
        rhs.extend([upper_positions,upper_positions-positions[:,0]])
    changes=accelerations-np.vstack([np.r_[memory.last_a,np.zeros(30)],accelerations[:-1]])
    blocks.extend([changes[:,1:],-changes[:,1:]])
    rhs.extend([2.-changes[:,0],2.+changes[:,0]])
    A=np.vstack(blocks);b=np.concatenate(rhs)
    target=np.minimum(np.arange(1,31)*.1*desired,distance)
    constraints=np.vstack([np.c_[A,np.zeros((len(A),31))],
        np.c_[np.eye(30),-np.eye(30),np.zeros(30)],
        np.c_[-np.eye(30),-np.eye(30),np.zeros(30)]])
    rhs=np.r_[b,target,-target]
    first=np.zeros(61);first[:30]=first_knot_velocity_weights();first[-1]=-1.
    second=-first;second[-1]=-1.
    constraints=np.r_[constraints,first[None],second[None]]
    rhs=np.r_[rhs,first_reference,-first_reference]
    cost=np.r_[np.zeros(30),np.full(30,.01),100.]
    bounds=[(0.,max(0.,distance))]*30+[(0.,None)]*31
    from autonav.planning.references.sac_next_anchor import eligible, augment_static_next_anchor, requested_for_ceiling, bounded_solver_options
    if requested_for_ceiling(velocity_ceiling) and eligible(minimum_positions,maximum_positions,distance):
        cost,constraints,rhs,bounds=augment_static_next_anchor(cost,constraints,rhs,bounds,
            dict(speed=speed,acceleration=acceleration,desired=desired,first_reference=first_reference,
                 distance=distance,memory=memory,budget=budget,longitudinal_kp=longitudinal_kp,
                 velocity_ceiling=vmax),pd_response_matrices=pd_response_matrices,
            subdivided_bounds=subdivided_bounds)
    result=solve_profile_lp(cost,constraints,rhs,bounds,bounded_solver_options())
    if not result.success:return None
    from autonav.planning.references.sac_pd_viability import enabled, refine_static_profile
    if enabled():
        return refine_static_profile(result.x[:30],dict(speed=speed,acceleration=acceleration,
            desired=desired,first_reference=first_reference,distance=distance,memory=memory,budget=budget,
            longitudinal_kp=longitudinal_kp,minimum_positions=minimum_positions,
            maximum_positions=maximum_positions,velocity_ceiling=velocity_ceiling),
            pd_bounded_profile=pd_bounded_profile,pd_response_matrices=pd_response_matrices)
    return result.x[:30]


def stop_approach_speed(e):
    """A stop-line approach must also yield to an intervening lead vehicle.

    This only proposes a speed. All actors and the stop line remain checked by
    the existing checker, including actors outside this same-corridor filter.
    """
    ego=e.ego
    s,projection,tangent=project(e.route.center,ego.position)
    normal=np.array([-tangent[1],tangent[0]])
    lateral=float((ego.position-projection)@normal)
    desired=min(10.,e.route.speed_limit(ego.position))
    for actor in e._check_objects():
        other_s,other_projection,other_tangent=project(e.route.center,actor.position)
        other_lateral=float((actor.position-other_projection)@np.array([-other_tangent[1],other_tangent[0]]))
        if other_s<=s or abs(other_lateral-lateral)>(ego.width+actor.width)/2+.3:
            continue
        gap=other_s-s-(ego.length+actor.length)/2
        desired=min(desired,max(0.,float(actor.velocity@tangent)+.5*(gap-3.-1.5*ego.speed)))
    return desired



def ordinary_speed(self, e, remaining, desired):
    mode = e.command.draft.maneuver
    key = (e.episode_uid, e.command.command_id)
    if mode == Maneuver.STOP:
        distance = float(np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2]))
        within = distance <= e.settings['stop_position_tolerance_m']
        if within and e.ego.speed <= e.settings['stop_speed_tolerance_mps']:
            self.settling_stop_key = key
        if within and getattr(self, 'settling_stop_key', None) == key:
            return 0.
    self.settling_stop_key = None
    if self.near_end_restart(e):
        return float(min(.5, e.command.draft.desired_speed_mps,
                         e.route.speed_limit(e.ego.position), stop_approach_speed(e)))
    if mode == Maneuver.STOP:
        distance = float(np.linalg.norm(e.ego.position-e.command.draft.target_pose_world[:2]))
        tolerance = e.settings['stop_position_tolerance_m']
        target = min(10., e.route.speed_limit(e.ego.position), stop_approach_speed(e),
                     np.sqrt(2.*min(self.approach_deceleration_mps2, e.settings['stop_comfort_decel_mps2'])*max(0., remaining)),
                     .8*max(0., distance-.5*tolerance))
        return 0. if distance <= .6*tolerance else float(target)
    if mode == Maneuver.FOLLOW:
        target = e.target_cache
        if target is None or e.target_last_tick is None or e.tick-e.target_last_tick > 2:
            return 0.
        p = target.position+target.velocity*(e.tick-e.target_last_tick)*.1
        s = project(e.route.center, e.ego.position)[0]
        gap = project(e.route.center, p)[0]-s-(e.ego.length+target.length)/2
        draft = e.command.draft
        desired = min(desired, max(0., target.speed+.5*(gap-draft.minimum_gap_m-draft.time_gap_s*e.ego.speed)))
    elif mode == Maneuver.KEEP:
        desired = min(desired, stop_approach_speed(e))
    return desired


def desired_speed(self, e, remaining, desired):
    ordinary = ordinary_speed(self, e, remaining, desired)
    if self.rear_braking_traffic_stop(e):
        if getattr(self, 'settling_stop_key', None) == (e.episode_uid, e.command.command_id):
            return 0.
        distance = (project(e.route.center, e.command.draft.target_pose_world[:2])[0]
                    -project(e.route.center, e.ego.position)[0]+self.traffic_goal_offset_m)
        braking = min(2., e.ego.speed**2/(2*max(distance, .05)))
        ordinary = max(ordinary, max(0., e.ego.speed-braking/.8))
    if e.command.draft.maneuver == Maneuver.AVOID and not e.target_route.contains(
            e.ego.position, e.ego.yaw, e.ego.length, e.ego.width, .1):
        ordinary = min(ordinary, max(1.5, e.ego.speed))
    return ordinary


def make_distances(self, e, speed, acceleration, desired, next_speed, remaining, budget):
    from autonav.planning.references.sac_predictive_progress import CurrentRouteView
    mode = e.command.draft.maneuver
    if mode == Maneuver.KEEP and not self.continuing(e):
        bounds = target_lane_progress_envelope(CurrentRouteView(e), remaining)
        if bounds.rear_count and np.any(bounds.minimum > 0.):
            result = pd_bounded_profile(speed, acceleration, desired, next_speed, remaining, e.memory, budget,
                longitudinal_kp=e.longitudinal_kp, minimum_positions=bounds.minimum, maximum_positions=bounds.maximum)
            self.keep_forecast_bounds = dict(active=True, feasible=result is not None,
                **({'conflict_witness':bounds.conflict_witness()} if bounds.conflict_witness() else {}),
                minimum_m=bounds.minimum.tolist(), maximum_m=bounds.maximum.tolist(),
                rear_count=bounds.rear_count, front_count=bounds.front_count,
                desired_speed_mps=desired, requested_first_reference_mps=next_speed)
            return result
    if self.continuing(e) or mode == Maneuver.AVOID:
        bounds = target_lane_progress_envelope(e, remaining)
        self.progress_envelope = dict(minimum_m=bounds.minimum.tolist(), maximum_m=bounds.maximum.tolist(),
                                     **({'conflict_witness':bounds.conflict_witness()} if bounds.conflict_witness() else {}),
                                     front_count=bounds.front_count, rear_count=bounds.rear_count)
        return pd_bounded_profile(speed, acceleration, desired, next_speed, remaining, e.memory, 16.,
            longitudinal_kp=e.longitudinal_kp, minimum_positions=bounds.minimum, maximum_positions=bounds.maximum)
    if mode == Maneuver.MERGE:
        return pd_profile(speed, acceleration, desired, next_speed, remaining, jerk_budget=4.)
    if mode == Maneuver.STOP and e.stop_reasons == {'traffic'} and not e._map_stops():
        lower = rear_clearance_positions(e.ego, e._check_objects())
        active = bool(np.any(lower > 0))
        distance = self.goal_distance(e)
        ceiling = min(15., e.route.speed_limit(e.ego.position))
        self.rear_constraint = dict(active=active, minimum_horizon_progress_m=float(lower[-1]),
            maximum_goal_progress_m=float(distance), signed_goal_distance=True, stable_goal_band=True,
            velocity_ceiling_mps=float(ceiling) if active else None)
        points = pd_bounded_profile(speed, acceleration, desired, next_speed, distance, e.memory, budget,
            longitudinal_kp=e.longitudinal_kp, minimum_positions=lower if active else None,
            velocity_ceiling=ceiling if active else None)
        self.rear_constraint['feasible'] = points is not None
        return points
    from autonav.planning.references.sac_finite_map_reference import physical_launch_enabled
    if self.near_end_restart(e) and not physical_launch_enabled():
        budget = min(budget, 4.)
    remaining += .25 if self.settling_reserve_release(e) else 0.
    if mode == Maneuver.STOP:
        return pd_bounded_profile(speed, acceleration, desired, next_speed, remaining, e.memory,
            self.stop_profile_budget(e, budget), longitudinal_kp=getattr(e, 'longitudinal_kp', 6.0))
    if self.near_end_restart(e):
        return pd_bounded_profile(speed, acceleration, desired, next_speed, remaining, e.memory, budget,
                                  longitudinal_kp=getattr(e, 'longitudinal_kp', 6.0))
    return pd_profile(speed, acceleration, desired, next_speed, remaining, jerk_budget=budget)

"""Experimental low-speed straight reference with unchanged-PD distance bounds."""
import numpy as np
from scipy.optimize import linprog
from autonav.planning.references.sac_pd_reference import subdivided_bounds
from autonav.environment.womd_control.interpolation import knot_derivatives, first_knot_velocity_weights
from autonav.planning.references.sac_pd_reference_v10 import MapEndRestartReference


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
            maximum_positions=maximum_positions,velocity_ceiling=velocity_ceiling))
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
                 velocity_ceiling=vmax))
    result=solve_profile_lp(cost,constraints,rhs,bounds,bounded_solver_options())
    if not result.success:return None
    from autonav.planning.references.sac_pd_viability import enabled, refine_static_profile
    if enabled():
        return refine_static_profile(result.x[:30],dict(speed=speed,acceleration=acceleration,
            desired=desired,first_reference=first_reference,distance=distance,memory=memory,budget=budget,
            longitudinal_kp=longitudinal_kp,minimum_positions=minimum_positions,
            maximum_positions=maximum_positions,velocity_ceiling=velocity_ceiling))
    return result.x[:30]


class PDMapEndRestartReference(MapEndRestartReference):
    proposal_version='pd-bounded-map-end-restart-experimental-v11'

    def make_distances(self,e,speed,acceleration,desired,next_speed,remaining,budget):
        if self.near_end_restart(e):
            return pd_bounded_profile(speed,acceleration,desired,next_speed,remaining,e.memory,budget,
                                      longitudinal_kp=getattr(e,'longitudinal_kp',6.0))
        return super().make_distances(e,speed,acceleration,desired,next_speed,remaining,budget)

    def center(self,e,token,original):
        proposal,detail=super().center(e,token,original)
        return proposal,dict(detail,action_semantics='pd_bounded_map_end_restart_experimental_v11',
                             straight_pd_distance_constraint=self.near_end_restart(e))

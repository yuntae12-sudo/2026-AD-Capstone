"""Opt-in lane-change lateral interpolant with explicit maneuver room."""
import numpy as np
from scipy.optimize import linprog
from autonav.scenarios.road_geometry import project
from autonav.planning.references.sac_lateral_profile import _trajectory, _lateral_matrices
from autonav.planning.references.sac_lateral_corridor import corridor_constraints
from autonav.planning.references.sac_lateral_pd import pd_lateral_constraints


def pd_corridor_lateral_profile(e, distances, *, extra_times=(), coordinate_jerk_limit=2., physical_limits=False, map_bounded_knots=False, road_moving_threshold=.05, _relaxed_heading=False):
    """Shape a slow curved launch without changing its actual anchor.

    Linearized curvature constraints are only a candidate-generation method.
    They neither replace nor relax the nonlinear production checks.
    """
    ego=e.ego
    from autonav.planning.references.sac_footprint_refinement import enabled_for,refine,record
    trial=enabled_for(e)
    def retry():
        if not trial or _relaxed_heading:return None
        return pd_corridor_lateral_profile(e,distances,extra_times=extra_times,
            coordinate_jerk_limit=coordinate_jerk_limit,physical_limits=physical_limits,
            map_bounded_knots=map_bounded_knots,road_moving_threshold=road_moving_threshold,
            _relaxed_heading=True)
    forward=(ego.velocity/ego.speed if ego.speed>=.01
             else np.array([np.cos(ego.yaw),np.sin(ego.yaw)]))
    normal=np.array([-forward[1],forward[0]])
    times,(m1,m2,m3)=_lateral_matrices(tuple(extra_times))
    base=_trajectory(distances,np.zeros(30),[ego.velocity@forward,ego.velocity@normal],
                     [ego.acceleration@forward,ego.acceleration@normal])
    derivatives=[base.evaluate(times,d) for d in (1,2,3)]
    v,a,j=[x[:,0] for x in derivatives]
    y0=[x[:,1] for x in derivatives]
    moving=v>=.01
    v=np.maximum(v,.01)
    curvature=m2/v[:,None]**2-a[:,None]*m1/v[:,None]**3
    rate=(m3/v[:,None]**2-3*a[:,None]*m2/v[:,None]**3
          +(3*a*a/v**4-j/v**3)[:,None]*m1)
    curvature0=y0[1]/v**2-a*y0[0]/v**3
    rate0=y0[2]/v**2-3*a*y0[1]/v**3+(3*a*a/v**4-j/v**3)*y0[0]
    rows=[];rhs=[]
    generation_rows=[(curvature,curvature0,np.full(len(v),.28)),
                     (rate,rate0,np.full(len(v),.32))]
    if not _relaxed_heading:generation_rows.append((m1,y0[0],.35*v))
    for matrix,constant,limit in generation_rows:
        matrix,constant,limit=matrix[moving],constant[moving],limit[moving]
        rows.extend([matrix,-matrix]);rhs.extend([limit-constant,limit+constant])
    if physical_limits:
        lateral_acceleration=m2-a[:,None]*m1/v[:,None]
        constant=y0[1]-a*y0[0]/v
        rows.extend([lateral_acceleration,-lateral_acceleration])
        rhs.extend([3.8-constant,3.8+constant])
    # Do not leave unbounded lateral knots in a stationary tail.
    rest=~moving if _relaxed_heading else np.ones(len(v),dtype=bool)
    rows.extend([m1[rest],-m1[rest]])
    rhs.extend([(.35*v-y0[0])[rest],(.35*v+y0[0])[rest]])
    if coordinate_jerk_limit is not None:
        if not np.isfinite(coordinate_jerk_limit) or coordinate_jerk_limit<=0:
            raise ValueError('coordinate_jerk_limit must be positive or None')
        rows.extend([m3,-m3])
        rhs.extend([np.full(len(v),coordinate_jerk_limit)-y0[2],
                    np.full(len(v),coordinate_jerk_limit)+y0[2]])
    # Curvature rate already couples longitudinal braking and lateral jerk.
    # A separate fixed coordinate-y jerk bound is not a contract constraint;
    # disabling this heuristic leaves nonlinear production physics unchanged.
    road_rows,road_rhs=corridor_constraints(e,distances,times,(m1,m2,m3),base,forward,normal,
                                          moving_threshold=road_moving_threshold)
    pd_rows,pd_rhs=pd_lateral_constraints(e,distances,forward,normal,physical_limits=True) if physical_limits else pd_lateral_constraints(e,distances,forward,normal)
    road_rows.extend(pd_rows);road_rhs.extend(pd_rhs)
    if road_rows:
        rows.append(np.asarray(road_rows));rhs.append(np.asarray(road_rhs))
    from autonav.planning.references.sac_stationary_suffix import stationary_suffix_constraints
    gate=stationary_suffix_constraints(distances,ego)
    if gate is None:return None
    rows.extend(gate[0]);rhs.extend(gate[1])
    matrix=np.vstack(rows);limits=np.concatenate(rhs)
    points=ego.position+distances[:,None]*forward
    target=np.array([(project(e.route.center,p)[1]-p)@normal for p in points])
    constraints=np.r_[np.c_[matrix,np.zeros((len(matrix),30))],
                       np.c_[np.eye(30),-np.eye(30)],np.c_[-np.eye(30),-np.eye(30)]]
    # The ego heading rotates while changing lanes. A legal target lane can
    # need >4m lateral displacement in that frame. Retain mapped footprint,
    # PD and physical rows; the opt-in solve removes only this coordinate box.
    knot_bounds = [(None,None)]*30 if map_bounded_knots else [(-4.,4.)]*30
    result=linprog(np.r_[np.zeros(30),np.linspace(.1,1,30)],A_ub=constraints,
                   b_ub=np.r_[limits,target,-target],
                   bounds=knot_bounds+[(0.,None)]*30,method='highs')
    if not result.success:
        return retry()
    if physical_limits:
        from autonav.planning.references.sac_lateral_physics import tangential_jerk_linearization
        # Longitudinal jerk alone does not bound tangential jerk while turning.
        # Refine the same 30 knots (not extra policy/fan samples), keeping every
        # existing LP row. Final nonlinear checks remain mandatory.
        for _ in range(3):
            knots=result.x[:30]
            vy,ay,jy=[constant+matrix@knots for constant,matrix in zip(y0,(m1,m2,m3))]
            valid=np.sqrt(derivatives[0][:,0]**2+vy**2)>=.01
            if not np.any(valid):break
            value,jacobian=tangential_jerk_linearization(
                derivatives[0][valid,0],a[valid],j[valid],vy[valid],ay[valid],jy[valid],
                (m1[valid],m2[valid],m3[valid]))
            if np.max(abs(value))<=19.:break
            offset=value-jacobian@knots
            constraints=np.r_[constraints,np.c_[jacobian,np.zeros_like(jacobian)],
                              np.c_[-jacobian,np.zeros_like(jacobian)]]
            limits_full=np.r_[limits,target,-target] if _==0 else limits_full
            limits_full=np.r_[limits_full,19.-offset,19.+offset]
            result=linprog(np.r_[np.zeros(30),np.linspace(.1,1,30)],A_ub=constraints,
                b_ub=limits_full,bounds=knot_bounds+[(0.,None)]*30,method='highs')
            if not result.success:return retry()
    original=points+result.x[:30,None]*normal
    if not trial:return original
    refined,history=refine(e,distances,forward,normal,
        np.r_[np.zeros(30),np.linspace(.1,1,30)],constraints,
        limits_full if 'limits_full' in locals() else np.r_[limits,target,-target],knot_bounds+[(0.,None)]*30)
    record(e,history,refined is not None,_relaxed_heading)
    if refined is not None:return refined
    return None if _relaxed_heading else original

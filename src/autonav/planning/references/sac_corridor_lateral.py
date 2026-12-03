"""Opt-in lane-change lateral interpolant with explicit maneuver room."""
import numpy as np
from scipy.optimize import linprog
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_lateral_profile import _trajectory, _lateral_matrices
from autonav.planning.references.sac_lateral_corridor import corridor_constraints


def corridor_lateral_profile(e, distances, *, extra_times=()):
    """Shape a slow curved launch without changing its actual anchor.

    Linearized curvature constraints are only a candidate-generation method.
    They neither replace nor relax the nonlinear production checks.
    """
    ego=e.ego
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
    for matrix,constant,limit in [(curvature,curvature0,np.full(len(v),.28)),
                                 (rate,rate0,np.full(len(v),.32)),
                                 (m1,y0[0],.35*v)]:
        matrix,constant,limit=matrix[moving],constant[moving],limit[moving]
        rows.extend([matrix,-matrix]);rhs.extend([limit-constant,limit+constant])
    # Do not leave unbounded lateral knots in a stationary tail.
    rows.extend([m1,-m1,m3,-m3])
    rhs.extend([.35*v-y0[0],.35*v+y0[0],np.full(len(v),2.)-y0[2],np.full(len(v),2.)+y0[2]])
    road_rows,road_rhs=corridor_constraints(e,distances,times,(m1,m2,m3),base,forward,normal)
    if road_rows:
        rows.append(np.asarray(road_rows));rhs.append(np.asarray(road_rhs))
    matrix=np.vstack(rows);limits=np.concatenate(rhs)
    points=ego.position+distances[:,None]*forward
    target=np.array([(project(e.route.center,p)[1]-p)@normal for p in points])
    constraints=np.r_[np.c_[matrix,np.zeros((len(matrix),30))],
                       np.c_[np.eye(30),-np.eye(30)],np.c_[-np.eye(30),-np.eye(30)]]
    result=linprog(np.r_[np.zeros(30),np.linspace(.1,1,30)],A_ub=constraints,
                   b_ub=np.r_[limits,target,-target],
                   bounds=[(-4.,4.)]*30+[(0.,None)]*30,method='highs')
    if not result.success:
        return None
    return points+result.x[:30,None]*normal

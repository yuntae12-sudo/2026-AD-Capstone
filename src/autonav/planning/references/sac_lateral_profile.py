"""Experimental small-angle lateral solve; the full checker is authoritative."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from scipy.optimize import linprog
from autonav.environment.womd_control.control import Trajectory
from autonav.environment.womd_control.interpolation import current_interpolation, interpolation_scope
from autonav.environment.womd_control.geometry import project
from autonav.planning.references.sac_linear_model import raw_candidate_model, candidate_stationary_suffix


def _trajectory(x, y, velocity, acceleration):
    return Trajectory(SimpleNamespace(generated_tick=0, anchor_world_xy=np.zeros(2),
        anchor_yaw=0., anchor_velocity_world=np.asarray(velocity),
        anchor_acceleration_world=np.asarray(acceleration), xy_world=np.c_[x, y]),
        align_stationary_suffix=not raw_candidate_model(),
        model_stationary_suffix=candidate_stationary_suffix())


def _lateral_matrices(extra_times=()):
    method=current_interpolation()
    with interpolation_scope(method):
        return _lateral_matrices_for(method,extra_times,raw_candidate_model(),candidate_stationary_suffix())


@lru_cache(maxsize=16)
def _lateral_matrices_for(method,extra_times,raw_model=False,stationary_suffix=None):
    times=np.unique(np.r_[np.arange(0,3.0001,.002),
                         np.arange(.1,3.,.1)-1e-8,np.arange(.1,3.,.1)+1e-8,
                         extra_times])
    x=np.arange(1,31)*.1
    matrices=[]
    for basis in np.eye(30):
        tr=_trajectory(x,basis,[1.,0.],[0.,0.])
        matrices.append(np.array([tr.evaluate(times,d)[:,1] for d in (1,2,3)]))
    return times,np.moveaxis(np.asarray(matrices),0,-1)


def bounded_lateral_profile(e, distances, *, extra_times=()):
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
                                 (rate,rate0,np.full(len(v),.42)),
                                 (m1,y0[0],.1*v)]:
        matrix,constant,limit=matrix[moving],constant[moving],limit[moving]
        rows.extend([matrix,-matrix]);rhs.extend([limit-constant,limit+constant])
    # Do not leave unbounded lateral knots in a stationary tail.
    rows.extend([m1,-m1,m3,-m3])
    rhs.extend([.1*v-y0[0],.1*v+y0[0],np.ones(len(v))-y0[2],np.ones(len(v))+y0[2]])
    matrix=np.vstack(rows);limits=np.concatenate(rhs)
    points=ego.position+distances[:,None]*forward
    target=np.array([(project(e.route.center,p)[1]-p)@normal for p in points])
    constraints=np.r_[np.c_[matrix,np.zeros((len(matrix),30))],
                       np.c_[np.eye(30),-np.eye(30)],np.c_[-np.eye(30),-np.eye(30)]]
    result=linprog(np.r_[np.zeros(30),np.linspace(.1,1,30)],A_ub=constraints,
                   b_ub=np.r_[limits,target,-target],
                   bounds=[(-1.,1.)]*30+[(0.,None)]*30,method='highs')
    if not result.success:
        return None
    return points+result.x[:30,None]*normal

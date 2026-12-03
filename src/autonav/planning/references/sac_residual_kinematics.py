"""Opt-in command residual projection into the existing kinematic feasible set.

Search only along the sampled residual, without new policy samples or replacing
its direction. This is an explicit rule-assisted action adapter. It is not a
claim of learned improvement or a collision/road certificate. Seven final fan
candidates still go through the full unchanged checker.
"""
import numpy as np
import time
from autonav.contracts.planning import Maneuver
from autonav.safety.trajectory import SceneObjects, _reference_kinematics
from autonav.safety.types import CheckResult


class StopResidualKinematics:
    def __init__(self,reference,modes=(Maneuver.STOP,),fan_geometry=None):
        self.reference=reference
        self.modes=frozenset(modes)
        self.fan_geometry=fan_geometry
    @property
    def active(self):return self.reference.active
    def center(self,e,token,original):
        mode=e.command.draft.maneuver
        if mode not in self.modes:return self.reference.center(e,token,original)
        root=self.reference
        while hasattr(root,'reference'):root=root.reference
        offset=root.residual_offset;captured={}
        def remember(*args):
            result=offset(*args);captured['offset']=np.array(result,copy=True);return result
        root.residual_offset=remember
        try:full,detail=self.reference.center(e,token,original)
        finally:root.residual_offset=offset
        if not detail.get('active') or 'offset' not in captured:
            return full,dict(detail,residual_projection_status='REFERENCE_UNAVAILABLE')
        objects=e._check_objects();scene=SceneObjects(objects);tr=e._trajectory(full)
        max_other=scene.max_speed_at(tr.end-e.tick*.1) if hasattr(scene,'max_speed_at') else scene.max_speed
        checks=0;trials=0;started=time.perf_counter()
        def evidence():
            return dict(residual_projection_checks=checks,residual_projection_trials=trials,
                residual_projection_seconds=time.perf_counter()-started,
                residual_projection_scope='seven_fan_full_check' if self.fan_geometry is not None else 'kinematics')
        def valid(proposal):
            nonlocal checks,trials
            trials+=1
            if self.fan_geometry is not None:
                paths,_=self.fan_geometry.expand(proposal.xy_world,e.ego.yaw,e.ego.speed)
                for i,path in enumerate(paths):
                    candidate=proposal if i==0 else e.proposal_from_world(path,token,
                        sequence='follow-ray-check',model_version='follow-residual-ray-v1')
                    checks+=1
                    if e._check(e._trajectory(candidate),objects).valid:return True
                return False
            checks+=1
            return not isinstance(_reference_kinematics(e._trajectory(proposal),e.tick,max_other),CheckResult)
        if valid(full):return full,dict(detail,residual_projection_scale=1.,**evidence())
        delta=captured['offset'];base=full.xy_world-delta
        def make(scale):return e.proposal_from_world(base+scale*delta,token,
            sequence=mode.value.lower()+'-kinematic-projection',model_version=mode.value.lower()+'-residual-ray-v1')
        safe=make(0.)
        if not valid(safe):
            return full,dict(detail,residual_projection_status='BASE_INFEASIBLE_ORIGINAL_RECHECKED',**evidence())
        lower,upper=0.,1.
        # Feasibility need not be monotone. Retain only actually checked points;
        # do not claim a globally maximal residual or skip the final full check.
        for _ in range(8):
            middle=(lower+upper)/2;candidate=make(middle)
            if valid(candidate):lower,safe=middle,candidate
            else:upper=middle
        return safe,dict(detail,residual_projection_scale=lower,**evidence(),
            residual_projection_status=('FAN_RAY_SEARCH_FINAL_RECHECK_REQUIRED' if self.fan_geometry is not None
                                        else 'KINEMATIC_RAY_SEARCH_FULL_CHECK_REQUIRED'))

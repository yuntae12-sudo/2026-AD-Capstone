"""Recorded STOP boundary violation must trigger candidate refinement.

The virtual PD vehicle stays behind the rejected reference. Checking only that
vehicle misses a real command constraint; the reference cannot be waived.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from autonav.contracts.planning import Maneuver
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.scenarios.road_geometry import Route, box, project
from autonav.planning.interpolation import interpolation_scope
from autonav.planning.references.sac_pd_reference_v29 import StableRearStopReference
from autonav.planning.references.sac_pd_reference_v30 import RefinedCandidateReference
from autonav.planning.references.stop import virtual_stop_excess, reference_stop_excess


def recorded_case():
    data=json.loads((Path(__file__).parents[1]/'fixtures/stop_reference_boundary_3146.json').read_text())
    raw=data['ego']
    ego=Ego(**{k:np.asarray(v) if k in ('position','velocity','acceleration') else v for k,v in raw.items()})
    center=np.asarray(data['route_center'])
    route=Route('fixture',(),center,center,center,np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]),
                np.full(len(center),15.),0.,100.,())
    e=NS(ego=ego,memory=PDMemory(**data['memory']),route=route,tick=data['tick'],
         longitudinal_kp=data['longitudinal_kp'],settings={'stop_position_tolerance_m':data['stop_position_tolerance_m']},
         stop_reasons={'traffic'},_map_stops=lambda:[],
         command=NS(draft=NS(maneuver=Maneuver.STOP,target_pose_world=np.asarray(data['target_pose']))))
    proposal=NS(generated_tick=e.tick,anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
                anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,
                xy_world=np.asarray(data['xy_world']))
    return data,e,proposal


def test_reference_overshoot_refines_even_when_virtual_pd_stays_inside(monkeypatch):
    data,e,proposal=recorded_case()
    target=e.command.draft.target_pose_world.copy()
    with interpolation_scope(data['interpolation_method']):
        tr=Trajectory(proposal)
        time=data['failure']['trajectory_time_s']
        corners=box(tr.evaluate(time),tr.yaw(time),e.ego.length,e.ego.width)
        limit=project(e.route.center,target[:2])[0]+e.ego.length/2+e.settings['stop_position_tolerance_m']
        excess=float(e.route.project_many(corners)[0].max()-limit)
        assert excess==pytest.approx(.0011826216955483915,abs=1e-8)
        assert virtual_stop_excess(e,proposal)==0.
        # The actual recorded candidate is returned by the upstream generator.
        # Verify it triggers refinement instead of silently trusting the PD-only
        # bound. End-to-end correction is checked by the native driving replay.
        monkeypatch.setattr(StableRearStopReference,'center',
            lambda *_:(proposal,{'source':'COMMAND_AWARE_REFERENCE'}))
        _,detail=RefinedCandidateReference(NS()).center(e,None,None)
    assert detail['stop_bound_refinements']>0
    assert detail['stop_bound_correction_m']>=excess
    np.testing.assert_array_equal(e.command.draft.target_pose_world,target)


@pytest.mark.parametrize('end,expected',[(1.,0.),(1.03,.02)])
def test_reference_bound_retains_future_rest_heading_at_nonzero_tick(end,expected):
    ego=Ego(np.zeros(2),np.zeros(2),np.zeros(2),True,.02,5.,2.)
    e=NS(ego=ego,tick=17,settings={'stop_position_tolerance_m':1.},
         route=NS(center=np.array([[0.,0.],[20.,0.]]),project_many=lambda p:(p[:,0],)),
         command=NS(draft=NS(target_pose_world=np.array([.01,0.,0.]))))
    u=np.minimum(np.arange(1,31)*.1/2.,1.)
    x=end*(10*u**3-15*u**4+6*u**5)
    proposal=NS(generated_tick=17,anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
                anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,
                xy_world=np.c_[x,np.zeros(30)])
    with interpolation_scope('local_five_point_v1'):
        # The five-point interpolant has a 1.15 micrometre overshoot between
        # terminal knots. The production checker still uses its 1e-6 limit.
        assert reference_stop_excess(e,proposal)==pytest.approx(expected,abs=2e-6)

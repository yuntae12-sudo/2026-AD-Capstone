from types import SimpleNamespace as NS
import numpy as np
import pytest
from autonav.contracts.control import Ego, PDMemory
from autonav.planning.trajectory import Trajectory
from autonav.control.pd import pd_control
from autonav.planning.references.sac_pd_reference import pd_profile, pd_reference_speed


def trajectory(points,speed=10.,acceleration=0.):
    return Trajectory(NS(generated_tick=0,anchor_world_xy=np.zeros(2),anchor_yaw=0.,
        anchor_velocity_world=np.array([speed,0.]),anchor_acceleration_world=np.array([acceleration,0.]),
        xy_world=np.c_[points,np.zeros(30)]))


def test_inverse_first_reference_matches_existing_filtered_pd_equation():
    memory=PDMemory(previous_e_v=.1,filtered_de_v=.3,errors_valid=True)
    speed=pd_reference_speed(10.,-1.,memory)
    # This isolates the controller equation; feasibility is checked separately.
    reference=NS(end=3.,evaluate=lambda t,d=0:np.array([speed,0.]) if d==1 else np.array([10*t,0.]),yaw=lambda t:0.)
    ego=Ego(np.zeros(2),np.array([10.,0.]),np.zeros(2),True,0.,4.,2.)
    control,_=pd_control(reference,ego,memory,0)
    assert control.acceleration_mps2==pytest.approx(-1.)


def test_pd_aware_candidate_brakes_without_changing_controller_or_jerk_limit():
    from autonav.planning.references.sac_command_reference import _reference
    from autonav.contracts.planning import Maneuver
    ego=Ego(np.zeros(2),np.array([10.,0.]),np.zeros(2),True,0.,4.,2.)
    route=NS(center=np.array([[0.,0.],[500.,0.]]),length=500.,speed_limit=lambda xy:15.)
    e=NS(ego=ego,route=route,command=NS(draft=NS(maneuver=Maneuver.STOP,target_pose_world=[30.,0.,0.])))
    old=_reference(e)
    old_control,_=pd_control(trajectory(old[:,0]),ego,PDMemory(),0)
    positions=pd_profile(10.,0.,2.,pd_reference_speed(10.,-2.,PDMemory()),60.)
    assert positions is not None
    tr=trajectory(positions)
    new_control,_=pd_control(tr,ego,PDMemory(),0)
    assert new_control.acceleration_mps2<old_control.acceleration_mps2-.3
    times=np.linspace(0.,3.,30001)
    assert tr.evaluate(times,1)[:,0].min()>=-1e-7
    assert abs(tr.evaluate(times,2)[:,0]).max()<=5.5+1e-6
    assert abs(tr.evaluate(times,3)[:,0]).max()<=18.5+1e-6


def test_impossible_stopping_distance_returns_infeasible():
    assert pd_profile(14.,0.,0.,13.5,1.) is None


def test_lane_entry_speed_responds_only_to_rear_projected_conflict():
    from dataclasses import replace
    from autonav.planning.references.sac_pd_reference import lateral_entry_speed
    ego=Ego(np.zeros(2),np.array([11.,0.]),np.zeros(2),True,0.,5.,2.3)
    actor=replace(ego,position=np.array([-6.,3.6]),velocity=np.array([12.6,-1.]))
    e=NS(ego=ego,route=NS(speed_limit=lambda p:15.),_check_objects=lambda:[actor])
    speed,ids=lateral_entry_speed(e,10.)
    assert speed==pytest.approx(13.1) and ids
    e._check_objects=lambda:[replace(actor,position=np.array([6.,3.6]))]
    assert lateral_entry_speed(e,10.)==(10.,[])
    e._check_objects=lambda:[replace(actor,velocity=np.array([12.6,0.]))]
    assert lateral_entry_speed(e,10.)==(10.,[])


def test_curving_candidate_straightens_before_near_zero_future_speed():
    from autonav.planning.references.sac_pd_reference import curve_positions
    from autonav.contracts.planning import Maneuver
    # Regression: a decelerating, almost-aligned vehicle at a finite lane end.
    # Curvature-rate previously exceeded 60 at the slow terminal knot.
    ego=Ego(np.zeros(2),np.array([8.488636,-.177295]),
            np.array([-.928192,.248260]),True,-.02088,5.286,2.332)
    route=NS(center=np.array([[-40.,.08],[20.,.10]]),length=60.)
    e=NS(ego=ego,route=route,command=NS(draft=NS(maneuver=Maneuver.MERGE)))
    positions=pd_profile(ego.speed,float(ego.acceleration@(ego.velocity/ego.speed)),
                         2.58,8.17083,12.9148,jerk_budget=16.)
    assert positions is not None
    points,_=curve_positions(e,positions)
    tr=Trajectory(NS(generated_tick=0,anchor_world_xy=ego.position,anchor_yaw=ego.yaw,
                    anchor_velocity_world=ego.velocity,anchor_acceleration_world=ego.acceleration,
                    xy_world=points))
    t=np.linspace(0.,3.,30001)
    v,a,j=(tr.evaluate(t,d) for d in (1,2,3));speed=np.linalg.norm(v,axis=1)
    cross=lambda x,y:x[:,0]*y[:,1]-x[:,1]*y[:,0]
    rate=cross(v,j)/speed**3-3*cross(v,a)*np.sum(v*a,axis=1)/speed**5
    assert speed[-1]<.2
    assert abs(rate[speed>=.01]).max()<.5


def test_finite_route_can_make_avoid_completion_impossible_even_without_body_margin():
    from scripts.audit_sac_command_feasibility import passing_lower_bound
    route=NS(center=np.array([[0.,0.],[50.,0.]]),length=50.)
    assert passing_lower_bound(route,[55.,3.],5.,4.)==pytest.approx(54.5)
    assert passing_lower_bound(route,[30.,3.],5.,4.)<route.length


def test_post_lateral_recovery_cannot_leak_to_other_episode_or_follow():
    from autonav.planning.references.sac_pd_reference import PDAwareReference
    from autonav.contracts.planning import Maneuver
    fallback=NS(active=False,center=lambda *args:('original',{'source':'legacy'}))
    ref=PDAwareReference(fallback)
    ref.lateral_recovery_route=('previous-episode','target-route')
    e=NS(route=NS(route_id='target-route'),command=NS(draft=NS(maneuver=Maneuver.KEEP)))
    assert ref.center(e,NS(episode_uid='new-episode'),None)[0]=='original'
    e.command.draft.maneuver=Maneuver.FOLLOW
    assert ref.center(e,NS(episode_uid='previous-episode'),None)[0]=='original'

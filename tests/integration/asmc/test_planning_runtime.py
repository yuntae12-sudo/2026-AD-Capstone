"""Original runtime contracts; forced commands, not driving performance."""
from pathlib import Path
import time

import pytest
import yaml

from autonav.integration.asmc.planning import NativePlanningRuntime

ROOT = Path(__file__).resolve().parents[3] / 'outputs/asmc_pd_baseline_review'
LIB = ROOT / 'full-native/libplanning_bridge.so'
pytestmark = pytest.mark.skipif(not LIB.exists(), reason='isolated native ASMC build unavailable')


@pytest.fixture
def native(tmp_path):
    upstream = ROOT / 'upstream'
    base = upstream / 'src/asmc_planner/config'
    data = yaml.safe_load((base/'frenet/params.yaml').read_text())
    shape = data['planner']['vehicle_shape']
    shape.update(length=5.286, width=2.332, rear_overhang=5.286/2,
                 road_outer_width=2.332+2*shape['boundary_reserve_each_side_m'])
    data['planner']['avoid']['rear_overhang'] = 5.286/2
    data['planner']['visualization']['enabled'] = False
    data['waypoint_file'] = str(upstream/'R_KR_PG_KATRI/2026_molit_comp_global_path.txt')
    data['avoid_hd_map']['directory'] = str(base/'hd_map')
    cfg = tmp_path/'params.yaml'
    cfg.write_text(yaml.safe_dump(data))
    with NativePlanningRuntime(LIB, dict(planner_configuration=str(cfg))) as runtime:
        yield runtime


def observation(native, stamp=1., station=680.):
    x,y,yaw,k = native.reference_pose(station)
    return dict(source_stamp=stamp, objects=[], ego=dict(
        reference_point='BOX_CENTER', stamp=stamp, valid=True,
        x=x,y=y,yaw=yaw,curvature=k,speed=5.,acceleration=0.))


def command(maneuver=0, stamp=1., **changes):
    return dict(command_id=1,maneuver=maneuver,request=1,stamp=stamp,
                valid_until=stamp+.5,desired_speed=8.,**changes)


def test_keep_and_twenty_hz_reuse_observation(native):
    first=native.step(1.,observation=observation(native),command=command())
    assert first['handled'] and first['trajectory']['valid']
    assert first['trajectory']['failure_reason']==0
    assert first['feedback']['command_accepted']
    second=native.step(1.05)
    assert second['steady_time']==1.05
    assert second['trajectory']['stamp']==1.
    assert second['trajectory']['valid']


def test_receipt_timeout_depends_on_simulation_time(native):
    first=native.step(1.,observation=observation(native),command=command())
    assert first['trajectory']['valid']
    time.sleep(.35)
    assert native.step(1.05)['trajectory']['valid']
    stale=native.step(1.4,command=command(stamp=1.4))
    assert stale['feedback']['trajectory_source']==4
    assert stale['trajectory']['failure_reason'] in (3,5)


def test_invalid_command_uses_native_safe_stop(native):
    result=native.step(1.,observation=observation(native),command=command(frame='wrong'))
    assert not result['feedback']['command_accepted']
    assert result['feedback']['result_code']==2
    assert result['feedback']['trajectory_source']==4
    assert result['trajectory']['failure_reason']==6


@pytest.mark.parametrize('maneuver',[5,6])
def test_native_stop_modes(native,maneuver):
    x,y,yaw,_=native.reference_pose(710.)
    import math
    request=command(maneuver,has_target_pose=maneuver==5,
                    target_pose=[x,y,0,0,0,math.sin(yaw/2),math.cos(yaw/2)])
    result=native.step(1.,observation=observation(native),command=request)
    assert result['feedback']['command_accepted']
    assert result['trajectory']['valid']
    assert result['trajectory']['failure_reason']==0


def test_bad_clock_does_not_consume_cycle(native):
    with pytest.raises(ValueError,match='positive'):
        native.step(0.,observation=observation(native),command=command())
    assert native.step(1.,observation=observation(native),command=command())['handled']
    with pytest.raises(ValueError,match='increase'):
        native.step(1.)

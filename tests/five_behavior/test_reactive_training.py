"""Separate approved traffic protocol; no optimizer/training execution."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from autonav.contracts.planning import Maneuver
from autonav.environment.five_behavior import reactive_rear
from autonav.training.sac.five_behavior_data import load_configuration
from autonav.training.sac.five_behavior import BalancedBehaviorReplay
from autonav.training.sac.checkpoint import save_checkpoint, load_checkpoint

TRIAL=dict(status='USER_APPROVED_SEPARATE_TRAINING_EXPERIMENT',
           model='bounded_command_rear_idm_v2',ego_visible=True)


def test_training_requires_exact_explicit_traffic_protocol(tmp_path):
    c=json.loads(Path('configs/experiments/sac_five_behavior_reactive1000_20261128.json').read_text())
    c['training_permitted']=True
    p=tmp_path/'config.json';p.write_text(json.dumps(c))
    assert load_configuration(p)['traffic_protocol']=='bounded_command_rear_idm_v2'
    c.pop('traffic_protocol');p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='traffic protocol'):load_configuration(p)


def test_training_protocol_cannot_hide_ego():
    reactive_rear.validate_trial(TRIAL)
    with pytest.raises(ValueError):reactive_rear.validate_trial(dict(TRIAL,ego_visible=False))
    with pytest.raises(ValueError):reactive_rear.validate_trial(dict(TRIAL,model='bounded_rear_idm_v1'))


def test_mapped_pilot_is_explicit_and_old_comparison_stays_disabled(tmp_path):
    c=load_configuration('configs/experiments/sac_five_behavior_mapped1000_20261130.json')
    assert c['training_permitted'] and c['online_updates']==1000
    assert not c['pilot_admission']['driving_qualified']
    c.pop('traffic_protocol');p=tmp_path/'pilot.json';p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='traffic protocol'):load_configuration(p)
    c=json.loads(Path('configs/experiments/sac_five_behavior_mapped_rear_validation_v1.json').read_text())
    c['training_permitted']=True;p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='diagnostic only'):load_configuration(p)


@pytest.mark.parametrize('mode',list(Maneuver))
def test_waiting_rear_uses_the_accepted_command_route(mode,monkeypatch):
    source=object();target=object();seen=[]
    e=SimpleNamespace(settings={'experimental_traffic':TRIAL},route=source,target_route=target,
        command=SimpleNamespace(draft=SimpleNamespace(maneuver=mode)))
    reactive_rear.attach(e,0)
    assert e.traffic_experiment['selected_actor_id'] is None
    assert e._reactive_route is None  # no hypothetical AVOID choice at reset
    monkeypatch.setattr(reactive_rear,'select_rear',lambda env:(seen.append(env._reactive_route) or None,env._reactive_route))
    reactive_rear.maybe_attach(e)
    assert seen==[target if mode in (Maneuver.MERGE,Maneuver.AVOID) else source]
    # Selection stays fixed after activation rather than replacing traffic on command changes.
    e.traffic_experiment['selected_actor_id']=42
    reactive_rear.maybe_attach(e)
    assert len(seen)==1


def test_reactive_checkpoint_and_replay_reject_log_environment(tmp_path):
    replay=BalancedBehaviorReplay(capacity=4,versions={'traffic_semantics':TRIAL})
    versions=dict(replay.versions);state={'weights':np.ones(2)}
    save_checkpoint(tmp_path/'checkpoint',state,replay,versions,{},episode_boundary=True)
    wrong=dict(versions,traffic_semantics={'model':'log_replay'})
    with pytest.raises(ValueError,match='incompatible checkpoint'):
        load_checkpoint(tmp_path/'checkpoint',state,wrong,replay_type=BalancedBehaviorReplay)
    with pytest.raises(ValueError):
        BalancedBehaviorReplay.load(tmp_path/'checkpoint/replay.npz',wrong)

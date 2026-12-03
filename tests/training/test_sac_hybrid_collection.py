import json
from pathlib import Path
import numpy as np

from autonav.planning.fan.sac_fan_selector import HybridFanSelector
from autonav.training.sac.hybrid_collection import collect_hybrid_step
from autonav.planning.sac.policy import proposal_from_action
from autonav.training.sac.replay import Replay
from autonav.environment.womd_control.environment import SACPlanningEnvironment
from tests.environment.test_sac_fan_restart import stopped
from tests.environment.test_womd_control import scene


def configuration():
    return json.loads((Path(__file__).resolve().parents[2]/'configs/experiments/sac_fan_adaptive_v5.json').read_text())


def test_replay_uses_policy_gaussian_action_not_the_recovery_candidate():
    e=SACPlanningEnvironment();b=e.reset(stopped())
    raw=np.tile([-.01,0.],(30,1)).astype(np.float64)
    replay=Replay(4,versions={'action_semantics':'policy_gaussian_before_hybrid_adapter_v1'})
    result=collect_hybrid_step(e,b,lambda env,token:proposal_from_action(env,token,raw),
                               HybridFanSelector(configuration()),replay)
    assert result.selection['policy_action_changed']
    assert result.step.result.check_result.valid
    assert not np.array_equal(result.step.result.raw_proposal.raw_u,raw)
    np.testing.assert_array_equal(result.transition.raw_u,raw)
    np.testing.assert_array_equal(replay.arrays['raw_u'][0],raw)
    np.testing.assert_array_equal(replay.arrays['next_obs'][0],result.step.boundary.sac_observation.flatten())
    assert not result.transition.teacher_accepted and replay.size==1


def test_forward_policy_action_and_submitted_candidate_match_when_no_intervention():
    e=SACPlanningEnvironment();b=e.reset(scene())
    original=proposal_from_action(e,b.token,np.zeros((30,2)))
    result=collect_hybrid_step(e,b,lambda *_:original,HybridFanSelector(configuration()))
    assert not result.selection['policy_action_changed']
    assert result.step.result.raw_proposal is original
    np.testing.assert_array_equal(result.transition.raw_u,original.raw_u)

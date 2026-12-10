"""One PPO decision spans actual SAC/PD and forced lifecycle ticks."""
from dataclasses import dataclass
import numpy as np

from autonav.contracts.planning import ContractError
from autonav.integration.ppo_sac import ACTION_NAMES, PPOSACBridge
from autonav.scenarios.road_geometry import project
from autonav.training.sac.five_behavior import reward_for_tick
from autonav.training.ppo.returns import discounted_tick_rewards


@dataclass(frozen=True)
class DecisionResult:
    boundary: object
    reward: float
    discount: float
    delta_ticks: int
    bootstrap: bool
    episode_end: bool
    trace: tuple


def collect_decision(env, boundary, action, candidate_token, proposer, selector,
                     gamma=0.99, tick_observer=None):
    """Select exactly once; no additional/fabricated PPO actions during HOLD.

    Finite-record/time truncations end this task and have zero bootstrap, as
    in the original five-action trainer. A rollout batch ending at a live
    decision boundary keeps bootstrap and must use that next observation.
    """
    observation = boundary.ppo_observation
    if (not boundary.needs_ppo_action or observation is None or boundary.terminated
            or boundary.truncated or boundary.token != env.token):
        raise ContractError('current live PPO decision boundary required')
    observation.token.require_current(env.token)
    observation.validate_selection(action, candidate_token)
    receipt, boundary = env.select(action, boundary.token)
    if not receipt.accepted:
        raise ContractError('sampled PPO command rejected: ' + str(receipt.reason))
    # Selection may change the route used by rewards. Capture before-step
    # state only after accepting the sampled command, as in native PPO.
    bridge = PPOSACBridge(env, None, proposer, selector, action_names=ACTION_NAMES)
    rewards, trace = [], []
    while True:
        before, previous, route = env.ego, env.ego_at(env.frame-1), env.route
        progress = project(route.center, before.position)[0]
        old_tick = env.tick
        forced = not boundary.needs_sac_action
        step = bridge.execute(boundary)
        result, boundary = step.result, step.boundary
        if result is None or env.tick != old_tick+1:
            raise ContractError('collector requires exactly one physical tick')
        reward = reward_for_tick(env, result, before, previous, route, progress)
        if not result.sample_valid or not reward.sample_valid or not np.isfinite(reward.training):
            raise ValueError(
                'DATA_CORRUPTION: discard this unfinished rollout; '
                f'scene={env.token.scene_id} tick={env.tick} frame={env.frame} '
                f'sample_valid={result.sample_valid} reward_valid={reward.sample_valid} '
                f'reward={reward.training} terminal_reason={result.terminal_reason}')
        rewards.append(reward.training)
        trace.append(dict(tick=env.tick, forced=forced, source=result.source.value,
            action=int(action) if len(rewards)==1 else None,
            command=result.executed_command_snapshot.draft.maneuver.value,
            reward=reward.training, reward_terms=reward.terms,
            check_valid=result.check_result.valid, check_reason=result.check_result.reason,
            events=list(result.event_flags),
            terminal_reason=result.terminal_reason.value if result.terminal_reason else None))
        if tick_observer is not None:
            tick_observer(env, step, reward, trace[-1])
        ended = boundary.terminated or boundary.truncated
        if ended or boundary.needs_ppo_action:
            break
    if not ended and (boundary.ppo_observation is None or not boundary.ppo_observation.action_mask.any()):
        raise ContractError('missing bootstrap observation')
    reward, discount = discounted_tick_rewards(rewards, gamma)
    return DecisionResult(boundary, reward, discount, len(rewards), not ended, ended, tuple(trace))

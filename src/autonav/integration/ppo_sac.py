"""One physical tick of externally supplied PPO → SAC → seven-fan → PD.

No PPO observation encoder, weights, reward or training semantics are assumed.
The caller supplies a policy consuming the current PPOObservation and returning
one action index in ACTION_NAMES order. Recurrent PPO state stays caller-owned.
"""
from dataclasses import dataclass
from numbers import Integral

from autonav.contracts.planning import ContractError, Maneuver

ACTION_NAMES = tuple(mode.value for mode in Maneuver)


@dataclass(frozen=True)
class HandoffStep:
    boundary: object
    receipt: object = None
    result: object = None
    policy_proposal: object = None
    selection: dict | None = None


class PPOSACBridge:
    def __init__(self, environment, ppo_action, sac_proposer, selector, *, action_names):
        if tuple(action_names) != ACTION_NAMES:
            raise ContractError('PPO action schema must be KEEP/FOLLOW/MERGE/AVOID/STOP; map explicitly')
        self.environment = environment
        self.ppo_action = ppo_action
        self.sac_proposer = sac_proposer
        self.selector = selector

    def step(self, boundary):
        e = self.environment
        e._require(boundary.token)
        if boundary.terminated or boundary.truncated:
            raise ContractError('reset before stepping a terminated episode')
        receipt = None
        if boundary.needs_ppo_action:
            observation = boundary.ppo_observation
            action = self.ppo_action(observation)
            if isinstance(action, bool) or not isinstance(action, Integral) or not 0 <= action < 5:
                raise ContractError('PPO must return one integer action index in [0,4]')
            action = int(action)
            observation.validate_selection(action, observation.candidate_tokens[action])
            receipt, boundary = e.select(action, boundary.token)
            if not receipt.accepted:
                return HandoffStep(boundary=boundary, receipt=receipt)
        return self.execute(boundary, receipt=receipt)

    def execute(self, boundary, *, receipt=None):
        """Execute an already selected command, without another policy sample."""
        e = self.environment
        e._require(boundary.token)
        if boundary.terminated or boundary.truncated:
            raise ContractError('reset before stepping a terminated episode')
        if not boundary.needs_sac_action:
            result, next_boundary = e.step_forced(boundary.token)
            return HandoffStep(boundary=next_boundary, receipt=receipt, result=result)
        proposal = self.sac_proposer(e, boundary.token)
        submitted, selection = self.selector.select(e, boundary.token, proposal)
        result, next_boundary = e.step_waypoints(submitted, boundary.token)
        return HandoffStep(boundary=next_boundary, receipt=receipt, result=result,
                           policy_proposal=proposal, selection=selection)

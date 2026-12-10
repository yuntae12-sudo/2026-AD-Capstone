"""SAC inference adapter from actor state to waypoint proposals."""

from autonav.planning.sac.policy import Policy, proposal_from_action
import jax


def make_policy(state, seed, device, deterministic=False):
    with jax.default_device(device):
        policy = Policy(state.actor, seed, deterministic)

    def propose(e, token):
        with jax.default_device(device):
            raw = policy.action(e._boundary().sac_observation)
        return proposal_from_action(e, token, raw, version='five-behavior-joint-v1')

    return policy, propose

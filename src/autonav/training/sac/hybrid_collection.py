"""Collect the raw Gaussian action's outcome under an explicit hybrid adapter.

The actor/critic/entropy action is the original policy sample. The submitted
candidate is an environment-side effect and is recorded separately. This is
neither pure-SAC environment equivalence nor the density of the selected path.
"""
from dataclasses import dataclass, replace

from autonav.training.sac.collector import collect_step


ACTION_SEMANTICS = 'policy_gaussian_before_hybrid_adapter_v1'


@dataclass(frozen=True)
class HybridCollectedStep:
    step: object
    policy_proposal: object
    selection: dict
    transition: object


def collect_hybrid_step(environment, boundary, proposer, selector, replay=None):
    captured = {}

    def adapted(e, token):
        original = proposer(e, token)
        submitted, detail = selector.select(e, token, original)
        captured.update(original=original, detail=detail)
        return submitted

    # The ordinary collector computes the unchanged actual-state reward and
    # termination/next observation. Do not insert its selected-path action.
    step = collect_step(environment, boundary, adapted)
    original = captured['original']
    transition = (replace(step.transition, raw_u=original.raw_u, teacher_accepted=False)
                  if step.transition is not None else None)
    if transition is not None and replay is not None:
        replay.add(transition)
    return HybridCollectedStep(replace(step, transition=transition), original, captured['detail'], transition)

"""Seven-candidate adapter around the five-command, variable-duration collector."""
from dataclasses import dataclass, replace

from autonav.training.sac.five_behavior import collect_decision


@dataclass(frozen=True)
class FiveBehaviorCollectedStep:
    step: object
    policy_proposal: object
    submitted_proposal: object
    selection: dict
    transition: object


def collect_five_behavior_step(environment, boundary, proposer, selector, replay=None,
                               command_supplier=None, tick_observer=None):
    captured = {}

    def adapted(e, token):
        original = proposer(e, token)
        submitted, detail = selector.select(e, token, original)
        captured.update(original=original, submitted=submitted, detail=detail)
        return submitted

    step = collect_decision(environment, boundary, adapted,
                            command_supplier=command_supplier, tick_observer=tick_observer)
    # Q/entropy refer to the sampled Gaussian action BEFORE the deterministic
    # adapter, whose outcome is the actual reward. HOLD has no extra action.
    original = captured['original']
    transition = (replace(step.transition, raw_u=original.raw_u, teacher_accepted=False)
                  if step.transition is not None else None)
    if transition is not None and replay is not None:
        replay.add(transition)
    return FiveBehaviorCollectedStep(replace(step, transition=transition), original,
                                     captured['submitted'], captured['detail'], transition)

"""Opt-in short-drive command ablation; not a trained PPO or default supplier."""
from autonav.contracts.planning import Maneuver
from autonav.training.sac.five_behavior_runner import evaluation_supplier


def moving_lead_follow_supplier(primary):
    legacy=evaluation_supplier(primary)
    def select(e,boundary):
        available={m for i,m in enumerate(Maneuver) if boundary.ppo_observation.action_mask[i]}
        if primary in (Maneuver.KEEP,Maneuver.FOLLOW) and Maneuver.STOP in available and Maneuver.FOLLOW in available:
            choices=e.candidates()
            stop_reason=choices[Maneuver.STOP][2]
            lead_id=choices[Maneuver.FOLLOW][0].target_agent_id
            lead=e._objects().get(lead_id)
            # A traffic option is not an instruction to stop behind a moving
            # car's current position. Native signal/sign STOP is still priority.
            if stop_reason=='traffic' and lead is not None and lead.speed>e.settings['stop_speed_tolerance_mps']:
                receipt,result=e.select(Maneuver.FOLLOW,boundary.token)
                if not receipt.accepted:raise ValueError('diagnostic FOLLOW rejected')
                return result
        return legacy(e,boundary)
    return select

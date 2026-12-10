"""Five-mode reward/collection and mode-balanced replay, separate experiment version."""
from dataclasses import replace
import numpy as np
from autonav.contracts.planning import Maneuver, Source
from autonav.scenarios.road_geometry import project, wrap
from autonav.training.sac.collector import CollectedStep, PendingTransition
from autonav.training.sac.reward import calculate_reward, collision_ttc, RewardResult
from autonav.training.sac.replay import Replay
from autonav.planning.sac.observation import unpack_observation
from autonav.contracts.observation import CORE_SHAPES

REPLAY_SEMANTICS = 'schema3_five_behavior_signals_execution_v1'


def reward_for_tick(e,result,before,previous,route,progress):
    if not result.sample_valid:
        return RewardResult({},0.,0.,0.,0.,False,('DATA_CORRUPTION',),False)
    draft=result.executed_command_snapshot.draft
    ego=e.ego
    mode=draft.maneuver
    gap=None
    other=e._objects().get(draft.target_agent_id)
    if (mode==Maneuver.FOLLOW and other is None and e.target_cache is not None
            and e.command.draft.target_agent_id==draft.target_agent_id
            and e.tick-e.target_last_tick<=2):
        other=replace(e.target_cache,position=e.target_cache.position+
                      e.target_cache.velocity*(e.tick-e.target_last_tick)*.1)
    if mode==Maneuver.FOLLOW and other is not None:
        gap=project(route.center,other.position)[0]-project(route.center,ego.position)[0]-(ego.length+other.length)/2
    acceleration=(ego.speed-before.speed)/.1
    # Shared failure/comfort/fallback semantics, with maneuver-specific dense terms below.
    proxy=draft if mode in (Maneuver.KEEP,Maneuver.FOLLOW) else replace(draft,maneuver=Maneuver.KEEP)
    reward=calculate_reward(proxy,delta_s=project(route.center,ego.position)[0]-progress,
        speed=ego.speed,speed_limit=route.speed_limit(ego.position),gap=gap,
        ttc=collision_ttc(ego,e._objects().values()),acceleration=acceleration,
        jerk=(acceleration-(before.speed-previous.speed)/.1)/.1 if before.acceleration_valid else None,
        lateral_acceleration=.5*(ego.speed+before.speed)*wrap(ego.yaw-before.yaw)/.1,
        tracking_error=result.tracking_error.position_m if result.tracking_error else None,
        raw_rejected=result.raw_proposal is not None and not result.check_result.valid,
        source=result.source,terminal_reason=result.terminal_reason,flags=result.event_flags,
        command_violation=result.check_result.reason=='COMMAND_VIOLATION' or
            any(f in result.event_flags for f in ('FOLLOW_OVERTAKING','STOP_OVERSHOOT','SIGNAL_VIOLATION','STOP_SIGN_VIOLATION')))
    if mode in (Maneuver.KEEP,Maneuver.FOLLOW):
        return reward
    terms=dict(reward.terms)
    event=reward.event
    if mode==Maneuver.STOP:
        terms.pop('progress',None);terms.pop('speed',None)
        distance=abs(project(route.center,draft.target_pose_world[:2])[0]-project(route.center,ego.position)[0])
        terms['stop_distance']=0. if result.source==Source.HOLD else -.1*np.clip(distance/30,0,1)
        terms['stop_speed']=0. if result.source==Source.HOLD else -.2*np.clip(ego.speed/10,0,1)
    else:
        _,nearest,_=project(route.center,ego.position)
        terms['target_lane']=-e.settings['lateral_target_cost']*np.clip(np.linalg.norm(ego.position-nearest)/4,0,1)
        if e.completion_event and not (result.terminated or result.truncated):
            event+=e.settings['maneuver_completion_bonus']
    raw=float(sum(terms.values()));step=float(np.clip(raw,-5,2))
    return RewardResult(terms,raw,step,event,(step+event)/100,raw!=step,reward.flags,True)


def collect_decision(e,boundary,proposer,replay=None,command_supplier=None,tick_observer=None):
    """One real SAC action plus any forced HOLD ticks. Never manufacture HOLD actions.

    Supplier runs BEFORE finalizing next_observation, including command revisions;
    hence the Bellman next command matches the actual next policy invocation.
    """
    if not boundary.needs_sac_action or boundary.token!=e.token:
        raise ValueError('current SAC decision boundary required')
    proposal=proposer(e,boundary.token)
    if not np.isfinite(proposal.raw_u).all():
        raise ValueError('nonfinite policy action; collection stopped')
    pending=PendingTransition(boundary.sac_observation,proposal)
    final_transition=None
    first=True
    while not pending.closed:
        before=e.ego;previous=e.ego_at(e.frame-1);route=e.route
        progress=project(route.center,before.position)[0]
        result,next_boundary=(e.step_waypoints(proposal,boundary.token) if first else e.step_forced(e.token))
        reward=reward_for_tick(e,result,before,previous,route,progress)
        if tick_observer is not None:
            tick_observer(e,result,reward)
        if command_supplier and next_boundary.needs_ppo_action and not (result.terminated or result.truncated):
            next_boundary=command_supplier(e,next_boundary)
            result=replace(result,next_boundary=next_boundary)
        final_transition=pending.append(reward,result,next_boundary)
        first=False
    if final_transition is not None and replay is not None:
        replay.add(final_transition)
    return CollectedStep(result,next_boundary,reward,final_transition,None)


class BehaviorCollectionCounts:
    """A command supplier for later SAC collection, not a learned PPO policy.

    Chooses the least-collected currently unmasked mode. Counts real transitions
    only; if a mode has no eligible scene its count stays zero rather than inventing
    data. Persist counts alongside replay when connecting a training runner.
    """
    def __init__(self):
        self.transitions={m.value:0 for m in Maneuver}
        self.actual_ticks={m.value:0 for m in Maneuver}

    def record(self,transition):
        if transition is None or not transition.sample_valid:
            return
        mode=list(Maneuver)[int(np.argmax(transition.observation.features['command'][:5]))].value
        self.transitions[mode]+=1
        self.actual_ticks[mode]+=transition.delta_ticks

    def select(self,e,boundary):
        if not boundary.needs_ppo_action or boundary.ppo_observation is None:
            raise ValueError('behavior decision boundary required')
        enabled=np.flatnonzero(boundary.ppo_observation.action_mask)
        if not len(enabled):
            raise ValueError('no eligible behavior; do not fabricate collection')
        index=min(enabled,key=lambda i:(self.transitions[list(Maneuver)[i].value],int(i)))
        receipt,next_boundary=e.select(int(index),boundary.token)
        if not receipt.accepted:
            raise ValueError('masked command supplier selection was rejected: '+str(receipt.reason))
        return next_boundary


class BalancedBehaviorReplay(Replay):
    """Uniform mode allocation then uniform rows within each mode; no teacher data.

    Retains original observation arrays/discounts, versioned separately from uniform
    legacy replay. Missing modes are an error for five-mode learner updates.
    """
    def __init__(self,capacity=50000,seed=0,versions=None,ram_limit=4*1024**3):
        versions=dict(versions or {})
        old=versions.setdefault('observation_semantics',REPLAY_SEMANTICS)
        if old!=REPLAY_SEMANTICS:
            raise ValueError('incompatible five-behavior observation semantics')
        super().__init__(capacity,seed,versions,ram_limit)

    @classmethod
    def load(cls,path,versions=None):
        expected=dict(versions or {})
        expected.setdefault('observation_semantics',REPLAY_SEMANTICS)
        return super().load(path,expected)

    @property
    def mode_indices(self):
        offset=0
        for name,shape in CORE_SHAPES.items():
            if name=='command':
                break
            offset+=int(np.prod(shape))
        values=self.arrays['obs'][:self.size,offset:offset+5]
        return {mode:np.flatnonzero(values[:,i]>.5) for i,mode in enumerate(Maneuver)}

    def sample(self,batch_size=256,teacher_only=False):
        if teacher_only:
            raise ValueError('teacher replay not enabled')
        if batch_size<5:
            raise ValueError('five-mode batch needs at least five samples')
        groups=self.mode_indices
        missing=[m.value for m,ids in groups.items() if not len(ids)]
        if missing:
            raise ValueError('missing replay modes: '+','.join(missing))
        order=list(self.rng.permutation(5))
        counts=np.full(5,batch_size//5)
        counts[order[:batch_size%5]]+=1
        indices=np.concatenate([self.rng.choice(groups[m],counts[i],replace=True) for i,m in enumerate(Maneuver)])
        self.rng.shuffle(indices)
        result={k:v[indices] for k,v in self.arrays.items() if k not in ('episode_uid','scene_id')}
        result['observation']=unpack_observation(result.pop('obs'),result.pop('fields'),result.pop('items'))
        result['next_observation']=unpack_observation(result.pop('next_obs'),result.pop('next_fields'),result.pop('next_items'))
        return result

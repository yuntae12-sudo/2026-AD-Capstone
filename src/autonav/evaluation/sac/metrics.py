"""Episode metrics and decision logs shared by training and evaluation."""

from autonav.contracts.planning import Maneuver, Source, Stage, to_wire
from autonav.io import json_line
from autonav.scenarios.five_behavior_manifest import MODES
from collections import Counter
from dataclasses import asdict
import numpy as np


class EpisodeMetrics:
    def __init__(self, row, environment, tick_stream):
        self.row = row
        self.stream = tick_stream
        self.ticks = Counter()
        self.sources = Counter()
        self.flags = Counter()
        self.reward = Counter()
        self.completed = set()
        self.stop_resumed = set()
        self.stop_restarted = set()
        self.awaiting_restart = set()
        self.stop_waiting_at_end = False
        self.decisions = self.rejected = self.adapter_changes = self.all_failed = 0
        self.invalid_ticks = 0
        self.traffic_trace=[]
        if getattr(environment,'traffic_experiment',None):
            from autonav.environment.five_behavior.reactive_rear import snapshot
            self.traffic_trace.append(snapshot(environment))
        self.initial_route = dict(route_id=environment.route.route_id,
            start_s=float(environment.route.start_s), goal_s=float(environment.route.goal_s),
            start_frame=row['start_frame'])

    def observe(self, e, result, reward):
        if getattr(e,'traffic_experiment',None):
            from autonav.environment.five_behavior.reactive_rear import snapshot
            self.traffic_trace.append(snapshot(e))
        command = result.executed_command_snapshot
        mode = command.draft.maneuver.value
        self.ticks[mode] += 1
        self.sources[result.source.value] += 1
        self.flags.update(result.event_flags)
        self.reward[mode] += float(reward.training)
        self.invalid_ticks += int(not result.sample_valid)
        if result.raw_proposal is not None:
            self.rejected += int(not result.check_result.valid)
        live = not (result.terminated or result.truncated)
        resumed = (mode == 'STOP' and live and e.command.draft.maneuver != Maneuver.STOP)
        completed = ((mode in ('MERGE', 'AVOID') and e.completion_event)
                     or (mode == 'STOP' and (e.feedback.stage == Stage.HOLD or resumed)))
        if completed:
            self.completed.add((mode, command.command_id))
        if resumed:
            self.stop_resumed.add(command.command_id)
            self.awaiting_restart.add(command.command_id)
        if live and e.command.draft.maneuver != Maneuver.STOP and e.ego.speed > e.settings['stop_speed_tolerance_mps']:
            self.stop_restarted.update(self.awaiting_restart)
            self.awaiting_restart.clear()
        self.stop_waiting_at_end = (e.feedback.stage == Stage.HOLD or
            (result.source == Source.HOLD and result.truncated and result.terminal_reason is not None
             and result.terminal_reason.value in ('RECORD_END', 'TIME_LIMIT')))
        if self.stream:
            stop_goal = command.draft.target_pose_world if mode == 'STOP' else None
            json_line(self.stream, dict(scene_id=e.token.scene_id, episode_uid=e.token.episode_uid,
                initial_mode=self.row['mode'], start_frame=self.row['start_frame'], tick=result.pre_token.sim_tick,
                command=to_wire(command), source=result.source.value, accepted=result.check_result.valid,
                check_reason=result.check_result.reason, flags=list(result.event_flags),
                reward_training=float(reward.training), reward_terms={k: float(v) for k, v in reward.terms.items()},
                check_diagnostics=asdict(result.check_result),
                speed_mps=float(e.ego.speed), stage=e.feedback.stage.value,
                ego_after_world_xy_m=e.ego.position.tolist(), ego_after_yaw_rad=float(e.ego.yaw),
                ego_after_length_m=float(e.ego.length), ego_after_width_m=float(e.ego.width),
                stop_goal_distance_m=(float(np.linalg.norm(e.ego.position-stop_goal[:2]))
                                      if stop_goal is not None else None),
                collision_contacts=list(getattr(e, '_actual_collision_contacts', ())),
                maneuver_completed=bool(completed), stop_resumed=bool(resumed),
                terminal_reason=result.terminal_reason.value if result.terminal_reason else None,
                sample_valid=result.sample_valid))

    def decision(self, collected):
        self.decisions += 1
        self.adapter_changes += int(collected.selection['policy_action_changed'])
        self.all_failed += int(collected.selection['selected_offset_m'] is None)

    def finish(self, e):
        return dict(scene_id=self.row['scene_id'], raw_sha256=self.row['raw_sha256'],
            start_frame=self.row['start_frame'], initial_mode=self.row['mode'],
            stop_classification=self.row['candidates'].get('STOP', {}).get('evidence', {}).get('classification'),
            episode_uid=e.token.episode_uid, initial_route=self.initial_route,
            terminal_reason=e.terminal_reason.value if e.terminal_reason else None,
            terminated=e.terminated, truncated=e.truncated,
            policy_decisions=self.decisions, physical_ticks=sum(self.ticks.values()),
            ticks_by_mode=dict(self.ticks), sources=dict(self.sources), flags=dict(self.flags),
            reward_by_mode=dict(self.reward), undiscounted_training_reward=sum(self.reward.values()),
            rejected_proposals=self.rejected, adapter_changes=self.adapter_changes,
            all_fan_failed_decisions=self.all_failed, invalid_ticks=self.invalid_ticks,
            completed_commands=dict(Counter(mode for mode, _ in self.completed)),
            stop_resume_commands=len(self.stop_resumed), stop_restarted_commands=len(self.stop_restarted),
            stop_waiting_at_end=self.stop_waiting_at_end,
            traffic_experiment=getattr(e,'traffic_experiment',None),traffic_trace=self.traffic_trace,
            command_transitions=list(e.transition_events))


def summarize_evaluation(episodes, coverage):
    summary = {}
    for mode in MODES:
        rows = [r for r in episodes if r['initial_mode'] == mode]
        n = len(rows)
        valid = [r for r in rows if not r.get('invalid_ticks', 0)]
        denominator = len(valid)
        summary[mode] = dict(status='EVALUATED' if n else 'NOT_EVALUATED', episodes=n,
            unique_scenes=len({r['scene_id'] for r in rows}), available_unique_scenes=coverage['validation'][mode]['unique_scenes'],
            scorable_episodes=denominator, invalid_data_episodes=n-denominator,
            route_goal_rate=sum(r['terminal_reason'] == 'ROUTE_GOAL' for r in valid)/denominator if denominator else None,
            collision_rate=sum(r['terminal_reason'] == 'COLLISION' for r in valid)/denominator if denominator else None,
            task_completion_rate=(sum(r['completed_commands'].get(mode, 0) > 0 for r in valid)/denominator
                                  if denominator and mode in ('MERGE', 'AVOID', 'STOP') else None),
            stop_restart_episodes=sum(r['stop_restarted_commands'] > 0 for r in rows) if mode == 'STOP' else None,
            stop_waiting_episodes=sum(r['stop_waiting_at_end'] for r in rows) if mode == 'STOP' else None,
            physical_ticks=sum(r['physical_ticks'] for r in rows),
            policy_decisions=sum(r['policy_decisions'] for r in rows),
            rejected_proposals=sum(r.get('rejected_proposals', 0) for r in rows),
            all_fan_failed_decisions=sum(r.get('all_fan_failed_decisions', 0) for r in rows),
            adapter_changes=sum(r.get('adapter_changes', 0) for r in rows),
            stop_subtypes=dict(Counter(r.get('stop_classification') or 'UNCLASSIFIED' for r in rows)) if mode == 'STOP' else None,
            terminal_reasons=dict(Counter(r['terminal_reason'] for r in rows)))
        if n != denominator:
            summary[mode]['status'] = 'DATA_ERRORS'
    return summary


def log_decision(stream, collected, row, replay_index):
    t = collected.transition
    json_line(stream, dict(scene_id=row['scene_id'], start_frame=row['start_frame'], initial_mode=row['mode'],
        episode_uid=collected.policy_proposal.observation_token.episode_uid,
        tick=collected.policy_proposal.generated_tick,
        policy_raw_u=collected.policy_proposal.raw_u.tolist(),
        submitted_raw_u=collected.submitted_proposal.raw_u.tolist(),
        submitted_xy=collected.submitted_proposal.xy_world.tolist(), selection=collected.selection,
        transition_inserted=t is not None and replay_index is not None, replay_index=replay_index,
        delta_ticks=t.delta_ticks if t else None, reward=t.reward if t else None,
        discount=t.discount if t else None, bootstrap=t.bootstrap if t else None))

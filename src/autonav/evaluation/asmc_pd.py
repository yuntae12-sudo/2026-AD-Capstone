"""Native ASMC→common PD development runs with explicit qualification gaps."""
from collections import Counter
from dataclasses import asdict,replace
from datetime import datetime
import hashlib
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np

from autonav.io import read_json,write_json,json_line
from autonav.paths import repository_root

SCOPE='NATIVE_ASMC_PD_DEVELOPMENT_DIAGNOSTIC'


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(reference_report,output,workspace,*,limit=1,max_ticks=20,condition_indices=None):
    import jax
    import importlib.metadata
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.scenarios.road_geometry import project,box
    from autonav.integration.asmc.configuration import prepare_episode
    from autonav.integration.asmc.planning import NativePlanningRuntime
    from autonav.integration.asmc.scene_input import from_environment
    from autonav.integration.asmc.road_controls import RoadControlObserver
    from autonav.integration.asmc.traffic_input import NativeTrafficContext
    from autonav.integration.asmc.reference import ASMCReference,track_asmc_reference
    from autonav.control.pd import emergency
    from autonav.contracts.planning import TerminalReason

    root=repository_root();output=Path(output).resolve();workspace=Path(workspace).resolve()
    baseline=read_json(reference_report)
    if baseline.get('status')!='COMPLETE' or baseline.get('forced_actions'):
        raise ValueError('completed unforced PPO development report required')
    if condition_indices is not None:
        if (not condition_indices or len(set(condition_indices))!=len(condition_indices) or
                any(i<0 or i>=len(baseline['rows']) for i in condition_indices)):
            raise ValueError('distinct valid reference condition indices required')
        rows=[baseline['rows'][i] for i in condition_indices]
    else:rows=baseline['rows'][:limit or None]
    output.mkdir(parents=True,exist_ok=False)
    library=workspace/'full-native/libplanning_bridge.so'
    tracked=set((root/'src/autonav').rglob('*.py'))|set((root/'configs').rglob('*.json'))
    tracked.update((root/'src/autonav/integration/asmc/native').rglob('*'))
    tracked.update((workspace/'full-native').glob('*.so'))
    tracked.update((workspace/'womd-native').glob('*.so'))
    tracked.add(root/'scripts/evaluation/evaluate_asmc_pd.py')
    provenance={str(p.resolve()):digest(p) for p in sorted(tracked) if p.is_file()}
    write_json(output/'execution-inputs.json',dict(scope='PRESTART_SOURCE_CONFIGURATION_NATIVE_HASHES',files=provenance))
    started=time.monotonic()
    report=dict(scope=SCOPE,status='RUNNING',pid=os.getpid(),started_at=now(),updated_at=now(),
        baseline_variant='ASMC_WOMD_ADAPTED_PD',
        terminal_protocol='COMMON_PHYSICAL_FAILURE_AND_MAPPED_MISSION',
        packages={name:importlib.metadata.version(name) for name in
                  ('jax','jaxlib','flax','numpy','scipy','tensorflow','shapely')},
        reference_report=str(Path(reference_report).resolve()),reference_report_sha256=digest(reference_report),
        baseline_qualified=False,performance_qualified=False,independent_test=False,forced_actions=False,
        library_sha256=digest(library),seed=baseline['seed'],max_ticks_per_episode=max_ticks,
        reference_condition_indices=condition_indices,
        execution_inputs_sha256=digest(output/'execution-inputs.json'),
        denominator=dict(selected_conditions=len(rows),unique_scenes=len({r['scene_id'] for r in rows})),
        episodes=[],physical_ticks=0,current_episode=None,elapsed_s=0.,training_updates=0)
    report['process_start_ticks']=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(') ',1)[1].split()[19]
    def save():
        report.update(updated_at=now(),elapsed_s=round(time.monotonic()-started,3))
        write_json(output/'report.json',report)
    save()
    try:
        with jax.default_device(jax.devices('cpu')[0]),(output/'ticks.jsonl').open('x') as ticks:
            for index,row in enumerate(rows):
                episode=dict(scene_id=row['scene_id'],start_frame=row['start_frame'],raw_sha256=row['raw_sha256'],
                    status='RUNNING',ticks=0,episode_finished=False,outcome=None,actions={},events={})
                report['current_episode']=episode;save()
                try:
                    if digest(row['proto_path'])!=row['raw_sha256']:raise ValueError('scenario bytes changed')
                    scenario=parse_scenario(Path(row['proto_path']).read_bytes())
                    if scenario.scenario_id!=row['scene_id']:raise ValueError('scene identity changed')
                    e=FiveBehaviorEnvironment(root/baseline['configuration']['environment_configuration'])
                    e.reset(at_frame(scenario,row['start_frame']),seed=baseline['seed'])
                    runtime_config,adaptation=prepare_episode(e,output/f'condition-{index:03d}',workspace)
                    episode['adaptation']=adaptation
                    episode['input_sha256']={str(p):digest(p) for p in sorted((output/f'condition-{index:03d}').rglob('*')) if p.is_file()}
                    body=(e.ego.length,e.ego.width)
                    known_controls={s['controlled_lane_id']:s['stop_point'] for s in from_environment(e)['signals']}
                    actions=Counter();events=Counter();plan_failures=Counter();outcome=None
                    road_controls=RoadControlObserver()
                    traffic_context=NativeTrafficContext(e.route,str(e.route.lane_ids[0]),merge_zones=adaptation['merge_zones'])
                    previous_command_id=None
                    import yaml
                    stop_buffer=yaml.safe_load(Path(runtime_config['planner_configuration']).read_text())['planner']['stop']['stop_buffer']
                    with NativePlanningRuntime(library,runtime_config) as native:
                        while outcome is None:
                            if max_ticks and e.tick>=max_ticks:
                                outcome='TICK_BUDGET';break
                            observation=from_environment(e)
                            observation['road_controls']=road_controls.observe(e,planner_stop_buffer=stop_buffer)
                            if (e.ego.length,e.ego.width)!=body:
                                outcome='NATIVE_BODY_UPDATE_UNSUPPORTED';break
                            if any(s['controlled_lane_id'] not in known_controls or
                                   not np.array_equal(s['stop_point'],known_controls[s['controlled_lane_id']])
                                   for s in observation['signals']):
                                outcome='NEW_SIGNAL_GEOMETRY_UNSUPPORTED';break
                            stops=e._map_stops()
                            before=asdict(e.ego)
                            value=native.step(1.+e.tick*.1,observation=observation)
                            # Preserve native 20 Hz planning with the same latest
                            # observation; never advance the WOMD physics at .05.
                            actions[str(value.get('command',{}).get('maneuver','NONE'))]+=1
                            trajectory=value.get('trajectory');feedback=value.get('feedback',{})
                            command_id=value.get('command',{}).get('command_id')
                            if feedback.get('command_accepted') and command_id!=previous_command_id:
                                e.memory=replace(e.memory,errors_valid=False)
                                previous_command_id=command_id
                            if trajectory and trajectory.get('execution_policy',0)==2:
                                outcome='CONTACT_PROGRESS_POLICY_UNSUPPORTED';break
                            control_input_error=None
                            if (not trajectory or not trajectory['valid'] or trajectory['failure_reason'] or
                                    feedback.get('trajectory_source')==4):
                                control,memory=emergency(e.ego,e.memory,e.tick)
                                plan_failures[str((trajectory or {}).get('failure_reason','NO_TRAJECTORY'))]+=1
                            else:
                                try:
                                    reference=ASMCReference(trajectory['points'],trajectory['dt'],
                                        trajectory['stamp']-1.,'BOX_CENTER')
                                    control,memory=track_asmc_reference(reference,e.ego,e.memory,e.tick,
                                        longitudinal_kp=e.longitudinal_kp)
                                except ValueError as exc:
                                    # Match native controller invalid-reference braking;
                                    # preserve the rejected payload instead of clipping it.
                                    control_input_error=str(exc)
                                    plan_failures['INVALID_CONTROL_REFERENCE']+=1
                                    control,memory=emergency(e.ego,e.memory,e.tick)
                            # The common 10 Hz PD consumes the plan available at
                            # t, not the later t+.05 plan. That extra native cycle
                            # updates its own planning/feedback lifecycle only.
                            second=native.step(1.+e.tick*.1+.05)
                            traffic_context.update(e,value.get('command'),feedback)
                            applied=e._advance_physics(control,memory)
                            failure=SACPlanningEnvironment._actual_failure(e)
                            actual=list(e._actual_events)
                            # Use the common failure precedence, including mapped
                            # coverage and the accepted lane-change corridor.
                            if failure is not None:
                                outcome=failure.value
                            front=max(e.route.project_many(box(e.ego.position,e.ego.yaw,e.ego.length,e.ego.width))[0])
                            for _,point,reason in stops:
                                if front>project(e.route.center,point)[0]+1e-6:
                                    event='SIGNAL_VIOLATION' if reason.startswith('signal:') else 'STOP_SIGN_VIOLATION'
                                    actual.append(event);outcome=outcome or event
                            station=project(e.route.center,e.ego.position)[0]
                            if outcome is None and station>=e.route.goal_s and e.route.contains(
                                    e.ego.position,e.ego.yaw,e.ego.length,e.ego.width):outcome='ROUTE_GOAL'
                            if outcome is None and e.frame>=e.last_frame:outcome='RECORD_END'
                            if outcome is None and e.tick>=200:outcome='TIME_LIMIT'
                            events.update(actual)
                            def plain(value):
                                if isinstance(value,np.ndarray):return value.tolist()
                                if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
                                return value
                            from autonav.environment.five_behavior.reactive_rear import snapshot as traffic_snapshot
                            json_line(ticks,dict(condition=index,scene_id=row['scene_id'],start_frame=row['start_frame'],
                                tick=e.tick,command=value.get('command'),feedback=feedback,
                                observed_motion_counts=value.get('observed_motion_counts'),
                                road_controls=observation['road_controls'],
                                common_route_id=e.route.route_id,
                                intermediate_feedback=second.get('feedback'),
                                trajectory_valid=bool(trajectory and trajectory['valid']),
                                native_failure=(trajectory or {}).get('failure_reason'),source=applied.source.value,
                                control_input_error=control_input_error,
                                rejected_trajectory=trajectory if control_input_error else None,
                                acceleration_mps2=applied.acceleration_mps2,curvature_per_m=applied.curvature_per_m,
                                ego_before=plain(before),ego_after=plain(asdict(e.ego)),events=actual,
                                collision_contacts=getattr(e,'_actual_collision_contacts',[]),
                                traffic_experiment=getattr(e,'traffic_experiment',None),traffic_state=traffic_snapshot(e)))
                            episode.update(ticks=e.tick,actions=dict(actions),events=dict(events),plan_failures=dict(plan_failures))
                            report['physical_ticks']=sum(x['ticks'] for x in report['episodes'])+e.tick;save()
                    episode.update(status='COMPLETE',outcome=outcome,
                        episode_finished=outcome in ('ROUTE_GOAL','RECORD_END','TIME_LIMIT','COLLISION','OFFROAD',
                                                    'SIGNAL_VIOLATION','STOP_SIGN_VIOLATION','CORRIDOR_VIOLATION',
                                                    'MAP_COVERAGE_EXIT','DATA_CORRUPTION'),
                        traffic_experiment=getattr(e,'traffic_experiment',None))
                    episode['inputs_unchanged']=all(Path(p).is_file() and digest(p)==sha for p,sha in episode['input_sha256'].items())
                    if not episode['inputs_unchanged']:episode.update(status='ERROR',error='episode input artifacts changed')
                except Exception as exc:
                    episode.update(status='ERROR',outcome='ADAPTER_ERROR',error=repr(exc))
                report['episodes'].append(episode);report['current_episode']=None;save()
        changed=[p for p,sha in provenance.items() if not Path(p).is_file() or digest(p)!=sha]
        report.update(execution_inputs_unchanged=not changed,changed_execution_inputs=changed)
        report.update(status='COMPLETE_WITH_ERRORS' if changed or any(e['status']=='ERROR' for e in report['episodes']) else 'COMPLETE',
                      finished_at=now(),outcomes=dict(Counter(e['outcome'] for e in report['episodes'])))
        save();return report
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',error=repr(exc));save();raise

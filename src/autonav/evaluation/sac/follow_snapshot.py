"""Compare FOLLOW candidate generators at a saved state, without advancing it.

This deliberately supports only ordinary FOLLOW before any lateral command.
Reconstruct controller memory from recorded NEW/REUSED/EMERGENCY controls and
reject discrepancies. A snapshot comparison is not a new driving episode.
"""
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import json
import numpy as np

from autonav.contracts.control import Ego, PDMemory
from autonav.contracts.planning import BehaviorCommand, Maneuver, Source, WaypointProposal, from_wire, encode_waypoints
from autonav.control.pd import pd_control, emergency
from autonav.planning.trajectory import Trajectory


def actor(payload):
    return Ego(**{k: np.asarray(v, np.float64) if k in ('position', 'velocity', 'acceleration') else v
                  for k, v in payload.items()})


def candidate(tick, index):
    original = from_wire(WaypointProposal, tick['proposal'])
    xy = np.asarray(tick['selection']['proposal_candidates'][index]['xy_world'])
    return replace(original, xy_world=xy, raw_u=encode_waypoints(xy,
        original.anchor_world_xy, original.anchor_yaw, original.anchor_velocity_world,
        original.anchor_acceleration_world))


def controller_memory(ticks, gain, initial_memory=PDMemory()):
    memory, chosen, command_id = initial_memory, None, None
    for expected_tick, tick in enumerate(ticks, 1):
        if tick['tick'] != expected_tick:
            raise ValueError('controller history must start at tick1 and be contiguous')
        source = Source(tick['source'])
        if tick['command']['command_id'] != command_id:
            memory = replace(memory, errors_valid=False)
            command_id = tick['command']['command_id']
        if source == Source.NEW:
            checks = tick['selection']['checks']
            index = next(i for i, check in enumerate(checks) if check['valid'])
            chosen = Trajectory(candidate(tick, index), interpolation_method=tick['selection']['interpolation_method'])
        if source == Source.EMERGENCY:
            control, memory = emergency(actor(tick['ego_before']), memory, expected_tick-1)
        elif source in (Source.NEW, Source.REUSED) and chosen is not None:
            control, memory = pd_control(chosen, actor(tick['ego_before']), memory,
                                        expected_tick-1, source, longitudinal_kp=gain)
        else:
            raise ValueError('unsupported controller history source: ' + source.value)
        recorded = tick['actual_control']
        for key in ('acceleration_mps2', 'curvature_per_m'):
            if float(np.float32(getattr(control, key))) != recorded[key]:
                raise ValueError(f'recorded control cannot be reconstructed at {expected_tick}: {key} {getattr(control,key)} != {recorded[key]}')
        memory = replace(memory, last_a=recorded['acceleration_mps2'], last_kappa=recorded['curvature_per_m'])
    return memory


def compare(run, case_id, tick_number, environment_configuration, selector_configuration):
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.planning.fan.configuration import command_selector
    from autonav.evaluation.sac.keep_progress_trial import install_current_lane_bounds
    from autonav.evaluation.sac.drive_context import plain

    run = Path(run)
    report = json.loads((run / 'report.json').read_text())
    rows = [r for r in report['rows'] if r.get('case_id') == case_id]
    if len(rows) != 1:
        raise ValueError('case must identify one recorded condition')
    row = rows[0]
    ticks = [json.loads(line) for line in (run/'ticks.jsonl').open()]
    ticks = [t for t in ticks if t.get('case_id') == case_id and t['tick'] <= tick_number]
    if not ticks or ticks[-1]['tick'] != tick_number:
        raise ValueError('requested tick missing')
    if any(t['command']['draft']['maneuver'] not in ('KEEP', 'FOLLOW') for t in ticks):
        raise ValueError('lateral/STOP reference history is not supported by this audit')
    saved = ticks[-1]
    if saved['command']['draft']['maneuver'] != 'FOLLOW':
        raise ValueError('requested snapshot is not FOLLOW')
    raw = Path(row['proto_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['raw_sha256']:
        raise ValueError('raw scenario checksum mismatch')
    scenario = parse_scenario(raw)
    if scenario.scenario_id != row['scene_id']:
        raise ValueError('raw scenario identity mismatch')
    e = FiveBehaviorEnvironment(environment_configuration)
    e.reset(at_frame(scenario, row['start_frame']), seed=report['seed'])
    memory = controller_memory(ticks[:-1], e.longitudinal_kp, e.memory)
    if len(ticks)==1 or saved['command']['command_id']!=ticks[-2]['command']['command_id']:
        memory=replace(memory, errors_valid=False)
    proposal = from_wire(WaypointProposal, saved['proposal'])
    command = from_wire(BehaviorCommand, saved['command'])
    ego = actor(saved['ego_before'])
    objects = {int(k): actor(v) for k, v in saved['objects_before'].items()}
    forecasts = [actor(v) for v in saved['checker_objects_before']]
    if command.draft.route_id != e.route.route_id:
        raise ValueError('reset route differs from recorded command route')
    if command.draft.target_agent_id not in objects:
        raise ValueError('estimated targets require a different snapshot audit')
    # No environment step: these overrides expose only the saved current state.
    e.ego_at = lambda frame: ego
    e._objects = lambda: objects
    e._check_objects = lambda: forecasts
    e.tick = proposal.generated_tick
    e.revision = proposal.observation_token.revision
    e.episode_uid = proposal.observation_token.episode_uid
    e.command = command
    e.memory = memory
    e.target_estimated = False
    e.target_cache = objects[command.draft.target_agent_id]
    e.target_last_tick = e.tick
    config = json.loads(Path(selector_configuration).read_text())
    outcomes = {}
    for name in ('recorded_generator', 'current_lane_bounds_comparison'):
        selector = command_selector(config)
        reference = selector.restart
        while hasattr(reference, 'reference'):
            reference = reference.reference
        if name != 'recorded_generator':
            install_current_lane_bounds(reference)
        selected, detail = selector.select(e, e.token, proposal)
        if name == 'recorded_generator':
            errors = [float(np.max(np.abs(np.asarray(a['xy_world'])-np.asarray(b['xy_world']))))
                      for a,b in zip(detail['proposal_candidates'], saved['selection']['proposal_candidates'])]
            if len(errors) != 7 or max(errors) > 1e-8:
                raise ValueError('baseline generated paths differ from recording: ' + str(errors))
            if [c['reason'] for c in detail['checks']] != [c['reason'] for c in saved['selection']['checks']]:
                raise ValueError('baseline check results differ from recording')
        outcomes[name] = dict(selected_offset_m=detail['selected_offset_m'],
            checks=detail['checks'], center_reference=detail['center_reference'],
            bounds=getattr(reference, 'current_lane_bounds', None),
            proposal_xy=selected.xy_world, baseline_max_error_m=max(errors) if name == 'recorded_generator' else None)
    return plain(dict(scope='SAVED_FOLLOW_SNAPSHOT_COMPARISON_NOT_DRIVING',
        case_id=case_id, tick=tick_number, physical_ticks=0, training_updates=0,
        raw_sha256=row['raw_sha256'], controller_memory=asdict(memory),
        observations='recorded_current_objects_and_checker_forecasts',
        production_configuration_changed=False, outcomes=outcomes))

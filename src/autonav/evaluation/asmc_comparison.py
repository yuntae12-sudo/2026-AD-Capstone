"""Reference comparison with an explicit gate against unqualified baselines."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json

from autonav.io import read_json,write_json


def shared_world_audit(ppo,asmc,asmc_directory):
    """Verify common physics/geometry/configuration identities, not policy quality."""
    path=Path(asmc_directory)/'execution-inputs.json'
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=asmc.get('execution_inputs_sha256'):
        return dict(matched=False,reason='NATIVE_EXECUTION_PROVENANCE_UNVERIFIED')
    native=read_json(path)['files']
    prefixes=('src/autonav/control/','src/autonav/contracts/','src/autonav/environment/','src/autonav/scenarios/')
    shared={p:h for p,h in ppo.get('source_sha256',{}).items() if p.startswith(prefixes)}
    missing=[];changed=[]
    for relative,sha in shared.items():
        matches=[h for p,h in native.items() if p.endswith('/'+relative)]
        if len(matches)!=1:missing.append(relative)
        elif matches[0]!=sha:changed.append(relative)
    config=ppo.get('configuration',{}).get('environment_configuration','')
    configs={p:h for p,h in ppo.get('input_sha256',{}).items() if config and (p==config or p.endswith('/'+config))}
    config_match=len(configs)==1 and all(native.get(p)==h for p,h in configs.items())
    packages=('jax','jaxlib','numpy','scipy','tensorflow','shapely')
    package_match=all(ppo.get('packages',{}).get(k) is not None and
                      ppo['packages'][k]==asmc.get('packages',{}).get(k) for k in packages)
    integrity=bool(ppo.get('inputs_unchanged') and ppo.get('sources_unchanged') and asmc.get('execution_inputs_unchanged'))
    return dict(matched=bool(shared) and not missing and not changed and config_match and package_match and integrity,
        shared_source_files=len(shared),missing=missing,changed=changed,environment_configuration_match=config_match,
        package_versions_match=package_match,execution_inputs_unchanged=integrity)


def native_execution_coverage(report,directory):
    """Separate accepted mapped inputs from successful native maneuvers."""
    path=Path(directory)/'ticks.jsonl'
    if not path.is_file():return dict(available=False)
    counts=Counter();merge_ticks=rear_ticks=active_ticks=0;bad_merge=bad_rear=0
    preparation_ticks=completed_ticks=0
    for line in path.open():
        row=json.loads(line);command=row.get('command') or {};mode=command.get('maneuver')
        if mode is not None:counts[str(mode)]+=1
        if mode!=2 or not row.get('feedback',{}).get('command_accepted'):continue
        merge_ticks+=1
        state=row['feedback'].get('execution_state')
        preparation_ticks+=int(state in (1,2,3))
        completed_ticks+=int(state==6)
        # Acceptance during PREPARE/WAITING is syntax validation. It neither
        # requires the target corridor nor proves a moving merge execution.
        if state not in (4,5):continue
        active_ticks+=1
        episode=report['episodes'][row['condition']]
        zones=[z for z in episode.get('adaptation',{}).get('merge_zones',[])
               if str(z['source_link'])==str(command.get('source_link'))]
        target=zones[0]['target_lanes'][0].removeprefix('lane:') if len(zones)==1 else None
        bad_merge+=int(target is None or not row.get('common_route_id','').endswith(':to:'+str(target)))
        rear=row.get('traffic_experiment') or {}
        if rear.get('selected_actor_id') is not None and rear.get('selection_command')=='MERGE':
            rear_ticks+=1
            lanes=rear.get('target_lane_ids',[])
            bad_rear+=int(target is None or not lanes or str(lanes[0])!=str(target))
    return dict(available=True,native_maneuver_ticks=dict(counts),accepted_merge_ticks=merge_ticks,
        preparing_merge_ticks=preparation_ticks,active_merge_ticks=active_ticks,
        completed_merge_feedback_ticks=completed_ticks,
        mapped_merge_inputs=active_ticks>0 and bad_merge==0,merge_mapping_mismatches=bad_merge,
        reactive_merge_rear_ticks=rear_ticks,mapped_reactive_merge_rear=rear_ticks>0 and bad_rear==0,
        rear_mapping_mismatches=bad_rear,
        interpretation='Accepted inputs and rear-lane mapping do not establish successful merge or all-behavior coverage.')


def compare(ppo_report,asmc_report,output):
    ppo_report,asmc_report,output=map(Path,[ppo_report,asmc_report,output])
    ppo,asmc=read_json(ppo_report),read_json(asmc_report)
    if ppo.get('status')!='COMPLETE' or asmc.get('status') not in ('COMPLETE','COMPLETE_WITH_ERRORS'):
        raise ValueError('both runs must have stopped before saved comparison')
    if asmc.get('scope')!='NATIVE_ASMC_PD_DEVELOPMENT_DIAGNOSTIC':
        raise ValueError('native ASMC diagnostic report required')
    key=lambda row:(row['scene_id'],int(row['start_frame']),row['raw_sha256'])
    sides=[]
    for report in (ppo,asmc):
        rows={key(row):row for row in report['episodes']}
        if len(rows)!=len(report['episodes']):raise ValueError('duplicate scene/start/raw condition')
        sides.append(rows)
    reasons=[]
    shared_world=shared_world_audit(ppo,asmc,asmc_report.parent)
    if not shared_world['matched']:reasons.append('COMMON_WORLD_INPUTS_NOT_VERIFIED')
    if not asmc.get('baseline_qualified',False):reasons.append('ASMC_BASELINE_NOT_QUALIFIED')
    if ppo.get('seed')!=asmc.get('seed'):reasons.append('SEED_MISMATCH')
    if ppo.get('forced_actions') or asmc.get('forced_actions'):reasons.append('FORCED_ACTIONS')
    if sides[0].keys()!=sides[1].keys():reasons.append('CONDITION_SET_MISMATCH')
    coverage=native_execution_coverage(asmc,asmc_report.parent)
    resolved=[]
    if shared_world['matched'] and coverage.get('mapped_merge_inputs'):
        resolved.append('NATIVE_WOMD_MERGE_EXECUTION_UNVERIFIED')
    if shared_world['matched'] and coverage.get('mapped_reactive_merge_rear'):
        resolved.append('REACTIVE_REAR_TARGET_LANE_ADAPTATION_UNVERIFIED')
    for episode in asmc['episodes']:
        reasons.extend(x for x in episode.get('adaptation',{}).get('blockers',[]) if x not in resolved)
        if episode.get('status')=='ERROR':reasons.append('ASMC_EXECUTION_ERRORS')
        if not episode.get('episode_finished'):reasons.append('UNFINISHED_ASMC_EPISODES')
    if any(not row.get('episode_finished') for row in ppo['episodes']):reasons.append('UNFINISHED_PPO_EPISODES')
    common_terminal=asmc.get('terminal_protocol')=='COMMON_PHYSICAL_FAILURE_AND_MAPPED_MISSION'
    if not common_terminal:reasons.append('POLICY_SPECIFIC_CORRIDOR_AND_TERMINATION_NOT_HARMONIZED')
    flags=defaultdict(Counter)
    ticks=ppo_report.parent/'ticks.jsonl'
    if ticks.is_file():
        for line in ticks.open():
            row=json.loads(line);flags[(row['scene_id'],int(row['start_frame']))].update(row.get('flags',[]))
    else:reasons.append('PPO_PHYSICAL_EVENT_TRACE_UNAVAILABLE')
    pairs=[]
    for condition in sorted(sides[0].keys()&sides[1].keys()):
        p,a=sides[0][condition],sides[1][condition]
        pflags=flags[condition[:2]]
        def metrics(row,events,tick_count):
            return dict(outcome=row['outcome'],episode_finished=bool(row.get('episode_finished')),
                ticks=tick_count,goal=row['outcome']=='ROUTE_GOAL',
                collision=bool(events.get('COLLISION',0)),offroad=bool(events.get('OFFROAD',0)),
                signal_violation=bool(events.get('SIGNAL_VIOLATION',0)),
                stop_sign_violation=bool(events.get('STOP_SIGN_VIOLATION',0)),
                corridor_violation=bool(events.get('CORRIDOR_VIOLATION',0)),
                map_coverage_exit=bool(events.get('MAP_COVERAGE_EXIT',0)),
                task_lost=row['outcome']=='TASK_LOST',record_end=row['outcome']=='RECORD_END')
        pairs.append(dict(scene_id=condition[0],start_frame=condition[1],raw_sha256=condition[2],
            ppo=metrics(p,pflags,p['counts']['ticks']),asmc=metrics(a,a.get('events',{}),a['ticks'])))
    summary={}
    for side in ['ppo','asmc']:
        summary[side]=dict(conditions=len(sides[0 if side=='ppo' else 1]),
            paired_outcomes=dict(Counter(p[side]['outcome'] for p in pairs)),
            **{field:sum(p[side][field] for p in pairs) for field in
               ['goal','collision','offroad','signal_violation','stop_sign_violation','corridor_violation',
                'map_coverage_exit','task_lost','record_end','ticks']})
    result=dict(scope='ASMC_PPO_DIAGNOSTIC_COMPARISON',status='DESCRIPTIVE_ONLY',comparable=False,
        performance_qualified=False,independent_test=False,paired_conditions=len(pairs),
        unique_scenes=len({p['scene_id'] for p in pairs}),reasons=sorted(set(reasons)),
        summary=summary,pairs=pairs,shared_world=shared_world,common_physical_terminal_protocol=common_terminal,
        native_execution_coverage=coverage,resolved_initial_adapter_checks=resolved,
        source_reports={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ppo_report,asmc_report]},
        interpretation='Observed development outcomes only; baseline behavior coverage and independent-test superiority remain unqualified. Policy task failures and record ends are not mission success.')
    output.mkdir(parents=True,exist_ok=False);write_json(output/'report.json',result)
    return result

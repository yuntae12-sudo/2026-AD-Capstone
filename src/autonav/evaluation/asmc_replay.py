"""Recover contact evidence by verifying a saved native run's physical replay."""
from dataclasses import asdict
from pathlib import Path
import numpy as np

from autonav.io import read_json, write_json
from autonav.paths import repository_root
from autonav.evaluation.asmc_pd import digest


def collision_audit(report_path, output):
    import json
    import jax
    from autonav.contracts.planning import ControlCommand, Source
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.environment.five_behavior.reactive_rear import maybe_attach
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario

    report_path=Path(report_path); report=read_json(report_path)
    reference=Path(report['reference_report'])
    if digest(reference)!=report['reference_report_sha256']:
        raise ValueError('reference report changed')
    baseline=read_json(reference)
    rows={(r['scene_id'],r['start_frame'],r['raw_sha256']):r for r in baseline['rows']}
    tick_path=report_path.parent/'ticks.jsonl'
    ticks=[json.loads(line) for line in tick_path.read_text().splitlines()]
    result=dict(scope='ASMC_SAVED_CONTROL_COLLISION_REPLAY',
        report_sha256=digest(report_path),ticks_sha256=digest(tick_path),
        native_planning_rerun=False,independent_test=False,episodes=[])
    with jax.default_device(jax.devices('cpu')[0]):
        for index,episode in enumerate(report['episodes']):
            if episode['outcome']!='COLLISION':continue
            row=rows[(episode['scene_id'],episode['start_frame'],episode['raw_sha256'])]
            if digest(row['proto_path'])!=row['raw_sha256']:
                raise ValueError('raw scenario changed')
            scene=parse_scenario(Path(row['proto_path']).read_bytes())
            e=FiveBehaviorEnvironment(repository_root()/baseline['configuration']['environment_configuration'])
            e.reset(at_frame(scene,row['start_frame']),seed=report['seed'])
            selected=[t for t in ticks if t['condition']==index]
            if len(selected)!=episode['ticks']:raise ValueError('incomplete saved controls')
            maximum=0.
            for t in selected:
                if t['tick']!=e.tick+1:raise ValueError('noncontiguous ticks')
                control=ControlCommand(e.tick,t['acceleration_mps2'],t['curvature_per_m'],
                    Source(t['source']),False)
                if e.settings.get('experimental_traffic'):maybe_attach(e)
                # PD error history cannot influence replay: applied controls are
                # recorded. Physics restores last_a/last_kappa identically.
                e._advance_physics(control,e.memory)
                for key,value in asdict(e.ego).items():
                    error=float(np.max(np.abs(np.asarray(value,dtype=float)-
                                              np.asarray(t['ego_after'][key],dtype=float))))
                    maximum=max(maximum,error)
                if maximum>1e-7:raise ValueError(f'physical replay diverged at condition {index}, tick {e.tick}')
                SACPlanningEnvironment._actual_failure(e)
                if set(e._actual_events)!=set(t['events']):
                    raise ValueError(f'physical events diverged at condition {index}, tick {e.tick}')
            result['episodes'].append(dict(condition=index,scene_id=episode['scene_id'],
                ticks=e.tick,maximum_ego_error=maximum,ego_speed_mps=e.ego.speed,
                contacts=e._actual_collision_contacts,traffic_experiment=e.traffic_experiment))
            write_json(output,result)
    result['status']='VERIFIED_SAVED_PHYSICS_REPLAY'
    write_json(output,result)
    return result

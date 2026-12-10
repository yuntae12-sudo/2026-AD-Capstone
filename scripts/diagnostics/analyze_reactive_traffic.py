"""Audit completed reactive traffic diagnostics without advancing simulation."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def audit_run(directory, *, completed_only=False):
    directory=Path(directory);report=read(directory/'report.json')
    completed_cases=None
    if report['status'] not in ('COMPLETE','COLLECTION_BUDGET_COMPLETE','TRAINING_BUDGET_COMPLETE'):
        if not completed_only or not report.get('episodes'):
            raise ValueError(f'incomplete run: {directory}')
        proc=Path(f"/proc/{report.get('pid')}/stat")
        if proc.exists() and proc.read_text().rsplit(') ',1)[1].split()[19]==str(report.get('process_start_ticks')):
            raise ValueError('cannot finalize a live partial run')
        root=Path(__file__).resolve().parents[2]
        files={**report['input_sha256'],**{str(root/p):h for p,h in report['source_sha256'].items()}}
        if any(not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in files.items()):
            raise ValueError('partial execution input/source verification failed')
        completed_cases={r['case_id'] for r in report['episodes'] if r['episode_finished']}
    elif not report.get('inputs_unchanged',report.get('execution_inputs_unchanged',False)):
        raise ValueError(f'changed inputs: {directory}')
    if report.get('sources_unchanged') is False:
        raise ValueError(f'changed sources: {directory}')
    source=directory/('details.jsonl' if (directory/'details.jsonl').exists() else 'ticks.jsonl')
    records=defaultdict(list);metadata={}
    for row in lines(source):
        if completed_cases is not None and row.get('case_id') not in completed_cases:continue
        traffic=row.get('traffic') or row.get('traffic_experiment') or {};state=row.get('traffic_state') or {}
        case=row.get('case_id') or (f"{row['scene_id']}:{row['start_frame']}" if 'scene_id' in row else f"episode-{report.get('episode_index','unknown')}")
        for actor in traffic.get('actors',[traffic]):
            if actor.get('selected_actor_id') is not None:
                metadata[(case,actor['selected_actor_id'])]=actor
        for actor in state.get('actors',[state]):
            if actor.get('selected_actor_id') is not None:
                records[(case,actor['selected_actor_id'])].append(actor)
    actors=[]
    for key,rows in records.items():
        valid=[r for r in rows if r.get('valid')];meta=metadata[key]
        def violations(field,lo,hi):
            return [r['tick'] for r in valid if not lo-1e-3<=r[field]<=hi+1e-3]
        acceleration=violations('acceleration_mps2',-6.,2.)
        jerk=violations('jerk_mps3',-20.,20.)
        invalid=[r['tick'] for r in rows if not r.get('valid')]
        actors.append(dict(case_id=key[0],actor_id=key[1],activation_tick=meta.get('activation_tick'),
            state=meta['state'],target_lane_ids=meta.get('target_lane_ids'),samples=len(rows),
            first_tick=rows[0]['tick'],last_tick=rows[-1]['tick'],invalid_ticks=invalid,
            valid_after_invalidation=[r['tick'] for r in valid if invalid and r['tick']>invalid[0]],
            acceleration_violation_ticks=acceleration,jerk_violation_ticks=jerk,
            offroad_ticks=[r['tick'] for r in valid if r['waymax_offroad']],
            collision_ticks=[dict(tick=r['tick'],partners=r['collision_partner_ids']) for r in valid if r['collision_partner_ids']],
            max_other_position_error_m=max((r['unchanged_log_actor_max_position_error_m'] for r in valid),default=None),
            max_deviation_from_log_m=max((r['deviation_from_log_m'] for r in valid),default=None),
            max_displacement_speed_error_mps=max((abs(r['displacement_speed_mps']-(r['speed_mps']-.05*r['acceleration_mps2'])) for r in valid),default=None),
            acceleration_range_mps2=[min((r['acceleration_mps2'] for r in valid),default=None),max((r['acceleration_mps2'] for r in valid),default=None)],
            jerk_abs_max_mps3=max((abs(r['jerk_mps3']) for r in valid),default=None),
            mapped_geometry=meta.get('mapped_geometry')))
    return dict(directory=str(directory),status=report['status'],completed_cases=sorted(completed_cases) if completed_cases is not None else None,
        physical_ticks=sum(r['counts']['ticks'] for r in report['episodes'] if r['case_id'] in completed_cases) if completed_cases is not None else report['physical_ticks'],
        episode_index=report.get('episode_index'),scene_id=report.get('scene_id'),seed=report.get('seed'),
        outcome=report.get('outcome'),outcomes=report.get('outcomes'),
        exact_recorded_trace=report.get('exact_recorded_trace'),actors=actors,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,directory/'report.json']},
        audit_limitations=['Other-actor numeric audit covers position; full unselected fields and route-end invalidation additionally have synthetic runtime tests.',
                          'Collection/training budget completion may include a partial current episode; actor samples are not completed-episode counts.',
                          'Observed traffic interventions can change observations, decision times, and later actions; forced-prefix replay is not an unforced policy success test.',
                          'Signal audit in raw snapshots is limited to original selected lane IDs.'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--completed-only',action='store_true',help='Verify stopped partial runs and include only finished episodes')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('use a new audit output')
    result=dict(scope='REACTIVE_TRAFFIC_EXECUTION_AUDIT',independent_test=False,performance_qualified=False,
                runs=[audit_run(p,completed_only=args.completed_only) for p in args.runs])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(args.output)


if __name__=='__main__':main()

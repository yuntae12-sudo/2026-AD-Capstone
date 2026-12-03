#!/usr/bin/env python3
"""Analyze saved Rule/SAC restart traces. Never executes a policy or simulator."""
from autonav.paths import repository_root
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=repository_root()

import numpy as np
from autonav.visualization.sac_evidence import require_paired
from autonav.environment.womd_control.control import Trajectory
from autonav.environment.womd_control.geometry import box, overlaps


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def event(frame):
    if frame is None:return None
    return dict(tick=frame['tick'],observed_time_s=round(frame['time_s'],3),
        proposal_tick=frame.get('proposal_tick'),decision_time_s=round(frame['proposal_tick']*.1,3) if frame.get('proposal_tick') is not None else None,
        speed_mps=frame['ego']['speed'],source=frame['source'],reason=frame['reason'],
        violations=frame.get('violations',[]),colliding_ids=frame.get('colliding_ids',[]))


def first(frames,predicate):return next((f for f in frames if predicate(f)),None)


def rear(frame,actor):
    other=next((o for o in frame['objects'] if o['id']==actor),None)
    if other is None:return {}
    e=frame['ego'];u=np.array([np.cos(e['yaw']),np.sin(e['yaw'])]);n=np.array([-u[1],u[0]])
    delta=np.array(other['xy'])-e['xy'];angle=other['yaw']-e['yaw']
    extent=(other['length']*abs(np.cos(angle))+other['width']*abs(np.sin(angle)))/2
    return dict(actor_id=actor,longitudinal_center_m=float(delta@u),lateral_center_m=float(delta@n),
        rear_projected_clearance_m=float(-delta@u-e['length']/2-extent),
        relative_closing_mps=float((np.array(other['velocity'])-e['velocity'])@u))


def cv_probe(check,frame):
    """Post-hoc sampled diagnostic, not the adaptive production checker/PD."""
    xy=check['proposal_candidates'][0]['xy_world']
    p=SimpleNamespace(generated_tick=check['tick'],xy_world=np.array(xy),
        anchor_world_xy=np.array(check['anchor_world_xy']),anchor_yaw=check['anchor_yaw'],
        anchor_velocity_world=np.array(check['anchor_velocity_world']),
        anchor_acceleration_world=np.array(check['anchor_acceleration_world']))
    trajectory=Trajectory(p);times=np.arange(0.,3.00001,.02)
    positions=trajectory.evaluate(trajectory.start+times);yaws=trajectory.yaws(trajectory.start+times)
    result=[];e=frame['ego']
    for o in frame['objects']:
        for margin in (0.,.3):
            contact=None
            for i,t in enumerate(times):
                other=np.array(o['xy'])+t*np.array(o['velocity'])
                if overlaps(box(positions[i],yaws[i],e['length'],e['width'],margin),box(other,o['yaw'],o['length'],o['width'])):
                    contact=float(t);break
            if contact is not None:
                delta=np.array(o['xy'])-e['xy'];u=np.array([np.cos(e['yaw']),np.sin(e['yaw'])])
                result.append(dict(actor_id=o['id'],ego_margin_m=margin,first_sampled_contact_s=round(contact,3),
                    current_longitudinal_m=float(delta@u),current_lateral_m=float(delta@np.array([-u[1],u[0]]))))
    return dict(step_s=.02,horizon_s=3.,contacts=result,
        limitation='Constant-velocity actors and sampled C2 proposal only; no production road/order/PD re-evaluation or causal counterfactual.')


def summarize(ep,checks=None):
    frames=ep['frames'];active=frames[1:]
    moved=first(frames,lambda f:f['ego']['speed']>=.1)
    rejected=first(active,lambda f:not f['accepted'])
    braking=first(active,lambda f:f['source'] in ('BRAKE','EMERGENCY'))
    stopped=first(frames,lambda f:moved is not None and f['tick']>moved['tick'] and f['ego']['speed']<.1)
    result=dict(scene_id=ep['scene_id'],provider=ep['provider'],outcome=ep['outcome'],
        summary=ep['summary'],first_motion=event(moved),first_rejection=event(rejected),
        first_braking=event(braking),first_stop_after_motion=event(stopped),final=event(frames[-1]),
        maximum_speed_mps=max(f['ego']['speed'] for f in frames),
        measured_displacement_m=float(np.linalg.norm(np.array(frames[-1]['ego']['xy'])-frames[0]['ego']['xy'])))
    actors=frames[-1].get('colliding_ids',[])
    result['collision_geometry']=[rear(frames[-1],actor) for actor in actors]
    if checks is not None and rejected:
        check=next(c for c in checks if c['tick']==rejected['proposal_tick'])
        result['first_rejected_candidates']=[{k:c.get(k) for k in ('offset_m','valid','reason','violations')} for c in check['checks']]
        result['center_reference_at_first_rejection']=check['center_reference']
        result['cv_collision_probe']=cv_probe(check,frames[check['tick']])
        result['post_brake_kinematic_violations']=dict(Counter(v for f in frames if f['tick']>braking['tick'] for v in f.get('violations',[])))
    return result


def analyze(run,rule,output):
    run,rule,output=Path(run).resolve(),Path(rule).resolve(),Path(output).resolve()
    if not output.is_relative_to(ROOT/'outputs'):raise ValueError('output must be under outputs')
    output.mkdir(parents=True,exist_ok=False)
    report=read(run/'report.json');media=read(run/'visualization/media.json')
    if report['status']!='COMPLETE' or sha(run/'online-learner.msgpack')!=media['after_learner_sha256']:
        raise ValueError('completed model checksum mismatch')
    results=[];inputs={};episodes=[]
    for provider in ('fixed_keep','fixed_follow'):
        scene='8dd5939855c15b3f'
        paths=[rule/'captures'/f'{scene}-{provider}.json',run/f'after-hybrid-{scene}-{provider}'/'episode.json']
        paired=[read(p) for p in paths];require_paired(paired)
        for variant,p,ep in zip(('rule','sac'),paths,paired):
            inputs[str(p)]=sha(p);checks=None
            if variant=='sac':
                cp=p.parent/'candidate-checks.json';checks=read(cp);inputs[str(cp)]=sha(cp)
            result=summarize(ep,checks);result['variant']=variant;results.append(result);episodes.append((variant,ep))
    with (output/'timeline.csv').open('w') as stream:
        columns=['variant','provider','tick','time_s','proposal_tick','source','accepted','reason','violations','speed_mps','acceleration_mps2','rear_actor','rear_projected_clearance_m','relative_closing_mps']
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for variant,ep in episodes:
            actor=ep['frames'][-1]['colliding_ids'][0]
            for f in ep['frames']:
                distance=rear(f,actor)
                writer.writerow(dict(variant=variant,provider=ep['provider'],tick=f['tick'],time_s=f['time_s'],
                    proposal_tick=f.get('proposal_tick'),source=f['source'],accepted=f.get('accepted'),reason=f['reason'],
                    violations='|'.join(f.get('violations',[])),speed_mps=f['ego']['speed'],acceleration_mps2=f.get('acceleration'),
                    rear_actor=actor,rear_projected_clearance_m=distance.get('rear_projected_clearance_m'),relative_closing_mps=distance.get('relative_closing_mps')))
    value=dict(scope='SAVED_RESTART_FAILURE_ANALYSIS',policy_rollouts=0,learning_updates=0,
        seed=report['seed'],unique_scenes=1,episodes=4,model_sha256=media['after_learner_sha256'],
        recorded_runtime=report['versions'],source_sha256=inputs,results=results,
        limitation='All traces are existing development validation. Recorded decisions are authoritative; the CV probe is a separate sampled diagnostic.')
    (output/'analysis.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,9),sharex='col')
    for column,provider in enumerate(('fixed_keep','fixed_follow')):
        for variant,ep in episodes:
            if ep['provider']!=provider:continue
            f=ep['frames'];time=[r['time_s'] for r in f];label='Rule-Based' if variant=='rule' else 'Trained SAC fan7'
            axes[0,column].plot(time,[r['ego']['speed'] for r in f],label=label)
            axes[1,column].plot(time,[r.get('acceleration') or 0 for r in f],label=label)
            actor=f[-1]['colliding_ids'][0]
            axes[2,column].plot(time,[rear(r,actor).get('rear_projected_clearance_m',np.nan) for r in f],label=label)
        axes[0,column].set_title(provider.replace('fixed_','').upper());axes[2,column].axhline(0,color='red',ls=':')
        axes[2,column].set_xlabel('Recorded simulation time [s]')
        for row,title in enumerate(('Ego speed [m/s]','Applied acceleration [m/s2]','Rear 619 projected clearance [m]')):
            axes[row,column].set_ylabel(title);axes[row,column].grid(alpha=.2);axes[row,column].legend()
    fig.suptitle('Saved stop-start failure: Rule-Based versus trained SAC fan7 (one scene)')
    fig.tight_layout();fig.savefig(output/'restart-timeline.png',dpi=150);plt.close(fig)
    print(json.dumps({r['variant']+'/'+r['provider']:{k:r[k] for k in ('first_motion','first_rejection','first_stop_after_motion','final')} for r in results},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'outputs/sac_hybrid_pilot1000_20261122')
    p.add_argument('--rule',type=Path,default=ROOT/'outputs/sac_rule_baseline_current_20261120')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();analyze(args.run,args.rule,args.output)

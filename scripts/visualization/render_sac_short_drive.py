#!/usr/bin/env python3
"""Render two recorded short drives, with the same clock and viewport. No rollout."""
from autonav.paths import repository_root
import argparse
import json
from pathlib import Path
import sys
ROOT=repository_root()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--after-label',default='rule-assisted trial + map fix')
    p.add_argument('--before-label',default='frozen Actor 10000')
    p.add_argument('--allow-rebound-manifest',action='store_true',help='Require exact selected raw scene/start/command matches across separately rebound manifests.')
    p.add_argument('--conditions',nargs='+',help='Render exact scene_id:start_frame:MODE pairs.')
    p.add_argument('--modes',nargs='+',choices=['KEEP','FOLLOW','MERGE','AVOID','STOP']);a=p.parse_args()
    from autonav.visualization.five_behavior_trace import build
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from autonav.environment.womd_control.geometry import box
    first=json.loads((a.before/'report.json').read_text());second=json.loads((a.after/'report.json').read_text())
    if any(r.get('scope')!='SHORT_DRIVE_DIAGNOSTIC' or r['status']!='COMPLETE' for r in (first,second)):
        raise ValueError('requires completed short-drive reports')
    if first['initialization']['learner_sha256']!=second['initialization']['learner_sha256']:
        raise ValueError('different source actor')
    def model_identity(report):
        checkpoint=report.get('inference_checkpoint')
        return checkpoint['learner_sha256'] if checkpoint else report['initialization']['learner_sha256']
    if model_identity(first)!=model_identity(second):raise ValueError('different evaluated fixed model')
    if first['seed']!=second['seed'] or first['deterministic']!=second['deterministic']:
        raise ValueError('different seed or sampling mode')
    if first.get('command_supplier')!=second.get('command_supplier'):
        raise ValueError('different command suppliers; this is not a matched-command comparison')
    policy_comparison=first.get('policy_kind','sac')!=second.get('policy_kind','sac')
    traffic_comparison=first.get('traffic_semantics',{'model':'log_replay'})!=second.get('traffic_semantics',{'model':'log_replay'})
    if policy_comparison:
        for key in ('environment_sha256','selector_sha256','source_sha256'):
            if first['versions'][key]!=second['versions'][key]:
                raise ValueError('Rule/SAC comparison requires identical runtime: '+key)
        if first.get('task_semantics')!=second.get('task_semantics'):
            raise ValueError('Rule/SAC comparison requires identical completion semantics')
    if first['versions']['manifest_sha256']!=second['versions']['manifest_sha256'] and not a.allow_rebound_manifest:
        raise ValueError('different bound manifests; not a matched-condition comparison')
    selected=[ep for ep in first['episodes'] if (a.modes is None or ep['initial_mode'] in a.modes)
              and (not a.conditions or f"{ep['scene_id']}:{ep['start_frame']}:{ep['initial_mode']}" in a.conditions)]
    if not selected:raise ValueError('no matching conditions')
    if a.allow_rebound_manifest:
        import hashlib
        bound=[]
        for root,report in ((a.before,first),(a.after,second)):
            plan=json.loads((root/'plan.json').read_text());path=Path(plan['manifest'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=report['versions']['manifest_sha256']:
                raise ValueError('manifest content changed')
            bound.append(json.loads(path.read_text())['rows'])
        for ep in selected:
            matches=[next(r for r in rows if (r['scene_id'],r['start_frame'],r['mode'])==
                      (ep['scene_id'],ep['start_frame'],ep['initial_mode'])) for rows in bound]
            for key in ('raw_sha256','split','group_id','remaining_ticks'):
                if matches[0][key]!=matches[1][key]:raise ValueError('different selected scene: '+key)
            if matches[0]['candidates'][ep['initial_mode']]['command']!=matches[1]['candidates'][ep['initial_mode']]['command']:
                raise ValueError('different selected command')
    if len({e['initial_mode'] for e in selected})!=len(selected):
        raise ValueError('multiple cases of the same mode: select one with --conditions to prevent GIF overwrite')
    a.output.mkdir(parents=True,exist_ok=False)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    paths=[]
    for ep in selected:
        other=next(e for e in second['episodes'] if (e['scene_id'],e['start_frame'],e['initial_mode'])==(ep['scene_id'],ep['start_frame'],ep['initial_mode']))
        traces=[build(a.before,ep['episode_uid']),build(a.after,other['episode_uid'])]
        (a.output/(ep['initial_mode']+'-traces.json')).write_text(json.dumps(traces,separators=(',',':')))
        anchors=[f['ego']['xy'] for t in traces for f in t['frames'] if f.get('ego')]
        xy=np.array(anchors);low=xy.min(axis=0)-20;high=xy.max(axis=0)+20
        scale=min(470/(high[0]-low[0]),340/(high[1]-low[1]));center=(low+high)/2
        # Draw each view into its own tile. Map lines outside one viewport must
        # never overpaint the other comparison panel or its status labels.
        def point(p,panel):return (int(250+(p[0]-center[0])*scale),int(235-(p[1]-center[1])*scale))
        def line(draw,pts,color,panel,width=1):
            if len(pts)>=2:draw.line([point(v,panel) for v in pts],fill=color,width=width)
        frames=[];count=max(len(t['frames']) for t in traces)
        for i in range(count):
            im=Image.new('RGB',(1020,460),'#101a20')
            for panel,(t,e) in enumerate(zip(traces,[ep,other])):
                tile=Image.new('RGB',(510,460),'#101a20');d=ImageDraw.Draw(tile)
                f=t['frames'][min(i,len(t['frames'])-1)];ended=i>=len(t['frames'])
                ox=0
                for g in t['map']:
                    line(d,g.get('xy',[]),'#f4d979' if g['id']==f.get('target_lane') else '#3e555f',panel)
                for car in f.get('actors',[]):
                    pos=car.get('xy');
                    if pos is not None:
                        corners=box(np.array(pos),car['yaw'],car['length'],car['width'])
                        d.polygon([point(v,panel) for v in corners],fill='#f575cc' if car.get('source')=='RECORDED_REACTIVE_STATE' else '#ffb45b' if car.get('id')==f.get('target_agent') else '#8da4be')
                decision=f.get('decision') or {}
                for c in decision.get('candidates',[]):
                    chosen=c['offset_m']==decision.get('selected_offset_m') and (c.get('check') or {}).get('valid')
                    line(d,c['xy_world'],'#62d9e5' if chosen else '#d58b5d',panel,3 if chosen else 1)
                line(d,decision.get('original_xy',[]),'#c497f1',panel)
                line(d,[v['ego']['xy'] for v in t['frames'][:min(i+1,len(t['frames']))] if v.get('ego')],'#c6eb87',panel,2)
                if f.get('ego'):
                    car=f['ego'];corners=box(np.array(car['xy']),car['yaw'],car['length'],car['width'])
                    d.polygon([point(v,panel) for v in corners],fill='#c6eb87')
                if f.get('target_pose'):
                    px,py=point(f['target_pose'][:2],panel);d.ellipse([px-4,py-4,px+4,py+4],outline='#f4d979',width=2)
                d.rectangle((0,0,510,70),fill='#101a20')
                d.rectangle((0,405,510,460),fill='#101a20')
                title=(a.before_label if panel==0 else a.after_label)
                d.text((ox+10,8),title if policy_comparison or traffic_comparison else ('BEFORE: ' if panel==0 else 'AFTER: ')+title,font=font,fill='white')
                completed=next((v['tick']+1 for v in t['frames'][:min(i+1,len(t['frames']))]
                                if v['mode']==ep['initial_mode'] and v['result'].get('maneuver_completed')),None)
                completion_label='' if completed is None else f" | done@{completed/10:.1f}s"
                d.text((ox+10,28),f"{ep['initial_mode']} | t={i/10:.1f}s | {'ENDED' if ended else f['mode']}"+completion_label,font=font,fill='white')
                status=str(e['terminal_reason'] or f"{e['physical_ticks']/10:g}s observed; NOT success") if ended else f"{f['result'].get('check_reason','')} | {f['result'].get('stage','')}"
                if not ended and f['result'].get('terminal_reason'):
                    status=f"{f['result']['terminal_reason']} | {f['result'].get('stage','')}"
                distance=f['result'].get('stop_goal_distance_m')
                if distance is not None and not ended:status+=f" | goal {distance:.2f} m"
                d.text((ox+10,48),status,font=font,fill='#ffb997')
                d.text((ox+10,412),f"source={f['result'].get('source')} | speed={f['result'].get('speed_mps',0):.2f} m/s",font=font,fill='white')
                traffic=f.get('traffic') or {}
                if traffic.get('valid'):
                    d.text((ox+10,388),f"pink rear {traffic['selected_actor_id']}: {traffic['speed_mps']:.2f} m/s",font=font,fill='#f575cc')
                raw_label='zero residual' if t.get('policy_kind')=='rule-reference' else 'raw SAC'
                d.text((ox+10,434),'cyan: selected | orange: candidates | purple: '+raw_label,font=font,fill='white')
                d.line([(0,0),(0,460)],fill='#52616b')
                im.paste(tile,(panel*510,0))
            frames.append(im)
        path=a.output/(ep['initial_mode']+'.gif');frames[0].save(path,save_all=True,append_images=frames[1:],duration=100,loop=0)
        paths.append(dict(mode=ep['initial_mode'],path=str(path),frames=count,dt_s=.1))
        print('rendered',ep['initial_mode'],count,flush=True)
    (a.output/'manifest.json').write_text(json.dumps(dict(scope='SHORT_DRIVE_DIAGNOSTIC_NOT_TRAINING',before=str(a.before.resolve()),after=str(a.after.resolve()),before_label=a.before_label,after_label=a.after_label,command_supplier=second['command_supplier'],model_sha256=model_identity(first),before_versions=first['versions'],after_versions=second['versions'],rebound_manifest_checked=a.allow_rebound_manifest,artifacts=paths),indent=2))


if __name__=='__main__':main()

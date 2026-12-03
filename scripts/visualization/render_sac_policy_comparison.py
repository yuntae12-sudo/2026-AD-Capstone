#!/usr/bin/env python3
"""Render matched policy comparison or saved validation. No rollout/training."""
from autonav.paths import repository_root
import argparse
import json
from pathlib import Path
import sys
ROOT=repository_root()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True)
    p.add_argument('--before-source',default='collection');p.add_argument('--after-source',default='collection')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--after-label',default='rule-assisted trial + map fix')
    p.add_argument('--before-label',default='frozen Actor 10000')
    p.add_argument('--conditions',nargs='+',help='Render exact scene_id:start_frame:MODE pairs.')
    p.add_argument('--modes',nargs='+',choices=['KEEP','FOLLOW','MERGE','AVOID','STOP']);a=p.parse_args()
    from autonav.visualization.five_behavior_trace import build
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from autonav.environment.womd_control.geometry import box
    def read(root,source):
        parent=json.loads((root/'report.json').read_text())
        if source=='collection':
            r=parent
            if r.get('scope')!='FIVE_BEHAVIOR_POLICY_COMPARISON':raise ValueError('comparison scope required')
        else:
            if source!='validation-update-0001000':raise ValueError('only final pilot evaluation supported')
            r=json.loads((root/source/'report.json').read_text())
            if r.get('scope')!='DEVELOPMENT_VALIDATION' or r['versions']!=parent['versions']:
                raise ValueError('saved evaluation runtime mismatch')
        if r['status']!='COMPLETE':raise ValueError('completed records required')
        if 'seed' not in r:
            r=dict(r,seed=json.loads((root/'plan.json').read_text())['configuration']['seed'])
        return r
    first=read(a.before,a.before_source);second=read(a.after,a.after_source)
    if first['versions']!=second['versions'] or first['seed']!=second.get('seed',first['seed']):
        raise ValueError('different runtime/configuration/data/seed')
    if first.get('command_supplier')!=second.get('command_supplier'):
        raise ValueError('different command suppliers')
    selected=[ep for ep in first['episodes'] if (a.modes is None or ep['initial_mode'] in a.modes)
              and (not a.conditions or f"{ep['scene_id']}:{ep['start_frame']}:{ep['initial_mode']}" in a.conditions)]
    if not selected:raise ValueError('no matching conditions')
    a.output.mkdir(parents=True,exist_ok=False)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    paths=[]
    for ep in selected:
        other=next(e for e in second['episodes'] if (e['scene_id'],e['start_frame'],e['initial_mode'])==(ep['scene_id'],ep['start_frame'],ep['initial_mode']))
        traces=[build(a.before,ep['episode_uid'],a.before_source),build(a.after,other['episode_uid'],a.after_source)]
        basename=f"{ep['initial_mode']}-{ep['scene_id']}-{ep['start_frame']}"
        (a.output/(basename+'-traces.json')).write_text(json.dumps(traces,separators=(',',':')))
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
                        d.polygon([point(v,panel) for v in corners],fill='#ffb45b' if car.get('id')==f.get('target_agent') else '#8da4be')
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
                d.text((ox+10,8),('LEFT: '+a.before_label if panel==0 else 'RIGHT: '+a.after_label),font=font,fill='white')
                d.text((ox+10,28),f"{ep['initial_mode']} | t={i/10:.1f}s | {'ENDED' if ended else f['mode']}",font=font,fill='white')
                status=str(e['terminal_reason'] or f"{e['physical_ticks']/10:g}s observed; NOT success") if ended else f"{f['result'].get('check_reason','')} | {f['result'].get('stage','')}"
                distance=f['result'].get('stop_goal_distance_m')
                if distance is not None and not ended:status+=f" | goal {distance:.2f} m"
                d.text((ox+10,48),status,font=font,fill='#ffb997')
                d.text((ox+10,412),f"source={f['result'].get('source')} | speed={f['result'].get('speed_mps',0):.2f} m/s",font=font,fill='white')
                d.text((ox+10,434),'cyan: selected | orange: candidates | purple: raw input',font=font,fill='white')
                d.line([(0,0),(0,460)],fill='#52616b')
                im.paste(tile,(panel*510,0))
            frames.append(im)
        path=a.output/(basename+'.gif');frames[0].save(path,save_all=True,append_images=frames[1:],duration=100,loop=0)
        paths.append(dict(mode=ep['initial_mode'],scene_id=ep['scene_id'],start_frame=ep['start_frame'],path=str(path),frames=count,dt_s=.1))
        print('rendered',ep['initial_mode'],count,flush=True)
    (a.output/'manifest.json').write_text(json.dumps(dict(scope='MATCHED_POLICY_COMPARISON_MEDIA',before=str(a.before.resolve()),after=str(a.after.resolve()),before_source=a.before_source,after_source=a.after_source,before_label=a.before_label,after_label=a.after_label,versions=first['versions'],command_supplier=second['command_supplier'],artifacts=paths),indent=2))


if __name__=='__main__':main()

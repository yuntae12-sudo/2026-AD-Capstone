#!/usr/bin/env python3
"""Export completed five-behavior episodes for offline analysis/web playback."""
from autonav.paths import repository_root
import argparse
import json
from pathlib import Path
import sys

ROOT=repository_root()

from autonav.visualization.five_behavior_trace import build, index, sources


def write(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--max-episodes',type=int,default=10)
    p.add_argument('--source',default='collection',help='collection or validation-update-NNNNNNN')
    args=p.parse_args()
    if not 1<=args.max_episodes<=100: p.error('--max-episodes must be 1..100')
    root=args.run.resolve(); data=index(root,args.source)
    data['episodes']=data['episodes'][-args.max_episodes:]
    destination=root/'visualization/five-behavior'
    base=destination
    if args.source != 'collection': destination=destination/args.source
    destination.mkdir(parents=True,exist_ok=True)
    reports=[]
    for e in data['episodes']:
        payload=build(root,e['uid'],args.source)
        write(destination/(e['uid']+'.json'),payload)
        reports.append(dict(uid=e['uid'],scene_id=e['scene_id'],initial_mode=e['initial_mode'],
            summary=payload['summary'],provenance=payload['provenance']))
    write(destination/'analysis.json',dict(schema=data['schema'],run=root.name,episodes=reports))
    write(destination/'index.json',data)
    # Publish only available exports for older running servers; a new backend
    # discovers every completed evaluation directly, without an export.
    available=[s for s in sources(root) if s['id']=='collection' or (base/s['id']/'index.json').is_file()]
    write(base/'sources.json',dict(run=root.name,sources=available))
    print(f'저장 로그 분석·재생 준비: {len(reports)} episode → {destination}')
    print('학습·평가·시뮬레이션 재실행 없음. 현재 학습 프로세스 변경 없음.')


if __name__=='__main__': main()

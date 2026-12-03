#!/usr/bin/env python3
"""User-operated verification/data inspection. Never starts training automatically."""
from autonav.paths import repository_root
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT=repository_root()

CONFIG=ROOT/'configs/experiments/sac_five_behavior_v1.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def new_output(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT/'outputs'):
        raise ValueError('output must be a fresh directory under outputs/')
    path.mkdir(parents=True,exist_ok=False)
    return path


def provenance():
    paths=[CONFIG,Path(__file__).resolve(),ROOT/'requirements-five-behavior.txt']
    paths.extend(ROOT/p for p in ['requirements.txt','tests/contracts/test_planning.py',
                                  'tests/environment/test_womd_control.py'])
    for directory in ['src/autonav/environment/five_behavior','src/autonav/environment/womd_control',
                      'src/autonav/contracts','src/autonav/training/sac','tests/five_behavior']:
        paths.extend(sorted((ROOT/directory).glob('*.py')))
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def print_status(out,report):
    """Read-only presentation of saved evidence; never starts pytest or Waymax."""
    print('검증 상태:',report.get('status','UNKNOWN'))
    suites=report.get('suites',[])
    if suites:
        counts={k:sum(int(s.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
        passed=counts['tests']-counts['failures']-counts['errors']-counts['skipped']
        print(f"테스트: 전체 {counts['tests']} / 통과 {passed} / 실패 {counts['failures']} / 오류 {counts['errors']} / skip {counts['skipped']}")
    if 'elapsed_seconds' in report:
        print(f"실행 시간: {report['elapsed_seconds']:.1f}초")
    if report.get('error'):
        print('오류:',report['error'])
    xml=out/'pytest.xml'
    if xml.exists():
        try:
            cases=list(ET.parse(xml).getroot().iter('testcase'))
        except ET.ParseError as exc:
            cases=[]
            print('상세 테스트 XML을 읽지 못했습니다:',exc)
        for case in cases:
            for tag in ('failure','error'):
                for item in case.findall(tag):
                    lines=(item.get('message') or item.text or '').splitlines()
                    message=lines[0][:250] if lines else ''
                    print(f"실패 항목: {case.get('name')} — {message}")
    changed=[name for name,digest in report.get('source_sha256',{}).items()
             if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
    if changed:
        print(f'실행 이후 코드 변경: {len(changed)}개. 이 보고서는 수정판의 재검증 결과가 아닙니다.')
    print('보고서:',out/'report.json')
    print('학습은 자동 시작하지 않습니다. PASS도 주행 성능 합격을 뜻하지 않습니다.')


def status(args):
    out=Path(args.output).resolve()
    if not (out/'report.json').is_file():
        print('보고서가 없습니다:',out/'report.json')
        return 2
    report=json.loads((out/'report.json').read_text())
    print_status(out,report)
    return 0


def verify(args):
    out=new_output(args.output)
    report=dict(status='RUNNING',scope='FIVE_BEHAVIOR_SYNTHETIC_INTEGRATION',
        platform=args.platform,started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        qualified=False,performance_evaluation=False,training_started=False,
        source_sha256=provenance(),configuration_sha256=sha(CONFIG),pid=os.getpid(),
        limitations=['Synthetic protobuf through real Waymax, not independent WOMD performance.',
                     'No learned five-mode policy or real-scene eligibility is certified.'])
    write(out/'report.json',report)
    started=time.monotonic()
    command=[sys.executable,'-m','pytest','-v','tests/five_behavior',
        'tests/contracts/test_planning.py','tests/environment/test_womd_control.py',
        '--junitxml='+str(out/'pytest.xml')]
    report['command']=command
    env=dict(os.environ,JAX_ENABLE_X64='true',JAX_PLATFORMS=args.platform,
             XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=str(ROOT))
    child=None
    try:
        # Dependency probe is part of the USER's command, never agent background work.
        import importlib.util
        missing=[n for n in ['shapely','jax','waymax','pytest'] if importlib.util.find_spec(n) is None]
        if missing:raise RuntimeError('missing dependencies: '+','.join(missing)+'; see docs/architecture/five-behavior.md')
        child=subprocess.Popen(command,cwd=ROOT,env=env)
        code=child.wait()
        report['exit_code']=code
        report['status']='PASS' if code==0 else 'FAILED'
        if (out/'pytest.xml').exists():
            root=ET.parse(out/'pytest.xml').getroot()
            report['suites']=[dict(s.attrib) for s in root.iter('testsuite')]
            if code==0 and any(int(s.get('skipped',0)) for s in report['suites']):
                report['status']='INCOMPLETE_SKIPS'
        elif code==0:
            report['status']='MISSING_TEST_REPORT'
        if provenance()!=report['source_sha256']:
            report['status']='INVALIDATED_SOURCE_CHANGED'
    except (KeyboardInterrupt,SystemExit):
        report['status']='INTERRUPTED'
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc))
    finally:
        report['elapsed_seconds']=time.monotonic()-started
        report['finished_at']=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
        write(out/'report.json',report)
    print_status(out,report)
    return 0 if report['status']=='PASS' else 1


def inventory(args):
    """Explicit user-run real-scene eligibility scan. No policy steps or learning."""
    os.environ.update(JAX_PLATFORMS=args.platform,JAX_ENABLE_X64='true',
                      XLA_PYTHON_CLIENT_PREALLOCATE='false')
    from autonav.training.sac.runtime import selected_scenes
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.environment.womd_control.geometry import sample, project, ResetRejected
    from autonav.contracts.planning import Maneuver
    import numpy as np
    out=new_output(args.output)
    report=dict(status='RUNNING',scope='FIVE_BEHAVIOR_RESET_INVENTORY',qualified=False,
        source_sha256=provenance(),manifest_sha256=sha(args.manifest),rows=[],excluded=[],
        independent_test_used=False,policy_steps=0,learning_updates=0)
    write(out/'report.json',report)
    try:
        for split in ['train','validation']:
            selected=selected_scenes(args.manifest,split)
            unique={row['scene_id']:(row,path) for row,path in selected}
            for index,(sid,(row,path)) in enumerate(sorted(unique.items())):
                if index>=args.limit:break
                e=FiveBehaviorEnvironment()
                try:
                    e.reset(parse_scenario(path.read_bytes()),seed=0)
                    s=project(e.route.center,e.ego.position)[0]
                    distance=max(5.,e.ego.speed**2/4.+5.)
                    if distance<=60 and s+distance<e.route.length:
                        xy=sample(e.route.center,s+distance);tangent=project(e.route.center,xy)[2]
                        e.set_stop_goal(np.r_[xy,np.arctan2(tangent[1],tangent[0])],reasons=('traffic',))
                    b=e._boundary()
                    for i,mode in enumerate(Maneuver):
                        enabled=bool(b.ppo_observation.action_mask[i])
                        record=dict(scene_id=sid,split=split,mode=mode.value,eligible=enabled,
                            cached_proto=str(path),raw_sha256=sha(path),group_id=row['group_id'])
                        if enabled:
                            from autonav.contracts.planning import to_wire
                            record['command']=to_wire(e.candidates()[mode][0])
                        else:record['reason']='NO_VALID_CURRENT_COMMAND'
                        report['rows'].append(record)
                except (ResetRejected,ValueError) as exc:
                    report['excluded'].append(dict(scene_id=sid,split=split,reason=str(exc)))
                write(out/'report.json',report)
                print(split,index+1,'/',min(len(unique),args.limit),sid,flush=True)
        report['coverage']={split:{m.value:sum(r['eligible'] and r['split']==split and r['mode']==m.value
                           for r in report['rows']) for m in Maneuver} for split in ['train','validation']}
        report['status']='COVERAGE_READY' if all(n>0 for modes in report['coverage'].values() for n in modes.values()) else 'INSUFFICIENT_MODE_COVERAGE'
    except KeyboardInterrupt:report['status']='INTERRUPTED'
    except Exception as exc:report.update(status='FAILED',error=repr(exc))
    finally:write(out/'report.json',report)
    print(report['status'],out/'report.json')
    return 0 if report['status']=='COVERAGE_READY' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ['verify','inventory','status']:
        q=sub.add_parser(name)
        q.add_argument('--output',required=True)
        if name!='status':
            q.add_argument('--platform',choices=['cpu','cuda'],default='cpu')
        if name=='inventory':
            q.add_argument('--manifest',required=True)
            q.add_argument('--limit',type=int,default=20)
    args=p.parse_args()
    if getattr(args,'limit',1)<=0:p.error('--limit must be positive')
    return {'verify':verify,'inventory':inventory,'status':status}[args.command](args)


if __name__=='__main__':raise SystemExit(main())

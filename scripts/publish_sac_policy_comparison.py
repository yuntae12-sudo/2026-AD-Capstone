#!/usr/bin/env python3
"""Publish existing paired GIFs to the five-mode dashboard; no evaluation."""
from autonav.paths import repository_root
import argparse
import hashlib
import json
from pathlib import Path

ROOT = repository_root()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--groups', nargs='+', required=True)
    a = p.parse_args()
    run = a.run.resolve()
    outputs = (ROOT/'outputs').resolve()
    if not run.is_relative_to(outputs):
        p.error('run must be under outputs')
    report = json.loads((run/'report.json').read_text())
    destination = run/'visualization/policy-comparison'
    artifacts = []
    for group in a.groups:
        directory = (destination/group).resolve()
        if not directory.is_relative_to(destination) or directory == destination:
            p.error('invalid group path')
        manifest_path = directory/'manifest.json'
        m = json.loads(manifest_path.read_text())
        if m['scope'] != 'MATCHED_POLICY_COMPARISON_MEDIA' or m['versions'] != report['versions']:
            raise ValueError('comparison is not bound to this runtime/configuration/data')
        for item in m['artifacts']:
            gif = Path(item['path']).resolve()
            trace = gif.with_name(gif.stem+'-traces.json')
            if not gif.is_relative_to(directory) or not gif.is_file() or not trace.is_file():
                raise ValueError('missing or out-of-folder artifacts')
            traces = json.loads(trace.read_text())
            if len(traces) != 2:
                raise ValueError('paired episode evidence required')
            outcomes = []
            for label, recorded in zip(('왼쪽', '오른쪽'), traces):
                episode = recorded['episode']
                if (episode['scene_id'], episode['start_frame'], episode['initial_mode']) != (item['scene_id'], item['start_frame'], item['mode']):
                    raise ValueError('GIF and evidence condition mismatch')
                outcomes.append(f"{label}: {episode['terminal_reason']} · 관찰 {episode['physical_ticks']/10:g}초 · 경로 거절 {episode['rejected_proposals']}회 · 비상제동 {episode['sources'].get('EMERGENCY', 0)}틱")
            artifacts.append(dict(path=str(gif.relative_to(outputs)), evidence=str(trace.relative_to(outputs)),
                title=f"{m['before_label']} / {m['after_label']} · {item['mode']} · {item['scene_id']}:{item['start_frame']}",
                mode=item['mode'], scene_id=item['scene_id'], start_frame=item['start_frame'],
                frames=item['frames'], dt_s=item['dt_s'], group=group,
                outcomes=outcomes,
                render_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()))
    value = dict(scope='MATCHED_POLICY_COMPARISON_MEDIA', run=run.name, updates=report['updates'],
        checkpoint=str(Path(report['latest_checkpoint']).relative_to(outputs)), artifacts=artifacts,
        notes=['왼쪽 Rule reference는 현재 5행동 규칙 기반 경로 생성기 + 7후보이며 SAC 보정을 0으로 둔 대조군입니다. 기존 KEEP/FOLLOW 전용 FrenetTeacher와 구분하며, 연구의 Frenet 대조군을 교체한 것이 아닙니다.',
               '주 비교는 Rule reference / SAC pilot +1000입니다. 초기 SAC 비교는 학습으로 나빠진 장면을 구분하기 위한 보조 비교입니다. 모든 모델은 같은 장면·명령 선택 규칙·검사·PD를 사용합니다.',
               '개발 validation의 시작 명령 기준입니다. 이후 KEEP/FOLLOW/STOP 전환이 포함되며 기록 끝은 완주가 아닙니다. MERGE는 검증 장면이 없어 영상이 없습니다.',
               '초록: 실제 궤적/자차 · 주황: 후보 · 청록: 선택 후보 · 보라: 어댑터 전 원시 경로. 상단은 거절/종료 이유, 하단은 제동 개입과 속도입니다.'])
    value['signature'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    tmp = destination/'media.json.tmp'
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(destination/'media.json')
    print('PUBLISHED', len(artifacts), 'paired GIFs', flush=True)


if __name__ == '__main__':
    main()

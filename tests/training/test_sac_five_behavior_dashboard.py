"""Dashboard checks use saved artifacts; no Waymax or learner is started."""
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.request import urlopen

import pytest

from scripts import sac_dashboard_data as data
from scripts import sac_five_behavior_dashboard as joint
from scripts.web import serve_sac_dashboard as server_module
from scripts.web import update_sac_dashboard as project


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path, smoke=False):
    root = tmp_path/'joint'
    report = dict(versions={'runner': 'five_behavior_joint_v1', 'manifest_sha256': 'fixture'},
        mode='INTEGRATION_SMOKE_ONLY' if smoke else 'JOINT_TRAINING', status='RUNNING', pid=123,
        updates=0, update_target=1 if smoke else 1000, warmup_target=5 if smoke else 5000,
        valid_transitions=6000, replay_size=6000,
        collected_by_mode=dict(KEEP=2000, FOLLOW=2000, AVOID=1000, STOP=1000),
        replay_by_mode=dict(KEEP=2000, FOLLOW=2000, AVOID=1000, STOP=1000),
        coverage={'validation': {m: {'unique_scenes': 0 if m == 'MERGE' else 3} for m in joint.MODES}})
    write(root/'report.json', report)
    write(root/'plan.json', dict(minimum_replay_per_mode=1 if smoke else 64))
    return root, report


def checkpoint(root, report, updates=500):
    path = root/'checkpoints'/str(updates)
    write(path/'manifest.json', dict(episode_boundary=True, versions=report['versions'],
        run_state={'progress': {'updates': updates}}))
    return path


def evaluation(path, report, ckpt, updates=500):
    value = dict(scope='DEVELOPMENT_VALIDATION', status='COMPLETE', versions=report['versions'],
        checkpoint=str(ckpt), updates=updates, expected_episodes=4, episodes=[
            dict(initial_mode='KEEP', scene_id='a', terminal_reason='ROUTE_GOAL', invalid_ticks=0),
            dict(initial_mode='KEEP', scene_id='b', terminal_reason='COLLISION', invalid_ticks=1),
            dict(initial_mode='STOP', scene_id='s', terminal_reason='TIME_LIMIT', invalid_ticks=0,
                 completed_commands={'STOP': 1}, stop_restarted_commands=1)])
    write(path/'report.json', value)
    return value


def test_discovery_includes_smoke_excludes_input_check(tmp_path, monkeypatch):
    root, report = fixture(tmp_path, True)
    write(tmp_path/'check/report.json', dict(versions=report['versions'], status='INPUTS_CHECKED_NOT_EXECUTED'))
    monkeypatch.setattr(joint, 'process_matches', lambda *a: True)
    assert data.experiments(tmp_path) == [root]
    result = data.snapshot(root, tmp_path)
    assert result['smoke'] and result['update_target'] == 1


def test_global_warmup_does_not_hide_missing_mode_and_tick_updates(tmp_path, monkeypatch):
    root, report = fixture(tmp_path)
    monkeypatch.setattr(joint, 'process_matches', lambda *a: True)
    result = data.snapshot(root, tmp_path)
    assert result['phase'] == 'MODE_COVERAGE'
    assert result['missing_collection_modes'] == ['MERGE'] and not result['ready_for_update']
    (root/'ticks.jsonl').write_text(json.dumps(dict(tick=97, source='HOLD', stage='WAITING',
        command={'draft': {'maneuver': 'STOP'}}, speed_mps=0))+'\n'+ '{"tick":98')
    again = data.snapshot(root, tmp_path)
    assert again['valid_transitions'] == result['valid_transitions']
    assert again['current_tick']['tick'] == 97 and again['current_tick']['mode'] == 'STOP'
    report['replay_by_mode']['MERGE'] = 64
    write(root/'report.json', report)
    (root/'updates.jsonl').write_text('{"update":1,"alpha":0.2}\n{"update":2')
    again = data.snapshot(root, tmp_path)
    assert again['phase'] == 'SAC_UPDATES' and again['updates'] == 1
    assert again['arms'][0]['curve']['rows'] == 1


@pytest.mark.parametrize('change', ['good', 'wrong_output', 'wrong_script', 'wrong_start', 'zombie', 'status_command'])
def test_pid_must_belong_to_actual_run(tmp_path, monkeypatch, change):
    info = dict(state='S', start='123', cwd=joint.ROOT,
        argv=['python', 'scripts/training/train_sac_five_behavior.py', 'train', '--output', str(tmp_path)])
    if change == 'wrong_output': info['argv'][-1] += '/other'
    if change == 'wrong_script': info['argv'][1] = '/other/train_sac_five_behavior.py'
    if change == 'wrong_start': info['start'] = '456'
    if change == 'zombie': info['state'] = 'Z'
    if change == 'status_command': info['argv'][2] = 'status'
    monkeypatch.setattr(joint, 'process_info', lambda pid: info)
    assert joint.process_matches(dict(pid=123, process_start_ticks='123'), tmp_path) == (change == 'good')


def test_stale_running_report_is_stopped(tmp_path, monkeypatch):
    root, _ = fixture(tmp_path)
    monkeypatch.setattr(joint, 'process_matches', lambda *a: False)
    result = data.snapshot(root, tmp_path)
    assert result['state'] == 'PROCESS_NOT_RUNNING' and result['phase'] == 'STOPPED'


def test_validation_is_bound_to_own_checkpoint_and_missing_modes_are_null(tmp_path):
    root, report = fixture(tmp_path)
    ckpt = checkpoint(root, report)
    evaluation(root/'validation-update-0000500', report, ckpt)
    evaluation(tmp_path/'separate-evaluation', report, ckpt)
    foreign = checkpoint(tmp_path/'other-run', report)
    evaluation(tmp_path/'foreign-evaluation', report, foreign)
    bad = evaluation(tmp_path/'wrong-update', report, ckpt, updates=501)
    (root/'episodes.jsonl').write_text(json.dumps(bad['episodes'][0])+'\n')
    result = data.snapshot(root, tmp_path)
    assert len(result['evaluations']) == 2
    for ev in result['evaluations']:
        assert not ev['current_model']
        keep, merge = ev['by_mode']['KEEP'], ev['by_mode']['MERGE']
        assert keep['episodes'] == 2 and keep['scorable_episodes'] == 1
        assert keep['route_goal_rate'] == 1 and keep['collision_rate'] == 0
        assert keep['invalid_data_episodes'] == 1
        assert merge['status'] == 'NOT_EVALUATED' and merge['route_goal_rate'] is None
        assert ev['by_mode']['STOP']['stop_restart_episodes'] == 1


def test_external_live_evaluation_without_pid_and_partial_progress(tmp_path, monkeypatch):
    root, report = fixture(tmp_path)
    path = tmp_path/'standalone'
    ev = evaluation(path, report, checkpoint(root, report))
    ev['status'] = 'RUNNING'
    write(path/'report.json', ev)
    monkeypatch.setattr(joint, 'process_info', lambda pid: dict(state='S', start='1', cwd=joint.ROOT,
        argv=['python', 'scripts/training/train_sac_five_behavior.py', 'evaluate', '--output='+str(path)]))
    rows = joint.evaluations(root, tmp_path, report)
    assert rows[0]['process_alive'] and rows[0]['status'] == 'RUNNING'
    assert rows[0]['progress'] == .75
    monkeypatch.setattr(joint, 'process_info', lambda pid: None)
    assert joint.evaluations(root, tmp_path, report)[0]['status'] == 'PROCESS_NOT_RUNNING'


def test_train_episodes_and_external_symlinks_never_become_results(tmp_path):
    root, report = fixture(tmp_path)
    private = tmp_path/'private'
    private.mkdir()
    (private/'tick').write_text('{"tick":999}\n')
    (root/'ticks.jsonl').symlink_to(private/'tick')
    (root/'episodes.jsonl').write_text('{"initial_mode":"KEEP","terminal_reason":"ROUTE_GOAL"}\n')
    write(root/'latest-checkpoint.json', dict(path=str(checkpoint(private, report))))
    result = data.snapshot(root, tmp_path)
    assert result['evaluations'] == [] and result['checkpoint'] is None
    assert result['current_tick']['tick'] is None


def test_project_inputs_track_joint_source_hashes_and_run_kind(tmp_path):
    root = tmp_path
    for name in project.FIVE_FILES+project.JOINT_FILES:
        path=root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    run, report = fixture(root/'outputs', True)
    name = project.JOINT_FILES[0]
    versions = dict(report['versions'], source_sha256={name:project.digest(root/name)})
    write(root/'outputs/check/report.json', dict(versions=versions, status='INPUTS_CHECKED_NOT_EXECUTED'))
    result=project.build_status(root, active=[])['five_behavior']
    assert result['joint_code_present'] and result['joint_input']['source_matches']
    assert result['joint_runs'][0]['mode'] == 'INTEGRATION_SMOKE_ONLY'
    (root/name).write_text('# changed')
    assert not project.build_status(root, active=[])['five_behavior']['joint_input']['source_matches']


def test_http_joint_assets_api_refresh_and_project(tmp_path, monkeypatch):
    root, report = fixture(tmp_path)
    monkeypatch.setattr(server_module, 'project_status', lambda: {'scope': 'SAC_PROJECT_STATUS'})
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(server_module.Handler, outputs=tmp_path))
    thread=threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        assert 'FiveBehaviorDashboard' in urlopen(base+'/five_behavior.js').read().decode()
        assert json.load(urlopen(base+'/api/project'))['scope'] == 'SAC_PROJECT_STATUS'
        assert json.load(urlopen(base+'/api/run?id=joint'))['updates'] == 0
        write(root/'report.json', dict(report, updates=12))
        response = urlopen(base+'/api/run?id=joint')
        assert json.load(response)['updates'] == 12
        assert response.headers['Cache-Control'] == 'no-store'
    finally:
        server.shutdown(); server.server_close(); thread.join()

def test_dashboard_keeps_traffic_protocol_from_run_versions(tmp_path,monkeypatch):
    root,report=fixture(tmp_path)
    report['versions']['traffic_semantics']={'model':'bounded_command_rear_idm_v2'}
    monkeypatch.setattr(joint,'process_matches',lambda *a:False)
    result=joint.snapshot(root,tmp_path,report)
    assert result['traffic_semantics']==report['versions']['traffic_semantics']

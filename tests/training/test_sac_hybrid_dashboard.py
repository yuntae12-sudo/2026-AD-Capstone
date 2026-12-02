import json
import os
from pathlib import Path

from scripts import sac_dashboard_data as data


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    root = tmp_path / 'hybrid'
    report = dict(scope=data.HYBRID_SCOPE, mode='HYBRID_SAC_PILOT', status='RUNNING', seed=0,
                  warmup_collected=150, warmup_target=5000, updates=0, update_target=1000,
                  valid_transitions=150, inherited_actor_updates=10000,
                  pid=os.getpid(), process_start_ticks=Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19],
                  collected_by_provider=dict(fixed_keep=100, fixed_follow=50))
    write(root / 'report.json', report)
    write(root / 'plan.json', dict(configuration=dict(evaluation_scenes=['a', 'b', 'c']), evaluation_jobs=[]))
    return root, report


def test_discovers_running_hybrid_but_not_math_integration_tests(tmp_path):
    root, report = fixture(tmp_path)
    write(tmp_path / 'smoke/report.json', dict(report, mode='INTEGRATION_TEST_ONLY'))
    write(tmp_path / 'legacy/decision.json', dict(scope='MANUAL_REFRESH_CONTINUATION'))
    assert data.experiments(tmp_path) == [root, tmp_path / 'legacy']


def test_warmup_and_new_updates_exclude_transferred_actor_budget(tmp_path):
    root, _ = fixture(tmp_path)
    result = data.snapshot(root, tmp_path)
    assert result['process_alive'] and result['phase'] == 'SELF_WARMUP'
    assert result['warmup'] == dict(collected=150, target=5000)
    assert result['arms'][0]['updates'] == 0 and result['arms'][0]['inherited'] == 0
    assert result['inherited_actor_updates'] == 10000
    assert result['total_extra'] == 150 and result['total_target'] == 6000
    assert result['evaluation_target'] == 6
    assert all(e['summary']['success_rate'] is None for e in result['evaluations'])


def test_dead_pid_is_never_reported_as_currently_training(tmp_path):
    root, report = fixture(tmp_path)
    write(root / 'report.json', dict(report, pid=999999999))
    result = data.snapshot(root, tmp_path)
    assert result['state'] == 'RUNNING' and not result['process_alive']
    assert not result['arms'][0]['process_alive']


def test_complete_update_rows_advance_without_counting_partial_writes(tmp_path):
    root, report = fixture(tmp_path)
    write(root / 'report.json', dict(report, warmup_collected=5000))
    (root / 'updates.jsonl').write_text('{"update":1,"alpha":0.2}\n{"update":2')
    result = data.snapshot(root, tmp_path)
    assert result['phase'] == 'SAC_UPDATES' and result['total_extra'] == 5001
    assert result['arms'][0]['curve']['rows'] == 1


def test_completed_training_does_not_fabricate_evaluation_success(tmp_path):
    root, report = fixture(tmp_path)
    write(root / 'report.json', dict(report, status='COMPLETE', warmup_collected=5000, updates=1000))
    result = data.snapshot(root, tmp_path)
    assert result['phase'] == 'TRAINING_FINISHED'
    assert result['total_extra'] == result['total_target']
    assert all(e['summary']['episodes'] == 0 for e in result['evaluations'])


def test_reads_hybrid_episode_and_unadapted_report_in_separate_groups(tmp_path):
    root, _ = fixture(tmp_path)
    row = dict(scene_id='a', provider='fixed_keep', outcome='COLLISION', ticks=10,
               rejected=2, braking=3, stationary=1, return_training=-20)
    hybrid = root / 'after-hybrid'
    raw = root / 'before-unadapted'
    write(hybrid / 'report.json', dict(status='COMPLETE', scene_id='a', provider='fixed_keep',
          outcome=row['outcome'], summary={k: row[k] for k in ['ticks', 'rejected', 'braking', 'stationary', 'return_training']}))
    write(raw / 'report.json', dict(status='COMPLETE', episodes=[row]))
    write(root / 'plan.json', dict(configuration=dict(evaluation_scenes=['a']), evaluation_jobs=[
        dict(name='after-hybrid-a-fixed_keep', command=['python', '--output', str(hybrid)]),
        dict(name='before-unadapted', command=['python', '--output', str(raw)])]))
    result = data.snapshot(root, tmp_path)
    groups = {e['label']: e for e in result['evaluations']}
    assert groups['hybrid']['summary']['episodes'] == 1
    assert groups['unadapted_before']['summary']['episodes'] == 1
    assert groups['hybrid_before']['summary']['episodes'] == 0
    assert groups['hybrid']['summary']['rejected'] == .2


def test_ignores_evaluation_paths_and_media_symlinks_outside_run(tmp_path):
    root, _ = fixture(tmp_path)
    outside = tmp_path / 'private'
    write(outside / 'report.json', dict(status='COMPLETE', episodes=[]))
    write(root / 'plan.json', dict(evaluation_jobs=[dict(name='after-unadapted',
          command=['python', '--output', str(outside)])]))
    folder = root / 'visualization'
    folder.mkdir()
    (outside / 'secret.gif').write_bytes(b'GIF89a')
    (folder / 'escape.gif').symlink_to(outside / 'secret.gif')
    result = data.snapshot(root, tmp_path)
    assert result['media'] == []
    assert all('private' not in link['path'] for link in result['links'])

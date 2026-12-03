"""Readiness rejects corrupt data, missing modes, and misleading evaluation."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
import pytest
from flax import serialization

from scripts.training import train_sac_hybrid_pilot as runner


def prepared(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / 'configs/experiments/sac_hybrid_pilot_v1.json').read_text())
    recipe = (root / 'configs/experiments/sac_fan_adaptive_v5.json').read_text()
    source = tmp_path / 'outputs/source'
    source.mkdir(parents=True)
    weights = source / 'online-learner.msgpack'
    weights.write_bytes(serialization.msgpack_serialize(dict(
        updates=10000, bc_updates=0, actor=dict(params=dict(w=np.zeros(2))))))
    (source / 'report.json').write_text(json.dumps(dict(status='COMPLETE', updates=10000,
        arms={'online': dict(learner_sha256=runner.sha(weights))})))
    rows = []
    for split, scene in [('train', 'train-scene'), ('validation', 'validation-scene')]:
        group = next(str(n) for n in range(10000) if (
            lambda bucket: ('train' if bucket < 80 else 'validation' if bucket < 90 else 'test')
        )(int(hashlib.sha256(('split_v2|' + str(n)).encode()).hexdigest(), 16) % 100) == split)
        proto = tmp_path / (scene + '.pb')
        proto.write_bytes(b'checksum-only-fixture')
        for provider in ('fixed_keep', 'fixed_follow'):
            rows.append(dict(scene_id=scene, group_id=group, split=split, provider=provider,
                             cached_proto=proto.name, raw_sha256=runner.sha(proto)))
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(split_version='split_v2', rows=rows)))
    (tmp_path / 'selector.json').write_text(recipe)
    config.update(actor_source='outputs/source', manifest='manifest.json',
                  selector_configuration='selector.json', evaluation_scenes=['validation-scene'])
    path = tmp_path / 'pilot.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    return runner.build_plan(path, tmp_path / 'outputs/new')


def test_preflight_checks_both_modes_and_does_not_create_training_output(tmp_path, monkeypatch):
    plan = prepared(tmp_path, monkeypatch)
    audit = runner.inspect_inputs(plan)
    assert audit['scene_provider_counts']['train'] == dict(fixed_keep=1, fixed_follow=1)
    assert audit['unsupported_modes'] == ['MERGE', 'AVOID', 'STOP']
    assert not Path(plan['output']).exists()


def test_preflight_rejects_corrupted_cached_scene_before_training(tmp_path, monkeypatch):
    plan = prepared(tmp_path, monkeypatch)
    (tmp_path / 'train-scene.pb').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum mismatch'):
        runner.inspect_inputs(plan)
    assert not Path(plan['output']).exists()


def test_preflight_rejects_absent_follow_training_rows(tmp_path, monkeypatch):
    plan = prepared(tmp_path, monkeypatch)
    manifest = Path(plan['manifest'])
    data = json.loads(manifest.read_text())
    data['rows'] = [r for r in data['rows']
                    if (r['split'], r['provider']) != ('train', 'fixed_follow')]
    manifest.write_text(json.dumps(data))
    plan['manifest_sha256'] = runner.sha(manifest)
    with pytest.raises(ValueError, match='both KEEP and FOLLOW'):
        runner.inspect_inputs(plan)


def test_preflight_rejects_changed_selector(tmp_path, monkeypatch):
    plan = prepared(tmp_path, monkeypatch)
    Path(plan['selector']).write_text('{}')
    with pytest.raises(ValueError, match='planned input changed'):
        runner.inspect_inputs(plan)


def test_integration_update_is_not_eligible_for_performance_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    output = tmp_path / 'outputs/smoke'
    output.mkdir(parents=True)
    (output / 'report.json').write_text(json.dumps(dict(
        status='COMPLETE', mode='INTEGRATION_TEST_ONLY')))
    with pytest.raises(ValueError, match='not an integration test'):
        runner.evaluate(output)


def test_failed_evaluation_job_stops_remaining_jobs_and_preserves_training(tmp_path, monkeypatch):
    plan = prepared(tmp_path, monkeypatch)
    output = Path(plan['output'])
    output.mkdir()
    weights = output / 'online-learner.msgpack'
    weights.write_bytes(b'finished-training-fixture')
    report = dict(status='COMPLETE', mode='HYBRID_SAC_PILOT',
                  arms={'online': dict(learner_sha256=runner.sha(weights))})
    (output / 'report.json').write_text(json.dumps(report))
    plan['evaluation_jobs'] = [dict(name='failing', command=[sys.executable, '-c',
        'import sys;sys.exit(3)', '--output', str(output / 'evaluation')]),
        dict(name='must-not-start', command=['unavailable', '--output', str(output / 'next')])]
    (output / 'plan.json').write_text(json.dumps(plan))
    def fail_without_real_evaluation(job, *args):
        raise subprocess.CalledProcessError(3, job['command'])
    monkeypatch.setattr(runner, 'run_evaluation_job', fail_without_real_evaluation)
    with pytest.raises(Exception, match='exit status 3'):
        runner.evaluate(output)
    progress = json.loads((output / 'evaluation-progress.json').read_text())
    assert progress['status'] == 'FAILED' and progress['jobs'] == []
    assert (output / 'report.json').read_text() == json.dumps(report)
    assert not (output / 'must-not-start.log').exists()

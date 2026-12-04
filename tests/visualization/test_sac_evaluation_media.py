from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.visualization import render_sac_evaluation as exporter
from scripts.evaluation import sac_evaluation_progress as progress
from scripts.training import train_sac_hybrid_pilot as runner
from autonav.visualization import sac_gif
from autonav.visualization.sac_evidence import require_comparable
from tests.visualization.test_sac_gif import evidence
from tests.training.test_sac_evaluation_progress import coordinator, finish_fixture_job


def test_three_policy_comparison_preserves_shared_initial_state():
    data = evidence()
    data['episodes'].append(deepcopy(data['episodes'][0]))
    for ep, label in zip(data['episodes'], ['Rule-Based', 'Before SAC 7', 'After SAC 7']):
        ep['label'] = label
    require_comparable(data['episodes'])
    image = sac_gif.draw_frame(data, 1)
    assert image.size == (2160, 900)
    data['episodes'][2]['frames'][0]['ego']['xy'][0] = 2
    with pytest.raises(ValueError, match='initial'):
        require_comparable(data['episodes'])


def test_render_reports_frame_progress_and_retains_physical_time(tmp_path):
    calls = []
    result = sac_gif.render(evidence(), tmp_path / 'pair.gif', progress_callback=lambda n, total: calls.append((n,total)))
    assert calls == [(1,2),(2,2)]
    assert result['simulation_duration_s'] == .1
    assert exporter.verify_gif(tmp_path / 'pair.gif')['duration_ms'] == 1600


def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, 'ROOT', tmp_path)
    output = tmp_path / 'outputs/pilot'
    output.mkdir(parents=True)
    data = evidence()
    data['episodes'].append(deepcopy(data['episodes'][0]))
    job = dict(name='01-rule-before-after-fixture', title='Rule / Before / After',
        evidence=data, frame_count=2, comparison_kind='rule_before_after', scene_id='test-scene',
        provider='fixed_keep', panel_labels=['Rule-Based','Before SAC 7','After SAC 7'],
        left_label='Rule-Based',right_label='After SAC 7')
    recipe = dict(output=output,jobs=[job],source_signature='a'*64,sources={},
                  model_hashes={'after':'after-model','before':'before-model'},seed=0,stride=2,
                  evaluations=[],rule_reference='saved-rule',shared_runtime_files={})
    monkeypatch.setattr(exporter, 'prepare', lambda *a, **k: recipe)
    calls = []
    def fake_render(data, path, stride, progress_callback):
        calls.append(path)
        a=Image.new('RGB',(4,4),'white');b=Image.new('RGB',(4,4),'black')
        progress_callback(1,2)
        b.save(path.with_suffix('.png'))
        progress_callback(2,2)
        a.save(path,save_all=True,append_images=[b],duration=[100,1500],loop=0)
        return dict(frames=2,simulation_duration_s=.1,dimensions=[4,4])
    monkeypatch.setattr(sac_gif,'render',fake_render)
    return output,calls


def test_verified_export_is_registered_and_reused_without_new_render(tmp_path, monkeypatch):
    output,calls = prepared(tmp_path,monkeypatch)
    media = exporter.export(output)
    assert len(media['artifacts'])==1 and len(calls)==1
    artifact=media['artifacts'][0]
    assert artifact['panel_labels']==['Rule-Based','Before SAC 7','After SAC 7']
    gif=tmp_path/'outputs'/artifact['path'];original=gif.read_bytes()
    assert gif.exists() and (output/'visualization/media.json').exists()
    assert json.loads((output/'gif-progress.json').read_text())['status']=='COMPLETE'
    exporter.export(output)
    assert len(calls)==1 and gif.read_bytes()==original


def test_export_refuses_changed_published_gif(tmp_path, monkeypatch):
    output,_=prepared(tmp_path,monkeypatch)
    media=exporter.export(output)
    (tmp_path/'outputs'/media['artifacts'][0]['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):
        exporter.export(output)


def test_archived_runtime_proof_is_bound_to_original_inputs_and_models(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter,'ROOT',tmp_path)
    output=tmp_path/'outputs/pilot'
    (output/'visualization').mkdir(parents=True)
    sources={'record.json':'original-record-sha'}
    models={'before':'before-model','after':'after-model'}
    shared={'common-runtime.py':'evaluated-runtime-sha'}
    frozen=dict(sources=sources,models=models,manifest='manifest-sha',code={'renderer':'old-code'},stride=2)
    signature=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    descriptor=output/'visualization/proof.json'
    descriptor.write_text(json.dumps(dict(sources=frozen,source_signature=signature)))
    published=dict(scope=exporter.SCOPE,experiment='pilot',source_signature=signature,
        before_learner_sha256=models['before'],after_learner_sha256=models['after'],
        shared_runtime_files=shared,artifacts=[dict(evidence_path='pilot/visualization/proof.json')])
    (output/'visualization/media.json').write_text(json.dumps(published))
    assert exporter.archived_runtime_matches(output,sources,models,'manifest-sha',shared)
    assert not exporter.archived_runtime_matches(output,{'record.json':'changed'},models,'manifest-sha',shared)
    assert not exporter.archived_runtime_matches(output,sources,models,'other-manifest',shared)
    assert not exporter.archived_runtime_matches(output,sources,models,'manifest-sha',{'common-runtime.py':'different'})
    frozen['code']['renderer']='tampered'
    descriptor.write_text(json.dumps(dict(sources=frozen,source_signature=signature)))
    assert not exporter.archived_runtime_matches(output,sources,models,'manifest-sha',shared)


def test_split_runtime_media_evidence_cannot_omit_or_hide_changed_pd(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, 'ROOT', tmp_path)
    required = set(exporter.SPLIT_COMMON_FILES) | {
        'src/autonav/environment/womd_control/environment.py',
        'src/autonav/environment/womd_control/control.py',
        'src/autonav/environment/womd_control/validation.py',
        'src/autonav/training/sac/reward.py', 'src/autonav/training/sac/teacher.py',
    }
    sources = {}
    for name in required:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('original evaluated source\n')
        sources[name] = exporter.sha(path)
    shared, changed = exporter.shared_runtime_evidence(sources)
    assert not changed
    pd = 'src/autonav/control/pd.py'
    assert pd in shared
    (tmp_path/pd).write_text('different PD source\n')
    assert exporter.shared_runtime_evidence(sources)[1] == [pd]
    del sources[pd]
    with pytest.raises(ValueError, match='lacks frozen common-runtime evidence'):
        exporter.shared_runtime_evidence(sources)


def test_evaluate_runs_media_only_after_all_jobs_finish(tmp_path, monkeypatch):
    output,_=coordinator(tmp_path,monkeypatch)
    monkeypatch.setattr(runner,'run_evaluation_job',finish_fixture_job)
    calls=[]
    def media(directory,*args):
        state=json.loads((directory/'evaluation-progress.json').read_text())
        assert state['status']=='COMPLETE' and len(state['jobs'])==14
        calls.append(directory)
    monkeypatch.setattr(runner,'render_gifs',media)
    runner.evaluate(output)
    assert calls==[output]
    runner.evaluate(output)
    assert calls==[output,output]  # completed evaluation is reused, not rerun


def test_render_wrapper_uses_saved_python_and_does_not_launch_evaluation(tmp_path, monkeypatch):
    output,_=coordinator(tmp_path,monkeypatch)
    (output/'evaluation-progress.json').write_text(json.dumps(dict(status='COMPLETE',jobs=[])))
    calls=[]
    monkeypatch.setattr(runner.subprocess,'run',lambda command,**kwargs:calls.append(command))
    runner.render_gifs(output,stride=3)
    assert len(calls)==1 and calls[0][1].endswith('render_sac_evaluation.py')
    assert '--stride' in calls[0] and '3' in calls[0]
    assert 'evaluate_sac' not in ' '.join(calls[0])
    assert json.loads((output/'evaluation-progress.json').read_text())['media_status']=='COMPLETE'


def test_read_only_monitor_follows_gif_stage_after_evaluation(tmp_path,monkeypatch):
    output,_=coordinator(tmp_path,monkeypatch)
    (output/'evaluation-progress.json').write_text(json.dumps(dict(status='COMPLETE',jobs=[])))
    state=dict(scope=exporter.SCOPE,status='COMPLETE',title='GIF 생성',unit='프레임',job_unit='영상',
        completed_jobs=18,total_jobs=18,completed_episodes=100,total_episodes=100,progress_fraction=1.,
        current_job='Rule/SAC7',current_job_completed_episodes=2,current_job_total_episodes=2,
        current_phase='웹 등록 완료',elapsed_seconds=10,remaining_seconds=0)
    (output/'gif-progress.json').write_text(json.dumps(state))
    value=progress.display_snapshot(output)
    assert value['title']=='GIF 생성' and value['completed_jobs']==18

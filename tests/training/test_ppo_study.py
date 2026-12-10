"""The sequential runner must not proceed after a partial or altered run."""
import json
import hashlib
from pathlib import Path
import pytest
from scripts.training.run_ppo_study import verified_report
from scripts.training import run_ppo_study as study

@pytest.mark.parametrize('bad',[
    {'status':'FAILED'}, {'inputs_unchanged':False}, {'sources_unchanged':False},
    {'sac_parameters_unchanged':False}, {'latest_checkpoint':None},
])
def test_training_gate_rejects_unverified_results(tmp_path,bad):
    report=dict(status='TRAINING_BUDGET_COMPLETE',inputs_unchanged=True,sources_unchanged=True,
                sac_parameters_unchanged=True,latest_checkpoint='checkpoint')
    report.update(bad)
    path=tmp_path/'report.json';path.write_text(json.dumps(report))
    with pytest.raises(ValueError): verified_report(path,'TRAINING_BUDGET_COMPLETE')

def test_verified_completion_does_not_imply_performance_qualification(tmp_path):
    report=dict(status='COMPLETE',inputs_unchanged=True,sources_unchanged=True,performance_qualified=False)
    path=tmp_path/'report.json';path.write_text(json.dumps(report))
    assert verified_report(path,'COMPLETE')['performance_qualified'] is False

def test_progress_file_disappearance_does_not_abort_child_monitor(monkeypatch):
    calls = iter([FileNotFoundError('report replaced'), {'status':'RUNNING'}])
    def read(_):
        value = next(calls)
        if isinstance(value, Exception): raise value
        return value
    monkeypatch.setattr(study, 'read_json', read)
    assert study.optional_progress('report.json') is None
    assert study.optional_progress('report.json') == {'status':'RUNNING'}

def test_missing_final_report_and_malformed_progress_still_fail(tmp_path):
    with pytest.raises(FileNotFoundError):
        verified_report(tmp_path/'missing', 'COMPLETE')
    bad = tmp_path/'bad';bad.write_text('{')
    with pytest.raises(json.JSONDecodeError): study.optional_progress(bad)

def test_completed_input_mutation_blocks_recovery(tmp_path):
    data = tmp_path/'input';data.write_text('original')
    report = dict(status='COMPLETE',inputs_unchanged=True,sources_unchanged=True,
                  input_sha256={str(data):hashlib.sha256(data.read_bytes()).hexdigest()},source_sha256={})
    path = tmp_path/'report.json';path.write_text(json.dumps(report))
    study.verified_completed_inputs(path,'COMPLETE')
    data.write_text('changed')
    with pytest.raises(ValueError, match='changed'): study.verified_completed_inputs(path,'COMPLETE')

def test_recovery_reuses_training_and_preserves_failed_journal(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study,'repository_root',lambda:tmp_path)
    def save(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path
    training=save(tmp_path/'training.json',{'evaluation_configuration':'evaluation.json'})
    config=save(tmp_path/'evaluation.json',{})
    manifest=save(tmp_path/'manifest.json',{})
    plan=save(tmp_path/'plan.json',{'cases':[{'supplier':'PPO'}]})
    ready=save(tmp_path/'ready.json',{'status':'READY_FOR_LIMITED_TRAINING'})
    output=tmp_path/'study'
    journal=save(output/'progress.json',dict(status='FAILED',phase='training',
        input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [training,config,manifest,plan]},
        readiness=dict(path=str(ready),sha256=hashlib.sha256(ready.read_bytes()).hexdigest())))
    original=journal.read_bytes()
    common=dict(inputs_unchanged=True,sources_unchanged=True,input_sha256={},source_sha256={})
    save(tmp_path/'study_before_run/report.json',dict(status='COMPLETE',**common))
    save(tmp_path/'study_training_run/report.json',dict(status='TRAINING_BUDGET_COMPLETE',
        sac_parameters_unchanged=True,latest_checkpoint=str(tmp_path/'checkpoint'),**common))
    commands=[]
    class CompletedChild:
        pid=123;returncode=0
        def __init__(self,args,**kwargs):
            commands.append(args)
            if 'scripts/evaluation/evaluate_ppo_sac.py' in args:
                save(tmp_path/'study_after_run/report.json',dict(status='COMPLETE',**common))
            if 'scripts/diagnostics/compare_ppo_sac_reports.py' in args:
                save(tmp_path/'study_comparison_run/report.json',dict(by_supplier={},comparable=True,reasons=[]))
        def poll(self):return 0
    monkeypatch.setattr(study.subprocess,'Popen',CompletedChild)
    study.main(['--training-configuration',str(training),'--evaluation-manifest',str(manifest),
        '--diagnostic-plan',str(plan),'--readiness',str(ready),'--output',str(output),'--continue-after-training'])
    assert journal.read_bytes()==original
    assert len(commands)==5
    assert not any('scripts/training/train_ppo_sac.py' in c for c in commands)
    assert str(tmp_path/'checkpoint/evaluation.json') in commands[0]
    result=json.loads((output/'recovery-progress.json').read_text())
    assert result['status']=='COMPLETE' and result['new_training_updates']==0

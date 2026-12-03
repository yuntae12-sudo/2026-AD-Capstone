import hashlib
import json
from pathlib import Path
import pytest

from scripts.training import train_sac_hybrid_pilot as runner


def fixture(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[2]
    config=json.loads((root/'configs/experiments/sac_hybrid_pilot_v1.json').read_text())
    source=tmp_path/'outputs/source';source.mkdir(parents=True)
    weights=source/'online-learner.msgpack';weights.write_bytes(b'plan-only-fixture')
    (source/'report.json').write_text(json.dumps(dict(status='COMPLETE',updates=10000,
        arms={'online':dict(learner_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())})))
    (tmp_path/'manifest.json').write_text('{}')
    (tmp_path/'selector.json').write_text(json.dumps(dict(total_candidates=7,reward_ttc_threshold_s=3.,road_margin_m=.1,collision_margin_m=.3)))
    config.update(actor_source='outputs/source',manifest='manifest.json',selector_configuration='selector.json')
    path=tmp_path/'pilot.json';path.write_text(json.dumps(config))
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    return path,tmp_path/'outputs/planned',config


def test_plan_keeps_fresh_replay_and_full_contract_warmup(tmp_path,monkeypatch):
    path,output,_=fixture(tmp_path,monkeypatch)
    plan=runner.build_plan(path,output)
    assert plan['inherited_actor_updates']==10000 and plan['fresh_critic_updates']==0
    assert plan['fresh_replay_size']==0 and plan['new_valid_transitions']==6000
    assert plan['new_sac_updates']==1000 and not plan['evaluation_jobs_auto_started']
    assert len(plan['evaluation_jobs'])==14
    assert not output.exists()


def test_production_plan_cannot_silently_use_smoke_warmup(tmp_path,monkeypatch):
    path,output,config=fixture(tmp_path,monkeypatch)
    config['warmup_transitions']=32;path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='unsupported pilot protocol'):
        runner.build_plan(path,output)


def test_status_does_not_show_a_dead_pid_as_live(tmp_path,capsys):
    (tmp_path/'report.json').write_text(json.dumps(dict(status='RUNNING',pid=999999999,
        process_start_ticks='0',mode='HYBRID_SAC_PILOT',warmup_target=5000,update_target=1000,
        warmup_collected=2500,updates=0)))
    runner.status(tmp_path)
    text=capsys.readouterr().out
    assert 'PROCESS_NOT_RUNNING' in text and '50.0%' in text

import hashlib
import json
from functools import partial
from http.server import ThreadingHTTPServer
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from scripts.diagnostics import sac_five_behavior_composition as stats
from scripts.web.serve_sac_dashboard import Handler


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def lines(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def fixture(tmp_path):
    repo=tmp_path
    root=repo/'outputs/run';root.mkdir(parents=True)
    config=repo/'env.json';write(config,{'stop_position_tolerance_m':1})
    code=repo/'source.py';code.write_text('original')
    report=dict(mode='JOINT_TRAINING',status='RUNNING',versions={
        'runner':'five_behavior_joint_v1', 'source_sha256':{'source.py':hashlib.sha256(code.read_bytes()).hexdigest()},
        'environment_sha256':hashlib.sha256(config.read_bytes()).hexdigest()},
        collected_by_mode={'KEEP':1,'STOP':2,'FOLLOW':1})
    write(root/'report.json',report)
    write(root/'plan.json',{'configuration':{'environment_configuration':'env.json'}})
    ticks=[];decisions=[]
    for i,(mode,stage,source,speed) in enumerate([
        ('KEEP','EXECUTING','NEW',2),('STOP','EXECUTING','EMERGENCY',0),
        ('STOP','HOLD','NEW',0),('STOP','EXECUTING','HOLD',0),('FOLLOW','EXECUTING','NEW',1)]):
        t=dict(episode_uid='a',scene_id='scene-1',start_frame=0,initial_mode='KEEP',tick=i,
            command={'command_id':1 if mode=='KEEP' else 2 if mode=='STOP' else 3,
                'draft':{'maneuver':mode,'target_pose_world':{'valid':mode=='STOP','value':[10,0,0]}}},
            speed_mps=speed,stage=stage,source=source,accepted=i!=1,check_reason='OK' if i!=1 else 'KINEMATIC_LIMIT',
            sample_valid=True,flags=[],maneuver_completed=i in (2,3),stop_resumed=i==3,
            terminal_reason='RECORD_END' if i==4 else None,
            ego_after_world_xy_m=[0 if i<2 else 10,0],ego_after_yaw_rad=0)
        ticks.append(t)
        if i!=3:
            decisions.append({k:t[k] for k in ('episode_uid','scene_id','start_frame','initial_mode','tick')}|
                dict(transition_inserted=True,delta_ticks=2 if i==2 else 1,
                    selection=dict(anchor_world_xy=[0,0],anchor_yaw=0,selected_offset_m=None if i==1 else 0,
                                   policy_action_changed=i==1)))
    episode=dict(episode_uid='a',scene_id='scene-1',start_frame=0,initial_mode='KEEP',physical_ticks=5,
        terminal_reason='RECORD_END',invalid_ticks=0,stop_restarted_commands=1,stop_waiting_at_end=False)
    lines(root/'ticks.jsonl',ticks);lines(root/'decisions.jsonl',decisions);lines(root/'episodes.jsonl',[episode])
    return repo,root,ticks,decisions,episode


def test_actual_commands_hold_and_denominators(tmp_path):
    repo,root,*_=fixture(tmp_path);result=stats.snapshot(root,repo)
    assert result['ticks']==5 and result['local_transitions']==4
    stop=result['by_mode']['STOP']
    assert stop['ticks']==3 and stop['decisions']==2 and stop['transitions']==2
    assert stop['completed_commands']==1 and stop['commands_observed']==1
    assert stop['rejected_decisions']==1 and stop['all_candidates_failed']==1
    assert result['stop']==dict(hold=2,goal_ahead=1,at_goal_pending=0,outside_goal_other=0,unknown=0)
    assert result['stop_released_commands']==result['stop_restarted_commands']==1
    assert result['actual_mode_switches']=={'KEEP → STOP':1,'STOP → FOLLOW':1}
    assert result['outcomes_by_initial_mode']['STOP']['episodes']==0
    assert result['outcomes_by_initial_mode']['KEEP']['episodes']==1


def test_repeat_scene_is_not_new_scene_and_active_episode_not_closed(tmp_path):
    repo,root,ticks,decisions,_=fixture(tmp_path)
    t=dict(ticks[0],episode_uid='b');d=dict(decisions[0],episode_uid='b')
    with (root/'ticks.jsonl').open('a') as f:f.write(json.dumps(t)+'\n')
    with (root/'decisions.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
    r=stats.snapshot(root,repo);k=r['by_mode']['KEEP']
    assert (k['unique_scenes'],k['episode_visits'],k['repeated_visits'],k['top_scene_share'])==(1,2,1,1.)
    assert r['completed_episodes']==1 and r['active_episodes']==1


def test_partial_append_and_repeated_poll_never_double_count(tmp_path):
    repo,root,ticks,decisions,_=fixture(tmp_path);initial=stats.snapshot(root,repo)
    extra=json.dumps(dict(ticks[0],episode_uid='b'))
    path=root/'ticks.jsonl'
    with path.open('a') as f:f.write(extra[:30])
    assert stats.snapshot(root,repo)['local_transitions']==initial['local_transitions']
    with path.open('a') as f:f.write(extra[30:]+'\n')
    r=stats.snapshot(root,repo)
    assert r['ticks']==6 and r['alignment']['ticks_awaiting_decision']==1
    with (root/'decisions.jsonl').open('a') as f:f.write(json.dumps(dict(decisions[0],episode_uid='b'))+'\n')
    assert stats.snapshot(root,repo)['local_transitions']==5
    assert stats.snapshot(root,repo)['local_transitions']==5


def test_post_step_fallback_uses_next_anchor_not_current_anchor(tmp_path):
    repo,root,ticks,decisions,_=fixture(tmp_path)
    ticks[1].pop('ego_after_world_xy_m');ticks[1].pop('ego_after_yaw_rad')
    decisions[1]['selection']['anchor_world_xy']=[10,0]  # PRE pose would incorrectly imply reached goal
    decisions[2]['selection']['anchor_world_xy']=[0,0]   # next tick PRE is previous POST
    lines(root/'ticks.jsonl',ticks);lines(root/'decisions.jsonl',decisions)
    r=stats.snapshot(root,repo)
    assert r['stop']['goal_ahead']==1
    assert r['stop_position_evidence']['next_tick_pre_step_anchor']==1
    ticks[4]['command']=ticks[1]['command'];ticks[4]['speed_mps']=0;ticks[4].pop('ego_after_world_xy_m')
    lines(root/'ticks.jsonl',ticks)
    assert stats.snapshot(root,repo)['stop']['unknown']==1


def test_invalid_ticks_and_missing_modes_remain_separate(tmp_path):
    repo,root,ticks,_,_=fixture(tmp_path);ticks[1]['sample_valid']=False
    lines(root/'ticks.jsonl',ticks)
    r=stats.snapshot(root,repo)
    assert r['by_mode']['STOP']['invalid_ticks']==1 and r['stop']['goal_ahead']==0
    assert r['by_mode']['MERGE']['stationary_rate'] is None
    assert r['by_mode']['MERGE']['rejection_rate'] is None


def test_resume_is_local_scope_and_code_config_changes_are_explicit(tmp_path):
    repo,root,*_=fixture(tmp_path)
    report=json.loads((root/'report.json').read_text());report['resumed_from']='previous/checkpoint'
    report['collected_by_mode']['KEEP']=1001;write(root/'report.json',report)
    (repo/'source.py').write_text('changed')
    r=stats.snapshot(root,repo)
    assert r['local_transitions']==4 and r['alignment']['local_minus_report']['KEEP']==-1000
    assert r['compatibility']['status']=='MISMATCH' and r['compatibility']['changed']==['source.py']
    write(repo/'env.json',{'stop_position_tolerance_m':100})
    r=stats.snapshot(root,repo)
    assert r['stop_goal_tolerance_m'] is None and r['stop']['unknown']==1


@pytest.mark.parametrize('change',['duplicate','cross_scene','missing_tick','corrupt_line','outside_file'])
def test_inconsistent_evidence_is_rejected(tmp_path,change):
    repo,root,ticks,decisions,_=fixture(tmp_path)
    if change=='duplicate':ticks.append(ticks[0])
    if change=='cross_scene':ticks[1]['scene_id']='wrong'
    if change=='missing_tick':ticks.pop(1)
    lines(root/'ticks.jsonl',ticks)
    if change=='corrupt_line':
        with (root/'ticks.jsonl').open('a') as f:f.write('{bad}\n')
    if change=='outside_file':
        (root/'ticks.jsonl').unlink();(repo/'secret').write_text('secret')
        (root/'ticks.jsonl').symlink_to(repo/'secret')
    with pytest.raises(ValueError):stats.snapshot(root,repo)


def test_log_truncation_resets_cache_and_no_cross_run_leak(tmp_path):
    repo,root,ticks,decisions,_=fixture(tmp_path);stats.snapshot(root,repo)
    lines(root/'episodes.jsonl',[]);lines(root/'ticks.jsonl',ticks[:1]);lines(root/'decisions.jsonl',decisions[:1])
    assert stats.snapshot(root,repo)['local_transitions']==1
    assert stats.snapshot(root,repo)['by_mode']['STOP']['transitions']==0


def test_collection_http_endpoint_is_read_only_and_rejects_traversal(tmp_path,monkeypatch):
    repo,root,*_=fixture(tmp_path)
    original=stats.snapshot
    monkeypatch.setattr(stats,'snapshot',lambda p:original(p,repo))
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,outputs=root.parent))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    before={p.name:p.stat().st_mtime_ns for p in root.iterdir()}
    try:
        base=f'http://127.0.0.1:{server.server_port}'
        r=json.load(urlopen(base+'/api/collection?id=run'))
        assert r['local_transitions']==4 and r['by_mode']['STOP']['transitions']==2
        with pytest.raises(HTTPError):urlopen(base+'/api/collection?id=../secret')
        assert before=={p.name:p.stat().st_mtime_ns for p in root.iterdir()}
    finally:
        server.shutdown();server.server_close();thread.join()

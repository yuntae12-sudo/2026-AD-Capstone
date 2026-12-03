import json
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from scripts.web.serve_sac_dashboard import Handler
from autonav.scenarios.vendor.waymo_open_dataset.protos import scenario_pb2
from autonav.visualization import five_behavior_trace as trace


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    root=tmp_path/'run'; root.mkdir()
    uid='episode-1'
    proto=scenario_pb2.Scenario(scenario_id='scene-a',sdc_track_index=0,current_time_index=0)
    proto.timestamps_seconds.extend([i*.1 for i in range(6)])
    for actor in [1,2]:
        track=proto.tracks.add(id=actor,object_type=1)
        for i in range(6):
            track.states.add(center_x=(100+i if actor==1 else 10+i),center_y=200 if actor==1 else 0,heading=0,
                velocity_x=1,velocity_y=0,length=4,width=2,valid=True)
    lane=proto.map_features.add(id=8).lane
    for x in range(0,20): lane.polyline.add(x=x,y=0)
    raw=proto.SerializeToString();raw_sha=trace.digest(raw)
    folder=tmp_path/'manifest';folder.mkdir();(folder/'scene.pb').write_bytes(raw)
    manifest={'rows':[dict(scene_id='scene-a',start_frame=1,mode='KEEP',split='train',raw_sha256=raw_sha,cached_proto='scene.pb')]}
    write(folder/'manifest.json',manifest)
    write(root/'plan.json',dict(manifest=str(folder/'manifest.json')))
    write(root/'report.json',dict(mode='JOINT_TRAINING',status='RUNNING',pid=999999999,
        versions=dict(runner='five_behavior_joint_v1',manifest_sha256=trace.digest((folder/'manifest.json').read_bytes()))))
    episode=dict(scene_id='scene-a',start_frame=1,initial_mode='KEEP',episode_uid=uid,raw_sha256=raw_sha,
        ticks_by_mode={'KEEP':1,'STOP':3},physical_ticks=4,policy_decisions=3,terminal_reason='RECORD_END',
        rejected_proposals=0,completed_commands={},stop_restarted_commands=0)
    (root/'episodes.jsonl').write_text(json.dumps(episode)+'\n')
    ticks=[];decisions=[]
    for tick in range(4):
        mode='KEEP' if tick==0 else 'STOP'
        ticks.append(dict(episode_uid=uid,scene_id='scene-a',start_frame=1,initial_mode='KEEP',tick=tick,
            command={'command_id':1,'draft':dict(maneuver=mode,source_lane_id=8,target_lane_id={'valid':True,'value':8},
                target_pose_world={'valid':mode=='STOP','value':[10,0,0]},target_agent_id={'valid':False,'value':None},direction='AUTO')},
            source='HOLD' if tick==2 else 'NEW',accepted=True,check_reason='OK',speed_mps=0,
            stage='HOLD' if tick==2 else 'EXECUTING',reward_training=0,maneuver_completed=False,
            stop_resumed=False,terminal_reason='RECORD_END' if tick==3 else None,flags=[],
            check_diagnostics=dict(valid=True,reason='OK',first_failure=None,sweep_diagnostics=None),
            ego_after_world_xy_m=[tick+.1,0],ego_after_yaw_rad=0,ego_after_length_m=4.5,ego_after_width_m=2.,
            stop_goal_distance_m=10-tick,
            collision_contacts=([dict(actor_id=2,relative_longitudinal_m=-1.2,
                relative_lateral_m=.1,relative_longitudinal_velocity_mps=3.4,center_side='BEHIND',
                actor_position_world_xy_m=[2.8,0],actor_yaw_rad=0,actor_length_m=4.,actor_width_m=2.)]
                if tick==3 else [])))
        if tick==2: continue
        checks=[dict(offset_m=0.,valid=True,reason='OK',violations=[],
            first_failure=None,sweep_diagnostics=None)]
        candidate=[dict(offset_m=i*.2,xy_world=[[tick+1,0],[tick+2,0]]) for i in range(7)]
        decisions.append(dict(episode_uid=uid,scene_id='scene-a',start_frame=1,initial_mode='KEEP',tick=tick,
            submitted_xy=[[tick+1,0],[tick+2,0]],transition_inserted=True,delta_ticks=1,
            selection=dict(anchor_world_xy=[tick,0],anchor_yaw=0,anchor_velocity_world=[1,0],
                selected_offset_m=0.,checks=checks,center_reference={'source':'SAC_MEAN'},
                original_sac_xy=[[tick+1,0],[tick+2,0]],proposal_candidates=candidate)))
    for name,values in [('ticks',ticks),('decisions',decisions)]:
        (root/(name+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in values))
    return root,uid


def test_logged_ego_not_original_sdc_and_pre_post_time_are_separate(tmp_path):
    root,uid=fixture(tmp_path); result=trace.build(root,uid)
    f=result['frames'][0]
    assert f['raw_frame']==1 and f['ego']['xy']==[0,0]
    assert f['actors'][0]['id']==2 and f['actors'][0]['xy']==[11,0]
    assert f['ego']['speed']==1 and f['result']['speed_mps']==0
    assert f['ego_after']['xy']==[.1,0] and f['ego_after']['source']=='LOGGED_POST_STEP_STATE'
    assert f['result']['check_diagnostics']['reason']=='OK'
    assert result['scope']=='RECORDED_COLLECTION_NOT_VALIDATION'


def test_forced_hold_uses_saved_current_pose_with_explicit_episode_identity(tmp_path):
    root,uid=fixture(tmp_path)
    write(root/'report.json',dict(trace.read_json(root/'report.json'),context_trace=True))
    record=dict(episode_uid=uid,scene_id='scene-a',start_frame=1,initial_mode='KEEP',tick=2,frame=3,
                command=dict(command_id=1),ego=dict(position=[2,0],yaw=0,length=4,width=2,velocity=[0,0]))
    (root/'context.jsonl').write_text(json.dumps(record)+'\n')
    f=trace.build(root,uid)['frames'][2]
    assert f['decision'] is None and f['ego']['xy']==[2,0]
    assert f['ego']['source']=='LOGGED_PRE_STEP_CONTEXT'
    record['episode_uid']='different-episode';(root/'context.jsonl').write_text(json.dumps(record)+'\n')
    assert trace.build(root,uid)['frames'][2]['ego'] is None


def test_hold_context_wrong_time_is_rejected(tmp_path):
    root,uid=fixture(tmp_path)
    write(root/'report.json',dict(trace.read_json(root/'report.json'),context_trace=True))
    record=dict(episode_uid=uid,scene_id='scene-a',start_frame=1,initial_mode='KEEP',tick=2,frame=4,command=dict(command_id=1))
    (root/'context.jsonl').write_text(json.dumps(record)+'\n')
    with pytest.raises(ValueError,match='time/command'):trace.build(root,uid)


def test_short_drive_is_not_labeled_as_training_collection_or_validation(tmp_path):
    root,uid=fixture(tmp_path)
    report=trace.read_json(root/'report.json')
    write(root/'report.json',dict(report,scope='SHORT_DRIVE_DIAGNOSTIC'))
    assert trace.build(root,uid)['scope']=='RECORDED_SHORT_DRIVE_DIAGNOSTIC'


def test_fixed_policy_comparison_is_not_labeled_as_training(tmp_path):
    root,uid=fixture(tmp_path)
    report=trace.read_json(root/'report.json')
    write(root/'report.json',dict(report,scope='FIVE_BEHAVIOR_POLICY_COMPARISON'))
    assert trace.build(root,uid)['scope']=='RECORDED_POLICY_COMPARISON'


def evaluation_fixture(tmp_path):
    root,uid=fixture(tmp_path)
    manifest=tmp_path/'manifest/manifest.json'
    data=json.loads(manifest.read_text());data['rows'][0]['split']='validation';write(manifest,data)
    parent=json.loads((root/'report.json').read_text())
    parent['versions']['manifest_sha256']=trace.digest(manifest.read_bytes());write(root/'report.json',parent)
    source='validation-update-0001000';folder=root/source;folder.mkdir()
    episode=json.loads((root/'episodes.jsonl').read_text())
    report=dict(scope='DEVELOPMENT_VALIDATION',status='COMPLETE',deterministic=True,updates=1000,
                checkpoint=str(root/'checkpoints/final'),versions=parent['versions'],episodes=[episode])
    write(folder/'report.json',report)
    for name in ('ticks.jsonl','decisions.jsonl'):(folder/name).write_bytes((root/name).read_bytes())
    return root,uid,source


def test_fixed_evaluation_is_read_without_collection_plan_or_episode_files(tmp_path):
    root,uid,source=evaluation_fixture(tmp_path)
    (root/'episodes.jsonl').unlink()
    result=trace.cached_build(root,uid,source)
    assert result['scope']=='RECORDED_DEVELOPMENT_VALIDATION'
    assert result['source']==source and result['updates']==1000
    assert result['checkpoint']==str(root/'checkpoints/final')
    assert result['frames'][0]['ego']['xy']==[0,0]
    assert trace.index(root,source)['episodes'][0]['uid']==uid
    assert trace.sources(root)[0]['id']==source


@pytest.mark.parametrize('change',['versions','scope','updates','incomplete','train','escape'])
def test_evaluation_identity_and_split_are_enforced(tmp_path,change):
    root,uid,source=evaluation_fixture(tmp_path)
    path=root/source/'report.json';report=json.loads(path.read_text())
    if change=='versions': report['versions']['runner']='another'
    if change=='scope': report['scope']='RECORDED_COLLECTION_NOT_VALIDATION'
    if change=='updates': report['updates']=620
    if change=='incomplete': report['status']='RUNNING'
    if change=='escape': source='../'+source
    if change=='train':
        manifest=tmp_path/'manifest/manifest.json';value=json.loads(manifest.read_text());value['rows'][0]['split']='train';write(manifest,value)
        report['versions']['manifest_sha256']=trace.digest(manifest.read_bytes())
        parent=json.loads((root/'report.json').read_text());parent['versions']=report['versions'];write(root/'report.json',parent)
    write(path,report)
    with pytest.raises(ValueError):trace.build(root,uid,source)


def test_hold_and_terminal_pose_are_not_invented(tmp_path):
    root,uid=fixture(tmp_path); result=trace.build(root,uid)
    assert result['frames'][2]['ego'] is None and result['frames'][2]['decision'] is None
    assert len(result['frames'])==4 and result['frames'][-1]['ego']['xy']==[3,0]
    assert result['summary']['contiguous_recorded_distance_m']==1
    assert result['summary']['final_target_distance_m']==7


def test_unchecked_candidates_remain_unknown_and_stop_is_actual_command(tmp_path):
    root,uid=fixture(tmp_path); result=trace.build(root,uid)
    assert result['frames'][0]['decision']['candidates'][0]['check']['valid']
    assert all(c['check'] is None for c in result['frames'][0]['decision']['candidates'][1:])
    assert result['summary']['by_mode']['STOP']['ticks']==3
    assert trace.index(root)['episodes'][0]['modes']==['KEEP','STOP']


def test_post_step_collision_contact_and_check_diagnostics_are_preserved(tmp_path):
    root,uid=fixture(tmp_path); result=trace.build(root,uid)
    f=result['frames'][-1]
    assert f['ego_after']['xy']==[3.1,0]
    assert f['result']['collision_contacts'][0]['actor_id']==2
    assert f['result']['collision_contacts'][0]['center_side']=='BEHIND'
    assert f['result']['stop_goal_distance_m']==7


def test_partial_appends_ignore_only_unfinished_line_and_exclude_active_episode(tmp_path):
    root,uid=fixture(tmp_path)
    for name in ['episodes','ticks','decisions']:
        with (root/(name+'.jsonl')).open('a') as f:f.write('{"episode_uid":"active')
    assert len(trace.index(root)['episodes'])==1
    assert len(trace.build(root,uid)['frames'])==4
    with pytest.raises(ValueError,match='completed'):trace.build(root,'active')


@pytest.mark.parametrize('change',['raw','manifest','duplicate_tick','missing_tick','cross_scene','bad_complete_json','decision_outside'])
def test_corrupt_or_mixed_evidence_rejected(tmp_path,change):
    root,uid=fixture(tmp_path)
    if change=='decision_outside':
        path=root/'decisions.jsonl';values=[json.loads(v) for v in path.read_text().splitlines()]
        values[-1]['tick']=99;path.write_text(''.join(json.dumps(v)+'\n' for v in values))
        with pytest.raises(ValueError,match='out-of-range'):trace.build(root,uid)
        return
    if change in ('raw','manifest'):
        name='scene.pb' if change=='raw' else 'manifest.json'
        with (tmp_path/'manifest'/name).open('ab') as f:f.write(b' ')
    else:
        path=root/'ticks.jsonl';values=path.read_text().splitlines()
        if change=='duplicate_tick':values.append(values[0])
        if change=='missing_tick':values.pop()
        if change=='cross_scene':values[0]=values[0].replace('scene-a','scene-other')
        if change=='bad_complete_json':values.append('{"episode_uid":"episode-1",bad}')
        path.write_text('\n'.join(values)+'\n')
    with pytest.raises(ValueError):trace.build(root,uid)


def test_cached_episode_does_not_survive_log_rewrite(tmp_path):
    root,uid=fixture(tmp_path); trace.cached_build(root,uid)
    path=root/'ticks.jsonl';path.write_text(path.read_text().replace('scene-a','different'))
    with pytest.raises(ValueError):trace.cached_build(root,uid)


def test_private_inputs_and_test_split_are_not_opened(tmp_path):
    root,uid=fixture(tmp_path)
    (root/'plan.json').write_text(json.dumps({'manifest':'/etc/passwd'}))
    with pytest.raises(ValueError,match='outside'):trace.build(root,uid)


def test_smoke_update_boundary_is_explicit_inference_with_source_hash(tmp_path):
    root,uid=fixture(tmp_path)
    runner=Path(trace.__file__).resolve().parents[1]/'training/sac/five_behavior_runner.py'
    report=dict(mode='INTEGRATION_SMOKE_ONLY',status='COMPLETE',updates=1,
        versions={'source_sha256':{'src/autonav/training/sac/five_behavior_runner.py':trace.digest(runner.read_bytes())}})
    ticks=[]; decisions=[]
    for tick,mode in enumerate(trace.MODES):
        ticks.append(dict(episode_uid=uid,tick=tick,command={'draft':{'maneuver':mode}}))
        decisions.append(dict(episode_uid=uid,tick=tick,transition_inserted=True,delta_ticks=1))
    for name,values in [('ticks',ticks),('decisions',decisions)]:
        (root/(name+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in values))
    value=trace.smoke_update_boundary(root,report)
    assert value['after_tick']==4 and value['transition_ordinal']==5
    assert value['counts']=={m:1 for m in trace.MODES}
    assert value['evidence'].startswith('inferred_')
    report['versions']['source_sha256']['src/autonav/training/sac/five_behavior_runner.py']='different'
    assert trace.smoke_update_boundary(root,report) is None


def test_independent_test_manifest_is_rejected(tmp_path):
    root,uid=fixture(tmp_path)
    path=tmp_path/'manifest/manifest.json';value=json.loads(path.read_text());value['rows'][0]['split']='test';write(path,value)
    report=json.loads((root/'report.json').read_text());report['versions']['manifest_sha256']=trace.digest(path.read_bytes());write(root/'report.json',report)
    with pytest.raises(ValueError,match='unopened test'):trace.build(root,uid)


def test_http_reads_completed_trace_and_rejects_unknown_or_traversal(tmp_path):
    root,uid=fixture(tmp_path)
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,outputs=tmp_path))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        assert json.load(urlopen(base+'/api/trace-index?id=run'))['completed_episodes']==1
        value=json.load(urlopen(base+'/api/trace?id=run&episode='+uid))
        assert value['frames'][0]['ego']['xy']==[0,0]
        for suffix in ['id=run&episode=../../secret','id=../secret&episode='+uid]:
            with pytest.raises(HTTPError) as e:urlopen(base+'/api/trace?'+suffix)
            assert e.value.code==400
    finally:server.shutdown();server.server_close();thread.join()

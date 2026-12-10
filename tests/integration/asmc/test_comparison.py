import json

from autonav.evaluation.asmc_comparison import compare


def test_favorable_metrics_do_not_qualify_an_incomplete_native_baseline(tmp_path):
    common=dict(scene_id='one',start_frame=5,raw_sha256='fixture',episode_finished=True)
    ppo=tmp_path/'ppo';asmc=tmp_path/'asmc';ppo.mkdir();asmc.mkdir()
    (ppo/'report.json').write_text(json.dumps(dict(status='COMPLETE',seed=0,
        episodes=[common|dict(outcome='ROUTE_GOAL',counts={'ticks':3})])))
    (ppo/'ticks.jsonl').write_text(json.dumps(dict(scene_id='one',start_frame=5,flags=[]))+'\n')
    (asmc/'report.json').write_text(json.dumps(dict(scope='NATIVE_ASMC_PD_DEVELOPMENT_DIAGNOSTIC',
        status='COMPLETE',seed=0,baseline_qualified=False,
        episodes=[common|dict(status='COMPLETE',outcome='COLLISION',ticks=2,events={'COLLISION':1},
            adaptation={'blockers':['UNMAPPED_MISSION']})])))
    result=compare(ppo/'report.json',asmc/'report.json',tmp_path/'comparison')
    assert result['paired_conditions']==1 and result['unique_scenes']==1
    assert result['summary']['ppo']['goal']==1 and result['summary']['asmc']['collision']==1
    assert result['status']=='DESCRIPTIVE_ONLY' and not result['comparable']
    assert 'UNMAPPED_MISSION' in result['reasons']


def test_shared_world_audit_detects_controller_version_and_provenance_changes(tmp_path):
    import hashlib
    from autonav.evaluation.asmc_comparison import shared_world_audit
    source='src/autonav/control/pd.py'
    config='configs/environment/five_behavior_development.json'
    files={str(tmp_path/source):'controller-a', str(tmp_path/config):'environment-a'}
    packages={name:'fixture' for name in ('jax','jaxlib','numpy','scipy','tensorflow','shapely')}
    ppo=dict(source_sha256={source:'controller-a'}, input_sha256={str(tmp_path/config):'environment-a'},
             configuration={'environment_configuration':config}, packages=packages,
             inputs_unchanged=True,sources_unchanged=True)
    asmc=dict(packages=packages,execution_inputs_unchanged=True)
    path=tmp_path/'execution-inputs.json'
    def save():
        path.write_text(json.dumps({'files':files}))
        asmc['execution_inputs_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    save()
    assert shared_world_audit(ppo,asmc,tmp_path)['matched']
    files[str(tmp_path/source)]='controller-b'
    save()
    result=shared_world_audit(ppo,asmc,tmp_path)
    assert not result['matched'] and result['changed']==[source]
    path.write_text('{}')
    assert shared_world_audit(ppo,asmc,tmp_path)['reason']=='NATIVE_EXECUTION_PROVENANCE_UNVERIFIED'


def test_native_merge_input_evidence_does_not_require_or_claim_driving_success(tmp_path):
    from autonav.evaluation.asmc_comparison import native_execution_coverage
    report={'episodes':[{'adaptation':{'merge_zones':[{'source_link':'277','target_lanes':['lane:278']} ]}}]}
    row=dict(condition=0,command={'maneuver':2,'source_link':277},
        feedback={'command_accepted':True,'plan_valid':False,'execution_state':5},native_failure=2,
        common_route_id='source:to:278',
        traffic_experiment={'selected_actor_id':11,'selection_command':'MERGE','target_lane_ids':[278,284]})
    path=tmp_path/'ticks.jsonl';path.write_text(json.dumps(row)+'\n')
    observed=native_execution_coverage(report,tmp_path)
    assert observed['mapped_merge_inputs'] and observed['mapped_reactive_merge_rear']
    assert 'successful merge' in observed['interpretation']
    row['traffic_experiment']['target_lane_ids']=[284]
    path.write_text(json.dumps(row)+'\n')
    assert not native_execution_coverage(report,tmp_path)['mapped_reactive_merge_rear']
    row['feedback']['execution_state']=2
    row['common_route_id']='source'
    path.write_text(json.dumps(row)+'\n')
    waiting=native_execution_coverage(report,tmp_path)
    assert waiting['accepted_merge_ticks']==waiting['preparing_merge_ticks']==1
    assert waiting['active_merge_ticks']==waiting['merge_mapping_mismatches']==0
    assert not waiting['mapped_merge_inputs'] and not waiting['mapped_reactive_merge_rear']

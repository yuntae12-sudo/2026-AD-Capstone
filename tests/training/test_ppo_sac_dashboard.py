import json

from scripts.web.update_sac_dashboard import ppo_sac_runs


def test_recorded_replay_progress_is_neither_training_nor_adoption(tmp_path):
    from scripts.web.update_sac_dashboard import ppo_failure_replays
    p=tmp_path/'outputs/replay';p.mkdir(parents=True)
    (p/'report.json').write_text(json.dumps(dict(scope='RECORDED_TRAINING_FAILURE_DIAGNOSTIC',
        status='RUNNING',pid=-1,episode_index=130,physical_ticks=23,minimum_sweep_interval_s=.001,
        policy_after_recorded_prefix='initial_greedy',capture_ticks=[178,179],captured_ticks=[178],
        generation_conflicts=1,first_generation_conflict={'tick':179},
        experimental_traffic={'selection_scope':'retain_rears_per_command_lane'},traffic_actor_ids=[1540,1573])))
    row=ppo_failure_replays(tmp_path)[0]
    assert row['status']=='INTERRUPTED_NO_PROCESS'
    assert row['physical_ticks']==23 and row['minimum_sweep_interval_s']==.001
    assert not row['candidate_adopted'] and not row['performance_qualified']
    assert row['policy_after_recorded_prefix']=='initial_greedy'
    assert row['capture_ticks']==[178,179] and row['captured_ticks']==[178]
    assert row['traffic_actor_ids']==[1540,1573]
    assert row['experimental_traffic']['selection_scope']=='retain_rears_per_command_lane'
    assert row['generation_conflicts']==1 and row['first_generation_conflict']['tick']==179


def test_asmc_comparison_is_not_a_superiority_claim(tmp_path):
    from scripts.web.update_sac_dashboard import asmc_comparisons
    path=tmp_path/'outputs/comparison';path.mkdir(parents=True)
    (path/'report.json').write_text(json.dumps(dict(scope='ASMC_PPO_DIAGNOSTIC_COMPARISON',
        status='DESCRIPTIVE_ONLY',paired_conditions=20,unique_scenes=19,
        summary={'ppo':{'collision':0},'asmc':{'collision':6}},reasons=['UNMAPPED_MISSION'])))
    row=asmc_comparisons(tmp_path)[0]
    assert row['summary']['asmc']['collision']==6
    assert row['paired_conditions']==20 and row['unique_scenes']==19
    assert not row['comparable'] and not row['performance_qualified']
    assert row['reasons']==['UNMAPPED_MISSION']


def test_asmc_budget_is_not_episode_completion_or_qualified_baseline(tmp_path):
    from scripts.web.update_sac_dashboard import asmc_pd_runs
    path=tmp_path/'outputs/native';path.mkdir(parents=True)
    value=dict(scope='NATIVE_ASMC_PD_DEVELOPMENT_DIAGNOSTIC',status='RUNNING',pid=-1,
        physical_ticks=20,denominator=dict(selected_conditions=1,unique_scenes=1),
        episodes=[dict(outcome='TICK_BUDGET',episode_finished=False)])
    (path/'report.json').write_text(json.dumps(value))
    row=asmc_pd_runs(tmp_path)[0]
    assert row['status']=='INTERRUPTED_NO_PROCESS' and not row['process_alive']
    assert row['completed_conditions']==1 and row['finished_episodes']==0
    assert not row['baseline_qualified'] and not row['performance_qualified']


def test_nested_saved_failure_diagnostics_do_not_claim_running_or_success(tmp_path):
    from scripts.web.update_sac_dashboard import ppo_saved_diagnostics
    output = tmp_path / 'outputs'
    nested = output / 'diagnostic' / 'replays'
    nested.mkdir(parents=True)
    value = dict(scope='RECORDED_TRAINING_FAILURE_DIAGNOSTIC',status='COMPLETE',
        runs=4,unique_training_scenes=2,rows=[dict(episode_index=130,
        outcomes=['CORRIDOR_VIOLATION','COLLISION'],ticks=[122,129])])
    (nested/'audit.json').write_text(json.dumps(value))
    row = ppo_saved_diagnostics(tmp_path)[0]
    assert row['runs'] == 4 and row['unique_scenes'] == 2
    assert row['rows'][0]['outcomes'][-1] == 'COLLISION'
    assert not row['candidate_adopted'] and not row['independent_test']
    assert row['report_path'] == 'diagnostic/replays/audit.json'
    (nested/'audit.json').write_text(json.dumps(value|{'status':'RUNNING'}))
    assert ppo_saved_diagnostics(tmp_path) == []
    (nested/'audit.json').write_text('{')
    assert ppo_saved_diagnostics(tmp_path) == []


def test_saved_comparison_discovery_exposes_limitations(tmp_path):
    from scripts.web.update_sac_dashboard import ppo_comparisons
    path = tmp_path / 'outputs' / 'comparison'
    path.mkdir(parents=True)
    (path / 'report.json').write_text(json.dumps(dict(scope='PPO_SAC_PAIRED_REPORT_COMPARISON',
        status='DESCRIPTIVE_ONLY', comparable=False, axis='ppo', changed_axis=True,
        paired_conditions=9, unique_scenes=4, reasons=['different:source_sha256'])))
    row = ppo_comparisons(tmp_path)[0]
    assert row['paired_conditions'] == 9 and row['unique_scenes'] == 4
    assert row['reasons'] == ['different:source_sha256'] and not row['comparable']
    assert not row['independent_test'] and not row['performance_qualified']


def test_training_discovery_keeps_budget_end_and_independent_test_unprepared(tmp_path):
    from scripts.web.update_sac_dashboard import ppo_training_runs
    path=tmp_path/'outputs'/'ppo-training';path.mkdir(parents=True)
    report=dict(scope='PPO_TRAINING_FROZEN_SAC',status='TRAINING_BUDGET_COMPLETE',
        configuration={'updates':4},training_updates=4,sac_updates=0,episodes=[],
        denominator={'train_scenes':27,'train_conditions':28,'independent_test_ready':False})
    (path/'report.json').write_text(json.dumps(report))
    run=ppo_training_runs(tmp_path)[0]
    assert run['training_updates']==4 and run['sac_updates']==0
    assert run['status']=='TRAINING_BUDGET_COMPLETE' and not run['performance_qualified']
    assert not run['denominator']['independent_test_ready']
    report['status']='RUNNING';(path/'report.json').write_text(json.dumps(report))
    assert ppo_training_runs(tmp_path)[0]['status']=='INTERRUPTED_NO_PROCESS'
    report.update(status='FAILED',error='DATA_CORRUPTION',discarded_rollout_decisions=700,
                  training_updates=0,latest_checkpoint=None)
    (path/'report.json').write_text(json.dumps(report))
    failed=ppo_training_runs(tmp_path)[0]
    assert failed['status']=='FAILED' and failed['error']=='DATA_CORRUPTION'
    assert failed['discarded_rollout_decisions']==700 and failed['latest_checkpoint'] is None


def test_discovery_partial_progress_and_missing_process_are_separate(tmp_path):
    path = tmp_path / "outputs" / "new-evaluation"
    path.mkdir(parents=True)
    report = dict(scope="FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION", status="RUNNING", pid=-1,
        denominator=dict(selected_conditions=20, unique_scenes=19), physical_ticks=13,
        episodes=[dict(outcome="BUDGET_LIMIT", episode_finished=False, ppo_decisions={"KEEP": 1})],
        current_episode=dict(ticks=3, ppo_decisions={"STOP": 1}))
    (path / "report.json").write_text(json.dumps(report))
    runs = ppo_sac_runs(tmp_path)
    assert len(runs) == 1
    run = runs[0]
    assert run["status"] == "INTERRUPTED_NO_PROCESS" and not run["process_alive"]
    assert run["completed_episodes"] == 1 and run["finished_episodes"] == 0
    assert run["ppo_decisions"] == {"KEEP": 1, "STOP": 1}
    assert not run["performance_qualified"] and run["training_updates"] == 0
    report.update(status="PREPARED_NOT_RUN", episodes=[], current_episode=None)
    (path / "report.json").write_text(json.dumps(report))
    assert ppo_sac_runs(tmp_path)[0]["status"] == "PREPARED_NOT_RUN"


def test_diagnostic_discovery_keeps_forced_and_shadow_counts_distinct(tmp_path):
    path = tmp_path / 'outputs' / 'diagnostic'
    path.mkdir(parents=True)
    report = dict(scope='FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION', status='COMPLETE',
        current_lane_bounds_trial=True,
        diagnostic_plan={'cases': ['fixture']}, forced_actions=True,
        denominator=dict(selected_conditions=1, planned_episodes=2, unique_scenes=1),
        episodes=[dict(outcome='ROUTE_GOAL', episode_finished=True, ppo_decisions={},
                       executed_decisions={'KEEP': 2}, shadow_ppo_predictions={'FOLLOW': 2}),
                  dict(outcome='ROUTE_GOAL', episode_finished=True, ppo_decisions={'FOLLOW': 2},
                       executed_decisions={'FOLLOW': 2}, shadow_ppo_predictions={})])
    (path / 'report.json').write_text(json.dumps(report))
    run = ppo_sac_runs(tmp_path)[0]
    assert run['diagnostic'] and run['forced_actions']
    assert run['current_lane_bounds_trial']
    assert run['denominator']['selected_conditions'] == 1 and run['completed_episodes'] == 2
    assert run['ppo_decisions'] == {'FOLLOW': 2} and run['shadow_ppo_predictions'] == {'FOLLOW': 2}
    assert run['executed_decisions'] == {'KEEP': 2, 'FOLLOW': 2}
    report['current_episode'] = dict(executed_decisions={'KEEP': 1}, shadow_ppo_predictions={'FOLLOW': 1})
    (path / 'report.json').write_text(json.dumps(report))
    live = ppo_sac_runs(tmp_path)[0]
    assert live['shadow_ppo_predictions'] == {'FOLLOW': 3}
    assert live['executed_decisions'] == {'KEEP': 3, 'FOLLOW': 2}


def test_traffic_partition_comparison_is_discovered_without_claiming_adoption(tmp_path):
    from scripts.web.update_sac_dashboard import ppo_saved_diagnostics
    p=tmp_path/'outputs/traffic';p.mkdir(parents=True)
    (p/'regression-comparison.json').write_text(json.dumps(dict(scope='PAIRED_TRAFFIC_SCOPE_DEVELOPMENT_COMPARISON',
        status='COMPLETE',pairs=9,unique_scenes=4,rows=[{'equal_ego_execution':True}]*9,
        aggregate={'single':{'ticks':1040},'multiple':{'ticks':1040}})))
    row=ppo_saved_diagnostics(tmp_path)[0]
    assert row['pairs']==9 and row['unique_scenes']==4 and row['identical_cases']==9
    assert row['aggregate']['multiple']['ticks']==1040
    assert not row['candidate_adopted'] and not row['performance_qualified']

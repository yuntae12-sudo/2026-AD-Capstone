import json

from scripts.web.update_sac_dashboard import ppo_sac_runs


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
        diagnostic_plan={'cases': ['fixture']}, forced_actions=True,
        denominator=dict(selected_conditions=1, planned_episodes=2, unique_scenes=1),
        episodes=[dict(outcome='ROUTE_GOAL', episode_finished=True, ppo_decisions={},
                       executed_decisions={'KEEP': 2}, shadow_ppo_predictions={'FOLLOW': 2}),
                  dict(outcome='ROUTE_GOAL', episode_finished=True, ppo_decisions={'FOLLOW': 2},
                       executed_decisions={'FOLLOW': 2}, shadow_ppo_predictions={})])
    (path / 'report.json').write_text(json.dumps(report))
    run = ppo_sac_runs(tmp_path)[0]
    assert run['diagnostic'] and run['forced_actions']
    assert run['denominator']['selected_conditions'] == 1 and run['completed_episodes'] == 2
    assert run['ppo_decisions'] == {'FOLLOW': 2} and run['shadow_ppo_predictions'] == {'FOLLOW': 2}
    assert run['executed_decisions'] == {'KEEP': 2, 'FOLLOW': 2}
    report['current_episode'] = dict(executed_decisions={'KEEP': 1}, shadow_ppo_predictions={'FOLLOW': 1})
    (path / 'report.json').write_text(json.dumps(report))
    live = ppo_sac_runs(tmp_path)[0]
    assert live['shadow_ppo_predictions'] == {'FOLLOW': 3}
    assert live['executed_decisions'] == {'KEEP': 3, 'FOLLOW': 2}

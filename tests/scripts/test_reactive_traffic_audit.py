"""Completed collection budgets remain partial episodes and retain violations."""
import json
from scripts.diagnostics.analyze_reactive_traffic import audit_run

def test_collection_budget_keeps_physical_violations(tmp_path):
    report=dict(status='COLLECTION_BUDGET_COMPLETE',inputs_unchanged=True,sources_unchanged=True,physical_ticks=1,
                current_episode=dict(ticks=1),episodes=[])
    (tmp_path/'report.json').write_text(json.dumps(report))
    actor=dict(selected_actor_id=2,tick=1,valid=True,acceleration_mps2=0.,jerk_mps3=30.,waymax_offroad=False,
               collision_partner_ids=[],unchanged_log_actor_max_position_error_m=0.,deviation_from_log_m=1.,
               displacement_speed_mps=1.,speed_mps=1.)
    row=dict(case_id='episode-0',traffic={'actors':[dict(selected_actor_id=2,state='ACTIVE')]},traffic_state={'actors':[actor]})
    (tmp_path/'ticks.jsonl').write_text(json.dumps(row)+'\n')
    result=audit_run(tmp_path)
    assert result['status']=='COLLECTION_BUDGET_COMPLETE'
    assert result['completed_cases'] is None
    assert result['actors'][0]['jerk_violation_ticks']==[1]

import copy
import json

import pytest

from autonav.evaluation.paired_reports import compare


def test_sweep_override_is_an_explicit_comparison_axis(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';saved_run(a);report=saved_run(b)
    report['minimum_sweep_interval_s']=.001;rewrite(b,report)
    assert 'different:minimum_sweep_interval_s' in compare(a,b)['reasons']
    assert not compare(a,b,axis='generator')['comparable']
    result=compare(a,b,axis='sweep')
    assert result['comparable'] and result['changed_axis']


@pytest.mark.parametrize('option,value,other',[
    ('minimum_sweep_interval_s',.001,.002),('footprint_refinement_trial',True,False)])
def test_execution_options_match_regardless_of_cli_or_config_origin(tmp_path,option,value,other):
    a,b=tmp_path/'a',tmp_path/'b';left=saved_run(a);right=saved_run(b)
    left[option]=right[option]=value
    right['configuration'][option]=value
    rewrite(a,left);rewrite(b,right)
    assert compare(a,b)['comparable']
    right[option]=other;rewrite(b,right)
    assert 'different:'+option in compare(a,b)['reasons']
    right.pop(option);rewrite(b,right)
    assert not compare(a,b)['comparable']


def test_unknown_configuration_difference_is_still_a_confounder(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';saved_run(a);right=saved_run(b)
    right['configuration']['unknown_execution_override']=True;rewrite(b,right)
    assert 'different:configuration' in compare(a,b)['reasons']


def saved_run(path, *, emergency=False, outcome='ROUTE_GOAL', supplier='PPO'):
    path.mkdir()
    row = dict(scene_id='scene', raw_sha256='a' * 64, start_frame=2, group_id='scene', supplier=supplier)
    forced = supplier != 'PPO'
    episode = dict(row, counts={'ticks': 1, 'checker_rejections': int(emergency)},
        outcome=outcome, episode_finished=outcome != 'BUDGET_LIMIT',
        sources={'EMERGENCY' if emergency else 'NEW': 1},
        ppo_decisions={} if forced else {'KEEP': 1}, executed_decisions={'KEEP': 1}, completed_commands={})
    config = dict(scope='FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION', training_permitted=False,
        environment_configuration='environment.json', selector_configuration='selector.json',
        sac_migration='migration.json', ppo_specification='identity.json')
    fingerprints = {'/repo/' + p: 'b' * 64 for p in config.values() if isinstance(p, str) and p.endswith('.json')}
    fingerprints.update({'/models/' + p: 'c' * 64 for p in
                         ('sac/learner.msgpack', 'sac/manifest.json', 'ppo/state.msgpack', 'ppo/metadata.json')})
    report = dict(scope=config['scope'], configuration=config, input_sha256=fingerprints,
        source_sha256={'src/autonav/example.py': 'd' * 64}, status='COMPLETE', inputs_unchanged=True,
        ppo_checkpoint='/models/ppo', sac_checkpoint='/models/sac', seed=0, training_updates=0,
        max_ticks_per_episode=0, physical_ticks=1, packages={'jax': 'test'}, inference_platform='cpu',
        rows=[row], episodes=[episode])
    (path / 'report.json').write_text(json.dumps(report))
    tick = dict(row, tick=1, source=next(iter(episode['sources'])), check_valid=not emergency,
                terminal_reason=outcome if episode['episode_finished'] else None,
                flags=[outcome] if outcome in ('COLLISION', 'OFFROAD') else [])
    (path / 'ticks.jsonl').write_text(json.dumps(tick) + '\n')
    decision = dict(row, action='KEEP', action_mask=[True, False, False, False, False], forced=forced)
    (path / 'decisions.jsonl').write_text(json.dumps(decision) + '\n')
    return report


def rewrite(path, report):
    (path / 'report.json').write_text(json.dumps(report))


def test_pairs_actual_collision_not_predicted_rejection(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a, emergency=True)
    report = saved_run(b, outcome='COLLISION')
    report['configuration']['current_lane_bounds_trial'] = False
    report['input_sha256']['/models/ppo/state.msgpack'] = 'e' * 64
    rewrite(b, report)
    result = compare(a, b)
    assert result['comparable'] and result['changed_axis']
    delta = result['pairs'][0]['delta_right_minus_left']
    assert delta['collision'] == 1 and delta['goal'] == -1 and delta['emergency_ticks'] == -1
    assert result['by_supplier']['PPO']['left']['collision_episodes'] == 0
    assert not result['performance_qualified'] and not result['independent_test']


@pytest.mark.parametrize('field,value,reason', [
    ('status', 'INTERRUPTED', 'right:incomplete_run'),
    ('inputs_unchanged', False, 'right:input_integrity_unverified'),
    ('seed', 7, 'different:seed'),
    ('current_lane_bounds_trial', True, 'different:current_lane_bounds_trial'),
    ('source_sha256', {'other': 'hash'}, 'different:source_sha256'),
])
def test_confounders_are_descriptive_not_matched(tmp_path, field, value, reason):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    report = saved_run(b)
    report[field] = value
    rewrite(b, report)
    result = compare(a, b)
    assert result['status'] == 'DESCRIPTIVE_ONLY' and reason in result['reasons']


def test_generator_axis_keeps_ppo_and_sac_fixed(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    report = saved_run(b)
    report['current_lane_bounds_trial'] = True
    rewrite(b, report)
    assert compare(a, b, axis='generator')['comparable']
    report['input_sha256']['/models/ppo/state.msgpack'] = 'e' * 64
    rewrite(b, report)
    assert 'different:ppo/state.msgpack' in compare(a, b, axis='generator')['reasons']
    report['input_sha256']['/models/sac/learner.msgpack'] = 'f' * 64
    rewrite(b, report)
    assert 'different:sac/learner.msgpack' in compare(a, b)['reasons']


def test_missing_cohort_and_forced_selection_are_not_hidden(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a, supplier='KEEP')
    report = saved_run(b, supplier='KEEP')
    report['rows'].append(dict(report['rows'][0], raw_sha256='f' * 64, scene_id='missing'))
    rewrite(b, report)
    result = compare(a, b)
    assert not result['comparable'] and 'right:planned_cohort_not_completed' in result['reasons']
    assert result['pairs'][0]['left']['actual_ppo_decisions'] == {}
    assert result['pairs'][0]['left']['forced_decisions'] == {'KEEP': 1}
    assert list(result['by_supplier']) == ['KEEP']


def test_budget_end_and_duplicate_conditions_are_not_success(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    report = saved_run(b, outcome='BUDGET_LIMIT')
    assert not compare(a, b)['comparable']
    duplicate = copy.deepcopy(report['episodes'][0])
    duplicate['case_id'] = 'repeat'
    report['episodes'].append(duplicate)
    rewrite(b, report)
    with pytest.raises(ValueError, match='repetitions'):
        compare(a, b)


def test_log_tampering_and_missing_hash_are_detected(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    report = saved_run(b)
    del report['input_sha256']['/repo/environment.json']
    rewrite(b, report)
    assert 'right:missing_role_fingerprint' in compare(a, b)['reasons']
    report['episodes'][0]['counts']['ticks'] = 2
    rewrite(b, report)
    with pytest.raises(ValueError, match='tick count'):
        compare(a, b)


def test_outcome_cannot_be_relabelled_as_success(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    report = saved_run(b, outcome='COLLISION')
    report['episodes'][0]['outcome'] = 'ROUTE_GOAL'
    rewrite(b, report)
    with pytest.raises(ValueError, match='terminal outcome'):
        compare(a, b)


def test_unmatched_scenes_are_reported_instead_of_selected_away(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    saved_run(a)
    report = saved_run(b)
    for row in report['rows'] + report['episodes']:
        row['raw_sha256'] = 'f' * 64
    rewrite(b, report)
    result = compare(a, b)
    assert result['paired_conditions'] == 0 and not result['comparable']
    assert len(result['missing_from_left']) == len(result['missing_from_right']) == 1

import json

from scripts.web import update_sac_dashboard as status


def fixture(tmp_path):
    (tmp_path/'outputs').mkdir()
    for name in status.FIVE_FILES:
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('{}' if path.suffix=='.json' else '# implementation\n')
    return tmp_path


def test_code_presence_is_separate_from_execution_and_learning(tmp_path):
    root=fixture(tmp_path)
    result=status.build_status(root,active=[])
    five=result['five_behavior']
    assert five['code_present']
    assert five['verification'] is None
    assert five['inventory'] is None
    assert five['learned_policy_verified'] is False
    assert result['processes']==[]


def test_synthetic_pass_is_not_performance_and_changed_source_is_stale(tmp_path):
    root=fixture(tmp_path)
    name=status.FIVE_FILES[-1]
    run=root/'outputs/verification'
    run.mkdir()
    report=dict(scope='FIVE_BEHAVIOR_SYNTHETIC_INTEGRATION',status='PASS',
        source_sha256={name:status.digest(root/name)})
    (run/'report.json').write_text(json.dumps(report))
    result=status.build_status(root,active=[])
    assert result['five_behavior']['verification']['source_matches']
    assert result['five_behavior']['verification']['performance_evaluation'] is False
    assert result['five_behavior']['learned_policy_verified'] is False
    (root/name).write_text('# changed since synthetic test\n')
    assert not status.build_status(root,active=[])['five_behavior']['verification']['source_matches']

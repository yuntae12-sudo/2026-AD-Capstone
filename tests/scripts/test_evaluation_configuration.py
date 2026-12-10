"""Exercise evaluation input resolution without starting a model or rollout."""
import json
from pathlib import Path

import pytest

from autonav.evaluation import ppo_sac
from autonav import paths
from scripts.evaluation import evaluate_ppo_sac


@pytest.mark.parametrize('override', [False, True])
def test_config_inputs_and_cli_override_from_outside_repository(tmp_path, monkeypatch, override):
    root = tmp_path/'repo'
    root.mkdir()
    configuration = dict(manifest='data/scenes.json', ppo_checkpoint='models/ppo', sac_checkpoint='models/sac')
    (root/'evaluation.json').write_text(json.dumps(configuration))
    monkeypatch.setattr(paths, 'repository_root', lambda: root)
    monkeypatch.chdir(tmp_path)
    calls = []
    def prepare(*args, **kwargs):
        calls.append(args)
        return dict(status='PREPARED', denominator={})
    monkeypatch.setattr(ppo_sac, 'prepare', prepare)
    monkeypatch.setattr(ppo_sac, 'run', lambda *a, **kw: pytest.fail('unexpected driving'))
    argv = ['prepare', '--configuration', 'evaluation.json', '--output', str(tmp_path/'report')]
    if override:
        argv += ['--manifest', 'other/scenes.json', '--ppo-checkpoint', 'other/ppo', '--sac-checkpoint', 'other/sac']
    evaluate_ppo_sac.main(argv)
    assert calls[0][0] == root/'evaluation.json'
    expected = [Path('other/scenes.json'), Path('other/ppo'), Path('other/sac')] if override else [root/configuration[k] for k in ('manifest','ppo_checkpoint','sac_checkpoint')]
    assert list(calls[0][1:]) == expected


def test_missing_model_input_fails_before_preparation(tmp_path, monkeypatch):
    (tmp_path/'evaluation.json').write_text('{}')
    monkeypatch.setattr(paths, 'repository_root', lambda: tmp_path)
    monkeypatch.setattr(ppo_sac, 'prepare', lambda *a, **kw: pytest.fail('unexpected preparation'))
    with pytest.raises(SystemExit):
        evaluate_ppo_sac.main(['prepare', '--configuration', 'evaluation.json', '--output', str(tmp_path/'result')])

"""Bounded synthetic contract tests, not WOMD driving/performance evidence."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autonav.paths import repository_root

ROOT = repository_root()


@pytest.fixture(scope="module")
def policies():
    ppo_path = ROOT / "outputs/deliveries/ppo_best021_20261204/package/checkpoint"
    sac_path = ROOT / "outputs/sac_five_behavior_integration_candidate1000_20261201/checkpoints/episode-000056-update-0001000"
    if not (ppo_path / "state.msgpack").is_file() or not (sac_path / "learner.msgpack").is_file():
        pytest.skip("local frozen checkpoints unavailable; no real-weight claim")
    from autonav.decision.ppo.policy import FiveBehaviorPolicy
    from autonav.planning.sac.inference_checkpoint import load_policy
    return (FiveBehaviorPolicy(ppo_path),
            load_policy(sac_path, ROOT / "experiments/sac-inference-migration.json"))


def environment():
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.planning.fan.configuration import command_selector
    from tests.five_behavior.scenes import scene
    config = json.loads((ROOT / "configs/evaluation/ppo_sac.json").read_text())
    e = FiveBehaviorEnvironment(ROOT / config["environment_configuration"])
    boundary = e.reset(scene(), seed=0)
    selector = command_selector(json.loads((ROOT / config["selector_configuration"]).read_text()))
    return e, boundary, selector


def test_real_weights_bridge_and_serialized_two_tick_budget(policies):
    from autonav.evaluation.ppo_sac import drive_episode
    e, boundary, selector = environment()
    ticks, decisions = io.StringIO(), io.StringIO()
    row = dict(scene_id=e.token.scene_id, start_frame=0, raw_sha256="synthetic", group_id="synthetic", source_modes=[])
    result = drive_episode(e, boundary, *policies, selector, row, ticks, decisions, max_ticks=2)
    assert result["counts"]["ticks"] == 2
    assert result["outcome"] == "BUDGET_LIMIT" and not result["episode_finished"]
    recorded = [json.loads(line) for line in ticks.getvalue().splitlines()]
    assert len(recorded) == 2
    chosen = [json.loads(line) for line in decisions.getvalue().splitlines()]
    assert len(chosen) >= 1 and all(r["forced"] is False for r in chosen)
    assert sum(result["ppo_decisions"].values()) == len(chosen)
    for tick in recorded:
        if tick["proposal"]:
            assert tick["proposal"]["command_id"] == tick["command"]["command_id"]
            assert tick["proposal"]["observation_token"] == tick["pre_token"]
    assert recorded[0]["pre_token"]["sim_tick"] == chosen[0]["token"]["sim_tick"]
    assert recorded[0]["pre_token"]["revision"] == chosen[0]["token"]["revision"] + 1


@pytest.mark.parametrize("mode", ["KEEP", "FOLLOW", "MERGE", "AVOID", "STOP"])
def test_forced_five_mode_sac_contract_is_separate_from_ppo_selection(policies, mode):
    from autonav.contracts.planning import Maneuver
    from autonav.integration.ppo_sac import PPOSACBridge, ACTION_NAMES
    e, _, selector = environment()
    if mode == "STOP":
        e.set_stop_goal(np.array([20., 0., 0.]))
    receipt, boundary = e.select(Maneuver(mode), e.token)
    assert receipt.accepted
    # KEEP/FOLLOW remain switchable even immediately after selection. This is
    # an explicitly forced contract supplier, not learned PPO action coverage.
    def forced(observation):
        index = ACTION_NAMES.index(mode)
        assert observation.action_mask[index]
        return index
    bridge = PPOSACBridge(e, forced, policies[1].propose, selector, action_names=ACTION_NAMES)
    step = bridge.step(boundary)
    assert step.result is not None and e.tick == 1
    assert step.result.executed_command_snapshot.draft.maneuver.value == mode


def test_inference_profile_cannot_silently_accept_unverified_or_modified_sources(tmp_path):
    from autonav.planning.sac.inference_checkpoint import load_policy, _load_actor
    profile = json.loads((ROOT / "experiments/sac-inference-migration.json").read_text())
    unverified = dict(profile, validation={})
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(unverified))
    with pytest.raises(ValueError, match="parity"):
        load_policy(tmp_path, path)
    for name in profile["target_sources"]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    (tmp_path / next(iter(profile["target_sources"]))).write_text("changed implementation")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _load_actor(tmp_path, profile, root=tmp_path)


def test_development_panel_deduplicates_modes_and_rejects_missing_raw(tmp_path):
    from autonav.evaluation.ppo_sac import select_rows, digest
    raw = tmp_path / "raw.pb"
    raw.write_bytes(b"fixture")
    row = dict(scene_id="scene", group_id="group", start_frame=2, raw_sha256=digest(raw),
               split="validation", proto=str(raw))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(schema="ppo-five-behavior-development-v1", rows=[row, row])))
    rows, denominator = select_rows(path)
    assert len(rows) == 1 and denominator["source_conditions"] == 2
    assert denominator["unique_scenes"] == 1 and not denominator["forced_initial_actions"]
    raw.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="missing or mismatched"):
        select_rows(path)


def test_diagnostic_cases_keep_condition_identity_and_reject_missing_or_duplicate():
    from autonav.evaluation.ppo_sac import diagnostic_rows, DIAGNOSTIC_SCOPE
    row = dict(scene_id='scene', start_frame=62, raw_sha256='raw')
    cases = [dict(case_id='keep', scene_id='scene', start_frame=62, supplier='KEEP'),
             dict(case_id='ppo', scene_id='scene', start_frame=62, supplier='PPO')]
    spec = dict(scope=DIAGNOSTIC_SCOPE, training_permitted=False, cases=cases)
    rows = diagnostic_rows([row], spec)
    assert len(rows) == 2 and len({(r['raw_sha256'], r['start_frame']) for r in rows}) == 1
    with pytest.raises(ValueError, match='unique'):
        diagnostic_rows([row], dict(spec, cases=[cases[0], cases[0]]))
    with pytest.raises(ValueError, match='one development'):
        diagnostic_rows([row], dict(spec, cases=[dict(cases[0], start_frame=63)]))
    with pytest.raises(ValueError, match='supplier'):
        diagnostic_rows([row], dict(spec, cases=[dict(cases[0], supplier='UNMASK_STOP')]))


def test_diagnostic_override_never_unmasks_and_initial_override_expires():
    from autonav.evaluation.ppo_sac import diagnostic_action
    mask = [True, False, False, False, False]
    with pytest.raises(ValueError, match='unavailable'):
        diagnostic_action(0, mask, 'FOLLOW', 0)
    assert diagnostic_action(0, mask, 'FOLLOW', 1) == (0, True, 'FOLLOW_UNAVAILABLE_KEEP')
    with pytest.raises(ValueError, match='unavailable'):
        diagnostic_action(0, mask, 'INITIAL_MERGE', 0)
    assert diagnostic_action(0, mask, 'INITIAL_MERGE', 1) == (0, False, 'PPO')
    assert diagnostic_action(0, [True] * 5, 'INITIAL_MERGE', 0) == (2, True, 'DIAGNOSTIC_INITIAL_MERGE')


def test_diagnostic_records_separate_shadow_prediction_and_execution(policies):
    from autonav.evaluation.ppo_sac import drive_episode
    e, boundary, selector = environment()
    ticks, decisions = io.StringIO(), io.StringIO()
    row = dict(scene_id=e.token.scene_id, start_frame=0, raw_sha256='synthetic',
        group_id='synthetic', source_modes=[], case_id='forced-keep', supplier='KEEP', diagnostic=True)
    result = drive_episode(e, boundary, *policies, selector, row, ticks, decisions, max_ticks=2)
    ds = [json.loads(line) for line in decisions.getvalue().splitlines()]
    ts = [json.loads(line) for line in ticks.getvalue().splitlines()]
    assert result['ppo_decisions'] == {} and result['forced_initial_action']
    assert sum(result['shadow_ppo_predictions'].values()) == len(ds)
    assert result['executed_decisions'] == {'KEEP': len(ds)}
    assert all(d['forced'] and d['action'] == 'KEEP' and d['availability']['KEEP'] == 'AVAILABLE' for d in ds)
    assert ts[0]['checker_objects_before'] and ts[0]['ego_before'] and ts[0]['actual_control']
    assert not result['episode_finished'] and result['outcome'] == 'BUDGET_LIMIT'


def test_diagnostic_observation_capture_does_not_change_two_tick_execution(policies):
    from autonav.evaluation.ppo_sac import drive_episode
    results = []
    for diagnostic in (False, True):
        e, boundary, selector = environment()
        ticks, decisions = io.StringIO(), io.StringIO()
        row = dict(scene_id=e.token.scene_id, start_frame=0, raw_sha256='synthetic',
            group_id='synthetic', source_modes=[], diagnostic=diagnostic)
        summary = drive_episode(e, boundary, *policies, selector, row, ticks, decisions, max_ticks=2)
        results.append((summary, [json.loads(line) for line in ticks.getvalue().splitlines()]))
    assert results[0][0] == results[1][0]
    for a, b in zip(results[0][1], results[1][1]):
        assert (a['source'], a['check_reason']) == (b['source'], b['check_reason'])
        np.testing.assert_array_equal(a['proposal']['xy_world'], b['proposal']['xy_world'])
        np.testing.assert_array_equal(a['selection']['anchor_world_xy'], b['selection']['anchor_world_xy'])


def test_interrupted_runner_preserves_partial_progress_and_frozen_inputs(tmp_path, monkeypatch):
    """Exercise report failure handling with a mocked simulator, no driving run."""
    from autonav.evaluation import ppo_sac as runner
    from autonav.decision.ppo import policy as ppo_module
    from autonav.planning.sac import inference_checkpoint
    from autonav.planning.fan import configuration
    from autonav.environment.five_behavior import environment as env_module
    from autonav.scenarios import womd20, five_behavior_selection
    raw = tmp_path / "scene.pb"
    raw.write_bytes(b"fixture")
    selector = tmp_path / "selector.json"
    selector.write_text("{}")
    row = dict(scene_id="fixture", start_frame=2, raw_sha256=runner.digest(raw), proto_path=str(raw))
    config = dict(ppo_specification="unused", sac_migration="unused", environment_configuration="unused",
                  selector_configuration=str(selector))
    plan = dict(scope=runner.SCOPE, configuration=config, seed=0, ppo_checkpoint="unused", sac_checkpoint="unused",
                input_sha256={str(raw):runner.digest(raw)},source_sha256={runner.__file__:runner.digest(runner.__file__)},
                rows=[row], episodes=[], physical_ticks=0)
    monkeypatch.setattr(ppo_module, "FiveBehaviorPolicy", lambda *a, **kw: None)
    monkeypatch.setattr(inference_checkpoint, "load_policy", lambda *a, **kw: None)
    monkeypatch.setattr(configuration, "command_selector", lambda *a: None)
    monkeypatch.setattr(womd20, "parse_scenario", lambda *a: SimpleNamespace(scenario_id="fixture"))
    monkeypatch.setattr(five_behavior_selection, "at_frame", lambda *a: None)
    fake = SimpleNamespace(start_frame=2, reset=lambda *a, **kw: SimpleNamespace(needs_ppo_action=True))
    monkeypatch.setattr(env_module, "FiveBehaviorEnvironment", lambda *a: fake)
    def interrupted(*args, **kw):
        kw["progress"](row, 1, {"FOLLOW":1})
        raise KeyboardInterrupt("test interruption")
    monkeypatch.setattr(runner, "drive_episode", interrupted)
    output = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        runner.run(plan, output)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "INTERRUPTED" and report["inputs_unchanged"]
    assert report['sources_unchanged']
    assert report["physical_ticks"] == 1 and report["current_episode"]["ppo_decisions"] == {"FOLLOW":1}
    assert report["episodes"] == []
    with pytest.raises(FileExistsError):
        runner.run(plan, output)

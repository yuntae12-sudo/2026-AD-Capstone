"""Exercise frozen-policy diagnostic orchestration without learning or GPU runs."""
import importlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from autonav.provenance import file_hash


SCOPES = ("successor", "provider_protected", "early_moving", "refresh_context")
KINDS = ("branch_q", "soft_returns")
# The preceding folder relocation is still uncommitted. Exercise either tree
# without mixing that separate relocation into the diagnostic consolidation.
DIAGNOSTIC_PACKAGE = ("scripts.diagnostics" if
    (Path(__file__).resolve().parents[2] / "scripts/diagnostics/sac_successor_diagnostic_audit.py").exists()
    else "scripts")


@pytest.fixture
def diagnostic_runtime(tmp_path, monkeypatch):
    """Deterministic two-provider replay; policy and simulator are explicit fakes."""
    import jax
    from flax import serialization
    from autonav.planning.sac import actor_factory, critic_factory, networks, observation, policy
    from autonav.training.sac import collector, learner, replay, runtime
    from autonav.environment.womd_control import environment
    from autonav.scenarios import womd20

    monkeypatch.setitem(sys.modules, "tensorflow", NS(config=NS(set_visible_devices=lambda *a: None)))
    monkeypatch.setattr(jax, "devices", lambda *a: ["test-device"])
    monkeypatch.setattr(jax, "default_device", lambda *a: nullcontext())
    monkeypatch.setattr(jax, "device_put", lambda value, *a: value)
    monkeypatch.setattr(jax, "jit", lambda f: f)
    monkeypatch.setattr(jax.random, "split", lambda rng: (rng + 1, rng + 2))
    calls = {"audit": [], "initialize": 0, "steps": 0}
    packed = lambda tick: (np.array([tick], dtype=np.float64), np.array([True]), np.array([True]))

    class Environment:
        def reset(self, scenario, seed, provider_spec):
            self.tick = 0
            self.provider = provider_spec
            self._state = object()
            self.memory = {}
            self.token = NS(sim_tick=0)
            self.ego = NS(speed=1.)
            self.ledger = []
            self._step_cache = {}
            return self._boundary()

        def _boundary(self):
            return NS(sac_observation=self.tick)

    def step(env, boundary, propose):
        raw = propose(env, env.token)
        previous = env.token
        env.tick += 1
        env.token = NS(sim_tick=env.tick)
        terminal = env.tick >= 2
        env.ledger.append(env.tick)
        calls["steps"] += 1
        return NS(boundary=env._boundary(), reward=NS(training=-float(env.tick)),
                  transition=NS(bootstrap=not terminal, delta_ticks=1),
                  result=NS(terminated=terminal, truncated=False, pre_token=previous,
                            terminal_reason=NS(value="COLLISION") if terminal else None,
                            check_result=NS(valid=bool(np.all(raw == 0)), reason="fixture"),
                            source=NS(value="NEW")))

    class Policy:
        def __init__(self, actor, seed=0, deterministic=False):
            self.rng = seed
            self.deterministic = deterministic
            self.forward = lambda *a: (np.zeros((1, 30, 2)), np.zeros((1, 30, 2)))

        def action(self, obs):
            if not self.deterministic:
                self.rng += 1
            return np.zeros((30, 2))

    q = NS(params={}, apply_fn=lambda params, obs, raw: np.asarray([3.]))
    state = NS(actor=NS(params={}), q1=q, q2=q, log_alpha=np.log(.2), updates=1000, bc_updates=0)

    def initialize(*a, **kw):
        calls["initialize"] += 1
        return state

    monkeypatch.setattr(learner, "initialize", initialize)
    monkeypatch.setattr(serialization, "from_bytes", lambda state, raw: state)
    monkeypatch.setattr(serialization, "to_bytes", lambda state: b"frozen fixture weights")
    monkeypatch.setattr(actor_factory, "diagnostic_actor", lambda *a, **kw: None)
    monkeypatch.setattr(critic_factory, "diagnostic_critic", lambda *a, **kw: None)
    monkeypatch.setattr(policy, "tensor_observation", lambda obs: obs)
    monkeypatch.setattr(policy, "proposal_from_action", lambda e, t, raw: raw)
    monkeypatch.setattr(policy, "Policy", Policy)
    monkeypatch.setattr(networks, "sample_action", lambda *a: (np.zeros((1, 30, 2)), np.array([-2.]), None))
    monkeypatch.setattr(networks, "observation_speed", lambda *a: 1.)
    monkeypatch.setattr(observation, "pack_observation", packed)
    monkeypatch.setattr(collector, "collect_step", step)
    monkeypatch.setattr(environment, "SACPlanningEnvironment", Environment)
    monkeypatch.setattr(womd20, "parse_scenario", lambda raw: raw)
    version = {"fixture": "same-runtime"}
    monkeypatch.setattr(runtime, "versions", lambda manifest: version)
    scene = tmp_path / "scene.pb"
    scene.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "selected_scenes", lambda *a: [
        (dict(scene_id="scene", provider=p), scene) for p in ("fixed_keep", "fixed_follow")])

    rows = []
    for provider in ("fixed_keep", "fixed_follow"):
        for tick in (0, 1):
            rows.append(dict(scene_id="scene", provider=provider, episode_uid=provider,
                             pre_tick=tick, lineage=dict(kind="main"), check_valid=True,
                             terminal_reason=None, terminated=False, truncated=False, bootstrap=True))
        rows.append(dict(scene_id="scene", provider=provider, episode_uid=provider, pre_tick=1,
                         lineage=dict(kind="failure_branch", parent_episode_uid=provider,
                                      parent_tick=1, branch_sample=0), terminal_reason="COLLISION",
                         terminated=True, truncated=False, bootstrap=False))
    arrays = {k: np.zeros((5006, 1), dtype=bool if k in ("fields", "items", "next_fields", "next_items") else float)
              for k in ("obs", "fields", "items", "next_obs", "next_fields", "next_items")}
    arrays.update(raw_u=np.zeros((5006, 30, 2)), reward=np.zeros(5006), bootstrap=np.zeros(5006, dtype=bool))
    for i, row in enumerate(rows, 5000):
        for key, value in zip(("obs", "fields", "items"), packed(row["pre_tick"])):
            arrays[key][i] = value
        for key, value in zip(("next_obs", "next_fields", "next_items"), packed(row["pre_tick"] + 1)):
            arrays[key][i] = value
        arrays["reward"][i] = -(row["pre_tick"] + 1)
        arrays["bootstrap"][i] = row["pre_tick"] < 1
    monkeypatch.setattr(replay.Replay, "load", lambda *a: NS(arrays=arrays))
    model, origin = tmp_path / "model", tmp_path / "origin"
    for directory in (model, origin):
        directory.mkdir()
        (directory / "online-learner.msgpack").write_bytes(b"frozen fixture weights")
        (directory / "replay.npz").write_bytes(b"frozen replay fixture")
        (directory / "report.json").write_text(json.dumps(dict(status="COMPLETE", versions=version,
            seed=0, updates=1000, arms={"online": {"learner_sha256": file_hash(directory / "online-learner.msgpack")}})))
        (directory / "ticks.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(dict(status="COMPLETE", versions=version,
        model_sha256=file_hash(origin / "online-learner.msgpack"), diagnostic_sha256=file_hash(origin / "report.json"),
        cases=[dict(selection_role="accepted_predecessor", provider=p, trace_index=i, tick=0)
               for p, i in (("fixed_keep", 0), ("fixed_follow", 3))])))

    def audit(directory, manifest):
        calls["audit"].append(Path(directory).name)
        return dict(replay_sha256=file_hash(directory / "replay.npz"))

    for scope in SCOPES:
        module = importlib.import_module(f"{DIAGNOSTIC_PACKAGE}.sac_{scope}_diagnostic_audit")
        monkeypatch.setattr(module, "audit", audit)
    return NS(model=model, origin=origin, reference=reference, manifest=tmp_path / "manifest.json", calls=calls)


def run_diagnostic(module, kind, fixture, output, monkeypatch):
    argv = [module.__file__, "--diagnostic", str(fixture.model), "--states-from", str(fixture.origin),
            "--manifest", str(fixture.manifest), "--output", str(output)]
    argv += (["--samples", "2"] if kind == "branch_q" else ["--reference-probe", str(fixture.reference), "--replicates", "2"])
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    report = json.loads((output if kind == "branch_q" else output / "report.json").read_text())
    traces = {p.name: p.read_text() for p in sorted(output.glob("*.jsonl"))} if output.is_dir() else {}
    return report, traces


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("kind", KINDS)
def test_frozen_diagnostic_reports_and_audits(scope, kind, diagnostic_runtime, tmp_path, monkeypatch):
    module = importlib.import_module(f"{DIAGNOSTIC_PACKAGE}.diagnose_sac_{scope}_{kind}")
    report, traces = run_diagnostic(module, kind, diagnostic_runtime, tmp_path / "result", monkeypatch)
    assert report["status"] == "COMPLETE" and report["qualified"] is False
    assert diagnostic_runtime.calls["audit"] == ["model", "origin"]
    assert diagnostic_runtime.calls["initialize"] == 1
    assert report["script_sha256"] == file_hash(module.__file__)
    from autonav.evaluation.sac import policy_diagnostics, diagnostics
    assert report["diagnostic_core_sha256"] == file_hash(policy_diagnostics.__file__)
    assert report["diagnostic_helpers_sha256"] == file_hash(diagnostics.__file__)
    audit_module = importlib.import_module(f"{DIAGNOSTIC_PACKAGE}.sac_{scope}_diagnostic_audit")
    assert report["collection_audit_adapter_sha256"] == file_hash(audit_module.__file__)
    assert len(report["cases"]) == 2
    if kind == "branch_q":
        assert report["selected_trace_indices"] == {"fixed_keep": 2, "fixed_follow": 5}
        for case in report["cases"]:
            assert set(case["actions"]) == {"stored_branch", "current_mean", "sample0", "sample1"}
            assert all(action["terminal_q_error"] == 5. for action in case["actions"].values())
    else:
        assert len(traces) == 4
        for case in report["cases"]:
            for rollout in case["rollouts"]:
                assert rollout["ticks"] == 2 and rollout["outcome"] == "COLLISION"
                assert rollout["discounted_reward"] == -2.98
                assert rollout["discounted_entropy_bonus"] == pytest.approx(.396)
            assert case["summary"]["sample_std"] == 0.


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("kind", KINDS)
def test_rejected_audit_prevents_model_execution(scope, kind, diagnostic_runtime, tmp_path, monkeypatch):
    audit_module = importlib.import_module(f"{DIAGNOSTIC_PACKAGE}.sac_{scope}_diagnostic_audit")
    def reject(*a):
        raise ValueError("invalid experiment lineage")
    monkeypatch.setattr(audit_module, "audit", reject)
    module = importlib.import_module(f"{DIAGNOSTIC_PACKAGE}.diagnose_sac_{scope}_{kind}")
    with pytest.raises(ValueError, match="invalid experiment lineage"):
        run_diagnostic(module, kind, diagnostic_runtime, tmp_path / "result", monkeypatch)
    assert diagnostic_runtime.calls["initialize"] == diagnostic_runtime.calls["steps"] == 0
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("kind", KINDS)
def test_execution_failure_remains_failed_and_existing_output_is_preserved(kind, diagnostic_runtime, tmp_path, monkeypatch):
    from autonav.training.sac import collector
    def fail(*a):
        raise RuntimeError("simulated reconstruction failure")
    monkeypatch.setattr(collector, "collect_step", fail)
    module = importlib.import_module(f"{DIAGNOSTIC_PACKAGE}.diagnose_sac_successor_{kind}")
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="simulated reconstruction failure"):
        run_diagnostic(module, kind, diagnostic_runtime, output, monkeypatch)
    path = output if kind == "branch_q" else output / "report.json"
    before = path.read_bytes()
    assert json.loads(before)["status"] == "FAILED"
    with pytest.raises(FileExistsError):
        run_diagnostic(module, kind, diagnostic_runtime, output, monkeypatch)
    assert path.read_bytes() == before


def test_discounted_returns_preserve_first_action_entropy_and_tick_contract():
    from autonav.evaluation.sac.diagnostics import discounted_terms
    assert discounted_terms(-5., -2., 0, .2) == (-5., 0.)
    assert discounted_terms(-5., -2., 2, .2) == (.99**2 * -5., -.99**2 * .2 * -2.)
    with pytest.raises(ValueError, match="one actual tick"):
        discounted_terms(-5., -2., 1, .2, delta_ticks=2)

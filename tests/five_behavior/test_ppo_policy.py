from dataclasses import replace
import hashlib
import json

import jax
import numpy as np
import pytest

from autonav.contracts.observation import CoreObservation, PPOObservation
from autonav.contracts.planning import ContractError, ObservationToken
from autonav.decision.ppo import policy as delivery
from autonav.decision.ppo.networks import ActorCritic, stack_observations


def observation(mask):
    return PPOObservation(
        token=ObservationToken("test-episode", "test-scene", 0, 0),
        core=CoreObservation.empty(),
        candidate_commands=np.pad(np.eye(5, dtype=np.float32), ((0, 0), (0, 14))),
        candidate_command_field_mask=np.ones((5, 19), dtype=bool),
        candidate_agent_slots=np.full((5, 3), -1, dtype=np.int32),
        candidate_lane_slots=np.full(5, -1, dtype=np.int32),
        action_mask=np.asarray(mask, dtype=bool),
        candidate_tokens=tuple(f"action-{i}" if legal else "" for i, legal in enumerate(mask)),
    )


@pytest.mark.parametrize("index", range(5))
def test_callable_returns_python_index_and_masks_unavailable_logits(monkeypatch, index):
    # Test the selection contract independently of the trained action preference.
    monkeypatch.setattr(delivery, "_read_parameters", lambda *args: {})
    monkeypatch.setattr(delivery, "_check_parameter_tree", lambda *args: None)
    policy = delivery.FiveBehaviorPolicy(".")
    policy._forward = lambda *_: (np.arange(5, dtype=np.float32)[None, :], np.array([0.]))
    requested = observation([i == index for i in range(5)])
    assert policy.action_names == ("KEEP", "FOLLOW", "MERGE", "AVOID", "STOP")
    action = policy(requested)
    assert type(action) is int and action == index
    with pytest.raises(ContractError, match="token mismatch"):
        requested.validate_selection(action, "previous-snapshot-token")


def test_invalid_observation_and_no_actions_are_rejected(monkeypatch):
    monkeypatch.setattr(delivery, "_read_parameters", lambda *args: {})
    policy = delivery.FiveBehaviorPolicy(".")
    with pytest.raises(ContractError, match="PPOObservation"):
        policy(np.ones(5))
    with pytest.raises(ContractError, match="no available actions"):
        policy(observation([False] * 5))
    with pytest.raises(ContractError, match="shape"):
        replace(observation([True] * 5), action_mask=np.ones(4, dtype=bool))


def metadata(**runtime_overrides):
    return {
        "checkpoint_format": delivery.CHECKPOINT_FORMAT,
        "state_sha256": delivery.read_specification()["state_sha256"],
        "run": {"action_order": list(delivery.ACTION_ORDER), "runtime": {
            "contract_schema": 3, "binding": delivery.BINDING, **runtime_overrides,
        }},
    }


def test_old_schema_is_rejected(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps(metadata(contract_schema=2)))
    with pytest.raises(ContractError, match="schema-3"):
        delivery.FiveBehaviorPolicy(tmp_path)


def test_metadata_and_weight_hashes_are_required(tmp_path, monkeypatch):
    content = json.dumps(metadata()).encode()
    (tmp_path / "metadata.json").write_bytes(content)
    with pytest.raises(ContractError, match="metadata SHA-256"):
        delivery.FiveBehaviorPolicy(tmp_path)
    spec = delivery.read_specification()
    spec["metadata_sha256"] = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(delivery, "read_specification", lambda path=None: spec)
    (tmp_path / "state.msgpack").write_bytes(b"corrupt")
    with pytest.raises(ContractError, match="state SHA-256"):
        delivery.FiveBehaviorPolicy(tmp_path)


def test_parameter_shape_checked_before_forward_pass():
    batch = stack_observations([observation([True] * 5)])
    model = ActorCritic()
    parameters = jax.eval_shape(lambda: model.init(jax.random.PRNGKey(0), batch)["params"])
    wrong = dict(parameters)
    wrong["actor_logits"] = dict(wrong["actor_logits"], bias=np.zeros(4, dtype=np.float32))
    with pytest.raises(ContractError, match="tree, shape or dtype"):
        delivery._check_parameter_tree(model, wrong, batch)

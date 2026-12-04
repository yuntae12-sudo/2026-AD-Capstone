"""Read-only best 021 PPO policy for a schema-3 FiveBehaviorEnvironment."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from flax import serialization
import jax
import numpy as np

from src.contracts.observation import PPOObservation
from src.contracts.planning import ContractError
from src.integration.ppo_sac import ACTION_NAMES
from src.training.ppo_womd.networks import ActorCritic, stack_observations


CHECKPOINT_FORMAT = "womd20-ppo-five-behavior-frenet-v1"
STATE_SHA256 = "6e223e378171e42893ba53291174005ca1e7c744fbf3fddbdfaad02a1ea7a114"
METADATA_SHA256 = "86fd4cc9965f952986d341f9ffb657081e7b7de03a8c6797e637614862cc75a8"
ACTION_ORDER = ("KEEP", "FOLLOW", "MERGE", "AVOID", "STOP")
BINDING = "schema3_five_behavior_v1"


@dataclass(frozen=True)
class PolicyPrediction:
    action: int
    logits: np.ndarray
    value: float


def _read_parameters(directory: Path):
    metadata_bytes = (directory / "metadata.json").read_bytes()
    try:
        metadata = json.loads(metadata_bytes)
        run = metadata["run"]
        runtime = run["runtime"]
        if metadata["checkpoint_format"] != CHECKPOINT_FORMAT:
            raise ContractError("expected the five-behavior Flax checkpoint format")
        if runtime["contract_schema"] != 3 or runtime["binding"] != BINDING:
            raise ContractError("expected schema-3 five-behavior observation binding")
        if tuple(run["action_order"]) != ACTION_ORDER or tuple(ACTION_NAMES) != ACTION_ORDER:
            raise ContractError("expected KEEP/FOLLOW/MERGE/AVOID/STOP action order")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ContractError("incomplete or invalid best 021 checkpoint metadata") from error
    if hashlib.sha256(metadata_bytes).hexdigest() != METADATA_SHA256:
        raise ContractError("best 021 metadata SHA-256 mismatch")
    raw = (directory / "state.msgpack").read_bytes()
    if hashlib.sha256(raw).hexdigest() != STATE_SHA256 or metadata.get("state_sha256") != STATE_SHA256:
        raise ContractError("best 021 state SHA-256 mismatch")
    # Flax serializes the full TrainState and RNG. Inference needs only params,
    # including the critic head for parity. The optimizer and RNG are unused.
    return serialization.msgpack_restore(raw)["state"]["params"]


def _check_parameter_tree(model, parameters, inputs):
    template = jax.eval_shape(
        lambda batch: model.init(jax.random.PRNGKey(0), batch)["params"], inputs
    )
    actual, structure = jax.tree_util.tree_flatten(parameters)
    expected, template_structure = jax.tree_util.tree_flatten(template)
    if structure != template_structure or any(
        leaf.shape != expected_leaf.shape or leaf.dtype != expected_leaf.dtype
        for leaf, expected_leaf in zip(actual, expected)
    ):
        raise ContractError("checkpoint parameter tree, shape or dtype differs from the PPO network")


class Best021Policy:
    """Load the fixed policy once, then call with a current PPO decision observation."""

    action_names = ACTION_ORDER
    state_sha256 = STATE_SHA256

    def __init__(self, checkpoint: str | Path, *, device=None):
        self._model = ActorCritic()
        self._parameters = jax.device_put(_read_parameters(Path(checkpoint)), device)
        self._device = device
        self._forward = jax.jit(self._model.apply)
        self._checked = False

    def evaluate(self, observation: PPOObservation) -> PolicyPrediction:
        if not isinstance(observation, PPOObservation):
            raise ContractError("best 021 requires a schema-3 PPOObservation")
        if not observation.action_mask.any():
            raise ContractError("no available actions at this PPO boundary")
        inputs = jax.device_put(stack_observations([observation]), self._device)
        if not self._checked:
            _check_parameter_tree(self._model, self._parameters, inputs)
            self._checked = True
        logits, values = self._forward({"params": self._parameters}, inputs)
        logits = np.asarray(logits[0])
        value = float(values[0])
        if logits.shape != (len(ACTION_ORDER),) or not np.isfinite(logits).all() or not np.isfinite(value):
            raise ContractError("invalid best 021 logits or value")
        action = int(np.argmax(np.where(observation.action_mask, logits, -np.inf)))
        observation.validate_selection(action, observation.candidate_tokens[action])
        return PolicyPrediction(action, logits, value)

    def __call__(self, observation: PPOObservation) -> int:
        return self.evaluate(observation).action

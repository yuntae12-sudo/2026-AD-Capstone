"""Fixed five-behavior PPO inference; artifact identity lives in configuration."""
from autonav.paths import repository_root
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from flax import serialization
import jax
import numpy as np

from autonav.contracts.observation import PPOObservation
from autonav.contracts.planning import ContractError
from autonav.integration.ppo_sac import ACTION_NAMES
from autonav.decision.ppo.networks import ActorCritic, stack_observations


CHECKPOINT_FORMAT = "womd20-ppo-five-behavior-frenet-v1"
SAC_CHECKPOINT_FORMAT = "womd20-ppo-five-behavior-sac-v1"
DEFAULT_SPECIFICATION = "configs/ppo/model_identity.json"

def read_specification(path=None):
    specification = json.loads(Path(path or repository_root() / DEFAULT_SPECIFICATION).read_text())
    for name in ("state_sha256", "metadata_sha256"):
        value = specification[name]
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ContractError("invalid artifact SHA-256")
    return specification

ACTION_ORDER = ("KEEP", "FOLLOW", "MERGE", "AVOID", "STOP")
BINDING = "schema3_five_behavior_v1"


@dataclass(frozen=True)
class PolicyPrediction:
    action: int
    logits: np.ndarray
    value: float


def _read_parameters(directory: Path, specification):
    metadata_bytes = (directory / "metadata.json").read_bytes()
    try:
        metadata = json.loads(metadata_bytes)
        run = metadata["run"]
        runtime = run["runtime"]
        if metadata["checkpoint_format"] not in (CHECKPOINT_FORMAT, SAC_CHECKPOINT_FORMAT):
            raise ContractError("expected the five-behavior Flax checkpoint format")
        if metadata["checkpoint_format"] == SAC_CHECKPOINT_FORMAT:
            if (runtime.get('execution') != 'frozen_sac_command_fan_pd'
                    or len(metadata.get('frozen_sac_learner_sha256', '')) != 64
                    or metadata['frozen_sac_learner_sha256'] != specification.get('frozen_sac_learner_sha256')):
                raise ContractError('expected explicit frozen SAC training provenance')
        if runtime["contract_schema"] != 3 or runtime["binding"] != BINDING:
            raise ContractError("expected schema-3 five-behavior observation binding")
        if tuple(run["action_order"]) != ACTION_ORDER or tuple(ACTION_NAMES) != ACTION_ORDER:
            raise ContractError("expected KEEP/FOLLOW/MERGE/AVOID/STOP action order")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ContractError("incomplete or invalid five-behavior PPO checkpoint metadata") from error
    if hashlib.sha256(metadata_bytes).hexdigest() != specification["metadata_sha256"]:
        raise ContractError("five-behavior PPO metadata SHA-256 mismatch")
    raw = (directory / "state.msgpack").read_bytes()
    if hashlib.sha256(raw).hexdigest() != specification["state_sha256"] or metadata.get("state_sha256") != specification["state_sha256"]:
        raise ContractError("five-behavior PPO state SHA-256 mismatch")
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


class FiveBehaviorPolicy:
    """Load the fixed policy once, then call with a current PPO decision observation."""

    action_names = ACTION_ORDER

    def __init__(self, checkpoint: str | Path, *, specification=None, device=None):
        self.specification = read_specification(specification)
        self.state_sha256 = self.specification["state_sha256"]
        self._model = ActorCritic()
        self._parameters = jax.device_put(_read_parameters(Path(checkpoint), self.specification), device)
        self._device = device
        self._forward = jax.jit(self._model.apply)
        self._checked = False

    def evaluate(self, observation: PPOObservation) -> PolicyPrediction:
        if not isinstance(observation, PPOObservation):
            raise ContractError("five-behavior PPO requires a schema-3 PPOObservation")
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
            raise ContractError("invalid five-behavior PPO logits or value")
        action = int(np.argmax(np.where(observation.action_mask, logits, -np.inf)))
        observation.validate_selection(action, observation.candidate_tokens[action])
        return PolicyPrediction(action, logits, value)

    def __call__(self, observation: PPOObservation) -> int:
        return self.evaluate(observation).action

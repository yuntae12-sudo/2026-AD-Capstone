"""Explicit actor inference migration; never a training/resume fallback.

The reviewed profile binds an original manifest and learner to the current
inference implementation. Original source fingerprints remain untouched.
Critics, optimizers, replay, counters and RNG are not resumed.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from flax import serialization
import jax
import numpy as np

from autonav.contracts.observation import CoreObservation
from autonav.paths import repository_root
from autonav.planning.sac.actor_factory import Float64MeanBasisActor
from autonav.planning.sac.networks import Actor, require_x64
from autonav.planning.sac.policy import Policy, tensor_observation

FORMAT = "five_behavior_actor_inference_migration_v1"


def checked_bytes(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("inference migration checksum mismatch: " + str(path))
    return raw


@dataclass(frozen=True)
class InferenceActor:
    params: object
    apply_fn: object


def _load_actor(checkpoint, profile, *, root=None):
    """Internal candidate loading for parity verification, not training restore."""
    require_x64()
    root = Path(root or repository_root()).resolve()
    if profile.get("format") != FORMAT or profile.get("scope") != "INFERENCE_ONLY":
        raise ValueError("expected explicit inference-only migration profile")
    if not profile.get("target_sources"):
        raise ValueError("missing target inference source fingerprints")
    for name, expected in profile["target_sources"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not name.startswith("src/autonav/"):
            raise ValueError("invalid target inference source path")
        checked_bytes(path, expected)
    checkpoint = Path(checkpoint)
    metadata = json.loads(checked_bytes(checkpoint / "manifest.json", profile["manifest_sha256"]))
    versions = metadata["versions"]
    if (not metadata.get("episode_boundary")
            or versions["runner"] != "five_behavior_joint_v1"
            or versions["observation_semantics"] != "schema3_five_behavior_signals_execution_v1"
            or versions["action_semantics"] != "policy_gaussian_before_hybrid_adapter_v1"
            or metadata["hashes"]["learner.msgpack"] != profile["learner_sha256"]):
        raise ValueError("incompatible original SAC inference contract")
    recipe = versions["initialization"]["actor_critic_recipe"]
    if recipe != profile["original_recipe"]:
        raise ValueError("original actor recipe mismatch")
    # Construct the recorded mathematics explicitly. This is NOT a call to the
    # training restore factory with its historical source check disabled.
    base = Actor(mean_gain=recipe["mean_gain"], mean_basis=recipe["mean_basis"],
                 head_layer_norm=recipe["actor_head_layer_norm"],
                 mean_coordinate_scale=recipe["mean_coordinate_scale"])
    if recipe["mean_basis_precision"] == "float64" and base.mean_basis == "integrated":
        model = Float64MeanBasisActor(base)
    elif recipe["mean_basis_precision"] == "default":
        model = base
    else:
        raise ValueError("unsupported explicit actor recipe")
    saved = serialization.msgpack_restore(checked_bytes(checkpoint / "learner.msgpack", profile["learner_sha256"]))
    if int(saved["updates"]) != profile["updates"] or int(saved["bc_updates"]) != profile["bc_updates"]:
        raise ValueError("original checkpoint update counts mismatch")
    params = saved["actor"]["params"]
    template = jax.eval_shape(lambda: model.init(jax.random.PRNGKey(0), tensor_observation(CoreObservation.empty()))["params"])
    actual, tree = jax.tree_util.tree_flatten(params)
    expected, expected_tree = jax.tree_util.tree_flatten(template)
    if tree != expected_tree or any(a.shape != b.shape or a.dtype != b.dtype or
                                   not np.isfinite(a).all() for a, b in zip(actual, expected)):
        raise ValueError("actor parameter tree, shape, dtype or finiteness mismatch")
    return InferenceActor(jax.device_put(params), model.apply)


def load_policy(checkpoint, profile_path, *, seed=0, deterministic=True):
    """Load only a reviewed, parity-verified inference migration profile."""
    profile = json.loads(Path(profile_path).read_text())
    validation = profile.get("validation", {})
    if (validation.get("status") != "FIXED_OBSERVATION_PARITY_VERIFIED"
            or validation.get("observations", 0) < 1
            or validation.get("max_absolute_error") != 0):
        raise ValueError("inference migration has no exact-output parity verification")
    return Policy(_load_actor(checkpoint, profile), seed=seed, deterministic=deterministic)

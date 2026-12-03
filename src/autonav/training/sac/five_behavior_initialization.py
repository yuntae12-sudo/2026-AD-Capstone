"""Explicit actor-only transfer; never resume old critics, replay or counters."""
from autonav.paths import repository_root
import json
from pathlib import Path

from autonav.provenance import file_hash

ROOT = repository_root()
FRESH = 'fresh_actor_critics_optimizers_alpha_replay'
TRANSFER = 'transfer_actor_only_fresh_critics_optimizers_alpha_replay'


def native_initialization_metadata(config, source, expected):
    """Explicit native checkpoint input; old replay/Q/optimizer are never loaded."""
    manifest_path=source/'manifest.json'
    if file_hash(manifest_path)!=config.get('actor_source_manifest_sha256'):
        raise ValueError('native actor source manifest checksum mismatch')
    manifest=json.loads(manifest_path.read_text())
    from autonav.training.sac.five_behavior import REPLAY_SEMANTICS
    from autonav.training.sac.hybrid_collection import ACTION_SEMANTICS
    versions=manifest.get('versions',{})
    run=manifest.get('run_state',{})
    if (not manifest.get('episode_boundary') or run.get('mode')!='JOINT_TRAINING'
            or versions.get('runner')!='five_behavior_joint_v1'
            or versions.get('observation_semantics')!=REPLAY_SEMANTICS
            or versions.get('action_semantics')!=ACTION_SEMANTICS):
        raise ValueError('native actor source has incompatible checkpoint semantics')
    if (not expected or manifest.get('hashes',{}).get('learner.msgpack')!=expected
            or file_hash(source/'learner.msgpack')!=expected):
        raise ValueError('native actor source learner checksum mismatch')
    origin=versions.get('initialization',{})
    arm=origin.get('actor_critic_recipe')
    if origin.get('kind')!=TRANSFER or not isinstance(arm,dict):
        raise ValueError('native actor source requires an explicit supported model recipe')
    from autonav.planning.sac.actor_factory import diagnostic_actor
    from autonav.planning.sac.critic_factory import diagnostic_critic
    diagnostic_actor(arm,restoring=True);diagnostic_critic(arm,restoring=True)
    updates=run.get('progress',{}).get('updates')
    if type(updates) is not int or updates<1:
        raise ValueError('native actor source update count is invalid')
    return dict(kind=TRANSFER,source=str(source),source_format='native_joint_checkpoint_v1',
        learner_filename='learner.msgpack',learner_sha256=expected,
        source_manifest_sha256=file_hash(manifest_path),inherited_actor_updates=updates,
        source_initialization=origin,actor_critic_recipe=arm,
        replay_transferred=False,critics_transferred=False,actor_optimizer_transferred=False,
        alpha_transferred=False,observation_compatibility='tensor_schema_only_native_command_semantics_require_validation')


def initialization_metadata(config):
    mode = config['initialization']
    if mode == FRESH:
        if config.get('actor_source'):
            raise ValueError('fresh initialization cannot silently load an actor_source')
        return dict(kind=FRESH, inherited_actor_updates=0)
    if mode != TRANSFER:
        raise ValueError('unsupported joint initialization')
    source = (ROOT/config['actor_source']).resolve()
    source_format=config.get('actor_source_format','legacy_online_v1')
    if source_format=='native_joint_checkpoint_v1':
        return native_initialization_metadata(config,source,config.get('actor_source_learner_sha256'))
    if source_format!='legacy_online_v1':
        raise ValueError('unsupported actor source format')
    report_path, learner = source/'report.json', source/'online-learner.msgpack'
    expected = config.get('actor_source_learner_sha256')
    if not expected or file_hash(learner) != expected:
        raise ValueError('actor source learner checksum mismatch')
    report = json.loads(report_path.read_text())
    arm = report['arms']['online']
    if arm.get('status') != 'COMPLETE' or arm.get('learner_sha256') != expected:
        raise ValueError('actor source is not a completed, matching online model')
    required = ('mean_gain','mean_basis','mean_basis_precision','actor_head_layer_norm',
                'mean_coordinate_scale','critic_action_coordinates','zero_q',
                'actor_factory_sha256','critic_factory_sha256','updates')
    if any(k not in arm for k in required):
        raise ValueError('actor source lacks explicit model semantics')
    # Factories validate the historical math implementation hashes too.
    from autonav.planning.sac.actor_factory import diagnostic_actor
    from autonav.planning.sac.critic_factory import diagnostic_critic
    diagnostic_actor(arm, restoring=True)
    diagnostic_critic(arm, restoring=True)
    return dict(kind=TRANSFER, source=str(source), learner_sha256=expected,
                report_sha256=file_hash(report_path), inherited_actor_updates=arm['updates'],
                actor_critic_recipe=arm,
                replay_transferred=False, critics_transferred=False,
                observation_compatibility='tensor_schema_only_native_command_semantics_require_validation')


def initialize_joint(config, *, restore_template=False):
    import jax
    import numpy as np
    from flax import serialization
    from autonav.contracts.observation import CoreObservation
    from autonav.training.sac.learner import initialize
    from autonav.planning.sac.policy import tensor_observation
    metadata = initialization_metadata(config)
    observation = tensor_observation(CoreObservation.empty())
    if metadata['kind'] == FRESH:
        return initialize(observation, config['seed'])
    from autonav.planning.sac.actor_factory import diagnostic_actor
    from autonav.planning.sac.critic_factory import diagnostic_critic
    arm = metadata['actor_critic_recipe']
    state = initialize(observation, config['seed'], actor=diagnostic_actor(arm, restoring=True),
                       critic=diagnostic_critic(arm, restoring=True))
    if restore_template:
        return state  # A native joint checkpoint supplies all state on resume.
    raw = (Path(metadata['source'])/metadata.get('learner_filename','online-learner.msgpack')).read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest() != metadata['learner_sha256']:
        raise ValueError('actor source changed during initialization')
    saved = serialization.msgpack_restore(raw)
    if int(saved['bc_updates']) != 0 or int(saved['updates']) != metadata['inherited_actor_updates']:
        raise ValueError('actor source must be BC0 with the declared update count')
    params = serialization.from_state_dict(state.actor.params, saved['actor']['params'])
    wanted, tree = jax.tree_util.tree_flatten(state.actor.params)
    supplied, other = jax.tree_util.tree_flatten(params)
    if tree != other or any(a.shape != b.shape or a.dtype != b.dtype or
                           not np.isfinite(np.asarray(b)).all() for a,b in zip(wanted,supplied)):
        raise ValueError('actor parameter shape, dtype or finite-value mismatch')
    # Leave step, Adam state, critic/target weights, alpha and replay untouched.
    return state.replace(actor=state.actor.replace(params=jax.device_put(params)))

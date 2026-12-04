"""Actor-only migration rejects incompatible provenance and preserves fresh state."""
import hashlib
import json
from types import SimpleNamespace

from flax import serialization, struct
import jax.numpy as jnp
import numpy as np
import pytest

from autonav.training.sac import five_behavior_initialization as migration


@struct.dataclass
class Actor:
    params: object
    step: int = 0
    opt_state: object = None


@struct.dataclass
class Learner:
    actor: Actor
    critics: object
    updates: int = 0
    bc_updates: int = 0


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    import autonav.planning.sac.actor_factory as actor_factory
    import autonav.planning.sac.critic_factory as critic_factory
    from autonav.training.sac import learner
    monkeypatch.setattr(actor_factory, 'diagnostic_actor', lambda *a, **kw: None)
    monkeypatch.setattr(critic_factory, 'diagnostic_critic', lambda *a, **kw: None)
    fresh = Learner(Actor({'w': jnp.zeros(2)}, opt_state=jnp.zeros(2)), jnp.ones(2))
    old = fresh.replace(actor=Actor({'w': jnp.array([4., 5.])}, step=10000, opt_state=jnp.ones(2)*9),
                        critics=jnp.ones(2)*7, updates=10000)
    monkeypatch.setattr(learner, 'initialize', lambda *a, **kw: fresh)
    arm = dict(status='COMPLETE', mean_gain=.0001, mean_basis='integrated',
               mean_basis_precision='float64', actor_head_layer_norm=True,
               mean_coordinate_scale='raw', critic_action_coordinates='physical_whitened',
               zero_q=True, actor_factory_sha256='actor', critic_factory_sha256='critic', updates=10000)
    config = dict(initialization=migration.TRANSFER, actor_source=str(tmp_path), seed=0)
    def save(state):
        raw = serialization.to_bytes(state)
        (tmp_path/'online-learner.msgpack').write_bytes(raw)
        config['actor_source_learner_sha256'] = hashlib.sha256(raw).hexdigest()
        arm['learner_sha256'] = config['actor_source_learner_sha256']
        (tmp_path/'report.json').write_text(json.dumps({'arms': {'online': arm}}))
    save(old)
    return SimpleNamespace(config=config, old=old, fresh=fresh, arm=arm, save=save)


def test_only_actor_parameters_are_transferred(transfer):
    state = migration.initialize_joint(transfer.config)
    np.testing.assert_array_equal(state.actor.params['w'], [4., 5.])
    np.testing.assert_array_equal(state.actor.opt_state, transfer.fresh.actor.opt_state)
    np.testing.assert_array_equal(state.critics, transfer.fresh.critics)
    assert state.updates == state.bc_updates == state.actor.step == 0
    assert migration.initialize_joint(transfer.config, restore_template=True) is transfer.fresh


@pytest.mark.parametrize('change,match', [
    ('hash', 'checksum'), ('report', 'completed'), ('bc', 'BC0'),
    ('counter', 'update count'), ('shape', 'shape'), ('nan', 'finite')])
def test_reject_incompatible_actor_source(transfer, change, match):
    t = transfer
    if change == 'hash': t.config['actor_source_learner_sha256'] = '0'*64
    elif change == 'report':
        t.arm['status'] = 'RUNNING'; t.save(t.old)
    elif change == 'bc': t.save(t.old.replace(bc_updates=1))
    elif change == 'counter': t.save(t.old.replace(updates=9999))
    elif change == 'shape': t.save(t.old.replace(actor=t.old.actor.replace(params={'w': jnp.zeros(3)})))
    elif change == 'nan': t.save(t.old.replace(actor=t.old.actor.replace(params={'w': jnp.array([1., np.nan])})))
    with pytest.raises(ValueError, match=match): migration.initialize_joint(t.config)


def test_fresh_mode_does_not_silently_transfer(transfer):
    with pytest.raises(ValueError, match='silently'):
        migration.initialization_metadata(dict(transfer.config, initialization=migration.FRESH))


def native_config(transfer, **versions_override):
    from pathlib import Path
    from autonav.training.sac.five_behavior import REPLAY_SEMANTICS
    from autonav.training.sac.hybrid_collection import ACTION_SEMANTICS
    t=transfer;path=Path(t.config['actor_source'])
    (path/'learner.msgpack').write_bytes((path/'online-learner.msgpack').read_bytes())
    versions=dict(runner='five_behavior_joint_v1',observation_semantics=REPLAY_SEMANTICS,
        action_semantics=ACTION_SEMANTICS,
        initialization=dict(kind=migration.TRANSFER,actor_critic_recipe=t.arm))
    versions.update(versions_override)
    manifest=dict(episode_boundary=True,versions=versions,
        run_state=dict(mode='JOINT_TRAINING',progress=dict(updates=10000)),
        hashes={'learner.msgpack':t.config['actor_source_learner_sha256']})
    (path/'manifest.json').write_text(json.dumps(manifest))
    return dict(t.config,actor_source_format='native_joint_checkpoint_v1',
                actor_source_manifest_sha256=hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest())


def test_native_actor_transfer_keeps_fresh_critics_optimizer_and_counters(transfer):
    config=native_config(transfer)
    state=migration.initialize_joint(config)
    np.testing.assert_array_equal(state.actor.params['w'],[4.,5.])
    np.testing.assert_array_equal(state.actor.opt_state,transfer.fresh.actor.opt_state)
    np.testing.assert_array_equal(state.critics,transfer.fresh.critics)
    assert state.updates==state.bc_updates==state.actor.step==0
    metadata=migration.initialization_metadata(config)
    assert metadata['source_format']=='native_joint_checkpoint_v1'
    assert metadata['replay_transferred'] is metadata['critics_transferred'] is False


def test_native_actor_transfer_rejects_wrong_semantics_and_manifest_tampering(transfer):
    config=native_config(transfer,action_semantics='unknown')
    with pytest.raises(ValueError,match='semantics'):migration.initialize_joint(config)
    config=native_config(transfer);config['actor_source_manifest_sha256']='0'*64
    with pytest.raises(ValueError,match='manifest checksum'):migration.initialize_joint(config)


def test_native_actor_transfer_rejects_bc_weights(transfer):
    transfer.save(transfer.old.replace(bc_updates=1))
    with pytest.raises(ValueError,match='BC0'):migration.initialize_joint(native_config(transfer))

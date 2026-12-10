"""Synthetic PPO contract checks; these are not native training runs."""
from types import SimpleNamespace as NS
import numpy as np
import pytest


def test_variable_duration_gae_stops_at_episode_boundaries():
    from autonav.training.ppo.returns import discounted_tick_rewards, decision_gae
    reward, discount = discounted_tick_rewards([1., 2., 3.])
    assert reward == pytest.approx(1+.99*2+.99**2*3)
    assert discount == pytest.approx(.99**3)
    a, returns = decision_gae([1,2,100], [3,4,5], [4,0,6], [.9,.8,.7], [1,0,1], [0,1,0])
    np.testing.assert_allclose(a, [1+.9*4-3+.9*.95*(2-4), 2-4, 100+.7*6-5])
    np.testing.assert_allclose(returns, a+[3,4,5])


def test_collector_credits_forced_ticks_once_and_keeps_live_bootstrap(monkeypatch):
    from autonav.training.ppo import rollout
    from autonav.contracts.planning import Source, Maneuver
    calls = []
    class Token:
        def require_current(self, other):
            assert other is self
    token = Token()
    obs = NS(token=token, action_mask=np.array([True,False,False,False,False]),
        candidate_tokens=['keep',None,None,None,None], validate_selection=lambda a,t: calls.append(('validate',a,t)))
    def boundary(choose=False, sac=True, end=False):
        return NS(token=token, ppo_observation=obs if choose else None,
            needs_ppo_action=choose, needs_sac_action=sac, terminated=end, truncated=False)
    class Env:
        tick=0; frame=0; route=NS(center=np.array([[0.,0.],[100.,0.]]))
        ego=NS(position=np.zeros(2)); token=obs.token
        def _require(self,t): assert t is token
        def ego_at(self,f): return self.ego
        def select(self,a,t): calls.append(('select',a));return NS(accepted=True),boundary()
        def step_waypoints(self,p,t): return self.advance(False)
        def step_forced(self,t): return self.advance(True)
        def advance(self,forced):
            self.tick+=1;self.frame+=1
            b=boundary(choose=self.tick==3,sac=self.tick==3)
            r=NS(sample_valid=True,source=Source.HOLD if forced else Source.NEW,
                executed_command_snapshot=NS(draft=NS(maneuver=Maneuver.KEEP)),
                check_result=NS(valid=True,reason='OK'),event_flags=[],terminal_reason=None)
            return r,b
    monkeypatch.setattr(rollout,'reward_for_tick',lambda *args:NS(sample_valid=True,training=1.,terms={}))
    proposer=lambda *args:calls.append(('sac',))
    selector=NS(select=lambda e,t,p:(p,{}))
    result=rollout.collect_decision(Env(),boundary(choose=True),0,'keep',proposer,selector)
    assert calls.count(('select',0))==1 and calls.count(('sac',))==1
    assert result.delta_ticks==3 and result.bootstrap and not result.episode_end
    assert result.reward==pytest.approx(1+.99+.99**2)
    assert [r['action'] for r in result.trace]==[0,None,None]
    assert [r['forced'] for r in result.trace]==[False,True,True]
    token.scene_id = 'invalid-reward-scene'
    monkeypatch.setattr(rollout,'reward_for_tick',
        lambda *args:NS(sample_valid=False,training=0.,terms={}))
    observed = []
    with pytest.raises(ValueError, match='scene=invalid-reward-scene tick=1 frame=1'):
        rollout.collect_decision(Env(),boundary(choose=True),0,'keep',proposer,selector,
                                 tick_observer=lambda *args:observed.append(args))
    assert not observed  # Invalid data is never credited as a training transition.


def test_masked_ppo_update_uses_frozen_behavior_and_rejects_invalid_batch():
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    from autonav.training.ppo.learner import masked_log_probs, update, Hyperparameters
    def apply(parameters, observations):
        p=parameters['params'];n=observations['action_mask'].shape[0]
        return jnp.broadcast_to(p['logits'],(n,5)),jnp.broadcast_to(p['value'],(n,))
    state=TrainState.create(apply_fn=apply,params={'logits':jnp.zeros(5),'value':jnp.array(0.)},tx=optax.adam(3e-4))
    mask=np.array([[True,True,False,False,False]]*4)
    logp=np.array(masked_log_probs(jnp.zeros((4,5)),mask))
    batch=dict(observations={'action_mask':mask},actions=np.array([0,1,0,1]),
        old_logp=logp[:,0],advantages=np.array([1.,-1.,1.,-1.]),returns=np.array([1.,0.,1.,0.]))
    before=batch['old_logp'].copy()
    new,metrics=update(state,batch,np.random.default_rng(0),Hyperparameters(epochs=2,minibatch=4))
    assert new.step==2 and metrics['optimizer_steps']==2
    assert float(new.params['logits'][0])>float(new.params['logits'][1])
    np.testing.assert_array_equal(batch['old_logp'],before)
    with pytest.raises(ValueError,match='invalid/masked'):
        update(state,dict(batch,actions=np.array([2,1,0,1])),np.random.default_rng(0))
    with pytest.raises(ValueError,match='old_logp'):
        update(state,dict(batch,old_logp=np.full(4,np.nan)),np.random.default_rng(0))


def test_checkpoint_roundtrip_and_corruption_fail_closed(tmp_path):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import serialization
    from flax.training.train_state import TrainState
    from autonav.training.ppo.checkpoint import save, restore_state
    state=TrainState.create(apply_fn=lambda *a:None,params={'w':jnp.array([1.,2.])},tx=optax.adam(3e-4))
    state=state.apply_gradients(grads={'w':jnp.array([.2,.3])})
    key=jax.random.PRNGKey(3);sac='a'*64
    path=save(tmp_path/'checkpoint',state,key,dict(frozen_sac_learner_sha256=sac))
    restored,rng=restore_state(path,state,key,sac)
    assert serialization.to_bytes(restored)==serialization.to_bytes(state)
    np.testing.assert_array_equal(rng,key)
    with pytest.raises(ValueError,match='frozen SAC'):
        restore_state(path,state,key,'b'*64)
    (path/'state.msgpack').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='SHA-256'):
        restore_state(path,state,key,sac)


def test_native_preparation_records_overrides_without_training_or_config_edit():
    import hashlib
    from autonav.paths import repository_root
    from autonav.training.ppo.configuration import prepare
    root=repository_root();path=root/'configs/training/ppo_sac.json'
    if not (root/'outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json').is_file():
        pytest.skip('native manifest unavailable')
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    plan=prepare(path,seed=1,updates=1,current_lane_bounds_trial=True)
    assert plan['configuration_overrides']==dict(seed=1,updates=1,current_lane_bounds_trial=True)
    assert plan['seed']==1 and plan['configuration']['updates']==1
    assert all(r['split']=='train' for r in plan['rows'])
    assert plan['training_updates']==plan['physical_ticks']==0
    assert plan['status']=='PREPARED_NOT_RUN' and not plan['denominator']['independent_test_ready']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    assert plan['input_sha256'][str(path)]==before
    with pytest.raises(ValueError,match='seed'):
        prepare(path,seed=-1)


def test_training_execution_trials_are_explicit_and_evaluation_inherits_them(tmp_path):
    import json
    from autonav.paths import repository_root
    from autonav.training.ppo.configuration import prepare
    from autonav.evaluation.ppo_sac import prepare as evaluate
    root=repository_root();path=root/'configs/training/ppo_sac.json'
    if not (root/'outputs/sac_deadline_rootcause_20261201/ordered-follow-manifest/manifest.json').is_file():
        pytest.skip('native manifest unavailable')
    before=path.read_bytes()
    plan=prepare(path,updates=1,minimum_sweep_interval_s=.001,footprint_refinement_trial=True)
    assert plan['configuration']['minimum_sweep_interval_s']==.001
    assert plan['footprint_refinement_trial'] is True
    assert path.read_bytes()==before and plan['training_updates']==0
    execution=dict(plan['execution_configuration'],minimum_sweep_interval_s=.001,footprint_refinement_trial=True)
    config=tmp_path/'evaluation.json';config.write_text(json.dumps(execution))
    args=[config,root/execution['manifest'],plan['ppo_checkpoint'],plan['sac_checkpoint']]
    inherited=evaluate(*args,limit=1)
    assert inherited['minimum_sweep_interval_s']==.001 and inherited['footprint_refinement_trial']
    explicit=evaluate(*args,limit=1,minimum_sweep_interval_s=.002,footprint_refinement=False)
    assert explicit['minimum_sweep_interval_s']==.002 and not explicit['footprint_refinement_trial']


@pytest.mark.parametrize('collect_only',[1,0])
def test_synthetic_runner_collection_or_update_preserves_sac(tmp_path,collect_only):
    import hashlib
    import json
    from pathlib import Path
    from autonav.paths import repository_root
    from tests.five_behavior.scenes import scene
    from autonav.training.ppo.runner import run
    from autonav.training.ppo.learner import Hyperparameters
    from dataclasses import asdict
    root=repository_root();execution=json.loads((root/'configs/evaluation/ppo_sac.json').read_text())
    if not (root/execution['ppo_checkpoint']/'state.msgpack').is_file():
        pytest.skip('local checkpoints unavailable')
    scenario=scene();raw=scenario.SerializeToString();proto=tmp_path/'synthetic.pb';proto.write_bytes(raw)
    row=dict(proto_path=str(proto),raw_sha256=hashlib.sha256(raw).hexdigest(),scene_id=scenario.scenario_id,start_frame=2)
    # Two decisions are a synthetic unit-test budget, not a native training
    # configuration override (prepare enforces the approved 2048 decisions).
    plan=dict(scope='PPO_TRAINING_FROZEN_SAC',configuration=dict(updates=1,rollout_decisions=2,
        current_lane_bounds_trial=False,minimum_sweep_interval_s=.001,footprint_refinement_trial=True),execution_configuration=execution,input_sha256={str(proto):row['raw_sha256']},
        seed=0,hyperparameters=asdict(Hyperparameters()),gamma=.99,gae_lambda=.95,
        ppo_checkpoint=str(root/execution['ppo_checkpoint']),sac_checkpoint=str(root/execution['sac_checkpoint']),
        training_updates=0,sac_updates=0,physical_ticks=0,decisions=0,rows=[row],
        source_sha256={},code_head='synthetic-test',code_uncommitted=True,
        denominator=dict(train_scenes=1,train_conditions=1,independent_test_ready=False))
    report=run(plan,tmp_path/'run',collect_only=collect_only)
    assert report['status']==('COLLECTION_BUDGET_COMPLETE' if collect_only else 'TRAINING_BUDGET_COMPLETE')
    assert report['decisions']==(1 if collect_only else 2) and report['physical_ticks']>0
    assert report['training_updates']==(0 if collect_only else 1) and report['sac_updates']==0
    assert report['inputs_unchanged'] and report['sac_parameters_unchanged']
    assert report['minimum_sweep_interval_s']==.001 and report['footprint_refinement_trial']
    from autonav.safety.trajectory import _minimum_sweep_interval
    assert _minimum_sweep_interval.get()==.002  # trial must not leak to another run
    decisions=[json.loads(line) for line in (tmp_path/'run/decisions.jsonl').read_text().splitlines()]
    assert sum(v['selected'] for v in report['action_coverage'].values())==report['decisions']
    for decision in decisions:
        probabilities=np.asarray(decision['action_probabilities'])
        mask=np.asarray(decision['action_mask'])
        assert probabilities.sum()==pytest.approx(1.,abs=1e-6)
        assert (probabilities[~mask]==0).all()
        assert np.log(probabilities[decision['action']])==pytest.approx(decision['behavior_log_prob'],abs=1e-6)
        assert decision['policy_update']==0 and decision['start_frame']==2
    if collect_only:
        assert report['latest_checkpoint'] is None
        assert report['final_ppo_parameter_sha256']==report['initial_ppo_parameter_sha256']
    else:
        assert report['final_ppo_parameter_sha256']!=report['initial_ppo_parameter_sha256']
        from autonav.decision.ppo.policy import FiveBehaviorPolicy
        from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
        checkpoint=Path(report['latest_checkpoint'])
        execution_saved=json.loads((checkpoint/'evaluation.json').read_text())
        assert execution_saved['minimum_sweep_interval_s']==.001 and execution_saved['footprint_refinement_trial']
        learned=FiveBehaviorPolicy(checkpoint,specification=checkpoint/'model_identity.json')
        env=FiveBehaviorEnvironment(root/execution['environment_configuration'])
        b=env.reset(scene(),seed=0)
        assert np.isfinite(learned.evaluate(b.ppo_observation).logits).all()
        from flax import serialization
        assert hashlib.sha256(serialization.to_bytes(learned._parameters)).hexdigest()!=report['initial_ppo_parameter_sha256']


def test_multiple_lane_rear_comparison_cannot_start_training(tmp_path):
    import json
    from pathlib import Path
    from autonav.training.ppo.configuration import prepare
    config=json.loads(Path('configs/training/ppo_sac.json').read_text())
    evaluation=json.loads(Path(config['evaluation_configuration']).read_text())
    evaluation['environment_configuration']='configs/environment/mapped_lane_rears_comparison.json'
    path=tmp_path/'evaluation.json';path.write_text(json.dumps(evaluation))
    config['evaluation_configuration']=str(path)
    path=tmp_path/'training.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='not approved for training'):
        prepare(path)


def test_value_reset_preserves_actor_and_fresh_optimizer():
    import jax
    from autonav.training.ppo.learner import create_state, initialize_from_policy
    from autonav.decision.ppo.networks import stack_observations
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from tests.five_behavior.scenes import scene
    env=FiveBehaviorEnvironment('configs/environment/five_behavior_development.json')
    inputs=stack_observations([env.reset(scene(),seed=0).ppo_observation])
    old=create_state(jax.random.PRNGKey(7),inputs)
    fresh=create_state(jax.random.PRNGKey(9),inputs)
    transferred=initialize_from_policy(fresh,old.params,reset_value=True)
    before,_=old.apply_fn({'params':old.params},inputs)
    after,_=transferred.apply_fn({'params':transferred.params},inputs)
    np.testing.assert_array_equal(before,after)
    assert int(transferred.step)==0
    for a,b in zip(jax.tree_util.tree_leaves(fresh.opt_state),jax.tree_util.tree_leaves(transferred.opt_state)):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(jax.tree_util.tree_leaves(fresh.params['value']),jax.tree_util.tree_leaves(transferred.params['value'])):
        np.testing.assert_array_equal(a,b)
    assert any(not np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(old.params['value']),jax.tree_util.tree_leaves(transferred.params['value'])))


def test_experimental_train_pool_and_validation_leak_rejection(tmp_path):
    import json
    from pathlib import Path
    from autonav.training.ppo.configuration import prepare
    path=Path('configs/training/ppo_avoid_learning.json')
    plan=prepare(path)
    assert plan['denominator']['train_conditions']==9
    assert plan['denominator']['train_scenes']==9
    assert all(r['split']=='train' for r in plan['rows'])
    assert plan['initialization']=='actor_shared_reset_value'
    config=json.loads(path.read_text())
    config['train_conditions']=[dict(scene_id='fee3128d7a67af59',start_frame=2)]
    wrong=tmp_path/'training.json';wrong.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='existing train'):
        prepare(wrong)
    config['train_conditions']=[config['train_conditions'][0]]*2
    wrong.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='distinct existing train'):
        prepare(wrong)


def test_train_diagnostic_requires_explicit_cases(tmp_path):
    import json
    from pathlib import Path
    from autonav.evaluation.ppo_sac import prepare
    c=json.loads(Path('configs/evaluation/ppo_avoid_learning.json').read_text())
    c['diagnostic_split']='train'
    p=tmp_path/'evaluation.json';p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='explicit frozen diagnostic'):
        prepare(p,c['manifest'],c['ppo_checkpoint'],c['sac_checkpoint'])

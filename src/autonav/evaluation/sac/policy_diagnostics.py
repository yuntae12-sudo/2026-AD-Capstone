"""Frozen-policy branch-Q and sampled-return diagnostics.

Collection provenance remains an injected experiment-specific audit. This
module owns reconstruction, inference and report generation, never learning.
CLI paths identify their own source; shared implementation hashes are separate.
"""
import argparse
import json
from pathlib import Path

from autonav.evaluation.sac.diagnostics import select_cases, discounted_terms


def main_branch_q(*, audit, audit_file, entrypoint_file, description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    for name in ("diagnostic", "states-from", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.samples <= 32:
        parser.error("samples must be 1..32")
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import serialization
    from autonav.planning.sac.actor_factory import diagnostic_actor
    from autonav.contracts.observation import CoreObservation
    from autonav.provenance import file_hash
    from autonav.training.sac.learner import initialize
    from autonav.planning.sac.policy import tensor_observation, proposal_from_action, Policy
    from autonav.training.sac.replay import Replay
    from autonav.planning.sac.observation import pack_observation
    from autonav.training.sac.collector import collect_step
    from autonav.training.sac.runtime import versions, selected_scenes, write_report
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.planning.sac.critic_factory import diagnostic_critic, critic_factory_hash
    from autonav.evaluation.sac.diagnostics import fork_environment, observation_fingerprint
    from autonav.evaluation.sac.diagnostics import branch_history_indices

    version = versions(args.manifest)
    source = json.loads((args.diagnostic / "report.json").read_text())
    assert source["status"] == "COMPLETE" and source["versions"] == version
    model_check = audit(args.diagnostic, args.manifest)
    origin = json.loads((args.states_from / "report.json").read_text())
    assert origin["status"] == "COMPLETE" and origin["versions"] == version
    storage_check = audit(args.states_from, args.manifest)
    rows = [json.loads(line) for line in (args.states_from / "ticks.jsonl").read_text().splitlines()]
    selected = select_cases(rows)
    replay = Replay.load(args.states_from / "replay.npz", version)
    a = replay.arrays
    arm = source["arms"]["online"]
    weights = args.diagnostic / "online-learner.msgpack"
    assert file_hash(weights) == arm["learner_sha256"]
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    report = dict(status="RUNNING", qualified=False,
                  scope="ACTUAL_CURRENT_POLICY_AT_COLLECTED_TRAIN_BRANCH_FAILURES",
                  versions=version, script_sha256=file_hash(entrypoint_file),
                  diagnostic_core_sha256=file_hash(__file__),
                  diagnostic_helpers_sha256=file_hash(Path(__file__).with_name("diagnostics.py")),
                  reconstruction_sha256=file_hash(Path(entrypoint_file).with_name("sac_branch_reconstruction.py")),
                  critic_factory_sha256=critic_factory_hash(),
                  critic_action_coordinates=arm.get("critic_action_coordinates", "raw"),
                  diagnostic_sha256=file_hash(args.diagnostic / "report.json"),
                  model_sha256=file_hash(weights), replay_sha256=model_check["replay_sha256"],
                  states_source_sha256=file_hash(args.states_from / "report.json"),
                  states_replay_sha256=storage_check["replay_sha256"],
                  collection_audit_adapter_sha256=file_hash(audit_file),
                  selected_trace_indices=selected, samples=args.samples, cases=[],
                  missing_providers=sorted({"fixed_keep", "fixed_follow"} - set(selected)),
                  note="First actual terminal branch per provider, selected before Q. Same parent state re-executed using recorded main actions. Mean and stochastic actions use the actual Policy inference path. Q-minus-reward is a terminal error ONLY when this alternative action actually terminates. No replay or weight writes.")
    write_report(args.output, report)
    try:
        with jax.default_device(gpu):
            state = initialize(tensor_observation(CoreObservation.empty()), source["seed"],
                               actor=diagnostic_actor(arm, restoring=True),
                               critic=diagnostic_critic(arm, restoring=True))
            state = jax.device_put(serialization.from_bytes(state, weights.read_bytes()), gpu)
            assert int(state.updates) == source["updates"] and int(state.bc_updates) == 0
            mean_policy = Policy(state.actor, deterministic=True)
            sample_policy = Policy(state.actor, seed=77119)
            @jax.jit
            def qvalue(obs, raw):
                return jnp.minimum(state.q1.apply_fn({"params": state.q1.params}, obs, raw),
                                   state.q2.apply_fn({"params": state.q2.params}, obs, raw))
        scenes = {(r["scene_id"], r["provider"]): path for r, path in selected_scenes(args.manifest, "train")}
        for provider, trace_ix in selected.items():
            row = rows[trace_ix]
            ix = 5000 + trace_ix
            parent_rows = [(i, rows[i]) for i in branch_history_indices(rows, trace_ix)]
            assert parent_rows[0][1]["pre_tick"] == 0
            with jax.default_device(cpu):
                env = SACPlanningEnvironment()
                boundary = env.reset(parse_scenario(scenes[(row["scene_id"], provider)].read_bytes()),
                                     seed=origin["seed"], provider_spec=provider)
                for parent_i, parent in parent_rows:
                    assert env.tick == parent["pre_tick"]
                    pi = 5000 + parent_i
                    packed = pack_observation(boundary.sac_observation)
                    np.testing.assert_allclose(packed[0], a["obs"][pi], atol=1e-6, rtol=0)
                    np.testing.assert_array_equal(packed[1], a["fields"][pi])
                    np.testing.assert_array_equal(packed[2], a["items"][pi])
                    if parent_i == trace_ix:
                        break
                    step = collect_step(env, boundary,
                                        lambda e, t: proposal_from_action(e, t, a["raw_u"][pi]))
                    np.testing.assert_allclose(step.reward.training, a["reward"][pi], atol=1e-8, rtol=0)
                    assert not (step.result.terminated or step.result.truncated)
                    boundary = step.boundary
            with jax.default_device(gpu):
                obs = tensor_observation(boundary.sac_observation)
                actions = [("stored_branch", a["raw_u"][ix]),
                           ("current_mean", mean_policy.action(boundary.sac_observation))]
                actions += [(f"sample{k}", sample_policy.action(boundary.sac_observation)) for k in range(args.samples)]
                q_values = [float(np.asarray(qvalue(obs, jax.device_put(raw[None], gpu)))[0]) for _, raw in actions]
            case = dict(scene_id=row["scene_id"], provider=provider, trace_index=trace_ix,
                        replay_index=ix, tick=env.tick, parent_episode_uid=row["episode_uid"], actions={})
            report["cases"].append(case)
            with jax.default_device(cpu):
                before = observation_fingerprint(env._boundary().sac_observation)
                for (name, raw), q in zip(actions, q_values):
                    branch = fork_environment(env)
                    step = collect_step(branch, boundary,
                                        lambda e, t: proposal_from_action(e, t, raw))
                    assert step.transition is not None
                    value = dict(q=q, reward=step.reward.training, bootstrap=step.transition.bootstrap,
                                 outcome=step.result.terminal_reason.value if step.result.terminal_reason else None,
                                 check_valid=step.result.check_result.valid, check_reason=step.result.check_result.reason,
                                 source=step.result.source.value, raw_u=np.asarray(raw).tolist(),
                                 next_observation_sha256=observation_fingerprint(step.boundary.sac_observation),
                                 terminal_q_error=None if step.transition.bootstrap else q-step.reward.training)
                    case["actions"][name] = value
                    if name == "stored_branch":
                        np.testing.assert_allclose(step.reward.training, a["reward"][ix], atol=1e-8, rtol=0)
                        packed = pack_observation(step.boundary.sac_observation)
                        np.testing.assert_allclose(packed[0], a["next_obs"][ix], atol=1e-6, rtol=0)
                        np.testing.assert_array_equal(packed[1], a["next_fields"][ix])
                        np.testing.assert_array_equal(packed[2], a["next_items"][ix])
                        assert step.transition.bootstrap == a["bootstrap"][ix]
                    assert observation_fingerprint(env._boundary().sac_observation) == before
                    write_report(args.output, report)
            print(json.dumps({k: v for k, v in case.items() if k != "actions"}), flush=True)
        assert versions(args.manifest) == version and file_hash(weights) == report["model_sha256"]
        assert file_hash(args.diagnostic / "replay.npz") == report["replay_sha256"]
        assert file_hash(args.states_from / "replay.npz") == report["states_replay_sha256"]
        assert file_hash(args.states_from / "report.json") == report["states_source_sha256"]
        assert serialization.to_bytes(state) == weights.read_bytes()
        report["status"] = "COMPLETE"
    except BaseException as exc:
        report.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_report(args.output, report)

def main_soft_returns(*, audit, audit_file, entrypoint_file, description, argv=None):
    p=argparse.ArgumentParser(description=description)
    for n in ['diagnostic','states-from','reference-probe','manifest','output']:
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--replicates',type=int,default=4)
    args=p.parse_args(argv)
    if not 1<=args.replicates<=8:p.error('replicates must be1..8')
    if args.output.exists():raise FileExistsError(args.output)
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import serialization
    from autonav.planning.sac.actor_factory import diagnostic_actor
    from autonav.contracts.observation import CoreObservation
    from autonav.provenance import file_hash
    from autonav.training.sac.learner import initialize
    from autonav.planning.sac.networks import sample_action, observation_speed
    from autonav.planning.sac.policy import Policy, tensor_observation, proposal_from_action
    from autonav.training.sac.replay import Replay
    from autonav.planning.sac.observation import pack_observation
    from autonav.training.sac.collector import collect_step
    from autonav.training.sac.runtime import versions, selected_scenes, write_report
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.planning.sac.critic_factory import diagnostic_critic, critic_factory_hash
    from autonav.evaluation.sac.diagnostics import fork_environment, observation_fingerprint
    version=versions(args.manifest)
    source=json.loads((args.diagnostic/'report.json').read_text())
    origin=json.loads((args.states_from/'report.json').read_text())
    ref=json.loads(args.reference_probe.read_text())
    assert source['status']==origin['status']==ref['status']=='COMPLETE'
    assert source['versions']==origin['versions']==ref['versions']==version
    assert ref['model_sha256']==origin['arms']['online']['learner_sha256']
    assert ref['diagnostic_sha256']==file_hash(args.states_from/'report.json')
    audit(args.diagnostic,args.manifest);audit(args.states_from,args.manifest)
    rows=[json.loads(x) for x in (args.states_from/'ticks.jsonl').read_text().splitlines()]
    selected=[c for c in ref['cases'] if c['selection_role']=='accepted_predecessor']
    assert len(selected)==2 and {c['provider'] for c in selected}=={'fixed_keep','fixed_follow'}
    a=Replay.load(args.states_from/'replay.npz',version).arrays
    arm=source['arms']['online'];weights=args.diagnostic/'online-learner.msgpack'
    assert file_hash(weights)==arm['learner_sha256']
    cpu,gpu=jax.devices('cpu')[0],jax.devices('gpu')[0]
    args.output.mkdir(parents=True)
    report=dict(status='RUNNING',qualified=False,scope='FROZEN_POLICY_SAMPLED_SOFT_RETURNS',versions=version,
        script_sha256=file_hash(entrypoint_file),
        diagnostic_core_sha256=file_hash(__file__),
        diagnostic_helpers_sha256=file_hash(Path(__file__).with_name("diagnostics.py")),critic_factory_sha256=critic_factory_hash(),
        collection_audit_adapter_sha256=file_hash(audit_file),
        source_diagnostic_sha256=file_hash(args.diagnostic/'report.json'),model_sha256=file_hash(weights),
        replay_sha256=file_hash(args.diagnostic/'replay.npz'),states_source_sha256=file_hash(args.states_from/'report.json'),
        states_replay_sha256=file_hash(args.states_from/'replay.npz'),reference_probe_sha256=file_hash(args.reference_probe),
        selected_trace_indices=[c['trace_index'] for c in selected],replicates=args.replicates,cases=[],
        note='Two previously selected train states; no Q-based case selection. Mean first action has no entropy term. Frozen original Policy Gaussian suffix includes contract ell (not raw log_pi); no critic bootstrap at actual terminal. Same replicate seeds across states/models are paired, not independent scenes. Small MC estimates, not exact expected Q. No teacher, replay writes or learner updates.')
    path=args.output/'report.json';write_report(path,report)
    try:
        with jax.default_device(gpu):
            state=initialize(tensor_observation(CoreObservation.empty()),source['seed'],
                actor=diagnostic_actor(arm,restoring=True),
                critic=diagnostic_critic(arm,restoring=True))
            state=jax.device_put(serialization.from_bytes(state,weights.read_bytes()),gpu)
            assert int(state.updates)==source['updates'] and int(state.bc_updates)==0
            mean_policy=Policy(state.actor,deterministic=True)
            alpha=float(jnp.exp(state.log_alpha));report['alpha']=alpha
            @jax.jit
            def qvalue(obs,raw):
                return jnp.minimum(state.q1.apply_fn({'params':state.q1.params},obs,raw),state.q2.apply_fn({'params':state.q2.params},obs,raw))
        scenes={(r['scene_id'],r['provider']):p for r,p in selected_scenes(args.manifest,'train')}
        for fixed in selected:
            row=rows[fixed['trace_index']]
            assert row['lineage']['kind']=='main' and row['check_valid'] and row['pre_tick']==fixed['tick']
            parent_rows=[(i,r) for i,r in enumerate(rows) if r['lineage']['kind']=='main' and r['episode_uid']==row['episode_uid'] and r['pre_tick']<=row['pre_tick']]
            assert parent_rows[0][1]['pre_tick']==0
            with jax.default_device(cpu):
                env=SACPlanningEnvironment();boundary=env.reset(parse_scenario(scenes[(row['scene_id'],row['provider'])].read_bytes()),seed=origin['seed'],provider_spec=row['provider'])
                for i,parent in parent_rows:
                    ix=5000+i;assert env.tick==parent['pre_tick']
                    packed=pack_observation(boundary.sac_observation)
                    np.testing.assert_allclose(packed[0],a['obs'][ix],atol=1e-6,rtol=0)
                    np.testing.assert_array_equal(packed[1],a['fields'][ix]);np.testing.assert_array_equal(packed[2],a['items'][ix])
                    if parent['pre_tick']==row['pre_tick']:break
                    step=collect_step(env,boundary,lambda e,t:proposal_from_action(e,t,a['raw_u'][ix]))
                    np.testing.assert_allclose(step.reward.training,a['reward'][ix],atol=1e-8,rtol=0)
                    assert step.transition is not None and step.transition.bootstrap
                    boundary=step.boundary
            before=observation_fingerprint(boundary.sac_observation)
            original_state,original_memory,original_token=env._state,env.memory,env.token
            with jax.default_device(gpu):
                mean=mean_policy.action(boundary.sac_observation)
                q=float(np.asarray(qvalue(tensor_observation(boundary.sac_observation),jnp.asarray(mean[None])))[0])
            case=dict(scene_id=row['scene_id'],provider=row['provider'],tick=env.tick,source_trace_index=fixed['trace_index'],observation_sha256=before,
                      mean_raw_u=mean.tolist(),mean_first_action_q=q,rollouts=[])
            report['cases'].append(case);write_report(path,report)
            for rep in range(args.replicates):
                seed=88019+rep
                with jax.default_device(gpu):policy=Policy(state.actor,seed=seed)
                branch=fork_environment(env);current=boundary
                plain=entropy=0.;rejected=braking=stopped=0
                trace=args.output/f"{row['provider']}-rep{rep}.jsonl"
                with trace.open('x') as f:
                    for index in range(200):
                        ell=0.
                        if index==0:raw=mean
                        else:
                            with jax.default_device(gpu):
                                obs=tensor_observation(current.sac_observation)
                                mu,rho=policy.forward({'params':state.actor.params},obs)
                                _,key=jax.random.split(policy.rng)
                                raw=policy.action(current.sac_observation)
                                u,l,_=sample_action(mu,rho,observation_speed(obs),key)
                                np.testing.assert_array_equal(raw,np.asarray(u[0]))
                                ell=float(np.asarray(l)[0])
                        with jax.default_device(cpu):
                            step=collect_step(branch,current,lambda e,t:proposal_from_action(e,t,raw))
                        if step.transition is None:raise ValueError('invalid actual transition')
                        rp,en=discounted_terms(step.reward.training,ell,index,alpha,step.transition.delta_ticks)
                        plain+=rp;entropy+=en
                        rejected+=int(not step.result.check_result.valid)
                        braking+=int(step.result.source.value in ('BRAKE','EMERGENCY'))
                        stopped+=int(branch.ego.speed<.1)
                        f.write(json.dumps(dict(index=index,pre_tick=step.result.pre_token.sim_tick,raw_u=np.asarray(raw).tolist(),ell=ell,
                            entropy_included=index>0,reward=step.reward.training,discounted_reward=rp,discounted_entropy_bonus=en,
                            check_valid=step.result.check_result.valid,check_reason=step.result.check_result.reason,source=step.result.source.value,
                            bootstrap=step.transition.bootstrap,outcome=step.result.terminal_reason.value if step.result.terminal_reason else None,
                            next_observation_sha256=observation_fingerprint(step.boundary.sac_observation)))+'\n')
                        current=step.boundary
                        if not step.transition.bootstrap:break
                    else:raise ValueError('actual contract terminal not reached in200steps')
                assert env._state is original_state and env.memory==original_memory and env.token==original_token
                assert observation_fingerprint(env._boundary().sac_observation)==before
                value=dict(replicate=rep,seed=seed,ticks=index+1,outcome=step.result.terminal_reason.value,
                    discounted_reward=plain,discounted_entropy_bonus=entropy,soft_return=plain+entropy,
                    q_minus_sampled_soft_return=q-plain-entropy,rejected=rejected,braking=braking,stationary=stopped,
                    trace_file=trace.name,trace_sha256=file_hash(trace))
                case['rollouts'].append(value);write_report(path,report);print(json.dumps(dict(provider=row['provider'],**value)),flush=True)
            values=np.array([x['soft_return'] for x in case['rollouts']])
            case['summary']=dict(mean_soft_return=float(values.mean()),min_soft_return=float(values.min()),max_soft_return=float(values.max()),
                sample_std=None if len(values)<2 else float(values.std(ddof=1)),q_minus_mean_sampled_soft_return=q-float(values.mean()))
            write_report(path,report)
        assert versions(args.manifest)==version and file_hash(weights)==report['model_sha256']
        assert file_hash(args.diagnostic/'replay.npz')==report['replay_sha256']
        assert file_hash(args.states_from/'replay.npz')==report['states_replay_sha256']
        assert serialization.to_bytes(state)==weights.read_bytes()
        report['status']='COMPLETE'
    except BaseException as exc:
        report.update(status='FAILED',error=f'{type(exc).__name__}: {exc}');raise
    finally:write_report(path,report)

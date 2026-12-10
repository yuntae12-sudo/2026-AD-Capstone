"""Audit recorded PPO credit assignment; optionally probe initial observations.

No optimizer, action forcing, physics stepping or protocol changes. The output
separates observed gradients' inputs from hypotheses about driving performance.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from autonav.io import write_json
from autonav.training.ppo.returns import decision_gae, discounted_tick_rewards

NAMES = ('KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe-initial', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('a fresh output directory is required')
    hashes = {}

    def read(path, lines=False):
        path = Path(path).resolve(); raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        return [json.loads(x) for x in raw.splitlines() if x.strip()] if lines else json.loads(raw)

    report = read(args.training_run/'report.json')
    for p,h in report['input_sha256'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
        hashes[str(Path(p).resolve())]=h
    changed_sources=[]
    for p,h in report['source_sha256'].items():
        actual=hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None
        if actual!=h:changed_sources.append(dict(path=str(Path(p).resolve()),recorded=h,current=actual))
        if actual is not None:hashes[str(Path(p).resolve())]=actual
    decisions = read(args.training_run/'decisions.jsonl', True)
    ticks = read(args.training_run/'ticks.jsonl', True)
    assert report['status'] == 'TRAINING_BUDGET_COMPLETE'
    assert len(decisions) == report['decisions'] and len(ticks) == report['physical_ticks']
    episodes = {e['episode_index']: e for e in report['episodes']}
    by_episode = defaultdict(dict)
    for t in ticks:
        assert t['tick'] not in by_episode[t['episode_index']]
        by_episode[t['episode_index']][t['tick']] = t
    covered = set(); lateral = []; updates = []; rows = []
    rollout = report['configuration']['rollout_decisions']
    for start in range(0, len(decisions), rollout):
        ds = decisions[start:start+rollout]
        assert len(ds) == rollout
        advantage, returns = decision_gae(*[[d[k] for d in ds] for k in
            ('reward', 'value', 'next_value', 'discount', 'bootstrap', 'episode_end')], report['gae_lambda'])
        a32 = advantage.astype(np.float32)
        normalized = (a32-a32.mean())/max(float(a32.std()), 1e-8)
        # Realized Monte Carlo return is only known for complete episodes.
        mc = {}; carry = 0.; known = False
        for j in range(len(ds)-1, -1, -1):
            d = ds[j]
            if d['episode_end']:
                carry = 0.; known = True
            if known:
                carry = d['reward'] + d['discount']*carry
                mc[j] = carry
        action_stats = {}
        for action, name in enumerate(NAMES):
            ids = [j for j,d in enumerate(ds) if d['action'] == action]
            available = [d for d in ds if d['action_mask'][action]]
            action_stats[name] = dict(selected=len(ids), available=len(available),
                expected_samples=sum(d['action_probabilities'][action] for d in available),
                raw_negative=sum(float(advantage[j])<0 for j in ids),
                normalized_negative=sum(float(normalized[j])<0 for j in ids),
                positive_to_negative=sum(bool(advantage[j]>0 and normalized[j]<0) for j in ids),
                mean_raw_advantage=float(advantage[ids].mean()) if ids else None,
                mean_normalized_advantage=float(normalized[ids].mean()) if ids else None,
                unique_selected_scenes=len({ds[j]['scene_id'] for j in ids}),
                unique_available_scenes=len({d['scene_id'] for d in available}),
                mean_decision_ticks=float(np.mean([ds[j]['delta_ticks'] for j in ids])) if ids else None,
                complete_episode_value_bias=float(np.mean([ds[j]['value']-mc[j] for j in ids if j in mc]))
                    if any(j in mc for j in ids) else None)
        updates.append(dict(update=start//rollout+1, mean_advantage=float(a32.mean()),
            std_advantage=float(a32.std()), actions=action_stats,
            optimizer=report['updates'][start//rollout]))
        for j,d in enumerate(ds):
            assert d['action_mask'][d['action']] and len(d['action_mask']) == 5
            assert abs(sum(d['action_probabilities'])-1)<1e-6
            assert abs(np.log(d['action_probabilities'][d['action']])-d['behavior_log_prob'])<1e-5
            span = [by_episode[d['episode_index']][i] for i in
                    range(d['start_tick']+1,d['start_tick']+d['delta_ticks']+1)]
            for t in span:
                key=(d['episode_index'],t['tick']);assert key not in covered;covered.add(key)
            reward, discount = discounted_tick_rewards([t['reward'] for t in span], report['gamma'])
            assert np.isclose(reward,d['reward'],atol=1e-10,rtol=1e-10)
            assert np.isclose(discount,d['discount'],atol=1e-12,rtol=1e-12)
            row=dict(decision=start+j,**d,raw_advantage=float(advantage[j]),
                normalized_advantage=float(normalized[j]),gae_return=float(returns[j]),
                realized_return=mc.get(j),episode_outcome=episodes.get(d['episode_index'],{}).get('outcome'),
                rejections=sum(not t['check_valid'] for t in span),
                source_counts=dict(Counter(t['source'] for t in span)),
                reject_reasons=dict(Counter(t['check_reason'] for t in span if not t['check_valid'])))
            rows.append(row)
            if d['action'] in (2,3): lateral.append(row)
    assert len(covered) == len(ticks)
    assert {name:dict(available=sum(u['actions'][name]['available'] for u in updates),
                      selected=sum(u['actions'][name]['selected'] for u in updates)) for name in NAMES} == report['action_coverage']
    args.output.mkdir(parents=True)
    with (args.output/'decisions.jsonl').open('x') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    result=dict(status='VERIFIED_LOG_AUDIT',decisions=len(decisions),physical_ticks=len(ticks),
        completed_episodes=len(episodes),partial_episode=report.get('current_episode'),
        updates=updates,lateral_decisions=lateral,physics_steps=0,optimizer_updates=0,
        interpretation=['Normalization is the existing PPO estimator, not an identified implementation bug.',
            'Negative centered advantages do not establish that an action is objectively worse.',
            'Episode outcomes after a decision are not that maneuver completion labels.',
            'Monte Carlo value residuals use the observed behavior, not counterfactual optimal actions.'])
    if args.probe_initial:
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        from autonav.decision.ppo.policy import FiveBehaviorPolicy
        from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
        from autonav.scenarios.five_behavior_selection import at_frame
        from autonav.scenarios.womd20 import parse_scenario
        old=Path('outputs/ppo_sac_service_training_run/checkpoints/update-000004')
        new=Path(report['latest_checkpoint'])
        specifications=dict(initial=Path(report['execution_configuration']['ppo_specification']),
            reference=old/'model_identity.json',retrained=new/'model_identity.json')
        checkpoints=dict(initial=Path(report['ppo_checkpoint']),reference=old,retrained=new)
        models={name:FiveBehaviorPolicy(p,specification=specifications[name]) for name,p in checkpoints.items()}
        for name,p in checkpoints.items():
            for f in (p/'state.msgpack',p/'metadata.json',specifications[name]):
                hashes[str(f.resolve())]=hashlib.sha256(f.read_bytes()).hexdigest()
        cohorts={'train':report['rows']}
        # Execution reports contain resolved, verified proto paths; selection
        # manifests intentionally store portable scene records instead.
        cohorts['validation'] = sum([read(Path('outputs')/name/'report.json')['rows'] for name in
            ('ppo_retrained_general_run','ppo_retrained_lateral_run')],[])
        probe=[]
        for split,scenes in cohorts.items():
            for row in scenes:
                raw=Path(row['proto_path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==row['raw_sha256']
                hashes[str(Path(row['proto_path']).resolve())]=row['raw_sha256']
                env=FiveBehaviorEnvironment(report['execution_configuration']['environment_configuration'])
                boundary=env.reset(at_frame(parse_scenario(raw),row['start_frame']),seed=0)
                mask=boundary.ppo_observation.action_mask;values={}
                for name,model in models.items():
                    prediction=model.evaluate(boundary.ppo_observation)
                    v=np.where(mask,np.exp(prediction.logits-max(prediction.logits[mask])),0);v/=v.sum()
                    values[name]=dict(action=prediction.action,probabilities=v.tolist(),value=prediction.value)
                probe.append(dict(split=split,scene_id=row['scene_id'],start_frame=row['start_frame'],
                    mask=mask.tolist(),models=values))
                print('PROBE',len(probe),split,row['scene_id'],flush=True)
        result['initial_observation_probes']=probe
        result['probe_note']='Reset observations only. No trajectories, rewards or independent-test results.'
    for source in (Path(__file__),Path('src/autonav/training/ppo/returns.py'),Path('src/autonav/training/ppo/learner.py')):
        hashes[str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    # Historical training entrypoints and unrelated replay tools need not stay
    # byte-identical forever. Reject changes to actually imported dependencies
    # or the reconstructed GAE/normalization implementation, and record every
    # other source difference without rewriting its historical hash.
    used={str(Path(m.__file__).resolve()) for m in tuple(sys.modules.values()) if getattr(m,'__file__',None)}
    used.update(str(Path(p).resolve()) for p in
                ('src/autonav/training/ppo/returns.py','src/autonav/training/ppo/learner.py'))
    assert not [s for s in changed_sources if s['path'] in used],changed_sources
    result['historical_source_differences']=changed_sources
    result['historical_source_sha256']=report['source_sha256']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    result['input_and_analysis_sha256']=hashes
    write_json(args.output/'report.json',result)
    print(result['status'],args.output/'report.json',flush=True)


if __name__ == '__main__':
    main()

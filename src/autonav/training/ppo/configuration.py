"""Strict train-only preparation for PPO with immutable SAC execution."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import subprocess

from autonav.io import read_json
from autonav.paths import repository_root

SCOPE='PPO_TRAINING_FROZEN_SAC'


def prepare(path, *, seed=None, updates=None, current_lane_bounds_trial=None,
            minimum_sweep_interval_s=None, footprint_refinement_trial=None):
    from autonav.training.ppo.learner import Hyperparameters
    from autonav.scenarios.five_behavior_manifest import NativeScenes
    from autonav.evaluation.ppo_sac import prepare as prepare_models
    root=repository_root()
    path=Path(path).resolve();config=read_json(path)
    overrides={k:v for k,v in dict(seed=seed,updates=updates,
        current_lane_bounds_trial=current_lane_bounds_trial,
        minimum_sweep_interval_s=minimum_sweep_interval_s,
        footprint_refinement_trial=footprint_refinement_trial).items() if v is not None}
    config.update(overrides)
    config.setdefault('minimum_sweep_interval_s',.002)
    config.setdefault('footprint_refinement_trial',False)
    if config['minimum_sweep_interval_s'] not in (.001,.002):
        raise ValueError('unsupported sweep comparison')
    if type(config['footprint_refinement_trial']) is not bool:
        raise ValueError('footprint trial flag must be boolean')
    if config.get('scope')!=SCOPE or config.get('trainable_policies')!=['PPO']:
        raise ValueError('requires PPO-only training with frozen SAC')
    for name in ('seed','updates','rollout_decisions'):
        value=config[name]
        if type(value) is not int or value < (0 if name=='seed' else 1):
            raise ValueError('invalid training '+name)
    if type(config['current_lane_bounds_trial']) is not bool:
        raise ValueError('trial flag must be boolean')
    hp=Hyperparameters(**config['hyperparameters'])
    contract=read_json(root/'configs/contracts/driving.json')['learning']
    expected=Hyperparameters(learning_rate=contract['ppo_lr'],clip=contract['ppo_clip'],
        entropy_coef=contract['ppo_entropy_coef'],value_coef=contract['ppo_value_coef'],
        grad_clip=contract['ppo_grad_clip'],target_kl=contract['ppo_target_kl'],
        epochs=contract['ppo_update_epochs'],minibatch=contract['ppo_minibatch'])
    if hp!=expected or config['rollout_decisions']!=contract['ppo_rollout_decisions']:
        raise ValueError('PPO learning parameters differ from the approved driving contract')
    evaluation_path=root/config['evaluation_configuration']
    evaluation=read_json(evaluation_path)
    traffic=read_json(root/evaluation['environment_configuration']).get('experimental_traffic',{})
    initialization=config.get('initialization','all_parameters_new_optimizer')
    if initialization not in ('all_parameters_new_optimizer','actor_shared_reset_value'):
        raise ValueError('unsupported PPO initialization')
    if traffic.get('selection_scope')=='retain_rears_per_command_lane':
        if (config.get('experimental_training') != 'multi_lane_rears_frozen_sac'
                or initialization != 'actor_shared_reset_value'):
            raise ValueError('multi-lane rear comparison is not approved for training without explicit experimental initialization')
    # This verifies original inference model/data identity; it does not train
    # on validation. The separate training rows below are the only run inputs.
    models=prepare_models(evaluation_path,root/evaluation['manifest'],root/evaluation['ppo_checkpoint'],
                          root/evaluation['sac_checkpoint'],
                          minimum_sweep_interval_s=config['minimum_sweep_interval_s'],
                          footprint_refinement=config['footprint_refinement_trial'])
    scenes=NativeScenes(root/evaluation['manifest'])
    unique={}
    for row in scenes.rows:
        if row['split']=='train':
            unique.setdefault((row['raw_sha256'],row['start_frame']),row)
    rows=list(unique.values())
    train_raw={r['raw_sha256'] for r in rows}
    train_ids={r['scene_id'] for r in rows}
    train_groups={r['group_id'] for r in rows}
    validation=[r for r in scenes.rows if r['split']=='validation']
    if (not rows or train_raw & {r['raw_sha256'] for r in validation}
            or train_ids & {r['scene_id'] for r in validation}
            or train_groups & {r['group_id'] for r in validation}):
        raise ValueError('empty train set or cross-split scene/raw/group')
    pool_counts=dict(conditions=len(rows),scenes=len(train_raw))
    if 'train_conditions' in config:
        conditions=config['train_conditions']
        keys=[(r['scene_id'],r['start_frame']) for r in conditions]
        available={(r['scene_id'],r['start_frame']):r for r in rows}
        if not keys or len(set(keys))!=len(keys) or any(k not in available for k in keys):
            raise ValueError('train_conditions must be distinct existing train scene/start pairs')
        rows=[available[k] for k in keys]
        train_raw={r['raw_sha256'] for r in rows}
        train_groups={r['group_id'] for r in rows}
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    hashes=dict(models['input_sha256'])
    models['source_sha256']['scripts/training/train_ppo_sac.py']=digest(root/'scripts/training/train_ppo_sac.py')
    for p in (path,root/'configs/contracts/driving.json'):
        hashes[str(p)]=digest(p)
    for row in rows:
        hashes[row['proto_path']]=row['raw_sha256']
    return dict(scope=SCOPE,status='PREPARED_NOT_RUN',configuration=config,configuration_overrides=overrides,
        execution_configuration=evaluation,input_sha256=hashes,source_sha256=models['source_sha256'],
        code_head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        code_uncommitted=bool(subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True)),
        rows=rows,train_pool=pool_counts,denominator=dict(train_conditions=len(rows),train_scenes=len(train_raw),
            train_groups=len(train_groups),development_validation_scenes=len({r['raw_sha256'] for r in validation}),
            independent_test_scenes=0,independent_test_ready=False),
        seed=config['seed'],hyperparameters=asdict(hp),gamma=contract['gamma_per_physics_tick'],
        gae_lambda=contract['ppo_gae_lambda_per_decision'],
        ppo_checkpoint=models['ppo_checkpoint'],sac_checkpoint=models['sac_checkpoint'],
        training_updates=0,sac_updates=0,physical_ticks=0,decisions=0,
        minimum_sweep_interval_s=config['minimum_sweep_interval_s'],
        footprint_refinement_trial=config['footprint_refinement_trial'],
        performance_qualified=False,exact_resume_supported=False,
        initialization=initialization,
        data_note='Native train rows deduplicated by raw/start; no initial behavior forcing. Final independent evaluation is not prepared.')

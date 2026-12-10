"""Prepare or explicitly run five-action PPO training with frozen SAC."""
import argparse
import os
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','collect','train'])
    p.add_argument('--configuration',type=Path,default=Path('configs/training/ppo_sac.json'))
    p.add_argument('--decisions',type=int,default=32,help='collect-only throughput budget; no optimizer updates')
    p.add_argument('--platform',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--seed',type=int,help='recorded override; never changes the source config')
    p.add_argument('--updates',type=int,help='recorded PPO rollout-update budget override')
    p.add_argument('--current-lane-bounds-trial',action='store_true',default=None,
                   help='explicit comparison only; does not adopt a new default')
    p.add_argument('--minimum-sweep-interval',type=float,choices=(.001,.002),default=None)
    p.add_argument('--footprint-refinement-trial',action='store_true',default=None)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv)
    if a.output.exists() or a.output.is_symlink() or a.decisions<1:
        p.error('fresh output directory and positive collection budget required')
    os.environ['JAX_PLATFORMS']=a.platform
    os.environ['JAX_ENABLE_X64']='true'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    from autonav.paths import repository_root
    from autonav.io import write_json
    from autonav.training.ppo.configuration import prepare
    path=a.configuration if a.configuration.is_absolute() else repository_root()/a.configuration
    plan=prepare(path,seed=a.seed,updates=a.updates,current_lane_bounds_trial=a.current_lane_bounds_trial,
                 minimum_sweep_interval_s=a.minimum_sweep_interval,
                 footprint_refinement_trial=a.footprint_refinement_trial)
    if a.command=='prepare':
        a.output.mkdir(parents=True,exist_ok=False)
        write_json(a.output/'report.json',plan)
        result=plan
    else:
        from autonav.training.ppo.runner import run
        result=run(plan,a.output,collect_only=a.decisions if a.command=='collect' else 0)
    print(result['status'],result['denominator'],a.output/'report.json')


if __name__=='__main__':
    main()

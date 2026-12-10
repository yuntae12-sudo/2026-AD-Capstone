"""Replay a recorded training failure with an explicitly recorded comparison."""
import argparse
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,default=Path('outputs/ppo_sac_service_training_run'))
    p.add_argument('--episode',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--minimum-sweep-interval',type=float,choices=(.001,.002),default=.002)
    p.add_argument('--refinement-module',type=Path)
    p.add_argument('--footprint-refinement-trial',action='store_true')
    p.add_argument('--environment-configuration',type=Path,help='Explicit diagnostic traffic/environment comparison; recorded and hashed')
    p.add_argument('--capture-tick',type=int,action='append',default=[],help='Save trusted local pre-step state for offline path diagnosis')
    a=p.parse_args()
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    from autonav.evaluation.recorded_failure import replay
    r=replay(a.training,a.episode,a.output,minimum_sweep_interval_s=a.minimum_sweep_interval,refinement_module=a.refinement_module,
             footprint_refinement=a.footprint_refinement_trial,capture_ticks=a.capture_tick,environment_configuration=a.environment_configuration)
    print(r['status'],r.get('outcome'),r['physical_ticks'],flush=True)
    return 0 if r['status']=='COMPLETE' else 1


if __name__=='__main__':raise SystemExit(main())

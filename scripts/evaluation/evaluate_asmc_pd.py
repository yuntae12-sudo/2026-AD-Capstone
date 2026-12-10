"""Run native ASMC/common-PD development diagnostics; never train."""
import argparse
import os
from pathlib import Path


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-report',type=Path,required=True)
    parser.add_argument('--workspace',type=Path,default=Path('outputs/asmc_pd_baseline_review'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=1)
    parser.add_argument('--max-ticks',type=int,default=20)
    parser.add_argument('--conditions',type=int,nargs='+',help='zero-based reference rows; overrides --limit')
    args=parser.parse_args(argv)
    if args.limit<0 or args.max_ticks<0 or args.output.exists():parser.error('nonnegative budgets and a fresh output are required')
    os.environ['JAX_PLATFORMS']='cpu';os.environ['JAX_ENABLE_X64']='true'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    from autonav.evaluation.asmc_pd import run
    report=run(args.reference_report,args.output,args.workspace,limit=args.limit,max_ticks=args.max_ticks,
               condition_indices=args.conditions)
    print(report['status'],report['physical_ticks'],report['outcomes'],args.output/'report.json')
    return 1 if report['status']=='COMPLETE_WITH_ERRORS' else 0


if __name__=='__main__':
    raise SystemExit(main())

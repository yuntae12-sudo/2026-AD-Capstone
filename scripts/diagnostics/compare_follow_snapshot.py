"""Compare a recorded FOLLOW state without running physics or training."""
import argparse
import os
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--case',required=True)
    p.add_argument('--ticks',type=int,nargs='+',required=True)
    p.add_argument('--environment',type=Path,default=Path('configs/environment/five_behavior_development.json'))
    p.add_argument('--selector',type=Path,default=Path('configs/planning/command_fan.json'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv)
    if a.output.exists() or a.output.is_symlink() or min(a.ticks)<1 or len(set(a.ticks))!=len(a.ticks):
        p.error('fresh output and distinct positive ticks required')
    os.environ['JAX_PLATFORMS']='cpu'
    os.environ['JAX_ENABLE_X64']='true'
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    from autonav.evaluation.sac.follow_snapshot import compare
    from autonav.io import write_json
    from autonav.provenance import file_hash
    from autonav.paths import repository_root
    root=repository_root()
    a.output.mkdir(parents=True)
    inputs=[a.run/'report.json',a.run/'ticks.jsonl',a.environment,a.selector]
    evidence=dict(scope='SAVED_FOLLOW_SNAPSHOT_COMPARISON_NOT_DRIVING',status='RUNNING',
        physical_ticks=0,training_updates=0,
        inputs_sha256={str(f.resolve()):file_hash(f) for f in inputs},
        source_sha256={str(f.relative_to(root)):file_hash(f) for f in (root/'src/autonav').rglob('*.py')},
        snapshots=[])
    try:
        for tick in a.ticks:
            result=compare(a.run,a.case,tick,a.environment,a.selector)
            write_json(a.output/f'tick-{tick}.json',result)
            evidence['snapshots'].append(dict(tick=tick,
                accepted={k:v['selected_offset_m'] is not None for k,v in result['outcomes'].items()}))
        evidence['status']='COMPLETE'
    except BaseException as exc:
        evidence.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',error=repr(exc))
        raise
    finally:
        evidence['inputs_unchanged']=all(file_hash(Path(f))==h for f,h in evidence['inputs_sha256'].items())
        write_json(a.output/'snapshot-audit.json',evidence)
    print(evidence['status'],evidence['snapshots'])


if __name__=='__main__':
    main()

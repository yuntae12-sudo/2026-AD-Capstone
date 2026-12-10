"""Compare saved PPO/SAC runs without starting a simulator or learner."""
import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--axis', choices=('ppo', 'generator','sweep'), default='ppo')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error('use a fresh output directory')
    from autonav.evaluation.paired_reports import compare
    from autonav.evaluation import paired_reports
    from autonav.provenance import file_hash
    from autonav.io import write_json
    report = compare(args.left, args.right, axis=args.axis)
    report['analysis_source_sha256'] = {str(Path(p).resolve()): file_hash(p)
                                       for p in (__file__, paired_reports.__file__)}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'report.json', report)
    print(report['status'], 'pairs', report['paired_conditions'], 'raw scenes', report['unique_scenes'])
    if report['reasons']:
        print('Comparison limitations:', ', '.join(report['reasons']))


if __name__ == '__main__':
    main()

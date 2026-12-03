#!/usr/bin/env python3
"""Manual five-behavior joint SAC: check, smoke, train, resume, evaluate, status."""
from autonav.paths import repository_root
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = repository_root()

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['check', 'smoke', 'train', 'resume', 'evaluate', 'status'])
    p.add_argument('--configuration', type=Path, default=ROOT/'configs/experiments/sac_five_behavior_joint_v1.json')
    p.add_argument('--manifest', type=Path, help='reset-verified five_behavior_scene_manifest_v1')
    p.add_argument('--output', type=Path, required=True, help='fresh output directory (existing for status)')
    p.add_argument('--checkpoint', type=Path, help='checkpoint directory or latest-checkpoint.json')
    p.add_argument('--platform', choices=['cpu', 'cuda', 'auto'], default='cpu')
    p.add_argument('--all-scenes', action='store_true', help='evaluate all unique development scenes per mode')
    return p


def resolve_checkpoint(path):
    if path is None:
        raise ValueError('--checkpoint is required')
    path = Path(path).resolve()
    if path.is_file():
        pointer = json.loads(path.read_text())
        target = Path(pointer['path'])
        from autonav.provenance import file_hash
        if file_hash(target/'manifest.json') != pointer['manifest_sha256']:
            raise ValueError('checkpoint pointer checksum mismatch')
        path = target
    if not (path/'manifest.json').is_file():
        raise ValueError('checkpoint manifest missing')
    return path


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command == 'status':
        path = args.output/'report.json'
        report = json.loads(path.read_text())
        keys = ('status', 'mode', 'updates', 'update_target', 'valid_transitions', 'replay_by_mode',
                'collected_by_mode', 'episodes', 'missing_validation_modes', 'latest_checkpoint', 'error')
        print(json.dumps({k: report[k] for k in keys if k in report}, indent=2, ensure_ascii=False))
        print('저장된 상태입니다. 이 명령은 학습을 시작하지 않습니다.')
        return
    if args.manifest is None:
        p.error('--manifest is required')
    if args.command in ('resume', 'evaluate') and args.checkpoint is None:
        p.error('--checkpoint is required for resume/evaluate')
    if args.command not in ('resume', 'evaluate') and args.checkpoint is not None:
        p.error('--checkpoint is only supported by resume/evaluate')
    if args.all_scenes and args.command != 'evaluate':
        p.error('--all-scenes is only supported by evaluate')
    # Set before importing any module that imports JAX/Waymax/TensorFlow.
    if args.platform == 'auto':
        os.environ.pop('JAX_PLATFORMS', None)
    else:
        os.environ['JAX_PLATFORMS'] = 'cuda,cpu' if args.platform == 'cuda' else 'cpu'
    os.environ['JAX_ENABLE_X64'] = 'true'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import jax
    if args.platform == 'cuda' and jax.devices()[0].platform != 'gpu':
        raise RuntimeError('--platform cuda requested but no GPU device is available')
    from autonav.training.sac.preflight import prepare
    from autonav.training.sac.five_behavior_runner import train
    from autonav.evaluation.sac.five_behavior import evaluate
    if args.command == 'check':
        from autonav.io import write_json
        _, _, versions, report = prepare(args.configuration, args.manifest)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output/'report.json', dict(report, versions=versions))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print('입력 확인만 완료. Waymax 주행·학습은 실행하지 않았습니다.')
    elif args.command == 'evaluate':
        evaluate(args.configuration, args.manifest, resolve_checkpoint(args.checkpoint), args.output,
                 all_scenes=args.all_scenes)
    else:
        train(args.configuration, args.manifest, args.output, smoke=args.command == 'smoke',
              resume=resolve_checkpoint(args.checkpoint) if args.command == 'resume' else None)


if __name__ == '__main__':
    main()

"""One command menu for existing entrypoints; imports no numerical runtime."""
import argparse
import json
import os
from pathlib import Path
import sys

from autonav.paths import repository_root

# Only explicit entrypoints belong here. Research helpers remain importable at
# their role folders and are indexed separately in experiments/.
COMMANDS = {
    'catalog': ('scripts/project_catalog.py', '실험·설정 목록과 보존 파일 검사 (읽기 전용)'),
    'sac': ('scripts/training/train_sac_five_behavior.py', '5행동 SAC check/smoke/train/resume/evaluate/status'),
    'handoff': ('scripts/evaluation/check_ppo_sac_handoff.py', '임시 PPO 공급기를 사용한 연결 검사'),
    'ppo-check': ('scripts/evaluation/check_ppo_policy.py', '5행동 PPO 고정 모델 단일 관측 추론'),
    'ppo-sac': ('scripts/evaluation/evaluate_ppo_sac.py', '실제 PPO+SAC 고정 모델 개발 평가 prepare/run'),
    'asmc-pd': ('scripts/evaluation/evaluate_asmc_pd.py', '원본 ASMC·공통 PD 개발 진단 (정식 비교 기준 미검증)'),
    'ppo-replay': ('scripts/evaluation/replay_ppo_failure.py', '기록 학습 실패 재현·명시적 검사 간격 비교 (새 학습 없음)'),
    'ppo-train': ('scripts/training/train_ppo_sac.py', 'SAC 고정·5행동 PPO prepare/collect/train (사용자 직접 실행)'),
    'ppo-compare': ('scripts/diagnostics/compare_ppo_sac_reports.py', '저장된 PPO/SAC 보고서 짝비교 (새 주행 없음)'),
    'compare': ('scripts/evaluation/evaluate_sac_policy_comparison.py', '고정 SAC/Rule 개발 비교 평가'),
    'render': ('scripts/visualization/render_sac_policy_comparison.py', '저장된 비교 평가 시각화'),
    'render-evaluation': ('scripts/visualization/render_sac_evaluation.py', '기존 hybrid 평가 영상'),
    'dataset': ('scripts/dataset/reselect_sac_five_behavior.py', '5행동 데이터 재선정'),
    'legacy': ('scripts/compat/legacy_runtime.py', '과거 소스의 엄격 복원·실행'),
    'web': ('scripts/web/serve_sac_dashboard.py', '사용자가 직접 시작하는 읽기 전용 웹 서버'),
    'web-status': ('scripts/web/update_sac_dashboard.py', '웹 개발 상태 JSON 갱신'),
}


def command_argv(command, arguments, root=None):
    """Preserve arguments/CWD and expose the original script to process monitors."""
    if command not in COMMANDS:
        raise ValueError(f'unknown project command: {command}')
    root = Path(root) if root is not None else repository_root()
    entry = root / COMMANDS[command][0]
    if not entry.is_file():
        raise FileNotFoundError(entry)
    return [sys.executable, str(entry), *arguments]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    description = '프로젝트 실행 명령. 하위 명령의 --help로 기존 인자를 확인하세요.'
    parser = argparse.ArgumentParser(description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\n'.join(f'  {key:18} {value[1]}' for key, value in COMMANDS.items()))
    parser.add_argument('--list-json', action='store_true', help='명령 목록만 JSON으로 출력')
    parser.add_argument('command', nargs='?', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.list_json:
        if args.command:
            parser.error('--list-json cannot be combined with a command')
        print(json.dumps(COMMANDS, ensure_ascii=False, indent=2))
    elif args.command is None:
        parser.print_help()
    else:
        arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
        command = command_argv(args.command, arguments)
        # Replaces this process: PID/signals and existing dashboard detection
        # retain the same behavior as invoking the canonical script directly.
        os.execv(sys.executable, command)


if __name__ == '__main__':
    main()

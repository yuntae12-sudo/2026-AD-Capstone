"""Standard-library progress reporting; inspecting progress never starts a job."""
import json
import math
import os
from pathlib import Path
import sys
import time


def read_json(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_report(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def process_alive(progress):
    try:
        fields = Path(f"/proc/{int(progress['pid'])}/stat").read_text().rsplit(') ', 1)[1].split()
        return fields[0] != 'Z' and fields[19] == str(progress['process_start_ticks'])
    except (OSError, KeyError, ValueError, IndexError):
        return False


def job_directory(job, output):
    command = job['command']
    path = Path(command[command.index('--output') + 1]).resolve()
    output = Path(output).resolve()
    if path == output or not path.is_relative_to(output):
        raise ValueError('evaluation job output must be inside the pilot directory')
    return path


def argument_values(command, flag):
    if flag not in command:
        return []
    values = []
    for item in command[command.index(flag) + 1:]:
        if item.startswith('--'):
            break
        values.append(item)
    return values


def expected_episodes(job):
    if job['name'].endswith('-unadapted'):
        scenes = argument_values(job['command'], '--scenes')
        labels = argument_values(job['command'], '--labels') or ['untrained', 'updated']
        if not scenes:
            raise ValueError('progress requires explicit evaluation scene IDs')
        return len(scenes) * 2 * len(labels)
    return 1


def completed_episodes(report):
    if isinstance(report.get('episodes'), list):
        return sum(bool(row.get('outcome')) and row.get('ticks', 0) > 0
                   for row in report['episodes'] if isinstance(row, dict))
    return int(bool(report.get('outcome')) and report.get('summary', {}).get('ticks', 0) > 0)


def elapsed_time(progress, now, alive):
    saved = progress.get('elapsed_seconds')
    if progress.get('status') == 'RUNNING' and alive:
        if isinstance(progress.get('started_at_unix'), (int, float)):
            return max(0., now - progress['started_at_unix'])
        # Legacy runs only saved Linux process start ticks, not a wall-clock start.
        try:
            uptime = float(Path('/proc/uptime').read_text().split()[0])
            return max(0., uptime - int(progress['process_start_ticks']) / os.sysconf('SC_CLK_TCK'))
        except (OSError, KeyError, ValueError):
            pass
    return max(0., saved) if isinstance(saved, (int, float)) and math.isfinite(saved) else None


def snapshot(output, *, plan=None, progress=None, now=None):
    output = Path(output).resolve()
    plan = read_json(output / 'plan.json') if plan is None else plan
    progress = read_json(output / 'evaluation-progress.json') if progress is None else progress
    now = time.time() if now is None else now
    jobs = plan.get('evaluation_jobs', [])
    finished = {item['name'] for item in progress.get('jobs', [])}
    names = [job['name'] for job in jobs]
    if len(names) != len(set(names)) or not finished.issubset(names):
        raise ValueError('evaluation progress does not match the saved plan')
    total = done = current_done = current_total = 0
    current_ready = False
    for job in jobs:
        expected = expected_episodes(job)
        report = read_json(job_directory(job, output) / 'report.json')
        count = min(expected, completed_episodes(report))
        total += expected
        done += count
        if job['name'] == progress.get('current_job'):
            current_done, current_total = count, expected
            current_ready = bool(report)
    alive = process_alive(progress)
    state = progress.get('status', 'WAITING')
    if state == 'RUNNING' and not alive:
        state = 'PROCESS_NOT_RUNNING'
    elapsed = elapsed_time(progress, now, alive)
    remaining = (elapsed * max(0, total - done) / done
                 if elapsed is not None and done > 0 and state == 'RUNNING' else None)
    if state == 'COMPLETE':
        remaining = 0.
    return dict(status=state, completed_jobs=len(finished), total_jobs=len(jobs),
                completed_episodes=done, total_episodes=total,
                progress_fraction=done / total if total else 0.,
                elapsed_seconds=elapsed, remaining_seconds=remaining,
                current_job=progress.get('current_job'),
                current_job_completed_episodes=current_done, current_job_total_episodes=current_total,
                current_phase='주행 중' if current_ready else '모델·환경 준비 중',
                process_alive=alive, error=progress.get('error'),
                eta_basis='elapsed_per_completed_rollout')


def duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return '--:--:--'
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def render_lines(value):
    ratio = min(1., max(0., value['progress_fraction']))
    filled = int(26 * ratio)
    bar = '[' + '#' * filled + '-' * (26 - filled) + ']'
    remaining = duration(value['remaining_seconds'])
    if value['remaining_seconds'] is None and value['status'] == 'RUNNING':
        remaining = '계산 중 (첫 주행 완료 후 추정)'
    title, unit = value.get('title', '비교 평가'), value.get('unit', '주행')
    job_unit = value.get('job_unit', '작업')
    lines = [f"{title} {value['status']}",
             f"{bar} {ratio*100:5.1f}% | {unit} {value['completed_episodes']}/{value['total_episodes']} | {job_unit} {value['completed_jobs']}/{value['total_jobs']}",
             f"경과 {duration(value['elapsed_seconds'])} | 예상 남은 {remaining}",
             f"현재 {value['current_job'] or '대기'}",
             f"작업 내 {unit} {value['current_job_completed_episodes']}/{value['current_job_total_episodes']} · {value['current_phase']}"]
    if value.get('error'):
        lines.append('오류: ' + value['error'])
    return lines


def display_snapshot(output):
    """After model evaluation, keep watching the separate GIF publication stage."""
    value = snapshot(output)
    if value['status'] != 'COMPLETE':
        return value
    media = read_json(Path(output) / 'gif-progress.json')
    if media.get('scope') == 'HYBRID_EVALUATION_COMPARISON_MEDIA':
        required = ('completed_jobs','total_jobs','completed_episodes','total_episodes','progress_fraction',
                    'current_job_completed_episodes','current_job_total_episodes','current_phase')
        if all(key in media for key in required):
            result = dict(media)
            if result['status'] == 'RUNNING' and not process_alive(media):
                result['status'] = 'PROCESS_NOT_RUNNING'
            return result
    saved = read_json(Path(output) / 'evaluation-progress.json')
    if saved.get('media_requested') and saved.get('media_status') in ('WAITING','RUNNING'):
        return dict(value,status='RUNNING' if process_alive(saved) else 'PROCESS_NOT_RUNNING',
                    title='GIF 생성',unit='프레임',job_unit='영상',progress_fraction=0.,
                    completed_jobs=0,total_jobs=0,completed_episodes=0,total_episodes=0,
                    current_job='Rule-Based / SAC 학습 전·후',current_job_completed_episodes=0,
                    current_job_total_episodes=0,current_phase='GIF 도구 준비 중',
                    elapsed_seconds=0.,remaining_seconds=None)
    return value


class TerminalProgress:
    def __init__(self, stream=None, clock=None):
        self.stream = sys.stdout if stream is None else stream
        self.clock = time.monotonic if clock is None else clock
        self.tty = self.stream.isatty() and os.environ.get('TERM') != 'dumb'
        self.height = 0
        self.last_at = -math.inf
        self.last_counts = None

    def show(self, value, force=False):
        counts = (value['status'], value['completed_jobs'], value['completed_episodes'], value['current_job'])
        now = self.clock()
        if not self.tty and not force and counts == self.last_counts and now - self.last_at < 5:
            return
        lines = render_lines(value)
        if self.tty and self.height:
            self.stream.write(f'\x1b[{self.height}A\x1b[J')
        self.stream.write('\n'.join(lines) + '\n')
        self.stream.flush()
        self.height, self.last_at, self.last_counts = len(lines), now, counts


def inspect(output, watch=False):
    """Read-only foreground monitor; Ctrl+C never signals an evaluator."""
    terminal = TerminalProgress()
    observed_start = None
    try:
        while True:
            value = display_snapshot(output)
            if value['status'] == 'RUNNING' and value['elapsed_seconds'] is not None:
                observed_start = time.monotonic() - value['elapsed_seconds']
            elif value['elapsed_seconds'] is None and observed_start is not None:
                # Legacy evaluators did not persist elapsed time on completion.
                # Keep the time observed by this monitor without rewriting them.
                value['elapsed_seconds'] = max(0., time.monotonic() - observed_start)
            terminal.show(value, force=not watch)
            if not watch or value['status'] != 'RUNNING':
                return value
            time.sleep(1.)
    except KeyboardInterrupt:
        print('모니터만 종료했습니다. 평가 프로세스는 계속 실행됩니다.', flush=True)
        return None

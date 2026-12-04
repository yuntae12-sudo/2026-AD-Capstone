import io
import json
import os

import pytest

from scripts.evaluation import sac_evaluation_progress as progress
from scripts.training import train_sac_hybrid_pilot as runner


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def job(output, name):
    command = ['python', 'unused-evaluation-script']
    if name.endswith('-unadapted'):
        command += ['--labels', 'updated', '--scenes', 'a', 'b', 'c']
    return dict(name=name, command=command + ['--output', str(output / name)])


def plan(output):
    jobs = []
    for label in ('before', 'after'):
        jobs.append(job(output, label + '-unadapted'))
        jobs.extend(job(output, f'{label}-hybrid-{scene}-{provider}')
                    for scene in ('a', 'b', 'c') for provider in ('keep', 'follow'))
    return dict(output=str(output), evaluation_jobs=jobs)


def episode():
    return dict(scene_id='fixture', provider='fixed_keep', ticks=4, outcome='COLLISION')


def running():
    return dict(status='RUNNING', pid=os.getpid(), process_start_ticks=runner.process_start(os.getpid()),
                started_at_unix=100., jobs=[], current_job='before-unadapted')


def test_jobs_and_episode_denominators_are_distinct(tmp_path):
    saved_plan = plan(tmp_path)
    assert len(saved_plan['evaluation_jobs']) == 14
    assert sum(progress.expected_episodes(j) for j in saved_plan['evaluation_jobs']) == 24


def test_partial_first_job_reports_real_rollouts_and_time_estimate(tmp_path):
    saved_plan = plan(tmp_path)
    write(tmp_path / 'before-unadapted/report.json', dict(status='RUNNING', episodes=[episode()] * 3))
    value = progress.snapshot(tmp_path, plan=saved_plan, progress=running(), now=160.)
    assert value['completed_jobs'] == 0 and value['completed_episodes'] == 3
    assert value['total_episodes'] == 24 and value['current_job_total_episodes'] == 6
    assert value['progress_fraction'] == .125
    assert value['elapsed_seconds'] == 60. and value['remaining_seconds'] == 420.


def test_no_eta_is_invented_before_first_episode(tmp_path):
    value = progress.snapshot(tmp_path, plan=plan(tmp_path), progress=running(), now=160.)
    assert value['remaining_seconds'] is None
    assert '계산 중' in '\n'.join(progress.render_lines(value))
    assert value['current_phase'] == '모델·환경 준비 중'


def test_completed_elapsed_time_does_not_keep_increasing(tmp_path):
    state = dict(running(), status='COMPLETE', elapsed_seconds=120.)
    value = progress.snapshot(tmp_path, plan=plan(tmp_path), progress=state, now=5000.)
    assert value['elapsed_seconds'] == 120. and value['remaining_seconds'] == 0.


def test_legacy_live_run_can_be_monitored_without_start_time_field(tmp_path):
    state = running()
    state.pop('started_at_unix')
    value = progress.snapshot(tmp_path, plan=plan(tmp_path), progress=state)
    assert value['process_alive'] and value['elapsed_seconds'] >= 0


def test_missing_process_never_receives_a_running_eta(tmp_path):
    state = dict(running(), pid=999999999, elapsed_seconds=10.)
    value = progress.snapshot(tmp_path, plan=plan(tmp_path), progress=state, now=5000.)
    assert value['status'] == 'PROCESS_NOT_RUNNING'
    assert value['elapsed_seconds'] == 10. and value['remaining_seconds'] is None


def test_partial_json_report_does_not_make_up_episode_progress(tmp_path):
    p = tmp_path / 'before-unadapted/report.json'
    p.parent.mkdir()
    p.write_text('{"status":"RUNNING", "episodes":[')
    value = progress.snapshot(tmp_path, plan=plan(tmp_path), progress=running(), now=160.)
    assert value['completed_episodes'] == 0


def test_job_paths_cannot_escape_the_pilot(tmp_path):
    bad = dict(name='escape', command=['python', '--output', str(tmp_path.parent)])
    with pytest.raises(ValueError, match='inside'):
        progress.job_directory(bad, tmp_path)


class TTY(io.StringIO):
    def isatty(self):
        return True


def test_terminal_repaints_in_place_and_redirected_output_has_no_ansi(tmp_path, monkeypatch):
    monkeypatch.setenv('TERM', 'xterm')
    value = progress.snapshot(tmp_path, plan=plan(tmp_path), progress=running(), now=160.)
    tty = TTY()
    terminal = progress.TerminalProgress(tty)
    terminal.show(value)
    terminal.show(value)
    assert '\x1b[5A\x1b[J' in tty.getvalue()
    plain = io.StringIO()
    terminal = progress.TerminalProgress(plain, clock=lambda: 1.)
    terminal.show(value)
    terminal.show(value)
    assert plain.getvalue().count('비교 평가 RUNNING') == 1
    assert '\x1b' not in plain.getvalue()


def test_watch_ctrl_c_only_stops_monitor_and_never_writes_report(tmp_path, monkeypatch, capsys):
    write(tmp_path / 'plan.json', plan(tmp_path))
    write(tmp_path / 'evaluation-progress.json', running())
    original = (tmp_path / 'evaluation-progress.json').read_bytes()
    def stop_monitor(seconds):
        raise KeyboardInterrupt
    monkeypatch.setattr(progress.time, 'sleep', stop_monitor)
    progress.inspect(tmp_path, watch=True)
    assert '모니터만 종료' in capsys.readouterr().out
    assert (tmp_path / 'evaluation-progress.json').read_bytes() == original


def coordinator(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    output = tmp_path / 'outputs/pilot'
    output.mkdir(parents=True)
    weights = output / 'online-learner.msgpack'
    weights.write_bytes(b'trained-model-fixture-no-policy-execution')
    source = dict(status='COMPLETE', mode='HYBRID_SAC_PILOT',
                  arms={'online': dict(learner_sha256=runner.sha(weights))})
    write(output / 'report.json', source)
    manifest, selector = tmp_path / 'manifest.json', tmp_path / 'selector.json'
    write(manifest, {})
    write(selector, {})
    saved_plan = dict(plan(output), manifest=str(manifest), selector=str(selector),
                      manifest_sha256=runner.sha(manifest), selector_sha256=runner.sha(selector))
    write(output / 'plan.json', saved_plan)
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: pytest.fail('real child must not start'))
    return output, saved_plan


def finish_fixture_job(job, output, plan, state, terminal):
    count = progress.expected_episodes(job)
    write(progress.job_directory(job, output) / 'report.json',
          dict(status='COMPLETE', episodes=[episode()] * count))
    return 1.


def test_complete_orchestration_saves_counts_and_preserves_model_without_real_jobs(tmp_path, monkeypatch, capsys):
    output, saved_plan = coordinator(tmp_path, monkeypatch)
    model = (output / 'online-learner.msgpack').read_bytes()
    training_report = (output / 'report.json').read_bytes()
    monkeypatch.setattr(runner, 'run_evaluation_job', finish_fixture_job)
    runner.evaluate(output, make_gifs=False)
    state = json.loads((output / 'evaluation-progress.json').read_text())
    assert state['status'] == 'COMPLETE' and len(state['jobs']) == 14
    assert state['completed_episodes'] == state['total_episodes'] == 24
    assert state['remaining_seconds'] == 0. and state['elapsed_seconds'] >= 0
    assert (output / 'online-learner.msgpack').read_bytes() == model
    assert (output / 'report.json').read_bytes() == training_report
    assert '100.0%' in capsys.readouterr().out


def test_duplicate_live_evaluation_does_not_overwrite_progress(tmp_path, monkeypatch):
    output, _ = coordinator(tmp_path, monkeypatch)
    write(output / 'evaluation-progress.json', running())
    saved = (output / 'evaluation-progress.json').read_bytes()
    with pytest.raises(RuntimeError, match='이미 실행 중'):
        runner.evaluate(output, make_gifs=False)
    assert (output / 'evaluation-progress.json').read_bytes() == saved


def test_completed_evaluation_cannot_be_reused_for_different_weights(tmp_path, monkeypatch):
    output, _ = coordinator(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, 'run_evaluation_job', finish_fixture_job)
    runner.evaluate(output, make_gifs=False)
    original = (output / 'evaluation-progress.json').read_bytes()
    (output / 'online-learner.msgpack').write_bytes(b'different-model-fixture')
    report = json.loads((output / 'report.json').read_text())
    report['arms']['online']['learner_sha256'] = runner.sha(output / 'online-learner.msgpack')
    write(output / 'report.json', report)
    with pytest.raises(ValueError, match='another model'):
        runner.evaluate(output, make_gifs=False)
    assert (output / 'evaluation-progress.json').read_bytes() == original


def test_existing_partial_outputs_are_preserved_before_progress_changes(tmp_path, monkeypatch):
    output, saved_plan = coordinator(tmp_path, monkeypatch)
    write(output / 'evaluation-progress.json', dict(status='FAILED', jobs=[]))
    saved = (output / 'evaluation-progress.json').read_bytes()
    progress.job_directory(saved_plan['evaluation_jobs'][0], output).mkdir()
    with pytest.raises(FileExistsError, match='preserve'):
        runner.evaluate(output, make_gifs=False)
    assert (output / 'evaluation-progress.json').read_bytes() == saved


def test_child_cleanup_on_interrupt_only_controls_its_own_child(tmp_path, monkeypatch):
    class Child:
        pid = 987654321
        returncode = None
        terminated = False
        def poll(self):
            return self.returncode
        def terminate(self):
            self.terminated = True
            self.returncode = -15
        def wait(self, timeout):
            return self.returncode
    child = Child()
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: child)
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, 'record_evaluation_progress', interrupted)
    state = {}
    with pytest.raises(KeyboardInterrupt):
        runner.run_evaluation_job(job(tmp_path, 'fake'), tmp_path, plan(tmp_path), state, None)
    assert child.terminated and 'child_pid' not in state


def test_job_polling_emits_partial_rollouts_before_job_finishes(tmp_path, monkeypatch):
    selected = job(tmp_path, 'before-unadapted')
    report = progress.job_directory(selected, tmp_path) / 'report.json'
    class Child:
        pid = 987654321
        returncode = None
        count = 0
        def poll(self):
            self.count += 1
            count = min(self.count, 6)
            done = self.count >= 6
            write(report, dict(status='COMPLETE' if done else 'RUNNING', episodes=[episode()] * count))
            if done:
                self.returncode = 0
            return self.returncode
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: Child())
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    stream = io.StringIO()
    terminal = progress.TerminalProgress(stream)
    state = running()
    runner.run_evaluation_job(selected, tmp_path, plan(tmp_path), state, terminal)
    assert '작업 내 주행 1/6' in stream.getvalue()
    assert '작업 내 주행 5/6' in stream.getvalue()
    assert len(json.loads(report.read_text())['episodes']) == 6

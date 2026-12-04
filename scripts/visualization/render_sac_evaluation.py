#!/usr/bin/env python3
"""Export paired GIFs from saved evaluation records, without running a policy."""
from autonav.paths import repository_root
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = repository_root()

from scripts.evaluation.sac_evaluation_progress import read_json, write_report, TerminalProgress, job_directory

SCOPE = 'HYBRID_EVALUATION_COMPARISON_MEDIA'
COMPARISONS = [
    ('03-rule-after', 'rule_after', 'Rule-Based / SAC 학습 모델', ('rule', 'after-hybrid')),
]
LABELS = {'before-hybrid': 'Before pilot / SAC + fan7', 'after-hybrid': 'Trained SAC / +1,000 / fan7',
          'rule': 'Rule-Based / Frenet planner'}
WEB_LABELS = {'before-hybrid': '학습 전 + 7후보', 'after-hybrid': 'SAC 학습 모델 · 7후보',
              'rule': 'Rule-Based'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def within(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root):
        raise ValueError('media input/output outside its expected directory')
    return path


def archived_runtime_matches(output, sources, models, manifest, shared):
    """Use an earlier verified export as evidence of the evaluation-time runtime."""
    published = read_json(output / 'visualization/media.json')
    if (published.get('scope') != SCOPE or published.get('experiment') != output.name
            or published.get('before_learner_sha256') != models['before']
            or published.get('after_learner_sha256') != models['after']
            or published.get('shared_runtime_files') != shared):
        return False
    try:
        descriptor = within(ROOT / 'outputs' / published['artifacts'][0]['evidence_path'],
                            output / 'visualization')
        proof = read_json(descriptor)
        frozen = proof['sources']
        digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        return (digest == published['source_signature'] == proof['source_signature']
                and frozen['sources'] == sources and frozen['models'] == models
                and frozen['manifest'] == manifest)
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        return False


# The original files remain required for historical evidence. New reports must
# also bind every separated controller/checker implementation they declare.
SPLIT_COMMON_FILES = frozenset('src/autonav/' + name for name in (
    'contracts/control.py', 'control/pd.py', 'control/vehicle_model.py',
    'control/tracking.py', 'planning/trajectory.py', 'planning/interpolation.py',
    'safety/types.py', 'safety/trajectory.py', 'scenarios/road_geometry.py',
))


def shared_runtime_evidence(source_hashes):
    shared, changed = {}, []
    for name, expected in source_hashes.items():
        if (name.startswith(('src/autonav/contracts/', 'src/autonav/environment/womd_control/',
                             'src/autonav/control/', 'src/autonav/safety/'))
                or name in SPLIT_COMMON_FILES
                or name in ('src/autonav/training/sac/reward.py', 'src/autonav/training/sac/teacher.py')):
            # Retired sources require the same archived proof as changed bytes.
            if not (ROOT / name).is_file() or sha(ROOT / name) != expected:
                changed.append(name)
            shared[name] = expected
    required = {
        'src/autonav/environment/womd_control/environment.py',
        'src/autonav/environment/womd_control/control.py',
        'src/autonav/environment/womd_control/validation.py',
        'src/autonav/training/sac/reward.py', 'src/autonav/training/sac/teacher.py',
    }
    if SPLIT_COMMON_FILES.intersection(source_hashes):
        required.update(SPLIT_COMMON_FILES)
    if not required <= shared.keys():
        raise ValueError('Rule baseline lacks frozen common-runtime evidence')
    return shared, changed


def prepare(output, stride=2, rule_reference=None):
    """Validate provenance and exact pairing before rendering any frames."""
    from autonav.visualization.sac_evidence import require_comparable
    from autonav.visualization.sac_fan import annotate_fan_episode
    from autonav.visualization.sac_gif import render_ticks

    output = within(output, ROOT / 'outputs')
    source, plan = read_json(output / 'report.json'), read_json(output / 'plan.json')
    evaluated = read_json(output / 'evaluation-progress.json')
    if stride < 1 or source.get('mode') != 'HYBRID_SAC_PILOT' or source.get('status') != 'COMPLETE':
        raise ValueError('requires a completed hybrid pilot and a positive stride')
    if evaluated.get('status') != 'COMPLETE' or len(evaluated.get('jobs', [])) != len(plan['evaluation_jobs']):
        raise ValueError('all saved evaluation jobs must be complete before GIF export')
    if {item['name'] for item in evaluated['jobs']} != {item['name'] for item in plan['evaluation_jobs']}:
        raise ValueError('completed evaluation jobs differ from the saved plan')
    if Path(plan['output']).resolve() != output:
        raise ValueError('saved evaluation output mismatch')
    selector = Path(plan['selector'])
    if sha(selector) != plan['selector_sha256']:
        raise ValueError('selector configuration changed since evaluation')
    configuration = read_json(selector)
    sources = {str(selector.resolve()): sha(selector)}
    def load(path, root=output):
        path = within(path, root)
        sources[str(path)] = sha(path)
        return read_json(path)
    model_hashes = {}
    for label, directory in [('before', output / 'before'), ('after', output)]:
        model = load(directory / 'report.json')
        digest = sha(directory / 'online-learner.msgpack')
        if digest != model['arms']['online']['learner_sha256']:
            raise ValueError('saved learner checksum mismatch')
        model_hashes[label] = digest
    if (evaluated.get('learner_sha256') != model_hashes['after']
            or evaluated.get('manifest_sha256') != plan['manifest_sha256']):
        raise ValueError('completed evaluations belong to another model or manifest')
    scenes = plan['configuration']['evaluation_scenes']
    pairs = [(scene, provider) for scene in scenes for provider in ('fixed_keep', 'fixed_follow')]
    episodes = {}
    for job in plan['evaluation_jobs']:
        directory = job_directory(job, output)
        report = load(directory / 'report.json')
        if report.get('status') != 'COMPLETE':
            raise ValueError('incomplete evaluation: ' + job['name'])
        label = 'before' if job['name'].startswith('before-') else 'after'
        if job['name'].endswith('-unadapted'):
            actual = [(r['scene_id'], r['provider']) for r in report['episodes']]
            if len(actual) != len(pairs) or set(actual) != set(pairs):
                raise ValueError('unadapted evaluation coverage mismatch')
            if report['learner_sha256'] != model_hashes[label] or report['versions'] != source['versions']:
                raise ValueError('unadapted evaluation model/runtime mismatch')
            for item in report['episodes']:
                ep = load(directory / item['evidence'], directory)
                episodes[(label + '-raw', item['scene_id'], item['provider'])] = ep
        else:
            if (report['model_sha256'] != model_hashes[label]
                    or report['configuration_sha256'] != plan['selector_sha256']
                    or report['source_versions'] != source['versions']):
                raise ValueError('hybrid evaluation model/configuration/runtime mismatch')
            ep = load(directory / 'episode.json')
            # Checks are a list, unlike ordinary metadata reports.
            checks_path = within(directory / 'candidate-checks.json', directory)
            sources[str(checks_path)] = sha(checks_path)
            checks = json.loads(checks_path.read_text())
            ep = annotate_fan_episode(ep, checks, configuration)
            episodes[(label + '-hybrid', report['scene_id'], report['provider'])] = ep
    # Reuse a verified common-controller Rule baseline; never run it implicitly.
    if rule_reference is None:
        rule_reference = plan['configuration'].get('rule_reference')
    if rule_reference is None:
        rule_reference = read_json(Path(plan['source']).parent / 'decision.json').get('rule_reference')
    if not rule_reference:
        raise ValueError('a saved Rule baseline is required; pass --rule-reference')
    rule_reference = within(rule_reference, ROOT / 'outputs')
    rule_report = load(rule_reference / 'captures/report.json', rule_reference)
    rule_decision = load(rule_reference / 'decision.json', rule_reference)
    if (rule_report.get('status') != 'COMPLETE' or rule_report.get('seed') != source['seed']
            or {k: v for k, v in rule_report['versions'].items() if k != 'code_sha256'}
            != {k: v for k, v in source['versions'].items() if k != 'code_sha256'}):
        raise ValueError('Rule baseline seed/contract/data/version mismatch')
    shared, changed_runtime = shared_runtime_evidence(rule_decision['source_sha256'])
    for scene, provider in pairs:
        rows = [r for r in rule_report['episodes'] if (r['scene_id'], r['provider']) == (scene, provider)]
        if len(rows) != 1:
            raise ValueError('Rule baseline coverage mismatch')
        path = within(rule_reference / 'captures' / rows[0]['evidence'], rule_reference / 'captures')
        if sha(path) != rows[0]['sha256']:
            raise ValueError('saved Rule episode checksum mismatch')
        episodes[('rule', scene, provider)] = load(path, rule_reference)
    if changed_runtime and not archived_runtime_matches(
            output, sources, model_hashes, plan['manifest_sha256'], shared):
        raise ValueError('shared Rule/SAC runtime changed without archived evaluation-time evidence: '
                         + ', '.join(changed_runtime))
    jobs = []
    for index, (scene, provider) in enumerate(pairs):
        for prefix, kind, title, variants in COMPARISONS:
            compared = [deepcopy(episodes[(variant, scene, provider)]) for variant in variants]
            for ep, variant in zip(compared, variants):
                ep['label'] = LABELS[variant]
            require_comparable(compared)
            a = compared[0]
            if (a['scene_id'], a['provider'], a['seed']) != (scene, provider, source['seed']):
                raise ValueError('episode identity differs from its evaluation pair')
            evidence = dict(scope=SCOPE, episodes=compared,
                            display_source='SAVED EVALUATION  /  no new simulation')
            ticks = render_ticks(evidence, stride)
            basename = f'{prefix}-{index:02d}-{scene}-{provider}'
            jobs.append(dict(name=basename, evidence=evidence, frame_count=len(ticks),
                             comparison_kind=kind, title=f'{title} · {provider[6:].upper()} · {scene}',
                             scene_id=scene, provider=provider,
                             panel_labels=[WEB_LABELS[v] for v in variants],
                             left_label=WEB_LABELS[variants[0]], right_label=WEB_LABELS[variants[-1]]))
    code = {name: sha(ROOT / name) for name in [
        'scripts/visualization/render_sac_evaluation.py', 'src/autonav/visualization/sac_gif.py',
        'src/autonav/visualization/sac_fan.py', 'src/autonav/visualization/sac_evidence.py',
        'src/autonav/evaluation/sac/report_metrics.py']}
    signature_data = dict(sources=sources, code=code, models=model_hashes, stride=stride,
                          manifest=plan['manifest_sha256'])
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    summaries = []
    from autonav.evaluation.sac.report_metrics import summarize
    for label, variant in [('rule_reference', 'rule'), ('hybrid', 'after-hybrid')]:
        rows = [dict(scene_id=scene, provider=provider, outcome=episodes[(variant,scene,provider)]['outcome'],
                     **episodes[(variant,scene,provider)]['summary']) for scene,provider in pairs]
        summaries.append(dict(label=label, state='COMPLETE', reused=variant=='rule', episodes=rows,
            summary=summarize(rows), by_provider={p:summarize([r for r in rows if r['provider']==p])
                                                for p in ('fixed_keep','fixed_follow')}))
    return dict(output=output, jobs=jobs, source_signature=signature, sources=signature_data,
                model_hashes=model_hashes, seed=source['seed'], stride=stride, evaluations=summaries,
                rule_reference=str(rule_reference), shared_runtime_files=shared)


def verify_gif(path):
    from PIL import Image
    with Image.open(path) as image:
        count, duration = image.n_frames, 0
        for index in range(count):
            image.seek(index)
            image.load()
            duration += image.info.get('duration', 0)
        return dict(frames=count, dimensions=list(image.size), duration_ms=duration)


def export(output, stride=2, rule_reference=None):
    from autonav.visualization.sac_gif import render
    prepared = prepare(output, stride, rule_reference)
    output, jobs, signature = prepared['output'], prepared['jobs'], prepared['source_signature']
    visualization = output / 'visualization'
    destination = visualization / ('comparison-' + signature[:12])
    published = read_json(destination / 'media.json')
    if published.get('source_signature') == signature:
        for item in published['artifacts']:
            for field, hash_field in [('path', 'gif_sha256'), ('preview_path', 'preview_sha256')]:
                path = within(ROOT / 'outputs' / item[field], destination)
                if sha(path) != item[hash_field]:
                    raise ValueError('published GIF/preview checksum mismatch')
        write_report(visualization / 'media.json', published)
        previous = read_json(output / 'gif-progress.json')
        total = sum(job['frame_count'] for job in jobs)
        previous.update(status='COMPLETE', scope=SCOPE, title='GIF 생성', unit='프레임', job_unit='영상',
                        source_signature=signature, completed_jobs=len(jobs), total_jobs=len(jobs),
                        completed_episodes=total, total_episodes=total, progress_fraction=1.,
                        remaining_seconds=0., current_phase='웹 등록 완료', error=None)
        write_report(output / 'gif-progress.json', previous)
        print(f"GIF {len(published['artifacts'])}/{len(jobs)} 완료 · 기존 파일 검증/재사용", flush=True)
        return published
    if destination.exists():
        raise FileExistsError('unverified publication directory already exists: ' + str(destination))
    work_root = output / 'gif-work'
    work_root.mkdir(exist_ok=True)
    old = read_json(output / 'gif-progress.json')
    completed = {}
    if old.get('source_signature') == signature and old.get('work_directory'):
        work = within(old['work_directory'], work_root)
        if not work.is_dir():
            raise ValueError('recorded GIF work directory is missing')
        for item in old.get('artifacts', []):
            if all(sha(within(work / item[field], work)) == item[hash_field] for field, hash_field in
                   [('gif_file', 'gif_sha256'), ('preview_file', 'preview_sha256')]):
                completed[item['id']] = item
    else:
        work = Path(tempfile.mkdtemp(prefix='export-', dir=work_root))
    total_frames = sum(job['frame_count'] for job in jobs)
    completed_frames = sum(job['frame_count'] for job in jobs if job['name'] in completed)
    newly_rendered = 0
    started = time.monotonic()
    terminal = TerminalProgress()
    state = dict(status='RUNNING', scope=SCOPE, title='GIF 생성', unit='프레임', job_unit='영상',
                 source_signature=signature, work_directory=str(work), pid=os.getpid(),
                 process_start_ticks=Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19],
                 total_jobs=len(jobs), total_episodes=total_frames, artifacts=list(completed.values()),
                 completed_jobs=len(completed), completed_episodes=completed_frames,
                 current_job=None, current_job_completed_episodes=0, current_job_total_episodes=0,
                 current_phase='렌더 준비 중', error=None)
    last_write = -1.
    def update(force=False):
        nonlocal last_write
        now = time.monotonic()
        if not force and now - last_write < 1.:
            return
        elapsed = now - started
        state.update(elapsed_seconds=elapsed,
                     progress_fraction=state['completed_episodes'] / total_frames,
                     remaining_seconds=(elapsed / newly_rendered * (total_frames - state['completed_episodes'])
                                        if newly_rendered else None), artifacts=list(completed.values()))
        if state['status'] == 'COMPLETE':
            state['remaining_seconds'] = 0.
        write_report(output / 'gif-progress.json', state)
        terminal.show(state, force=force)
        last_write = now
    try:
        update(True)
        for job in jobs:
            if job['name'] in completed:
                continue
            attempt = Path(tempfile.mkdtemp(prefix='video-', dir=work))
            gif = attempt / (job['name'] + '.gif')
            state.update(current_job=job['name'], current_job_completed_episodes=0,
                         current_job_total_episodes=job['frame_count'], current_phase='프레임 렌더 중')
            update(True)
            base = completed_frames
            last_frame = 0
            def frame_progress(done, total):
                nonlocal newly_rendered, last_frame
                newly_rendered += done - last_frame
                last_frame = done
                state.update(completed_episodes=base + done, current_job_completed_episodes=done,
                             current_phase='GIF 저장 중' if done == total else '프레임 렌더 중')
                update()
            rendered = render(job['evidence'], gif, stride, progress_callback=frame_progress)
            checked = verify_gif(gif)
            expected_duration = round(rendered['simulation_duration_s'] * 1000) + 1500
            if checked['duration_ms'] != expected_duration or checked['frames'] < 2:
                raise ValueError('exported GIF timing/frame validation failed')
            descriptor = attempt / (job['name'] + '.json')
            write_report(descriptor, dict(scope=SCOPE, source_signature=signature,
                comparison_kind=job['comparison_kind'], scene_id=job['scene_id'], provider=job['provider'],
                sources=prepared['sources'], note='Source descriptors only; original recorded episodes/checks are retained.'))
            completed[job['name']] = dict(id=job['name'], name=job['title'], comparison_kind=job['comparison_kind'],
                scene_id=job['scene_id'], provider=job['provider'], panel_labels=job['panel_labels'],
                left_label=job['left_label'], right_label=job['right_label'],
                gif_file=str(gif.relative_to(work)), preview_file=str(gif.with_suffix('.png').relative_to(work)),
                evidence_file=str(descriptor.relative_to(work)), gif_sha256=sha(gif),
                preview_sha256=sha(gif.with_suffix('.png')), render=rendered, decoded=checked)
            completed_frames += job['frame_count']
            state.update(completed_jobs=len(completed), completed_episodes=completed_frames)
            update(True)
        # Copy only committed, verified artifacts; incomplete attempts stay outside the web tree.
        publication = Path(tempfile.mkdtemp(prefix='publication-', dir=work))
        artifacts = []
        for job in jobs:
            item = dict(completed[job['name']])
            for source_field, public_field in [('gif_file', 'path'), ('preview_file', 'preview_path'),
                                                ('evidence_file', 'evidence_path')]:
                source_path = within(work / item.pop(source_field), work)
                shutil.copyfile(source_path, publication / source_path.name)
                item[public_field] = str((destination / source_path.name).relative_to(ROOT / 'outputs'))
            item.update(label='이번 실험', period='current', preview_title='마지막 상태 PNG',
                        note='같은 초기 상태·지도·주변 차량의 저장된 평가 주행입니다. 재주행이나 새 학습 없이 변환했습니다.')
            artifacts.append(item)
        media = dict(scope=SCOPE, experiment=output.name, source_signature=signature,
                     after_learner_sha256=prepared['model_hashes']['after'],
                     before_learner_sha256=prepared['model_hashes']['before'], seed=prepared['seed'],
                     stride=stride, artifacts=artifacts, evaluations=prepared['evaluations'],
                     rule_reference=prepared['rule_reference'], shared_runtime_files=prepared['shared_runtime_files'])
        write_report(publication / 'media.json', media)
        visualization.mkdir(exist_ok=True)
        publication.rename(destination)
        write_report(visualization / 'media.json', media)
        state.update(status='COMPLETE', current_phase='웹 등록 완료')
        update(True)
        return media
    except BaseException as exc:
        state.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                     error=f'{type(exc).__name__}: {exc}')
        update(True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--rule-reference', type=Path)
    args = parser.parse_args()
    export(args.output, args.stride, args.rule_reference)


if __name__ == '__main__':
    main()

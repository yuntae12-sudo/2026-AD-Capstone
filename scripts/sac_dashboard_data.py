"""Read-only adapters for local SAC experiment artifacts (standard library only)."""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path

from scripts.monitor_sac_continuation import latest_update, live
from scripts import sac_five_behavior_dashboard as joint

SCOPES = {"MATCHED_CONTINUATION_1000_TO_10000_OWN_REFRESH", "MANUAL_REFRESH_CONTINUATION"}
HYBRID_SCOPE = "HYBRID_SAC_RAW_ACTION_ADAPTER_PILOT"


def hybrid_report(path):
    report = read_json(Path(path) / "report.json")
    return report if (report.get("scope") == HYBRID_SCOPE
                      and report.get("mode") == "HYBRID_SAC_PILOT") else {}


def hybrid_live(report):
    return live(dict(report, start_ticks=report.get("process_start_ticks")))


def read_json(path):
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def inside(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("path outside outputs directory")
    return path


def experiments(outputs):
    found = []
    for path in Path(outputs).iterdir():
        if not path.is_dir() or path.is_symlink():
            continue
        report = hybrid_report(path)
        joint_report = joint.report_for(path)
        if read_json(path / "decision.json").get("scope") in SCOPES or report or joint_report:
            status = read_json(path / "status.json")
            running = ((report.get("status") == "RUNNING" and hybrid_live(report))
                       or (status.get("status") == "RUNNING" and live(status))
                       or (joint_report.get('status') == 'RUNNING' and joint.process_matches(joint_report, path)))
            stamp = max((f.stat().st_mtime for f in (path / "report.json", path / "status.json")
                         if f.is_file()), default=path.stat().st_mtime)
            found.append((running, stamp, path.name, path))
    return [item[-1] for item in sorted(found, key=lambda item: item[:3], reverse=True)]


def hybrid_evaluations(root, outputs, plan):
    """Read evaluation reports only; never use training episodes as validation."""
    groups = {key: [] for key in ("hybrid", "hybrid_before", "unadapted", "unadapted_before")}
    expected = {key: 0 for key in groups}
    links = []
    for job in plan.get("evaluation_jobs", []):
        try:
            command = job["command"]
            directory = inside(command[command.index("--output") + 1], root)
            name = job["name"]
            key = ("unadapted" if name.endswith("-unadapted") else "hybrid")
            if name.startswith("before-"):
                key += "_before"
            expected[key] += 1
            report = read_json(directory / "report.json")
            if report:
                links.append(dict(label=name + " 평가 JSON", path=str((directory / "report.json").relative_to(outputs))))
            rows = report.get("episodes", [])
            if report.get("summary") and report.get("scene_id"):
                rows = [dict(scene_id=report["scene_id"], provider=report["provider"],
                             outcome=report.get("outcome", "UNKNOWN"), **report["summary"])]
            groups[key].append((report.get("status", "WAITING"), rows))
        except (ValueError, KeyError, TypeError):
            continue
    results = []
    for key, entries in groups.items():
        rows = [row for _, values in entries for row in values]
        complete = expected[key] > 0 and len(entries) == expected[key] and all(s == "COMPLETE" for s, _ in entries)
        results.append(dict(label=key, state="COMPLETE" if complete else "PARTIAL / WAITING",
                            reused=False, summary=summarize(rows), episodes=rows,
                            by_provider={p: summarize([e for e in rows if e["provider"] == p])
                                         for p in ("fixed_keep", "fixed_follow")}))
    return results, links


def hybrid_snapshot(root, outputs, report):
    plan = read_json(root / "plan.json")
    warm, warm_target = report.get("warmup_collected", 0), report.get("warmup_target", 5000)
    updates = max(report.get("updates", 0), latest_update(root / "updates.jsonl"))
    target = report.get("update_target", 1000)
    alive = hybrid_live(report)
    evaluation = read_json(root / "evaluation-progress.json")
    results, links = hybrid_evaluations(root, outputs, plan)
    after = next(e for e in results if e["label"] == "hybrid")
    state = report.get("status", "WAITING")
    running = state == "RUNNING"
    phase = "SELF_WARMUP" if warm < warm_target else "SAC_UPDATES"
    if not running:
        phase = "TRAINING_FINISHED" if state == "COMPLETE" else state
    evaluation_running = evaluation.get("status") == "RUNNING"
    if state == "COMPLETE" and evaluation_running:
        state, phase, alive = "RUNNING", "EVALUATION", hybrid_live(evaluation)
    arm = dict(arm="hybrid", updates=updates, total=target, inherited=0,
               extra=updates, target=target, state=report.get("status", "WAITING"),
               process_alive=hybrid_live(report), job_state=report.get("status", "WAITING"),
               evaluation_count=after["summary"]["episodes"], evaluation_state=after["state"],
               curve=curve(root / "updates.jsonl"), restoration={})
    jobs = [dict(name="hybrid-warmup", state="COMPLETE" if warm >= warm_target else state,
                 alive=running and phase == "SELF_WARMUP" and alive),
            dict(name="hybrid-updates", state=("COMPLETE" if updates >= target else
                 report.get("status", "WAITING") if warm >= warm_target else "WAITING"),
                 alive=running and phase == "SAC_UPDATES" and alive),
            dict(name="hybrid-evaluation", state=evaluation.get("status", "WAITING"),
                 alive=evaluation_running and hybrid_live(evaluation))]
    media = []
    folder = root / "visualization"
    if folder.is_dir():
        for path in sorted(folder.rglob("*.gif"))[:40]:
            try:
                path = inside(path, root)
                media.append(dict(label="이번 실험", period="current", name=path.name,
                                  path=str(path.relative_to(outputs))))
            except ValueError:
                continue
    # Reused diagnostics keep their source-model binding and an explicit label.
    try:
        source = inside(plan["source"], outputs)
        for item in fan_media(source.parent, outputs, {"models": {"source": str(source)}}):
            item["note"] = "학습 전 모델의 기존 진단이며 이번 학습 결과가 아닙니다. " + item.get("note", "")
            media.append(item)
    except (ValueError, KeyError):
        pass
    for filename in ("report.json", "plan.json", "preflight.json", "evaluation-progress.json"):
        if (root / filename).is_file():
            links.append(dict(label=filename, path=str((root / filename).relative_to(outputs))))
    scenes = plan.get("configuration", {}).get("evaluation_scenes", [])
    return dict(name=root.name, scope=HYBRID_SCOPE, kind="hybrid_pilot", phase=phase,
                updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                report_updated_at=datetime.fromtimestamp((root / "report.json").stat().st_mtime).astimezone().isoformat(timespec="seconds"),
                state=state, process_alive=alive, seed=report.get("seed"), arms=[arm],
                warmup=dict(collected=warm, target=warm_target),
                inherited_actor_updates=report.get("inherited_actor_updates", 0),
                collection=dict(valid_transitions=report.get("valid_transitions", 0),
                    episodes=report.get("episodes", 0), by_provider=report.get("collected_by_provider", {}),
                    adapter_interventions=report.get("adapter_interventions", 0),
                    elapsed_seconds=report.get("elapsed_seconds", 0), device=report.get("device")),
                evaluations=results, evaluation_order=["hybrid", "hybrid_before", "unadapted", "unadapted_before"],
                evaluation_target=len(scenes) * 2, evaluation_progress=evaluation,
                jobs=jobs, workers=[], media=media, links=links, logs=[],
                total_extra=min(warm, warm_target) + min(updates, target), total_target=warm_target + target)


def summarize(episodes):
    ticks = sum(e["ticks"] for e in episodes)
    outcomes = Counter(e["outcome"] for e in episodes)
    return dict(episodes=len(episodes), scenes=len({e["scene_id"] for e in episodes}),
                ticks=ticks, outcomes=dict(outcomes),
                success_rate=outcomes["ROUTE_GOAL"] / len(episodes) if episodes else None,
                collision_rate=outcomes["COLLISION"] / len(episodes) if episodes else None,
                **{k: sum(e[k] for e in episodes) / ticks if ticks else None
                   for k in ("rejected", "braking", "stationary")},
                mean_return=math.fsum(e["return_training"] for e in episodes) / len(episodes)
                if episodes else None)


def curve(path, limit=250):
    """Bucket means over complete JSONL rows; incomplete trailing writes are ignored."""
    keys = ("actor_loss", "q1_loss", "q2_loss", "alpha", "actor_q1_abs_max", "target_abs_max")
    rows = []
    try:
        with Path(path).open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and isinstance(row.get("update"), (int, float)):
                        rows.append(row)
                except ValueError:
                    continue
    except OSError:
        pass
    width = max(1, math.ceil(len(rows) / limit))
    points = []
    for start in range(0, len(rows), width):
        batch = rows[start:start + width]
        point = {"update": batch[-1]["update"]}
        for key in keys:
            values = [r[key] for r in batch if isinstance(r.get(key), (int, float))
                      and math.isfinite(r[key])]
            point[key] = math.fsum(values) / len(values) if values else None
        points.append(point)
    return dict(points=points, rows=len(rows), bucket_size=width)


def fan_media(root, outputs, decision):
    """Curated diagnostics belong to their parent run, never its main metrics."""
    result = []
    models = {inside(p, outputs) for p in decision.get("models", {}).values()}
    for manifest in sorted(Path(outputs).glob("*/fan-media.json"))[:40]:
        try:
            manifest = inside(manifest, outputs)
            data = read_json(manifest)
            if data.get("scope") != "SAVED_SEVEN_FAN_VISUALIZATION" or data.get("parent_experiment") != root.name:
                continue
            source = inside(Path(outputs) / data["source_model"], outputs)
            if source not in models:
                continue
            model = read_json(source / "report.json")
            if data.get("source_learner_sha256") != model.get("arms", {}).get("online", {}).get("learner_sha256"):
                continue
            for artifact in data.get("artifacts", [])[:20]:
                path = inside(Path(outputs) / artifact["path"], outputs)
                if path.is_file() and path.suffix.lower() == ".gif":
                    item = dict(label="7개 부채꼴 진단", period="fan",
                                       name=artifact.get("title", path.name),
                                       path=str(path.relative_to(outputs)),
                                       note=artifact.get("note", "같은 SAC 가중치에 7개 기하 후보를 적용한 진단입니다. 새 학습 결과가 아닙니다."))
                    priority = artifact.get("priority", 0)
                    item["priority"] = priority if type(priority) in (int, float) and math.isfinite(priority) else 0
                    if artifact.get("preview_path"):
                        preview = inside(Path(outputs) / artifact["preview_path"], outputs)
                        if preview.is_file() and preview.suffix.lower() == ".png":
                            item.update(preview_path=str(preview.relative_to(outputs)),
                                        preview_title=artifact.get("preview_title", "후보 경로 확대 PNG"))
                    if artifact.get("analysis_path"):
                        analysis = inside(Path(outputs) / artifact["analysis_path"], outputs)
                        if analysis.is_file() and analysis.suffix.lower() == ".png":
                            item.update(analysis_path=str(analysis.relative_to(outputs)),
                                        analysis_title=artifact.get("analysis_title", "거절 이유 분석 PNG"))
                    result.append(item)
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return sorted(result, key=lambda item: -item["priority"])


def snapshot(root, outputs):
    root = inside(root, outputs)
    joint_report = joint.report_for(root)
    if joint_report:
        return joint.snapshot(root, outputs, joint_report)
    report = hybrid_report(root)
    if report:
        return hybrid_snapshot(root, outputs, report)
    decision = read_json(root / "decision.json")
    if decision.get("scope") not in SCOPES:
        raise ValueError("unsupported experiment")
    status = read_json(root / "status.json")
    total = decision["total_updates_per_arm"]
    inherited = decision["inherited_updates_per_arm"]
    arms = decision.get("active_arms", ["candidate", "control"])
    jobs = status.get("jobs", [])
    cards, evaluations, media = [], [], []
    links = []
    for arm in arms:
        model = inside(decision["models"][arm], outputs)
        report = read_json(model / "report.json")
        updates = max(inherited, report.get("updates", inherited), latest_update(model / "updates.jsonl"))
        job = next((j for j in jobs if j.get("name") == f"{arm}-train{total}"), {})
        evaluation = read_json(root / f"{arm}-validation/report.json")
        cards.append(dict(arm=arm, updates=updates, total=total, inherited=inherited,
                          extra=max(0, updates - inherited), target=total-inherited,
                          state=report.get("status", "WAITING"),
                          process_alive=live(job), job_state=job.get("status", "WAITING"),
                          evaluation_count=len(evaluation.get("episodes", [])),
                          evaluation_state=evaluation.get("status", "WAITING"),
                          curve=curve(model / "updates.jsonl"),
                          restoration=read_json(model / "restoration-progress.json")))
    for label, dirs in decision.get("cohorts", {}).items():
        rows, states = [], []
        for directory in dirs:
            directory = inside(directory, outputs)
            report = read_json(directory / "report.json")
            states.append(report.get("status", "WAITING"))
            rows.extend(report.get("episodes", []))
            if report:
                links.append(dict(label=label + " 평가 JSON", path=str((directory / "report.json").relative_to(outputs))))
        evaluations.append(dict(label=label, state="COMPLETE" if states and all(s == "COMPLETE" for s in states) else "PARTIAL / WAITING",
                                reused=label not in arms, summary=summarize(rows),
                                by_provider={p: summarize([e for e in rows if e["provider"] == p])
                                             for p in ("fixed_keep", "fixed_follow")}, episodes=rows))
    rule = decision.get("rule_reference")
    if rule:
        report = read_json(inside(rule, outputs) / "captures/report.json")
        rows = report.get("episodes", [])
        evaluations.append(dict(label="rule_reference", state=report.get("status", "WAITING"), reused=True,
                                summary=summarize(rows), by_provider={p: summarize([e for e in rows if e["provider"] == p])
                                for p in ("fixed_keep", "fixed_follow")}, episodes=rows))
    # Current GIFs and explicitly identified prior candidates are never mixed silently.
    media_roots = [(root / "visualization", "이번 실험")]
    for arm in arms:
        old = decision.get("models", {}).get(arm + "1000")
        if old:
            media_roots.append((inside(old, outputs).parent / "visualization", arm + " · 이전 1,000회"))
    for folder, label in media_roots:
        if folder.exists():
            for path in sorted(folder.rglob("*.gif"))[:40]:
                try:
                    path = inside(path, outputs)
                except ValueError:
                    continue
                media.append(dict(label=label, name=path.name, path=str(path.relative_to(outputs))))
    media.extend(fan_media(root, outputs, decision))
    workers = []
    for name in ("failure-analysis-job", "visualization", "policy-diagnostics", "capture-metrics-job"):
        worker = read_json(root / name / "status.json")
        if worker:
            workers.append(dict(name=name, state=worker.get("status"), alive=live(worker)))
    for name in ("candidate-preliminary-review.json", "full-validation-review.json", "decision.json"):
        if (root / name).is_file():
            links.append(dict(label=name, path=str((root / name).relative_to(outputs))))
    logs = []
    for path in sorted(root.glob("*.log")):
        try:
            with path.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 6000))
                tail = stream.read().decode("utf-8", errors="replace")
            logs.append(dict(name=path.name, tail=tail))
        except OSError:
            continue
    return dict(name=root.name, scope=decision["scope"], updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                state=status.get("status", "UNKNOWN"), process_alive=live(status),
                seed=decision.get("seed"), arms=cards, evaluations=evaluations,
                evaluation_target=len(decision.get("all_validation_pairs", [])),
                jobs=[dict(name=j.get("name"), state=j.get("status"), alive=live(j),
                           exit_code=j.get("exit_code")) for j in jobs], workers=workers,
                media=media, links=links, logs=logs,
                total_extra=sum(min(a["extra"], a["target"]) for a in cards),
                total_target=sum(a["target"] for a in cards))

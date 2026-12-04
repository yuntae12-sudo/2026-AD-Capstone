"""Frozen PPO → SAC → fan → PD development evaluation, with no training path."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess

from autonav.io import read_json, write_json, json_line
from autonav.paths import repository_root

SCOPE = "FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_rows(manifest, *, scene_paths=None, limit=0):
    """Use validation only; one run per raw scene/start, never per mode label."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    manifest = Path(manifest).resolve()
    data = read_json(manifest)
    if data.get("schema_version") == "five_behavior_scene_manifest_v1":
        from autonav.scenarios.five_behavior_manifest import NativeScenes
        source = NativeScenes(manifest).evaluation_rows(None)
    elif data.get("schema") == "ppo-five-behavior-development-v1":
        locations = read_json(scene_paths) if scene_paths else {}
        source = [dict(r, proto_path=locations.get(r["scene_id"], r["proto"]))
                  for r in data["rows"] if r["split"] == "validation"]
    else:
        raise ValueError("unsupported development manifest")
    unique = {}
    for row in source:
        key = row["raw_sha256"], row["start_frame"]
        if key not in unique:
            unique[key] = dict(row, source_modes=[])
        if row.get("mode") and row["mode"] not in unique[key]["source_modes"]:
            unique[key]["source_modes"].append(row["mode"])
    rows = list(unique.values())[:limit or None]
    if not rows:
        raise ValueError("no development validation conditions")
    for row in rows:
        path = Path(row["proto_path"])
        if not path.is_file() or digest(path) != row["raw_sha256"]:
            raise ValueError("missing or mismatched original scene: " + row["scene_id"])
        row["proto_path"] = str(path.resolve())
    return rows, dict(source_conditions=len(source), unique_conditions_available=len(unique),
                      selected_conditions=len(rows), unique_scenes=len({r["raw_sha256"] for r in rows}),
                      recorded_groups=len({r["group_id"] for r in rows}),
                      independent_test=False, forced_initial_actions=False)


def prepare(configuration, manifest, ppo_checkpoint, sac_checkpoint, *, scene_paths=None, limit=0):
    root = repository_root()
    config = read_json(configuration)
    if config.get("scope") != SCOPE or config.get("training_permitted") is not False:
        raise ValueError("expected a frozen PPO/SAC evaluation configuration")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("invalid evaluation seed")
    rows, denominator = select_rows(manifest, scene_paths=scene_paths, limit=limit)
    spec = read_json(root / config["ppo_specification"])
    migration = read_json(root / config["sac_migration"])
    files = {str(Path(configuration).resolve()): digest(configuration),
             str(Path(manifest).resolve()): digest(manifest)}
    for name in ("environment_configuration", "selector_configuration", "ppo_specification", "sac_migration"):
        path = root / config[name]
        files[str(path.resolve())] = digest(path)
    for directory, name, expected in (
        (ppo_checkpoint, "state.msgpack", spec["state_sha256"]),
        (ppo_checkpoint, "metadata.json", spec["metadata_sha256"]),
        (sac_checkpoint, "learner.msgpack", migration["learner_sha256"]),
        (sac_checkpoint, "manifest.json", migration["manifest_sha256"]),
    ):
        path = Path(directory).resolve() / name
        if digest(path) != expected:
            raise ValueError("model artifact checksum mismatch: " + str(path))
        files[str(path)] = expected
    if scene_paths:
        files[str(Path(scene_paths).resolve())] = digest(scene_paths)
    sources = {str(p.relative_to(root)): digest(p) for p in (root / "src/autonav").rglob("*.py")}
    sources["scripts/evaluation/evaluate_ppo_sac.py"] = digest(root / "scripts/evaluation/evaluate_ppo_sac.py")
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return dict(scope=SCOPE, status="PREPARED_NOT_RUN", seed=config["seed"],
                configuration=config, input_sha256=files, source_sha256=sources,
                code_head=head, code_uncommitted=bool(subprocess.check_output(
                    ["git", "-C", str(root), "status", "--porcelain"], text=True)),
                rows=rows, denominator=denominator, episodes=[], physical_ticks=0,
                training_updates=0, performance_qualified=False, forced_actions=False,
                ppo_checkpoint=str(Path(ppo_checkpoint).resolve()),
                sac_checkpoint=str(Path(sac_checkpoint).resolve()))


def drive_episode(environment, boundary, ppo, sac, selector, row, ticks, decisions, *, max_ticks=0, progress=None):
    from autonav.contracts.planning import to_wire
    from autonav.integration.ppo_sac import PPOSACBridge, ACTION_NAMES
    from autonav.evaluation.sac.drive_context import plain
    if max_ticks < 0:
        raise ValueError("max_ticks must be nonnegative")
    counts, actions, sources, completions = Counter(), Counter(), Counter(), set()

    def choose(observation):
        prediction = ppo.evaluate(observation)
        actions[ACTION_NAMES[prediction.action]] += 1
        json_line(decisions, dict(scene_id=row["scene_id"], start_frame=row["start_frame"],
            token=to_wire(observation.token), action_mask=observation.action_mask.tolist(),
            logits=prediction.logits.tolist(), value=prediction.value, action=ACTION_NAMES[prediction.action],
            candidate_token=observation.candidate_tokens[prediction.action], forced=False))
        return prediction.action

    bridge = PPOSACBridge(environment, choose, sac.propose, selector, action_names=ACTION_NAMES)
    while not (boundary.terminated or boundary.truncated):
        if max_ticks and counts["ticks"] >= max_ticks:
            break
        old_tick = environment.tick
        step = bridge.step(boundary)
        boundary = step.boundary
        if step.receipt is not None and not step.receipt.accepted:
            raise ValueError("PPO command rejected: " + str(step.receipt.reason))
        if step.result is None or environment.tick != old_tick + 1:
            raise ValueError("bridge must advance exactly one physical tick")
        result = step.result
        mode = result.executed_command_snapshot.draft.maneuver.value
        sources[result.source.value] += 1
        counts["ticks"] += 1
        counts["checker_rejections"] += int(not result.check_result.valid)
        if step.selection:
            counts["adapter_changes"] += int(step.selection["policy_action_changed"])
            counts["all_candidates_failed"] += int(step.selection["selected_offset_m"] is None)
        stop_resumed = (mode == "STOP" and not (boundary.terminated or boundary.truncated)
                        and environment.command.draft.maneuver.value != "STOP")
        if environment.completion_event or (mode == "STOP" and environment.feedback.stage.value == "HOLD") or stop_resumed:
            completions.add((mode, result.executed_command_snapshot.command_id))
        json_line(ticks, dict(scene_id=row["scene_id"], start_frame=row["start_frame"],
            tick=environment.tick, pre_token=to_wire(result.pre_token), next_token=to_wire(boundary.token),
            command=to_wire(result.executed_command_snapshot), receipt=to_wire(step.receipt),
            source=result.source.value, stage=environment.feedback.stage.value,
            check_valid=result.check_result.valid, check_reason=to_wire(result.check_result.reason),
            flags=list(result.event_flags), terminal_reason=to_wire(boundary.terminal_reason),
            proposal=to_wire(step.policy_proposal), selection=plain(step.selection)))
        if progress:
            progress(row, counts["ticks"], dict(actions))
    return dict(scene_id=row["scene_id"], start_frame=row["start_frame"], raw_sha256=row["raw_sha256"],
                group_id=row["group_id"], source_modes=row["source_modes"], forced_initial_action=False,
                outcome=boundary.terminal_reason.value if boundary.terminal_reason else "BUDGET_LIMIT",
                episode_finished=bool(boundary.terminated or boundary.truncated), counts=dict(counts),
                ppo_decisions=dict(actions), sources=dict(sources),
                completed_commands=dict(Counter(mode for mode, _ in completions)))


def run(plan, output, *, max_ticks=0):
    """Called only by the user's explicit run command; preserves partial results."""
    import jax
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.decision.ppo.policy import FiveBehaviorPolicy
    from autonav.planning.sac.inference_checkpoint import load_policy
    from autonav.planning.fan.configuration import command_selector
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    root, output = repository_root(), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import importlib.metadata
    report = dict(plan, status="RUNNING", pid=os.getpid(), max_ticks_per_episode=max_ticks,
                  episodes=[], physical_ticks=0,
                  started_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                  inference_platform=jax.default_backend(),
                  packages={name: importlib.metadata.version(name) for name in
                            ("jax", "jaxlib", "flax", "numpy", "scipy", "tensorflow", "shapely")})
    report["process_start_ticks"] = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    write_json(output / "report.json", report)
    config = plan["configuration"]
    try:
        ppo = FiveBehaviorPolicy(plan["ppo_checkpoint"], specification=root / config["ppo_specification"])
        sac = load_policy(plan["sac_checkpoint"], root / config["sac_migration"], seed=plan["seed"], deterministic=True)
        def progress(row, tick, actions):
            report["current_episode"] = dict(scene_id=row["scene_id"], start_frame=row["start_frame"], ticks=tick, ppo_decisions=actions)
            report["physical_ticks"] = sum(r["counts"]["ticks"] for r in report["episodes"]) + tick
            write_json(output / "report.json", report)
        with jax.default_device(jax.devices("cpu")[0]), (output / "ticks.jsonl").open("x") as ticks, (output / "decisions.jsonl").open("x") as decisions:
            for row in plan["rows"]:
                if digest(row["proto_path"]) != row["raw_sha256"]:
                    raise ValueError("raw scenario changed after preparation")
                scenario = parse_scenario(Path(row["proto_path"]).read_bytes())
                if scenario.scenario_id != row["scene_id"]:
                    raise ValueError("scenario identity mismatch")
                environment = FiveBehaviorEnvironment(root / config["environment_configuration"])
                boundary = environment.reset(at_frame(scenario, row["start_frame"]), seed=plan["seed"])
                if environment.start_frame != row["start_frame"] or not boundary.needs_ppo_action:
                    raise ValueError("native PPO reset boundary mismatch")
                selector = command_selector(read_json(root / config["selector_configuration"]))
                report["episodes"].append(drive_episode(environment, boundary, ppo, sac, selector,
                    row, ticks, decisions, max_ticks=max_ticks, progress=progress))
                report["current_episode"] = None
                write_json(output / "report.json", report)
        report["status"] = "COMPLETE" if all(r["episode_finished"] for r in report["episodes"]) else "BUDGET_LIMIT"
    except BaseException as exc:
        report.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=repr(exc))
        raise
    finally:
        report["inputs_unchanged"] = all(Path(p).is_file() and digest(p) == h for p, h in plan["input_sha256"].items())
        report["finished_at"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
        if not report["inputs_unchanged"]:
            report.update(status="FAILED", error="input or model artifacts changed during evaluation")
        report["outcomes"] = dict(Counter(r["outcome"] for r in report["episodes"]))
        report["ppo_decisions"] = dict(sum((Counter(r["ppo_decisions"]) for r in report["episodes"]), Counter()))
        write_json(output / "report.json", report)
    if report["status"] == "FAILED":
        raise ValueError(report["error"])
    return report

"""Frozen PPO → SAC → fan → PD development evaluation, with no training path."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import subprocess

from autonav.io import read_json, write_json, json_line
from autonav.paths import repository_root

SCOPE = "FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION"
DIAGNOSTIC_SCOPE = "PPO_SAC_BEHAVIOR_DIAGNOSTIC"
SUPPLIERS = ("PPO", "KEEP", "FOLLOW", "INITIAL_MERGE", "INITIAL_AVOID", "INITIAL_STOP")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_rows(manifest, *, scene_paths=None, limit=0, split='validation'):
    """Select a declared split; train rows are for explicit frozen diagnostics."""
    if split not in ('train','validation'):
        raise ValueError('unsupported diagnostic split')
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    manifest = Path(manifest).resolve()
    data = read_json(manifest)
    if data.get("schema_version") == "five_behavior_scene_manifest_v1":
        from autonav.scenarios.five_behavior_manifest import NativeScenes
        scenes = NativeScenes(manifest)
        source = scenes.evaluation_rows(None) if split=='validation' else [r for r in scenes.rows if r['split']==split]
    elif data.get("schema") == "ppo-five-behavior-development-v1":
        locations = read_json(scene_paths) if scene_paths else {}
        source = [dict(r, proto_path=locations.get(r["scene_id"], r["proto"]))
                  for r in data["rows"] if r["split"] == split]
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
                      independent_test=False, forced_initial_actions=False, data_split=split)


def diagnostic_rows(rows, specification):
    """Expand explicit development conditions without inflating scene counts."""
    if specification.get("scope") != DIAGNOSTIC_SCOPE or specification.get("training_permitted") is not False:
        raise ValueError("expected a frozen behavior diagnostic specification")
    cases = specification.get("cases", [])
    if not cases:
        raise ValueError("diagnostic cases must not be empty")
    selected, seen = [], set()
    for case in cases:
        name = case["case_id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("diagnostic case IDs must be nonempty and unique")
        if case["supplier"] not in SUPPLIERS:
            raise ValueError("unsupported diagnostic supplier")
        matches = [r for r in rows if (r["scene_id"], r["start_frame"]) ==
                   (case["scene_id"], case["start_frame"])]
        if len(matches) != 1:
            raise ValueError("diagnostic condition must identify one development scene/start: " + name)
        seen.add(name)
        selected.append(dict(matches[0], case_id=name, supplier=case["supplier"], diagnostic=True))
    return selected


def diagnostic_action(prediction, mask, supplier, decision_index):
    """Never unmask an action. FOLLOW uses KEEP only after its target is unavailable."""
    from autonav.integration.ppo_sac import ACTION_NAMES
    if supplier not in SUPPLIERS:
        raise ValueError("unsupported diagnostic supplier")
    if supplier == "PPO" or (supplier.startswith("INITIAL_") and decision_index > 0):
        return prediction, False, "PPO"
    requested = supplier.removeprefix("INITIAL_")
    index = ACTION_NAMES.index(requested)
    if mask[index]:
        return index, True, "DIAGNOSTIC_" + supplier
    if supplier == "FOLLOW" and decision_index > 0 and mask[0]:
        return 0, True, "FOLLOW_UNAVAILABLE_KEEP"
    raise ValueError("diagnostic requested action unavailable: " + requested)


def candidate_evidence(environment, observation):
    from autonav.contracts.planning import to_wire
    from autonav.integration.ppo_sac import ACTION_NAMES
    generated = {mode.value: to_wire(value[0]) for mode, value in environment.candidates().items()}
    return dict(generated_candidates=generated,
        availability={name: ("AVAILABLE" if observation.action_mask[i] else
            "BINDING_UNAVAILABLE" if name in generated else "NOT_GENERATED")
            for i, name in enumerate(ACTION_NAMES)},
        candidate_commands=observation.candidate_commands.tolist(),
        candidate_command_field_mask=observation.candidate_command_field_mask.tolist(),
        candidate_agent_slots=observation.candidate_agent_slots.tolist(),
        candidate_lane_slots=observation.candidate_lane_slots.tolist())


def inspect_initial_observations(plan):
    """Reset and infer once per distinct condition. No select, physics step or training."""
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.decision.ppo.policy import FiveBehaviorPolicy
    from autonav.scenarios.five_behavior_selection import at_frame
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.integration.ppo_sac import ACTION_NAMES
    root, config = repository_root(), plan['configuration']
    ppo = FiveBehaviorPolicy(plan['ppo_checkpoint'], specification=root / config['ppo_specification'])
    result, seen = [], set()
    for row in plan['rows']:
        key = row['raw_sha256'], row['start_frame']
        if key in seen:
            continue
        seen.add(key)
        if digest(row['proto_path']) != row['raw_sha256']:
            raise ValueError('raw scenario changed after preparation')
        scenario = parse_scenario(Path(row['proto_path']).read_bytes())
        if scenario.scenario_id != row['scene_id']:
            raise ValueError('scenario identity mismatch')
        e = FiveBehaviorEnvironment(root / config['environment_configuration'])
        boundary = e.reset(at_frame(scenario, row['start_frame']), seed=plan['seed'])
        if e.start_frame != row['start_frame'] or not boundary.needs_ppo_action:
            raise ValueError('native PPO reset boundary mismatch')
        observation = boundary.ppo_observation
        prediction = ppo.evaluate(observation)
        for case in plan['rows']:
            if (case['raw_sha256'], case['start_frame']) == key:
                diagnostic_action(prediction.action, observation.action_mask, case.get('supplier', 'PPO'), 0)
        result.append(dict(scene_id=row['scene_id'], start_frame=row['start_frame'],
            raw_sha256=row['raw_sha256'], action_mask=observation.action_mask.tolist(),
            logits=prediction.logits.tolist(), value=prediction.value,
            ppo_prediction=ACTION_NAMES[prediction.action], physical_ticks=0,
            **candidate_evidence(e, observation)))
    return result


def prepare(configuration, manifest, ppo_checkpoint, sac_checkpoint, *, scene_paths=None, limit=0,
            diagnostic_plan=None, current_lane_bounds_trial=None,minimum_sweep_interval_s=None,footprint_refinement=None):
    root = repository_root()
    config = read_json(configuration)
    if minimum_sweep_interval_s is None:minimum_sweep_interval_s=config.get('minimum_sweep_interval_s',.002)
    if footprint_refinement is None:footprint_refinement=config.get('footprint_refinement_trial',False)
    if minimum_sweep_interval_s not in (.001,.002):raise ValueError('unsupported sweep comparison')
    if type(footprint_refinement) is not bool:raise ValueError('footprint trial flag must be boolean')
    if current_lane_bounds_trial is None:
        current_lane_bounds_trial=config.get('current_lane_bounds_trial',False)
    if type(current_lane_bounds_trial) is not bool:
        raise ValueError('current_lane_bounds_trial must be boolean')
    if config.get("scope") != SCOPE or config.get("training_permitted") is not False:
        raise ValueError("expected a frozen PPO/SAC evaluation configuration")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("invalid evaluation seed")
    split=config.get('diagnostic_split','validation')
    if split not in ('train','validation') or (split=='train' and not diagnostic_plan):
        raise ValueError('train split requires an explicit frozen diagnostic plan')
    rows, denominator = select_rows(manifest, scene_paths=scene_paths, limit=limit, split=split)
    diagnostic = None
    if diagnostic_plan:
        if limit:
            raise ValueError("diagnostic plan cannot be combined with --limit")
        diagnostic = read_json(diagnostic_plan)
        rows = diagnostic_rows(rows, diagnostic)
        denominator.update(selected_conditions=len({(r['raw_sha256'], r['start_frame']) for r in rows}),
            planned_episodes=len(rows), unique_scenes=len({r['raw_sha256'] for r in rows}),
            recorded_groups=len({r['group_id'] for r in rows}),
            forced_initial_actions=any(r['supplier'] != 'PPO' for r in rows))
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
    if diagnostic_plan:
        files[str(Path(diagnostic_plan).resolve())] = digest(diagnostic_plan)
    sources = {str(p.relative_to(root)): digest(p) for p in (root / "src/autonav").rglob("*.py")}
    sources["scripts/evaluation/evaluate_ppo_sac.py"] = digest(root / "scripts/evaluation/evaluate_ppo_sac.py")
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return dict(scope=SCOPE, status="PREPARED_NOT_RUN", seed=config["seed"],
                configuration=config, input_sha256=files, source_sha256=sources,
                code_head=head, code_uncommitted=bool(subprocess.check_output(
                    ["git", "-C", str(root), "status", "--porcelain"], text=True)),
                rows=rows, denominator=denominator, episodes=[], physical_ticks=0,
                training_updates=0, performance_qualified=False,
                forced_actions=denominator['forced_initial_actions'], diagnostic_plan=diagnostic,
                current_lane_bounds_trial=current_lane_bounds_trial,
                minimum_sweep_interval_s=minimum_sweep_interval_s,
                footprint_refinement_trial=bool(footprint_refinement),
                ppo_checkpoint=str(Path(ppo_checkpoint).resolve()),
                sac_checkpoint=str(Path(sac_checkpoint).resolve()))


def drive_episode(environment, boundary, ppo, sac, selector, row, ticks, decisions, *, max_ticks=0, progress=None):
    from autonav.contracts.planning import to_wire
    from autonav.integration.ppo_sac import PPOSACBridge, ACTION_NAMES
    from autonav.evaluation.sac.drive_context import plain
    from dataclasses import asdict
    if max_ticks < 0:
        raise ValueError("max_ticks must be nonnegative")
    counts, actions, sources, completions = Counter(), Counter(), Counter(), set()
    executed, shadow = Counter(), Counter()
    supplier = row.get("supplier", "PPO")
    diagnostic = row.get("diagnostic", False)
    decision_index = 0
    forced_initial = False

    def choose(observation):
        nonlocal decision_index, forced_initial
        prediction = ppo.evaluate(observation)
        action, forced, reason = diagnostic_action(prediction.action, observation.action_mask, supplier, decision_index)
        if decision_index == 0:
            forced_initial = forced
        decision_index += 1
        executed[ACTION_NAMES[action]] += 1
        (shadow if forced else actions)[ACTION_NAMES[prediction.action]] += 1
        evidence = {}
        if diagnostic:
            evidence = candidate_evidence(environment, observation)
        json_line(decisions, dict(scene_id=row["scene_id"], start_frame=row["start_frame"],
            case_id=row.get("case_id"), supplier=supplier, selection_reason=reason,
            token=to_wire(observation.token), action_mask=observation.action_mask.tolist(),
            logits=prediction.logits.tolist(), value=prediction.value, action=ACTION_NAMES[action],
            ppo_prediction=ACTION_NAMES[prediction.action],
            candidate_token=observation.candidate_tokens[action], forced=forced, **evidence))
        return action

    context = {}
    reward_context = {}
    def capture_reward_context(e):
        from autonav.scenarios.road_geometry import project
        reward_context.update(before=e.ego, previous=e.ego_at(e.frame-1), route=e.route,
                              progress=project(e.route.center,e.ego.position)[0])

    def propose(e, token):
        if diagnostic:
            # The selected command can affect forecasts; snapshot after command acceptance.
            context['checker_objects_before'] = plain([asdict(v) for v in e._check_objects()])
            capture_reward_context(e)
        return sac.propose(e, token)

    bridge = PPOSACBridge(environment, choose, propose, selector, action_names=ACTION_NAMES)
    while not (boundary.terminated or boundary.truncated):
        if max_ticks and counts["ticks"] >= max_ticks:
            break
        old_tick = environment.tick
        context = {}
        if diagnostic:
            # Capture current observations only. Do not add any future ground truth to policies.
            context = dict(ego_before=plain(asdict(environment.ego)),
                objects_before=plain({k: asdict(v) for k, v in environment._objects().items()}))
            capture_reward_context(environment)
        step = bridge.step(boundary)
        boundary = step.boundary
        if step.receipt is not None and not step.receipt.accepted:
            raise ValueError("PPO command rejected: " + str(step.receipt.reason))
        if step.result is None or environment.tick != old_tick + 1:
            raise ValueError("bridge must advance exactly one physical tick")
        result = step.result
        if diagnostic:
            from autonav.training.sac.five_behavior import reward_for_tick
            reward = reward_for_tick(environment, result, **reward_context)
            context['training_reward'] = plain(asdict(reward))
            context['completion_event'] = bool(environment.completion_event)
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
        traffic_detail={}
        if diagnostic and getattr(environment,'traffic_experiment',None):
            from autonav.environment.five_behavior.reactive_rear import snapshot
            traffic_detail=dict(traffic=environment.traffic_experiment,traffic_state=snapshot(environment))
        json_line(ticks, dict(scene_id=row["scene_id"], start_frame=row["start_frame"],
            case_id=row.get("case_id"), supplier=supplier,
            tick=environment.tick, pre_token=to_wire(result.pre_token), next_token=to_wire(boundary.token),
            command=to_wire(result.executed_command_snapshot), receipt=to_wire(step.receipt),
            source=result.source.value, stage=environment.feedback.stage.value,
            check_valid=result.check_result.valid, check_reason=to_wire(result.check_result.reason),
            flags=list(result.event_flags), terminal_reason=to_wire(boundary.terminal_reason),
            proposal=to_wire(step.policy_proposal), selection=plain(step.selection),
            **traffic_detail,
            **(dict(context, ego_after=plain(asdict(environment.ego)),
                    actual_control=to_wire(result.actual_control)) if diagnostic else {})))
        if progress:
            progress(row, counts["ticks"], dict(actions),
                     executed_decisions=dict(executed), shadow_ppo_predictions=dict(shadow))
    return dict(scene_id=row["scene_id"], start_frame=row["start_frame"], raw_sha256=row["raw_sha256"],
                group_id=row["group_id"], source_modes=row["source_modes"], forced_initial_action=forced_initial,
                case_id=row.get("case_id"), supplier=supplier,
                outcome=boundary.terminal_reason.value if boundary.terminal_reason else "BUDGET_LIMIT",
                episode_finished=bool(boundary.terminated or boundary.truncated), counts=dict(counts),
                ppo_decisions=dict(actions), executed_decisions=dict(executed), shadow_ppo_predictions=dict(shadow),
                sources=dict(sources),
                completed_commands=dict(Counter(mode for mode, _ in completions)))


def execution_selector(configuration, *, current_lane_bounds_trial=False):
    """Explicit generator comparison; never changes safety or learned weights."""
    from autonav.planning.fan.configuration import command_selector
    selector = command_selector(configuration)
    if current_lane_bounds_trial:
        from autonav.evaluation.sac.keep_progress_trial import install_current_lane_bounds
        reference = selector.restart
        while hasattr(reference, 'reference'):
            reference = reference.reference
        if reference is None or not hasattr(reference, 'make_distances'):
            raise ValueError('current-lane comparison requires a command reference')
        install_current_lane_bounds(reference)
    return selector


def run(plan, output, *, max_ticks=0):
    from autonav.safety.trajectory import sweep_resolution_trial
    from autonav.planning.references.sac_footprint_refinement import footprint_refinement_trial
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
        def progress(row, tick, actions, *, executed_decisions=None, shadow_ppo_predictions=None):
            report["current_episode"] = dict(scene_id=row["scene_id"], start_frame=row["start_frame"],
                case_id=row.get("case_id"), supplier=row.get("supplier", "PPO"), ticks=tick, ppo_decisions=actions,
                executed_decisions=executed_decisions or {}, shadow_ppo_predictions=shadow_ppo_predictions or {})
            report["physical_ticks"] = sum(r["counts"]["ticks"] for r in report["episodes"]) + tick
            write_json(output / "report.json", report)
        with footprint_refinement_trial(plan.get('footprint_refinement_trial',False)) as refinements, sweep_resolution_trial(plan.get('minimum_sweep_interval_s',.002)), jax.default_device(jax.devices("cpu")[0]), (output / "ticks.jsonl").open("x") as ticks, (output / "decisions.jsonl").open("x") as decisions:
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
                selector = execution_selector(read_json(root / config["selector_configuration"]),
                    current_lane_bounds_trial=plan.get('current_lane_bounds_trial', False))
                report["episodes"].append(drive_episode(environment, boundary, ppo, sac, selector,
                    row, ticks, decisions, max_ticks=max_ticks, progress=progress))
                report["current_episode"] = None
                report['refinement_attempts']=len(refinements)
                if plan.get('footprint_refinement_trial'):write_json(output/'refinements.json',refinements)
                write_json(output / "report.json", report)
                if plan.get('diagnostic_plan'):
                    episode = report['episodes'][-1]
                    print(episode['case_id'], episode['outcome'], episode['counts'], flush=True)
        report["status"] = "COMPLETE" if all(r["episode_finished"] for r in report["episodes"]) else "BUDGET_LIMIT"
    except BaseException as exc:
        report.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=repr(exc))
        raise
    finally:
        report["inputs_unchanged"] = all(Path(p).is_file() and digest(p) == h for p, h in plan["input_sha256"].items())
        report['sources_unchanged']=all((root/p).is_file() and digest(root/p)==h for p,h in plan['source_sha256'].items())
        report["finished_at"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
        if not report["inputs_unchanged"] or not report['sources_unchanged']:
            report.update(status="FAILED", error="input, model or source artifacts changed during evaluation")
        report["outcomes"] = dict(Counter(r["outcome"] for r in report["episodes"]))
        report["ppo_decisions"] = dict(sum((Counter(r["ppo_decisions"]) for r in report["episodes"]), Counter()))
        report["executed_decisions"] = dict(sum((Counter(r.get("executed_decisions", {})) for r in report["episodes"]), Counter()))
        report["shadow_ppo_predictions"] = dict(sum((Counter(r.get("shadow_ppo_predictions", {})) for r in report["episodes"]), Counter()))
        write_json(output / "report.json", report)
    if report["status"] == "FAILED":
        raise ValueError(report["error"])
    return report

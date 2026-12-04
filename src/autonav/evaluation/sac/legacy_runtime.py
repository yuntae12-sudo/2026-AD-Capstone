"""Shared model loading and KEEP/FOLLOW validation for legacy SAC reports.

The experiment CLI supplies its runner fingerprint; this module never imports scripts.
"""
import json
from pathlib import Path
import time
import numpy as np
from autonav.evaluation.sac.legacy_metrics import summarize_episodes

def checkpoint_metadata(path, version):
    from autonav.provenance import file_hash

    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if meta["versions"] != version or meta["episode_boundary"] is not True:
        raise ValueError("checkpoint runtime/boundary mismatch")
    if set(meta["hashes"]) != {"learner.msgpack", "replay.npz"}:
        raise ValueError("incomplete checkpoint hashes")
    for name, digest in meta["hashes"].items():
        if file_hash(path / name) != digest:
            raise ValueError("checkpoint checksum mismatch")
    return meta


def load_model(path, version, seed):
    from flax import serialization
    from autonav.contracts.observation import CoreObservation
    from autonav.training.sac.learner import initialize
    from autonav.planning.sac.policy import tensor_observation

    meta = checkpoint_metadata(path, version)
    if meta["run_state"]["seed"] != seed:
        raise ValueError("checkpoint seed mismatch")
    template = initialize(tensor_observation(CoreObservation.empty()), seed)
    state = serialization.from_bytes(
        template, (Path(path) / "learner.msgpack").read_bytes()
    )
    return state, meta


def scripted_proposer(name):
    from autonav.training.sac.teacher import FrenetTeacher
    from autonav.planning.sac.policy import proposal_from_action

    teacher = FrenetTeacher()

    def propose(e, token):
        if name == "teacher":
            return teacher.propose(e, token).proposal
        if name == "stationary_proposal":
            xy = np.broadcast_to(e.ego.position, (30, 2)).copy()
        elif name == "braking_proposal":
            from autonav.control.vehicle_model import advance

            virtual, acceleration = e.ego, e.memory.last_a
            points = []
            for _ in range(30):
                acceleration = float(
                    np.clip(
                        np.clip(-2.0, acceleration - 0.15, acceleration + 0.15),
                        max(-6.0, -virtual.speed / 0.1),
                        6.0,
                    )
                )
                virtual = advance(virtual, acceleration, e.memory.last_kappa)
                points.append(virtual.position)
            xy = np.array(points)
        elif name == "always_rejected":
            return proposal_from_action(e, token, np.full((30, 2), 1e4, np.float64))
        elif name == "collision_seeking":
            objects = list(e._objects().values())
            if not objects:
                return proposal_from_action(e, token, np.zeros((30, 2), np.float64))
            other = min(
                objects, key=lambda x: np.linalg.norm(x.position - e.ego.position)
            )
            # Current observations only; the ordinary checker is never bypassed.
            t = np.arange(1, 31) / 10
            xy = e.ego.position + (
                other.position + other.velocity * 3 - e.ego.position
            ) * (t[:, None] / 3)
        else:
            raise ValueError(name)
        return e.proposal_from_world(xy, token, model_version=f"baseline:{name}")

    return propose


def evaluate(
    manifest,
    output,
    name,
    proposer,
    seed,
    cpu_device,
    policy_sha256=None,
    smoke=False,
    expected_version=None,
    checkpoint_sha256=None,
    training_evidence=None,
    *,
    runner_sha256,
):
    """All validation scene/provider pairs; inference never populates training replay."""
    import jax
    from autonav.training.sac.runtime import selected_scenes, versions, write_report
    from autonav.training.sac.collector import collect_step
    from autonav.environment.womd_control.environment import SACPlanningEnvironment
    from autonav.scenarios.womd20 import parse_scenario

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    current = versions(manifest)
    if expected_version is not None and current != expected_version:
        raise ValueError("model/evaluation runtime changed")
    report = dict(
        status="RUNNING",
        scope="SMOKE" if smoke else "VALIDATION_PERFORMANCE",
        versions=current,
        runner_sha256=runner_sha256,
        policy=name,
        policy_sha256=policy_sha256,
        checkpoint_sha256=checkpoint_sha256,
        training_evidence=training_evidence,
        seed=seed,
        episodes=[],
        group_status="scenario_fallback_overlap_unverified",
    )
    candidates = selected_scenes(manifest, "validation")
    if smoke:
        candidates = [
            next(c for c in candidates if c[0]["provider"] == p)
            for p in ("fixed_keep", "fixed_follow")
        ]
    start = time.monotonic()
    try:
        for row, path in candidates:
            with jax.default_device(cpu_device):
                e = SACPlanningEnvironment()
                b = e.reset(
                    parse_scenario(path.read_bytes()),
                    seed=seed,
                    provider_spec=row["provider"],
                )
                if e._state.sim_trajectory.x.device != cpu_device:
                    raise AssertionError("simulator left its CPU device")
                episode = dict(
                    scene_id=row["scene_id"],
                    provider=row["provider"],
                    behavior=e.command.draft.maneuver.value,
                    ticks=0,
                    accepted=0,
                    return_training=0.0,
                    stationary_ticks=0,
                    initial_speed=e.ego.speed,
                    simulator_device=str(e._state.sim_trajectory.x.device),
                    events={},
                    sources={},
                    reasons={},
                    tracking_count=0,
                    tracking_position_squared=0.0,
                    outcome=None,
                )
                report["episodes"].append(episode)
                while True:
                    step = collect_step(e, b, proposer)
                    r, b = step.result, step.boundary
                    episode["ticks"] += 1
                    episode["accepted"] += int(r.check_result.valid)
                    episode["return_training"] += step.reward.training
                    episode["stationary_ticks"] += int(
                        r.sample_valid and e.ego.speed < 0.1
                    )
                    for key, values in (
                        ("events", r.event_flags),
                        ("sources", [r.source.value]),
                        ("reasons", [r.check_result.reason]),
                    ):
                        for value in values:
                            episode[key][value] = episode[key].get(value, 0) + 1
                    if r.tracking_error is not None:
                        episode["tracking_count"] += 1
                        episode["tracking_position_squared"] += (
                            r.tracking_error.position_m**2
                        )
                    if r.terminated or r.truncated:
                        episode["outcome"] = r.terminal_reason.value
                        break
                    if smoke and episode["ticks"] >= 2:
                        episode["outcome"] = "SMOKE_BATCH_BOUNDARY"
                        break
            report["by_behavior"] = summarize_episodes(report["episodes"])
            write_report(output, report)
            print(json.dumps(dict(evaluation=name, episode=episode)), flush=True)
        corrupt = any(r["outcome"] == "DATA_CORRUPTION" for r in report["episodes"])
        report.update(
            status="FAILED_DATA_INTEGRITY" if corrupt else "COMPLETE",
            qualified=not smoke and not corrupt,
        )
    except BaseException as exc:
        report.update(
            status="ERROR", qualified=False, error=f"{type(exc).__name__}: {exc}"
        )
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - start
        if report["versions"] != versions(manifest):
            report.update(
                status="ERROR",
                qualified=False,
                error="runtime changed during evaluation",
            )
        write_report(output, report)
    return report

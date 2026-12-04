"""Legacy experiment gates, runner provenance and interruption recovery.

Numerical inference, model loading and validation live in autonav.
"""
import hashlib
import json
from pathlib import Path
import time
from autonav.paths import repository_root
from autonav.evaluation.sac.legacy_runtime import checkpoint_metadata, load_model, scripted_proposer
from autonav.evaluation.sac.legacy_runtime import evaluate as evaluate_legacy
from autonav.evaluation.sac.legacy_metrics import summarize_episodes
from autonav.planning.sac.legacy_inference import model_proposer

def runner_hash():
    root = repository_root()
    digest = hashlib.sha256()
    for name in (
        "scripts/training/sac_experiment_runtime.py",
        "scripts/training/run_sac_online.py",
        "scripts/evaluation/evaluate_sac_models.py",
        "scripts/training/pure_sac_protocol.py",
        "src/autonav/evaluation/sac/legacy_runtime.py",
        "src/autonav/evaluation/sac/legacy_metrics.py",
        "src/autonav/planning/sac/legacy_inference.py",
    ):
        digest.update(name.encode() + b"\0" + (root / name).read_bytes())
    digest.update((root / "configs/experiments/pure_sac_v1.json").read_bytes())
    return digest.hexdigest()


def validate_gate_coverage(report, expected):
    """Reject missing scenes, incomplete mean rollouts and selectively omitted probes."""
    if report.get("status") != "PASSED" or report.get("passed") is not True:
        raise ValueError("BC gate is not passed")
    episodes = report.get("episodes", [])
    actual = [(e["scene_id"], e["provider"]) for e in episodes]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("BC gate validation coverage mismatch")
    if tuple(report.get("probe_ticks", [])) != (0, 10, 30):
        raise ValueError("BC gate probe schedule mismatch")
    probes = []
    for e in episodes:
        if e["behavior"] != e["provider"].removeprefix("fixed_").upper():
            raise ValueError("BC gate behavior/provider mismatch")
        if not e["outcome"] or e["outcome"] in (
            "SMOKE_BATCH_BOUNDARY",
            "COLLECTION_ERROR",
            "DATA_CORRUPTION",
        ):
            raise ValueError("incomplete BC mean episode")
        if not 0 < e["ticks"] <= 200 or not 0 <= e["accepted"] <= e["ticks"]:
            raise ValueError("invalid BC mean counts")
        ticks = [t for t in (0, 10, 30) if t < e["ticks"]]
        if set(e["probe_observations"]) != {str(t) for t in ticks}:
            raise ValueError("BC gate omitted reachable probe state")
        probes.extend((e["scene_id"], e["behavior"], t) for t in ticks)
    actual_probes = [
        (r["scene_id"], r["behavior"], r["tick"]) for r in report.get("states", [])
    ]
    if len(actual_probes) != len(set(actual_probes)) or set(actual_probes) != set(
        probes
    ):
        raise ValueError("BC gate probe coverage mismatch")
    for behavior in ("KEEP", "FOLLOW"):
        selected = [e for e in episodes if e["behavior"] == behavior]
        ticks = sum(e["ticks"] for e in selected)
        accepted = sum(e["accepted"] for e in selected)
        if not ticks or accepted / ticks < 0.9:
            raise ValueError("BC deterministic rollout mean gate failed")


def require_bc_checkpoint(checkpoint, gate_path, synthetic_path, manifest, seed):
    from autonav.provenance import file_hash
    from autonav.training.sac.gates import require_training_gate
    from autonav.training.sac.runtime import versions, selected_scenes

    version = versions(manifest)
    meta = checkpoint_metadata(checkpoint, version)
    run = meta["run_state"]
    if (
        run["phase"] != "BC"
        or run.get("qualified") is not True
        or run["bc_updates"] < 5000
        or run["seed"] != seed
    ):
        raise ValueError("online SAC requires qualified BC5000 for the same seed")
    report = json.loads(Path(gate_path).read_text())
    require_training_gate(
        report, version, file_hash(Path(checkpoint) / "manifest.json")
    )
    validate_gate_coverage(
        report,
        [
            (r["scene_id"], r["provider"])
            for r, _ in selected_scenes(manifest, "validation")
        ],
    )
    synthetic = json.loads(Path(synthetic_path).read_text())
    if (
        report["synthetic_sha256"] != file_hash(synthetic_path)
        or synthetic["versions"] != version
        or synthetic.get("passed") is not True
        or synthetic.get("qualified") is not True
        or synthetic["cases"] != report["synthetic_cases"]
    ):
        raise ValueError("synthetic gate provenance mismatch")
    return version, meta


def evaluate(*args, **kwargs):
    """Attach this experiment runner's provenance to shared validation."""
    return evaluate_legacy(*args, runner_sha256=runner_hash(), **kwargs)


def restore_trace(path, committed):
    """Preserve interrupted trace tails before resuming a numerical checkpoint."""
    path = Path(path)
    if not path.exists():
        if committed:
            raise ValueError("checkpoint trace is missing")
        return
    if path.stat().st_size < committed:
        raise ValueError("checkpoint trace is incomplete")
    if path.stat().st_size > committed:
        import shutil

        with path.open("rb") as source, path.with_name(
            f"{path.stem}-uncommitted-{time.time_ns()}.jsonl"
        ).open("wb") as dest:
            source.seek(committed)
            shutil.copyfileobj(source, dest)
        with path.open("r+b") as stream:
            stream.truncate(committed)

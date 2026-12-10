"""Validate configuration, data and provenance before a SAC run."""

from autonav.provenance import file_hash
from autonav.scenarios.five_behavior_manifest import MODES, NativeScenes
from autonav.training.sac.provenance import experiment_versions
from autonav.training.sac.configuration import load_configuration
from pathlib import Path


def prepare(configuration, manifest):
    config = load_configuration(configuration)
    scenes = NativeScenes(manifest)
    versions = experiment_versions(manifest, configuration, config)
    coverage = scenes.coverage()
    missing = [m for m in MODES if not coverage['validation'][m]['unique_scenes']]
    return config, scenes, versions, dict(
        status='INPUTS_CHECKED_NOT_EXECUTED', coverage=coverage,
        missing_validation_modes=missing, full_five_mode_validation_available=not missing,
        selection_status=scenes.selection_status,
        selection_report_sha256=file_hash(Path(manifest).with_name('report.json')),
        runtime_reset_verified=False, policy_ticks=0, learner_updates=0,
        note='Raw SHA/scene/split/frame checked. Current native command and mask are checked again on every reset. Validation is development validation, not independent test.')

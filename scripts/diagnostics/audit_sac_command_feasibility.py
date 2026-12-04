#!/usr/bin/env python3
"""Audit recorded AVOID completion geometry; no policy, training or rollout."""
from autonav.paths import repository_root
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = repository_root()

def passing_lower_bound(route, target_position, ego_length, target_length):
    """AVOID requires ego_s > target_s + half the two vehicle lengths.

    Projection onto a finite route never exceeds route.length. If even that
    optimistic upper bound cannot pass, lane containment cannot rescue it.
    The converse does not prove feasibility.
    """
    import numpy as np
    from autonav.scenarios.road_geometry import project
    target_s = project(route.center, np.asarray(target_position))[0]
    return float(target_s + (ego_length + target_length) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--configuration', type=Path,
                        default=ROOT/'configs/experiments/sac_five_behavior_v1.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output directory')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['JAX_ENABLE_X64'] = 'true'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import time
    import numpy as np
    from autonav.environment.five_behavior.environment import FiveBehaviorEnvironment
    from autonav.scenarios.five_behavior_manifest import NativeScenes, reset_selected
    from autonav.io import write_json

    scenes = NativeScenes(args.manifest)
    rows = [r for r in scenes.rows if r['mode'] == 'AVOID']
    out = args.output.resolve()
    out.mkdir(parents=True)
    report = dict(scope='COMMAND_FEASIBILITY_AUDIT', status='RUNNING',
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  environment_configuration=str(args.configuration.resolve()),
                  configuration_sha256=hashlib.sha256(args.configuration.read_bytes()).hexdigest(),
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__).resolve(),
                                           ROOT/'src/autonav/environment/five_behavior/environment.py',
                                           ROOT/'src/autonav/environment/five_behavior/routes.py']},
                  expected_conditions=len(rows), conditions=[], training_updates=0,
                  rollout_ticks=0, manifest_modified=False, independent_test_opened=False,
                  limitation='Necessary completion geometry only; no certificate of safety or feasibility for other rows.')
    start = time.monotonic()
    write_json(out/'report.json', report)
    try:
        for row in rows:
            e = FiveBehaviorEnvironment(args.configuration)
            reset_selected(e, row, 0)
            target_id = e.command.draft.target_agent_id
            track = next(t for t in e._scenario.tracks if t.id == target_id)
            bounds = [(frame, passing_lower_bound(e.target_route, [s.center_x, s.center_y],
                                                 e.ego.length, s.length))
                      for frame, s in enumerate(track.states)
                      if frame >= row['start_frame'] and s.valid]
            impossible = bool(bounds) and all(s >= e.target_route.length for _, s in bounds)
            item = dict(scene_id=row['scene_id'], start_frame=row['start_frame'],
                        split=row['split'], raw_sha256=row['raw_sha256'], target_id=target_id,
                        target_lane_ids=list(e.target_route.lane_ids),
                        target_route_length_m=float(e.target_route.length),
                        valid_target_frames=len(bounds),
                        minimum_required_ego_s_m=min((s for _, s in bounds), default=None),
                        initial_required_ego_s_m=bounds[0][1] if bounds else None,
                        completion_impossible_in_logged_horizon=impossible,
                        required_ego_s_by_frame=[dict(frame=f, minimum_ego_s_m=s) for f, s in bounds],
                        verdict='IMPOSSIBLE_COMPLETION_GEOMETRY' if impossible else 'NOT_RULED_OUT_NOT_VERIFIED')
            report['conditions'].append(item)
            write_json(out/'report.json', report)
            print(f"{len(report['conditions'])}/{len(rows)} {row['split']} {row['scene_id']} {item['verdict']}", flush=True)
        report['status'] = 'COMPLETE'
    except BaseException as exc:
        report.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED', error=str(exc))
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic()-start
        write_json(out/'report.json', report)
    print(out/'report.json', flush=True)


if __name__ == '__main__':
    main()

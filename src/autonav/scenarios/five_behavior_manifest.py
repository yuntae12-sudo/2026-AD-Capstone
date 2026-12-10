"""Strict native-scene manifests and reproducible five-mode scheduling."""

from autonav.contracts.planning import Maneuver, to_wire
from autonav.io import read_json
from autonav.provenance import file_hash
from pathlib import Path
import hashlib
MODES = tuple(m.value for m in Maneuver)


class NativeScenes:
    def __init__(self, manifest):
        from autonav.scenarios.five_behavior_selection import development_split, at_frame
        from autonav.scenarios.womd20 import parse_scenario

        self.path = Path(manifest).resolve()
        data = read_json(self.path)
        from autonav.scenarios.supplemental_evaluation import VERSION, validate_split
        if (data['schema_version'] != 'five_behavior_scene_manifest_v1'
                or data['split_version'] not in ('split_v2',VERSION)):
            raise ValueError('requires five_behavior_scene_manifest_v1 / supported split protocol')
        report_path = self.path.with_name('report.json')
        if file_hash(report_path) != data['report_sha256']:
            raise ValueError('selection report checksum mismatch')
        self.selection_status = data['status']
        self.rows = []
        seen, cache, group_splits, scene_splits = set(), {}, {}, {}
        for original in data['rows']:
            row = dict(original)
            scene, split, mode = row['scene_id'], row['split'], row['mode']
            expected, bucket = development_split(scene)
            validate_split(row,data,expected,bucket)
            for groups, key in ((group_splits, row['group_id']), (scene_splits, scene)):
                if key in groups and groups[key] != split:
                    raise ValueError('cross-split scene/group')
                groups[key] = split
            if split == 'test':
                continue  # independent test stays unopened
            if split not in ('train', 'validation') or mode not in MODES:
                raise ValueError('unsupported split/mode')
            key = scene, row['start_frame'], mode
            if key in seen:
                raise ValueError('duplicate scene/start/mode')
            seen.add(key)
            if (row.get('reset_verified') is not True
                    or row.get('stop_goal_origin') != 'native_map_or_current_objects_only'
                    or row['candidates'].get(mode, {}).get('eligible') is not True):
                raise ValueError('requires reset-verified native candidates')
            path = (self.path.parent / row['cached_proto']).resolve()
            if not path.is_relative_to(self.path.parent):
                raise ValueError('cached proto outside manifest directory')
            if path not in cache:
                raw = path.read_bytes()
                cache[path] = hashlib.sha256(raw).hexdigest(), parse_scenario(raw)
            digest, proto = cache[path]
            if digest != row['raw_sha256'] or proto.scenario_id != scene:
                raise ValueError('raw SHA/scene mismatch')
            if int(proto.current_time_index) != row['original_current_time_index']:
                raise ValueError('original start frame mismatch')
            at_frame(proto, row['start_frame'])  # validates without Waymax reset
            if len(proto.timestamps_seconds)-row['start_frame']-1 != row['remaining_ticks']:
                raise ValueError('remaining horizon mismatch')
            row['proto_path'] = str(path)
            self.rows.append(row)
        self.rows.sort(key=lambda r: (r['split'], MODES.index(r['mode']), r['scene_id'], r['start_frame']))
        missing = [m for m in MODES if not self.for_mode('train', m)]
        if missing:
            raise ValueError('missing native training modes: ' + ','.join(missing))

    def for_mode(self, split, mode):
        return [r for r in self.rows if r['split'] == split and r['mode'] == mode]

    def coverage(self):
        return {split: {m: dict(rows=len(rows), unique_scenes=len({r['scene_id'] for r in rows}),
                               starts=len({(r['scene_id'], r['start_frame']) for r in rows}))
                        for m in MODES for rows in [self.for_mode(split, m)]}
                for split in ('train', 'validation')}

    def choose(self, rng, counts, replay_counts, minimum):
        # Restore a depleted replay mode before chasing lifetime-count balance.
        deficient = [m for m in MODES if replay_counts[m] < minimum]
        pool = deficient or list(MODES)
        mode = min(pool, key=lambda m: (replay_counts[m] if deficient else counts[m], MODES.index(m)))
        rows = self.for_mode('train', mode)
        scenes = sorted({r['scene_id'] for r in rows})
        scene = scenes[int(rng.integers(len(scenes)))]
        rows = [r for r in rows if r['scene_id'] == scene]
        return rows[int(rng.integers(len(rows)))]

    def evaluation_rows(self, limit):
        # One deterministic start per unique scene/mode. Adjacent start frames
        # do not multiply the independent-scene denominator.
        rows = []
        for mode in MODES:
            candidates = self.for_mode('validation', mode)
            unique = {}
            # A small STOP diagnostic should cover signal/sign/queue where the
            # native validation data permits it, still one start per scene.
            if mode == 'STOP':
                for kind in ('SIGNAL_RED', 'STOP_SIGN', 'TRAFFIC_QUEUE'):
                    for row in candidates:
                        evidence = row['candidates'].get('STOP', {}).get('evidence', {})
                        if evidence.get('classification') == kind and row['scene_id'] not in unique:
                            unique[row['scene_id']] = row
                            break
            for row in candidates:
                unique.setdefault(row['scene_id'], row)
            rows.extend(list(unique.values())[:limit] if limit else unique.values())
        return rows


def reset_selected(environment, row, seed):
    from autonav.scenarios.womd20 import parse_scenario
    from autonav.scenarios.five_behavior_selection import at_frame
    raw = Path(row['proto_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['raw_sha256']:
        raise ValueError('raw proto changed since preflight')
    proto = parse_scenario(raw)
    if proto.scenario_id != row['scene_id']:
        raise ValueError('scene changed since preflight')
    boundary = environment.reset(at_frame(proto, row['start_frame']), seed=seed)
    mode = Maneuver(row['mode'])
    if (not boundary.needs_ppo_action
            or not boundary.ppo_observation.action_mask[list(Maneuver).index(mode)]):
        raise ValueError(f"selected mode is no longer available: {row['scene_id']} / {mode.value}")
    draft = environment.candidates()[mode][0]
    if to_wire(draft) != row['candidates'][mode.value]['command']:
        raise ValueError('native command/target changed; reselect instead of silently rebinding')
    receipt, boundary = environment.select(mode, boundary.token)
    if not receipt.accepted:
        raise ValueError('selected command rejected: ' + str(receipt.reason))
    return boundary

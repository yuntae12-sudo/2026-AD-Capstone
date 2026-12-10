"""Offline paired development comparisons; never infer independent-test success."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

SCOPE = 'PPO_SAC_PAIRED_REPORT_COMPARISON'
ACTIONS = ('KEEP', 'FOLLOW', 'MERGE', 'AVOID', 'STOP')


def _key(row):
    return row['scene_id'], row['start_frame'], row.get('supplier', 'PPO'), row.get('case_id')


def _condition(row):
    return row['raw_sha256'], row['start_frame'], row.get('supplier', 'PPO')


def _read_run(directory):
    directory = Path(directory)
    hashes = {}
    def read(name, lines=False):
        path = directory / name
        raw = path.read_bytes()
        hashes[str(path.resolve())] = hashlib.sha256(raw).hexdigest()
        return [json.loads(line) for line in raw.splitlines() if line.strip()] if lines else json.loads(raw)
    report = read('report.json')
    if report.get('scope') != 'FROZEN_PPO_SAC_DEVELOPMENT_VALIDATION':
        raise ValueError('requires current PPO/SAC evaluation reports, not SAC task-supplier reports')
    if report.get('current_episode'):
        raise ValueError('active/partial current episode: wait for a stable terminal report')
    episodes = report['episodes']
    if not episodes or len({_key(r) for r in episodes}) != len(episodes):
        raise ValueError('empty or duplicate episode identity')
    if len({_condition(r) for r in episodes}) != len(episodes):
        raise ValueError('duplicate raw/start/supplier; repetitions must not inflate paired conditions')
    ticks, decisions = defaultdict(list), defaultdict(list)
    for row in read('ticks.jsonl', True):
        ticks[_key(row)].append(row)
    for row in read('decisions.jsonl', True):
        decisions[_key(row)].append(row)
    keys = {_key(r) for r in episodes}
    if (set(ticks) | set(decisions)) - keys:
        raise ValueError('logs contain an unreported episode')
    metrics = {}
    for episode in episodes:
        ts, ds = ticks[_key(episode)], decisions[_key(episode)]
        count = episode['counts']['ticks']
        if type(count) is not int or count < 1 or [t['tick'] for t in ts] != list(range(1, count + 1)):
            raise ValueError('tick count/order does not match episode')
        sources = Counter(t['source'] for t in ts)
        if any(type(t['check_valid']) is not bool for t in ts):
            raise ValueError('check validity must be boolean')
        rejected = sum(t['check_valid'] is False for t in ts)
        if sources != Counter(episode['sources']) or rejected != episode['counts']['checker_rejections']:
            raise ValueError('tick sources/rejections do not match report')
        expected_terminal = episode['outcome'] if episode['episode_finished'] else None
        if ts[-1].get('terminal_reason') != expected_terminal or any(t.get('terminal_reason') for t in ts[:-1]):
            raise ValueError('terminal outcome differs from tick log')
        executed, ppo, forced, opportunities = Counter(), Counter(), Counter(), Counter()
        for d in ds:
            action = d['action']
            mask = d['action_mask']
            if (action not in ACTIONS or len(mask) != 5 or any(type(v) is not bool for v in mask)
                    or not mask[ACTIONS.index(action)]):
                raise ValueError('invalid decision or masked action')
            executed[action] += 1
            if d.get('forced', False):
                forced[action] += 1
            else:
                ppo[action] += 1
                opportunities.update(name for name, available in zip(ACTIONS, mask) if available)
        if ppo != Counter(episode['ppo_decisions']):
            raise ValueError('actual PPO decision count differs from log')
        if 'executed_decisions' in episode and executed != Counter(episode['executed_decisions']):
            raise ValueError('executed decision count differs from log')
        events = Counter(flag for t in ts for flag in set(t['flags']))
        outcome = episode['outcome']
        metrics[_condition(episode)] = dict(
            scene_id=episode['scene_id'], group_id=episode['group_id'], case_id=episode.get('case_id'),
            outcome=outcome, episode_finished=episode['episode_finished'], ticks=count,
            goal=int(episode['episode_finished'] and outcome == 'ROUTE_GOAL'),
            collision=int(bool(events['COLLISION']) or outcome == 'COLLISION'),
            offroad=int(bool(events['OFFROAD']) or outcome == 'OFFROAD'),
            corridor_violation=int(bool(events['CORRIDOR_VIOLATION']) or outcome == 'CORRIDOR_VIOLATION'),
            emergency_ticks=sources['EMERGENCY'], emergency_ratio=sources['EMERGENCY'] / count,
            checker_rejections=rejected, rejection_ratio=rejected / count,
            events=dict(events), actual_ppo_decisions=dict(ppo), forced_decisions=dict(forced),
            available_at_ppo_decisions=dict(opportunities),
            completed_commands=episode['completed_commands'])
    if sum(e['ticks'] for e in metrics.values()) != report['physical_ticks']:
        raise ValueError('report physical tick total differs from logs')
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != h for p, h in hashes.items()):
        raise ValueError('input changed while reading')
    return report, metrics, hashes


def _fingerprint(report, name):
    values = [v for p, v in report.get('input_sha256', {}).items()
              if p == name or (not Path(name).is_absolute() and p.endswith('/' + name))]
    if len(values) != 1 or not isinstance(values[0], str):
        return None
    value = values[0]
    return value if len(value) == 64 and all(c in '0123456789abcdef' for c in value) else None


def _identity(report):
    config = report['configuration']
    result = {role: _fingerprint(report, config[role]) for role in
              ('environment_configuration', 'selector_configuration', 'sac_migration', 'ppo_specification')}
    for policy, files in (('sac', ('learner.msgpack', 'manifest.json')), ('ppo', ('state.msgpack', 'metadata.json'))):
        for file in files:
            result[policy + '/' + file] = _fingerprint(report, str(Path(report[policy + '_checkpoint']) / file))
    return result


def compare(left, right, *, axis='ppo'):
    """Require unchanged recorded execution conditions for the declared change.

    Nonmatching cohorts/configs still produce descriptive pairs with reasons;
    malformed or inconsistent logs are rejected. No favorable-only filtering.
    """
    if axis not in ('ppo', 'generator','sweep'):
        raise ValueError('axis must be ppo, generator or sweep')
    a, am, ah = _read_run(left)
    b, bm, bh = _read_run(right)
    reasons = []
    identities = [_identity(r) for r in (a, b)]
    for side, r, metrics, identity in zip(('left', 'right'), (a, b), (am, bm), identities):
        if r.get('status') != 'COMPLETE' or not all(e['episode_finished'] for e in metrics.values()):
            reasons.append(side + ':incomplete_run')
        if r.get('inputs_unchanged') is not True:
            reasons.append(side + ':input_integrity_unverified')
        if r.get('training_updates') != 0:
            reasons.append(side + ':not_frozen_evaluation')
        if any(v is None for v in identity.values()):
            reasons.append(side + ':missing_role_fingerprint')
        if not r.get('source_sha256') or not r.get('packages') or not r.get('inference_platform'):
            reasons.append(side + ':missing_execution_provenance')
        planned = {_condition(row) for row in r['rows']}
        if planned != set(metrics) or len(planned) != len(r['rows']):
            reasons.append(side + ':planned_cohort_not_completed')
        for field in ('seed', 'max_ticks_per_episode'):
            if field not in r:
                reasons.append(side + ':missing_' + field)
        for field,default in (('minimum_sweep_interval_s',.002),('footprint_refinement_trial',False)):
            if field not in r and r['configuration'].get(field,default)!=default:
                reasons.append(side+':missing_executed_'+field)
    for field in ('seed', 'max_ticks_per_episode', 'source_sha256', 'packages', 'inference_platform'):
        if a.get(field) != b.get(field):
            reasons.append('different:' + field)
    path_fields = {'environment_configuration', 'selector_configuration', 'sac_migration',
                   'ppo_specification', 'ppo_checkpoint', 'sac_checkpoint', 'manifest',
                   'current_lane_bounds_trial','minimum_sweep_interval_s','footprint_refinement_trial'}
    # These options can originate in JSON or explicit CLI overrides. The run's
    # resolved top-level values are checked below; their spelling/source in the
    # input JSON is not another experimental axis. Unknown keys remain strict.
    # Roles are compared by content hashes; unknown configuration changes must
    # not silently become a controlled PPO comparison.
    configs = [{k: v for k, v in r['configuration'].items() if k not in path_fields} for r in (a, b)]
    if configs[0] != configs[1]:
        reasons.append('different:configuration')
    for role in identities[0]:
        if axis == 'ppo' and (role.startswith('ppo/') or role == 'ppo_specification'):
            continue
        if identities[0][role] != identities[1][role]:
            reasons.append('different:' + role)
    if axis == 'ppo' and a.get('current_lane_bounds_trial', False) != b.get('current_lane_bounds_trial', False):
        reasons.append('different:current_lane_bounds_trial')
    if axis=='sweep' and a.get('current_lane_bounds_trial',False)!=b.get('current_lane_bounds_trial',False):
        reasons.append('different:current_lane_bounds_trial')
    if axis!='sweep' and a.get('minimum_sweep_interval_s',.002)!=b.get('minimum_sweep_interval_s',.002):
        reasons.append('different:minimum_sweep_interval_s')
    if axis!='generator' and a.get('footprint_refinement_trial',False)!=b.get('footprint_refinement_trial',False):
        reasons.append('different:footprint_refinement_trial')
    if set(am) != set(bm):
        reasons.append('different:cohort')
    pairs = []
    for raw, start, supplier in sorted(set(am) & set(bm)):
        x, y = am[raw, start, supplier], bm[raw, start, supplier]
        if (x['scene_id'], x['group_id']) != (y['scene_id'], y['group_id']):
            reasons.append('different:scene_or_group_identity')
        pairs.append(dict(raw_sha256=raw, start_frame=start, supplier=supplier, left=x, right=y,
            delta_right_minus_left={k: y[k] - x[k] for k in ('goal', 'collision', 'offroad',
                'corridor_violation', 'ticks', 'emergency_ticks', 'emergency_ratio',
                'checker_rejections', 'rejection_ratio')}))
    summaries = {}
    for supplier in sorted({r['supplier'] for r in pairs}):
        selected = [r for r in pairs if r['supplier'] == supplier]
        summaries[supplier] = dict(pairs=len(selected), unique_scenes=len({r['raw_sha256'] for r in selected}))
        for side in ('left', 'right'):
            es = [r[side] for r in selected]
            total = sum(r['ticks'] for r in es)
            summaries[supplier][side] = dict(outcomes=dict(Counter(r['outcome'] for r in es)),
                goals=sum(r['goal'] for r in es), collision_episodes=sum(r['collision'] for r in es),
                offroad_episodes=sum(r['offroad'] for r in es), ticks=total,
                emergency_tick_ratio=sum(r['emergency_ticks'] for r in es) / total,
                rejection_tick_ratio=sum(r['checker_rejections'] for r in es) / total)
    hashes = {**ah, **bh}
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != h for p, h in hashes.items()):
        raise ValueError('input changed while comparing')
    return dict(scope=SCOPE, status='MATCHED_DEVELOPMENT_COMPARISON' if not reasons else 'DESCRIPTIVE_ONLY',
        axis=axis, comparable=not reasons, reasons=sorted(set(reasons)),
        left=str(Path(left).resolve()), right=str(Path(right).resolve()),
        changed_axis=(identities[0]['ppo/state.msgpack'] != identities[1]['ppo/state.msgpack']
                      if axis == 'ppo' else
                      a.get('minimum_sweep_interval_s',.002)!=b.get('minimum_sweep_interval_s',.002)
                      if axis=='sweep' else (a.get('current_lane_bounds_trial', False),a.get('footprint_refinement_trial',False)) !=
                                           (b.get('current_lane_bounds_trial', False),b.get('footprint_refinement_trial',False))),
        input_sha256=hashes, recorded_model_and_config_identity=identities,
        paired_conditions=len(pairs), unique_scenes=len({r['raw_sha256'] for r in pairs}),
        missing_from_left=[list(k) for k in sorted(set(bm) - set(am))],
        missing_from_right=[list(k) for k in sorted(set(am) - set(bm))],
        by_supplier=summaries, pairs=pairs, independent_test=False, performance_qualified=False,
        notes=['Recorded provenance equality is checked; historical source hashes are never rewritten.',
               'Forced suppliers are reported separately; repetitions are not independent scenes.',
               'Completion counts are not maneuver success rates without a matching attempt denominator.',
               'Available-action counts are observed policy-dependent opportunities, not a fixed opportunity cohort.',
               'No recording-group independence, statistical significance or overall superiority claim.',
               'Progress, wall-clock latency and comfort are not available consistently in these reports.'])

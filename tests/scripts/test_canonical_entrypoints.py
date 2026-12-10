"""Retired CLI adapters must not become hidden runtime dependencies again."""
import ast
import json
from pathlib import Path
import subprocess
import sys

from autonav.paths import repository_root
from autonav.catalog import summary


def test_current_consumers_do_not_import_retired_root_adapters():
    root = repository_root()
    records = json.loads((root / 'experiments/historical.json').read_text())['records']
    record = next(r for r in records if r['id'] == 'root-compatibility-20261204')
    historical_sources = {f['path'] for r in records
                          if r['classification'] != 'RETIRED_COMPATIBILITY_SOURCE'
                          for f in r['files']}
    retired = {r['path'].removesuffix('.py').replace('/', '.') for r in record['files']}
    retired |= {Path(r['path']).stem for r in record['files']}
    retired |= {p.removeprefix('src/').removesuffix('.py').replace('/', '.')
                for p in historical_sources if p.endswith('.py')}
    # The canonical five-action trainer deliberately reuses these responsibility
    # paths after the unrelated ITS four-action implementation was retired.
    # Keep the exception exact, provenance-backed, and free of old imports.
    migration=json.loads((root/'experiments/ppo-training-migration.json').read_text())
    reused=set(migration['repurposed_retired_paths'])
    assert reused=={'src/autonav/training/ppo/__init__.py',
        'src/autonav/training/ppo/checkpoint.py','src/autonav/training/ppo/rollout.py'}
    for name in reused:
        assert name in historical_sources and (root/name).is_file()
        assert 'its_merge' not in (root/name).read_text()
        assert 'FrenetTeacher' not in (root/name).read_text()
    retired -= {p.removeprefix('src/').removesuffix('.py').replace('/', '.') for p in reused}
    for item in record['files']:
        assert not (root / item['path']).exists()
        assert (root / item['replacement']).is_file() or item['replacement'] in historical_sources
    for folder in ('src/autonav', 'scripts', 'tests'):
        for path in (root / folder).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    modules = [node.module or '']
                    modules += [(node.module or '') + '.' + a.name for a in node.names]
                else:
                    continue
                assert not (retired & set(modules)), (path, node.lineno)


def test_current_helpers_do_not_load_historical_reference_classes():
    subprocess.run([sys.executable, '-B', '-c',
        'import sys; from autonav.evaluation.sac.keep_progress_trial import install_current_lane_bounds; '
        'from autonav.planning.references.longitudinal import pd_bounded_profile; '
        'from autonav.planning.references.stop import virtual_stop_excess; '
        'assert not [m for m in sys.modules if m.startswith('
        '("autonav.planning.references.sac_pd_reference", '
        '"autonav.planning.references.sac_command_reference"))]'], check=True)


def test_dashboard_distinguishes_retired_script_files_from_compatibility_adapters():
    result = summary(repository_root())
    # 135 prior files + 27 ITS files + 2 historical analysis/monitor files. This counts
    # scripts/ files, including package markers/docs, not executable commands.
    # Moved helpers are reported separately from retired files.
    assert result['retired_scripts'] == 164
    assert result['retired_compatibility_files'] == 70
    # Historical handoff removed; frozen scene registry now belongs to data/.
    assert result['active_configurations'] == 11
    assert result['evaluation_configuration'] == 'configs/evaluation/ppo_sac.json'
    assert result['verified'] is False

"""Removing the growth cap must not reset accounting or disable free-space floors."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from swe_study import storage


def helper():
    spec = importlib.util.spec_from_file_location('remove_cap', storage.ROOT / 'scripts/remove_storage_cap.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('legacy_cap', [None, 70 * 10**9])
def test_growth_beyond_old_cap_is_allowed_and_reported(tmp_path, monkeypatch, legacy_cap):
    guard = storage.StorageGuard.__new__(storage.StorageGuard)
    guard.baseline = {'accounting_mode': 'project', 'project_initial_bytes': 123,
                      'max_incremental_bytes': legacy_cap, 'min_free_bytes': 25 * 10**9}
    monkeypatch.setattr(storage, 'local_path', lambda _: tmp_path / 'absent')
    monkeypatch.setattr(storage, 'project_bytes', lambda: 400 * 10**9 + 123)
    monkeypatch.setattr(storage.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 10**9))
    report = guard.check(15 * 10**9)
    assert report['incremental_cap_enabled'] is False
    assert report['conservative_volume_growth_bytes'] == 400 * 10**9


@pytest.mark.parametrize('docker_floor', [False, True])
def test_disabled_cap_still_rejects_reservation_that_crosses_either_free_floor(tmp_path, monkeypatch, docker_floor):
    guard = storage.StorageGuard.__new__(storage.StorageGuard)
    guard.baseline = {'initial_free_bytes': 500 * 10**9,
                      'max_incremental_bytes': None, 'min_free_bytes': 25 * 10**9}
    marker = tmp_path / 'docker.json'
    if docker_floor:
        marker.write_text('{}')
    monkeypatch.setattr(storage, 'local_path', lambda _: marker)
    monkeypatch.setattr(storage, 'read_json', lambda _: {
        'physical_storage_path': str(tmp_path), 'same_volume_as_project': False,
        'initial_physical_free_bytes': 100 * 10**9})
    def disk(path):
        free = 30 * 10**9 if not docker_floor or Path(path) == tmp_path else 100 * 10**9
        return SimpleNamespace(free=free)
    monkeypatch.setattr(storage.shutil, 'disk_usage', disk)
    with pytest.raises(storage.StorageLimit, match='25 GB'):
        guard.check(6 * 10**9)


def project(tmp_path):
    module = helper()
    source = (storage.ROOT / 'src/swe_study/storage.py').read_text()
    source = source.replace(module.NEW_CHECK, module.OLD_CHECK).replace('"incremental_cap_enabled":False,', '')
    baseline = {'captured_at': 'original', 'accounting_mode': 'project',
                'project_initial_bytes': 1234, 'initial_free_bytes': 999999,
                'max_incremental_bytes': 70 * 10**9, 'min_free_bytes': 25 * 10**9}
    cloud = (storage.ROOT / 'scripts/cloud.py').read_text().replace(
        '"max_incremental_bytes": None', '"max_incremental_bytes": 70 * 10**9')
    def put(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    put('src/swe_study/storage.py', source)
    put('scripts/cloud.py', cloud)
    put('manifests/storage_baseline.json', json.dumps(baseline))
    put('manifests/cloud_environment.json', json.dumps({
        'project_root': str(tmp_path), 'baseline_sha256': hashlib.sha256(json.dumps(baseline).encode()).hexdigest()}))
    return module, baseline


def test_live_migration_preserves_initial_measurements_and_cloud_integrity(tmp_path):
    module, before = project(tmp_path)
    original = (tmp_path / 'manifests/storage_baseline.json').read_bytes()
    report = module.apply(tmp_path)
    after = json.loads((tmp_path / 'manifests/storage_baseline.json').read_text())
    assert after == {**before, 'max_incremental_bytes': None}
    marker = json.loads((tmp_path / 'manifests/cloud_environment.json').read_text())
    assert marker['baseline_sha256'] == hashlib.sha256((tmp_path / 'manifests/storage_baseline.json').read_bytes()).hexdigest()
    assert (Path(report['backup']) / 'manifests/storage_baseline.json').read_bytes() == original
    assert module.OLD_CHECK not in (tmp_path / 'src/swe_study/storage.py').read_text()
    spec = importlib.util.spec_from_file_location('migrated_cloud', tmp_path / 'scripts/cloud.py')
    cloud = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cloud)
    cloud.initialize()  # The production launcher accepts the updated marker hash.
    assert module.apply(tmp_path)['status'] == 'already_applied'


@pytest.mark.parametrize('problem', ['unknown_source', 'baseline_hash', 'cloud_source'])
def test_unrecognized_or_changed_project_is_preserved_before_any_mutation(tmp_path, problem):
    module, _ = project(tmp_path)
    if problem == 'unknown_source':
        (tmp_path / 'src/swe_study/storage.py').write_text('# custom source\n')
    elif problem == 'baseline_hash':
        (tmp_path / 'manifests/storage_baseline.json').write_text('{"min_free_bytes": 25}')
    else:
        (tmp_path / 'scripts/cloud.py').write_text('# unknown initializer\n')
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    with pytest.raises(ValueError):
        module.apply(tmp_path)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}

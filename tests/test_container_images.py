"""Protect image provenance and the budget when moving between compute nodes."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from swe_study import container_images as module

IMAGE_ID = 'sha256:' + 'a' * 64


def fixture_store(tmp_path, monkeypatch, existing=False):
    monkeypatch.setenv('SWE_STUDY_CONTAINER_ENGINE', 'podman-hpc')
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    store = tmp_path / '.cache/podman/squash'
    catalog = store / 'overlay-images/images.json'
    catalog.parent.mkdir(parents=True)
    catalog.write_text(json.dumps([{'id': IMAGE_ID[7:]}] if existing else []))
    monkeypatch.setenv('SQUASH_DIR', str(store))
    monkeypatch.setattr(module, 'write_json', lambda path, data: path.write_text(json.dumps(data)))
    image = SimpleNamespace(id=IMAGE_ID, attrs={'Size': 1024})
    client = SimpleNamespace(images=SimpleNamespace(get=lambda ref: image))
    reserves = []
    guard = SimpleNamespace(check=lambda reserve=0: reserves.append(reserve))
    commands = []
    def command(args, **kwargs):
        commands.append((args, kwargs))
        catalog.write_text(json.dumps([{'id': IMAGE_ID[7:]}]))
    run = SimpleNamespace(path=tmp_path, command=command, event=lambda *args, **kwargs: None)
    return catalog, client, guard, run, reserves, commands


def test_non_podman_does_not_attempt_migration(monkeypatch):
    monkeypatch.delenv('SWE_STUDY_CONTAINER_ENGINE', raising=False)
    assert module.persist_images(None, None, ['unused'], None) == []


def test_migration_reserves_space_and_retains_exact_identity(tmp_path, monkeypatch):
    catalog, client, guard, run, reserves, commands = fixture_store(tmp_path, monkeypatch)
    result = module.persist_images(run, client, ['tag', IMAGE_ID], guard)
    assert reserves == [1024 + 128 * 1024**2, 0]
    assert commands[0][0] == ['podman-hpc', '--squash-dir', str(catalog.parent.parent),
                              'migrate', IMAGE_ID[7:]]
    assert commands[0][1]['guard'] is guard
    assert len(commands) == 1
    assert result == [{'image_id': IMAGE_ID, 'store': str(catalog.parent.parent),
                       'already_persistent': False}]
    assert json.loads((tmp_path / 'image_persistence.json').read_text())['images'] == result


def test_existing_persistent_image_is_not_duplicated(tmp_path, monkeypatch):
    _, client, guard, run, reserves, commands = fixture_store(tmp_path, monkeypatch, True)
    assert module.persist_images(run, client, [IMAGE_ID], guard)[0]['already_persistent']
    assert commands == [] and reserves == [0]


def test_budget_rejection_prevents_migration(tmp_path, monkeypatch):
    _, client, guard, run, _, commands = fixture_store(tmp_path, monkeypatch)
    def reject(*args):
        raise RuntimeError('budget exceeded')
    guard.check = reject
    with pytest.raises(RuntimeError, match='budget exceeded'):
        module.persist_images(run, client, [IMAGE_ID], guard)
    assert commands == []


def test_zero_exit_without_catalog_entry_is_not_accepted(tmp_path, monkeypatch):
    _, client, guard, run, _, _ = fixture_store(tmp_path, monkeypatch)
    run.command = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match='absent from the persistent catalog'):
        module.persist_images(run, client, [IMAGE_ID], guard)
    assert not (tmp_path / 'image_persistence.json').exists()


def test_changed_image_or_external_store_is_rejected(tmp_path, monkeypatch):
    _, client, guard, run, _, commands = fixture_store(tmp_path, monkeypatch)
    def changed(reference):
        return SimpleNamespace(id=IMAGE_ID if reference == 'tag' else 'sha256:' + 'b' * 64,
                               attrs={'Size': 1024})
    client.images.get = changed
    with pytest.raises(ValueError, match='Image changed during persistence'):
        module.persist_images(run, client, ['tag'], guard)
    assert not (tmp_path / 'image_persistence.json').exists()
    commands.clear()
    monkeypatch.setenv('SQUASH_DIR', str(tmp_path / 'another-store'))
    with pytest.raises(ValueError, match='project squash store'):
        module.persist_images(run, client, ['tag'], guard)
    assert commands == []


@pytest.mark.parametrize('changed', [False, True])
def test_missing_repair_parent_uses_recorded_digest_and_rejects_drift(tmp_path, monkeypatch, changed):
    class MissingImage(Exception):
        pass
    monkeypatch.setitem(sys.modules, 'docker', SimpleNamespace(
        errors=SimpleNamespace(ImageNotFound=MissingImage)))
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('repair_parent_test', root / 'scripts/repair_task_environment.py')
    repair = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)
    original = 'swebench/task:latest'
    digest = 'docker.io/swebench/task@sha256:' + 'c' * 64
    previous = {'base_image': original, 'base_image_id': IMAGE_ID, 'base_repo_digests': [digest]}
    def get(reference):
        if reference == original:
            raise MissingImage('missing')
        assert reference == digest
        return SimpleNamespace(id='sha256:' + 'b' * 64 if changed else IMAGE_ID)
    commands = []
    reserves = []
    run = SimpleNamespace(command=lambda args, **kwargs: commands.append(args))
    guard = SimpleNamespace(check=lambda reserve=0: reserves.append(reserve))
    client = SimpleNamespace(images=SimpleNamespace(get=get))
    if changed:
        with pytest.raises(ValueError, match='Original task image changed'):
            repair.ensure_parent_image(run, client, original, previous, guard)
    else:
        assert repair.ensure_parent_image(run, client, original, previous, guard).id == IMAGE_ID
    assert commands == [['docker', 'pull', digest]]
    assert reserves == [15 * 10**9]

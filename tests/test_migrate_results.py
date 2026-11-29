"""Portable artifact round trips and failures that must prevent an accepted backup."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location('migrate_results', Path(__file__).resolve().parents[1] / 'scripts/migrate_results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture_project(tmp_path, monkeypatch):
    from swe_study import storage
    monkeypatch.setattr(storage, 'ROOT', tmp_path)
    calls = []
    monkeypatch.setattr(storage.StorageGuard, '__init__', lambda self: None)
    monkeypatch.setattr(storage.StorageGuard, 'check', lambda self, reserve: calls.append(reserve))
    def put(name, data):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    put('checkpoints/run/adapter_config.json', b'{}')
    put('checkpoints/run/experiment.json', b'{}')
    put('checkpoints/run/adapter_model.safetensors', b'trained weights')
    put('checkpoints/run/checkpoint-150/optimizer.pt', b'optimizer state')
    put('checkpoints/run/checkpoint-150/rng_state.pth', b'rng state')
    put('results/agent/run/stderr.log', b'important error')
    put('results/agent/run/source_snapshot.zip', b'source snapshot')
    put('results/preserve/run/preservation.tar', b'redundant archive')
    put('data/processed/train.jsonl', b'training examples')
    put('data/raw/download.bin', b'redownloadable')
    put('data/tokenized/cache.bin', b'rebuildable')
    put('models/base/model.safetensors', b'pretrained weights')
    put('models/base/config.json', b'base metadata')
    put('.env', b'SECRET=excluded')
    put('.cache/credentials', b'excluded')
    return calls


def test_export_verify_preserves_training_states_logs_and_data_without_base_weights(tmp_path, monkeypatch):
    calls = fixture_project(tmp_path, monkeypatch)
    folder = tmp_path / 'artifacts/migration/test'
    result = module.export(tmp_path, folder, ['checkpoints/run'], part_bytes=1024)
    restored = module.verify(folder)
    names = {row['path'] for row in restored['files']}
    assert 'checkpoints/run/checkpoint-150/optimizer.pt' in names
    assert 'checkpoints/run/checkpoint-150/rng_state.pth' in names
    assert 'results/agent/run/stderr.log' in names
    assert 'results/agent/run/source_snapshot.zip' in names
    assert 'data/processed/train.jsonl' in names
    assert 'models/base/config.json' in names
    assert all('model.safetensors' != Path(name).name for name in names)
    assert not any(name.startswith(('data/raw/', 'data/tokenized/', '.cache/')) for name in names)
    assert not any(name.endswith('preservation.tar') or name == '.env' for name in names)
    assert all(row['bytes'] <= 1024 for row in result['parts'])
    assert len(result['parts']) > 1
    assert calls[0] > 2 * result['logical_bytes']
    assert not (folder / 'INCOMPLETE.json').exists()
    # Simulate a new server: verify requires neither original project nor ML packages.
    monkeypatch.setattr(module, 'inventory', lambda *a: pytest.fail('Must not consult the original files'))
    assert module.verify(folder)['files'] == result['files']


@pytest.mark.parametrize('problem', ['weights_missing', 'outside', 'budget'])
def test_rejects_incomplete_training_escaped_output_or_insufficient_budget(tmp_path, monkeypatch, problem):
    fixture_project(tmp_path, monkeypatch)
    output = tmp_path / 'artifacts/migration/test'
    if problem == 'weights_missing':
        (tmp_path / 'checkpoints/run/adapter_model.safetensors').unlink()
    elif problem == 'outside':
        output = tmp_path / 'other-folder'
    else:
        from swe_study.storage import StorageGuard
        def reject(*args):
            raise RuntimeError('storage cap')
        monkeypatch.setattr(StorageGuard, 'check', reject)
    with pytest.raises((ValueError, RuntimeError)):
        module.export(tmp_path, output, ['checkpoints/run'])
    assert not output.exists()


@pytest.mark.parametrize('problem', ['lfs_pointer', 'manifest'])
def test_rejects_corrupt_or_not_downloaded_lfs_content(tmp_path, monkeypatch, problem):
    fixture_project(tmp_path, monkeypatch)
    output = tmp_path / 'artifacts/migration/test'
    result = module.export(tmp_path, output, ['checkpoints/run'])
    if problem == 'lfs_pointer':
        (output / result['parts'][0]['name']).write_text('version https://git-lfs.github.com/spec/v1\n')
    else:
        (output / 'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum'):
        module.verify(output)


def test_refuses_external_symlink_in_trained_artifacts(tmp_path, monkeypatch):
    fixture_project(tmp_path, monkeypatch)
    link = tmp_path / 'checkpoints/run/external'
    link.symlink_to(tmp_path.parent / 'outside')
    with pytest.raises(ValueError, match='escaped'):
        module.inventory(tmp_path, ['checkpoints/run'])


@pytest.mark.parametrize('problem', ['data', 'adapter'])
def test_export_rejects_mismatch_with_original_training_or_validation_identity(tmp_path, monkeypatch, problem):
    fixture_project(tmp_path, monkeypatch)
    if problem == 'data':
        metadata = {'config': {'train_file': 'data/processed/train.jsonl'},
                    'train_source_sha256': '0' * 64}
        (tmp_path / 'checkpoints/run/experiment.json').write_text(json.dumps(metadata))
    else:
        folder = tmp_path / 'results/validation/test'
        folder.mkdir(parents=True)
        (folder / 'comparison.json').write_text(json.dumps({
            'adapter': 'checkpoints/run', 'adapter_weights_sha256': '0' * 64}))
    output = tmp_path / 'artifacts/migration/test'
    with pytest.raises(ValueError, match='data changed|validation identity'):
        module.export(tmp_path, output, ['checkpoints/run'])
    assert (output / 'INCOMPLETE.json').exists()
    assert not (output / 'manifest.json').exists()


def test_real_git_lfs_push_and_fresh_clone_preserve_archived_bytes(tmp_path, monkeypatch):
    fixture_project(tmp_path, monkeypatch)
    if subprocess.run(['git', 'lfs', 'version'], capture_output=True).returncode:
        pytest.skip('Git LFS is not installed')
    (tmp_path / '.gitattributes').write_text(
        'artifacts/migration/**/payload.tar.part-* filter=lfs diff=lfs merge=lfs -text\n')
    output = tmp_path / 'artifacts/migration/test'
    manifest = module.export(tmp_path, output, ['checkpoints/run'], part_bytes=4096)
    def git(cwd, *args, **kwargs):
        return subprocess.check_output(['git', '-c', 'core.autocrlf=false',
            '-c', 'user.name=Migration Test', '-c', 'user.email=migration-test@example.invalid',
            *args], cwd=cwd, stderr=subprocess.STDOUT, **kwargs)
    remote = tmp_path / '.cache/remote.git'
    clone = tmp_path / '.cache/fresh-clone'
    remote.parent.mkdir(exist_ok=True)
    git(tmp_path, 'init', '--initial-branch=main')
    git(tmp_path, 'lfs', 'install', '--local')
    git(tmp_path, 'add', '.gitattributes', 'artifacts/migration/test')
    git(tmp_path, 'commit', '-m', 'Synthetic trained artifact fixture')
    git(tmp_path, 'init', '--bare', str(remote))
    git(tmp_path, 'remote', 'add', 'origin', str(remote))
    git(tmp_path, 'push', 'origin', 'main')
    git(tmp_path, 'clone', '--branch', 'main', str(remote), str(clone),
        env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'})
    part = clone / 'artifacts/migration/test' / manifest['parts'][0]['name']
    assert part.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1')
    git(clone, 'lfs', 'pull')
    git(clone, 'lfs', 'fsck')
    assert module.verify(clone / 'artifacts/migration/test')['files'] == manifest['files']


def test_cli_refuses_incomplete_export_marker(tmp_path, monkeypatch):
    (tmp_path / 'INCOMPLETE.json').write_text('{}')
    monkeypatch.setattr('sys.argv', ['migrate_results.py', 'verify', '--bundle', str(tmp_path)])
    with pytest.raises(ValueError, match='Incomplete export'):
        module.main()

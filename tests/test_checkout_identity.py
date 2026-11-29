"""Real Git checks for historical chmod-only task image setup commits."""
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkout(tmp_path):
    spec = importlib.util.spec_from_file_location('checkout_probe', ROOT / 'scripts/prepare_task_runtime.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    repo = tmp_path / "repo with space's"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(
            ['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', *args],
            cwd=repo, text=True).strip()
    git('init', '-q')
    git('config', 'core.fileMode', 'false')
    source = repo / 'source with spaces.py'
    source.write_text('original\n')
    git('add', '.')
    git('update-index', '--chmod=-x', source.name)
    git('commit', '-qm', 'base')
    base = git('rev-parse', 'HEAD')
    def probe():
        return subprocess.run(['bash', '-c', module.checkout_command(base, repo)],
                              text=True, capture_output=True)
    return repo, source, git, probe


@pytest.mark.parametrize('committed', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_only_executable_bits_are_allowed_and_recorded_without_mutation(checkout, committed, reverse):
    repo, source, git, probe = checkout
    if reverse:
        # Recreate the closure with an executable regular file at the frozen base.
        git('update-index', '--chmod=+x', source.name)
        git('commit', '--amend', '--no-edit', '-q')
        spec = importlib.util.spec_from_file_location('mode_probe', ROOT / 'scripts/prepare_task_runtime.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        base = git('rev-parse', 'HEAD')
        probe = lambda: subprocess.run(['bash', '-c', module.checkout_command(base, repo)], text=True, capture_output=True)
    git('update-index', '--chmod=' + ('-x' if reverse else '+x'), source.name)
    if committed:
        git('commit', '-qm', 'chmod-only setup')
    before = (git('rev-parse', 'HEAD'), git('ls-files', '--stage'), source.read_bytes())
    result = probe()
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[0])
    assert report['permission_only_differences'] == {'HEAD': int(committed), 'index': 1}
    assert all(len(value) == 64 for value in report['permission_diff_sha256'].values())
    assert result.stdout.endswith('SWE_STUDY_CHECKOUT_OK\n')
    assert before == (git('rev-parse', 'HEAD'), git('ls-files', '--stage'), source.read_bytes())


@pytest.mark.parametrize('change', ['working_contents', 'index_contents', 'head_contents', 'addition', 'deletion', 'rename', 'file_type'])
def test_mode_allowance_never_hides_contents_paths_or_file_types(checkout, change):
    repo, source, git, probe = checkout
    git('update-index', '--chmod=+x', source.name)
    git('commit', '-qm', 'chmod-only setup')
    if change in {'working_contents', 'index_contents', 'head_contents'}:
        source.write_text('changed\n')
        if change != 'working_contents':
            git('add', source.name)
        if change == 'head_contents':
            git('commit', '-qm', 'changed content')
        if change == 'index_contents':
            source.write_text('original\n')  # A matching working file must not hide a changed index.
    elif change == 'addition':
        (repo / 'added.py').write_text('extra\n')
        git('add', 'added.py')
    elif change == 'deletion':
        git('rm', '-q', source.name)
    elif change == 'rename':
        git('mv', source.name, 'renamed.py')
    else:
        blob = git('rev-parse', 'HEAD:' + source.name)
        git('update-index', '--cacheinfo', '120000,' + blob + ',' + source.name)
    result = probe()
    assert result.returncode != 0
    assert 'SWE_STUDY_CHECKOUT_OK' not in result.stdout

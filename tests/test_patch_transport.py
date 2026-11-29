"""Reproduce terminal-framed Git patches and validate unchanged saved predictions."""
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from swe_study.evaluation import export_predictions, normalize_patch_transport


@pytest.fixture
def diff_fixture(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    def git(*args, **kwargs):
        return subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', *args],
                              cwd=repo, capture_output=True, check=True, **kwargs)
    git('init', '-q')
    (repo / 'existing.txt').write_text('base\n')
    git('add', '.')
    git('commit', '-qm', 'base')
    expected = ''.join('package%d==1.0\n' % i for i in range(159)).encode()
    (repo / 'requirements.txt').write_bytes(expected)
    git('add', 'requirements.txt')
    patch = git('diff', '--cached', '--no-color').stdout.decode()
    assert '@@ -0,0 +1,159 @@' in patch
    git('reset', '--hard', '-q', 'HEAD')
    (repo / 'requirements.txt').unlink(missing_ok=True)
    terminal_patch = patch.replace('\n', '\r\n').strip()
    return repo, expected, patch, terminal_patch


def apply_check(repo, patch):
    return subprocess.run(['git', 'apply', '--check', '-'], cwd=repo,
                          input=patch.encode(), capture_output=True)


def test_missing_final_newline_reproduces_failure_and_framing_fix_applies_exact_bytes(diff_fixture):
    repo, expected, original_diff, raw = diff_fixture
    failed = apply_check(repo, raw)
    assert failed.returncode != 0
    assert b'corrupt patch' in failed.stderr
    fixed, report = normalize_patch_transport(raw)
    assert fixed == original_diff
    assert report['final_newline_added'] is True
    assert report['crlf_pairs_normalized'] > 0
    assert report['original_sha256'] == hashlib.sha256(raw.encode()).hexdigest()
    assert report['submitted_sha256'] == hashlib.sha256(fixed.encode()).hexdigest()
    assert apply_check(repo, fixed).returncode == 0
    subprocess.run(['git', 'apply', '-'], cwd=repo, input=fixed.encode(), check=True)
    assert (repo / 'requirements.txt').read_bytes() == expected
    assert normalize_patch_transport(fixed)[0] == fixed
    assert normalize_patch_transport(fixed)[1]['changed'] is False


@pytest.mark.parametrize('patch', ['', 'diff --git a/a b/a\n@@ -1 +1 @@\n-old \t\n+new \t\n \n',
                                  'diff --git a/a b/a\n@@ -1 +1 @@\n-old\n+new\n\\ No newline at end of file\n'])
def test_canonical_framing_and_trailing_hunk_whitespace_are_preserved(patch):
    result, report = normalize_patch_transport(patch)
    assert result == patch
    assert report['changed'] is False


def test_genuinely_incomplete_hunks_are_not_repaired(diff_fixture):
    repo, _, valid, raw = diff_fixture
    truncated = raw.rsplit('\r\n', 1)[0]
    wrong_count = valid.replace('+1,159', '+1,160')
    for broken in (truncated, wrong_count):
        fixed, _ = normalize_patch_transport(broken)
        assert apply_check(repo, fixed).returncode != 0


def test_export_normalizes_only_a_copy_and_records_original_identity(diff_fixture, tmp_path):
    _, _, valid, raw = diff_fixture
    source = tmp_path / 'output.jsonl'
    record = {'instance_id':'one', 'test_result':{'git_patch':raw}}
    source.write_text(json.dumps(record) + '\n')
    original = source.read_bytes()
    events=[]
    run=SimpleNamespace(event=lambda *args,**kw:events.append((args,kw)))
    output=tmp_path/'predictions.jsonl'
    result=export_predictions(run,source,output,'base',{'one'})
    assert result[0]['model_patch'] == valid
    assert source.read_bytes() == original
    assert events[0][0] == ('prediction_patch_transport_normalized',)
    assert events[0][1]['original_sha256'] == hashlib.sha256(raw.encode()).hexdigest()


def test_grading_existing_raw_prediction_uses_audited_copy_without_regeneration(diff_fixture, tmp_path, monkeypatch):
    import swe_study.benchmark as benchmark
    import swe_study.storage as storage
    repo, _, valid, raw = diff_fixture
    prediction={'instance_id':'one','model_name_or_path':'base','model_patch':raw}
    original=json.loads(json.dumps(prediction))
    folder=tmp_path/'grade';folder.mkdir()
    commands=[]
    def command(args,**kwargs):
        commands.append(args)
        path=Path(args[args.index('--predictions_path')+1])
        submitted=json.loads(path.read_text())
        assert submitted['model_patch'] == valid
        assert apply_check(repo,submitted['model_patch']).returncode == 0
        (folder/'official_results.json').write_text(json.dumps({
            'total_instances':1,'submitted_ids':['one'],'resolved_ids':[],
            'error_instances':0,'incomplete_ids':[]}))
    run=SimpleNamespace(path=folder,id='fixture',command=command)
    monkeypatch.setattr(storage,'StorageGuard',lambda:None)
    summary=benchmark.grade_one(run,{'instance_id':'one'},prediction)
    assert summary['passed'] is True
    assert prediction == original
    assert len(commands) == 1
    report=json.loads((folder/'patch_transport.json').read_text())
    assert report['saved_prediction_unchanged'] is True
    assert report['original_sha256'] == hashlib.sha256(raw.encode()).hexdigest()
    assert report['submitted_sha256'] == hashlib.sha256(valid.encode()).hexdigest()

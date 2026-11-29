#!/usr/bin/env python3
"""Apply the user-requested removal of the project growth cap; preserve free floors."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

OLD_CHECK = '''        if growth+reserve_bytes > self.baseline["max_incremental_bytes"]:
            raise StorageLimit("The operation would exceed the approved 70 GB incremental storage cap")
'''
NEW_CHECK = '        # Project growth is measured for reporting; no incremental cap is enforced.\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def patch_storage(text):
    if OLD_CHECK in text:
        if text.count(OLD_CHECK) != 1:
            raise ValueError('Ambiguous storage source preserved')
        text = text.replace(OLD_CHECK, NEW_CHECK, 1)
        text = text.replace('return {"free_bytes":free,',
                            'return {"incremental_cap_enabled":False,"free_bytes":free,', 1)
    if NEW_CHECK not in text or '"incremental_cap_enabled":False' not in text or OLD_CHECK in text:
        raise ValueError('Unfamiliar storage source preserved; no changes applied')
    compile(text, 'src/swe_study/storage.py', 'exec')
    return text


def apply(root):
    root = root.resolve()
    baseline_path = root / 'manifests/storage_baseline.json'
    storage_path = root / 'src/swe_study/storage.py'
    if not baseline_path.is_file() or not storage_path.is_file():
        raise ValueError('Choose an existing initialized project root')
    changes = {}
    def plan(path, after):
        if not path.resolve().is_relative_to(root):
            raise ValueError('Target escaped project root')
        before = path.read_bytes()
        if before != after:
            changes[path] = (before, after)
    before_baseline = baseline_path.read_bytes()
    baseline = json.loads(before_baseline)
    if 'min_free_bytes' not in baseline:
        raise ValueError('Missing filesystem free-space floor; baseline preserved')
    marker = root / 'manifests/cloud_environment.json'
    cloud_marker = None
    if marker.exists():
        cloud_marker = json.loads(marker.read_text())
        if cloud_marker['baseline_sha256'] != sha(before_baseline):
            raise ValueError('Existing cloud baseline hash differs; no changes applied')
        if Path(cloud_marker['project_root']).resolve() != root:
            raise ValueError('Cloud accounting belongs to another directory; no changes applied')
    plan(storage_path, patch_storage(storage_path.read_text()).encode())
    cloud = root / 'scripts/cloud.py'
    if cloud.exists():
        text = cloud.read_text()
        old = '"max_incremental_bytes": 70 * 10**9'
        new = '"max_incremental_bytes": None'
        if old not in text and new not in text:
            raise ValueError('Unfamiliar cloud initializer preserved; no changes applied')
        text = text.replace(old, new)
        compile(text, 'scripts/cloud.py', 'exec')
        plan(cloud, text.encode())
    if baseline.get('max_incremental_bytes') is not None:
        baseline['max_incremental_bytes'] = None
        updated = (json.dumps(baseline, indent=2) + '\n').encode()
        plan(baseline_path, updated)
        if cloud_marker is not None:
            cloud_marker['baseline_sha256'] = sha(updated)
            plan(marker, (json.dumps(cloud_marker, indent=2) + '\n').encode())
    for name in ['AGENTS.md', 'cloud/AGENTS.md']:
        path = root / name
        if path.exists():
            text = path.read_text()
            for old in ['Preserve the approved 70 GB incremental storage cap and 25 GB free-space floor.',
                        'Preserve the 70 GB incremental storage cap and 25 GB free-space floor.']:
                text = text.replace(old, 'The user removed the project incremental storage cap. Preserve the 25 GB free-space floor and respect actual filesystem quotas.')
            plan(path, text.encode())
    for name in ['README.md', 'cloud/README.md', 'cloud/EVALUATION_NERSC.md', '.env.example']:
        path = root / name
        if path.exists():
            text = path.read_text()
            replacements = {
                'The scripts retain\nthe project\'s **70 GB incremental cap and 25 GB free-space floor**; unrelated writes\non that filesystem count conservatively toward the cap.':
                    'The scripts retain the **25 GB free-space floor**. The user removed the project growth cap; actual host quotas still apply.',
                'The approved 70 GB incremental storage cap and 25 GB free-space floor still\napply.':
                    'The user removed the project incremental storage cap. The 25 GB free-space\nfloor remains enabled.',
                'Storage checks preserve the 70 GB growth cap and 25 GB free-space floor.':
                    'The user removed the project growth cap; storage checks retain the 25 GB free-space floor.',
                'same 70 GB cap and records `image_persistence.json`.':
                    'remaining filesystem space and records `image_persistence.json`.',
                'SWE_STUDY_MAX_INCREMENTAL_GB=70':
                    '# The project incremental storage cap was removed at the user\'s request.',
            }
            for old, new in replacements.items():
                text = text.replace(old, new)
            plan(path, text.encode())
    if not changes:
        return {'incremental_cap_enabled': False, 'changed': [],
                'min_free_bytes': baseline['min_free_bytes'], 'status': 'already_applied'}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + str(os.getpid())
    backup = root / '.cache/storage-policy-backups' / stamp
    records = []
    for path, (before, after) in changes.items():
        relative = path.relative_to(root)
        saved = backup / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(before)
        records.append({'path': relative.as_posix(), 'before_sha256': sha(before),
                        'after_sha256': sha(after)})
    # Validate the complete plan before changing any operational file.
    for path, (_, after) in changes.items():
        mode = path.stat().st_mode & 0o777
        fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(after)
            os.chmod(temporary, mode)
            Path(temporary).replace(path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    report = {'incremental_cap_enabled': False, 'status': 'applied',
              'authorization': 'User explicitly requested removal of the project 70 GB limit',
              'min_free_bytes': baseline['min_free_bytes'],
              'initial_usage_baseline_preserved': True,
              'backup': str(backup), 'changed': records}
    log = root / 'logs' / ('storage-policy-' + stamp + '.json')
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(report, indent=2) + '\n')
    report['log'] = str(log)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(apply(args.root), indent=2))

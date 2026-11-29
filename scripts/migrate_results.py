#!/usr/bin/env python3
"""Plan, export, or verify portable trained artifacts without pretrained weights."""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

DEFAULT_ADAPTERS = [
    'checkpoints/cloud/qwen-1.5b-32k-61871419',
    'checkpoints/cloud/qwen-3b-32k-1gpu-step-resume-v1',
    'checkpoints/cloud/qwen-7b-32k-2gpu-step-resume-v1',
]
FOLDERS = ['checkpoints', 'src', 'scripts', 'configs', 'cloud', 'manifests',
           'results', 'logs', 'docs', 'tests', 'deliverables',
           'data/processed', 'data/metadata']
OMITTED = ['pretrained weights under models/', 'data/raw/', 'data/tokenized/',
           '.envs/', '.cache/', '.git/', 'dist/', 'container images',
           'redundant preservation.tar archives', 'unchanged vendor sources']
BASE_WEIGHT_SUFFIXES = {'.safetensors', '.bin', '.pt', '.pth', '.gguf', '.onnx', '.h5'}


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def within(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError('Path escaped the project: ' + str(path))
    return path


def inventory(root, adapters):
    files = {}
    def add(path):
        within(root, path.relative_to(root))
        if not path.is_file():
            raise ValueError('Expected a regular file: ' + str(path))
        files[path.relative_to(root).as_posix()] = path
    for folder in FOLDERS + ['models']:
        base = root / folder
        if not base.exists():
            continue
        for current, dirs, names in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in {
                '.git', '__pycache__', '.cache', '.envs', '.venv', 'node_modules'})
            for directory in dirs:
                if (Path(current) / directory).is_symlink():
                    raise ValueError('Directory symlink requires review: ' + directory)
            for name in sorted(names):
                path = Path(current) / name
                if name == '.env' or name.endswith('.pyc') or name == 'preservation.tar':
                    continue
                if folder == 'models' and path.suffix in BASE_WEIGHT_SUFFIXES:
                    continue
                add(path)
    for path in root.iterdir():
        if path.is_file() and path.name != '.env' and (
            path.suffix in {'.md', '.toml', '.pdf'} or
            path.name in {'.gitignore', '.gitattributes', '.env.example'}):
            add(path)
    missing = []
    for adapter in adapters:
        for name in ['adapter_config.json', 'adapter_model.safetensors', 'experiment.json']:
            path = within(root, Path(adapter) / name)
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path.relative_to(root)))
    # Preserve edits and untracked additions to otherwise downloadable vendor repos.
    vendor = []
    for repo in sorted((root / 'vendor').glob('*')):
        if not (repo / '.git').exists():
            continue
        def git(*args):
            return subprocess.check_output(['git', '-C', str(repo), *args])
        head = git('rev-parse', 'HEAD').decode().strip()
        patch = git('diff', '--binary', 'HEAD')
        deleted = git('ls-files', '--deleted', '-z').decode().split('\0')
        changed = git('ls-files', '--modified', '--others', '--exclude-standard', '-z')
        for name in changed.decode().split('\0'):
            if name and name not in deleted:
                path = repo / name
                if path.is_file():
                    add(path)
                else:
                    raise ValueError('Unsupported vendor change: ' + str(path))
        vendor.append({'path': repo.relative_to(root).as_posix(), 'commit': head,
                       'deleted_files': [p for p in deleted if p],
                       'patch': patch.decode('utf-8', errors='strict')})
    size = sum(path.stat().st_size for path in files.values())
    return files, {'required_adapters': adapters, 'missing_required_files': missing,
                   'file_count': len(files), 'logical_bytes': size,
                   'omitted': OMITTED, 'vendor_changes': vendor,
                   'scope': 'All checkpoints including optimizer/RNG states; full available results/logs; processed data; source/configs; base metadata only'}


class PartsWriter:
    def __init__(self, folder, limit):
        self.folder, self.limit = folder, limit
        self.stream = None
        self.parts = []
        self.size = 0
        self.hasher = None

    def write(self, data):
        total = len(data)
        data = memoryview(data)
        while data:
            if self.stream is None:
                name = f'payload.tar.part-{len(self.parts):05d}'
                self.stream = (self.folder / name).open('xb')
                self.parts.append({'name': name})
                self.size, self.hasher = 0, hashlib.sha256()
            block = data[:self.limit - self.size]
            self.stream.write(block)
            self.hasher.update(block)
            self.size += len(block)
            data = data[len(block):]
            if self.size == self.limit:
                self.finish()
        return total

    def finish(self):
        if self.stream is not None:
            self.stream.close()
            self.parts[-1].update(bytes=self.size, sha256=self.hasher.hexdigest())
            self.stream = None


def export(root, output, adapters, part_bytes=1024**3):
    files, plan = inventory(root, adapters)
    if plan['missing_required_files']:
        raise ValueError('Required trained artifacts missing: ' + ', '.join(plan['missing_required_files']))
    allowed = [root / 'artifacts/migration', root / '.cache/migration-git/artifacts/migration']
    if output.exists() or not any(output.resolve().is_relative_to(path) for path in allowed):
        raise ValueError('Choose a NEW directory under artifacts/migration/ or .cache/migration-git/artifacts/migration/')
    # Account for the archive AND an additional Git LFS object copy, not just tar size.
    estimated_tar = plan['logical_bytes'] + len(files) * 16384 + 4 * 1024**2
    sys.path.insert(0, str(root / 'src'))
    from swe_study.storage import StorageGuard, ROOT as accounting_root
    if accounting_root.resolve() != root:
        raise ValueError('Storage accounting belongs to a different project')
    StorageGuard().check(2 * estimated_tar + 128 * 1024**2)
    output.mkdir(parents=True)
    save(output / 'INCOMPLETE.json', plan)
    writer = PartsWriter(output, part_bytes)
    records = []
    source_stats = {}
    try:
        with tarfile.open(fileobj=writer, mode='w|') as archive:
            for index, (name, path) in enumerate(sorted(files.items()), 1):
                before = path.stat()
                source_stats[name] = (before.st_size, before.st_mtime_ns)
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = before.st_size, before.st_mode & 0o777, int(before.st_mtime)
                hasher = hashlib.sha256()
                with path.open('rb') as stream:
                    class Reader:
                        def read(self, size):
                            block = stream.read(size)
                            hasher.update(block)
                            return block
                    archive.addfile(info, Reader())
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError('Source changed during export: ' + name)
                records.append({'path': name, 'bytes': before.st_size, 'sha256': hasher.hexdigest()})
                if index % 100 == 0 or index == len(files):
                    print(f'Archived {index}/{len(files)} files', flush=True)
    finally:
        writer.finish()
    final_files, final_plan = inventory(root, adapters)
    if set(final_files) != set(files) or final_plan['vendor_changes'] != plan['vendor_changes']:
        raise RuntimeError('Source inventory changed; pause jobs before exporting')
    for name, path in final_files.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != source_stats[name]:
            raise RuntimeError('Source changed after archiving: ' + name)
    by_name = {row['path']: row for row in records}
    for adapter in adapters:
        metadata = json.loads(files[adapter + '/experiment.json'].read_text())
        for field, hash_field in [('train_file', 'train_source_sha256'),
                                  ('validation_file', 'validation_source_sha256')]:
            if hash_field in metadata:
                name = metadata['config'][field]
                if name not in by_name or by_name[name]['sha256'] != metadata[hash_field]:
                    raise ValueError('Recorded training data changed or missing: ' + name)
        for name, path in files.items():
            if name.endswith('/comparison.json'):
                comparison = json.loads(path.read_text())
                if comparison.get('adapter') == adapter and comparison.get('adapter_weights_sha256'):
                    if by_name[adapter + '/adapter_model.safetensors']['sha256'] != comparison['adapter_weights_sha256']:
                        raise ValueError('Adapter differs from its saved validation identity: ' + adapter)
    manifest = {**plan, 'format': 1, 'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                'source_root': str(root), 'parts': writer.parts, 'files': records}
    save(output / 'manifest.json', manifest)
    (output / 'SHA256SUMS').write_text(''.join(
        f"{row['sha256']}  {row['name']}\n" for row in writer.parts) +
        f"{digest(output / 'manifest.json')}  manifest.json\n", encoding='utf-8')
    verify(output)
    (output / 'INCOMPLETE.json').unlink()
    print('Verified bundle:', output)
    return manifest


class PartsReader:
    def __init__(self, paths):
        self.paths = iter(paths)
        self.stream = None
    def read(self, size):
        result = bytearray()
        while len(result) < size:
            if self.stream is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.stream = path.open('rb')
            block = self.stream.read(size - len(result))
            if block:
                result.extend(block)
            else:
                self.stream.close()
                self.stream = None
        return bytes(result)
    def close(self):
        if self.stream is not None:
            self.stream.close()


def verify(folder):
    sums = (folder / 'SHA256SUMS').read_text().splitlines()
    manifest_sum = [line for line in sums if line.endswith('  manifest.json')]
    if len(manifest_sum) != 1 or manifest_sum[0].split()[0] != digest(folder / 'manifest.json'):
        raise ValueError('Manifest checksum mismatch')
    manifest = json.loads((folder / 'manifest.json').read_text())
    expected = {row['path']: row for row in manifest['files']}
    if len(expected) != len(manifest['files']):
        raise ValueError('Duplicate manifest paths')
    paths = []
    for index, row in enumerate(manifest['parts']):
        if row['name'] != f'payload.tar.part-{index:05d}':
            raise ValueError('Invalid archive part name/order')
        path = folder / row['name']
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Part checksum mismatch (or Git LFS pointer): ' + row['name'])
        paths.append(path)
    seen = set()
    reader = PartsReader(paths)
    try:
        with tarfile.open(fileobj=reader, mode='r|') as archive:
            for entry in archive:
                if not entry.isfile() or entry.name not in expected or entry.name in seen:
                    raise ValueError('Unexpected archive member: ' + entry.name)
                if Path(entry.name).is_absolute() or '..' in Path(entry.name).parts:
                    raise ValueError('Unsafe archive path')
                record = expected[entry.name]
                hasher = hashlib.sha256()
                stream = archive.extractfile(entry)
                for block in iter(lambda: stream.read(8 * 1024**2), b''):
                    hasher.update(block)
                if entry.size != record['bytes'] or hasher.hexdigest() != record['sha256']:
                    raise ValueError('Archived file checksum mismatch: ' + entry.name)
                seen.add(entry.name)
    finally:
        reader.close()
    if seen != set(expected):
        raise ValueError('Archive is missing files')
    print(f"Verified {len(seen)} files across {len(paths)} parts.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['plan', 'export', 'verify'])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--adapter', action='append', help='Required adapter path; repeat; defaults to all three NERSC runs')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == 'verify':
        if args.bundle is None:
            parser.error('--bundle is required')
        if (args.bundle / 'INCOMPLETE.json').exists():
            raise ValueError('Incomplete export marker present; preserve the failed run')
        verify(args.bundle.resolve())
    elif args.command == 'plan':
        _, plan = inventory(root, args.adapter or DEFAULT_ADAPTERS)
        print(json.dumps(plan, indent=2))
    else:
        if args.output is None:
            parser.error('--output is required')
        export(root, within(root, args.output).resolve(), args.adapter or DEFAULT_ADAPTERS)


if __name__ == '__main__':
    main()

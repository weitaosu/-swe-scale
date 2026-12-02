"""Validate the Git tree used by the pinned SWE-bench patch exporter."""
import re
import shlex

from .common import write_json


# Runs with the task image's Python and Git, not the host interpreter.
CHECKOUT_PROBE = r"""
import hashlib
import json
import subprocess
import sys

repository, base, mode = sys.argv[1:]
git = ['git', '-c', 'safe.directory=' + repository, '-C', repository]

def output(*args):
    return subprocess.check_output(git + list(args))

head = output('rev-parse', 'HEAD').decode().strip()
output('cat-file', '-e', base + '^{commit}')
report = {'head': head, 'expected_base_commit': base,
          'permission_only_differences': {}, 'permission_diff_sha256': {}}
for label, selector in [('HEAD', [base, 'HEAD']), ('index', ['--cached', base])]:
    raw = output('diff', '--raw', '--no-abbrev', '-z', '--no-renames',
                 '--no-ext-diff', '--no-textconv', '--ignore-submodules=none',
                 *selector, '--')
    fields = raw.split(b'\0')
    if fields[-1] != b'' or (len(fields) - 1) % 2:
        raise SystemExit('Malformed Git checkout diff')
    count = 0
    for index in range(0, len(fields) - 1, 2):
        header, path = fields[index:index + 2]
        modes = header.split()
        if (len(modes) != 5 or modes[0] not in (b':100644', b':100755')
                or modes[1] not in (b'100644', b'100755')
                or modes[0][1:] == modes[1] or modes[2] != modes[3]
                or modes[4] != b'M'):
            raise SystemExit(label + ' differs in tracked contents, paths or file types: '
                             + repr(path))
        count += 1
    report['permission_only_differences'][label] = count
    report['permission_diff_sha256'][label] = hashlib.sha256(raw).hexdigest()
output('-c', 'core.fileMode=false', 'diff', '--exit-code', '--no-ext-diff',
       '--no-textconv', '--ignore-submodules=none', '--')

if mode == 'prepare-export':
    untracked = output('ls-files', '--others', '--exclude-standard', '-z')
    if untracked:
        raise SystemExit('Untracked file would enter the initial patch: ' + repr(untracked.split(b'\0')[0]))
    # Only in a fresh, verified task container, before the first model turn.
    # A committed chmod survives core.fileMode=false and git add -A.
    if report['permission_only_differences']['HEAD']:
        output('checkout', '--quiet', '--detach', base)
    output('add', '-A')
    report['initial_export_tree'] = output('write-tree').decode().strip()
    report['frozen_tree'] = output('rev-parse', base + '^{tree}').decode().strip()
    if report['initial_export_tree'] != report['frozen_tree']:
        raise SystemExit('Initial git add -A does not export the frozen base tree')
print(json.dumps(report, sort_keys=True))
print('SWE_STUDY_CHECKOUT_OK')
"""


def checkout_command(base_commit, repository='/testbed', *, prepare_export=False):
    if not re.fullmatch('[0-9a-f]{40}', base_commit):
        raise ValueError('Expected the frozen full Git base commit')
    return shlex.join(['python3', '-c', CHECKOUT_PROBE, str(repository), base_commit,
                       'prepare-export' if prepare_export else 'inspect'])


def prepare_episode_checkout(runtime, base_commit, record_path):
    from openhands.events.action import CmdRunAction

    action = CmdRunAction(command=checkout_command(base_commit, prepare_export=True),
                          blocking=True, keep_prompt=False)
    action.timeout = 120
    observation = runtime.run_action(action)
    content = observation.content
    write_json(record_path, {'action': type(action).__name__, 'command': action.command,
                             'expected_base_commit': base_commit, 'content': content,
                             'observation': type(observation).__name__,
                             'exit_code': getattr(observation, 'exit_code', None)})
    if getattr(observation, 'exit_code', None) != 0 or 'SWE_STUDY_CHECKOUT_OK' not in content.splitlines():
        raise RuntimeError(f'Runtime cannot export a clean frozen checkout; inspect {record_path}')
